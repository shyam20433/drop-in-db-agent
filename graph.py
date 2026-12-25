"""Complete 4-agent LangGraph workflow: Profiler -> Finder -> SQL Writer -> Explainer."""
import json
import re
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field
from sqlalchemy import text

from profiler import SENSITIVE, TableInfo, profile

MAX_RETRIES = 3
MAX_ROWS = 100
WRITE_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|MERGE|CALL|EXEC|EXECUTE|ATTACH|DETACH)\b",
    re.I,
)


class AgentState(TypedDict):
    """Shared state passed across Profiler, Finder, SQL Writer, Executor, and Explainer."""

    question: str
    refresh: bool
    catalog: dict
    clarification: str | None
    selected_tables: list[str]
    table_context: str
    sql: str | None
    sql_error: str | None
    retries: int
    columns: list[str]
    rows: list[dict]
    row_count: int
    truncated: bool
    answer: str


class FinderResult(BaseModel):
    """Structured output from the Finder agent."""

    needs_clarification: bool = Field(
        description="True only if the question cannot be mapped to the tables or is genuinely ambiguous."
    )
    clarifying_question: str = Field(
        default="",
        description="Short question to ask the user when needs_clarification is true.",
    )
    tables: list[str] = Field(
        default_factory=list,
        description="Relevant table names from the catalog.",
    )


class SQLResult(BaseModel):
    """Structured output from the SQL Writer agent."""

    sql: str = Field(description="A single read-only SELECT (or WITH ... SELECT) SQL query.")


def _catalog_summary(catalog: dict) -> str:
    """Compact summary of all tables and column names for the Finder agent."""
    lines = []
    for table, info in catalog.items():
        cols = ", ".join(info.get("columns", {}).keys())
        desc = info.get("description", "")
        lines.append(f"- {table}: {desc} | columns: {cols}")
    return "\n".join(lines)


def _format_table_context(catalog: dict, tables: list[str], schema_name: str | None) -> str:
    """Detailed schema and column meanings for the selected tables."""
    blocks = []
    for table in tables:
        info = catalog.get(table)
        if not info:
            continue
        fq_name = f"{schema_name}.{table}" if schema_name else table
        col_lines = []
        for col_name, col_meta in info.get("columns", {}).items():
            col_type = col_meta.get("type", "")
            meaning = col_meta.get("meaning", "")
            col_lines.append(f"  - {col_name} ({col_type}): {meaning}")
        fks = info.get("schema", {}).get("foreign_keys", [])
        fk_line = f"Foreign keys: {', '.join(fks)}" if fks else "Foreign keys: none"
        blocks.append(
            f"Table: {fq_name}\n"
            f"Description: {info.get('description', '')}\n"
            f"{fk_line}\n"
            f"Columns:\n" + "\n".join(col_lines)
        )
    return "\n\n".join(blocks)


def _clean_sql(raw_sql: str) -> str:
    """Strip markdown code fences and trailing semicolons from generated SQL."""
    cleaned = raw_sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip().rstrip(";").strip()


def _validate_read_only_sql(sql: str) -> str | None:
    """Return an error string if SQL is not a single read-only SELECT/WITH query."""
    if not sql:
        return "Empty SQL query generated."
    if ";" in sql:
        return "Only a single SQL statement is allowed (no semicolons)."
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.I):
        return "Only read-only SELECT or WITH queries are allowed."
    match = WRITE_KEYWORDS.search(sql)
    if match:
        return f"Write or DDL keyword '{match.group(1)}' is not allowed."
    return None


def _format_cell(value) -> str:
    """Format a cell value cleanly for terminal display (trim long decimal tails)."""
    if value is None:
        return "-"
    text_val = str(value)
    if re.fullmatch(r"-?\d+\.\d+", text_val):
        num = float(text_val)
        return f"{num:.2f}".rstrip("0").rstrip(".") if "." in f"{num:.2f}" else str(num)
    return text_val


def _format_table(columns: list[str], rows: list[dict]) -> str:
    """Render rows as a clean, aligned ASCII table."""
    if not columns or not rows:
        return ""
    str_rows = [[_format_cell(row.get(col)) for col in columns] for row in rows]
    widths = [max(len(col), *(len(r[i]) for r in str_rows)) for i, col in enumerate(columns)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header = "| " + " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns)) + " |"
    body = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(columns))) + " |"
        for r in str_rows
    ]
    return "\n".join([sep, header, sep, *body, sep])


def _serialize_row(row: dict) -> dict:
    """Mask sensitive columns and convert values to JSON-safe primitives."""
    out = {}
    for k, v in row.items():
        if SENSITIVE.search(str(k)):
            out[k] = "***"
        elif v is None or isinstance(v, (int, float, bool, str)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def build_graph(llm, engine, cat_file: Path, schema_name: str | None = None):
    """Build and compile the complete 4-agent LangGraph workflow."""
    profiler_llm = llm.with_structured_output(TableInfo)
    finder_llm = llm.with_structured_output(FinderResult)
    sql_llm = llm.with_structured_output(SQLResult)
    dialect = engine.dialect.name

    def profiler_node(state: AgentState) -> dict:
        """Agent 1 (Profiler): load existing catalog file or profile the DB to create one."""
        if cat_file.exists() and not state.get("refresh"):
            catalog = json.loads(cat_file.read_text())
            if catalog:
                return {"catalog": catalog, "refresh": False}

        print("Running Profiler agent to build catalog...")
        catalog = profile(engine, profiler_llm, cat_file, schema_name)
        return {"catalog": catalog, "refresh": False}

    def finder_node(state: AgentState) -> dict:
        """Agent 2 (Finder): pick relevant tables from catalog or ask a clarifying question."""
        catalog = state.get("catalog", {})
        if not catalog:
            return {
                "clarification": "No tables were found in the database catalog.",
                "selected_tables": [],
                "table_context": "",
            }

        prompt = (
            "You are the Finder agent. Given a user question and a database catalog, "
            "pick the minimum list of relevant tables needed to answer the question.\n"
            "Rules:\n"
            "- Only use exact table names from the catalog.\n"
            "- Set needs_clarification=true ONLY if the question is genuinely ambiguous "
            "or refers to concepts not in the catalog; otherwise set needs_clarification=false.\n"
            "- If needs_clarification=true, write a short, specific clarifying_question.\n\n"
            f"Catalog:\n{_catalog_summary(catalog)}\n\n"
            f"User question: {state['question']}"
        )
        result = finder_llm.invoke(prompt)
        valid_tables = [t for t in result.tables if t in catalog]

        if result.needs_clarification and not valid_tables:
            return {
                "clarification": result.clarifying_question or "Could you clarify which data you want to query?",
                "selected_tables": [],
                "table_context": "",
            }

        if not valid_tables:
            if len(catalog) <= 6:
                valid_tables = list(catalog.keys())
            else:
                return {
                    "clarification": (
                        result.clarifying_question
                        or f"Which tables should I check? Available: {', '.join(catalog.keys())}"
                    ),
                    "selected_tables": [],
                    "table_context": "",
                }

        return {
            "clarification": None,
            "selected_tables": valid_tables,
            "table_context": _format_table_context(catalog, valid_tables, schema_name),
            "sql": None,
            "sql_error": None,
            "retries": 0,
        }

    def sql_writer_node(state: AgentState) -> dict:
        """Agent 3 (SQL Writer): write a dialect-appropriate read-only SQL query."""
        retry_note = ""
        if state.get("sql_error"):
            retry_note = (
                f"\nPrevious SQL failed:\n{state.get('sql')}\n"
                f"Error:\n{state['sql_error']}\n"
                "Fix the SQL query to resolve this exact error.\n"
            )

        prompt = (
            f"You are the SQL Writer agent for a {dialect} database.\n"
            "Write a single read-only SELECT (or WITH ... SELECT) query to answer the question.\n"
            "Rules:\n"
            "- Use ONLY the tables and columns listed below.\n"
            "- Include human-readable columns (e.g. name, title, order_number) alongside IDs when available.\n"
            "- Prefer a single flat SELECT ... FROM ... JOIN ... query; avoid CTEs (WITH ...) unless strictly needed.\n"
            "- For breakdowns across a status, category, or type column, include that column in SELECT and GROUP BY (example: SELECT restaurant_id, LOWER(order_status) AS order_status, COUNT(*) AS num_orders FROM orders GROUP BY restaurant_id, LOWER(order_status)).\n"
            "- For string filters, use portable case-insensitive matching: LOWER(col) = LOWER('value') or LOWER(col) LIKE LOWER('%value%').\n"
            f"- Use valid {dialect} SQL syntax.\n"
            "- Limit large row-level outputs (e.g. LIMIT 100) unless aggregating with COUNT/SUM/AVG.\n"
            "- Never use INSERT, UPDATE, DELETE, DROP, or multiple statements.\n"
            f"{retry_note}\n"
            f"Schema:\n{state['table_context']}\n\n"
            f"Question: {state['question']}"
        )
        result = sql_llm.invoke(prompt)
        return {"sql": _clean_sql(result.sql)}

    def execute_sql_node(state: AgentState) -> dict:
        """Validate and execute the generated SQL in a read-only transaction."""
        sql = state.get("sql") or ""
        validation_error = _validate_read_only_sql(sql)
        if validation_error:
            return {
                "sql_error": validation_error,
                "retries": state.get("retries", 0) + 1,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
            }

        try:
            with engine.connect() as con:
                result = con.execute(text(sql))
                cols = list(result.keys())
                fetched = result.fetchmany(MAX_ROWS + 1)
                con.rollback()
            truncated = len(fetched) > MAX_ROWS
            rows = [_serialize_row(dict(zip(cols, r))) for r in fetched[:MAX_ROWS]]
            return {
                "sql_error": None,
                "columns": cols,
                "rows": rows,
                "row_count": len(rows),
                "truncated": truncated,
            }
        except Exception as exc:
            return {
                "sql_error": str(exc).splitlines()[0][:300],
                "retries": state.get("retries", 0) + 1,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
            }

    def explainer_node(state: AgentState) -> dict:
        """Agent 4 (Explainer): turn SQL results into a plain answer and state what was counted."""
        if state.get("sql_error"):
            prompt = (
                "You are the Explainer agent. The SQL query could not be executed after retries.\n"
                "Explain clearly in plain language what went wrong and suggest how the user can rephrase.\n"
                f"Question: {state['question']}\n"
                f"Last SQL: {state.get('sql')}\n"
                f"Error: {state['sql_error']}"
            )
        elif state.get("row_count", 0) == 0:
            return {"answer": f"No matching records were found in {', '.join(state.get('selected_tables', []))}."}
        else:
            note = f" (showing first {MAX_ROWS} rows; more exist)" if state.get("truncated") else ""
            rows_json = json.dumps(state.get("rows", []), indent=2)
            prompt = (
                "You are the Explainer agent. Answer the user's question in plain, friendly language "
                "using ONLY the query results below.\n"
                "Rules:\n"
                "- Explicitly state what was counted or queried (which table, columns, and filters).\n"
                "- Report ONLY the exact rows, numbers, and IDs present in Results—never mention missing or hypothetical IDs.\n"
                "- Do not add currency symbols (like $) unless they appear in Results.\n\n"
                f"Question: {state['question']}\n"
                f"Tables used: {', '.join(state.get('selected_tables', []))}\n"
                f"SQL executed: {state.get('sql')}\n"
                f"Rows returned: {state.get('row_count', 0)}{note}\n"
                f"Results:\n{rows_json}"
            )
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        return {"answer": content.strip()}

    def formatter_node(state: AgentState) -> dict:
        """Agent 5 (Formatter): format the Explainer summary and result table cleanly."""
        answer = state.get("answer", "").strip()
        if state.get("sql_error"):
            return {"answer": f"Could not run query:\n{answer}"}

        rows = state.get("rows", [])
        columns = state.get("columns", [])
        if not rows:
            return {"answer": answer}

        summary_prompt = (
            "You are the Formatter agent. Rewrite the explanation below into 1-2 crisp, "
            "plain-English sentences summarizing what was counted or queried. "
            "Do NOT list individual rows or tables—the formatted table will be shown right below your summary.\n\n"
            f"Explanation:\n{answer}"
        )
        summary_resp = llm.invoke(summary_prompt)
        summary = (summary_resp.content if hasattr(summary_resp, "content") else str(summary_resp)).strip()
        table_str = _format_table(columns, rows)
        footer = f"\n(Showing first {MAX_ROWS} rows; more exist)" if state.get("truncated") else f"\n({len(rows)} row{'s' if len(rows) != 1 else ''})"
        return {"answer": f"{summary}\n\n{table_str}{footer}"}

    def route_after_finder(state: AgentState) -> str:
        return "end" if state.get("clarification") else "sql_writer"

    def route_after_execute(state: AgentState) -> str:
        if state.get("sql_error") and state.get("retries", 0) < MAX_RETRIES:
            return "sql_writer"
        return "explainer"

    graph = StateGraph(AgentState)
    graph.add_node("profiler", profiler_node)
    graph.add_node("finder", finder_node)
    graph.add_node("sql_writer", sql_writer_node)
    graph.add_node("execute_sql", execute_sql_node)
    graph.add_node("explainer", explainer_node)
    graph.add_node("formatter", formatter_node)

    graph.set_entry_point("profiler")
    graph.add_edge("profiler", "finder")
    graph.add_conditional_edges("finder", route_after_finder, {"end": END, "sql_writer": "sql_writer"})
    graph.add_edge("sql_writer", "execute_sql")
    graph.add_conditional_edges("execute_sql", route_after_execute, {"sql_writer": "sql_writer", "explainer": "explainer"})
    graph.add_edge("explainer", "formatter")
    graph.add_edge("formatter", END)

    return graph.compile()
