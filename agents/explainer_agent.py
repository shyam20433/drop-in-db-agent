"""Explainer agent: 1-call plain-English summary, follow-up suggestions, and code-rendered ASCII table."""
import json
import re

from pydantic import BaseModel, Field

from agents.state import AgentState, MAX_ROWS
from db_utils import structured_llm
from safety import mask_error, mask_sql_literals, restore_pii


class ExplainerResult(BaseModel):
    """Structured output from the Explainer agent."""
    summary: str = Field(description="1-2 plain-English sentences answering the question.")
    suggestions: list[str] = Field(
        default_factory=list,
        description="Up to 3 short follow-up questions using the available tables and columns.",
    )


def format_cell(value) -> str:
    """Format a cell value cleanly for terminal display (trim long decimal tails)."""
    if value is None:
        return "-"
    text_val = str(value)
    if re.fullmatch(r"-?\d+\.\d+", text_val):
        num = float(text_val)
        return f"{num:.2f}".rstrip("0").rstrip(".") if "." in f"{num:.2f}" else str(num)
    return text_val


def format_table(columns: list[str], rows: list[dict]) -> str:
    """Render rows as a clean, aligned ASCII table."""
    if not columns or not rows:
        return ""
    str_rows = [[format_cell(row.get(col)) for col in columns] for row in rows]
    widths = [max(len(col), *(len(r[i]) for r in str_rows)) for i, col in enumerate(columns)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header = "| " + " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns)) + " |"
    body = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(columns))) + " |"
        for r in str_rows
    ]
    return "\n".join([sep, header, sep, *body, sep])


def _available_columns_summary(catalog: dict) -> str:
    """Compact table/column list so Explainer suggests only answerable follow-ups."""
    if not catalog:
        return ""
    lines = [
        f"- {tbl}: {', '.join(meta.get('columns', {}).keys())}"
        for tbl, meta in catalog.items()
    ]
    return "Available tables:\n" + "\n".join(lines) + "\n\n"


def make_explainer_node(llm, dialect: str):
    """Create the LangGraph Explainer node (1 LLM call + follow-up suggestions + code-drawn table)."""
    explainer_llm = structured_llm(llm, ExplainerResult)

    def explainer_node(state: AgentState) -> dict:
        masked_sql = mask_sql_literals(state.get("sql") or "", dialect)
        pii_map = state.get("pii_map")
        if state.get("sql_error"):
            prompt = (
                "You are the Explainer agent. The SQL query could not be executed after retries.\n"
                "Explain clearly in plain language what went wrong and suggest how the user can rephrase.\n"
                f"Question: {state['question']}\n"
                f"Last SQL: {masked_sql}\n"
                f"Error: {mask_error(state['sql_error'])}"
            )
            try:
                response = llm.invoke(prompt)
                content = (response.content if hasattr(response, "content") else str(response)).strip()
            except Exception:
                content = mask_error(state["sql_error"])
            return {"answer": restore_pii(f"Could not run query:\n{content}", pii_map), "suggestions": []}

        if state.get("row_count", 0) == 0:
            tables_label = ", ".join(state.get("selected_tables", [])) or "the database"
            return {
                "answer": f"No matching records were found in {tables_label}.",
                "suggestions": [],
            }

        note = f" (showing first {MAX_ROWS} rows; more exist)" if state.get("truncated") else ""
        rows_json = json.dumps(state.get("llm_rows", [])[:20], indent=2)
        tables_summary = _available_columns_summary(state.get("catalog", {}))
        prompt = (
            "You are the Explainer agent. Write 1-2 crisp, plain-English sentences answering the question "
            "and stating what was counted or queried (table, columns, filters), using ONLY the results below.\n"
            "Also suggest 3 short, useful follow-up questions the user can ask next using the available tables.\n"
            "Rules:\n"
            "- Do NOT list all rows or draw a table—the formatted table is rendered automatically below your summary.\n"
            "- Report ONLY exact numbers and IDs present in Results; never invent IDs or currency symbols.\n"
            "- If the SQL mapped a user term (e.g. 'active') to a specific database value (e.g. 'ENABLED'), explicitly mention that mapping in your summary.\n\n"
            f"{tables_summary}"
            f"Question: {state['question']}\n"
            f"Tables used: {', '.join(state.get('selected_tables', []))}\n"
            f"SQL executed: {masked_sql}\n"
            f"Rows returned: {state.get('row_count', 0)}{note}\n"
            f"Results:\n{rows_json}"
        )
        rows = state.get("rows", [])
        columns = state.get("columns", [])
        suggestions: list[str] = []
        summary: str | None = None

        try:
            structured_res = explainer_llm.invoke(prompt)
            if structured_res is not None and hasattr(structured_res, "summary"):
                summary = restore_pii(structured_res.summary.strip(), pii_map)
                suggestions = [
                    restore_pii(s.strip(), pii_map)
                    for s in (structured_res.suggestions or [])
                    if isinstance(s, str) and s.strip()
                ][:3]
        except Exception:
            summary = None

        if summary is None:
            try:
                response = llm.invoke(prompt)
                summary = restore_pii(
                    (response.content if hasattr(response, "content") else str(response)).strip(),
                    pii_map,
                )
            except Exception:
                summary = f"Returned {len(rows)} row(s) from {', '.join(state.get('selected_tables', []))}."

        table_str = format_table(columns, rows)
        footer = (
            f"\n(Showing first {MAX_ROWS} rows; more exist)"
            if state.get("truncated")
            else f"\n({len(rows)} row{'s' if len(rows) != 1 else ''})"
        )
        return {"answer": f"{summary}\n\n{table_str}{footer}", "suggestions": suggestions}

    return explainer_node
