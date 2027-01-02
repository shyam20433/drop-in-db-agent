"""Finder agent: picks relevant tables, handles clarification, and confirms unsure columns."""
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from agents.state import AgentState, Catalog, HistoryEntry
from db_utils import structured_llm
from safety import is_categorical_column, is_sensitive_column, mask_error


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
    unsure_columns: list[str] = Field(
        default_factory=list,
        description="Optional list of 'table.column' names marked unsure that matter to this question.",
    )


def confirm_column_meaning(cat_file: Path, table_col: str, meaning: str) -> None:
    """Save a user-confirmed column meaning into the catalog file."""
    if "." not in table_col or not cat_file.exists():
        return
    table, col = table_col.split(".", 1)
    try:
        catalog = json.loads(cat_file.read_text())
        if table in catalog and col in catalog[table].get("columns", {}):
            catalog[table]["columns"][col]["meaning"] = meaning.strip()
            catalog[table]["columns"][col]["sure"] = True
            catalog[table]["columns"][col]["confirmed"] = True
            cat_file.write_text(json.dumps(catalog, indent=2))
    except (OSError, json.JSONDecodeError):
        pass


_OBVIOUS_COLUMN_WORDS = {
    "id",
    "uuid",
    "code",
    "type",
    "status",
    "state",
    "category",
    "count",
    "qty",
    "quantity",
    "price",
    "amount",
    "total",
    "subtotal",
    "tax",
    "discount",
    "fee",
    "cost",
    "date",
    "time",
    "timestamp",
    "created",
    "updated",
    "deleted",
    "at",
    "email",
    "phone",
    "mobile",
    "address",
    "city",
    "country",
    "title",
    "description",
    "note",
    "notes",
    "label",
    "active",
    "enabled",
    "flag",
    "name",
}
_GENERIC_COLUMN_TOKENS = {
    "id",
    "no",
    "num",
    "number",
    "name",
    "type",
    "code",
    "date",
    "time",
    "at",
    "by",
    "flag",
    "val",
    "value",
    "info",
    "data",
    "is",
    "has",
    "of",
    "the",
    "for",
    "key",
    "ref",
    "status",
    "state",
}


_UNCLEAR_MEANING_WORDS = {
    "unknown",
    "guess",
    "unclear",
    "unsure",
    "maybe",
    "possibly",
    "probably",
    "might",
    "tbd",
    "placeholder",
    "mystery",
    "cryptic",
}


def _has_clear_meaning(col_name: str, meaning: str) -> bool:
    """Return True if the profiler's meaning is a clear, non-hedged description."""
    text = (meaning or "").strip()
    if not text:
        return False
    lower = text.lower()
    if lower in {"n/a", "none", "null", "flag", "code", "step", "mode"}:
        return False
    if lower == col_name.lower() or lower == col_name.lower().replace("_", " "):
        return False
    words = re.findall(r"[a-z]+", lower)
    if any(w in _UNCLEAR_MEANING_WORDS for w in words):
        return False
    return len(words) >= 3 or len(text) >= 15


def _is_obvious_column(col_name: str, col_meta: dict) -> bool:
    """Return True if a column's name, distinct values, or profiler guess make its meaning clear."""
    tokens = [t for t in re.findall(r"[a-z0-9]+", col_name.lower()) if t]
    if tokens and all(t in _OBVIOUS_COLUMN_WORDS for t in tokens):
        return True
    vals = col_meta.get("values") or []
    if len(vals) >= 2 and all(len(v) >= 3 and re.fullmatch(r"[A-Za-z_ ]+", v) for v in vals):
        return True
    return _has_clear_meaning(col_name, col_meta.get("meaning", ""))


def _key_columns(table_meta: dict) -> set[str]:
    """Return lowercase primary and foreign key column names from the table schema."""
    schema = table_meta.get("schema") or {}
    keys = {str(col).lower() for col in (schema.get("primary_keys") or [])}
    for fk in schema.get("foreign_keys") or []:
        left = str(fk).split("->", 1)[0]
        for col in re.findall(r"'([^']+)'|\"([^\"]+)\"", left):
            col_name = col[0] or col[1]
            if col_name:
                keys.add(col_name.lower())
    return keys


def catalog_summary(catalog: Catalog) -> str:
    """Compact summary of all tables, columns, distinct values, and unsure flags for Finder."""
    lines = []
    for table, info in catalog.items():
        cols = []
        for cname, cmeta in info.get("columns", {}).items():
            vals = (
                cmeta.get("values")
                if not is_sensitive_column(cname, table_name=table) and is_categorical_column(cname)
                else None
            )
            vals_str = f" [values: {', '.join(vals)}]" if vals else ""
            flag = " [unsure]" if not cmeta.get("sure") and not cmeta.get("confirmed") else ""
            cols.append(f"{cname}{vals_str}{flag}")
        lines.append(f"- {table}: {info.get('description', '')} | columns: {', '.join(cols)}")
    return "\n".join(lines)


def format_table_context(catalog: Catalog, tables: list[str], schema_name: str | None) -> str:
    """Detailed schema, column meanings, and distinct values for the selected tables."""
    blocks = []
    for table in tables:
        info = catalog.get(table)
        if not info:
            continue
        fq_name = f"{schema_name}.{table}" if schema_name else table
        col_lines = []
        for col_name, col_meta in info.get("columns", {}).items():
            vals = (
                col_meta.get("values")
                if not is_sensitive_column(col_name, table_name=table) and is_categorical_column(col_name)
                else None
            )
            vals_str = f" [values: {', '.join(vals)}]" if vals else ""
            col_lines.append(
                f"  - {col_name} ({col_meta.get('type', '')}): {col_meta.get('meaning', '')}{vals_str}"
            )
        fks = info.get("schema", {}).get("foreign_keys", [])
        fk_line = f"Foreign keys: {', '.join(fks)}" if fks else "Foreign keys: none"
        blocks.append(
            f"Table: {fq_name}\n"
            f"Description: {info.get('description', '')}\n"
            f"{fk_line}\n"
            f"Columns:\n" + "\n".join(col_lines)
        )
    return "\n\n".join(blocks)


def format_history(history: list[HistoryEntry]) -> str:
    """Format recent conversation turns for follow-up questions."""
    if not history:
        return ""
    lines = [
        f"- Q: {item.get('question', '')} | Tables: {', '.join(item.get('tables', []))} | Rows: {item.get('row_count', 0)}"
        for item in history[-5:]
    ]
    return "Recent conversation:\n" + "\n".join(lines) + "\n\n"


def _find_relevant_unsure_column(question: str, catalog: Catalog, tables: list[str], hinted: list[str]) -> str | None:
    """Return the first genuinely unclear non-key 'table.column' that matters to the question."""
    for item in hinted:
        if "." in item:
            t, c = item.split(".", 1)
            table_meta = catalog.get(t, {})
            if c.lower() in _key_columns(table_meta):
                continue
            meta = table_meta.get("columns", {}).get(c, {})
            if meta and not meta.get("sure") and not meta.get("confirmed") and not _is_obvious_column(c, meta):
                return f"{t}.{c}"

    q_tokens = set(re.findall(r"[a-z0-9]+", question.lower())) - _GENERIC_COLUMN_TOKENS
    for t in tables:
        table_meta = catalog.get(t, {})
        keys = _key_columns(table_meta)
        for c, meta in table_meta.get("columns", {}).items():
            if c.lower() in keys:
                continue
            if not meta.get("sure") and not meta.get("confirmed") and not _is_obvious_column(c, meta):
                col_tokens = set(re.findall(r"[a-z0-9]+", c.lower())) - _GENERIC_COLUMN_TOKENS
                if col_tokens & q_tokens:
                    return f"{t}.{c}"
    return None


def make_finder_node(llm, schema_name: str | None = None):
    """Create the LangGraph Finder node."""
    finder_llm = structured_llm(llm, FinderResult)

    def finder_node(state: AgentState) -> dict:
        catalog = state.get("catalog", {})
        if not catalog:
            return {
                "clarification": "No tables were found in the database catalog.",
                "selected_tables": [],
                "table_context": "",
            }

        # Single-table DB: no Finder LLM call needed
        if len(catalog) == 1:
            sole_table = next(iter(catalog.keys()))
            unsure_col = _find_relevant_unsure_column(state["question"], catalog, [sole_table], [])
            if unsure_col:
                tbl, col = unsure_col.split(".", 1)
                guess = catalog[tbl]["columns"][col].get("meaning", "unknown")
                return {
                    "clarification": f"Before I query, what does '{unsure_col}' mean? (current guess: '{guess}')",
                    "pending_column": unsure_col,
                    "selected_tables": [sole_table],
                    "table_context": "",
                }
            return {
                "clarification": None,
                "pending_column": None,
                "selected_tables": [sole_table],
                "table_context": format_table_context(catalog, [sole_table], schema_name),
                "sql": None,
                "sql_error": None,
                "retries": 0,
                "check_retries": 0,
            }

        prompt = (
            "You are the Finder agent. Given a user question and a database catalog, "
            "pick the minimum list of relevant tables needed to answer the question.\n"
            "Rules:\n"
            "- Only use exact table names from the catalog.\n"
            "- Set needs_clarification=true ONLY if the question is genuinely ambiguous "
            "or refers to concepts not in the catalog; otherwise set needs_clarification=false.\n"
            "- If any column marked [unsure] is genuinely cryptic and important for answering this question, list it as 'table.column' in unsure_columns. Do NOT ask about obvious columns (e.g. status, created_at) or columns with self-explanatory values.\n"
            "- When a column has [values: ...] and the user's wording (e.g. 'active') cannot be mapped unambiguously to one of those values, set needs_clarification=true and show the real values as choices.\n\n"
            f"{format_history(state.get('history', []))}"
            f"Catalog:\n{catalog_summary(catalog)}\n\n"
            f"User question: {state['question']}"
        )
        try:
            result = finder_llm.invoke(prompt)
        except Exception as exc:
            err = mask_error(str(exc).splitlines()[0])
            return {
                "clarification": f"Could not analyze question ({err}). Please try again.",
                "selected_tables": [],
                "table_context": "",
            }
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

        unsure_col = _find_relevant_unsure_column(
            state["question"], catalog, valid_tables, getattr(result, "unsure_columns", [])
        )
        if unsure_col:
            tbl, col = unsure_col.split(".", 1)
            guess = catalog[tbl]["columns"][col].get("meaning", "unknown")
            return {
                "clarification": f"Before I query, what does '{unsure_col}' mean? (current guess: '{guess}')",
                "pending_column": unsure_col,
                "selected_tables": valid_tables,
                "table_context": "",
            }

        return {
            "clarification": None,
            "pending_column": None,
            "selected_tables": valid_tables,
            "table_context": format_table_context(catalog, valid_tables, schema_name),
            "sql": None,
            "sql_error": None,
            "retries": 0,
            "check_retries": 0,
        }

    return finder_node
