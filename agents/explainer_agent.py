"""Explainer agent: 1-call plain-English summary + code-rendered ASCII table."""
import json
import re

from agents.state import AgentState, MAX_ROWS
from safety import mask_error, mask_sql_literals, restore_pii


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


def make_explainer_node(llm, dialect: str):
    """Create the LangGraph Explainer node (1 LLM call + code-drawn table)."""

    def explainer_node(state: AgentState) -> dict:
        masked_sql = mask_sql_literals(state.get("sql") or "", dialect)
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
            return {"answer": restore_pii(f"Could not run query:\n{content}", state.get("pii_map"))}

        if state.get("row_count", 0) == 0:
            return {"answer": f"No matching records were found in {', '.join(state.get('selected_tables', []))}."}

        note = f" (showing first {MAX_ROWS} rows; more exist)" if state.get("truncated") else ""
        rows_json = json.dumps(state.get("llm_rows", [])[:20], indent=2)
        prompt = (
            "You are the Explainer agent. Write 1-2 crisp, plain-English sentences answering the question "
            "and stating what was counted or queried (table, columns, filters), using ONLY the results below.\n"
            "Rules:\n"
            "- Do NOT list all rows or draw a table—the formatted table is rendered automatically below your summary.\n"
            "- Report ONLY exact numbers and IDs present in Results; never invent IDs or currency symbols.\n\n"
            f"Question: {state['question']}\n"
            f"Tables used: {', '.join(state.get('selected_tables', []))}\n"
            f"SQL executed: {masked_sql}\n"
            f"Rows returned: {state.get('row_count', 0)}{note}\n"
            f"Results:\n{rows_json}"
        )
        rows = state.get("rows", [])
        columns = state.get("columns", [])
        try:
            response = llm.invoke(prompt)
            summary = restore_pii((response.content if hasattr(response, "content") else str(response)).strip(), state.get("pii_map"))
        except Exception:
            summary = f"Returned {len(rows)} row(s) from {', '.join(state.get('selected_tables', []))}."

        table_str = format_table(columns, rows)
        footer = f"\n(Showing first {MAX_ROWS} rows; more exist)" if state.get("truncated") else f"\n({len(rows)} row{'s' if len(rows) != 1 else ''})"
        return {"answer": f"{summary}\n\n{table_str}{footer}"}

    return explainer_node
