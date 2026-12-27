"""SQL Writer agent and read-only SQL executor."""
from datetime import date
import re

from pydantic import BaseModel, Field
from sqlalchemy import text

from agents.finder_agent import format_history
from agents.state import AgentState, MAX_ROWS
from db_utils import structured_llm
from safety import (
    mask_error,
    mask_sql_literals,
    serialize_row,
    trace_sensitive_aliases,
    validate_read_only_sql,
)


class SQLResult(BaseModel):
    """Structured output from the SQL Writer agent."""

    sql: str = Field(description="A single read-only SELECT (or WITH ... SELECT) SQL query.")


def clean_sql(raw_sql: str) -> str:
    """Strip markdown code fences and trailing semicolons from generated SQL."""
    cleaned = raw_sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip().rstrip(";").strip()


def make_sql_writer_node(llm, dialect: str):
    """Create the LangGraph SQL Writer node."""
    sql_llm = structured_llm(llm, SQLResult)

    def sql_writer_node(state: AgentState) -> dict:
        retry_note = ""
        if state.get("sql_error"):
            masked_prev_sql = mask_sql_literals(state.get("sql") or "", dialect)
            retry_note = (
                f"\nPrevious SQL failed:\n{masked_prev_sql}\n"
                f"Issue:\n{mask_error(state['sql_error'])}\n"
                "Fix the SQL query to resolve this exact issue.\n"
            )

        prompt = (
            f"You are the SQL Writer agent for a {dialect} database.\n"
            f"Today's date: {date.today().isoformat()}\n"
            "Write a single read-only SELECT (or WITH ... SELECT) query to answer the question.\n"
            "Rules:\n"
            "- Use ONLY the tables and columns listed below.\n"
            "- Include human-readable columns (e.g. name, title, order_number) alongside IDs when available.\n"
            "- Prefer a single flat SELECT ... FROM ... JOIN ... query; avoid CTEs (WITH ...) unless strictly needed.\n"
            "- For breakdowns across a status, category, or type column, include that column in SELECT and GROUP BY "
            "(example: SELECT restaurant_id, LOWER(order_status) AS order_status, COUNT(*) AS num_orders "
            "FROM orders GROUP BY restaurant_id, LOWER(order_status)).\n"
            "- For string filters, use portable case-insensitive matching: LOWER(col) = LOWER('value') or LOWER(col) LIKE LOWER('%value%').\n"
            f"- Use valid {dialect} SQL syntax.\n"
            "- Limit large row-level outputs (e.g. LIMIT 100) unless aggregating with COUNT/SUM/AVG.\n"
            "- Never use INSERT, UPDATE, DELETE, DROP, SELECT INTO, or multiple statements.\n"
            f"{format_history(state.get('history', []))}"
            f"{retry_note}\n"
            f"Schema:\n{state['table_context']}\n\n"
            f"Question: {state['question']}"
        )
        result = sql_llm.invoke(prompt)
        return {"sql": clean_sql(result.sql), "from_cache": False}

    return sql_writer_node


def make_execute_sql_node(engine):
    """Create the LangGraph SQL execution node (sqlglot validation + RO transaction + masking)."""
    dialect = engine.dialect.name

    def execute_sql_node(state: AgentState) -> dict:
        sql = state.get("sql") or ""
        validation_error = validate_read_only_sql(sql, dialect)
        if validation_error:
            return {
                "sql_error": validation_error,
                "retries": state.get("retries", 0) + 1,
                "columns": [],
                "rows": [],
                "llm_rows": [],
                "row_count": 0,
                "truncated": False,
            }

        try:
            with engine.connect() as con:
                result = con.execute(text(sql))
                cols = list(result.keys())
                fetched = result.fetchmany(MAX_ROWS + 1)
                con.rollback()
            llm_masked_cols, terminal_masked_cols = trace_sensitive_aliases(sql, dialect, output_columns=cols)
            truncated = len(fetched) > MAX_ROWS
            raw_rows = [dict(zip(cols, r)) for r in fetched[:MAX_ROWS]]
            terminal_rows = [
                serialize_row(r, extra_masked=terminal_masked_cols, secrets_only=True)
                for r in raw_rows
            ]
            llm_rows = [
                serialize_row(r, extra_masked=llm_masked_cols, secrets_only=False)
                for r in raw_rows
            ]
            return {
                "sql_error": None,
                "columns": cols,
                "rows": terminal_rows,
                "llm_rows": llm_rows,
                "row_count": len(terminal_rows),
                "truncated": truncated,
            }
        except Exception as exc:
            return {
                "sql_error": mask_error(str(exc).splitlines()[0]),
                "retries": state.get("retries", 0) + 1,
                "columns": [],
                "rows": [],
                "llm_rows": [],
                "row_count": 0,
                "truncated": False,
            }

    return execute_sql_node
