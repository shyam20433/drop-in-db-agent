"""SQL Writer agent and read-only SQL executor with timeout and audit logging."""
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re

from pydantic import BaseModel, Field
from sqlalchemy import text

from agents.finder_agent import format_history
from agents.state import AgentState, MAX_ROWS
from db_utils import HERE, structured_llm
from safety import (
    mask_error,
    mask_sql_literals,
    restore_pii,
    serialize_row,
    trace_sensitive_aliases,
    validate_read_only_sql,
)

DEFAULT_TIMEOUT_MS = 5000


class SQLResult(BaseModel):
    """Structured output from the SQL Writer agent."""

    sql: str = Field(description="A single read-only SELECT (or WITH ... SELECT) SQL query.")


def clean_sql(raw_sql: str) -> str:
    """Strip markdown code fences and trailing semicolons from generated SQL."""
    cleaned = raw_sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip().rstrip(";").strip()


def _apply_ro_and_timeout(con, dialect: str, timeout_ms: int) -> None:
    """Enforce read-only transactions and query timeouts for PostgreSQL and MySQL."""
    ms = int(timeout_ms)
    if dialect == "postgresql":
        con.execute(text("SET TRANSACTION READ ONLY"))
        con.execute(text(f"SET LOCAL statement_timeout = {ms}"))
    elif dialect == "mysql":
        con.execute(text("SET TRANSACTION READ ONLY"))
        try:
            con.execute(text(f"SET SESSION MAX_EXECUTION_TIME = {ms}"))
        except Exception:
            pass


def _write_audit_log(audit_path: Path, sql: str, dialect: str, row_count: int) -> None:
    """Append a local audit entry with timestamp, literal-masked SQL, and row count."""
    entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "sql": mask_sql_literals(sql, dialect),
        "row_count": row_count,
    }
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError:
        pass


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
            "- When a column lists [values: ...], ALWAYS filter using the exact real values listed. Map plain user terms (e.g. 'active') to the clearly matching value (e.g. 'ENABLED') when unambiguous; never guess coded values.\n"
            "- When asked for metrics 'per <col>' or 'by <col>' (e.g. 'per category name', 'by city'), GROUP BY that exact column — do NOT add an extra id column to GROUP BY unless the user asks for separate rows per entity ID.\n"
            "- Do NOT add unrequested status/active/enabled/is_available filters (e.g. WHERE status = 'ENABLED') unless the user explicitly asks to filter by status or availability.\n"
            f"- Use valid {dialect} SQL syntax.\n"
            "- Limit large row-level outputs (e.g. LIMIT 100) unless aggregating with COUNT/SUM/AVG.\n"
            "- Never use INSERT, UPDATE, DELETE, DROP, SELECT INTO, or multiple statements.\n"
            f"{format_history(state.get('history', []))}"
            f"{retry_note}\n"
            f"Schema:\n{state['table_context']}\n\n"
            f"Question: {state['question']}"
        )
        try:
            result = sql_llm.invoke(prompt)
            return {"sql": clean_sql(result.sql), "from_cache": False}
        except Exception as exc:
            return {
                "sql": "",
                "sql_error": f"SQL generation failed: {mask_error(str(exc).splitlines()[0])}",
                "retries": state.get("retries", 0) + 1,
                "from_cache": False,
            }

    return sql_writer_node


def make_execute_sql_node(
    engine,
    schema_name: str | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    audit_log_path: Path | None = None,
):
    """Create the LangGraph SQL execution node (sqlglot validation + RO tx + timeout + audit log)."""
    dialect = engine.dialect.name
    log_path = audit_log_path or (HERE / "audit.log.jsonl")

    def execute_sql_node(state: AgentState) -> dict:
        raw_sql = state.get("sql") or ""
        real_sql = restore_pii(raw_sql, state.get("pii_map"))
        validation_error = validate_read_only_sql(
            real_sql,
            dialect,
            catalog=state.get("catalog"),
            allowed_schema=schema_name,
        )
        if validation_error:
            _write_audit_log(log_path, real_sql, dialect, 0)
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
                _apply_ro_and_timeout(con, dialect, timeout_ms)
                result = con.execute(text(real_sql))
                cols = list(result.keys())
                fetched = result.fetchmany(MAX_ROWS + 1)
                con.rollback()
            llm_masked_cols, terminal_masked_cols = trace_sensitive_aliases(real_sql, dialect, output_columns=cols)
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
            _write_audit_log(log_path, real_sql, dialect, len(terminal_rows))
            return {
                "sql_error": None,
                "columns": cols,
                "rows": terminal_rows,
                "llm_rows": llm_rows,
                "row_count": len(terminal_rows),
                "truncated": truncated,
            }
        except Exception as exc:
            _write_audit_log(log_path, real_sql, dialect, 0)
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
