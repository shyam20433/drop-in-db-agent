"""Shared LangGraph state and execution constants."""
from typing import TypedDict

MAX_RETRIES = 3
MAX_CHECK_RETRIES = 2
MAX_ROWS = 100


class AgentState(TypedDict):
    """Shared state passed across all LangGraph nodes."""

    question: str
    pii_map: dict[str, str]
    refresh: bool
    history: list[dict]
    catalog: dict
    schema_hash: str
    clarification: str | None
    pending_column: str | None
    selected_tables: list[str]
    table_context: str
    sql: str | None
    from_cache: bool
    sql_error: str | None
    retries: int
    check_retries: int
    columns: list[str]
    rows: list[dict]
    llm_rows: list[dict]
    row_count: int
    truncated: bool
    answer: str
