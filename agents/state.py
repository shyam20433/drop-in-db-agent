"""Shared LangGraph state, catalog type definitions, and execution constants."""
from typing import NotRequired, TypedDict

MAX_RETRIES = 3
MAX_CHECK_RETRIES = 2
MAX_ROWS = 100


class ColumnMeta(TypedDict):
    """Metadata stored for one column in catalog_*.json."""

    type: str
    meaning: str
    sure: bool
    confirmed: bool
    values: NotRequired[list[str]]


class TableSchema(TypedDict):
    """Live database schema snapshot for one table."""

    columns: dict[str, str]
    foreign_keys: list[str]
    primary_keys: NotRequired[list[str]]


class TableCatalog(TypedDict):
    """Catalog entry for one database table."""

    description: str
    columns: dict[str, ColumnMeta]
    schema: TableSchema
    profile_failed: NotRequired[bool]


Catalog = dict[str, TableCatalog]
DbCatalogs = dict[str, Catalog]


class HistoryEntry(TypedDict):
    """One completed conversation turn stored in session memory."""

    question: str
    tables: list[str]
    sql: str | None
    row_count: int


class SqlCacheEntry(TypedDict):
    """One user-confirmed cached SQL query."""

    question: str
    tables: list[str]
    sql: str


class SqlCache(TypedDict):
    """Confirmed SQL cache file structure (sql_cache_*.json)."""

    schema_hash: str
    entries: dict[str, SqlCacheEntry]


class AgentState(TypedDict):
    """Shared state passed across all LangGraph nodes."""

    question: str
    pii_map: dict[str, str]
    refresh: bool
    history: list[HistoryEntry]
    catalog: Catalog
    schema_hash: str
    clarification: str | None
    pending_column: str | None
    selected_tables: list[str]
    table_context: str
    sql: str | None
    from_cache: bool
    sql_error: str | None
    checker_flagged: NotRequired[bool]
    retries: int
    check_retries: int
    columns: list[str]
    rows: list[dict]
    llm_rows: list[dict]
    row_count: int
    truncated: bool
    answer: str
    suggestions: list[str]
