"""SQL safety validation (sqlglot AST), alias tracing, and PII/secret masking."""
import re

import sqlglot
from sqlglot import exp

SECRET_COLUMNS = re.compile(
    r"pass|pwd|token|secret|otp|cvv|pin|api_?key|private_?key|salt|hash",
    re.I,
)
PII_COLUMNS = re.compile(
    r"card|phone|mobile|email|aadhaar|pan_|customer_?name|user_?name|full_?name|address|(^|_)name$",
    re.I,
)
SENSITIVE = re.compile(f"{SECRET_COLUMNS.pattern}|{PII_COLUMNS.pattern}", re.I)

SQLGLOT_DIALECTS = {
    "postgresql": "postgres",
    "mysql": "mysql",
    "sqlite": "sqlite",
    "mssql": "tsql",
    "oracle": "oracle",
}

FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Merge,
    exp.Command,
    exp.Grant,
    exp.Revoke,
    exp.Commit,
    exp.Rollback,
    exp.Transaction,
    exp.Lock,
    exp.Into,
)

DANGEROUS_FUNCTIONS = {
    "PG_SLEEP",
    "SLEEP",
    "BENCHMARK",
    "WAITFOR",
    "DBLINK",
    "DBLINK_EXEC",
    "LO_IMPORT",
    "LO_EXPORT",
    "LO_GET",
    "LO_PUT",
    "PG_READ_FILE",
    "PG_READ_BINARY_FILE",
    "PG_LS_DIR",
    "PG_STAT_FILE",
    "PG_TERMINATE_BACKEND",
    "PG_CANCEL_BACKEND",
    "COPY_TO",
    "COPY_FROM",
    "LOAD_FILE",
    "XP_CMDSHELL",
    "SP_EXECUTESQL",
    "OPENROWSET",
    "OPENDATASOURCE",
    "EXEC",
    "EXECUTE",
    "EVAL",
    "LOAD_EXTENSION",
    "ATTACH_DATABASE",
    "RANDOMBLOB",
}

DANGEROUS_PREFIXES = ("PG_ADVISORY_", "DBMS_", "UTL_")


def sg_dialect(dialect: str | None) -> str | None:
    """Map a SQLAlchemy dialect name to its sqlglot dialect name."""
    return SQLGLOT_DIALECTS.get(dialect or "", dialect)


def validate_read_only_sql(sql: str, dialect: str | None = None) -> str | None:
    """Validate via sqlglot that SQL is a single read-only SELECT without SELECT INTO or dangerous functions."""
    if not sql or not sql.strip():
        return "Empty SQL query generated."

    try:
        statements = [s for s in sqlglot.parse(sql, read=sg_dialect(dialect)) if s is not None]
    except sqlglot.errors.ParseError as exc:
        return f"SQL parse error: {str(exc).splitlines()[0][:200]}"

    if len(statements) != 1:
        return "Only a single SQL SELECT statement is allowed."

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        return "Only read-only SELECT queries are allowed."

    for node in stmt.walk():
        if isinstance(node, FORBIDDEN_NODES):
            return f"Forbidden SQL operation: {type(node).__name__}."
        if isinstance(node, exp.Select) and node.args.get("into") is not None:
            return "SELECT INTO is not allowed."
        if isinstance(node, exp.Anonymous):
            fname = (node.name or "").upper()
            if fname in DANGEROUS_FUNCTIONS or fname.startswith(DANGEROUS_PREFIXES):
                return f"Function '{fname}' is not allowed."
        elif isinstance(node, exp.Func):
            fname = (node.sql_name() if hasattr(node, "sql_name") else node.name or "").upper()
            if fname in DANGEROUS_FUNCTIONS or fname.startswith(DANGEROUS_PREFIXES):
                return f"Function '{fname}' is not allowed."

    return None


def trace_sensitive_aliases(sql: str, dialect: str | None = None) -> tuple[set[str], set[str]]:
    """Trace SELECT output aliases back to source columns for LLM and terminal masking."""
    llm_masked: set[str] = set()
    terminal_masked: set[str] = set()
    try:
        statements = [s for s in sqlglot.parse(sql, read=sg_dialect(dialect)) if s is not None]
    except sqlglot.errors.ParseError:
        return llm_masked, terminal_masked

    if len(statements) != 1:
        return llm_masked, terminal_masked

    for select_node in statements[0].find_all(exp.Select):
        for proj in select_node.expressions:
            out_name = proj.alias_or_name
            source_names = [col.name for col in proj.find_all(exp.Column) if col.name]
            all_names = [n for n in [out_name, *source_names] if n]
            if any(SECRET_COLUMNS.search(n) for n in all_names) and out_name:
                terminal_masked.add(out_name.lower())
                llm_masked.add(out_name.lower())
            elif any(SENSITIVE.search(n) for n in all_names) and out_name:
                llm_masked.add(out_name.lower())

    return llm_masked, terminal_masked


def mask_sql_literals(sql: str, dialect: str | None = None) -> str:
    """Replace string literals in SQL with '***' before sending SQL to the LLM."""
    if not sql:
        return sql
    target_dialect = sg_dialect(dialect)
    try:
        tree = sqlglot.parse_one(sql, read=target_dialect)

        def _redact(node):
            if isinstance(node, exp.Literal) and node.is_string:
                return exp.Literal.string("***")
            return node

        return tree.transform(_redact).sql(dialect=target_dialect)
    except Exception:
        return re.sub(r"'[^']*'", "'***'", sql)


def mask_error(err: str) -> str:
    """Redact quoted literals and row values from database error messages before sending to the LLM."""
    if not err:
        return err
    redacted = re.sub(r"'[^']*'", "'***'", err)
    redacted = re.sub(r"Key \([^)]+\)=\([^)]+\)", "Key (***)=(***)", redacted, flags=re.I)
    return redacted[:300]


def serialize_row(row: dict, extra_masked: set[str] | None = None, secrets_only: bool = False) -> dict:
    """Mask sensitive columns and convert values to JSON-safe primitives."""
    extra = extra_masked or set()
    pattern = SECRET_COLUMNS if secrets_only else SENSITIVE
    out = {}
    for col_name, value in row.items():
        key_str = str(col_name)
        if key_str.lower() in extra or pattern.search(key_str):
            out[col_name] = "***"
        elif value is None or isinstance(value, (int, float, bool, str)):
            out[col_name] = value
        else:
            out[col_name] = str(value)
    return out
