"""SQL safety validation (sqlglot AST), lineage-based alias tracing, and PII/secret masking."""
import re

import sqlglot
from sqlglot import exp, lineage

_TOKEN_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")

SECRET_WORDS = {"pass", "password", "passwd", "pwd", "token", "secret", "otp", "cvv", "pin", "salt", "hash"}
SECRET_COMPOUNDS = {("api", "key"), ("private", "key"), ("access", "key"), ("secret", "key")}
PII_WORDS = {"card", "phone", "mobile", "email", "aadhaar", "pan", "address"}
PII_COMPOUNDS = {
    ("customer", "name"),
    ("user", "name"),
    ("full", "name"),
    ("first", "name"),
    ("last", "name"),
    ("card", "number"),
    ("pan", "number"),
}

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


def _tokenize_column(name: str) -> list[str]:
    """Split a column name into lowercase whole-word parts (snake_case & camelCase)."""
    col = str(name).split(".")[-1]
    return [tok.lower() for tok in _TOKEN_RE.findall(col)]


def is_secret_column(name: str) -> bool:
    """Return True if column name contains a secret/credential whole-word part."""
    tokens = _tokenize_column(name)
    if any(t in SECRET_WORDS for t in tokens):
        return True
    return any((tokens[i], tokens[i + 1]) in SECRET_COMPOUNDS for i in range(len(tokens) - 1))


def is_pii_column(name: str) -> bool:
    """Return True if column name contains a PII whole-word part."""
    tokens = _tokenize_column(name)
    if any(t in PII_WORDS for t in tokens):
        return True
    return any((tokens[i], tokens[i + 1]) in PII_COMPOUNDS for i in range(len(tokens) - 1))


def is_sensitive_column(name: str) -> bool:
    """Return True if column is either a secret or PII."""
    return is_secret_column(name) or is_pii_column(name)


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


def trace_sensitive_aliases(
    sql: str,
    dialect: str | None = None,
    output_columns: list[str] | None = None,
) -> tuple[set[str], set[str]]:
    """Use sqlglot.lineage to trace output columns across CTEs/UNIONs; mask uncertain sources from LLM."""
    llm_masked: set[str] = set()
    terminal_masked: set[str] = set()
    target_dialect = sg_dialect(dialect)

    try:
        statements = [s for s in sqlglot.parse(sql, read=target_dialect) if s is not None]
    except sqlglot.errors.ParseError:
        return llm_masked, terminal_masked

    if len(statements) != 1:
        return llm_masked, terminal_masked

    stmt = statements[0]
    cols_to_check = list(output_columns or [])
    if not cols_to_check and isinstance(stmt, (exp.Select, exp.SetOperation)):
        first_select = stmt if isinstance(stmt, exp.Select) else stmt.find(exp.Select)
        if first_select:
            cols_to_check = [p.alias_or_name for p in first_select.expressions if p.alias_or_name]

    for col_name in cols_to_check:
        if not col_name or col_name == "*":
            continue
        col_lower = col_name.lower()
        if is_secret_column(col_name):
            terminal_masked.add(col_lower)
            llm_masked.add(col_lower)
            continue
        if is_pii_column(col_name):
            llm_masked.add(col_lower)

        try:
            root = lineage.lineage(col_name, stmt, schema=None, dialect=target_dialect)
        except Exception:
            # Uncertain source -> mask from LLM
            llm_masked.add(col_lower)
            continue

        uncertain = False
        for node in root.walk():
            if isinstance(node.expression, exp.Star) or node.name == "*":
                uncertain = True
                continue
            if not node.downstream and isinstance(node.expression, exp.Table):
                src_col = node.name.split(".")[-1]
                if not src_col:
                    uncertain = True
                elif is_secret_column(src_col):
                    terminal_masked.add(col_lower)
                    llm_masked.add(col_lower)
                elif is_pii_column(src_col):
                    llm_masked.add(col_lower)
        if uncertain:
            llm_masked.add(col_lower)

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
    checker = is_secret_column if secrets_only else is_sensitive_column
    out = {}
    for col_name, value in row.items():
        key_str = str(col_name)
        if key_str.lower() in extra or checker(key_str):
            out[col_name] = "***"
        elif value is None or isinstance(value, (int, float, bool, str)):
            out[col_name] = value
        else:
            out[col_name] = str(value)
    return out
