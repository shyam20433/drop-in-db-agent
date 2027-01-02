"""SQL safety validation (sqlglot AST), lineage-based alias tracing, PII placeholders, and masking."""
import re
from typing import TYPE_CHECKING

import sqlglot
from sqlglot import exp, lineage

if TYPE_CHECKING:
    from agents.state import Catalog

_TOKEN_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")

SECRET_WORDS = {
    "pass",
    "password",
    "passwords",
    "passwordhash",
    "passwd",
    "passwdhash",
    "pwd",
    "token",
    "tokens",
    "secret",
    "secrets",
    "otp",
    "otps",
    "cvv",
    "pin",
    "pins",
    "salt",
    "hash",
    "hashes",
    "apikey",
    "apisecret",
    "privatekey",
    "accesskey",
    "secretkey",
}
SECRET_COMPOUNDS = {("api", "key"), ("private", "key"), ("access", "key"), ("secret", "key")}
PII_WORDS = {
    "card",
    "cards",
    "phone",
    "phones",
    "phonenumber",
    "phonenumbers",
    "mobile",
    "mobiles",
    "mobilenumber",
    "email",
    "emails",
    "aadhaar",
    "pan",
    "address",
    "addresses",
    "username",
    "usernames",
    "fullname",
    "fullnames",
    "customername",
    "firstname",
    "lastname",
    "owner",
    "owners",
    "nickname",
    "nicknames",
    "contactperson",
    "accountnumber",
    "upi",
}
PII_COMPOUNDS = {
    ("customer", "name"),
    ("user", "name"),
    ("full", "name"),
    ("first", "name"),
    ("last", "name"),
    ("card", "number"),
    ("pan", "number"),
    ("contact", "person"),
    ("account", "number"),
    ("upi", "id"),
}
CATEGORICAL_TOKENS = {"status", "type", "category", "role", "state", "flag", "code"}
PEOPLE_TABLES = {
    "user",
    "users",
    "customer",
    "customers",
    "employee",
    "employees",
    "staff",
    "person",
    "people",
    "member",
    "members",
    "patient",
    "patients",
    "student",
    "students",
    "driver",
    "drivers",
    "owner",
    "owners",
    "account",
    "accounts",
    "profile",
    "profiles",
    "contact",
    "contacts",
}

SYSTEM_TABLE_PREFIXES = ("adonis_", "knex_", "django_", "flyway_", "_prisma", "sqlite_", "pg_")
SYSTEM_TABLES_EXACT = {
    "pg_catalog",
    "pg_tables",
    "pg_user",
    "pg_shadow",
    "pg_roles",
    "pg_stat_activity",
    "sqlite_master",
    "sqlite_schema",
    "sqlite_temp_master",
}
SYSTEM_SCHEMAS = {
    "pg_catalog",
    "information_schema",
    "mysql",
    "performance_schema",
    "sys",
    "msdb",
    "master",
    "tempdb",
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

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DATE_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")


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


def is_people_table(table_name: str | None) -> bool:
    """Return True if table_name represents people (users, customers, employees, etc.)."""
    if not table_name:
        return False
    tokens = _tokenize_column(table_name)
    return table_name.lower() in PEOPLE_TABLES or any(t in PEOPLE_TABLES for t in tokens)


def is_pii_column(name: str, table_name: str | None = None) -> bool:
    """Return True if column name contains a PII whole-word part (or 'name' on a people table)."""
    tokens = _tokenize_column(name)
    if any(t in PII_WORDS for t in tokens):
        return True
    if any((tokens[i], tokens[i + 1]) in PII_COMPOUNDS for i in range(len(tokens) - 1)):
        return True
    if tokens == ["name"] and is_people_table(table_name):
        return True
    return False


def is_sensitive_column(name: str, table_name: str | None = None) -> bool:
    """Return True if column is either a secret or PII."""
    return is_secret_column(name) or is_pii_column(name, table_name=table_name)


def is_categorical_column(name: str) -> bool:
    """Return True if column name clearly denotes a categorical/enum field."""
    tokens = _tokenize_column(name)
    return any(t in CATEGORICAL_TOKENS for t in tokens)


def redact_question_pii(question: str, known_pii: list[str] | None = None) -> tuple[str, dict[str, str]]:
    """Replace emails, phone numbers, and known PII values with in-memory placeholders."""
    pii_map: dict[str, str] = {}
    masked = question

    def _add(prefix: str, real_val: str) -> str:
        for placeholder, existing in pii_map.items():
            if existing == real_val:
                return placeholder
        idx = sum(1 for k in pii_map if k.startswith(f"<{prefix}_")) + 1
        placeholder = f"<{prefix}_{idx}>"
        pii_map[placeholder] = real_val
        return placeholder

    masked = _EMAIL_RE.sub(lambda m: _add("EMAIL", m.group(0)), masked)

    def _phone_sub(match: re.Match) -> str:
        val = match.group(0)
        if _DATE_ISO_RE.match(val.strip()):
            return val
        digits = sum(c.isdigit() for c in val)
        if digits < 8:
            return val
        return _add("PHONE", val)

    masked = _PHONE_RE.sub(_phone_sub, masked)

    for item in sorted((p for p in (known_pii or []) if p), key=len, reverse=True):
        pattern = re.compile(re.escape(item), re.I)
        masked = pattern.sub(lambda m: _add("PII", m.group(0)), masked)

    return masked, pii_map


def restore_pii(text: str, pii_map: dict[str, str] | None) -> str:
    """Restore in-memory PII placeholders back to real values locally."""
    if not text or not pii_map:
        return text
    restored = text
    for placeholder, real_val in pii_map.items():
        restored = restored.replace(placeholder, real_val)
    return restored


def sg_dialect(dialect: str | None) -> str | None:
    """Map a SQLAlchemy dialect name to its sqlglot dialect name."""
    return SQLGLOT_DIALECTS.get(dialect or "", dialect)


def _check_tables_and_secrets(
    stmt: exp.Expression,
    catalog: "Catalog | None",
    allowed_schema: str | None,
) -> str | None:
    """Enforce catalog-only tables, block system schemas/tables, and block secret columns everywhere."""
    cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE) if cte.alias_or_name}
    allowed_tables = {k.lower(): k for k in catalog.keys()} if catalog is not None else None
    alias_to_table: dict[str, str] = {}
    referenced_tables: list[str] = []

    for tbl in stmt.find_all(exp.Table):
        tname = (tbl.name or "").lower()
        tschema = (tbl.db or "").lower()
        if tschema in SYSTEM_SCHEMAS:
            return f"Access to system schema '{tbl.db}' is not allowed."
        if tschema and (allowed_schema is None or tschema != allowed_schema.lower()):
            return f"Access to schema '{tbl.db}' is not allowed."
        if not tschema and tname in cte_names:
            continue
        if tname in SYSTEM_TABLES_EXACT or tname.startswith(SYSTEM_TABLE_PREFIXES):
            return f"Access to system table '{tbl.name}' is not allowed."
        if allowed_tables is not None and tname not in allowed_tables:
            return f"Table '{tbl.name}' is not in the allowed catalog."
        referenced_tables.append(tname)
        alias_to_table[tname] = tname
        if tbl.alias:
            alias_to_table[tbl.alias.lower()] = tname

    for col in stmt.find_all(exp.Column):
        if col.name and is_secret_column(col.name):
            return f"Access to secret column '{col.name}' is not allowed."

    if catalog is not None and allowed_tables is not None:
        for star in stmt.find_all(exp.Star):
            if isinstance(star.parent, exp.Count):
                continue
            star_tbl = alias_to_table.get(star.table.lower()) if getattr(star, "table", None) else None
            tables_to_check = [star_tbl] if star_tbl else referenced_tables
            for tname in tables_to_check:
                cat_key = allowed_tables.get(tname)
                if not cat_key:
                    continue
                for col_name in catalog[cat_key].get("columns", {}):
                    if is_secret_column(col_name):
                        return f"SELECT * is not allowed on table '{cat_key}' containing secret column '{col_name}'."
    return None


def validate_read_only_sql(
    sql: str,
    dialect: str | None = None,
    catalog: "Catalog | None" = None,
    allowed_schema: str | None = None,
) -> str | None:
    """Validate via sqlglot that SQL is a single read-only SELECT on allowed catalog tables with no secrets."""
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

    return _check_tables_and_secrets(stmt, catalog=catalog, allowed_schema=allowed_schema)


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
            llm_masked.add(col_lower)
            continue

        uncertain = False
        for node in root.walk():
            if isinstance(node.expression, exp.Star) or node.name == "*":
                uncertain = True
                continue
            if not node.downstream and isinstance(node.expression, exp.Table):
                src_col = node.name.split(".")[-1]
                src_table = node.expression.name
                if not src_col:
                    uncertain = True
                elif is_secret_column(src_col):
                    terminal_masked.add(col_lower)
                    llm_masked.add(col_lower)
                elif is_pii_column(src_col, table_name=src_table):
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


_SECRET_TOKEN_RE = re.compile(r"\b(?:gsk|lsv2|sk|pk)_[A-Za-z0-9_-]+\b")


def mask_error(err: str, max_len: int | None = 300) -> str:
    """Redact literals, API keys, emails, phones, and row values from error messages."""
    if not err:
        return err
    redacted = _SECRET_TOKEN_RE.sub("***", err)
    redacted = _EMAIL_RE.sub("***", redacted)
    redacted = _PHONE_RE.sub(lambda m: m.group(0) if _DATE_ISO_RE.match(m.group(0).strip()) or sum(c.isdigit() for c in m.group(0)) < 8 else "***", redacted)
    redacted = re.sub(r"'[^']*'", "'***'", redacted)
    redacted = re.sub(r"Key \([^)]+\)=\([^)]+\)", "Key (***)=(***)", redacted, flags=re.I)
    return redacted if max_len is None else redacted[:max_len]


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
