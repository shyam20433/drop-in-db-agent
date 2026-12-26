"""Database discovery (.env / SQLite), read-only engines, and LLM selection."""
import hashlib
import os
import re
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, make_url

MODEL = os.getenv("MODEL", "qwen2.5:7b")
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
IGNORE = {"node_modules", "venv", ".venv", ".git", HERE.name}
SYSTEM_TABLES = ("adonis_", "knex_", "django_", "flyway_", "_prisma", "sqlite_")

DIALECT_MAP = {
    "pg": "postgresql",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "psycopg": "postgresql",
    "psycopg2": "postgresql",
    "cockroach": "postgresql",
    "cockroachdb": "postgresql",
    "mysql": "mysql+pymysql",
    "mysql2": "mysql+pymysql",
    "mariadb": "mysql+pymysql",
    "mssql": "mssql+pyodbc",
    "sqlserver": "mssql+pyodbc",
    "sql_server": "mssql+pyodbc",
    "oracle": "oracle+oracledb",
    "oracledb": "oracle+oracledb",
    "sqlite": "sqlite",
    "sqlite3": "sqlite",
    "better-sqlite3": "sqlite",
}

PORT_DIALECTS = {
    "5432": "postgresql",
    "3306": "mysql+pymysql",
    "1433": "mssql+pyodbc",
    "1521": "oracle+oracledb",
}

ENV_PREFIXES = (
    ("DB_", None),
    ("DATABASE_", None),
    ("POSTGRES_", "postgresql"),
    ("POSTGRESQL_", "postgresql"),
    ("PG_", "postgresql"),
    ("MYSQL_", "mysql+pymysql"),
    ("MARIADB_", "mysql+pymysql"),
    ("MSSQL_", "mssql+pyodbc"),
    ("SQLSERVER_", "mssql+pyodbc"),
    ("ORACLE_", "oracle+oracledb"),
    ("SQLITE_", "sqlite"),
)


def create_ro_engine(url: str):
    """Create a SQLAlchemy engine, opening SQLite databases in read-only mode."""
    parsed = make_url(url)
    if parsed.get_backend_name() == "sqlite":
        db_path = parsed.database
        if db_path and db_path != ":memory:":
            ro_uri = f"file:{Path(db_path).as_posix()}?mode=ro&uri=true"
            url = f"sqlite:///{ro_uri}"
        engine = create_engine(url, connect_args={"uri": True} if db_path and db_path != ":memory:" else {})

        @event.listens_for(engine, "connect")
        def _set_sqlite_ro(dbapi_conn, _record):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA query_only = ON")
            cur.close()

        return engine
    return create_engine(url)


def read_env(path: Path) -> dict[str, str]:
    """Parse KEY=value lines from a .env file into a dictionary."""
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
    except OSError:
        return values
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value[:1] in ('"', "'"):
            value = value[1:].split(value[0])[0]
        else:
            value = value.split(" #")[0].strip()
        values[key.replace("export ", "").strip().upper()] = value
    return values


def _resolve_driver(kind: str, default: str | None, port: str | None) -> str | None:
    """Map a dialect/connection string or port to a SQLAlchemy driver."""
    if kind in DIALECT_MAP:
        return DIALECT_MAP[kind]
    for token, drv in DIALECT_MAP.items():
        if len(token) > 2 and token in kind:
            return drv
    return default or PORT_DIALECTS.get(port or "")


def databases_from_env(env_file: Path) -> list[tuple[str, str | None]]:
    """Return (url, schema) pairs described by one .env file."""
    env = read_env(env_file)
    schema = env.get("DB_SCHEMA") or env.get("DATABASE_SCHEMA")
    found: list[tuple[str, str | None]] = []

    url_prefixes = {
        "postgres://": "postgresql://",
        "postgresql://": "postgresql://",
        "mysql://": "mysql+pymysql://",
        "mariadb://": "mysql+pymysql://",
        "mssql://": "mssql+pyodbc://",
        "sqlserver://": "mssql+pyodbc://",
        "oracle://": "oracle+oracledb://",
    }

    for key, value in env.items():
        matched_prefix = next((p for p in url_prefixes if value.startswith(p)), None)
        if matched_prefix:
            found.append((url_prefixes[matched_prefix] + value.split("://", 1)[1], schema))
        elif value.startswith(("sqlite:", "mysql+", "postgresql+", "mssql+", "oracle+")):
            found.append((value, schema))
        elif re.search(r"DB|DATABASE|SQLITE", key) and value.lower().endswith((".db", ".sqlite", ".sqlite3")):
            file = (env_file.parent / value).resolve()
            if file.exists():
                found.append((f"sqlite:///{file.as_posix()}", None))

    if found:
        return found

    for prefix, default in ENV_PREFIXES:
        def get(*names: str) -> str | None:
            return next((env[prefix + n] for n in names if env.get(prefix + n)), None)

        name = get("NAME", "DATABASE", "DB", "DB_NAME", "FILE", "PATH", "FILENAME")
        kind = (get("TYPE", "DIALECT", "CONNECTION", "DRIVER", "CLIENT", "ENGINE") or "").lower()
        port = get("PORT")
        driver = _resolve_driver(kind, default, port)

        if driver == "sqlite" and name:
            file = (env_file.parent / name).resolve()
            if file.exists():
                found.append((f"sqlite:///{file.as_posix()}", None))
                break
        elif name and driver:
            url = URL.create(
                driver,
                username=get("USER", "USERNAME", "UID"),
                password=get("PASSWORD", "PASS", "PWD"),
                host=get("HOST", "HOSTNAME", "SERVER") or "localhost",
                port=int(port) if port and port.isdigit() else None,
                database=name,
            )
            found.append((url.render_as_string(hide_password=False), schema))
            break
    return found


def walk(wanted):
    """Walk PROJECT directory skipping ignored folders."""
    for root, dirs, files in os.walk(PROJECT):
        dirs[:] = [d for d in dirs if d not in IGNORE]
        yield from (Path(root) / f for f in files if wanted(f))


def find_databases() -> list[dict]:
    """Return all discovered databases as [{"name": label, "url": url, "schema": schema}]."""
    if os.getenv("DATABASE_URL"):
        return [{"name": "default", "url": os.getenv("DATABASE_URL"), "schema": os.getenv("DB_SCHEMA")}]

    found: dict[tuple[str, str | None], str] = {}
    local_env = HERE / ".env"
    if local_env.exists():
        local_dbs = databases_from_env(local_env)
        if len(local_dbs) == 1:
            u, s = local_dbs[0]
            return [{"name": Path(make_url(u).database or "db").stem, "url": u, "schema": s}]
        for url, schema in local_dbs:
            found.setdefault((url, schema), f"{HERE.name}/.env")

    for env_file in walk(lambda f: f == ".env"):
        for url, schema in databases_from_env(env_file):
            found.setdefault((url, schema), env_file.relative_to(PROJECT).as_posix())
    if not found:
        for file in walk(lambda f: f.lower().endswith((".db", ".sqlite", ".sqlite3"))):
            found[(f"sqlite:///{file.as_posix()}", None)] = file.relative_to(PROJECT).as_posix()

    if not found:
        raise SystemExit(f"No database found in {PROJECT}. Set DATABASE_URL.")
    return [{"name": label, "url": url, "schema": schema} for (url, schema), label in found.items()]


def find_database() -> tuple[str, str | None]:
    """Return a single (url, schema), prompting if multiple databases are found."""
    dbs = find_databases()
    if len(dbs) == 1:
        return dbs[0]["url"], dbs[0]["schema"]
    for number, db in enumerate(dbs, 1):
        print(f"{number}. {db['name']}")
    chosen = dbs[int(input("Which database? Type its number: ")) - 1]
    return chosen["url"], chosen["schema"]


def catalog_path(url: str, schema: str | None) -> Path:
    """Return the unique catalog JSON path for a database URL and schema."""
    name = Path(make_url(url).database or "db").stem
    tag = hashlib.sha1(f"{url}|{schema}".encode()).hexdigest()[:6]
    return HERE / f"catalog_{name}_{tag}.json"


def _pick_ollama_model(preferred: str) -> str:
    """Return preferred Ollama model if installed, else best local chat model."""
    try:
        import ollama
        resp = ollama.list()
        models = [getattr(m, "model", None) or m.get("name") for m in getattr(resp, "models", [])]
        models = [m for m in models if m]
    except Exception:
        return preferred
    if not models or preferred in models:
        return preferred
    chat_models = [m for m in models if "embed" not in m.lower() and "safeguard" not in m.lower()]
    return chat_models[0] if chat_models else models[0]


def _pick_groq_model(api_key: str, preferred: str = "openai/gpt-oss-20b") -> str:
    """Return preferred Groq model if accessible, else best available chat model."""
    try:
        from groq import Groq
        models = [m.id for m in Groq(api_key=api_key).models.list().data if getattr(m, "id", None)]
    except Exception:
        return preferred
    if not models:
        return preferred
    skip = ("whisper", "tts", "guard", "safeguard", "orpheus", "embed")
    chat_models = [m for m in models if not any(s in m.lower() for s in skip)]
    pool = chat_models or models
    for candidate in (
        preferred,
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "qwen/qwen3-32b",
        "llama-3.1-8b-instant",
    ):
        if candidate in pool:
            return candidate
    return pool[0]


def get_llm():
    """Return Groq ChatModel if GROQ_API_KEY is set (unless LOCAL_ONLY=true), else local Ollama."""
    own = HERE / ".env"
    settings = read_env(own) if own.exists() else {}
    local_only = (os.getenv("LOCAL_ONLY") or settings.get("LOCAL_ONLY") or "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    key = None if local_only else (os.getenv("GROQ_API_KEY") or settings.get("GROQ_API_KEY"))
    if key:
        from langchain_groq import ChatGroq
        configured = os.getenv("GROQ_MODEL") or settings.get("GROQ_MODEL")
        model = configured or _pick_groq_model(key)
        print("Using Groq:", model)
        return ChatGroq(model=model, api_key=key, temperature=0)

    from langchain_ollama import ChatOllama
    configured = os.getenv("OLLAMA_MODEL") or os.getenv("MODEL") or settings.get("OLLAMA_MODEL") or settings.get("MODEL")
    model = configured or _pick_ollama_model(MODEL)
    print("Using Ollama:", model)
    return ChatOllama(model=model, temperature=0)


def structured_llm(llm, schema):
    """Wrap with_structured_output with a json_mode fallback for Groq tool-name prefix quirks."""
    primary = llm.with_structured_output(schema)

    class _Runner:
        def invoke(_, prompt: str):
            try:
                return primary.invoke(prompt)
            except Exception:
                if type(llm).__name__ == "ChatGroq":
                    fallback = llm.with_structured_output(schema, method="json_mode")
                    fields = ", ".join(schema.model_fields.keys())
                    return fallback.invoke(
                        f"{prompt}\n\nRespond ONLY with a valid JSON object containing keys: {fields}."
                    )
                raise

    return _Runner()
