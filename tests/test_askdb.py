"""Pytest suite for .env discovery, SQL safety, masking, retries, and profiling."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

import db_utils
from agents.finder_agent import FinderResult, confirm_column_meaning
from agents.profiler_agent import (
    Column,
    TableInfo,
    load_sql_cache,
    profile,
    sample_rows,
    save_confirmed_sql,
    sql_cache_path,
)
from agents.router_agent import RouterResult, ask_multi_db
from agents.sql_writer_agent import SQLResult
from agents.state import MAX_RETRIES
from db_utils import create_ro_engine, databases_from_env, find_database, get_llm, read_env
from safety import mask_error, mask_sql_literals, validate_read_only_sql
from workflow import build_workflow


# ---------------------------------------------------------------------------
# 1. .env Discovery & Config Tests
# ---------------------------------------------------------------------------

def test_read_env_parsing_and_missing_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "export DB_HOST='localhost' # inline\n"
        'DB_NAME="order_db"\n'
        "DB_PORT=5432 # port\n",
        encoding="utf-8",
    )
    parsed = read_env(env_file)
    assert parsed["DB_HOST"] == "localhost"
    assert parsed["DB_NAME"] == "order_db"
    assert parsed["DB_PORT"] == "5432"
    assert read_env(tmp_path / "does_not_exist.env") == {}


@pytest.mark.parametrize(
    "content,expected_prefix",
    [
        (
            "DB_CONNECTION=pg\nPG_HOST=127.0.0.1\nPG_PORT=5432\nPG_USER=postgres\nPG_PASSWORD=pw\nPG_DB_NAME=order_db\n",
            "postgresql://postgres:pw@127.0.0.1:5432/order_db",
        ),
        (
            "DATABASE_URL=mysql://root:pw@localhost:3306/shop\n",
            "mysql+pymysql://root:pw@localhost:3306/shop",
        ),
        (
            "DB_URL=mariadb://user:pw@localhost:3306/app\n",
            "mysql+pymysql://user:pw@localhost:3306/app",
        ),
        (
            "MSSQL_HOST=db.local\nMSSQL_PORT=1433\nMSSQL_USER=sa\nMSSQL_PASS=pw\nMSSQL_DATABASE=erp\n",
            "mssql+pyodbc://sa:pw@db.local:1433/erp",
        ),
        (
            "ORACLE_HOST=ora\nORACLE_PORT=1521\nORACLE_USER=hr\nORACLE_PWD=pw\nORACLE_NAME=orcl\n",
            "oracle+oracledb://hr:pw@ora:1521/orcl",
        ),
    ],
)
def test_databases_from_env_dialects(tmp_path, content, expected_prefix):
    env_file = tmp_path / ".env"
    env_file.write_text(content, encoding="utf-8")
    res = databases_from_env(env_file)
    assert len(res) == 1
    assert res[0][0] == expected_prefix


def test_databases_from_env_sqlite_file(tmp_path):
    db_file = tmp_path / "local.db"
    db_file.write_bytes(b"")
    env_file = tmp_path / ".env"
    env_file.write_text("SQLITE_FILE=local.db\n", encoding="utf-8")
    res = databases_from_env(env_file)
    assert len(res) == 1
    assert res[0][0] == f"sqlite:///{db_file.resolve().as_posix()}"


def test_find_database_priority_and_local_only(tmp_path, monkeypatch):
    here = tmp_path / "askdb"
    here.mkdir()
    local_db = tmp_path / "app.sqlite"
    local_db.write_bytes(b"")
    (here / ".env").write_text("PG_HOST=127.0.0.1\nPG_USER=u\nPG_PASSWORD=p\nPG_DB_NAME=mydb\n", encoding="utf-8")

    monkeypatch.setattr(db_utils, "HERE", here)
    monkeypatch.setattr(db_utils, "PROJECT", tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    url, schema = find_database()
    assert url == "postgresql://u:p@127.0.0.1/mydb"
    assert schema is None

    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    url_env, _ = find_database()
    assert url_env == "sqlite:///:memory:"

    # LOCAL_ONLY=true forces Ollama even with GROQ_API_KEY
    monkeypatch.setenv("LOCAL_ONLY", "true")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_key")
    llm = get_llm()
    assert type(llm).__name__ == "ChatOllama"


# ---------------------------------------------------------------------------
# 2. SQL Safety & Read-Only SQLite Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sql",
    [
        "SELECT id, status FROM orders",
        "SELECT REPLACE(status, 'update', 'done') FROM orders WHERE note = 'delete me'",
        "WITH recent AS (SELECT id FROM orders) SELECT * FROM recent",
        "SELECT id FROM orders UNION SELECT id FROM carts",
    ],
)
def test_sqlglot_allows_safe_select(sql):
    assert validate_read_only_sql(sql, "postgresql") is None


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DROP TABLE orders",
        "DELETE FROM orders WHERE id = 1",
        "INSERT INTO orders (id) VALUES (1)",
        "UPDATE orders SET status = 'x'",
        "SELECT * INTO backup_orders FROM orders",
        "SELECT pg_sleep(5)",
        "SELECT lo_import('/etc/passwd')",
        "SELECT 1; SELECT 2",
        "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
    ],
)
def test_sqlglot_blocks_unsafe_sql(sql):
    assert validate_read_only_sql(sql, "postgresql") is not None


def test_sqlite_ro_engine_blocks_writes(tmp_path):
    db_file = tmp_path / "ro.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE items (id INT, name TEXT)"))
        con.execute(text("INSERT INTO items VALUES (1, 'Book')"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    with pytest.raises(OperationalError):
        with ro.begin() as con:
            con.execute(text("INSERT INTO items VALUES (2, 'Pen')"))
    ro.dispose()


# ---------------------------------------------------------------------------
# 3. Masking Tests (Samples, Aliases, SQL Literals, Errors)
# ---------------------------------------------------------------------------

def test_masking_samples_aliases_literals_and_errors(tmp_path):
    db_file = tmp_path / "mask.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE users (id INT, customer_name TEXT, phone TEXT, password TEXT, email TEXT)"))
        con.execute(
            text("INSERT INTO users VALUES (1, :n, :p, :pw, :em)"),
            {"n": "Alice", "p": "9876543210", "pw": "s3cr3t", "em": "alice@example.com"},
        )
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")

    # sample_rows masks PII + secrets
    samples = sample_rows(ro, "users")
    assert samples[0]["customer_name"] == "***"
    assert samples[0]["phone"] == "***"
    assert samples[0]["password"] == "***"
    assert samples[0]["email"] == "***"

    # Literal & error masking
    masked_sql = mask_sql_literals("SELECT id FROM users WHERE email = 'alice@example.com'", "sqlite")
    assert "alice@example.com" not in masked_sql
    assert "***" in masked_sql

    masked_err = mask_error("duplicate key value: Key (email)=(alice@example.com) already exists 'secret'")
    assert "alice@example.com" not in masked_err
    assert "'secret'" not in masked_err

    # End-to-end alias tracing: phone AS contact, customer_name AS display_name, password AS secret_code
    seen_prompts = []

    class FakeLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is TableInfo:
                        return TableInfo(description="Users", columns=[Column(name="id", meaning="ID", sure=True)])
                    if schema is FinderResult:
                        return FinderResult(needs_clarification=False, tables=["users"])
                    if schema is SQLResult:
                        return SQLResult(
                            sql="SELECT customer_name AS display_name, phone AS contact "
                            "FROM users WHERE email = 'alice@example.com'"
                        )
            return Runner()

        def invoke(self, prompt):
            seen_prompts.append(prompt)
            return SimpleNamespace(content="Returned 1 user record.")

    app = build_workflow(FakeLLM(), ro, tmp_path / "cat.json")
    res = app.invoke({"question": "show alice", "refresh": False})
    ro.dispose()

    # Terminal shows name, LLM never sees PII or literals
    assert res["rows"][0]["display_name"] == "Alice"
    assert "Alice" in res["answer"]

    # LLM never sees PII, secrets, or SQL string literals
    for prompt in seen_prompts:
        assert "Alice" not in prompt
        assert "9876543210" not in prompt
        assert "s3cr3t" not in prompt
        assert "alice@example.com" not in prompt


# ---------------------------------------------------------------------------
# 4. Retries, Incremental Profiling & Schema-Change Detection
# ---------------------------------------------------------------------------

def test_sql_retry_succeeds_and_exhausts(tmp_path):
    db_file = tmp_path / "retry.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE orders (id INT, total FLOAT)"))
        con.execute(text("INSERT INTO orders VALUES (1, 50.0)"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    cat_file = tmp_path / "cat.json"

    attempts = {"n": 0}

    class RetryLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is TableInfo:
                        return TableInfo(description="Orders", columns=[Column(name="id", meaning="ID", sure=True)])
                    if schema is FinderResult:
                        return FinderResult(needs_clarification=False, tables=["orders"])
                    if schema is SQLResult:
                        attempts["n"] += 1
                        if attempts["n"] == 1:
                            return SQLResult(sql="SELECT bad_col FROM orders")
                        return SQLResult(sql="SELECT COUNT(*) AS cnt FROM orders")
            return Runner()

        def invoke(self, prompt):
            return SimpleNamespace(content="Counted 1 order.")

    app = build_workflow(RetryLLM(), ro, cat_file)
    res = app.invoke({"question": "how many orders?", "refresh": False})
    assert attempts["n"] == 2
    assert res["retries"] == 1
    assert res["rows"] == [{"cnt": 1}]

    # Exhausting MAX_RETRIES
    class AlwaysFailLLM(RetryLLM):
        def with_structured_output(self, schema):
            base = super().with_structured_output(schema)

            class Runner:
                def invoke(_, prompt):
                    if schema is SQLResult:
                        return SQLResult(sql="SELECT missing_col FROM orders")
                    return base.invoke(prompt)

            return Runner()

    app_fail = build_workflow(AlwaysFailLLM(), ro, cat_file)
    res_fail = app_fail.invoke({"question": "how many orders?", "refresh": False})
    ro.dispose()
    assert res_fail["retries"] == MAX_RETRIES
    assert res_fail["sql_error"] is not None
    assert "Could not run query" in res_fail["answer"]


def test_incremental_save_and_schema_change_reprofile(tmp_path):
    db_file = tmp_path / "schema.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE a (id INT)"))
        con.execute(text("CREATE TABLE b (id INT)"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    cat_file = tmp_path / "cat.json"

    class FlakyLLM:
        def invoke(_, prompt):
            if "Table: b" in prompt:
                raise RuntimeError("boom")
            return TableInfo(description="Table a", columns=[Column(name="id", meaning="ID", sure=True)])

    cat = profile(ro, FlakyLLM(), cat_file)
    assert "a" in cat and "b" in cat
    assert cat["a"]["description"] == "Table a"
    assert "profiling failed" in cat["b"]["description"]

    # Alter table b and run graph -> only b is re-profiled
    ro.dispose()
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("ALTER TABLE b ADD COLUMN status TEXT"))
    rw.dispose()

    profiled = []

    class TrackLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is TableInfo:
                        profiled.append(prompt.split("Table: ")[1].splitlines()[0])
                        return TableInfo(description="Table b", columns=[Column(name="id", meaning="ID", sure=True)])
                    if schema is FinderResult:
                        return FinderResult(needs_clarification=False, tables=["a"])
                    if schema is SQLResult:
                        return SQLResult(sql="SELECT COUNT(*) AS cnt FROM a")
            return Runner()

        def invoke(self, prompt):
            return SimpleNamespace(content="Done.")

    ro2 = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    app = build_workflow(TrackLLM(), ro2, cat_file)
    app.invoke({"question": "count a", "refresh": False})
    ro2.dispose()
    assert profiled == ["b"]


# ---------------------------------------------------------------------------
# 5. Phase 3: Router, Memory, Result Checker, Column Confirm & SQL Cache
# ---------------------------------------------------------------------------

def test_multi_db_router_single_and_cross_service(tmp_path):

    db1 = tmp_path / "orders.db"
    db2 = tmp_path / "payments.db"
    for path, ddl in [
        (db1, "CREATE TABLE orders (id INT, total FLOAT); INSERT INTO orders VALUES (1, 100.0);"),
        (db2, "CREATE TABLE payments (id INT, amount FLOAT); INSERT INTO payments VALUES (1, 100.0);"),
    ]:
        rw = create_engine(f"sqlite:///{path.as_posix()}")
        with rw.begin() as con:
            for s in ddl.split(";"):
                if s.strip():
                    con.execute(text(s))
        rw.dispose()

    e1 = create_ro_engine(f"sqlite:///{db1.as_posix()}")
    e2 = create_ro_engine(f"sqlite:///{db2.as_posix()}")

    class MultiLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is RouterResult:
                        if "across services" in prompt:
                            return RouterResult(databases=["orders_db", "payments_db"])
                        return RouterResult(databases=["orders_db"])
                    if schema is TableInfo:
                        return TableInfo(description="Table", columns=[Column(name="id", meaning="ID", sure=True)])
                    if schema is FinderResult:
                        tbl = "orders" if "orders" in prompt else "payments"
                        return FinderResult(needs_clarification=False, tables=[tbl])
                    if schema is SQLResult:
                        if "payments" in prompt:
                            return SQLResult(sql="SELECT COUNT(*) AS cnt FROM payments")
                        return SQLResult(sql="SELECT COUNT(*) AS cnt FROM orders")
                    return None
            return Runner()

        def invoke(self, _prompt):
            return SimpleNamespace(content="Counted 1 record.")

    llm = MultiLLM()
    entries = [
        {"name": "orders_db", "engine": e1, "schema": None, "cat_file": tmp_path / "cat1.json", "app": build_workflow(llm, e1, tmp_path / "cat1.json")},
        {"name": "payments_db", "engine": e2, "schema": None, "cat_file": tmp_path / "cat2.json", "app": build_workflow(llm, e2, tmp_path / "cat2.json")},
    ]

    single = ask_multi_db(llm, entries, "count orders")
    assert single["database"] == "orders_db"
    assert single["rows"] == [{"cnt": 1}]

    cross = ask_multi_db(llm, entries, "count across services")
    assert cross["row_count"] == 2
    assert {r["_database"] for r in cross["rows"]} == {"orders_db", "payments_db"}
    e1.dispose()
    e2.dispose()


def test_conversation_memory_and_result_checker(tmp_path):
    db_file = tmp_path / "mem.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE orders (id INT, total FLOAT)"))
        con.execute(text("CREATE TABLE order_items (id INT, order_id INT, qty INT)"))
        con.execute(text("INSERT INTO orders VALUES (1, 100.0)"))
        con.execute(text("INSERT INTO order_items VALUES (1, 1, 2), (2, 1, 3)"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    seen_history = []
    sql_calls = {"n": 0}

    class MemCheckLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is TableInfo:
                        return TableInfo(description="Table", columns=[Column(name="id", meaning="ID", sure=True)])
                    if schema is FinderResult:
                        if "Recent conversation:" in prompt:
                            seen_history.append(prompt)
                        return FinderResult(needs_clarification=False, tables=["orders", "order_items"])
                    if schema is SQLResult:
                        sql_calls["n"] += 1
                        if sql_calls["n"] == 1:
                            # Triggers Result Checker: JOIN + SUM without GROUP BY
                            return SQLResult(sql="SELECT SUM(o.total) AS total FROM orders o JOIN order_items oi ON oi.order_id = o.id")
                        return SQLResult(sql="SELECT SUM(total) AS total FROM orders")
                    return None
            return Runner()

        def invoke(self, _prompt):
            return SimpleNamespace(content="Total is 100.")

    app = build_workflow(MemCheckLLM(), ro, tmp_path / "cat.json")
    res = app.invoke(
        {
            "question": "and last month?",
            "history": [{"question": "total revenue?", "tables": ["orders"], "row_count": 1}],
            "refresh": False,
        }
    )
    ro.dispose()
    assert seen_history, "Expected conversation history in prompt"
    assert sql_calls["n"] == 2
    assert res["check_retries"] == 1
    assert res["rows"] == [{"total": 100.0}]


def test_unsure_column_confirm_and_sql_cache_invalidation(tmp_path):

    db_file = tmp_path / "cache.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE orders (id INT, saga_step TEXT)"))
        con.execute(text("INSERT INTO orders VALUES (1, 'DONE')"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    cat_file = tmp_path / "catalog_cache.json"
    calls = {"sql": 0}

    class ConfirmLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is TableInfo:
                        return TableInfo(
                            description="Orders",
                            columns=[
                                Column(name="id", meaning="Order ID", sure=True),
                                Column(name="saga_step", meaning="step", sure=False),
                            ],
                        )
                    if schema is FinderResult:
                        return FinderResult(
                            needs_clarification=False,
                            tables=["orders"],
                            unsure_columns=["orders.saga_step"],
                        )
                    if schema is SQLResult:
                        calls["sql"] += 1
                        return SQLResult(sql="SELECT saga_step FROM orders")
                    return None
            return Runner()

        def invoke(self, _prompt):
            return SimpleNamespace(content="Saga step is DONE.")

    app = build_workflow(ConfirmLLM(), ro, cat_file)

    # 1. Asks once about unsure column orders.saga_step
    r1 = app.invoke({"question": "show saga_step", "refresh": False})
    assert r1["pending_column"] == "orders.saga_step"
    assert "saga_step" in r1["clarification"]

    # 2. Save confirmation -> no longer asks, runs SQL
    confirm_column_meaning(cat_file, "orders.saga_step", "Current saga workflow state")
    r2 = app.invoke({"question": "show saga_step", "refresh": False})
    assert r2.get("pending_column") is None
    assert calls["sql"] == 1
    assert r2["rows"] == [{"saga_step": "DONE"}]

    # 3. Cache confirmed SQL -> next identical question skips SQL Writer
    cache_file = sql_cache_path(cat_file)
    save_confirmed_sql(cache_file, r2["schema_hash"], "show saga_step", ["orders"], r2["sql"])
    r3 = app.invoke({"question": "show saga_step", "refresh": False})
    assert r3["from_cache"] is True
    assert calls["sql"] == 1

    # 4. Schema change drops SQL cache
    ro.dispose()
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("ALTER TABLE orders ADD COLUMN note TEXT"))
    rw.dispose()

    ro2 = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    app2 = build_workflow(ConfirmLLM(), ro2, cat_file)
    r4 = app2.invoke({"question": "show saga_step", "refresh": False})
    ro2.dispose()
    assert r4["from_cache"] is False
    assert calls["sql"] == 2
    assert load_sql_cache(cache_file, r4["schema_hash"])["entries"] == {}


# ---------------------------------------------------------------------------
# 6. TDD Failing Tests for Items 1-5
# ---------------------------------------------------------------------------

def test_word_part_sensitive_matching(tmp_path):
    from safety import serialize_row

    row = {
        "shipping_cost": 25.0,
        "passenger_count": 4,
        "opinion": "great",
        "pin": "1234",
        "user_pin": "5678",
        "phone": "9876543210",
    }
    llm_row = serialize_row(row, secrets_only=False)
    assert llm_row["shipping_cost"] == 25.0
    assert llm_row["passenger_count"] == 4
    assert llm_row["opinion"] == "great"
    assert llm_row["pin"] == "***"
    assert llm_row["user_pin"] == "***"
    assert llm_row["phone"] == "***"

    term_row = serialize_row(row, secrets_only=True)
    assert term_row["shipping_cost"] == 25.0
    assert term_row["passenger_count"] == 4
    assert term_row["opinion"] == "great"
    assert term_row["pin"] == "***"
    assert term_row["user_pin"] == "***"


def test_masking_union_cte_and_uncertain_lineage(tmp_path):
    from agents.sql_writer_agent import make_execute_sql_node

    db_file = tmp_path / "lineage.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE users (id INT, phone TEXT, city TEXT)"))
        con.execute(text("CREATE TABLE restaurants (id INT, name TEXT)"))
        con.execute(text("INSERT INTO users VALUES (1, '9876543210', 'Chennai')"))
        con.execute(text("INSERT INTO restaurants VALUES (1, 'Spice Hub')"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    exec_node = make_execute_sql_node(ro)

    # 1. CTE column list alias: contact_info -> phone
    r_cte = exec_node({"sql": "WITH cte(contact_info) AS (SELECT phone FROM users) SELECT contact_info FROM cte"})
    assert r_cte["llm_rows"][0]["contact_info"] == "***"

    # 2. UNION leak: branch 1 is safe (restaurants.name), branch 2 is sensitive (users.phone)
    r_union = exec_node({
        "sql": "SELECT name AS label FROM restaurants UNION ALL SELECT phone AS label FROM users"
    })
    assert all(row["label"] == "***" for row in r_union["llm_rows"])

    # 3. Uncertain source via SELECT * in CTE -> mask from LLM
    r_star = exec_node({"sql": "WITH cte AS (SELECT * FROM users) SELECT city FROM cte"})
    assert r_star["llm_rows"][0]["city"] == "***"
    ro.dispose()


def test_sum_join_check_only_flags_real_one_to_many():
    from agents.checker_agent import check_result_heuristics

    catalog = {
        "orders": {
            "columns": {"id": {"type": "INT"}, "total_amount": {"type": "FLOAT"}},
            "schema": {"columns": {"id": "INT", "total_amount": "FLOAT"}, "foreign_keys": []},
        },
        "order_items": {
            "columns": {"id": {"type": "INT"}, "order_id": {"type": "INT"}, "subtotal": {"type": "FLOAT"}},
            "schema": {
                "columns": {"id": "INT", "order_id": "INT", "subtotal": "FLOAT"},
                "foreign_keys": ["['order_id'] -> orders['id']"],
            },
        },
    }

    # Summing the MANY side (order_items.subtotal) is valid -> should NOT flag
    ok_sql = "SELECT SUM(oi.subtotal) AS rev FROM orders o JOIN order_items oi ON oi.order_id = o.id"
    assert check_result_heuristics(ok_sql, 1, "sqlite", catalog=catalog) is None

    # Summing the ONE side (orders.total_amount) across a 1-to-many join -> MUST flag
    dup_sql = "SELECT SUM(o.total_amount) AS rev FROM orders o JOIN order_items oi ON oi.order_id = o.id"
    assert check_result_heuristics(dup_sql, 1, "sqlite", catalog=catalog) is not None


def test_sql_writer_has_today_date_and_no_cache_for_relative_dates(tmp_path):
    from datetime import date
    from agents.sql_writer_agent import make_sql_writer_node

    captured = []

    class CaptureLLM:
        def with_structured_output(self, _schema):
            class Runner:
                def invoke(_, prompt):
                    captured.append(prompt)
                    return SQLResult(sql="SELECT COUNT(*) FROM orders")
            return Runner()

    node = make_sql_writer_node(CaptureLLM(), "sqlite")
    node({"question": "orders today?", "table_context": "Table: orders", "history": []})
    assert date.today().isoformat() in captured[0]

    # Relative/hardcoded date SQL must not be cached
    cache_file = tmp_path / "sql_cache_test.json"
    saved = save_confirmed_sql(
        cache_file,
        "hash1",
        "orders last month?",
        ["orders"],
        "SELECT COUNT(*) FROM orders WHERE created_at >= DATE('now', '-1 month')",
    )
    assert saved is False
    assert load_sql_cache(cache_file, "hash1")["entries"] == {}


def test_multi_db_column_confirmation_saves_to_correct_db(tmp_path):
    db1 = tmp_path / "orders.db"
    db2 = tmp_path / "payments.db"
    for path, ddl in [
        (db1, "CREATE TABLE orders (id INT);"),
        (db2, "CREATE TABLE payments (id INT, saga_step TEXT); INSERT INTO payments VALUES (1, 'PAID');"),
    ]:
        rw = create_engine(f"sqlite:///{path.as_posix()}")
        with rw.begin() as con:
            for s in ddl.split(";"):
                if s.strip():
                    con.execute(text(s))
        rw.dispose()

    e1 = create_ro_engine(f"sqlite:///{db1.as_posix()}")
    e2 = create_ro_engine(f"sqlite:///{db2.as_posix()}")
    cat1 = tmp_path / "cat_orders.json"
    cat2 = tmp_path / "cat_payments.json"

    class MultiConfirmLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is RouterResult:
                        return RouterResult(databases=["payments_db"])
                    if schema is TableInfo:
                        if "Table: payments" in prompt:
                            return TableInfo(
                                description="Payments",
                                columns=[
                                    Column(name="id", meaning="ID", sure=True),
                                    Column(name="saga_step", meaning="step", sure=False),
                                ],
                            )
                        return TableInfo(description="Orders", columns=[Column(name="id", meaning="ID", sure=True)])
                    if schema is FinderResult:
                        if "payments" in prompt:
                            return FinderResult(needs_clarification=False, tables=["payments"], unsure_columns=["payments.saga_step"])
                        return FinderResult(needs_clarification=False, tables=["orders"])
                    if schema is SQLResult:
                        return SQLResult(sql="SELECT saga_step FROM payments")
                    return None
            return Runner()

        def invoke(self, _prompt):
            return SimpleNamespace(content="Done.")

    llm = MultiConfirmLLM()
    entries = [
        {"name": "orders_db", "engine": e1, "schema": None, "cat_file": cat1, "app": build_workflow(llm, e1, cat1)},
        {"name": "payments_db", "engine": e2, "schema": None, "cat_file": cat2, "app": build_workflow(llm, e2, cat2)},
    ]

    res = ask_multi_db(llm, entries, "show payment saga_step")
    assert res["pending_column"] == "payments.saga_step"
    assert res["pending_cat_file"] == str(cat2)
    e1.dispose()
    e2.dispose()


# ---------------------------------------------------------------------------
# 7. Security TDD Tests (Failing First)
# ---------------------------------------------------------------------------

def test_block_secret_columns_everywhere_and_star():
    catalog = {
        "users": {
            "columns": {"id": {"type": "INT"}, "password": {"type": "TEXT"}, "email": {"type": "TEXT"}},
            "schema": {"columns": {"id": "INT", "password": "TEXT", "email": "TEXT"}, "foreign_keys": []},
        },
        "orders": {
            "columns": {"id": {"type": "INT"}, "user_id": {"type": "INT"}, "total": {"type": "FLOAT"}},
            "schema": {"columns": {"id": "INT", "user_id": "INT", "total": "FLOAT"}, "foreign_keys": []},
        },
    }

    bad_queries = [
        "SELECT password FROM users",
        "SELECT id FROM users WHERE password = '123'",
        "SELECT o.id FROM orders o JOIN users u ON u.password = o.id",
        "SELECT id FROM users ORDER BY password",
        "SELECT id, COUNT(*) FROM users GROUP BY id, password HAVING password != ''",
        "SELECT * FROM users",
        "SELECT u.* FROM orders o JOIN users u ON u.id = o.user_id",
    ]
    for sql in bad_queries:
        assert validate_read_only_sql(sql, "postgresql", catalog=catalog) is not None, f"Should block: {sql}"

    # SELECT * on a table WITHOUT secret columns is still allowed
    assert validate_read_only_sql("SELECT * FROM orders", "postgresql", catalog=catalog) is None


def test_allow_only_catalog_tables_block_system_and_other_schemas():
    catalog = {
        "orders": {
            "columns": {"id": {"type": "INT"}},
            "schema": {"columns": {"id": "INT"}, "foreign_keys": []},
        }
    }

    assert validate_read_only_sql("SELECT id FROM orders", "postgresql", catalog=catalog) is None
    assert validate_read_only_sql("SELECT * FROM pg_catalog.pg_tables", "postgresql", catalog=catalog) is not None
    assert validate_read_only_sql("SELECT * FROM information_schema.tables", "postgresql", catalog=catalog) is not None
    assert validate_read_only_sql("SELECT * FROM sqlite_master", "sqlite", catalog=catalog) is not None
    assert validate_read_only_sql("SELECT * FROM other_schema.orders", "postgresql", catalog=catalog, allowed_schema="public") is not None
    assert validate_read_only_sql("SELECT * FROM secret_table", "postgresql", catalog=catalog) is not None


def test_ro_transactions_and_timeout_for_postgres_and_mysql():
    from agents.sql_writer_agent import make_execute_sql_node

    executed_sqls = []

    class FakeResult:
        def keys(self):
            return ["cnt"]

        def fetchmany(self, _n):
            return [(1,)]

    class FakeConn:
        def execute(self, stmt):
            executed_sqls.append(str(stmt))
            return FakeResult()

        def rollback(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    for dialect_name, expected_ro, expected_timeout in [
        ("postgresql", "SET TRANSACTION READ ONLY", "statement_timeout"),
        ("mysql", "SET TRANSACTION READ ONLY", "MAX_EXECUTION_TIME"),
    ]:
        executed_sqls.clear()
        fake_engine = SimpleNamespace(dialect=SimpleNamespace(name=dialect_name), connect=lambda: FakeConn())
        node = make_execute_sql_node(fake_engine, timeout_ms=5000)
        res = node({"sql": "SELECT COUNT(*) AS cnt FROM orders", "catalog": {"orders": {"columns": {"id": {"type": "INT"}}}}})
        assert res["sql_error"] is None
        assert any(expected_ro in s for s in executed_sqls)
        assert any(expected_timeout in s for s in executed_sqls)


def test_pii_placeholder_masking_and_restore_no_real_value_to_cloud_llm(tmp_path):
    db_file = tmp_path / "pii.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE users (id INT, full_name TEXT, email TEXT, phone TEXT)"))
        con.execute(text("INSERT INTO users VALUES (1, 'Alice Smith', 'alice@example.com', '9876543210')"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    cat_file = tmp_path / "cat.json"
    audit_file = tmp_path / "audit.log.jsonl"
    seen_by_llm = []

    class CloudSpyLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    seen_by_llm.append(prompt)
                    if schema is TableInfo:
                        return TableInfo(
                            description="Users",
                            columns=[
                                Column(name="id", meaning="ID", sure=True),
                                Column(name="full_name", meaning="Name", sure=True),
                                Column(name="email", meaning="Email", sure=True),
                                Column(name="phone", meaning="Phone", sure=True),
                            ],
                        )
                    if schema is FinderResult:
                        return FinderResult(needs_clarification=False, tables=["users"])
                    if schema is SQLResult:
                        # LLM uses placeholder from masked question
                        return SQLResult(sql="SELECT id, full_name FROM users WHERE email = '<EMAIL_1>' AND phone = '<PHONE_1>'")
                    return None
            return Runner()

        def invoke(self, prompt):
            seen_by_llm.append(prompt)
            return SimpleNamespace(content="Found user <EMAIL_1> (<PHONE_1>).")

    app = build_workflow(CloudSpyLLM(), ro, cat_file, audit_log_path=audit_file)
    res = app.invoke({
        "question": "Find user alice@example.com with phone 9876543210",
        "refresh": False,
    })
    ro.dispose()

    # No real email or phone ever reached any LLM call
    for prompt in seen_by_llm:
        assert "alice@example.com" not in prompt
        assert "9876543210" not in prompt

    # Real SQL ran locally and found Alice Smith, and answer restored placeholders locally
    assert res["row_count"] == 1
    assert "alice@example.com" in res["answer"]
    assert "9876543210" in res["answer"]


def test_audit_log_records_time_masked_sql_and_row_count(tmp_path):
    db_file = tmp_path / "audit.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE users (id INT, email TEXT)"))
        con.execute(text("INSERT INTO users VALUES (1, 'bob@example.com')"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    audit_file = tmp_path / "audit.log.jsonl"

    from agents.sql_writer_agent import make_execute_sql_node
    exec_node = make_execute_sql_node(ro, audit_log_path=audit_file)
    exec_node({
        "sql": "SELECT id FROM users WHERE email = 'bob@example.com'",
        "catalog": {"users": {"columns": {"id": {"type": "INT"}, "email": {"type": "TEXT"}}}},
    })
    ro.dispose()

    assert audit_file.exists()
    import json
    entry = json.loads(audit_file.read_text().strip())
    assert "time" in entry
    assert entry["row_count"] == 1
    assert "bob@example.com" not in entry["sql"]
    assert "***" in entry["sql"]


# ---------------------------------------------------------------------------
# 8. Part 1 TDD Tests: Chat Clarification Limit, /new, Commands & Checker Masking
# ---------------------------------------------------------------------------

def test_chat_one_clarification_round_new_command_and_commands_anytime(tmp_path):
    from chat import ChatSession

    session = ChatSession(targets=[], show_sql=True, show_trace=True)

    # Simulate first unclear question -> enters pending clarification
    session.pending_question = "unclear q"
    session.clarification_rounds = 1

    # Commands work even while clarification is pending, without losing/corrupting state
    assert session.handle_command("/sql") is True
    assert session.show_sql is False
    assert session.handle_command("/trace") is True
    assert session.show_trace is False
    assert session.handle_command("/refresh") is True
    assert session.force_refresh is True

    # /new drops pending clarification
    assert session.handle_command("/new") is True
    assert session.pending_question is None
    assert session.clarification_rounds == 0

    # Only 1 clarification round allowed: 2nd clarification response must reset pending_question
    q1 = session.prepare_query("second try")
    assert q1 == "second try"
    session.record_turn_result(q1, {"clarification": "Still unclear?"})
    assert session.pending_question == "second try"
    assert session.clarification_rounds == 1

    q2 = session.prepare_query("clarify once")
    assert q2 == "second try (Clarification: clarify once)"
    session.record_turn_result(q2, {"clarification": "Still unclear again?"})
    assert session.pending_question is None
    assert session.clarification_rounds == 0


def test_result_checker_prompt_explains_masked_literals():
    from agents.checker_agent import ResultCheckResult, make_result_checker_node

    seen_prompts = []

    class CheckerSpyLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    seen_prompts.append(prompt)
                    if "masked" in prompt.lower() or "hidden" in prompt.lower():
                        return ResultCheckResult(ok=True)
                    return ResultCheckResult(ok=False, issue="Saw '***' instead of literal")
            return Runner()

    node = make_result_checker_node(CheckerSpyLLM(), "sqlite")
    res = node({
        "question": "find owner",
        "sql": "SELECT id FROM users WHERE LOWER(role) LIKE '%owner%'",
        "row_count": 1,
        "llm_rows": [{"id": 1}],
        "check_retries": 0,
        "from_cache": False,
        "catalog": {"users": {"columns": {"id": {"type": "INT"}, "role": {"type": "TEXT"}}, "schema": {"foreign_keys": []}}},
    })
    assert seen_prompts
    assert "masked" in seen_prompts[0].lower() or "hidden" in seen_prompts[0].lower()
    assert res == {}


# ---------------------------------------------------------------------------
# 9. Part 2 TDD Tests: Masking Specific Fields, People-Table "name", Known PII
# ---------------------------------------------------------------------------

def test_mask_concatenated_and_plural_sensitive_columns():
    from safety import serialize_row

    row = {
        "passwordhash": "h1",
        "apikey": "k1",
        "refresh_tokens": "t1",
        "username": "alice99",
        "fullname": "Alice Smith",
        "phonenumber": "9876543210",
        "emails": "alice@example.com",
        "shipping_cost": 12.5,
        "passenger_count": 3,
        "opinion": "good",
    }
    llm_row = serialize_row(row, secrets_only=False)
    for masked_key in ("passwordhash", "apikey", "refresh_tokens", "username", "fullname", "phonenumber", "emails"):
        assert llm_row[masked_key] == "***", f"{masked_key} must be masked from LLM"
    assert llm_row["shipping_cost"] == 12.5
    assert llm_row["passenger_count"] == 3
    assert llm_row["opinion"] == "good"

    term_row = serialize_row(row, secrets_only=True)
    for secret_key in ("passwordhash", "apikey", "refresh_tokens"):
        assert term_row[secret_key] == "***", f"{secret_key} must be masked in terminal too"


def test_mask_name_only_for_people_tables(tmp_path):
    from agents.sql_writer_agent import make_execute_sql_node

    db_file = tmp_path / "people_vs_places.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE users (id INT, name TEXT)"))
        con.execute(text("CREATE TABLE restaurants (id INT, name TEXT)"))
        con.execute(text("CREATE TABLE products (id INT, name TEXT)"))
        con.execute(text("INSERT INTO users VALUES (1, 'Alice Person')"))
        con.execute(text("INSERT INTO restaurants VALUES (1, 'Spice Hub')"))
        con.execute(text("INSERT INTO products VALUES (1, 'Masala Dosa')"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")

    # sample_rows masks users.name, keeps restaurants.name & products.name
    assert sample_rows(ro, "users")[0]["name"] == "***"
    assert sample_rows(ro, "restaurants")[0]["name"] == "Spice Hub"
    assert sample_rows(ro, "products")[0]["name"] == "Masala Dosa"

    # execute_sql masks users.name from LLM, keeps restaurants.name & products.name visible to LLM
    exec_node = make_execute_sql_node(ro)
    res_user = exec_node({"sql": "SELECT id, name FROM users"})
    res_rest = exec_node({"sql": "SELECT id, name FROM restaurants"})
    res_prod = exec_node({"sql": "SELECT id, name FROM products"})
    ro.dispose()

    assert res_user["llm_rows"][0]["name"] == "***"
    assert res_user["rows"][0]["name"] == "Alice Person"
    assert res_rest["llm_rows"][0]["name"] == "Spice Hub"
    assert res_prod["llm_rows"][0]["name"] == "Masala Dosa"


def test_known_pii_placeholder_round_trip(tmp_path):
    from safety import redact_question_pii, restore_pii

    masked, pii_map = redact_question_pii(
        "Show orders for Alice Wonderland at alice@example.com or 9876543210",
        known_pii=["Alice Wonderland"],
    )
    assert "Alice Wonderland" not in masked
    assert "alice@example.com" not in masked
    assert "9876543210" not in masked
    assert "<PII_1>" in masked
    assert "<EMAIL_1>" in masked
    assert "<PHONE_1>" in masked

    restored = restore_pii("Orders for <PII_1> (<EMAIL_1>, <PHONE_1>)", pii_map)
    assert "Alice Wonderland" in restored
    assert "alice@example.com" in restored
    assert "9876543210" in restored


def test_count_star_allowed_on_table_with_secret_columns():
    catalog = {
        "users": {
            "columns": {"id": {"type": "INT"}, "passwordhash": {"type": "TEXT"}},
            "schema": {"columns": {"id": "INT", "passwordhash": "TEXT"}, "foreign_keys": []},
        }
    }
    assert validate_read_only_sql("SELECT COUNT(*) AS cnt FROM users", "postgresql", catalog=catalog) is None
    assert validate_read_only_sql("SELECT * FROM users", "postgresql", catalog=catalog) is not None


def test_graceful_exception_handling_across_agents(tmp_path):
    # 1. Corrupt catalog JSON does not crash profiler or chat
    db_file = tmp_path / "err.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE orders (id INT)"))
        con.execute(text("INSERT INTO orders VALUES (1)"))
    rw.dispose()

    cat_file = tmp_path / "corrupt_cat.json"
    cat_file.write_text("{not valid json", encoding="utf-8")

    class ExplainerFailsLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, _prompt):
                    if schema is TableInfo:
                        return TableInfo(description="Orders", columns=[Column(name="id", meaning="ID", sure=True)])
                    if schema is FinderResult:
                        return FinderResult(needs_clarification=False, tables=["orders"])
                    if schema is SQLResult:
                        return SQLResult(sql="SELECT id FROM orders")
                    return None
            return Runner()

        def invoke(self, _prompt):
            raise RuntimeError("Explainer LLM rate limit")

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    app = build_workflow(ExplainerFailsLLM(), ro, cat_file)
    res = app.invoke({"question": "list orders", "refresh": False})
    ro.dispose()
    # Even when Explainer LLM fails, user still gets the fallback summary + table
    assert res["rows"] == [{"id": 1}]
    assert "Returned 1 row(s)" in res["answer"]

    # 2. Unreachable database returns clean clarification instead of crashing
    bad_engine = create_ro_engine(f"sqlite:///file:{(tmp_path / 'missing_dir' / 'nope.db').as_posix()}?mode=ro&uri=true")
    app_bad = build_workflow(ExplainerFailsLLM(), bad_engine, tmp_path / "cat_bad.json")
    res_bad = app_bad.invoke({"question": "list orders", "refresh": False})
    bad_engine.dispose()
    assert "Database connection error" in res_bad["clarification"]


def test_configure_langsmith_respects_local_only_and_env(tmp_path, monkeypatch):
    from db_utils import configure_langsmith

    here = tmp_path / "askdb"
    here.mkdir()
    (here / ".env").write_text(
        "LANGCHAIN_TRACING_V2=true\n"
        "LANGCHAIN_API_KEY=lsv2_test_key\n"
        "LANGCHAIN_PROJECT=my-proj\n"
        "LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com\n"
        "LANGSMITH_AGENT_ID=ask-db\n"
        "LANGSMITH_AGENT_ENVIRONMENT=local\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(db_utils, "HERE", here)
    for var in (
        "LOCAL_ONLY",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_TRACING",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_PROJECT",
        "LANGSMITH_PROJECT",
        "LANGSMITH_ENDPOINT",
        "LANGCHAIN_ENDPOINT",
        "LANGSMITH_AGENT_ID",
        "LANGSMITH_AGENT_ENVIRONMENT",
        "LANGCHAIN_HIDE_INPUTS",
        "LANGCHAIN_HIDE_OUTPUTS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert configure_langsmith() is True
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert "LANGCHAIN_PROJECT" not in os.environ
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://aws.api.smith.langchain.com"
    assert os.environ["LANGSMITH_AGENT_ID"] == "ask-db"
    assert os.environ["LANGSMITH_AGENT_ENVIRONMENT"] == "local"
    assert os.environ["LANGCHAIN_HIDE_INPUTS"] == "true"

    # LOCAL_ONLY=true disables LangSmith cloud tracing
    monkeypatch.setenv("LOCAL_ONLY", "true")
    assert configure_langsmith() is False
    assert "LANGCHAIN_TRACING_V2" not in os.environ


def test_explainer_suggestions_and_chat_number_selection():
    from agents.explainer_agent import ExplainerResult, make_explainer_node
    from chat import ChatSession

    class SuggestLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    assert "Available tables:" in prompt
                    if schema is ExplainerResult:
                        return ExplainerResult(
                            summary="Counted 10 orders.",
                            suggestions=[
                                "Break down orders by status",
                                "Show revenue per restaurant",
                                "Top 5 ordered menu items",
                            ],
                        )
                    return None
            return Runner()

    node = make_explainer_node(SuggestLLM(), "sqlite")
    out = node({
        "question": "How many orders?",
        "selected_tables": ["orders"],
        "catalog": {"orders": {"columns": {"id": {}, "order_status": {}, "total_amount": {}}}},
        "sql": "SELECT COUNT(*) AS cnt FROM orders",
        "columns": ["cnt"],
        "rows": [{"cnt": 10}],
        "llm_rows": [{"cnt": 10}],
        "row_count": 1,
        "truncated": False,
        "pii_map": {},
    })
    assert "Counted 10 orders." in out["answer"]
    assert len(out["suggestions"]) == 3

    session = ChatSession(targets=[])
    session.record_turn_result("How many orders?", out)
    assert session.prepare_query("2") == "Show revenue per restaurant"


# ---------------------------------------------------------------------------
# 10. TDD Failing Tests: Retry Failed Profiles, Distinct Values,
#     Obvious Columns, Generic Tokens, Skip/New Question & 3 Sample DBs
# ---------------------------------------------------------------------------

def test_failed_table_profile_is_retried_and_prints_masked_reason(tmp_path, capsys):
    db_file = tmp_path / "retry_prof.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE items (id INT, label TEXT)"))
        con.execute(text("INSERT INTO items VALUES (1, 'Box')"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    cat_file = tmp_path / "cat.json"
    attempts = {"n": 0}

    class FlakyOnceLLM:
        def invoke(_, prompt):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("Auth failed for key 'gsk_supersecretkey123456' on endpoint " + ("x" * 160))
            return TableInfo(
                description="Items table",
                columns=[
                    Column(name="id", meaning="Item ID", sure=True),
                    Column(name="label", meaning="Item label", sure=True),
                ],
            )

    cat1 = profile(ro, FlakyOnceLLM(), cat_file)
    captured = capsys.readouterr().out
    assert "gsk_supersecretkey123456" not in captured
    assert "endpoint" in captured
    assert cat1["items"].get("profile_failed") is True

    # Next run MUST retry the failed table even though schema is unchanged
    cat2 = profile(ro, FlakyOnceLLM(), cat_file)
    ro.dispose()
    assert attempts["n"] == 2
    assert cat2["items"].get("profile_failed") is not True
    assert cat2["items"]["description"] == "Items table"


def test_distinct_values_stored_without_llm_and_refreshed_on_start(tmp_path):
    db_file = tmp_path / "vals.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE accounts (id INT, state TEXT, email TEXT, notes TEXT)"))
        con.execute(text("INSERT INTO accounts VALUES (1, 'ENABLED', 'a@b.com', 'ok'), (2, 'DISABLED', 'c@d.com', 'no')"))
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    cat_file = tmp_path / "cat.json"
    llm_calls = {"profile": 0}

    class CountLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is TableInfo:
                        llm_calls["profile"] += 1
                        return TableInfo(
                            description="Accounts",
                            columns=[
                                Column(name="id", meaning="ID", sure=True),
                                Column(name="state", meaning="Account state", sure=True),
                                Column(name="email", meaning="Email", sure=True),
                                Column(name="notes", meaning="Notes", sure=True),
                            ],
                        )
                    if schema is FinderResult:
                        return FinderResult(needs_clarification=False, tables=["accounts"])
                    if schema is SQLResult:
                        return SQLResult(sql="SELECT COUNT(*) AS cnt FROM accounts")
                    return None
            return Runner()

        def invoke(self, _prompt):
            return SimpleNamespace(content="Done.")

    app = build_workflow(CountLLM(), ro, cat_file)
    res1 = app.invoke({"question": "count accounts", "refresh": False})
    assert res1["catalog"]["accounts"]["columns"]["state"]["values"] == ["DISABLED", "ENABLED"]
    assert "values" not in res1["catalog"]["accounts"]["columns"]["email"]
    assert llm_calls["profile"] == 1
    ro.dispose()

    # Add a new distinct value without changing schema -> refreshed on next start with NO LLM re-profile
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("INSERT INTO accounts VALUES (3, 'PENDING', 'e@f.com', 'wait')"))
    rw.dispose()

    ro2 = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    app2 = build_workflow(CountLLM(), ro2, cat_file)
    res2 = app2.invoke({"question": "count accounts", "refresh": False})
    ro2.dispose()
    assert res2["catalog"]["accounts"]["columns"]["state"]["values"] == ["DISABLED", "ENABLED", "PENDING"]
    assert llm_calls["profile"] == 1


def test_values_passed_to_finder_and_sql_writer():
    from agents.finder_agent import catalog_summary, format_table_context

    cat = {
        "accounts": {
            "description": "Accounts table",
            "columns": {
                "id": {"type": "INT", "meaning": "ID", "sure": True, "confirmed": False},
                "state": {
                    "type": "TEXT",
                    "meaning": "Account state",
                    "sure": True,
                    "confirmed": False,
                    "values": ["DISABLED", "ENABLED"],
                },
            },
            "schema": {"columns": {"id": "INT", "state": "TEXT"}, "foreign_keys": []},
        }
    }
    summary = catalog_summary(cat)
    context = format_table_context(cat, ["accounts"], None)
    assert "ENABLED" in summary and "DISABLED" in summary
    assert "ENABLED" in context and "DISABLED" in context


def test_obvious_columns_and_generic_tokens_not_asked():
    from agents.finder_agent import _find_relevant_unsure_column

    catalog = {
        "shipments": {
            "description": "Shipments",
            "columns": {
                "shipment_number": {"type": "TEXT", "meaning": "number", "sure": False, "confirmed": False},
                "phone_number": {"type": "TEXT", "meaning": "phone", "sure": False, "confirmed": False},
                "status": {
                    "type": "TEXT",
                    "meaning": "status",
                    "sure": False,
                    "confirmed": False,
                    "values": ["ENABLED", "DISABLED"],
                },
                "created_at": {"type": "TIMESTAMP", "meaning": "created", "sure": False, "confirmed": False},
                "zqx_mode": {"type": "TEXT", "meaning": "unknown", "sure": False, "confirmed": False, "values": ["0", "1"]},
            },
            "schema": {"columns": {}, "foreign_keys": []},
        }
    }

    # Generic "number" must NOT match phone_number
    assert _find_relevant_unsure_column("show order number", catalog, ["shipments"], []) is None
    # Obvious columns with readable values or standard names must NOT ask
    assert _find_relevant_unsure_column("show status", catalog, ["shipments"], []) is None
    assert _find_relevant_unsure_column("show created_at", catalog, ["shipments"], []) is None
    # Truly cryptic column with coded values MUST still ask
    assert _find_relevant_unsure_column("filter by zqx_mode", catalog, ["shipments"], []) == "shipments.zqx_mode"


def test_skip_and_new_question_not_saved_as_column_meaning(tmp_path):
    from chat import ChatSession

    cat_file = tmp_path / "catalog_x.json"
    cat_file.write_text(
        '{"records": {"description": "R", "columns": {"zqx": {"type": "TEXT", "meaning": "guess", "sure": false, "confirmed": false}}, "schema": {"columns": {"zqx": "TEXT"}, "foreign_keys": []}}}',
        encoding="utf-8",
    )

    session = ChatSession(targets=[])
    session.pending_question = "show zqx"
    session.pending_column = "records.zqx"
    session.pending_cat_file = cat_file

    # 1. Typing "skip" must NOT save "skip" as column meaning
    q_skip = session.prepare_query("skip")
    assert q_skip == "show zqx"
    import json
    assert json.loads(cat_file.read_text())["records"]["columns"]["zqx"]["confirmed"] is False

    # 2. Typing a new question must NOT save the question as column meaning
    session.pending_question = "show zqx"
    session.pending_column = "records.zqx"
    session.pending_cat_file = cat_file
    q_new = session.prepare_query("How many records are there?")
    assert q_new == "How many records are there?"
    assert json.loads(cat_file.read_text())["records"]["columns"]["zqx"]["confirmed"] is False


def test_three_sample_databases_distinct_values_and_confirmed_per_db(tmp_path):
    from agents.finder_agent import confirm_column_meaning

    specs = [
        ("svc_alpha.db", "tenants", "acct_state", ["ENABLED", "DISABLED"]),
        ("svc_beta.db", "members", "active_code", ["A", "I"]),
        ("svc_gamma.db", "devices", "is_on_flag", ["0", "1"]),
    ]

    for db_name, tbl_name, col_name, vals in specs:
        db_file = tmp_path / db_name
        cat_file = tmp_path / f"catalog_{db_name}.json"
        rw = create_engine(f"sqlite:///{db_file.as_posix()}")
        with rw.begin() as con:
            col_type = "INTEGER" if vals == ["0", "1"] else "TEXT"
            con.execute(text(f"CREATE TABLE {tbl_name} (id INT, {col_name} {col_type})"))
            for i, v in enumerate(vals, 1):
                con.execute(text(f"INSERT INTO {tbl_name} VALUES (:i, :v)"), {"i": i, "v": int(v) if col_type == "INTEGER" else v})
        rw.dispose()

        ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")

        class GenericLLM:
            def invoke(_, prompt):
                return TableInfo(
                    description=f"{tbl_name} table",
                    columns=[
                        Column(name="id", meaning="Row ID", sure=True),
                        Column(name=col_name, meaning="flag", sure=False),
                    ],
                )

        cat = profile(ro, GenericLLM(), cat_file)
        ro.dispose()
        assert cat[tbl_name]["columns"][col_name]["values"] == sorted(vals)

        # Save confirmed meaning per database independently
        confirm_column_meaning(cat_file, f"{tbl_name}.{col_name}", f"Custom meaning for {db_name}")
        import json
        saved = json.loads(cat_file.read_text())
        assert saved[tbl_name]["columns"][col_name]["confirmed"] is True
        assert saved[tbl_name]["columns"][col_name]["meaning"] == f"Custom meaning for {db_name}"


# ---------------------------------------------------------------------------
# 11. TDD Failing Tests: Categorical Distinct Values & Sensitive Names,
#     Schema PK/FK Skip, Confirm Meaning With "yes", No Cache Empty/Flagged
# ---------------------------------------------------------------------------

def test_distinct_values_only_categorical_and_new_sensitive_columns(tmp_path):
    from safety import is_sensitive_column

    for col in ("owner", "contact_person", "account_number", "nickname", "upi_id"):
        assert is_sensitive_column(col) is True, f"{col} must be treated as sensitive"

    db_file = tmp_path / "cat_only.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(
            text(
                "CREATE TABLE vendors ("
                "id INT, status TEXT, vendor_type TEXT, category TEXT, role TEXT, "
                "owner TEXT, contact_person TEXT, account_number TEXT, nickname TEXT, upi_id TEXT, city TEXT)"
            )
        )
        con.execute(
            text(
                "INSERT INTO vendors VALUES "
                "(1, 'ACTIVE', 'FOOD', 'CAFE', 'ADMIN', 'Ravi', 'Sita', '1234567890', 'Rav', 'ravi@upi', 'Chennai')"
            )
        )
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    cat_file = tmp_path / "cat.json"

    class SimpleLLM:
        def invoke(_, prompt):
            return TableInfo(
                description="Vendors",
                columns=[
                    Column(name=c, meaning=c, sure=True)
                    for c in (
                        "id", "status", "vendor_type", "category", "role",
                        "owner", "contact_person", "account_number", "nickname", "upi_id", "city",
                    )
                ],
            )

    cat = profile(ro, SimpleLLM(), cat_file)
    ro.dispose()
    cols = cat["vendors"]["columns"]
    for allowed in ("status", "vendor_type", "category", "role"):
        assert "values" in cols[allowed], f"Categorical column {allowed} should store values"
    for blocked in ("owner", "contact_person", "account_number", "nickname", "upi_id", "city"):
        assert "values" not in cols[blocked], f"Non-categorical/sensitive column {blocked} must NOT store values"


def test_never_ask_about_primary_or_foreign_key_columns_from_schema(tmp_path):
    from agents.finder_agent import _find_relevant_unsure_column
    from agents.profiler_agent import read_schema

    db_file = tmp_path / "keys.db"
    rw = create_engine(f"sqlite:///{db_file.as_posix()}")
    with rw.begin() as con:
        con.execute(text("CREATE TABLE orgs (org_pk TEXT PRIMARY KEY)"))
        con.execute(
            text(
                "CREATE TABLE invoices ("
                "inv_pk TEXT PRIMARY KEY, "
                "org_ref TEXT REFERENCES orgs(org_pk), "
                "zqx_mode TEXT)"
            )
        )
    rw.dispose()

    ro = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
    schema = read_schema(ro)
    ro.dispose()

    catalog = {
        "invoices": {
            "description": "Invoices",
            "columns": {
                "inv_pk": {"type": "TEXT", "meaning": "unknown", "sure": False, "confirmed": False},
                "org_ref": {"type": "TEXT", "meaning": "unknown", "sure": False, "confirmed": False},
                "zqx_mode": {"type": "TEXT", "meaning": "unknown", "sure": False, "confirmed": False},
            },
            "schema": schema["invoices"],
        }
    }

    # PK and FK must NEVER be asked about even when hinted by Finder LLM or matched by name
    assert _find_relevant_unsure_column("show inv_pk", catalog, ["invoices"], ["invoices.inv_pk"]) is None
    assert _find_relevant_unsure_column("show org_ref", catalog, ["invoices"], ["invoices.org_ref"]) is None
    # Non-key cryptic column MUST still be asked
    assert _find_relevant_unsure_column("show zqx_mode", catalog, ["invoices"], []) == "invoices.zqx_mode"


def test_save_column_meaning_only_after_yes_confirmation(tmp_path, capsys):
    import json
    from chat import ChatSession

    cat_file = tmp_path / "catalog_confirm.json"
    cat_file.write_text(
        json.dumps({
            "records": {
                "description": "R",
                "columns": {"zqx": {"type": "TEXT", "meaning": "guess", "sure": False, "confirmed": False}},
                "schema": {"columns": {"zqx": "TEXT"}, "foreign_keys": []},
            }
        }),
        encoding="utf-8",
    )

    session = ChatSession(targets=[])
    session.pending_question = "show zqx"
    session.pending_column = "records.zqx"
    session.pending_cat_file = cat_file

    # Step 1: User proposes a meaning -> must NOT save immediately; must show it and ask for "yes"
    out = session.prepare_query("delivery mode")
    prompt_out = capsys.readouterr().out.lower()
    assert out == ""
    assert "delivery mode" in prompt_out and "yes" in prompt_out
    assert json.loads(cat_file.read_text())["records"]["columns"]["zqx"]["confirmed"] is False

    # Step 2: Saying "no" cancels without saving
    out_no = session.prepare_query("no")
    assert out_no == ""
    assert json.loads(cat_file.read_text())["records"]["columns"]["zqx"]["confirmed"] is False

    # Step 3: Propose again, then reply "yes" -> NOW it saves and returns the original question
    session.pending_question = "show zqx"
    session.pending_column = "records.zqx"
    session.pending_cat_file = cat_file
    assert session.prepare_query("delivery mode") == ""
    out_yes = session.prepare_query("yes")
    assert out_yes == "show zqx"
    saved = json.loads(cat_file.read_text())["records"]["columns"]["zqx"]
    assert saved["confirmed"] is True
    assert saved["meaning"] == "delivery mode"


def test_never_offer_to_cache_empty_or_checker_flagged_result(tmp_path):
    from agents.router_agent import DatabaseTarget
    from chat import ChatSession

    target = DatabaseTarget(
        name="demo",
        engine=None,
        schema=None,
        cat_file=tmp_path / "catalog_demo.json",
        cache_file=tmp_path / "sql_cache_demo.json",
        app=None,
    )
    session = ChatSession(targets=[target])

    # Empty result -> must NOT offer to cache
    session.record_turn_result(
        "list orders",
        {
            "selected_tables": ["orders"],
            "sql": "SELECT id FROM orders",
            "row_count": 0,
            "schema_hash": "abc123",
            "from_cache": False,
        },
    )
    assert session.last_cacheable is None

    # Checker-flagged result (even with rows) -> must NOT offer to cache
    session.record_turn_result(
        "total revenue",
        {
            "selected_tables": ["orders"],
            "sql": "SELECT SUM(total_amount) FROM orders",
            "row_count": 5,
            "schema_hash": "abc123",
            "from_cache": False,
            "checker_flagged": True,
        },
    )
    assert session.last_cacheable is None

    # Normal non-empty unflagged result -> SHOULD offer to cache
    session.record_turn_result(
        "count orders",
        {
            "selected_tables": ["orders"],
            "sql": "SELECT COUNT(*) FROM orders",
            "row_count": 1,
            "schema_hash": "abc123",
            "from_cache": False,
            "checker_flagged": False,
        },
    )
    assert session.last_cacheable is not None


# ---------------------------------------------------------------------------
# 12. TDD Failing Tests: Clear Profiler Guesses, GROUP BY name,
#     No Unrequested Status Filters, Flexible Eval Match, Rate-Limit Timing
# ---------------------------------------------------------------------------

def test_do_not_ask_when_profiler_guess_is_clear():
    from agents.finder_agent import _find_relevant_unsure_column

    catalog = {
        "restaurants": {
            "description": "Restaurants",
            "columns": {
                "delivery_radius": {
                    "type": "NUMERIC",
                    "meaning": "Maximum delivery distance in kilometres",
                    "sure": False,
                    "confirmed": False,
                },
                "zqx_mode": {
                    "type": "TEXT",
                    "meaning": "unknown",
                    "sure": False,
                    "confirmed": False,
                },
            },
            "schema": {"columns": {"delivery_radius": "NUMERIC", "zqx_mode": "TEXT"}, "foreign_keys": []},
        }
    }

    # Clear profiler guess like delivery_radius must NOT trigger a question
    assert _find_relevant_unsure_column(
        "what is the average delivery_radius?",
        catalog,
        ["restaurants"],
        ["restaurants.delivery_radius"],
    ) is None
    # Truly unclear column MUST still trigger a question
    assert _find_relevant_unsure_column(
        "filter by zqx_mode",
        catalog,
        ["restaurants"],
        ["restaurants.zqx_mode"],
    ) == "restaurants.zqx_mode"


def test_sql_writer_prompt_groups_by_name_and_avoids_unrequested_status_filter():
    from agents.sql_writer_agent import SQLResult, make_sql_writer_node

    captured = []

    class SpyLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    captured.append(prompt)
                    return SQLResult(sql="SELECT c.name, COUNT(*) AS cnt FROM categories c GROUP BY c.name")
            return Runner()

    node = make_sql_writer_node(SpyLLM(), "postgresql")
    node({
        "question": "List menu item count per category name",
        "table_context": "Table: categories\nColumns:\n  - id (UUID): id\n  - name (TEXT): name\n  - status (TEXT): status [values: ENABLED]",
        "history": [],
        "sql_error": None,
    })

    prompt_lower = captured[0].lower()
    assert "group by" in prompt_lower and "name" in prompt_lower
    assert "not" in prompt_lower and "status" in prompt_lower and "filter" in prompt_lower


def test_eval_rows_match_allows_extra_cols_order_and_tolerance():
    from tests.eval_restaurant_live import _rows_match

    # Extra ID column, different column order, small numeric tolerance -> PASS
    actual = [
        {"id": "u1", "cnt": 1, "name": "Biryani", "avg_val": 9.862},
        {"id": "u2", "cnt": 8, "name": "Event Mains", "avg_val": 16.875},
    ]
    expected = [
        ("Event Mains", 8, 16.88),
        ("Biryani", 1, 9.86),
    ]
    assert _rows_match(actual, expected) is True

    # Wrong row count -> FAIL
    assert _rows_match(actual[:1], expected) is False

    # Wrong numeric value beyond tolerance -> FAIL
    assert _rows_match([{"id": "u1", "name": "Biryani", "cnt": 2, "avg_val": 9.86}], [("Biryani", 1, 9.86)]) is False

    # Wrong string value -> FAIL
    assert _rows_match([{"id": "u1", "name": "Pizza", "cnt": 1, "avg_val": 9.86}], [("Biryani", 1, 9.86)]) is False


def test_rate_limit_wait_tracked_separately(monkeypatch):
    import db_utils

    db_utils.reset_rate_limit_wait_seconds()
    assert db_utils.get_rate_limit_wait_seconds() == 0.0

    # Simulate a 429 error with Retry-After header inside structured_llm
    sleeps = []
    monkeypatch.setattr(db_utils.time, "sleep", lambda s: sleeps.append(s))

    attempts = {"n": 0}

    class Flaky429Primary:
        def invoke(_, _prompt):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("Error code: 429 - Rate limit reached. Please try again in 2.5s.")
            return SimpleNamespace(sql="SELECT 1")

    class FakeLLM:
        def with_structured_output(self, _schema):
            return Flaky429Primary()

    class FakeSchema:
        model_fields = {"sql": None}

    runner = db_utils.structured_llm(FakeLLM(), FakeSchema)
    res = runner.invoke("test")
    assert res.sql == "SELECT 1"
    assert sleeps and sleeps[0] >= 2.5
    assert db_utils.get_rate_limit_wait_seconds() >= 2.5
