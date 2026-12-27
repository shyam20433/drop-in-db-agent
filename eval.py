"""Evaluation benchmark: sample database + 30 questions with expected results."""
import argparse
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import create_engine, text

from agents.finder_agent import FinderResult
from agents.profiler_agent import Column, TableInfo
from agents.sql_writer_agent import SQLResult
from db_utils import create_ro_engine, get_llm
from workflow import build_workflow

SEED_SQL = """
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    city TEXT NOT NULL
);

CREATE TABLE restaurants (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL
);

CREATE TABLE menu_items (
    id INTEGER PRIMARY KEY,
    restaurant_id INTEGER NOT NULL REFERENCES restaurants(id),
    name TEXT NOT NULL,
    price REAL NOT NULL
);

CREATE TABLE carts (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    restaurant_id INTEGER NOT NULL REFERENCES restaurants(id),
    status TEXT NOT NULL
);

CREATE TABLE cart_items (
    id INTEGER PRIMARY KEY,
    cart_id INTEGER NOT NULL REFERENCES carts(id),
    menu_item_id INTEGER NOT NULL REFERENCES menu_items(id),
    quantity INTEGER NOT NULL,
    subtotal REAL NOT NULL
);

CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    order_number TEXT NOT NULL,
    user_id INTEGER NOT NULL REFERENCES users(id),
    restaurant_id INTEGER NOT NULL REFERENCES restaurants(id),
    total_amount REAL NOT NULL,
    order_status TEXT NOT NULL
);

CREATE TABLE order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    menu_item_id INTEGER NOT NULL REFERENCES menu_items(id),
    name TEXT NOT NULL,
    price REAL NOT NULL,
    quantity INTEGER NOT NULL,
    subtotal REAL NOT NULL
);

INSERT INTO users (id, full_name, city) VALUES
    (1, 'Aarav', 'Chennai'),
    (2, 'Diya', 'Bengaluru'),
    (3, 'Kabir', 'Chennai'),
    (4, 'Meera', 'Mumbai'),
    (5, 'Rohan', 'Delhi');

INSERT INTO restaurants (id, name, city) VALUES
    (1, 'Spice Hub', 'Chennai'),
    (2, 'Pasta Place', 'Bengaluru'),
    (3, 'Burger Barn', 'Mumbai');

INSERT INTO menu_items (id, restaurant_id, name, price) VALUES
    (1, 1, 'Dosa', 80.0),
    (2, 1, 'Biryani', 220.0),
    (3, 2, 'Alfredo', 300.0),
    (4, 2, 'Garlic Bread', 120.0),
    (5, 3, 'Classic Burger', 180.0),
    (6, 3, 'Fries', 90.0);

INSERT INTO carts (id, user_id, restaurant_id, status) VALUES
    (1, 1, 1, 'CHECKED_OUT'),
    (2, 2, 2, 'ACTIVE'),
    (3, 3, 1, 'CHECKED_OUT'),
    (4, 4, 3, 'ABANDONED');

INSERT INTO cart_items (id, cart_id, menu_item_id, quantity, subtotal) VALUES
    (1, 1, 1, 2, 160.0),
    (2, 2, 3, 1, 300.0),
    (3, 3, 2, 1, 220.0),
    (4, 4, 5, 2, 360.0);

INSERT INTO orders (id, order_number, user_id, restaurant_id, total_amount, order_status) VALUES
    (1, 'ORD-101', 1, 1, 380.0, 'DELIVERED'),
    (2, 'ORD-102', 2, 2, 420.0, 'PENDING'),
    (3, 'ORD-103', 3, 1, 220.0, 'DELIVERED'),
    (4, 'ORD-104', 1, 3, 270.0, 'CANCELLED'),
    (5, 'ORD-105', 4, 3, 450.0, 'DELIVERED'),
    (6, 'ORD-106', 2, 1, 160.0, 'IN_PROGRESS');

INSERT INTO order_items (id, order_id, menu_item_id, name, price, quantity, subtotal) VALUES
    (1, 1, 1, 'Dosa', 80.0, 2, 160.0),
    (2, 1, 2, 'Biryani', 220.0, 1, 220.0),
    (3, 2, 3, 'Alfredo', 300.0, 1, 300.0),
    (4, 2, 4, 'Garlic Bread', 120.0, 1, 120.0),
    (5, 3, 2, 'Biryani', 220.0, 1, 220.0),
    (6, 4, 5, 'Classic Burger', 180.0, 1, 180.0),
    (7, 4, 6, 'Fries', 90.0, 1, 90.0),
    (8, 5, 5, 'Classic Burger', 180.0, 2, 360.0),
    (9, 5, 6, 'Fries', 90.0, 1, 90.0),
    (10, 6, 1, 'Dosa', 80.0, 2, 160.0);
"""

# 30 evaluation cases: (question, tables, expected_sql)
EVAL_CASES = [
    ("How many users are registered?", ["users"], "SELECT COUNT(*) AS cnt FROM users"),
    ("How many restaurants are in the database?", ["restaurants"], "SELECT COUNT(*) AS cnt FROM restaurants"),
    ("How many menu items exist?", ["menu_items"], "SELECT COUNT(*) AS cnt FROM menu_items"),
    ("How many orders are there in total?", ["orders"], "SELECT COUNT(*) AS cnt FROM orders"),
    ("What is the total revenue across all orders?", ["orders"], "SELECT SUM(total_amount) AS total_revenue FROM orders"),
    ("How many orders are in DELIVERED status?", ["orders"], "SELECT COUNT(*) AS cnt FROM orders WHERE LOWER(order_status) = 'delivered'"),
    ("How many orders are in PENDING status?", ["orders"], "SELECT COUNT(*) AS cnt FROM orders WHERE LOWER(order_status) = 'pending'"),
    ("How many orders are in CANCELLED status?", ["orders"], "SELECT COUNT(*) AS cnt FROM orders WHERE LOWER(order_status) = 'cancelled'"),
    ("How many carts are in CHECKED_OUT status?", ["carts"], "SELECT COUNT(*) AS cnt FROM carts WHERE LOWER(status) = 'checked_out'"),
    ("How many carts are in ACTIVE status?", ["carts"], "SELECT COUNT(*) AS cnt FROM carts WHERE LOWER(status) = 'active'"),
    ("How many users live in Chennai?", ["users"], "SELECT COUNT(*) AS cnt FROM users WHERE LOWER(city) = 'chennai'"),
    ("What is the average order total_amount?", ["orders"], "SELECT ROUND(AVG(total_amount), 2) AS avg_order FROM orders"),
    ("What is the highest order total_amount?", ["orders"], "SELECT MAX(total_amount) AS max_order FROM orders"),
    ("What is the lowest order total_amount?", ["orders"], "SELECT MIN(total_amount) AS min_order FROM orders"),
    ("Which menu item has the highest price?", ["menu_items"], "SELECT name, price FROM menu_items ORDER BY price DESC LIMIT 1"),
    ("Show the number of orders in each order_status.", ["orders"], "SELECT order_status, COUNT(*) AS cnt FROM orders GROUP BY order_status ORDER BY order_status"),
    ("Show the number of carts in each status.", ["carts"], "SELECT status, COUNT(*) AS cnt FROM carts GROUP BY status ORDER BY status"),
    ("Show order count and total revenue for each restaurant.", ["restaurants", "orders"], "SELECT r.name, COUNT(o.id) AS order_count, SUM(o.total_amount) AS revenue FROM restaurants r JOIN orders o ON o.restaurant_id = r.id GROUP BY r.id, r.name ORDER BY r.name"),
    ("What are the top 3 menu items by total revenue in order_items?", ["order_items"], "SELECT name, SUM(subtotal) AS revenue FROM order_items GROUP BY name ORDER BY revenue DESC LIMIT 3"),
    ("What are the top 3 menu items by total quantity sold?", ["order_items"], "SELECT name, SUM(quantity) AS total_qty FROM order_items GROUP BY name ORDER BY total_qty DESC LIMIT 3"),
    ("Which user placed the most orders?", ["users", "orders"], "SELECT u.full_name, COUNT(o.id) AS order_count FROM users u JOIN orders o ON o.user_id = u.id GROUP BY u.id, u.full_name ORDER BY order_count DESC, u.id ASC LIMIT 1"),
    ("Show total spend per user for users who placed at least one order.", ["users", "orders"], "SELECT u.full_name, SUM(o.total_amount) AS total_spend FROM users u JOIN orders o ON o.user_id = u.id GROUP BY u.id, u.full_name ORDER BY total_spend DESC"),
    ("Which users have never placed an order?", ["users", "orders"], "SELECT u.full_name FROM users u LEFT JOIN orders o ON o.user_id = u.id WHERE o.id IS NULL ORDER BY u.id"),
    ("What is the total quantity and subtotal across all cart_items?", ["cart_items"], "SELECT SUM(quantity) AS total_qty, SUM(subtotal) AS total_value FROM cart_items"),
    ("Show each restaurant's menu item count.", ["restaurants", "menu_items"], "SELECT r.name, COUNT(m.id) AS item_count FROM restaurants r JOIN menu_items m ON m.restaurant_id = r.id GROUP BY r.id, r.name ORDER BY r.name"),
    ("For users with both a cart and an order at the same restaurant, show user_id, restaurant_id, cart status, order_number, and total item quantity.", ["carts", "orders", "order_items"], "SELECT o.user_id, o.restaurant_id, c.status, o.order_number, SUM(oi.quantity) AS total_qty FROM orders o JOIN carts c ON c.user_id = o.user_id AND c.restaurant_id = o.restaurant_id JOIN order_items oi ON oi.order_id = o.id GROUP BY o.user_id, o.restaurant_id, c.status, o.order_number ORDER BY o.order_number"),
    ("How many orders have total_amount greater than 300?", ["orders"], "SELECT COUNT(*) AS cnt FROM orders WHERE total_amount > 300"),
    ("What is the total revenue from DELIVERED orders only?", ["orders"], "SELECT SUM(total_amount) AS delivered_revenue FROM orders WHERE LOWER(order_status) = 'delivered'"),
    ("Show total revenue by restaurant city.", ["restaurants", "orders"], "SELECT r.city, SUM(o.total_amount) AS revenue FROM restaurants r JOIN orders o ON o.restaurant_id = r.id GROUP BY r.city ORDER BY revenue DESC"),
    ("Find orders where total_amount does not match the sum of order_items.subtotal.", ["orders", "order_items"], "SELECT o.order_number FROM orders o LEFT JOIN order_items oi ON oi.order_id = o.id GROUP BY o.id, o.order_number, o.total_amount HAVING ABS(o.total_amount - COALESCE(SUM(oi.subtotal), 0)) > 0.01"),
]


def _normalize_rows(rows: list[dict]) -> list[tuple]:
    """Convert rows to value-only tuples (ignoring column aliases and int/float differences)."""
    normalized = []
    for row in rows:
        vals = []
        for v in row.values():
            if isinstance(v, (int, float)):
                vals.append(round(float(v), 2))
            else:
                vals.append(str(v) if v is not None else None)
        normalized.append(tuple(vals))
    return sorted(normalized, key=lambda t: tuple(str(x) for x in t))


def _build_mock_llm():
    """Deterministic fake LLM keyed by question for offline evaluation."""
    lookup = {q: (tbls, sql) for q, tbls, sql in EVAL_CASES}

    class MockLLM:
        def with_structured_output(self, schema):
            class Runner:
                def invoke(_, prompt):
                    if schema is TableInfo:
                        import re
                        cols_line = next((ln for ln in prompt.splitlines() if ln.startswith("Columns: ")), "")
                        col_names = re.findall(r"'([^']+)':", cols_line)
                        return TableInfo(
                            description="Sample table",
                            columns=[Column(name=c, meaning=c.replace("_", " "), sure=True) for c in col_names]
                            or [Column(name="id", meaning="ID", sure=True)],
                        )
                    for q, (tbls, sql) in lookup.items():
                        if q in prompt:
                            if schema is FinderResult:
                                return FinderResult(needs_clarification=False, tables=tbls)
                            if schema is SQLResult:
                                return SQLResult(sql=sql)
                    if schema is FinderResult:
                        return FinderResult(needs_clarification=False, tables=["orders"])
                    return SQLResult(sql="SELECT COUNT(*) FROM orders")

            return Runner()

        def invoke(self, _prompt):
            return SimpleNamespace(content="Summarized query results.")

    return MockLLM()


def run_eval(use_mock: bool = False) -> dict:
    """Create sample DB, run all 30 questions through the LangGraph, and print metrics."""
    with tempfile.TemporaryDirectory() as d:
        db_file = Path(d) / "eval.db"
        cat_file = Path(d) / "catalog_eval.json"

        rw = create_engine(f"sqlite:///{db_file.as_posix()}")
        with rw.begin() as con:
            for stmt in SEED_SQL.strip().split(";"):
                if stmt.strip():
                    con.execute(text(stmt))
        rw.dispose()

        engine = create_ro_engine(f"sqlite:///{db_file.as_posix()}")
        try:
            llm = _build_mock_llm() if use_mock else get_llm()
            app = build_workflow(llm, engine, cat_file)

            passed = 0
            total_retries = 0
            total_ms = 0.0

            for idx, (question, _tables, expected_sql) in enumerate(EVAL_CASES, 1):
                with engine.connect() as con:
                    exp_res = con.execute(text(expected_sql))
                    exp_cols = list(exp_res.keys())
                    expected_rows = [dict(zip(exp_cols, r)) for r in exp_res.fetchall()]

                t0 = time.perf_counter()
                res = app.invoke({"question": question, "refresh": False})
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                total_ms += elapsed_ms
                retries = res.get("retries", 0)
                total_retries += retries

                actual_norm = _normalize_rows(res.get("rows", []))
                expected_norm = _normalize_rows(expected_rows)
                ok = (not res.get("sql_error")) and (actual_norm == expected_norm)
                if ok:
                    passed += 1
                status = "PASS" if ok else "FAIL"
                print(f"[{idx:02d}/30] {status} | retries={retries} | {elapsed_ms:6.1f}ms | {question[:55]}")
        finally:
            engine.dispose()

    total = len(EVAL_CASES)
    accuracy = (passed / total) * 100.0
    avg_ms = total_ms / total
    avg_retries = total_retries / total
    print("\n--- Evaluation Summary ---")
    print(f"Accuracy         : {passed}/{total} ({accuracy:.1f}%)")
    print(f"Total retries    : {total_retries} (avg {avg_retries:.2f}/question)")
    print(f"Total time       : {total_ms / 1000:.2f}s (avg {avg_ms:.1f}ms/question)")
    return {"passed": passed, "total": total, "accuracy": accuracy, "total_retries": total_retries, "avg_ms": avg_ms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Ask DB Agent on 30 benchmark questions.")
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic fake LLM.")
    args = parser.parse_args()
    run_eval(use_mock=args.mock)
