"""Live 20-question accuracy test against restaurant_db using verified ground-truth answers.

Run directly:
    python tests/eval_restaurant_live.py

Uses a read-only engine and a temporary catalog file so no database data or
existing catalog_*.json file is modified.
"""
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db_utils import (
    create_ro_engine,
    find_databases,
    get_llm,
    get_rate_limit_wait_seconds,
    reset_rate_limit_wait_seconds,
)
from workflow import build_workflow

# 20 verified (question, expected_rows_as_value_tuples) from restaurant_db
CASES: list[tuple[str, list[tuple]]] = [
    (
        "How many restaurants are in the database?",
        [(29,)],
    ),
    (
        "How many restaurants are DISABLED?",
        [(0,)],
    ),
    (
        "How many restaurants are active (ENABLED)?",
        [(29,)],
    ),
    (
        "How many restaurants have missing (NULL) opening_time or closing_time?",
        [(12,)],
    ),
    (
        "What is the average, minimum, and maximum delivery_radius across all restaurants?",
        [(9.86, 5.0, 15.0)],
    ),
    (
        "Break down restaurants by delivery_radius and count how many are in each tier.",
        [(5.0, 12), (8.5, 1), (10.0, 1), (12.5, 7), (15.0, 8)],
    ),
    (
        "How many restaurants have the largest delivery_radius, and what is it?",
        [(15.0, 8)],
    ),
    (
        "How many restaurants have at least one address in restaurant_addresses?",
        [(3,)],
    ),
    (
        "How many restaurants have NO address recorded?",
        [(26,)],
    ),
    (
        "Break down restaurant_addresses by area, city, and pincode.",
        [
            ("Downtown", "Metropolis", "10001", 1),
            ("Little India", "Metropolis", "10002", 1),
            ("Midtown", "Metropolis", "10019", 1),
        ],
    ),
    (
        "Which restaurants have more than one category?",
        [("Tasty Bites Pizza & Burger", 2)],
    ),
    (
        "How many restaurants have NO categories at all?",
        [(1,)],
    ),
    (
        "How many total menu_items exist, and how many are vegetarian vs non-vegetarian?",
        [(28, 8, 20)],
    ),
    (
        "List every distinct menu item name with its count, veg flag, and min/max preparation_time.",
        [
            ("Hyderabadi Chicken Biryani", 1, False, 25, 25),
            ("Hyderabadi Dum Biryani", 7, False, 15, 15),
            ("Hyderabadi Veg Biryani", 1, True, 15, 15),
            ("Margherita Classic", 1, True, 20, 20),
            ("Rabbit Special Pizza", 11, False, 15, 15),
            ("Smokey BBQ Cheeseburger", 1, False, 15, 15),
            ("Truffle Mushroom Pizza", 6, True, 15, 25),
        ],
    ),
    (
        "How many distinct restaurants serve at least one vegetarian menu item?",
        [(8,)],
    ),
    (
        "Which restaurants have 2 or more menu items?",
        [("Spicy Bistro", 2), ("Tasty Bites Pizza & Burger", 2)],
    ),
    (
        "How many restaurants have NO menu items at all?",
        [(3,)],
    ),
    (
        "What is the average preparation_time for vegetarian vs non-vegetarian items?",
        [(False, 15.5, 20), (True, 16.88, 8)],
    ),
    (
        "List every category name and how many menu items belong to it.",
        [
            ("Biryani", 1),
            ("Biryani Specials", 8),
            ("Burgers", 1),
            ("Event Mains", 11),
            ("Gourmet Pizzas", 5),
            ("Gourmet Specialty Pizzas", 1),
            ("Pizza", 1),
        ],
    ),
    (
        "Which menu items take 25 minutes to prepare, and which restaurant & category do they belong to?",
        [
            ("Spice Route Biryani & Curry", "Biryani", "Hyderabadi Chicken Biryani", 0.5, 25),
            ("Super Slice Pizza & Pasta", "Gourmet Specialty Pizzas", "Truffle Mushroom Pizza", 0.5, 25),
        ],
    ),
]


def _norm_scalar(val):
    """Normalize scalars so int/float/Decimal/str representations compare cleanly."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float, Decimal)):
        return round(float(val), 2)
    if val is None:
        return None
    s = str(val).strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        return round(float(s), 2)
    except ValueError:
        return s.lower()


def _scalar_matches(actual, expected, tol: float = 0.05) -> bool:
    """Compare two normalized scalars: exact for strings/bools/None, small tolerance for numbers."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected)) <= tol
    return actual == expected


def _row_contains_expected(actual_vals: list, expected_vals: list, tol: float = 0.05) -> bool:
    """Return True if every expected value matches a distinct value in actual_vals (extra cols allowed)."""
    used: set[int] = set()

    def _match(idx: int) -> bool:
        if idx == len(expected_vals):
            return True
        exp_val = expected_vals[idx]
        for j, act_val in enumerate(actual_vals):
            if j not in used and _scalar_matches(act_val, exp_val, tol=tol):
                used.add(j)
                if _match(idx + 1):
                    return True
                used.remove(j)
        return False

    return _match(0)


def _rows_match(actual_rows: list[dict], expected_rows: list[tuple], tol: float = 0.05) -> bool:
    """Return True if row counts match and each expected row matches a distinct actual row."""
    if len(actual_rows) != len(expected_rows):
        return False
    act_list = [[_norm_scalar(v) for v in r.values()] for r in actual_rows]
    exp_list = [[_norm_scalar(v) for v in t] for t in expected_rows]
    used_rows: set[int] = set()

    def _match_row(idx: int) -> bool:
        if idx == len(exp_list):
            return True
        for j, act_vals in enumerate(act_list):
            if j not in used_rows and _row_contains_expected(act_vals, exp_list[idx], tol=tol):
                used_rows.add(j)
                if _match_row(idx + 1):
                    return True
                used_rows.remove(j)
        return False

    return _match_row(0)


def run_live_eval() -> dict:
    """Run all 20 questions through the full LangGraph workflow against restaurant_db."""
    dbs = find_databases()
    target = next((d for d in dbs if "restaurant" in d["name"].lower()), None)
    if not target:
        raise SystemExit("Could not find restaurant_db in discovered databases.")

    engine = create_ro_engine(target["url"])
    llm = get_llm()

    passed = 0
    total_retries = 0
    total_ms = 0.0
    total_wait_ms = 0.0
    failures = []

    with tempfile.TemporaryDirectory() as tmp:
        cat_file = Path(tmp) / "catalog_restaurant_eval.json"
        audit_file = Path(tmp) / "audit_eval.log.jsonl"
        app = build_workflow(llm, engine, cat_file, target["schema"], audit_log_path=audit_file)

        try:
            for idx, (question, expected) in enumerate(CASES, 1):
                reset_rate_limit_wait_seconds()
                t0 = time.perf_counter()
                try:
                    res = app.invoke({"question": question, "refresh": False})
                except Exception as exc:
                    res = {"sql_error": str(exc).splitlines()[0][:160], "rows": [], "retries": 0}
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                wait_ms = get_rate_limit_wait_seconds() * 1000.0
                answer_ms = max(0.0, elapsed_ms - wait_ms)
                total_ms += elapsed_ms
                total_wait_ms += wait_ms
                retries = res.get("retries", 0)
                total_retries += retries

                actual_rows = res.get("rows", [])
                ok = (not res.get("sql_error")) and (not res.get("clarification")) and _rows_match(actual_rows, expected)
                if ok:
                    passed += 1
                    print(
                        f"[{idx:02d}/20] PASS | retries={retries} | "
                        f"ans={answer_ms:6.0f}ms | wait={wait_ms:6.0f}ms | {question}"
                    )
                else:
                    reason = res.get("clarification") or res.get("sql_error") or "row mismatch"
                    print(
                        f"[{idx:02d}/20] FAIL | retries={retries} | "
                        f"ans={answer_ms:6.0f}ms | wait={wait_ms:6.0f}ms | {question}"
                    )
                    print(f"         reason  : {reason}")
                    print(f"         sql     : {res.get('sql')}")
                    print(f"         expected: {expected}")
                    print(f"         actual  : {actual_rows}")
                    failures.append((idx, question, reason))
        finally:
            engine.dispose()

    total = len(CASES)
    accuracy = (passed / total) * 100.0
    total_answer_ms = max(0.0, total_ms - total_wait_ms)
    print("\n--- Live Restaurant Evaluation Summary ---")
    print(f"Accuracy      : {passed}/{total} ({accuracy:.1f}%)")
    print(f"Total retries : {total_retries}")
    print(
        f"Total time    : {total_ms / 1000:.2f}s "
        f"(answer: {total_answer_ms / 1000:.2f}s, rate-limit wait: {total_wait_ms / 1000:.2f}s)"
    )
    if failures:
        print("Failed IDs    :", ", ".join(f"Q{f[0]:02d}" for f in failures))
    return {"passed": passed, "total": total, "accuracy": accuracy, "failures": failures}


if __name__ == "__main__":
    run_live_eval()
