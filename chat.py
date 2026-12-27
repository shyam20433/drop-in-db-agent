"""Ask-DB Chatbot: multi-database LangGraph CLI with memory, confirmation, and SQL caching."""
import argparse
import json

from pathlib import Path

from agents.finder_agent import confirm_column_meaning
from agents.profiler_agent import has_relative_or_hardcoded_date, save_confirmed_sql
from agents.router_agent import DatabaseTarget, ask_multi_db, init_database_targets
from db_utils import find_databases, get_llm
from workflow import build_workflow


def _print_result(result: dict, show_sql: bool) -> None:
    """Display clarification prompts, optional SQL, and the formatted answer."""
    if result.get("clarification"):
        print(f"\nBot (clarification needed): {result['clarification']}")
        return
    if show_sql and result.get("sql"):
        tag = "[SQL cached]" if result.get("from_cache") else "[SQL]"
        print(f"\n{tag} {result['sql']}")
    print(f"\nBot: {result.get('answer', '')}")


def _print_tables(targets: list[DatabaseTarget]) -> None:
    """List cataloged tables and descriptions for all connected databases."""
    for target in targets:
        print(f"\n[{target.name}]")
        if target.cat_file.exists():
            for table_name, meta in json.loads(target.cat_file.read_text()).items():
                print(f"  - {table_name}: {meta.get('description', '')}")
        else:
            print("  No catalog yet — ask a question to trigger the Profiler agent.")


def _resolve_query(
    user_input: str,
    targets: list[DatabaseTarget],
    pending_question: str | None,
    pending_column: str | None,
    pending_cat_file: Path | None,
) -> str:
    """Handle pending column confirmation or clarification follow-ups."""
    if pending_column:
        target_cat = pending_cat_file or targets[0].cat_file
        confirm_column_meaning(target_cat, pending_column, user_input)
        print(f"Saved meaning for {pending_column}.")
        return pending_question or user_input
    if pending_question:
        return f"{pending_question} (Clarification: {user_input})"
    return user_input


def main() -> None:
    """Run the interactive CLI or answer a single question via -q."""
    parser = argparse.ArgumentParser(description="Ask your database questions in plain English.")
    parser.add_argument("-q", "--question", help="Ask a single question and exit.")
    parser.add_argument("--refresh", action="store_true", help="Re-profile the database before answering.")
    parser.add_argument("--no-sql", action="store_true", help="Hide generated SQL queries.")
    args = parser.parse_args()

    llm = get_llm()
    targets = init_database_targets(llm, find_databases(), build_workflow)
    show_sql = not args.no_sql

    if args.question:
        result = ask_multi_db(llm, targets, args.question, refresh=args.refresh, trace=True)
        _print_result(result, show_sql=show_sql)
        return

    print("\nAsk-DB ready! Commands: /tables, /refresh, /sql, /trace, /confirm, exit\n")
    history: list[dict] = []
    pending_question: str | None = None
    pending_column: str | None = None
    pending_cat_file: Path | None = None
    last_cacheable: dict | None = None
    force_refresh = args.refresh
    show_trace = True

    while True:
        try:
            prompt_str = "Confirm SQL to cache? [y/next question]: " if last_cacheable else "You: "
            user_input = input(prompt_str).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            last_cacheable = None
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break

        if last_cacheable and user_input.lower() in {"y", "yes", "/confirm"}:
            if save_confirmed_sql(**last_cacheable):
                print("Saved query to confirmed SQL cache.")
            else:
                print("Skipped caching (query uses relative or hardcoded dates).")
            last_cacheable = None
            continue
        last_cacheable = None

        if user_input == "/tables":
            _print_tables(targets)
            continue
        if user_input == "/sql":
            show_sql = not show_sql
            print(f"SQL display: {'on' if show_sql else 'off'}")
            continue
        if user_input == "/trace":
            show_trace = not show_trace
            print(f"Agent trace: {'on' if show_trace else 'off'}")
            continue
        if user_input == "/refresh":
            force_refresh = True
            print("Next question will re-run the Profiler agent to refresh the catalog.")
            continue

        query = _resolve_query(user_input, targets, pending_question, pending_column, pending_cat_file)
        pending_question = None
        pending_column = None
        pending_cat_file = None

        result = ask_multi_db(llm, targets, query, history=history, refresh=force_refresh, trace=show_trace)
        force_refresh = False
        _print_result(result, show_sql=show_sql)

        if result.get("clarification"):
            pending_question = query
            pending_column = result.get("pending_column")
            raw_cat = result.get("pending_cat_file")
            pending_cat_file = Path(raw_cat) if raw_cat else None
            continue

        history.append(
            {
                "question": query,
                "tables": result.get("selected_tables", []),
                "sql": result.get("sql"),
                "row_count": result.get("row_count", 0),
            }
        )
        if (
            len(targets) == 1
            and not result.get("from_cache")
            and not result.get("sql_error")
            and result.get("sql")
            and result.get("schema_hash")
            and not has_relative_or_hardcoded_date(query, result["sql"])
        ):
            last_cacheable = {
                "cache_file": targets[0].cache_file,
                "current_schema_hash": result["schema_hash"],
                "question": query,
                "tables": result.get("selected_tables", []),
                "sql": result["sql"],
            }


if __name__ == "__main__":
    main()
