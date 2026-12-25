"""Ask-DB Chatbot: sends user questions straight into the 4-agent LangGraph."""
import argparse
import json

from sqlalchemy import create_engine

from graph import build_graph
from profiler import catalog_path, find_database, get_llm


def ask_once(app, question: str, show_sql: bool = True, refresh: bool = False) -> dict:
    """Invoke the 4-agent LangGraph workflow for a single question."""
    initial_state = {
        "question": question,
        "refresh": refresh,
        "catalog": {},
        "clarification": None,
        "selected_tables": [],
        "table_context": "",
        "sql": None,
        "sql_error": None,
        "retries": 0,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "truncated": False,
        "answer": "",
    }
    result = app.invoke(initial_state)
    if result.get("clarification"):
        print(f"\nBot (clarification needed): {result['clarification']}")
    else:
        if show_sql and result.get("sql"):
            print(f"\n[SQL] {result['sql']}")
        print(f"\nBot: {result.get('answer', '')}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Ask your database questions in plain English.")
    parser.add_argument("-q", "--question", help="Ask a single question and exit.")
    parser.add_argument("--refresh", action="store_true", help="Re-profile the database before answering.")
    parser.add_argument("--no-sql", action="store_true", help="Hide generated SQL queries.")
    args = parser.parse_args()

    llm = get_llm()
    url, schema = find_database()
    engine = create_engine(url)
    print("Database:", engine.url.render_as_string(hide_password=True))

    cat_file = catalog_path(url, schema)
    app = build_graph(llm, engine, cat_file, schema)
    show_sql = not args.no_sql

    if args.question:
        ask_once(app, args.question, show_sql=show_sql, refresh=args.refresh)
        return

    print("\nAsk-DB ready! Commands: /tables, /refresh, /sql (toggle SQL), exit\n")
    pending_question = None
    force_refresh = args.refresh

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break
        if user_input == "/tables":
            if cat_file.exists():
                for name, info in json.loads(cat_file.read_text()).items():
                    print(f"  - {name}: {info.get('description', '')}")
            else:
                print("  No catalog yet — ask a question to trigger the Profiler agent.")
            continue
        if user_input == "/sql":
            show_sql = not show_sql
            print(f"SQL display: {'on' if show_sql else 'off'}")
            continue
        if user_input == "/refresh":
            force_refresh = True
            print("Next question will re-run the Profiler agent to refresh the catalog.")
            continue

        query = f"{pending_question} (Clarification: {user_input})" if pending_question else user_input
        result = ask_once(app, query, show_sql=show_sql, refresh=force_refresh)
        force_refresh = False
        pending_question = query if result.get("clarification") else None


if __name__ == "__main__":
    main()
