"""Ask-DB Chatbot: multi-database LangGraph CLI with memory, confirmation, and SQL caching."""
import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path

from db_utils import configure_langsmith, find_databases, get_llm

configure_langsmith()

from agents.finder_agent import confirm_column_meaning
from agents.profiler_agent import has_relative_or_hardcoded_date, save_confirmed_sql
from agents.router_agent import DatabaseTarget, ask_multi_db, init_database_targets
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
    suggestions = result.get("suggestions") or []
    if suggestions:
        print("\nSuggested follow-ups (type a number to ask):")
        for idx, question in enumerate(suggestions, 1):
            print(f"  {idx}. {question}")


def _print_tables(targets: list[DatabaseTarget]) -> None:
    """List cataloged tables and descriptions for all connected databases."""
    for target in targets:
        print(f"\n[{target.name}]")
        if target.cat_file.exists():
            try:
                catalog = json.loads(target.cat_file.read_text())
                for table_name, meta in catalog.items():
                    print(f"  - {table_name}: {meta.get('description', '')}")
            except (OSError, json.JSONDecodeError):
                print("  Catalog file could not be read — run /refresh to rebuild it.")
        else:
            print("  No catalog yet — ask a question to trigger the Profiler agent.")


_SKIP_WORDS = {"skip", "/skip", "idk", "not sure"}
_QUESTION_STARTERS = {
    "show",
    "list",
    "count",
    "get",
    "find",
    "what",
    "how",
    "which",
    "who",
    "where",
    "when",
    "why",
    "give",
    "return",
    "tell",
    "compare",
    "sum",
    "total",
    "top",
    "select",
}


def _looks_like_new_question(text: str) -> bool:
    """Return True if user input looks like a fresh question rather than a column definition."""
    stripped = text.strip()
    if stripped.endswith("?"):
        return True
    first = stripped.split(None, 1)[0].lower() if stripped else ""
    return first in _QUESTION_STARTERS


@dataclass
class ChatSession:
    """Holds CLI state for clarification limits, commands, history, and SQL caching."""

    targets: list[DatabaseTarget]
    show_sql: bool = True
    show_trace: bool = True
    force_refresh: bool = False
    history: list[dict] = field(default_factory=list)
    pending_question: str | None = None
    pending_column: str | None = None
    pending_cat_file: Path | None = None
    pending_meaning_confirm: dict | None = None
    clarification_rounds: int = 0
    last_cacheable: dict | None = None
    last_suggestions: list[str] = field(default_factory=list)

    def handle_command(self, user_input: str) -> bool:
        """Handle slash commands at any time; return True if input was a command."""
        cmd = user_input.strip().lower()
        if self.last_cacheable and cmd in {"y", "yes", "/confirm"}:
            if save_confirmed_sql(**self.last_cacheable):
                print("Saved query to confirmed SQL cache.")
            else:
                print("Skipped caching (query uses relative or hardcoded dates).")
            self.last_cacheable = None
            return True

        if cmd == "/skip" and self.pending_column:
            print(f"Skipped confirming {self.pending_column}.")
            self.pending_column = None
            self.pending_cat_file = None
            return True
        if cmd == "/new":
            self.pending_question = None
            self.pending_column = None
            self.pending_cat_file = None
            self.pending_meaning_confirm = None
            self.clarification_rounds = 0
            self.last_cacheable = None
            self.last_suggestions = []
            print("Started a new question.")
            return True
        if cmd == "/tables":
            _print_tables(self.targets)
            return True
        if cmd == "/sql":
            self.show_sql = not self.show_sql
            print(f"SQL display: {'on' if self.show_sql else 'off'}")
            return True
        if cmd == "/trace":
            self.show_trace = not self.show_trace
            print(f"Agent trace: {'on' if self.show_trace else 'off'}")
            return True
        if cmd == "/refresh":
            self.force_refresh = True
            print("Next question will re-run the Profiler agent to refresh the catalog.")
            return True
        return False

    def prepare_query(self, user_input: str) -> str:
        #  do the bot waiting for an answer for last question are is the user asking something brand new ???
    
        """Resolve column confirmation (with explicit yes/no) or a single clarification round."""
        self.last_cacheable = None
        lower_input = user_input.strip().lower()

        if self.pending_meaning_confirm:
            pending = self.pending_meaning_confirm
            self.pending_meaning_confirm = None
            if lower_input in {"y", "yes"}:
                confirm_column_meaning(pending["cat_file"], pending["column"], pending["meaning"])
                print(f"Saved meaning '{pending['meaning']}' for {pending['column']}.")
                return pending["question"] or ""
            if lower_input in {"n", "no", "cancel", "skip"}:
                print(f"Cancelled saving meaning for {pending['column']}.")
                return ""
            if _looks_like_new_question(user_input):
                return user_input
            print(f"Cancelled saving meaning for {pending['column']}.")
            return ""

        if self.pending_column:
            if lower_input in _SKIP_WORDS:
                print(f"Skipped confirming {self.pending_column}.")
                query = self.pending_question or user_input
                self.pending_column = None
                self.pending_cat_file = None
                self.pending_question = None
                return query
            if _looks_like_new_question(user_input):
                self.pending_column = None
                self.pending_cat_file = None
                self.pending_question = None
                return user_input
            target_cat = self.pending_cat_file or self.targets[0].cat_file
            meaning = user_input.strip()
            self.pending_meaning_confirm = {
                "cat_file": target_cat,
                "column": self.pending_column,
                "meaning": meaning,
                "question": self.pending_question,
            }
            print(f"Save meaning '{meaning}' for '{self.pending_column}'? Reply 'yes' to save or 'no' to cancel.")
            self.pending_column = None
            self.pending_cat_file = None
            self.pending_question = None
            return ""

        if self.pending_question:
            query = f"{self.pending_question} (Clarification: {user_input})"
            self.pending_question = None
            return query

        if user_input.isdigit() and self.last_suggestions:
            idx = int(user_input) - 1
            if 0 <= idx < len(self.last_suggestions):
                chosen = self.last_suggestions[idx]
                print(f"Asking: {chosen}")
                return chosen

        return user_input

    def record_turn_result(self, query: str, result: dict) -> None:
        """Update session state after one turn, capping clarification at 1 round."""
        if result.get("clarification"):
            if result.get("pending_column"):
                self.pending_question = query
                self.pending_column = result.get("pending_column")
                raw_cat = result.get("pending_cat_file")
                self.pending_cat_file = Path(raw_cat) if raw_cat else None
            elif self.clarification_rounds == 0:
                self.pending_question = query
                self.clarification_rounds = 1
            else:
                self.pending_question = None
                self.clarification_rounds = 0
            return

        self.pending_question = None
        self.pending_column = None
        self.pending_cat_file = None
        self.clarification_rounds = 0
        self.last_suggestions = list(result.get("suggestions") or [])
        self.history.append(
            {
                "question": query,
                "tables": result.get("selected_tables", []),
                "sql": result.get("sql"),
                "row_count": result.get("row_count", 0),
            }
        )
        if (
            len(self.targets) == 1
            and not result.get("from_cache")
            and not result.get("sql_error")
            and not result.get("checker_flagged")
            and result.get("row_count", 0) > 0
            and result.get("sql")
            and result.get("schema_hash")
            and not has_relative_or_hardcoded_date(query, result["sql"])
        ):
            self.last_cacheable = {
                "cache_file": self.targets[0].cache_file,
                "current_schema_hash": result["schema_hash"],
                "question": query,
                "tables": result.get("selected_tables", []),
                "sql": result["sql"],
            }


def main() -> None:
    """Run the interactive CLI or answer a single question via -q."""
    parser = argparse.ArgumentParser(description="Ask your database questions in plain English.")
    parser.add_argument("-q", "--question", help="Ask a single question and exit.")
    parser.add_argument("--refresh", action="store_true", help="Re-profile the database before answering.")
    parser.add_argument("--no-sql", action="store_true", help="Hide generated SQL queries.")
    args = parser.parse_args()

    try:
        llm = get_llm()

        targets = init_database_targets(llm, find_databases(), build_workflow)
    except Exception as exc:
        raise SystemExit(f"Startup error: {str(exc).splitlines()[0][:200]}") from None

    show_sql = not args.no_sql

    if args.question:
        try:
            result = ask_multi_db(llm, targets, args.question, refresh=args.refresh, trace=True)
            _print_result(result, show_sql=show_sql)
        except Exception as exc:
            print(f"\nError: {str(exc).splitlines()[0][:200]}")
        return

    print("\nAsk-DB ready! Commands: /tables, /refresh, /sql, /trace, /new, /skip, /confirm, exit\n")
    session = ChatSession(targets=targets, show_sql=show_sql, force_refresh=args.refresh)

    while True:
        try:
            prompt_str = "Confirm SQL to cache? [y/next question]: " if session.last_cacheable else "You: "
            user_input = input(prompt_str).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            session.last_cacheable = None
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break
        if session.handle_command(user_input):
            continue

        query = session.prepare_query(user_input)
        if not query:
            continue
        try:
            result = ask_multi_db(
                llm,
                targets,
                query,
                history=session.history,
                refresh=session.force_refresh,
                trace=session.show_trace,
            )
        except Exception as exc:
            session.force_refresh = False
            print(f"\nError: {str(exc).splitlines()[0][:200]}")
            continue
        session.force_refresh = False
        _print_result(result, show_sql=session.show_sql)
        session.record_turn_result(query, result)


if __name__ == "__main__":
    main()
