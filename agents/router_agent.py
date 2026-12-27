"""Multi-database Router agent: selects databases and combines cross-service results."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agents.explainer_agent import format_table
from agents.profiler_agent import read_schema, sql_cache_path
from db_utils import catalog_path, create_ro_engine, structured_llm
from safety import redact_question_pii, restore_pii


class RouterResult(BaseModel):
    """Structured output from the multi-database Router."""

    databases: list[str] = Field(description="One or more database names relevant to the question.")
    reason: str = Field(default="", description="Short reason for picking these databases.")


@dataclass
class DatabaseTarget:
    """Runtime bundle for a single discovered database and its compiled LangGraph."""

    name: str
    engine: Any
    schema: str | None
    cat_file: Path
    cache_file: Path
    app: Any


def _field(entry: DatabaseTarget | dict, key: str):
    """Read an attribute from either a DatabaseTarget object or a dict."""
    return getattr(entry, key) if isinstance(entry, DatabaseTarget) else entry[key]


def _print_node_update(node_name: str, update: dict, prefix: str = "") -> None:
    """Print a concise per-agent status line to the terminal."""
    if not isinstance(update, dict):
        return
    if node_name == "profiler":
        count = len(update.get("catalog", {}))
        mode = "SQL cache hit" if update.get("from_cache") else "catalog ready"
        print(f"{prefix}Profiler Agent  : {count} tables ({mode})")
    elif node_name == "finder":
        if update.get("clarification"):
            print(f"{prefix}Finder Agent    : needs clarification -> {update['clarification']}")
        else:
            tables = ", ".join(update.get("selected_tables", []))
            print(f"{prefix}Finder Agent    : selected tables [{tables}]")
    elif node_name == "sql_writer":
        print(f"{prefix}SQL Writer Agent: {update.get('sql', '')}")
    elif node_name == "execute_sql":
        if update.get("sql_error"):
            print(f"{prefix}Executor        : error (retry {update.get('retries', 0)}) -> {update['sql_error']}")
        else:
            print(f"{prefix}Executor        : returned {update.get('row_count', 0)} row(s)")
    elif node_name == "result_checker":
        if update.get("sql_error"):
            print(f"{prefix}Result Checker  : flagged -> {update['sql_error']}")
        else:
            print(f"{prefix}Result Checker  : passed")
    elif node_name == "explainer":
        print(f"{prefix}Explainer Agent : formatted final answer")


def _invoke_app(app, payload: dict, trace: bool = False, db_label: str | None = None) -> dict:
    """Run a compiled LangGraph app, optionally streaming per-agent results to the terminal."""
    if not trace:
        return app.invoke(payload)

    state = dict(payload)
    prefix = f"[{db_label}] " if db_label else ""
    for event in app.stream(payload, stream_mode="updates"):
        for node_name, update in event.items():
            _print_node_update(node_name, update, prefix=prefix)
            if isinstance(update, dict):
                state.update(update)
    return state


def route_databases(llm, question: str, db_catalogs: dict[str, dict], trace: bool = False) -> list[str]:
    """Router agent: pick one or more databases relevant to the user's question."""
    if len(db_catalogs) <= 1:
        return list(db_catalogs.keys())

    router_llm = structured_llm(llm, RouterResult)
    db_lines = [
        f"- {db_name}: tables [{', '.join(catalog.keys()) if catalog else 'empty'}]"
        for db_name, catalog in db_catalogs.items()
    ]
    prompt = (
        "You are the Router agent. Pick the minimum list of databases needed to answer the question.\n"
        "Pick multiple databases ONLY if the question spans multiple services.\n\n"
        f"Databases:\n" + "\n".join(db_lines) + f"\n\nQuestion: {question}"
    )
    res = router_llm.invoke(prompt)
    picked = [d for d in res.databases if d in db_catalogs] or list(db_catalogs.keys())
    if trace:
        print(f"Router Agent    : selected database(s) [{', '.join(picked)}]")
    return picked


def _combine_cross_service_results(question: str, results_by_db: list[tuple[str, dict]]) -> dict:
    """Merge rows and summaries returned by separate service databases."""
    combined_rows: list[dict] = []
    all_cols = ["_database"]
    sqls: list[str] = []
    summaries: list[str] = []

    for db_name, res in results_by_db:
        if res.get("sql"):
            sqls.append(f"[{db_name}] {res['sql']}")
        if res.get("answer"):
            summaries.append(f"[{db_name}] {res['answer'].splitlines()[0]}")
        for col in res.get("columns", []):
            if col not in all_cols:
                all_cols.append(col)
        for row in res.get("rows", []):
            combined_rows.append({"_database": db_name, **row})

    table_str = format_table(all_cols, combined_rows) if combined_rows else "No matching records found across services."
    combined_answer = "\n".join(summaries) + (f"\n\n{table_str}" if combined_rows else "")
    return {
        "question": question,
        "sql": "\n".join(sqls),
        "columns": all_cols,
        "rows": combined_rows,
        "row_count": len(combined_rows),
        "answer": combined_answer,
        "from_cache": False,
        "retries": 0,
    }


def ask_multi_db(
    llm,
    db_entries: list[DatabaseTarget | dict],
    question: str,
    history: list[dict] | None = None,
    refresh: bool = False,
    trace: bool = False,
) -> dict:
    """Route a question across one or more databases, combining cross-service results in code."""
    history = history or []
    masked_q, pii_map = redact_question_pii(question)
    masked_history = [
        {**item, "question": redact_question_pii(item.get("question", ""))[0]}
        for item in history
    ]
    payload = {"question": masked_q, "pii_map": pii_map, "history": masked_history, "refresh": refresh}
    if len(db_entries) == 1:
        entry = db_entries[0]
        res = _invoke_app(_field(entry, "app"), payload, trace=trace)
        if res.get("pending_column"):
            res["pending_cat_file"] = str(_field(entry, "cat_file"))
        return res

    db_catalogs = {}
    for entry in db_entries:
        name = _field(entry, "name")
        cat_file = _field(entry, "cat_file")
        if cat_file.exists():
            db_catalogs[name] = json.loads(cat_file.read_text())
        else:
            db_catalogs[name] = read_schema(_field(entry, "engine"), _field(entry, "schema"))

    picked = route_databases(llm, masked_q, db_catalogs, trace=trace)
    if len(picked) == 1:
        target = next(e for e in db_entries if _field(e, "name") == picked[0])
        res = _invoke_app(_field(target, "app"), payload, trace=trace, db_label=_field(target, "name"))
        res["database"] = _field(target, "name")
        if res.get("pending_column"):
            res["pending_cat_file"] = str(_field(target, "cat_file"))
        return res

    results_by_db = [
        (
            name,
            _invoke_app(
                _field(next(e for e in db_entries if _field(e, "name") == name), "app"),
                payload,
                trace=trace,
                db_label=name,
            ),
        )
        for name in picked
    ]
    return _combine_cross_service_results(question, results_by_db)


def init_database_targets(llm, db_infos: list[dict], graph_builder) -> list[DatabaseTarget]:
    """Create read-only engines and compiled LangGraph apps for all discovered databases."""
    targets: list[DatabaseTarget] = []
    for info in db_infos:
        engine = create_ro_engine(info["url"])
        cat_file = catalog_path(info["url"], info["schema"])
        print(f"Database [{info['name']}]:", engine.url.render_as_string(hide_password=True))
        targets.append(
            DatabaseTarget(
                name=info["name"],
                engine=engine,
                schema=info["schema"],
                cat_file=cat_file,
                cache_file=sql_cache_path(cat_file),
                app=graph_builder(llm, engine, cat_file, info["schema"]),
            )
        )
    return targets
