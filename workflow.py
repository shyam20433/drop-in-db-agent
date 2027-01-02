"""LangGraph StateGraph wiring: Profiler -> Finder -> SQL Writer -> Execute -> Result Checker -> Explainer."""
from pathlib import Path

from langgraph.graph import END, StateGraph

from agents.checker_agent import make_result_checker_node
from agents.explainer_agent import make_explainer_node
from agents.finder_agent import make_finder_node
from agents.profiler_agent import make_profiler_node
from agents.sql_writer_agent import make_execute_sql_node, make_sql_writer_node
from agents.state import AgentState, MAX_RETRIES


def build_workflow(
    llm,
    engine,
    cat_file: Path,
    schema_name: str | None = None,
    timeout_ms: int = 5000,
    audit_log_path: Path | None = None,
):
    """Build and compile the LangGraph multi-agent workflow for one database."""
    dialect = engine.dialect.name

    def route_after_profiler(state: AgentState) -> str:
        if state.get("clarification"):
            return "end"
        return "execute_sql" if state.get("from_cache") else "finder"

    def route_after_finder(state: AgentState) -> str:
        return "end" if state.get("clarification") else "sql_writer"

    def route_after_execute(state: AgentState) -> str:
        if state.get("sql_error"):
            return "sql_writer" if state.get("retries", 0) < MAX_RETRIES else "explainer"
        return "explainer" if state.get("from_cache") else "result_checker"

    def route_after_check(state: AgentState) -> str:
        return "sql_writer" if state.get("sql_error") else "explainer"

    graph = StateGraph(AgentState)
    graph.add_node("profiler", make_profiler_node(llm, engine, cat_file, schema_name))
    graph.add_node("finder", make_finder_node(llm, schema_name))
    graph.add_node("sql_writer", make_sql_writer_node(llm, dialect))
    graph.add_node(
        "execute_sql",
        make_execute_sql_node(
            engine,
            schema_name=schema_name,
            timeout_ms=timeout_ms,
            audit_log_path=audit_log_path,
        ),
    )
    graph.add_node("result_checker", make_result_checker_node(llm, dialect))
    graph.add_node("explainer", make_explainer_node(llm, dialect))

    graph.set_entry_point("profiler")
    graph.add_conditional_edges(
        "profiler",
        route_after_profiler,
        {"end": END, "execute_sql": "execute_sql", "finder": "finder"},
    )
    graph.add_conditional_edges("finder", route_after_finder, {"end": END, "sql_writer": "sql_writer"})
    graph.add_edge("sql_writer", "execute_sql")
    graph.add_conditional_edges(
        "execute_sql",
        route_after_execute,
        {"sql_writer": "sql_writer", "explainer": "explainer", "result_checker": "result_checker"},
    )
    graph.add_conditional_edges("result_checker", route_after_check, {"sql_writer": "sql_writer", "explainer": "explainer"})
    graph.add_edge("explainer", END)

    return graph.compile()
