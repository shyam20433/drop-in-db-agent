"""Result Checker agent: catches duplicated JOIN totals, bad date filters, and suspicious empty results."""
import json

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from agents.state import AgentState, MAX_CHECK_RETRIES
from db_utils import structured_llm
from safety import mask_sql_literals, sg_dialect


class ResultCheckResult(BaseModel):
    """Structured output from the Result Checker."""

    ok: bool = Field(description="True if the SQL and result look consistent with the question.")
    issue: str = Field(default="", description="Short explanation of the issue when ok is false.")


def check_result_heuristics(sql: str, row_count: int, dialect: str | None = None) -> str | None:
    """Catch duplicated SUM totals across JOINs and case-sensitive empty-result filters."""
    try:
        stmt = sqlglot.parse_one(sql, read=sg_dialect(dialect))
    except Exception:
        return None

    if isinstance(stmt, exp.Select):
        has_join = stmt.find(exp.Join) is not None
        has_sum = any(
            (isinstance(n, exp.Sum) or n.find(exp.Sum) is not None) and n.find(exp.Distinct) is None
            for n in stmt.expressions
        )
        has_group = stmt.args.get("group") is not None
        if has_join and has_sum and not has_group:
            return (
                "SUM() with a JOIN and no GROUP BY may duplicate totals across 1-to-many rows; "
                "aggregate in a subquery or add GROUP BY."
            )

    if row_count == 0 and stmt.find(exp.Where) is not None:
        where_node = stmt.find(exp.Where)
        for eq in where_node.find_all(exp.EQ):
            has_str = any(isinstance(lit, exp.Literal) and lit.is_string for lit in eq.find_all(exp.Literal))
            has_lower = any(isinstance(fn, exp.Lower) for fn in eq.find_all(exp.Lower))
            if has_str and not has_lower:
                return "0 rows returned with a case-sensitive string '=' filter; try LOWER(col) = LOWER('...') or LIKE."

    return None


def make_result_checker_node(llm, dialect: str):
    """Create the LangGraph Result Checker node."""
    checker_llm = structured_llm(llm, ResultCheckResult)

    def result_checker_node(state: AgentState) -> dict:
        if state.get("from_cache") or state.get("check_retries", 0) >= MAX_CHECK_RETRIES:
            return {}

        sql = state.get("sql") or ""
        row_count = state.get("row_count", 0)
        heuristic_issue = check_result_heuristics(sql, row_count, dialect)
        if heuristic_issue:
            return {
                "sql_error": heuristic_issue,
                "check_retries": state.get("check_retries", 0) + 1,
            }

        try:
            masked_sql = mask_sql_literals(sql, dialect)
            sample_preview = json.dumps(state.get("llm_rows", [])[:5], indent=2)
            prompt = (
                "You are the Result Checker. Check if this SQL and result have any of these bugs:\n"
                "1. Duplicated SUM/totals caused by a 1-to-many JOIN.\n"
                "2. Wrong date filter or format.\n"
                "3. Suspiciously empty (0 rows) due to an overly strict filter.\n"
                "If none of these apply, return ok=true.\n\n"
                f"Question: {state['question']}\n"
                f"SQL: {masked_sql}\n"
                f"Row count: {row_count}\n"
                f"Sample rows:\n{sample_preview}"
            )
            check = checker_llm.invoke(prompt)
            if check is not None and not check.ok:
                return {
                    "sql_error": check.issue or "Result check flagged a potential query issue.",
                    "check_retries": state.get("check_retries", 0) + 1,
                }
        except Exception:
            pass
        return {}

    return result_checker_node
