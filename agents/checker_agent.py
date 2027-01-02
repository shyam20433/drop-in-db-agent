"""Result Checker agent: catches duplicated 1-to-many JOIN totals, bad date filters, and suspicious empty results."""
import json
import re

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from agents.state import AgentState, Catalog, MAX_CHECK_RETRIES
from db_utils import structured_llm
from safety import mask_sql_literals, sg_dialect

_FK_RE = re.compile(r"->\s*([A-Za-z0-9_]+)\[")


class ResultCheckResult(BaseModel):
    """Structured output from the Result Checker."""

    ok: bool = Field(description="True if the SQL and result look consistent with the question.")
    issue: str = Field(default="", description="Short explanation of the issue when ok is false.")


def _children_map(catalog: Catalog | None) -> dict[str, set[str]]:
    """Build {parent_table: {child_table, ...}} from catalog foreign keys."""
    children: dict[str, set[str]] = {}
    if not catalog:
        return children
    for child_table, meta in catalog.items():
        for fk in meta.get("schema", {}).get("foreign_keys", []):
            match = _FK_RE.search(fk)
            if match:
                parent_table = match.group(1).lower()
                children.setdefault(parent_table, set()).add(child_table.lower())
    return children


def _sum_duplicates_one_to_many(stmt: exp.Select, catalog: Catalog) -> str | None:
    """Return an error string if SUM() aggregates a parent table joined to an ungrouped child table."""
    children = _children_map(catalog)
    if not children:
        return None

    alias_to_table: dict[str, str] = {}
    subquery_aliases: set[str] = set()
    for tbl in stmt.find_all(exp.Table):
        if tbl.name:
            tname = tbl.name.lower()
            alias_to_table[tname] = tname
            if tbl.alias:
                alias_to_table[tbl.alias.lower()] = tname
    for sub in stmt.find_all(exp.Subquery):
        if sub.alias:
            subquery_aliases.add(sub.alias.lower())

    tables_in_query = set(alias_to_table.values())
    for expr in stmt.expressions:
        if expr.find(exp.Distinct) is not None:
            continue
        for sum_node in expr.find_all(exp.Sum):
            cols = list(sum_node.find_all(exp.Column))
            for col in cols:
                sum_table = None
                if col.table:
                    t_key = col.table.lower()
                    if t_key in subquery_aliases:
                        continue
                    sum_table = alias_to_table.get(t_key)
                else:
                    matches = [
                        t for t in tables_in_query
                        if col.name in catalog.get(t, {}).get("columns", {})
                    ]
                    if len(matches) == 1:
                        sum_table = matches[0]
                if not sum_table:
                    continue
                joined_children = children.get(sum_table, set()) & tables_in_query
                if joined_children:
                    child_list = ", ".join(sorted(joined_children))
                    return (
                        f"SUM() on '{sum_table}' with a 1-to-many JOIN to '{child_list}' "
                        "may duplicate totals; aggregate in a subquery first."
                    )
    return None


def check_result_heuristics(
    sql: str,
    row_count: int,
    dialect: str | None = None,
    catalog: Catalog | None = None,
) -> str | None:
    """Catch duplicated 1-to-many JOIN totals and case-sensitive empty-result filters."""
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
        if has_join and has_sum:
            if catalog and _children_map(catalog):
                dup_msg = _sum_duplicates_one_to_many(stmt, catalog)
                if dup_msg:
                    return dup_msg
            elif stmt.args.get("group") is None:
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


def _needs_llm_check(sql: str, row_count: int, dialect: str | None = None) -> bool:
    """Return True only when a query looks risky enough to justify a Result Checker LLM call."""
    if row_count == 0:
        return True
    try:
        stmt = sqlglot.parse_one(sql, read=sg_dialect(dialect))
    except Exception:
        return True
    if stmt.find(exp.Where) is not None:
        return True
    if stmt.find(exp.Join) is not None and (stmt.find(exp.Sum) is not None or stmt.find(exp.Avg) is not None):
        return True
    return False


def make_result_checker_node(llm, dialect: str):
    """Create the LangGraph Result Checker node."""
    checker_llm = structured_llm(llm, ResultCheckResult)

    def result_checker_node(state: AgentState) -> dict:
        if state.get("from_cache") or state.get("check_retries", 0) >= MAX_CHECK_RETRIES:
            return {}

        sql = state.get("sql") or ""
        row_count = state.get("row_count", 0)
        heuristic_issue = check_result_heuristics(sql, row_count, dialect, catalog=state.get("catalog"))
        if heuristic_issue:
            return {
                "sql_error": heuristic_issue,
                "checker_flagged": True,
                "check_retries": state.get("check_retries", 0) + 1,
            }

        if not _needs_llm_check(sql, row_count, dialect):
            return {}

        try:
            masked_sql = mask_sql_literals(sql, dialect)
            sample_preview = json.dumps(state.get("llm_rows", [])[:5], indent=2)
            prompt = (
                "You are the Result Checker. Check if this SQL and result have any of these bugs:\n"
                "1. Duplicated SUM/totals caused by a 1-to-many JOIN.\n"
                "2. Wrong date filter or format.\n"
                "3. Suspiciously empty (0 rows) due to an overly strict filter.\n"
                "Note: String literals in SQL are intentionally hidden/masked as '***' for privacy—"
                "do NOT flag '***' placeholders (such as LIKE '***' or = '***') as bugs.\n"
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
                    "checker_flagged": True,
                    "check_retries": state.get("check_retries", 0) + 1,
                }
        except Exception:
            pass
        return {}

    return result_checker_node
