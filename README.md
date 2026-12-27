# Ask DB Agent

A drop-in **LangChain + LangGraph** multi-agent chatbot that lets you query any SQL database in plain English. Drop this folder into any project and run one command (`run.bat` / `run.sh` or `python chat.py`)—no code edits required.

## Architecture & Agent Flow

```mermaid
flowchart TD
    Start(["User Question + History"]) --> Router{"Router Agent (router_agent.py)"}
    Router -->|"1 or more DBs"| Profiler["1. Profiler Agent (profiler_agent.py)"]
    Profiler -->|"Confirmed SQL cache hit"| Exec["Execute SQL (sql_writer_agent.py + safety.py)"]
    Profiler -->|"Cache miss / schema changed"| Finder["2. Finder Agent (finder_agent.py)"]
    Finder -->|"Ambiguous or unsure column"| Clarify(["Ask User Once & Save Meaning"])
    Finder -->|"Selected tables & schema"| SQLWriter["3. SQL Writer Agent (sql_writer_agent.py)"]
    SQLWriter --> Exec
    Exec -->|"SQL / safety error (retries < 3)"| SQLWriter
    Exec -->|"Max retries or success"| Checker["4. Result Checker (checker_agent.py)"]
    Checker -->|"Suspicious join/filter (retries < 2)"| SQLWriter
    Checker -->|"Passed"| Explainer["5. Explainer Agent (explainer_agent.py)"]
    Explainer --> Answer(["Plain Summary + Code Table"])
```

## Project Structure

| File | Role |
| :--- | :--- |
| `chat.py` | **CLI Chatbot:** Interactive terminal entrypoint with conversation memory, `/tables`, `/refresh`, `/sql`, `/confirm`, and `-q "..."`. |
| `workflow.py` | **LangGraph Workflow:** Compiles `StateGraph(AgentState)` connecting all agent nodes and conditional retry/cache edges. |
| `db_utils.py` | **DB & LLM Utilities:** Auto-discovers `.env` / SQLite DBs, opens SQLite read-only (`mode=ro` + `PRAGMA query_only`), and selects Groq or local Ollama (`LOCAL_ONLY=true`). |
| `safety.py` | **Safety & Masking:** `sqlglot` AST read-only validator, `SELECT` alias tracing, PII/secret masking, and SQL literal/error redaction. |
| `agents/state.py` | **Shared State:** `AgentState` TypedDict and retry/row-limit constants. |
| `agents/router_agent.py` | **Router Agent:** Picks 1 or more service DBs and combines cross-service results in code. |
| `agents/profiler_agent.py` | **Profiler Agent:** Compares live schema, saves `catalog_<db>_<hash>.json` after each table, and manages `sql_cache_<db>.json`. |
| `agents/finder_agent.py` | **Finder Agent:** Selects relevant tables, asks for clarification, and confirms unsure column meanings once. |
| `agents/sql_writer_agent.py` | **SQL Writer & Executor:** Generates dialect-aware read-only SQL and runs it in a rolled-back transaction. |
| `agents/checker_agent.py` | **Result Checker:** Catches duplicated `SUM()` totals across `JOIN`s, bad date filters, and suspicious empty results. |
| `agents/explainer_agent.py` | **Explainer Agent:** Generates a 1-call plain-English summary and code-rendered ASCII table. |
| `run.bat` / `run.sh` | One-command launchers that create `.venv`, install `requirements.txt`, and start `chat.py`. |
| `eval.py` | 30-question benchmark on a 7-table sample SQLite database (`--mock` for offline runs). |
| `tests/test_askdb.py` | Pytest suite covering discovery, `sqlglot` safety, masking, retries, router, memory, checker, column confirm, and cache. |

## Setup & Usage

### Quick Start
Windows:
```powershell
run.bat
```
macOS / Linux:
```bash
./run.sh
```

### Configuration (`.env`)
- Put `.env` in this folder or the parent project folder (for microservices, put only `GROQ_API_KEY` or `LOCAL_ONLY=true` here so all service `.env` files are scanned).
- Set `GROQ_API_KEY=...` (optional `GROQ_MODEL=...`) to use Groq, or set `LOCAL_ONLY=true` to force local Ollama (optional `OLLAMA_MODEL=...`).
- Optional **LangSmith** tracing: set `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY=...`, and `LANGCHAIN_PROJECT=ask-db-agent` in `.env` (automatically disabled when `LOCAL_ONLY=true`, and hides raw inputs/outputs by default).

### Tests & Evaluation
```powershell
python -m pytest -v
python eval.py --mock   # or: python eval.py (live LLM)
```
