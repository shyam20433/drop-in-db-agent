# Complete End-to-End Workflow (Top to Bottom)

This document traces everything that happens from the moment you start the app until the final answer is printed—including every file, agent, internal LangChain/LangGraph component, and Python library used.

```mermaid
flowchart TD
    Start(["1. Start: run.bat / run.sh / chat.py"]) --> Config["2. db_utils.py: LangSmith + LLM + DB Discovery + RO Engines"]
    Config --> Redact["3. safety.py: redact_question_pii() -> in-memory pii_map"]
    Redact --> Router["4. router_agent.py: route_databases() (if >1 DB)"]
    Router --> Graph["5. workflow.py: StateGraph.stream(stream_mode='updates')"]

    Graph --> Profiler["Node 1: profiler (profiler_agent.py)"]
    Profiler -->|"DB error"| EndNode(["END"])
    Profiler -->|"Confirmed SQL cache hit"| Exec["Node 4: execute_sql (sql_writer_agent.py + safety.py)"]
    Profiler -->|"Cache miss / schema changed"| Finder["Node 2: finder (finder_agent.py)"]

    Finder -->|"Ambiguous or unsure column"| EndNode
    Finder -->|"Selected tables"| Writer["Node 3: sql_writer (sql_writer_agent.py)"]
    Writer --> Exec

    Exec -->|"Error & retries < 3"| Writer
    Exec -->|"Error & max retries"| Explainer["Node 6: explainer (explainer_agent.py)"]
    Exec -->|"Success"| Checker["Node 5: result_checker (checker_agent.py)"]

    Checker -->|"Issue & check_retries < 2"| Writer
    Checker -->|"Passed"| Explainer
    Explainer --> Output["6. chat.py: restore_pii() + Print SQL/Table + Memory/Cache"]
```

---

## Step-by-Step Breakdown (Top to Bottom)

### Step 1: Launch & Environment Setup
- **Files:** [run.bat](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/run.bat), [run.sh](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/run.sh), [chat.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/chat.py)
- **What happens:**
  1. `run.bat` / `run.sh` creates `.venv`, installs `requirements.txt`, and runs `python chat.py`.
  2. At the very top of `chat.py` (before importing LangGraph/LangChain), `configure_langsmith()` runs.
- **Libraries used:**
  - `venv`, `pip`, `argparse`, `os`, `pathlib.Path`
  - `langsmith` / `langchain_core.tracers` (`LangChainTracer` activates automatically when `LANGSMITH_TRACING=true`, `LANGCHAIN_API_KEY`, `LANGSMITH_ENDPOINT`, `LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT` are set; disabled if `LOCAL_ONLY=true`; hides raw inputs/outputs by default).

---

### Step 2: LLM & Database Initialization
- **Files:** [db_utils.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/db_utils.py), [agents/router_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/router_agent.py), [workflow.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/workflow.py)
- **What happens:**
  1. `get_llm()` reads `.env` / environment variables:
     - If `GROQ_API_KEY` is set and `LOCAL_ONLY` is not `true` → calls `Groq.models.list()` (`_pick_groq_model`) and initializes `ChatGroq`.
     - Otherwise → calls `ollama.list()` (`_pick_ollama_model`) and initializes `ChatOllama`.
  2. `find_databases()` scans `DATABASE_URL`, local `.env`, parent project `.env` files, or `.db`/`.sqlite` files, building connection URLs via `databases_from_env()` and `_resolve_driver()`.
  3. `init_database_targets()` creates a read-only SQLAlchemy engine (`create_ro_engine()`) and compiles a `StateGraph(AgentState)` (`build_workflow()`) for each database (`DatabaseTarget`).
- **Libraries used:**
  - `langchain_groq.ChatGroq`, `groq.Groq`
  - `langchain_ollama.ChatOllama`, `ollama`
  - `sqlalchemy` (`create_engine`, `event`, `URL.create`, `make_url`) + DB drivers (`psycopg2`, `pymysql`, `sqlite3`, optional `pyodbc`/`oracledb`)
  - `langgraph.graph.StateGraph`, `langgraph.pregel.Pregel` (via `graph.compile()`, wrapping each node in `RunnableLambda`)

---

### Step 3: User Input, Slash Commands & PII Redaction
- **Files:** [chat.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/chat.py), [safety.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/safety.py), [agents/router_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/router_agent.py)
- **What happens:**
  1. `ChatSession.handle_command()` checks for `/new`, `/tables`, `/sql`, `/trace`, `/refresh`, `/confirm` at any time.
  2. `ChatSession.prepare_query()` handles at most 1 clarification round or saves a confirmed column meaning (`confirm_column_meaning()`).
  3. Before any cloud/local LLM sees the question, `ask_multi_db()` calls `redact_question_pii()` to replace emails, phone numbers, and known PII with placeholders (`<EMAIL_1>`, `<PHONE_1>`, `<PII_1>`). The mapping `pii_map` stays **only in memory** and is never sent to any LLM or written to logs.
- **Libraries used:** `dataclasses`, `re`, `json`, `pathlib.Path`

---

### Step 4: Multi-Database Router (when >1 DB exists)
- **File:** [agents/router_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/router_agent.py)
- **What happens:**
  1. `route_databases()` lists each database and its table names and calls `structured_llm(llm, RouterResult)`.
  2. If 1 database is picked → runs `_invoke_app()` on that DB's compiled LangGraph.
  3. If 2+ databases are picked (cross-service question) → runs each DB's LangGraph separately and merges rows in Python (`_combine_cross_service_results()`, tagging rows with `_database`).
- **Libraries & LangChain internals used:**
  - `pydantic.BaseModel` (`RouterResult`)
  - `RunnableSequence` (`ChatGroq/ChatOllama | PydanticToolsParser`, with `method="json_mode"` / `PydanticOutputParser` fallback)
  - `app.stream(..., stream_mode="updates", config=_langsmith_run_config())`

---

### Step 5: Inside the LangGraph Pipeline (`workflow.py`)

#### Node 1: `profiler` ([agents/profiler_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/profiler_agent.py))
- Inspects live DB metadata via `read_schema()` (`sqlalchemy.inspect`). On DB error, routes straight to `END`.
- Computes `schema_hash()` (`hashlib.sha1`) and loads `sql_cache_*.json` (dropping it automatically if the schema changed).
- Compares live schema with `catalog_*.json` (`schema_matches()`). If new/changed tables exist, `profile()` samples 5 masked rows (`sample_rows()` + `is_sensitive_column()`), calls `structured_llm(llm, TableInfo)`, and saves `catalog_*.json` after **each** table.
- If the exact question is in the confirmed SQL cache → jumps to `execute_sql`; otherwise goes to `finder`.
- **Libraries used:** `sqlalchemy` (`inspect`, `Table`, `MetaData`, `select`), `hashlib`, `json`, `pydantic` (`TableInfo`, `Column`), `PydanticToolsParser`.

#### Node 2: `finder` ([agents/finder_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/finder_agent.py))
- Sends the compact catalog summary + conversation `history` to `structured_llm(llm, FinderResult)`.
- If `needs_clarification=true` or an unsure column matters to the question (`_find_relevant_unsure_column()`) → stops at `END` and asks the user.
- Otherwise builds `table_context` for the selected tables and routes to `sql_writer`.
- **Libraries used:** `pydantic` (`FinderResult`), `PydanticToolsParser`, `re`.

#### Node 3: `sql_writer` ([agents/sql_writer_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/sql_writer_agent.py))
- Builds a dialect-specific prompt with `date.today().isoformat()`, `table_context`, `history`, and any masked retry error (`mask_sql_literals`, `mask_error`).
- Calls `structured_llm(llm, SQLResult)` and strips fences/semicolons (`clean_sql()`).
- **Libraries used:** `datetime.date`, `pydantic` (`SQLResult`), `PydanticToolsParser`, `re`.

#### Node 4: `execute_sql` ([agents/sql_writer_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/sql_writer_agent.py) + [safety.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/safety.py))
- Restores `<EMAIL_1>` / `<PHONE_1>` placeholders **locally** (`restore_pii()`).
- Validates SQL via `validate_read_only_sql()` (`sqlglot.parse` AST):
  - Single `SELECT` / `WITH ... SELECT` / set op only; blocks DML/DDL, `SELECT INTO`, and dangerous functions.
  - Blocks secret columns anywhere (`SELECT`, `WHERE`, `JOIN`, `ORDER BY`, `HAVING`, `SELECT *`, allowing `COUNT(*)`).
  - Allows only tables in `catalog`; blocks system tables/schemas and other schemas.
- Opens a read-only transaction with timeout (`SET TRANSACTION READ ONLY`, `statement_timeout` / `MAX_EXECUTION_TIME`, or SQLite `mode=ro` + `PRAGMA query_only = ON`), runs `con.execute(text(real_sql))`, fetches `MAX_ROWS + 1` (100 max), and calls `con.rollback()`.
- Traces column lineage across CTEs/UNIONs/stars (`trace_sensitive_aliases()` via `sqlglot.lineage.lineage()`):
  - `rows` (local terminal): masks `SECRET_COLUMNS`, keeps names.
  - `llm_rows` (sent to LLM): masks secrets, PII, people-table `name`, and uncertain sources.
- Writes `{time, sql (literals masked as '***'), row_count}` to `audit.log.jsonl` (`_write_audit_log()`).
- On error, loops back to `sql_writer` (up to `MAX_RETRIES = 3`).
- **Libraries used:** `sqlglot`, `sqlglot.exp`, `sqlglot.lineage`, `sqlalchemy.text`, `datetime`, `json`.

#### Node 5: `result_checker` ([agents/checker_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/checker_agent.py))
- Runs deterministic `sqlglot` heuristics (`check_result_heuristics()`):
  - Flags 1-to-many `SUM+JOIN` duplication using catalog foreign keys.
  - Flags `0`-row results caused by case-sensitive string `=` filters.
- Calls `structured_llm(llm, ResultCheckResult)` with masked SQL (prompt explicitly notes string literals are hidden as `'***'`).
- On issue, loops back to `sql_writer` (up to `MAX_CHECK_RETRIES = 2`).
- **Libraries used:** `sqlglot`, `pydantic` (`ResultCheckResult`), `PydanticToolsParser`, `json`.

#### Node 6: `explainer` ([agents/explainer_agent.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/agents/explainer_agent.py))
- Makes **1 LLM call** (`llm.invoke()`) using `llm_rows` and literal-masked SQL to write a 1–2 sentence plain-English summary (falling back to a code summary if the LLM call fails).
- Restores in-memory PII placeholders in the summary (`restore_pii()`).
- Renders the aligned ASCII table in Python (`format_table()`, `format_cell()`).
- **Libraries used:** `json`, `re`, `langchain_core` (`llm.invoke`).

---

### Step 6: Output, Memory & Confirmed SQL Cache
- **File:** [chat.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/chat.py)
- **What happens:**
  1. `_print_result()` prints the SQL (if `/sql` is on) and `Bot: <summary + ASCII table>`.
  2. `ChatSession.record_turn_result()` appends the turn to `history` for follow-ups.
  3. If eligible (single DB, no errors, and `has_relative_or_hardcoded_date()` is `False`), offers `Confirm SQL to cache? [y/next question]` and saves via `save_confirmed_sql()`.

---

## Summary of All Libraries Used

| Layer | Libraries / Tools |
| :--- | :--- |
| **Orchestration** | `langgraph` (`StateGraph`, `Pregel`, `RunnableLambda`, `END`) |
| **LLM & Parsing** | `langchain-core` (`with_structured_output`, `RunnableSequence`, `PydanticToolsParser`, `PydanticOutputParser`), `langchain-groq`, `langchain-ollama` |
| **Observability** | `langsmith` (`LangChainTracer`, `aws.api.smith.langchain.com`) |
| **SQL Safety & Lineage** | `sqlglot` (`parse`, `exp`, `lineage.lineage`, AST transform) |
| **Database Layer** | `sqlalchemy` (`create_engine`, `inspect`, `URL`, `event`, `text`) + `psycopg2-binary`, `pymysql`, `sqlite3`, optional `pyodbc`/`oracledb` |
| **Validation & Config** | `pydantic` (`BaseModel`, `Field`), Python stdlib (`re`, `json`, `hashlib`, `pathlib`, `dataclasses`, `datetime`) |
| **Testing & Eval** | `pytest`, [eval.py](file:///c:/Users/shyam/OneDrive/Desktop/ask%20db%20agent/eval.py) |
