# Ask DB Agent

A drop-in **LangChain + LangGraph** multi-agent chatbot that lets you query any SQL database in plain English. Drop this folder into any project, run `python chat.py`, and it automatically discovers the database from `.env` (or SQLite files), profiles the schema, and answers questions with formatted results—without changing any code.

## Architecture & Flow

```mermaid
flowchart TD
    Start(["User Question"]) --> Profiler["1. Profiler Agent (profiler_node)"]
    Profiler -->|"Loads catalog_*.json or profiles DB"| Finder["2. Finder Agent (finder_node)"]
    Finder -->|"Needs clarification"| Clarify(["Ask User for Clarification"])
    Finder -->|"Selected tables & schema"| SQLWriter["3. SQL Writer Agent (sql_writer_node)"]
    SQLWriter --> Exec["Execute SQL (execute_sql_node)"]
    Exec -->|"SQL / validation error (retries < 3)"| SQLWriter
    Exec -->|"Success or max retries reached"| Explainer["4. Explainer Agent (explainer_node)"]
    Explainer --> Formatter["5. Formatter Agent (formatter_node)"]
    Formatter --> Answer(["Plain Summary + Formatted Table"])
```

## Agents & Files

| File | Role |
| :--- | :--- |
| `profiler.py` | **Agent 1 (Profiler):** Auto-discovers DBs from `.env` (`DATABASE_URL`, `PG_*`, `DB_*`, `POSTGRES_*`, `MYSQL_*`, `MARIADB_*`, `MSSQL_*`, `ORACLE_*`, `SQLITE_*`) or `.db`/`.sqlite` files, masks sensitive columns (`SENSITIVE`), and saves `catalog_<db>_<hash>.json`. Also selects Groq (`GROQ_API_KEY`) or local Ollama (`get_llm()`). |
| `graph.py` | **LangGraph Workflow (`StateGraph(AgentState)`):** Orchestrates `profiler_node` -> `finder_node` -> `sql_writer_node` -> `execute_sql_node` (read-only validation, row masking, up to 3 retries) -> `explainer_node` -> `formatter_node` (summary + aligned ASCII table). |
| `chat.py` | **CLI Chatbot:** Drop-in entrypoint that connects to the detected database and sends questions into the LangGraph workflow. |
| `requirements.txt` | Python dependencies (`sqlalchemy`, `pydantic`, `langgraph`, `langchain-ollama`, `langchain-groq`, `psycopg2-binary`, `pymysql`). |

## Setup & Usage

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Configure LLM & Database (`.env`):**
   - Put `.env` in this folder or in the parent project folder.
   - Set `GROQ_API_KEY=...` (optional `GROQ_MODEL=...`) to use Groq, or leave it unset to use your local Ollama models (optional `OLLAMA_MODEL=...`).

3. **Run the chatbot:**
   ```powershell
   python chat.py
   ```
   Single-question mode:
   ```powershell
   python chat.py -q "How many orders are there?"
   ```

### Interactive Commands
- `/tables` — list tables and descriptions from the catalog
- `/refresh` — re-run the Profiler agent on the next question
- `/sql` — toggle displaying the generated SQL query
- `exit` / `quit` — exit the chatbot
