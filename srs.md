# SearchPro Tool and Library Reference

This document lists every third-party tool and library used by SearchPro.
It does not describe product requirements. It explains what each dependency
does, where the project uses it, and why it is there.

---

## 1. Runtime and Language

### Python 3.8+
- The language used for the whole project (Streamlit app, agents, database).
- Standard library modules used by the project:
  - `threading` — background worker thread and cancel `Event`.
  - `queue` — FIFO job queue (`queue.Queue`) in `src/job_queue.py`.
  - `concurrent.futures` — `ThreadPoolExecutor` for parallel web page fetching
    in `src/search_utils.py`.
  - `sqlite3` — local report cache database (`research_cache.db`).
  - `hashlib` — SHA-256 topic hashes for cache keys.
  - `logging` — rotating log file `searchpro.log`.
  - `time` — timing and progress polling.
  - `uuid` — job IDs for the research queue.

---

## 2. User Interface

### Streamlit (`streamlit`)
- **What it does:** Turns a Python script into an interactive web app. It
  reruns the script on every user action and keeps per-session state in
  `st.session_state`.
- **Where used:** `src/main.py`, `src/styles.py`, `src/documentation.py`,
  `src/graph_ui.py`, `src/utils.py`.
- **How used:**
  - Sidebar controls: provider selection, model name, base URL, API key,
    recent report list (open, rename, delete).
  - `st.session_state` stores the active research job and opened report.
  - `st.progress` and `st.empty` show live progress while the worker thread
    runs.
  - `st.chat_message`, `st.chat_input`, `st.form` build the research view.
  - `st.file_uploader` and `st.download_button` handle PDF upload and text
    download.
  - `st.markdown(..., unsafe_allow_html=True)` injects custom CSS from
    `src/styles.py`.
- **Version note:** `st.plotly_chart` is called without newer-only arguments
  so Streamlit 1.28+ works.

### Plotly (`plotly`)
- **What it does:** Creates interactive JavaScript charts from Python.
- **Where used:** `src/graph_ui.py`.
- **How used:** `plotly.graph_objects` draws the research pipeline graph
  (Researcher -> Analyst -> Writer). Nodes change color by state:
  - green = done
  - blue = running
  - grey = waiting
- The figure is rendered inside Streamlit with `st.plotly_chart` in static
  mode (no toolbar) with a transparent background to match the dark theme.

---

## 3. LLM Framework and Agent Graph

### LangChain Core (`langchain-core`)
- **What it does:** Provides the message types, prompt templates, and the
  chat model interface (`BaseChatModel`) used by all providers.
- **Where used:** `src/agents.py`, `src/app_logging.py`.
- **Key classes used:**
  - `ChatPromptTemplate` and `MessagesPlaceholder` — build prompts with
    system instructions, history, and the numbered evidence.
  - `HumanMessage`, `AIMessage` — conversation messages stored in agent
    state and in the checkpointer.
  - `BaseChatModel` — type hint for any provider model.
- **Prompt pipelining:** `prompt | llm` creates a runnable chain. Each agent
  calls `chain.invoke(...)` through `invoke_with_timing`.

### LangGraph (`langgraph`)
- **What it does:** Builds stateful multi-step agent workflows as a graph of
  nodes and edges.
- **Where used:** `src/agents.py`.
- **Key classes used:**
  - `StateGraph` — graph builder over `AgentState`.
  - `END` — final node after the writer.
  - `MemorySaver` — in-memory checkpointer for the graph state.
- **Graph shape (fixed):**
  ```
  researcher -> analyst -> writer -> END
  ```
  The earlier version routed every step through an LLM "supervisor" node.
  That added up to three extra model calls and could loop back to the
  researcher. The graph is now linear and deterministic: three model calls
  total, no routing loops.
- **State:** `AgentState` (a `TypedDict`) holds `messages` (merged with
  `operator.add`), `current_agent`, `research_topic`, `findings`, and
  `final_report`.
- **Execution:** `app.stream(...)` yields the state after each node so the UI
  can update progress. `recursion_limit` is set to 10 as a safety cap.

### Language Model Providers

#### `langchain-ollama` (`ChatOllama`)
- **What it does:** Calls a local Ollama server for text generation.
- **Where used:** `src/agents.py` (`create_llm` when provider is `ollama`).
- **Settings:**
  - Default model: `qwen3.5:4b` (can be changed in the sidebar).
  - `temperature=0.1`, `top_p=0.8`, `top_k=20`, `repeat_penalty=1.1`.
  - `num_predict=512` caps output length for speed.
  - `keep_alive="30m"` keeps the model loaded in memory between the three
    agent stages, so Ollama does not reload it each time.
  - Default endpoint: `http://localhost:11434`.

#### `langchain-google-genai` (`ChatGoogleGenerativeAI`)
- **What it does:** Calls Google Gemini models.
- **Where used:** `src/agents.py` when provider is `google`.
- **Auth:** reads `GOOGLE_API_KEY` from the environment (loaded from `.env`
  by `python-dotenv`, or set from the sidebar before a run).

#### `langchain-groq` (`ChatGroq`)
- **What it does:** Calls Groq-hosted models through an OpenAI-compatible API.
- **Where used:** `src/agents.py` when provider is `groq`.
- **Auth:** reads `GROQ_API_KEY` from the environment.

#### Ollama (external tool)
- **What it does:** Runs large language models locally and serves them over
  HTTP on port 11434.
- **Models on the user's machine:** `qwen2.5:1.5b`, `qwen2.5:3b`,
  `nomic-embed-text:latest`. The app default is `qwen3.5:4b`.
- **Note:** `nomic-embed-text` is an embedding model, not a chat model, so it
  is not used for report generation.

### SearXNG (external tool)
- **What it does:** A self-hosted meta search engine. SearchPro calls its
  JSON API at `GET {SEARXNG_URL}/search?q=<topic>&format=json`.
- **Where used:** `src/search_utils.py` (`search_searxng`).
- **Config:** `SEARXNG_URL` environment variable, default
  `http://localhost:8080`.

---

## 4. Web Search and Page Extraction

### Requests (`requests`)
- **What it does:** HTTP client for Python.
- **Where used:** `src/search_utils.py`.
- **How used:** Calls the SearXNG JSON endpoint with a 10 second timeout and
  raises on HTTP errors.

### Trafilatura (`trafilatura`)
- **What it does:** Downloads web pages and extracts the main article text as
  clean Markdown, removing menus, ads, and boilerplate.
- **Where used:** `src/search_utils.py`.
- **How used:**
  - `trafilatura.fetch_url(url)` downloads a page.
  - `trafilatura.extract(html, output_format="markdown")` returns the main
    content.
  - If a page fails, the original SearXNG snippet is kept.
- **Speed change:** Pages are fetched in parallel with a
  `ThreadPoolExecutor` (one worker per result, up to five), so up to five
  pages download at the same time instead of one after another. Extracted
  page text is capped at 2000 characters per source to shrink LLM prompts.

---

## 5. Storage

### SQLite (`sqlite3`, standard library)
- **What it does:** Embedded file database, no server needed.
- **Where used:** `src/database.py`.
- **How used:** `Database` class stores reports in `research_cache.db`:
  - table `research_cache` (id, topic, topic_hash, report, created_at).
  - SHA-256 `topic_hash` gives O(log n) cache lookup via
    `idx_topic_hash`.
  - `idx_research_cache_created_at` speeds up the recent history query.
  - Cache key includes a provider/model namespace, so the same topic can
    have separate reports per model.

---

## 6. PDF Handling

### pypdf (`pypdf`)
- **What it does:** Pure-Python PDF reader.
- **Where used:** `src/pdf_utils.py`.
- **How used:** `PdfReader(BytesIO(data))` reads an uploaded PDF and
  `page.extract_text()` extracts text from every page.
- Errors of type `PyPdfError` are shown to the user in the UI.

---

## 7. Configuration and Logging

### python-dotenv (`dotenv`)
- **What it does:** Loads environment variables from a `.env` file.
- **Where used:** `src/main.py` (`load_dotenv()` at startup).
- **Used for:** `GOOGLE_API_KEY`, `GROQ_API_KEY`, `SEARXNG_URL`,
  `OLLAMA_MODEL`, `OLLAMA_BASE_URL`.

### Logging (`logging`, standard library)
- **What it does:** Writes rotating structured log lines to `searchpro.log`
  (2 MB per file, 3 backups).
- **Where used:** `src/app_logging.py`, `src/search_utils.py`,
  `src/main.py`.
- **What is logged:** timings, token counts, Ollama metrics, result counts,
  error types, and job start/finish. Prompts, responses, topics, and URLs are
  not logged.
- **`invoke_with_timing`:** wraps every LLM call to log duration and size
  without logging content.

---

## 8. Typing

### typing-extensions (`TypedDict`)
- **What it does:** Backport of typing features for older Python versions.
- **Where used:** `src/agents.py` (`AgentState`, `AgentResponse`).

---

## 9. Project Modules (for reference)

| File | Role |
| --- | --- |
| `src/main.py` | Streamlit UI, sidebar, job submission, progress, report view. |
| `src/agents.py` | LLM factory, three agent chains, linear LangGraph workflow. |
| `src/job_queue.py` | FIFO queue + single background worker thread for research jobs. |
| `src/graph_ui.py` | Plotly pipeline graph figure and Streamlit render helper. |
| `src/search_utils.py` | SearXNG search, parallel page download/extraction, sources section. |
| `src/research_service.py` | Cache-first research runner. |
| `src/database.py` | SQLite report cache, history, rename/delete. |
| `src/pdf_utils.py` | PDF text extraction. |
| `src/utils.py` | Markdown to plain text export, callback helper. |
| `src/styles.py` | Page config and custom dark CSS. |
| `src/app_logging.py` | Rotating file logger and LLM timing wrapper. |
| `src/documentation.py` | In-app documentation page. |

---

## 10. Performance Notes

Changes that make research faster:
1. **Linear graph** — three LLM calls instead of up to six (no supervisor LLM).
2. **`keep_alive="30m"`** — Ollama keeps the model loaded between stages.
3. **`num_predict=512`** — shorter maximum output per stage.
4. **Parallel page fetching** — up to five pages downloaded concurrently.
5. **Snippet cap (2000 chars)** — smaller prompts, faster prompt evaluation.
6. **Model choice** — the default model is `qwen3.5:4b` (set in the sidebar).
7. **Job queue and single worker** — jobs run one at a time on one worker
   thread, avoiding two simultaneous Ollama requests competing for memory and
   CPU.
8. **Report cache** — repeated topics return immediately with no LLM call.
