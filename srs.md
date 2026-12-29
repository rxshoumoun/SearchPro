# SearchPro Tool and Library Reference

This document lists every third-party tool and library used by SearchPro.
It does not describe product requirements. It explains what each dependency
does, where the project uses it, and why it is there.

---

## 1. Runtime and Language

### Python 3.10+
- The language used for the whole project (FastAPI app, agents, database).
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

### FastAPI (`fastapi`, `uvicorn`)
- **What it does:** Serves the REST API and the built React UI over HTTP.
- **Where used:** `src/api.py`.
- **How used:**
  - `POST /api/research` queues a research question, or a follow-up when
    `chat_id` is set.
  - `GET /api/jobs/{id}` returns job progress; `POST /api/jobs/{id}/cancel`
    stops a job.
  - `GET/PATCH/DELETE /api/chats` list, rename, delete, and export chats.
  - `POST /api/uploads` accepts one or more PDFs (and an optional
    `chat_id`), extracts text, stores the PDF and text, and returns metadata
    only (no text preview). `GET /api/uploads` lists pending or chat uploads,
    `DELETE /api/uploads/{id}` removes an upload, and
    `GET /api/uploads/{id}/file` serves the original PDF.
  - `POST /api/pdf/extract` extracts text from one uploaded PDF (kept for
    compatibility).
  - `POST/GET /api/logs` collect frontend errors and expose recent log
    entries for debugging.
  - Middleware logs every request with method, path, status, and duration.
- **Static UI:** when `frontend/dist/index.html` exists, the API serves the
  built single-page app.

### React (`react`, `vite`, `react-markdown`, `remark-gfm`)
- **What it does:** Minimal chat UI in `frontend/`.
- **How used:**
  - `App.jsx` holds the open chat, active job, and model settings.
  - Polls `GET /api/jobs/{id}` every 400 ms for stage progress and writer
    preview text.
  - `ReportCard.jsx` renders Markdown, turns valid `[n]` citations into
    links to the source list, and offers Markdown/plain-text download.
  - `citations.js` strips invalid citation numbers and leaves code blocks
    untouched.
  - Vite dev server proxies `/api` to `http://127.0.0.1:8000`.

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
- **Where used:** `src/search_utils.py` (`search_searxng`,
  `tiered_research_search`, `@tool academic_research_search`).
- **Config:** `SEARXNG_URL` environment variable, default
  `http://localhost:8080`.
- **Tiered search:** Tier 1 calls `categories=science` with engines
  `arxiv,google scholar,semantic scholar,crossref` and tags results
  `primary_academic`. Ranking order is: `user_document` (user uploaded PDFs),
  `primary_academic`, related web articles and websites, and last general
  information sites such as Wikipedia. When fewer than
  `min_academic_results` (default 3) results are valid, it also runs a targeted query
  `site:ieeexplore.ieee.org OR site:dl.acm.org OR site:link.springer.com`.
  Tier 2 runs only when Tier 1 returns fewer than `min_academic_results`
  results or fails; it uses `duckduckgo,brave,wikipedia`, drops
  `pinterest.com`, `quora.com`, and `reddit.com`, and tags results
  `secondary_web`. Results are deduplicated by URL, ranked with
  authoritative academic domains (`ieeexplore.ieee.org`, `arxiv.org`,
  `scholar.google.com`, `semanticscholar.org`, `dl.acm.org`, `springer.com`,
  `sciencedirect.com`, `nature.com`, `ncbi.nlm.nih.gov`) first, capped at 8,
  and returned with `title`, `url`, `snippet`, `engine`, and `source_tier`.
  Connection errors and timeouts return an empty list, so the LangGraph
  workflow continues without crashing.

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
  - table `research_cache` (id, topic, topic_hash, report, messages,
    created_at, updated_at).
  - One row is one chat entry. The `messages` JSON column stores every turn
    (question, report, citations, time), so follow-up questions update the
    same row and never create a new database entry.
  - SHA-256 `topic_hash` gives O(log n) cache lookup via
    `idx_topic_hash`.
  - `idx_research_cache_created_at` speeds up the recent history query.
  - Cache key includes a provider/model namespace, so the same topic can
    have separate reports per model.
  - Older databases are migrated in place: missing columns are added and
    existing reports become a single turn.
  - table `uploads` (id, chat_id, filename, text, pdf_data, char_count,
    created_at). `chat_id` is NULL for pending uploads. When a research job
    starts, pending or selected uploads are attached to the new chat, reused
    by follow-ups, and deleted with the chat.

---

## 6. PDF Handling

### pypdf (`pypdf`)
- **What it does:** Pure-Python PDF reader.
- **Where used:** `src/pdf_utils.py`, `src/pdf_export.py` (tests).
- **How used:** `PdfReader(BytesIO(data))` reads an uploaded PDF and
  `page.extract_text()` extracts text from every page.
- Errors of type `PyPdfError` are shown to the user in the UI.
- **Uploaded PDFs in research:** multiple PDFs can be uploaded per chat.
  Each stored PDF becomes a source with `source_tier: user_document` and is
  ranked before `primary_academic` and `secondary_web` sources. The UI does
  not show extracted text; it shows the file list and a warning when a PDF
  has no extractable text. RAG samples chunks across the whole document and
  always keeps the best chunks of uploaded PDFs. If a PDF has no text, the
  upload stays listed with a warning and is skipped as a research source.

### fpdf2 (`fpdf2`)
- **What it does:** Pure-Python PDF writer with core fonts, no extra tools.
- **Where used:** `src/pdf_export.py`.
- **How used:** `GET /api/chats/{id}/export?format=pdf&up_to=N` builds one
  PDF with the chat reports 1 to N (all reports when `up_to` is omitted).
  Markdown is converted to plain text blocks with headings, lists, quotes,
  and code. Each report starts on a new page and ends with its sources.

---

## 7. Configuration and Logging

### python-dotenv (`dotenv`)
- **What it does:** Loads environment variables from a `.env` file.
- **Where used:** `src/api.py` (`load_dotenv()` at app startup).
- **Used for:** `GOOGLE_API_KEY`, `GROQ_API_KEY`, `SEARXNG_URL`,
  `OLLAMA_MODEL`, `OLLAMA_BASE_URL`.

### Logging (`logging`, standard library)
- **What it does:** Writes rotating structured log lines to `searchpro.log`
  (2 MB per file, 3 backups).
- **Where used:** `src/app_logging.py`, `src/api.py`, `src/research_jobs.py`,
  `src/database.py`, `src/job_queue.py`, `src/rag.py`.
- **What is logged:** request method/path/status/duration, job lifecycle,
  agent stages, LLM timings and token counts, Ollama metrics, citation
  refinement counts, database writes, and error types. Prompts, responses,
  page contents, topics, URLs, and API keys are not logged.
- **`log_event`:** writes `event key=value` lines with redacted values and
  request/job/chat context.
- **`log_tools.py`:** CLI and API helper to filter logs by level or event and
  to summarize counts.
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
| `src/api.py` | FastAPI app: research, jobs, chats, PDF, logs, static UI. |
| `src/research_jobs.py` | Job manager, progress snapshots, job runner. |
| `src/agents.py` | LLM factory, three agent chains, linear LangGraph workflow. |
| `src/job_queue.py` | FIFO queue + single background worker thread for research jobs. |
| `src/search_utils.py` | SearXNG search, tiered academic search tool, parallel page extraction, citation refinement. |
| `src/rag.py` | Local embedding RAG over retrieved pages. |
| `src/research_service.py` | Cache-first research, chat turns, follow-up history. |
| `src/database.py` | SQLite chats, turns, uploads, history, rename/delete, migration. |
| `src/pdf_utils.py` | PDF text extraction. |
| `src/pdf_export.py` | Export chat reports as one PDF, with an optional cutoff report. |
| `src/utils.py` | Markdown to plain text export. |
| `src/app_logging.py` | Rotating file logger, structured events, LLM timing wrapper. |
| `src/log_tools.py` | Log parsing, filtering, summary, CLI. |
| `frontend/` | React + Vite chat UI and citation tests. |
| `dev.py` | Start the backend and the Vite dev server with one command. |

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
