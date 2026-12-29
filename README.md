# SearchPro Research Agent 🤖

An AI-powered research assistant that generates comprehensive reports using a multi-agent system.
It has a FastAPI backend and a React chat UI.

## Features

- 🔍 Multi-agent research system (Researcher, Analyst, Writer)
- 🌐 SearXNG search results enriched with extracted Markdown page content
- 🎓 Tiered academic search tool: arXiv, Google Scholar, Semantic Scholar, and CrossRef (science category) first, including IEEE/ACM/Springer papers; general web fallback (DuckDuckGo, Brave, Wikipedia) only when fewer than 3 valid academic results are found or the academic query fails. Results are deduplicated by URL, authoritative academic domains rank first, and each result carries `source_tier` (`primary_academic` or `secondary_web`)
- 🧠 Local RAG with Ollama embeddings (`nomic-embed-text`); user uploaded PDFs have top priority, so their best passages are always included in the evidence
- 💬 One chat entry per topic: follow-up questions stay in the same chat and are stored as turns in one database row
- 📎 Valid citations: invalid citation numbers are removed, cited sources are renumbered, and the Sources list matches the report
- ⚡ Parallel page fetching and one background worker for stable latency
- 💾 SQLite chat cache keyed by normalized topic hash; repeated topics return without an LLM call
- 🗂️ Browse, rename, and delete previous chats
- 📝 Export reports in Markdown, Plain Text, or one PDF with all reports in the chat (optionally up to a chosen report)
- 📄 Attach multiple PDFs per chat. Extracted text is stored with the chat and used first in research as an academic source. The UI shows only the file list, with no extracted text preview. Source order: user PDFs, then academic papers, then related web articles and websites, then general information sites such as Wikipedia
- 🧭 Guided research plan per chat: problem statement framing, research questions, concepts, methods, roadmap, risks, milestones, and search techniques. Guidance only, with valid citations
- 🎯 Built for M.Tech/PhD students, academic scholars, and independent researchers
- 📋 Structured logging to `searchpro.log` with a CLI and API to inspect events

## Requirements

- Python 3.10+
- Node.js 20+
- Ollama with the `qwen3.5:4b` model (default), or a Google or Groq API key
- SearXNG with JSON output enabled

## Installation

1. Clone the repository:
```bash
git clone https://github.com/rxshoumoun/searchpro.git
cd searchpro
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Install and build the React UI:
```bash
cd frontend
npm install
npm run build
cd ..
```

4. Start the SearXNG Docker container with JSON output enabled and set
   `SEARXNG_URL` if it is not available at `http://localhost:8080`:

   ```bash
   export SEARXNG_URL="http://localhost:8080"
   ```

   The research agent uses a tiered search tool on this SearXNG instance:
   Tier 1 queries `categories=science` with engines `arxiv,google scholar,semantic scholar,crossref`
   (plus a targeted `site:ieeexplore.ieee.org OR site:dl.acm.org OR site:link.springer.com` query when needed).
   Tier 2 queries `duckduckgo,brave,wikipedia` and drops `pinterest.com`, `quora.com`, and `reddit.com`.
   If SearXNG is unreachable, the search returns an empty list and the workflow continues without crashing.

5. For local inference, install and start Ollama, then download the chat
   model and the embedding model for RAG:

   ```bash
   ollama pull qwen3.5:4b
   ollama pull nomic-embed-text
   ```

   `nomic-embed-text` ranks text passages for RAG (retrieval-augmented
   generation, which picks the most useful passages from uploaded PDFs and web
   pages). If this model is missing or Ollama cannot be reached, the app shows
   a warning in the UI and logs `rag_embedding_unavailable` with
   `fallback=plain_evidence`. Research still runs with plain evidence text.

   Ollama's default endpoint is `http://localhost:11434`; set the endpoint in
   the app's model settings if your server uses a different address.
   Alternatively, select Google Gemini or Groq Cloud and enter an API key.
   Keys can also come from `.env` (`GOOGLE_API_KEY`, `GROQ_API_KEY`).

## Run

### Single command (frontend + backend)

Start the backend and the Vite dev server together from the project root:

```bash
python dev.py
```

- Backend: `http://127.0.0.1:8000`
- Frontend (hot reload): `http://127.0.0.1:5173`
- Stop both: press `Ctrl+C` in that terminal.

### Run backend only

Start the backend. It also serves the built React UI at `http://127.0.0.1:8000`:

```bash
python src/api.py
```

Stop it with `Ctrl+C` in the same terminal.

### Run frontend and backend in separate terminals

```bash
# terminal 1: backend
python src/api.py

# terminal 2: Vite dev server on http://127.0.0.1:5173 (proxies /api to :8000)
cd frontend
npm run dev
```

Stop each one with `Ctrl+C` in its own terminal.

## Usage

1. Select Ollama (local), Google Gemini, or Groq Cloud in Model settings
2. Enter an API key when a cloud provider is selected
3. Type a research question and press Enter
4. Watch the Researcher, Analyst, and Writer stages
5. Ask follow-up questions in the same chat; they are added as turns to the same chat entry
6. Open a source citation `[1]` in a report to jump to its source, or download the report as Markdown or plain text
7. Click **PDF** in the top bar to download all reports in the chat as one PDF. When a chat has more than one report, choose **All reports** or **Up to report N** in the dropdown next to it to export only the first N reports
8. Click **Create research plan** under a report to get step-by-step guidance for framing a problem statement and building the study around it. The plan is guidance only, is saved on the same chat, and cites uploaded PDFs first
9. Optionally attach one or more PDFs in the **Attach PDFs** panel. Uploaded PDFs are saved with the current chat (or the next research when no chat is open) and are used as the top-priority source in the report. A cited uploaded PDF is listed first as source `[1]`. Remove an upload with its **X** button

## Logging and debugging

App logs go to `searchpro.log` (rotating file). Each line uses
`event key=value` pairs and never includes prompts, page content, or API keys.

```bash
# recent warnings and errors
python src/log_tools.py --level WARNING --limit 50

# count by level and event
python src/log_tools.py --summary --limit 500

# only one event type
python src/log_tools.py --event research_job_failed
```

The API also exposes `GET /api/logs?limit=100&level=WARNING&event=...` and
collects frontend errors through `POST /api/logs`.

Useful events: `api_request`, `research_requested`, `research_job_started`,
`research_sources_ready`, `research_stage_completed`, `llm_call_completed`,
`citations_refined`, `db_turn_appended`, `research_job_failed`,
`research_job_cancelled`, `rag_evidence_selected`, `rag_embedding_unavailable`,
`client_log`.

When RAG embeddings fail, the log line has `reason=model_missing` (or
`ollama_unreachable`) and `fallback=plain_evidence`. Run
`ollama pull nomic-embed-text` to fix a missing embedding model.

## Tests

```bash
# Python: API, database, agents, citations, RAG helpers, logs, PDF
python -m unittest discover -s tests

# React: citation rendering helpers
cd frontend
npm test
```

## Project structure

```
searchpro/
├── src/
│   ├── api.py              # FastAPI app and REST endpoints
│   ├── research_jobs.py    # Background job manager and job snapshots
│   ├── job_queue.py        # FIFO worker queue
│   ├── research_service.py # Cache, chat creation, follow-up turns
│   ├── database.py         # SQLite chats and turns (one row per chat)
│   ├── agents.py           # Researcher -> Analyst -> Writer graph + research plan planner
│   ├── rag.py              # Lightweight local RAG over search pages
│   ├── search_utils.py     # SearXNG search, tiered academic search tool, citation refinement
│   ├── app_logging.py      # Structured logging helpers
│   ├── log_tools.py        # Log inspection CLI
│   ├── pdf_utils.py        # PDF text extraction
│   ├── pdf_export.py       # Chat reports to a single PDF
│   └── utils.py            # Markdown to plain text
├── dev.py                  # Run backend and frontend with one command
├── frontend/               # React + Vite UI
│   └── src/
│       ├── App.jsx
│       ├── api.js
│       ├── citations.js
│       └── components/
└── tests/                  # Python unittest suite
```

See `PROJECT_REPORT.md` for architecture changes and test results,
`FUTURE_SCOPE.md` for planned work, `srs.md` for tool and library details,
and `DEPLOYMENT.md` for a simple testing, desktop bundle, and free hosting guide.

## Contributing

Pull requests are welcome. For major changes, please open an issue first.

---
Made with ❤️ by **Rohan Jadhav**
