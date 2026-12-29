# SearchPro Project Report: Architecture and Test Results

Date: 2026-12-27

Audience: M.Tech and PhD students, academic scholars, and independent researchers.

## 1. Purpose

SearchPro is a research assistant. It answers a research question with a
report that has valid, traceable citations. After a report exists, the user
can ask for a **further research plan**. The plan is guidance only. It shows
how to turn the topic into a problem statement and how to build a study around
it. It does not do the research for the user.

The core priorities are:

1. Correct output with valid citations. Every citation number must map to a
   real listed source.
2. A guided research plan or set of techniques for the same topic, focused on
   problem statement formulation and study design. It guides the user; it does
   not carry out the work.
3. A simple, fast UI with dark and light themes, and one chat entry per topic.

## 2. Architecture Changes

### 2.1 From Streamlit to FastAPI + React

The old Streamlit UI was replaced with:

- A FastAPI backend in `src/api.py`. It serves the REST API and the built
  React files from `frontend/dist`.
- A React + Vite frontend in `frontend/`. It includes the theme switch, chat
  list, report cards, citation links, progress panel, composer, PDF upload,
  and the research plan card.

Old Streamlit files (`src/main.py`, `src/styles.py`, `src/documentation.py`,
`src/graph_ui.py`, `.streamlit/config.toml`) were removed. Streamlit, Plotly,
and Pandas were removed from `requirements.txt`.

The backend exposes `create_app()` as a factory. This keeps imports free of
side effects and makes tests easy. It starts with:

```bash
python -m uvicorn api:create_app --factory --app-dir src --host 127.0.0.1 --port 8000
```

### 2.2 One Chat Entry per Topic

`src/database.py` stores one row per chat in the `research_cache` table.

- `messages` (JSON) holds every turn for that chat: question, report,
  citations, created at, and turn id.
- `plan` (JSON) holds the research plan for that chat: content, citations,
  and created at.
- A follow-up question calls `append_turn` and updates the same row. It never
  creates a new row.
- Saving a plan calls `save_research_plan` and updates the same row. It never
  creates a new row.
- `init_db` migrates older databases in place. It adds `topic_hash`,
  `messages`, `updated_at`, and `plan` when they are missing. It backfills
  legacy reports as a single turn.
- The topic cache still uses a normalized topic hash and a provider/model
  namespace.

### 2.3 Research Flow and Agents

`src/agents.py` has a linear graph with three stages:

```
Researcher -> Analyst -> Writer -> END
```

- **Researcher:** searches SearXNG, extracts page text in parallel, selects
  evidence, and writes topic-focused findings. RAG over the evidence is used
  when Ollama embeddings are available.
- **Analyst:** interprets the evidence for the topic.
- **Writer:** writes the final Markdown report, then `refine_citations`
  checks every citation and builds the Sources section.
- Follow-ups pass earlier turns as context and keep the search on the chat
  topic.
- Errors raise instead of becoming report text. Quota errors raise
  `APITokenLimitError` and stop the run.
- Provider API keys are passed per request and are never written into
  `os.environ`.

### 2.4 Valid Citations

`src/search_utils.py` does the citation work:

1. `dedupe_results` removes duplicate URLs.
2. `build_sources` makes one numbered source list.
3. `refine_citations` removes citation numbers that have no source, renumbers
   cited sources in order of first use, lists only cited sources, and appends
   a matching `## Sources` section. If no valid citation exists, it lists all
   sources so evidence stays traceable.

The same `refine_citations` function is used for research reports and for
research plans.

In the UI, every report and plan now uses a unique citation anchor prefix
(`<turn id>-source-N` or `plan-source-N`). This fixes a bug where a citation
in a later turn scrolled to the first turn's source card.

### 2.5 Further Research Plan (Guidance Only)

New files and functions:

- `generate_research_plan` in `src/agents.py` writes the plan.
- `build_chat_sources` in `src/research_service.py` collects unique sources
  cited across all turns of a chat.
- `run_plan_job` and `ResearchJobManager.submit_plan` in
  `src/research_jobs.py` run the plan in the background queue.
- `POST /api/chats/{chat_id}/plan` in `src/api.py` starts the plan job.
- `save_research_plan` in `src/database.py` stores the plan on the chat row.
- `src/components/ResearchPlan.jsx` and `MarkdownReport.jsx` in the React UI
  show the plan.

How it works:

- The plan job uses the same single FIFO worker as research jobs. This keeps
  local Ollama memory stable and gives progress messages and a Stop button.
- The planner receives the chat topic, earlier turns as context, and the
  unique sources cited by the chat, numbered like the reports.
- The planner prompt is written for M.Tech and PhD students, academic
  scholars, and independent researchers.
- The plan gives step-by-step guidance under these sections:
  1. Problem Statement
  2. Research Questions and Objectives
  3. Concepts and Literature to Explore
  4. Methods and Techniques to Consider
  5. Building the Work Around the Problem
  6. Feasibility, Risks, and Ethics
  7. Milestones and Next Actions
  8. Search and Reading Techniques
- The prompt tells the model to give guidance only: do not collect data, run
  experiments, write the literature review, or present results as if the
  work were done. The plan must help the user formulate a problem statement
  and build the study around it.
- Citation rules are the same as for reports. Only supplied source numbers
  are allowed. Citations are refined and a Sources section is added
  automatically. If the chat has no stored sources, citation markers are
  removed and no sources are listed.
- The output limit is 2,200 tokens and each section is kept to about 80 to
  130 words so all eight sections fit for small local models.

UI behaviour:

- Every chat shows a "Go deeper: build a research plan" card with a
  "Create research plan" button. The card states that the plan is guidance
  only.
- While the plan is being written, the card shows the live message, elapsed
  time, partial text, and a Stop button.
- When done, the plan appears as a "Further research plan" card with
  guidance marker, timestamp, Regenerate, Copy, `.md`, and `.txt` actions,
  clickable citations, and source cards.
- The plan is stored on the same chat row and is returned by
  `GET /api/chats/{id}` and `GET /api/chats` as `has_plan`.

### 2.6 API Summary

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service status and version |
| POST | `/api/research` | Start research or follow-up job (202) |
| GET | `/api/jobs/{job_id}` | Poll job snapshot and result |
| POST | `/api/jobs/{job_id}/cancel` | Stop a running job |
| GET | `/api/chats` | List chat summaries, including `has_plan` |
| GET | `/api/chats/{chat_id}` | Get chat with turns, citations, and plan |
| POST | `/api/chats/{chat_id}/plan` | Start a research plan job (202) |
| PATCH | `/api/chats/{chat_id}` | Rename chat |
| DELETE | `/api/chats/{chat_id}` | Delete chat |
| GET | `/api/chats/{chat_id}/export?format=md\|txt` | Export report |
| POST | `/api/pdf/extract` | Extract text from a PDF |
| POST/GET | `/api/logs` | Write client logs, read server logs |

### 2.7 Background Jobs

- `src/job_queue.py` is a FIFO queue with one daemon worker.
- `src/research_jobs.py` keeps job snapshots for polling, prunes old finished
  jobs (max 100), supports cancellation, and separates quota, cancel, and
  error states.
- Job snapshots now include `kind` (`research` or `plan`) and streaming
  `partial_output` for the writer and the planner.
- Plan jobs log `plan_requested`, `plan_job_started`,
  `research_plan_started`, `citations_refined`, `db_research_plan_saved`,
  `research_plan_ready`, `plan_job_failed`, and `plan_job_finished`.

### 2.8 Logging

`src/app_logging.py` writes structured `event key=value` lines to
`searchpro.log` with secret redaction and request/job context.
`src/log_tools.py` reads and summarizes logs from the command line, and
`GET /api/logs` serves the same data. Request middleware adds `X-Request-ID`
and logs method, path, status, and duration.

### 2.9 UI and Themes

- React + Vite in `frontend/`.
- Dark theme with coral (`#ff7a66`) and lime (`#b6f04a`) highlights.
- Light theme with red (`#d92d20`) and blue (`#2563eb`) highlights.
- The theme is saved in `localStorage` and applied in `index.html` before
  React loads, so there is no flash.
- Sidebar chat search, active chat marker, rename/delete actions, model
  settings, PDF panel, and mobile drawer.
- Top bar with chat title, turn count, export links, and theme toggle.
- Shared Markdown renderer with citation links, source cards, and copy and
  download actions.
- Progress panel with stage pills, gradient progress bar, elapsed time, live
  output, and Stop.

## 3. Test Report

### 3.1 Environment

- OS: Windows, Git Bash shell
- Python 3.15.2
- Node.js v24.22.1, npm 11.19.1
- Local LLM: Ollama with `qwen3.5:4b`
- Test date: 2026-12-27

### 3.2 Automated Tests

Commands:

```bash
python -m unittest discover -s tests
cd frontend && npm test
cd frontend && npm run build
```

Results:

| Suite | Tests | Result |
| --- | --- | --- |
| `tests/test_api.py` | 20 | Pass |
| `tests/test_research_cache.py` | 19 | Pass |
| `tests/test_search.py` | 24 | Pass |
| `tests/test_agent_graph.py` | 2 | Pass |
| `tests/test_log_tools.py` | 6 | Pass |
| `tests/test_pdf_extraction.py` | 2 | Pass |
| **Python total** | **74** | **OK (2.3 s)** |
| `frontend/src/citations.test.js` | 10 | Pass |
| Frontend build (`vite build`) | 277 modules | Built |

Coverage highlights:

- API: health, validation, research, follow-up in same chat and one row,
  caching, cancel, quota, errors, rename, delete, export, PDF, logs.
- Research plan API: plan saved on same chat row, valid citations after
  refinement, plan gets chat sources and history, unknown chat 404, cloud
  API key rule, planner error handling, cancel without saving.
- Database and service: topic hash, migration and backfill, one row per chat,
  turn append, plan save on same row, plan column in legacy migration,
  source collection across turns with dedupe, history limit, failed or
  cancelled flows not saved.
- Citations and agents: dedupe, invalid citation removal, citation
  renumbering, code-safe linking, plan prompt audience and guidance-only
  rules, plan citation refinement, plan output without sources strips
  citation markers, planner error raised, quota propagation, cancellation
  before next step.
- Frontend helpers: report split, outer fence unwrap, citation linkify for
  single, grouped, invalid, and code cases.

### 3.3 Live End-to-End Test (Ollama)

Services:

- Ollama `http://localhost:11434` with `qwen3.5:4b`: running.
- Backend `http://127.0.0.1:8000`: running.
- SearXNG `http://localhost:8080`: **not running**. Docker, WSL, and a local
  SearXNG install were not found. To run the live flow, a temporary local
  search endpoint was started on port 8080. It returned five real source
  pages (Wikipedia, NOAA, NASA, National Oceanography Centre). It was removed
  after the test. Search through real SearXNG is not verified.

Research and follow-up run:

| Step | Result |
| --- | --- |
| Question: "What causes ocean tides on Earth?" | Completed in 140.1 s |
| Report | 5 sources, 15 citation links, 1 invalid citation removed |
| Follow-up: "How do spring tides and neap tides differ?" | Completed in 95.1 s in same chat |
| Storage | Chat id 8, 2 turns, one database row, total rows stayed 8 |
| Follow-up context | Used earlier turn as context; 4 listed sources, all cited |
| Browser console | No errors |

User interface click-through (same run):

| Action | Result |
| --- | --- |
| Submit question | Queued job shown, three stages shown, report rendered |
| Follow-up in same chat | Top bar showed "2 turns"; both reports rendered |
| Citation click | Scrolled to source card and added highlight class |
| Rename chat | Top bar, sidebar, and API updated |
| Export | Markdown and Text requests returned 200 with attachment names |
| PDF upload | `Documents/effectuation-3-pager.pdf` extracted 6,550 chars, showed text box and download button (file set in the input by script, not the OS picker) |
| Delete chat | Removed from sidebar, API, and database; page returned to New research |

Research plan live run (separate temporary database and backend on port
8001, so user chats were not changed):

| Step | Result |
| --- | --- |
| Click "Create research plan" | Plan job queued, live message and partial text shown |
| First run with 1,100 token limit | Stopped after 4 of 8 sections (cut off mid-section) |
| Fix | Raised planner output limit to 2,200 tokens and asked for concise sections (80 to 130 words each) |
| Second run | About 72 s; 7,447 chars; all 8 sections plus Sources; 18 citation links; 2 cited sources |
| UI | "Further research plan" card with "Guidance only" marker, Regenerate, Copy, `.md`, `.txt`; plan saved on same row (turn count stayed 1) |
| Plan citation click | Highlighted `plan-source-1`; report and plan source ids are unique |
| Console | No errors |

### 3.4 Known Issues and Limits

1. **SearXNG is not running in this environment.** Live research needs
   SearXNG on `http://localhost:8080` or a working `SEARXNG_URL`.
2. **RAG embeddings are skipped.** Both live runs logged
   `rag_embedding_failed` because Ollama does not have
   `nomic-embed-text`. The app falls back to plain evidence text, so
   reports work without embedding-based ranking.
3. **Chat export includes only the last turn.** `GET /api/chats/{id}/export`
   uses the last turn's report. For a multi-turn chat, earlier turns are not
   included. Per-report download actions export that report only.
4. **Stored timestamps display in UTC.** A chat created at 21:18 local time
   showed `15:48` in the UI because database timestamps are UTC and the UI
   does not convert them.
5. **Preview tool clicks.** During the plan live check, browser automation
   clicks did not always trigger React handlers, while script-triggered
   clicks on the same buttons did. The button handlers and API calls worked;
   real mouse clicking should be rechecked by a person.
6. **Plan quality depends on the local model.** Small models may still be
   terse or need Regenerate. The plan is guidance, not verified research
   output.

## 4. How to Run and Verify

```bash
# Backend (serves built UI at http://127.0.0.1:8000)
python -m uvicorn api:create_app --factory --app-dir src --host 127.0.0.1 --port 8000

# Frontend build
cd frontend && npm run build

# Tests
python -m unittest discover -s tests
cd frontend && npm test
```

See `FUTURE_SCOPE.md` for planned work, including hypothesis formulation,
significance testing, and IPR techniques.
