import streamlit as st
import os
import time
from threading import Event, Lock
from dotenv import load_dotenv
from pypdf.errors import PyPdfError
from agents import APITokenLimitError, run_research_team
from database import Database
from documentation import show_documentation
from utils import format_to_plaintext
from pdf_utils import extract_pdf_text
from styles import PAGE_CONFIG, apply_custom_styling
from research_service import get_or_run_research, is_error_report
from app_logging import configure_logging, logger
from graph_ui import render_workflow_graph
from job_queue import get_job_queue


STAGE_NAMES = {
    "researcher": "Researcher",
    "analyst": "Analyst",
    "writer": "Writer",
}


def _update_research_job(job, **updates):
    with job["lock"]:
        job.update(updates)


def _open_report(entry):
    st.session_state.pop("current_report", None)
    st.session_state["selected_report"] = entry
    st.session_state["active_page"] = "Research"


def _run_research_job(job, topic, provider, model, base_url, api_key, database):
    cancel_event = job["cancel_event"]
    job_started_at = time.perf_counter()
    logger.info("research_job_started provider=%s model=%s", provider, model)

    def update_live_progress(stage, progress, message, partial=None):
        if cancel_event.is_set():
            return
        updates = {
            "current_agent": stage,
            "progress": progress,
            "status_message": message,
        }
        if partial is not None:
            updates["partial_output"] = partial
        _update_research_job(job, **updates)

    def update_progress(state):
        if cancel_event.is_set():
            return

        current_agent = state.get("current_agent", "")
        progress_by_agent = {
            "researcher": (1 / 3, "Research stage complete. Analyzing findings..."),
            "analyst": (2 / 3, "Analysis complete. Writing the report..."),
            "writer": (0.95, "Report written. Finalizing..."),
        }
        stage_progress = progress_by_agent.get(current_agent)
        if stage_progress:
            progress, message = stage_progress
            logger.info(
                "research_stage_completed stage=%s job_elapsed_ms=%.2f",
                current_agent,
                (time.perf_counter() - job_started_at) * 1000,
            )
            _update_research_job(
                job,
                progress=progress,
                status_message=message,
                current_agent=current_agent,
            )

    def run_workflow():
        if provider == "google" and not api_key:
            raise ValueError("Please enter your Google API key in the sidebar first.")
        if provider == "groq" and not api_key:
            raise ValueError("Please enter your Groq API key in the sidebar first.")

        if provider in ("google", "groq"):
            api_key_environment_variable = {
                "google": "GOOGLE_API_KEY",
                "groq": "GROQ_API_KEY",
            }[provider]
            os.environ[api_key_environment_variable] = api_key
        _update_research_job(
            job,
            progress=0.05,
            status_message="Searching the web and gathering research...",
        )
        result = run_research_team(
            topic,
            callback=update_progress,
            cancel_event=cancel_event,
            provider=provider,
            model=model,
            base_url=base_url,
            on_progress=update_live_progress,
        )
        if cancel_event.is_set():
            return None
        return result

    try:
        result = get_or_run_research(
            topic,
            database,
            run_workflow,
            cache_namespace=f"{provider}:{model}",
        )
        if cancel_event.is_set():
            _update_research_job(job, cancelled=True, status_message="Search stopped.")
        elif result is not None:
            logger.info("research_result_ready cache_hit=%s", result["cached"])
            _update_research_job(
                job,
                result=result,
                progress=1.0,
                status_message="Research complete.",
            )
        elif cancel_event.is_set():
            _update_research_job(job, cancelled=True, status_message="Search stopped.")
        else:
            _update_research_job(
                job,
                error="Research workflow ended without producing a report.",
            )
    except APITokenLimitError:
        _update_research_job(job, quota_exhausted=True)
    except Exception as error:
        error_message = str(error).replace(api_key or "", "[redacted]") if api_key else str(error)
        logger.warning(
            "research_job_failed provider=%s model=%s error_type=%s",
            provider,
            model,
            type(error).__name__,
        )
        _update_research_job(job, error=error_message)
    finally:
        logger.info(
            "research_job_finished provider=%s model=%s duration_ms=%.2f",
            provider,
            model,
            (time.perf_counter() - job_started_at) * 1000,
        )


# Load local configuration, including GOOGLE_API_KEY from the project-root .env file.
load_dotenv()
configure_logging()

# Initialize database
db = Database()

# Configure page
st.set_page_config(**PAGE_CONFIG)
apply_custom_styling()

# Sidebar navigation and model configuration
with st.sidebar:
    st.markdown("<div class='app-brand'>🔎 SearchPro</div>", unsafe_allow_html=True)
    if st.button("＋  New research", key="new_research", use_container_width=True):
        st.session_state.pop("current_report", None)
        st.session_state.pop("selected_report", None)
        st.session_state.pop("landing_prompt", None)
        st.rerun()

    active_page = st.radio(
        "Workspace",
        ("Research", "Documentation"),
        key="active_page",
        label_visibility="collapsed",
    )

    with st.expander("⚙️  Model settings", expanded=False):
        provider_label = st.selectbox(
            "LLM provider",
            ("Ollama (local)", "Google Gemini", "Groq Cloud"),
        )
        provider_by_label = {
            "Ollama (local)": "ollama",
            "Google Gemini": "google",
            "Groq Cloud": "groq",
        }
        provider = provider_by_label[provider_label]
        if provider == "ollama":
            model = st.text_input("Ollama model", value="qwen3.5:4b")
            base_url = st.text_input("Ollama URL", value="http://localhost:11434")
            api_key = None
        elif provider == "groq":
            model = st.text_input("Groq model", value="qwen/qwen3-32b")
            base_url = None
            api_key = st.text_input("Groq API key", type="password")
        else:
            model = st.text_input("Gemini model", value="gemini-3.8-flash")
            base_url = None
            api_key = st.text_input("Google API key", type="password")

    st.divider()
    st.caption("RECENT REPORTS")
    recent_research = db.get_recent_research()

    if recent_research:
        for entry in recent_research:
            report_id = entry["id"]
            select_column, rename_column, delete_column = st.columns([5, 1.5, 1.5])
            with select_column:
                st.button(
                    f"📄 {entry['topic']}",
                    key=f"history_{report_id}",
                    help="Open this report",
                    on_click=_open_report,
                    args=(entry,),
                )
            with rename_column:
                if st.button(
                    "📝",
                    key=f"rename_report_button_{report_id}",
                    help="Rename this report",
                ):
                    st.session_state["renaming_report_id"] = report_id
                    st.session_state.pop("pending_delete_report_id", None)
                    st.session_state[f"rename_report_name_{report_id}"] = entry["topic"]
                    st.rerun()
            with delete_column:
                if st.button(
                    "🗑️",
                    key=f"delete_report_button_{report_id}",
                    help="Delete this report",
                ):
                    st.session_state["pending_delete_report_id"] = report_id
                    st.session_state.pop("renaming_report_id", None)
                    st.rerun()

            if st.session_state.get("renaming_report_id") == report_id:
                with st.form(key=f"rename_report_form_{report_id}"):
                    new_report_name = st.text_input(
                        "Report name",
                        key=f"rename_report_name_{report_id}",
                    )
                    save_rename = st.form_submit_button("Save name")
                    cancel_rename = st.form_submit_button("Cancel")

                if save_rename:
                    try:
                        db.rename_report(report_id, new_report_name)
                    except (KeyError, ValueError) as error:
                        st.error(str(error))
                    else:
                        for report_key in ("current_report", "selected_report"):
                            report = st.session_state.get(report_key)
                            if report and report.get("id") == report_id:
                                report["topic"] = new_report_name.strip()
                        st.session_state.pop("renaming_report_id", None)
                        st.rerun()
                if cancel_rename:
                    st.session_state.pop("renaming_report_id", None)
                    st.rerun()

            if st.session_state.get("pending_delete_report_id") == report_id:
                st.caption(f"Delete **{entry['topic']}**? This cannot be undone.")
                confirm_column, cancel_column = st.columns(2)
                with confirm_column:
                    confirm_delete = st.button(
                        "Confirm delete",
                        key=f"confirm_delete_report_{report_id}",
                    )
                with cancel_column:
                    cancel_delete = st.button(
                        "Cancel",
                        key=f"cancel_delete_report_{report_id}",
                    )
                if confirm_delete:
                    try:
                        db.delete_report(report_id)
                    except KeyError as error:
                        st.error(str(error))
                    else:
                        for report_key in ("current_report", "selected_report"):
                            report = st.session_state.get(report_key)
                            if report and report.get("id") == report_id:
                                st.session_state.pop(report_key, None)
                        st.session_state.pop("pending_delete_report_id", None)
                        st.rerun()
                if cancel_delete:
                    st.session_state.pop("pending_delete_report_id", None)
                    st.rerun()

    st.caption("SearchPro · local-first research")

if active_page == "Documentation":
    show_documentation()
else:
    active_job = st.session_state.get("research_job")
    search_running = bool(active_job and not active_job.get("done"))
    current_report = st.session_state.get("current_report")
    selected_report = st.session_state.get("selected_report")
    report_entry = current_report or selected_report

    if report_entry and is_error_report(report_entry.get("report", "")):
        st.session_state.pop("current_report", None)
        st.session_state.pop("selected_report", None)
        report_entry = None
        st.warning("A failed report was cleared. Start a fresh research request.")

    suggested_topic = None
    if not report_entry and not search_running:
        st.markdown(
            "<div class='empty-state'><h1>Ready when you are.</h1>"
            "<p>What would you like to research?</p></div>",
            unsafe_allow_html=True,
        )
        with st.form(key="landing_research_form"):
            prompt_column, submit_column = st.columns([12, 1])
            with prompt_column:
                landing_topic = st.text_input(
                    "Research question",
                    placeholder="Ask SearchPro to research a topic...",
                    label_visibility="collapsed",
                    key="landing_prompt",
                )
            with submit_column:
                landing_submit = st.form_submit_button("↑", use_container_width=True)

        suggestion_columns = st.columns(3)
        suggestions = (
            ("Explore a topic", "Research the latest advances in renewable energy"),
            ("Compare ideas", "Compare local and cloud AI models"),
            ("Explain with sources", "Explain a complex topic with sources"),
        )
        suggested_topic = None
        for column, (label, prompt) in zip(suggestion_columns, suggestions):
            with column:
                if st.button(label, key=f"suggestion_{label}"):
                    suggested_topic = prompt

    with st.expander("📎  Attach a PDF", expanded=False):
        uploaded_pdf = st.file_uploader(
            "Extract text from a document",
            type=["pdf"],
            label_visibility="collapsed",
        )
        if uploaded_pdf is not None:
            try:
                extracted_pdf_text = extract_pdf_text(uploaded_pdf.getvalue())
            except PyPdfError as error:
                st.error(f"Could not extract text from the uploaded PDF: {error}")
            else:
                if extracted_pdf_text:
                    st.text_area("Extracted PDF text", extracted_pdf_text, height=180)
                    st.download_button(
                        "Download extracted text",
                        data=extracted_pdf_text,
                        file_name=f"{os.path.splitext(uploaded_pdf.name)[0]}.txt",
                        mime="text/plain",
                    )
                else:
                    st.warning("No extractable text was found in this PDF. Scanned pages may require OCR.")

    if report_entry and not search_running:
        submitted_topic = st.chat_input("Ask a follow-up research question...")
    elif not search_running:
        submitted_topic = landing_topic if landing_submit else None
    else:
        submitted_topic = None
    topic = submitted_topic or suggested_topic

    if topic and topic.strip() and not search_running:
        job = {
            "cancel_event": Event(),
            "lock": Lock(),
            "progress": 0.0,
            "current_agent": "",
            "status_message": "Starting research...",
        }
        st.session_state["research_job"] = job
        st.session_state.pop("current_report", None)
        st.session_state.pop("selected_report", None)
        get_job_queue().submit(
            job,
            _run_research_job,
            topic.strip(),
            provider,
            model,
            base_url,
            api_key,
            db,
        )
        search_running = True

    job = st.session_state.get("research_job")
    if job:
        if not job.get("done"):
            st.subheader("Research in progress")
            st.caption("The researcher, analyst, and writer are working through your question.")
            graph_container = st.empty()
            progress_bar = st.progress(0.0)
            status_message = st.empty()
            stop_container = st.empty()
            partial_container = st.empty()
            stop_clicked = stop_container.button(
                "Stop research",
                key="stop_research",
                disabled=job["cancel_event"].is_set(),
            )
            if stop_clicked:
                job["cancel_event"].set()
                _update_research_job(
                    job,
                    status_message="Stop requested. Waiting for the current model request to finish...",
                )

            last_graph_key = None
            last_partial = None
            while not job.get("done"):
                with job["lock"]:
                    progress = job["progress"]
                    message = job["status_message"]
                    current_agent = job.get("current_agent", "")
                    job_status = job.get("status", "queued")
                    queue_position = job.get("queue_position", 0)
                    partial_output = job.get("partial_output", "")
                cancel_requested = job["cancel_event"].is_set()
                if job_status == "queued":
                    message = f"Queued... position {queue_position}"
                elif cancel_requested:
                    message = "Stopping research..."
                stage_label = "Stopping" if cancel_requested else STAGE_NAMES.get(current_agent, "Starting")
                elapsed = time.time() - job.get("started_at", time.time())
                progress_bar.progress(progress)
                if cancel_requested:
                    status_message.warning(f"Stage: {stage_label} · {elapsed:.0f}s · {message}")
                else:
                    status_message.info(f"Stage: {stage_label} · {elapsed:.0f}s · {message}")
                graph_key = (current_agent, round(progress, 2), cancel_requested)
                if graph_key != last_graph_key:
                    render_workflow_graph(
                        graph_container,
                        current_agent=current_agent,
                        progress=progress,
                        active=progress < 1.0 and not cancel_requested,
                        cancelled=cancel_requested,
                        key=f"workflow_graph_active_{current_agent}_{int(progress * 100)}_{int(cancel_requested)}",
                    )
                    last_graph_key = graph_key
                if (
                    partial_output
                    and partial_output != last_partial
                    and current_agent == "writer"
                    and not cancel_requested
                ):
                    partial_container.markdown(partial_output)
                    last_partial = partial_output
                time.sleep(0.25)
            graph_container.empty()
            progress_bar.empty()
            status_message.empty()
            stop_container.empty()
            partial_container.empty()

        if not job.get("displayed"):
            with job["lock"]:
                result = job.get("result")
                error = job.get("error")
                quota_exhausted = job.get("quota_exhausted", False)
                cancelled = job.get("cancelled", False)
            if result is not None:
                st.session_state["current_report"] = result
                st.session_state.pop("selected_report", None)
                if result["cached"]:
                    st.success("Loaded a saved report for this topic and model.")
            elif quota_exhausted:
                st.error(
                    "The Gemini API quota or token limit has been reached. "
                    "Check your Google AI Studio quota and billing, then try again later."
                )
            elif cancelled:
                st.warning("Research stopped. No further stages were started.")
            elif error:
                st.error(f"An error occurred: {error}")
            job["displayed"] = True

    report_entry = st.session_state.get("current_report") or st.session_state.get(
        "selected_report"
    )
    if report_entry and not is_error_report(report_entry.get("report", "")):
        with st.chat_message("user"):
            st.markdown(report_entry["topic"])
        with st.chat_message("assistant"):
            st.caption(f"Research report · {report_entry['date']}")
            with st.expander("Workflow graph", expanded=False):
                render_workflow_graph(
                    st,
                    current_agent="writer",
                    progress=1.0,
                    active=False,
                    key="workflow_graph_report",
                )
            st.markdown(report_entry["report"])

        download_columns = st.columns(2)
        with download_columns[0]:
            st.download_button(
                "Download Markdown",
                data=report_entry["report"],
                file_name=f"{report_entry['topic'].replace(' ', '_')}_report.md",
                mime="text/markdown",
            )
        with download_columns[1]:
            st.download_button(
                "Download plain text",
                data=format_to_plaintext(report_entry["report"]),
                file_name=f"{report_entry['topic'].replace(' ', '_')}_report.txt",
                mime="text/plain",
            )