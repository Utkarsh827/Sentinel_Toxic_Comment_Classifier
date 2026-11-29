"""Sentinel: a local dashboard around the original toxicity notebook pipeline.

Run: streamlit run app.py
No model is trained, downloaded, or replaced when this module runs.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from utils.analytics import LABELS, LABEL_DISPLAY_NAMES, build_analytics
from utils.charts import activity_chart, categories_chart, distribution_chart, score_chart
from utils.history import HistoryStorageError, HistoryStore, records_to_csv
from utils.model_service import (
    InputValidationError,
    ModelLoadError,
    ModelMissingError,
    PredictionError,
    load_bundle,
)
from utils import ui

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("TOXIC_MODEL_DIR", str(ROOT / "model"))).expanduser().resolve()
HISTORY_DB = Path(os.environ.get("TOXIC_HISTORY_DB", str(ROOT / "data/history.sqlite3"))).expanduser().resolve()
LOGGER = logging.getLogger("sentinel")
PAGES = {
    "Dashboard": ":material/grid_view:",
    "Analyze comment": ":material/troubleshoot:",
    "Prediction history": ":material/history:",
    "Model setup": ":material/tune:",
}
EXAMPLES = {
    "Supportive": "Thank you for sharing this helpful information.",
    "Disagreement": "I disagree with your argument, but respect your opinion.",
    "Potentially harmful": "You are an idiot and nobody likes you.",
}
CHART_CONFIG = {"displayModeBar": False, "responsive": True}

st.set_page_config(
    page_title="Sentinel · Toxic Comment Intelligence",
    page_icon=str(ROOT / "assets/favicon.svg"),
    layout="wide",
    initial_sidebar_state="auto",
)
ui.stylesheet(ROOT)


def navigate(page: str) -> None:
    st.session_state["view"] = page


def clear_editor() -> None:
    st.session_state["comment_input"] = ""
    st.session_state.pop("last_result", None)
    st.session_state.pop("last_saved", None)
    st.session_state.pop("analysis_error", None)


def use_example(name: str) -> None:
    st.session_state["comment_input"] = EXAMPLES[name]
    st.session_state.pop("last_result", None)
    st.session_state.pop("last_saved", None)
    st.session_state.pop("analysis_error", None)


def bundle_signature() -> tuple:
    entries = []
    for filename in ("manifest.json", "bundle.joblib"):
        path = MODEL_DIR / filename
        try:
            stat = path.stat()
            entries.append((filename, stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            entries.append((filename, None, None))
    return tuple(entries)


def export_files_present() -> bool:
    return any((MODEL_DIR / name).exists() for name in ("manifest.json", "bundle.joblib"))


@st.cache_resource(show_spinner=False)
def cached_bundle(path: str, signature: tuple):
    # signature intentionally participates in the cache key. Re-exporting a model
    # reloads it instead of retaining the old classifier in a running app.
    return load_bundle(Path(path))


def current_model():
    try:
        return cached_bundle(str(MODEL_DIR), bundle_signature()), None
    except ModelMissingError as exc:
        return None, str(exc)
    except (ModelLoadError, OSError) as exc:
        return None, str(exc)


def sidebar(model, records: list[dict]) -> None:
    with st.sidebar:
        ui.brand()
        ui.html('<div class="nav-label">Workspace</div>')
        for page, symbol in PAGES.items():
            st.button(page, key="nav_" + page.lower().replace(" ", "_"), icon=symbol,
                      type="primary" if st.session_state["view"] == page else "secondary",
                      width="stretch", on_click=navigate, args=(page,))
        ui.html('<div class="sidebar-line"></div><div class="nav-label">Your workspace</div>')
        ui.html('<div style="padding:.2rem .85rem;color:#a4aec9;font-size:.85rem">'
                + f'{len(records):,} saved predictions</div>')
        if model:
            model_status = ui.pill("Model connected", "green", True)
            name = escape(model.model_name)
            detail = "Your trained pipeline is ready to analyze comments."
        elif export_files_present():
            model_status = ui.pill("Connection needs attention", "amber", True)
            name = "Check your model export"
            detail = "Open Model setup to see the compatibility or integrity issue."
        else:
            model_status = ui.pill("Model required", "amber", True)
            name = "Connect your trained model"
            detail = "Export the fitted objects from your original notebook to begin."
        ui.html('<div class="sidebar-model">' + model_status + f'<h4>{name}</h4><p>{detail}</p></div>'
                + '<div class="local-note">' + ui.icon("lock") + 'Processed on your computer</div>')


def show_model_notice(model, detailed: bool = False) -> None:
    if model is not None:
        return
    if export_files_present():
        ui.callout("Your model export could not be connected",
                   "Open Model setup for the specific compatibility or integrity error. Predictions remain unavailable until it is resolved.")
        return
    ui.callout("Your trained model needs to be connected",
               "The supplied notebook does not include its fitted classifier or vectorizer. "
               "Open Model setup to connect those original objects." if detailed else
               "Connect the fitted classifier and vectorizer in Model setup to start analyzing.")


def dashboard(model, records: list[dict]) -> None:
    ui.heading("Moderation overview", "Your comments, signals, and recent activity in one place.", "Dashboard")
    main, action = st.columns([4, 1.15], vertical_alignment="center")
    with main:
        ui.html(ui.pill("Trained model connected", "green", True) if model else
                ui.pill("Connection needs attention" if export_files_present() else "Awaiting trained model", "amber", True))
    with action:
        st.button("Analyze a comment", icon=":material/add:", type="primary", width="stretch",
                  key="dashboard_analyze", on_click=navigate, args=("Analyze comment",))
    ui.hero()
    summary = build_analytics(records)
    ui.metrics(summary)

    left, right = st.columns([.92, 1.35], gap="large")
    with left, st.container(key="panel_distribution"):
        ui.section("Classification breakdown", "Toxic vs. non-toxic comments", "All time")
        st.plotly_chart(distribution_chart(summary), width="stretch", theme=None,
                        config=CHART_CONFIG, key="classification_chart")
        if not records:
            st.caption("Your first saved analysis starts the picture.")
    with right, st.container(key="panel_categories"):
        ui.section("Toxicity categories", "Comments flagged in each category", "6 categories")
        st.plotly_chart(categories_chart(summary), width="stretch", theme=None,
                        config=CHART_CONFIG, key="categories_chart")
        st.caption("A comment can be counted in more than one category.")

    st.write("")
    left, right = st.columns([1.55, .85], gap="large")
    with left, st.container(key="panel_recent"):
        ui.section("Recent predictions", "The latest activity in your workspace")
        if records:
            ui.recent_rows(records)
        else:
            ui.empty("A fresh start for better conversations", "Analyze a comment to see its result and begin your prediction history.")
        st.button("View prediction history", icon=":material/history:", key="dashboard_history",
                  on_click=navigate, args=("Prediction history",))
    with right, st.container(key="panel_pipeline"):
        ui.section("Your trained pipeline", "Built around the existing notebook")
        ui.pipeline_summary()
        st.write("")
        st.button("View model setup", icon=":material/tune:", key="dashboard_model",
                  width="stretch", on_click=navigate, args=("Model setup",))

    if records:
        st.write("")
        with st.container(key="panel_activity"):
            ui.section("Analysis activity", "Daily saved predictions · dates grouped in UTC")
            st.plotly_chart(activity_chart(summary), width="stretch", theme=None,
                            config=CHART_CONFIG, key="activity_chart")
    ui.html('<div class="footnote">Statistics reflect saved predictions in this workspace. Historical notebook scores are kept separate.</div>')


def display_result(result: dict, chart_key: str, saved: bool | None = None) -> None:
    ui.result_card(result)
    ui.html('<div class="result-detail"><span>Model</span><strong>' + escape(result["model_name"]) + '</strong></div>'
            + '<div class="result-detail"><span>Overall confidence</span><strong>Not available</strong></div>')
    st.caption("This multilabel pipeline does not return a single confidence probability for the overall verdict.")
    if result.get("probabilities") is not None:
        ui.section("Category probabilities", "Actual predict_proba outputs")
        st.plotly_chart(score_chart(result), width="stretch", theme=None, config=CHART_CONFIG, key=chart_key)
        st.caption("Each category has its own marginal probability; categories can overlap. These estimates need not add up to 100% and have not been separately calibrated.")
    elif result.get("decision_scores") is not None:
        ui.section("Category decision scores", "Signed model margins · not percentages")
        st.plotly_chart(score_chart(result), width="stretch", theme=None, config=CHART_CONFIG, key=chart_key)
        st.caption("For Linear SVM, positive margins flag a category; zero is the decision boundary. A larger margin is not a confidence percentage.")
    else:
        st.caption("This model supplies category decisions without probabilities or decision scores.")
    for warning in result.get("warnings", []):
        st.warning(warning)
    ui.html('<p class="context-note">The result reflects learned language patterns. Quoted language, sarcasm, and context can change the meaning; review the original comment when needed.</p>')
    if saved is True:
        st.caption(f'Saved to prediction history · inference {result["elapsed_ms"]:.1f} ms')
    elif saved is False:
        st.warning("Analysis completed, but it could not be saved to history. Check that the data folder is writable.")


def analyze(model, store: HistoryStore | None) -> None:
    ui.heading("Understand the comment.", "One comment. Six signals. The context stays with you.", "Analyze comment")
    show_model_notice(model, detailed=True)
    if not model:
        st.button("Open model setup", icon=":material/tune:", key="analyze_setup", on_click=navigate, args=("Model setup",))
    left, right = st.columns([1.35, 1], gap="large")
    with left, st.container(key="panel_editor"):
        ui.section("Analyze a comment", "Paste a sentence or paragraph to see its classification.", "English text")
        st.text_area("Comment to analyze", key="comment_input", height=260, max_chars=10000,
                     placeholder="What does the conversation sound like?\n\nPaste a comment here, and let your trained model identify the signals.",
                     label_visibility="collapsed")
        ui.html('<div class="editor-meta"><span>Original text is preserved in history</span>'
                + f'<span>{len(st.session_state.get("comment_input", "")):,} / 10,000</span></div>')
        actions = st.columns([1.7, 1])
        with actions[0]:
            run = st.button("Analyze Comment", type="primary", icon=":material/auto_awesome:", key="analyze_submit",
                            width="stretch", disabled=model is None)
        with actions[1]:
            st.button("Clear Text", icon=":material/backspace:", key="clear_text", width="stretch", on_click=clear_editor)
        ui.html('<div class="micro-label">Try a comment</div>')
        examples = st.columns(3)
        for column, name in zip(examples, EXAMPLES):
            with column:
                st.button(name, key="example_" + name.lower().replace(" ", "_"), width="stretch",
                          on_click=use_example, args=(name,))
        st.caption("Examples only fill the editor. Every submitted comment is evaluated by the connected model.")

        if run and model is not None:
            st.session_state.pop("last_result", None)
            st.session_state.pop("last_saved", None)
            st.session_state.pop("analysis_error", None)
            try:
                with st.spinner("Reading the signals…"):
                    result = model.predict(st.session_state.get("comment_input", ""))
                saved = False
                if store is not None:
                    try:
                        store.add_prediction(result)
                        saved = True
                    except (HistoryStorageError, ValueError):
                        LOGGER.exception("Could not save completed prediction")
                st.session_state["last_result"] = result
                st.session_state["last_saved"] = saved
                st.rerun()
            except InputValidationError as exc:
                st.session_state["analysis_error"] = str(exc)
            except (PredictionError, ModelLoadError) as exc:
                st.session_state["analysis_error"] = str(exc)
            except Exception:
                LOGGER.exception("Unexpected prediction failure")
                st.session_state["analysis_error"] = "The model could not analyze this comment. Check Model setup, then try again."
        if st.session_state.get("analysis_error"):
            st.error(st.session_state["analysis_error"])
        with st.expander("How the result is decided"):
            st.write("The original cleaner prepares the text, the fitted TF-IDF vectorizer transforms it, and the trained classifier makes six decisions. Any positive category produces TOXIC. No positive categories produces NON-TOXIC.")
            st.write("This app uses the fitted local model. The bundled model was retrained using the supplied dataset and notebook settings; it does not use keyword rules or an external AI service.")

    with right, st.container(key="panel_result"):
        result = st.session_state.get("last_result")
        ui.section("Analysis result", "Model outputs, with their meaning made clear")
        if result:
            if st.session_state.get("comment_input", "") != result["comment"]:
                st.info("This result belongs to the previous submission. Analyze the edited text to update it.")
            display_result(result, "analysis_scores", st.session_state.get("last_saved"))
        else:
            ui.empty("Ready when you are" if model else "Waiting for your model",
                     "Your classification and category signals will appear here after you analyze a comment." if model else
                     "Connect your original trained objects in Model setup. No predictions are generated until they are available.", "shield")
            ui.html('<div class="tag-row" style="justify-content:center">' + ''.join(ui.pill(LABEL_DISPLAY_NAMES[l]) for l in LABELS) + '</div>')


def history(records: list[dict], store: HistoryStore | None) -> None:
    ui.heading("Prediction history", "Every saved analysis, with the original comment and its context.", "Prediction history")
    ui.metrics(build_analytics(records))
    with st.container(key="panel_history"):
        ui.section("Your analysis log", "Search, review, and export saved predictions", f"{len(records):,} saved")
        filters = st.columns([2, 1, 1])
        with filters[0]:
            search = st.text_input("Search comments", placeholder="Search the original comment…", key="history_search")
        with filters[1]:
            classification = st.selectbox("Classification", ["All results", "Toxic", "Non-toxic"], key="history_class")
        with filters[2]:
            time_range = st.selectbox("Time range", ["All time", "Today", "Last 7 days", "Last 30 days"], key="history_range")
        tz = st.selectbox("Display timezone", ["Asia/Kolkata", "UTC", "Europe/London", "America/New_York"], key="history_timezone")
        selected = records
        if search:
            selected = [r for r in selected if search.casefold() in r["comment"].casefold()]
        if classification != "All results":
            wanted = "TOXIC" if classification == "Toxic" else "NON-TOXIC"
            selected = [r for r in selected if r["classification"] == wanted]
        if time_range != "All time":
            days = {"Today": 1, "Last 7 days": 7, "Last 30 days": 30}[time_range]
            today = datetime.now(ZoneInfo(tz)).date()
            first_day = today - timedelta(days=days-1)
            selected = [r for r in selected if first_day <= datetime.fromisoformat(r["timestamp"]).astimezone(ZoneInfo(tz)).date() <= today]
        st.caption(f"Showing {len(selected):,} of {len(records):,} predictions · times displayed in {tz}")
        st.download_button("Export filtered CSV", data=records_to_csv(selected), file_name="sentinel_prediction_history.csv",
                           mime="text/csv", icon=":material/download:", disabled=not selected, key="export_history")
        if not records:
            ui.empty("Your history starts with one comment", "Saved predictions will remain here when you close and reopen the app.", "clock")
            st.button("Analyze your first comment", type="primary", key="history_first", on_click=navigate, args=("Analyze comment",))
        elif not selected:
            ui.empty("No matching predictions", "Try another search term, classification, or time range.", "comments")
        else:
            frame = pd.DataFrame([{
                "ID": r["id"], "Comment": r["comment"], "Classification": r["classification"],
                "Categories": ", ".join(LABEL_DISPLAY_NAMES[l] for l in r["labels"]) or "None flagged",
                "Confidence": f'{r["confidence"]:.1%}' if r["confidence"] is not None else "Not available",
                "Predicted at": ui.local_time(r["timestamp"], tz), "Model": r["model_name"],
            } for r in selected])
            st.dataframe(frame, hide_index=True, width="stretch", height=min(460, 40+36*len(frame)),
                         column_config={"Comment": st.column_config.TextColumn(width="large"),
                                        "Classification": st.column_config.TextColumn(width="small"),
                                        "ID": st.column_config.NumberColumn(width="small")}, key="history_table")
            by_id = {r["id"]: r for r in selected}
            selected_id = st.selectbox("Inspect a saved prediction", list(by_id), key="history_inspect",
                                       format_func=lambda i: f'#{i} · {ui.local_time(by_id[i]["timestamp"], tz)} · {by_id[i]["comment"][:70]}')
            row = by_id[selected_id]
            with st.expander("Original comment and model outputs", expanded=False):
                st.code(row["comment"], language=None, wrap_lines=True)
                display_result(row, "history_scores")
                st.caption(f'Model identifier: {row["model_id"]} · {ui.local_time(row["timestamp"], tz)}')

    with st.expander("Manage saved history"):
        st.write("Clear all predictions from this local workspace. This includes rows hidden by the current filters.")
        confirm = st.checkbox("I understand this deletes all saved predictions.", key="confirm_clear_history", disabled=not records)
        if st.button("Clear all history", icon=":material/delete:", key="clear_history", disabled=not records or not confirm or store is None):
            try:
                deleted = store.clear()
                st.session_state.pop("last_result", None)
                st.session_state.pop("last_saved", None)
                st.session_state["history_cleared"] = deleted
                st.session_state["reset_clear_confirmation"] = True
                st.rerun()
            except HistoryStorageError as exc:
                st.error(str(exc))


def export_cell_source() -> str:
    return (ROOT / "scripts/export_cell.py").read_text(encoding="utf-8")


def model_setup(model, error: str | None) -> None:
    ui.heading("Your model, connected.", "Keep the learning. Upgrade the experience.", "Model setup")
    left, right = st.columns([1.4, 1], gap="large")
    with left, st.container(key="panel_model_setup"):
        ui.section("Model connection", "Use the included trained model or connect a compatible notebook export.")
        if model:
            st.success(f"Connected: {model.model_name}. Integrity and saved prediction parity checks passed.")
            details = {
                "Model": model.model_name,
                "Model identifier": model.model_id,
                "Categories": ", ".join(model.labels),
                "Category probabilities": "Supported" if model.supports_probabilities else "Not available; decision scores shown",
                "Overall confidence": "Not supplied by the original multilabel pipeline",
            }
            for label, value in details.items():
                ui.html(f'<div class="result-detail"><span>{escape(label)}</span><strong style="max-width:350px;overflow-wrap:anywhere;text-align:right">{escape(str(value))}</strong></div>')
        elif export_files_present():
            st.error("Model not connected. " + (error or "Check the exported files and environment."))
        else:
            ui.callout("Original trained artifacts were not supplied", "The notebook contains source code and saved outputs, but no fitted classifier or TF-IDF vocabulary. The dashboard is ready for their export.")
            if error:
                with st.expander("Connection details"):
                    st.write(error)
        st.caption(f"Model folder: {MODEL_DIR}")
        if st.button("Check connection", icon=":material/refresh:", key="check_connection", type="primary"):
            cached_bundle.clear()
            st.session_state["connection_checked"] = True
            st.rerun()
        if st.session_state.pop("connection_checked", False):
            if model:
                st.success("Your trained model is ready.")
            else:
                st.info("A valid export has not been found yet. Follow the steps below, then check again.")

        if model and model.manifest.get("source", {}).get("method") == "retrained_from_supplied_train_csv":
            st.info("The included model was retrained from data/train.csv using the notebook’s selected Linear SVM and TF-IDF settings. The original fitted weights were not supplied. No training is needed to use the app.")
            st.code("python scripts/train_model.py", language="bash")
            st.caption("Optional: rerun training if you intentionally want to replace the bundled model.")
        ui.step(1, "Use the original notebook kernel", "Keep the session containing best_model, tfidf, label_cols, and clean_text. Exporting them preserves the learned weights and fitted vocabulary.")
        ui.step(2, "Run the export cell in that notebook", "Set PROJECT_ROOT to your extracted project folder. This cell exports existing fitted objects; it does not train a model.")
        st.code(export_cell_source(), language="python")
        st.download_button("Download export cell", data=export_cell_source(), file_name="export_model_cell.py",
                           mime="text/x-python", icon=":material/download:", key="download_export_cell")
        ui.step(3, "Match the model's Python environment", "Use the Python major/minor and package versions captured by the exporter. Then verify the bundle and check the connection.")
        st.code("python -m pip install -r requirements-ui.txt -r model/requirements-model.txt\npython scripts/verify_model.py --model-dir model\nstreamlit run app.py", language="bash")
        st.caption("If the original kernel has been closed and no fitted objects were saved, you need the original train.csv to rerun the notebook. That would train new weights; it cannot recover the missing ones.")

    with right:
        with st.container(key="panel_model_contract"):
            ui.section("Built for your pipeline", "Classical NLP · six category outputs")
            ui.pipeline_summary()
            st.write("")
            for label in LABELS:
                ui.html('<div style="padding:.43rem 0;color:#b5c0da;font-size:.87rem">' + escape(LABEL_DISPLAY_NAMES[label]) + '</div>')
            st.caption("The notebook's saved output names Linear SVM as its selected model. The connected export determines the actual active estimator.")
        st.write("")
        with st.container(key="panel_scores_explained"):
            ui.section("Honest model signals")
            st.markdown("**Linear SVM** returns category decisions and signed margins. It does not provide confidence percentages.")
            st.markdown("**Logistic Regression**, if exported from your original notebook, also provides per-category probabilities. They do not form a single overall confidence score.")
            st.caption("Only export and load model files that you trust. Joblib files are executable Python serialization.")
        with st.expander("Compatibility and source notes"):
            st.write("The notebook's original cleaning function is preserved, including its double-escaped regular expressions. Correcting it only at inference would change the inputs seen by the original model.")
            st.write("The exporter records dependency versions, label order, artifact checksum, and probe predictions. The loader rejects incompatible or altered exports instead of silently using them.")
            st.write("See docs/original/MODEL_AUDIT.md for cell-level evidence and the historical notebook metrics. Those values are not the current dashboard statistics.")


def main() -> None:
    st.session_state.setdefault("view", "Dashboard")
    if st.session_state["view"] not in PAGES:
        st.session_state["view"] = "Dashboard"
    if st.session_state.pop("reset_clear_confirmation", False):
        st.session_state["confirm_clear_history"] = False
    model, model_error = current_model()
    store = None
    storage_error = None
    records = []
    try:
        store = HistoryStore(HISTORY_DB)
        records = store.fetch_all()
    except HistoryStorageError as exc:
        storage_error = str(exc)
        store = None
    sidebar(model, records)
    if storage_error:
        st.error("Prediction history is unavailable. " + storage_error)
    if "history_cleared" in st.session_state:
        st.toast(f'{st.session_state.pop("history_cleared")} saved predictions removed.', icon=":material/check_circle:")
    page = st.session_state["view"]
    if page == "Dashboard":
        dashboard(model, records)
    elif page == "Analyze comment":
        analyze(model, store)
    elif page == "Prediction history":
        history(records, store)
    else:
        model_setup(model, model_error)


if __name__ == "__main__":
    main()
