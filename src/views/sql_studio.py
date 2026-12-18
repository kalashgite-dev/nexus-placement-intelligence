"""SQL Studio — read-only SQLite workbench for the cohort database."""

from __future__ import annotations

import time

import streamlit as st

from .. import ui
from ..database import SQL_PRESETS, run_read_query, table_counts

STUDENT_COLS = [
    ("student_id", True),
    ("branch", False),
    ("cgpa", False),
    ("backlogs", False),
    ("aptitude_score", False),
    ("technical_score", False),
    ("communication_score", False),
    ("coding_score", False),
    ("internships_count", False),
    ("projects_count", False),
    ("certifications_count", False),
    ("hackathons_count", False),
    ("mock_interviews", False),
    ("placed", False),
    ("salary_lpa", False),
    ("company_tier", False),
    ("hiring_role", False),
]

PREDICTION_COLS = [
    ("id", True),
    ("created_at", False),
    ("student_name", False),
    ("branch", False),
    ("probability", False),
    ("placed_prediction", False),
    ("risk_band", False),
    ("projected_salary_lpa", False),
    ("top_action", False),
    ("model_version", False),
]


def _schema_html(counts: dict[str, int]) -> str:
    def cols_html(columns: list[tuple[str, bool]]) -> str:
        return "".join(
            f'<span class="schema-col{" key" if is_key else ""}">{ui.esc(name)}</span>'
            for name, is_key in columns
        )

    return (
        '<div class="panel schema-panel">'
        '<div class="chart-head"><div class="panel-eyebrow">Database</div>'
        "<h3>SQLite schema</h3>"
        "<p>Two tables. One holds the cohort, one holds predictions saved from the app.</p></div>"
        '<div class="schema-table"><div class="schema-table-head"><b>students</b>'
        f'<span>{counts.get("students", 0):,} rows</span></div>'
        f'<div class="schema-cols">{cols_html(STUDENT_COLS)}</div></div>'
        '<div class="schema-table"><div class="schema-table-head"><b>predictions</b>'
        f'<span>{counts.get("predictions", 0):,} rows</span></div>'
        f'<div class="schema-cols">{cols_html(PREDICTION_COLS)}</div></div>'
        '<div class="schema-tip">The editor is read-only. Only SELECT and WITH statements run, one statement at a time, up to 500 rows. '
        "Edit the query, press Run, and inspect the result.</div>"
        "</div>"
    )


def render() -> None:
    st.markdown(
        ui.page_header(
            "05 / SQL studio",
            "Ask the cohort <span class='grad-text'>directly.</span>",
            "A read-only SQLite workbench. Pick a business question, run it, then edit the SQL to test your own hypothesis.",
        ),
        unsafe_allow_html=True,
    )

    counts = table_counts()
    left, right = st.columns([0.38, 0.62], gap="medium")

    with left:
        st.markdown(_schema_html(counts), unsafe_allow_html=True)

    with right:
        preset_names = list(SQL_PRESETS.keys())
        preset = st.selectbox("Query library", preset_names, key="sql_preset")
        preset_changed = st.session_state.get("_sql_last_preset") != preset
        if preset_changed:
            st.session_state["sql_editor"] = SQL_PRESETS[preset]
            st.session_state["_sql_last_preset"] = preset
            st.session_state.pop("sql_last_result", None)

        sql_text = st.text_area(
            "SQL editor",
            key="sql_editor",
            height=214,
            placeholder="SELECT branch, COUNT(*) AS students FROM students GROUP BY branch;",
        )
        run_col, hint_col = st.columns([0.32, 0.68], vertical_alignment="center")
        with run_col:
            run_clicked = st.button("Run query", key="sql_run", type="primary", width="stretch")
        with hint_col:
            st.markdown(
                '<div class="filter-caption" style="margin:0 0 0 6px;">READ-ONLY · SELECT / WITH · MAX 500 ROWS</div>',
                unsafe_allow_html=True,
            )

        if run_clicked or preset_changed:
            started = time.perf_counter()
            try:
                result = run_read_query(sql_text)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                st.session_state["sql_last_result"] = {
                    "sql": sql_text,
                    "frame": result,
                    "elapsed_ms": elapsed_ms,
                    "error": None,
                    "truncated": bool(result.attrs.get("truncated")),
                }
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                st.session_state["sql_last_result"] = {
                    "sql": sql_text,
                    "frame": None,
                    "elapsed_ms": elapsed_ms,
                    "error": str(exc),
                    "truncated": False,
                }

    result = st.session_state.get("sql_last_result")
    if result is None:
        return

    with st.container(border=True, key="card_sql_result"):
        if result["error"]:
            st.markdown(
                ui.panel_header("Query error", "The read-only runner rejected this statement.", "Result"),
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="sql-error">{ui.esc(result["error"])}</div>', unsafe_allow_html=True)
        else:
            frame = result["frame"]
            rows = len(frame)
            cols = len(frame.columns)
            meta = f"{rows:,} row{'s' if rows != 1 else ''} · {cols} column{'s' if cols != 1 else ''} · {result['elapsed_ms']:.1f} ms"
            if result["truncated"]:
                meta += " · truncated to 500 rows"
            head_l, head_r = st.columns([0.70, 0.30], vertical_alignment="bottom")
            with head_l:
                st.markdown(
                    '<div class="sql-result-head"><div><div class="panel-eyebrow">Result</div>'
                    f"<h3>Query output</h3></div><span class='sql-meta'>{meta}</span></div>",
                    unsafe_allow_html=True,
                )
            with head_r:
                st.download_button(
                    "Download CSV",
                    data=frame.to_csv(index=False).encode("utf-8"),
                    file_name="nexus_query_result.csv",
                    mime="text/csv",
                    key="sql_download",
                    width="stretch",
                )
            st.dataframe(frame, width="stretch", hide_index=True)
