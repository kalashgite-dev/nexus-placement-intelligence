"""Cohort analytics with live filters and interactive Altair charts."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from .. import ui
from ..config import BRANCHES, BRANCH_LABELS
from ..ui import BRANCH_COLORS, style_chart

SKILL_COLS = ["aptitude_score", "technical_score", "communication_score", "coding_score"]
SKILL_LABELS = ["Aptitude", "Technical", "Communication", "Coding"]
SKILL_MAP = dict(zip(SKILL_COLS, SKILL_LABELS))
CGPA_BINS = [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.01]
CGPA_LABELS = ["5.0–5.5", "5.5–6.0", "6.0–6.5", "6.5–7.0", "7.0–7.5", "7.5–8.0", "8.0–8.5", "8.5–9.0", "9.0–9.5", "9.5+"]


def _branch_chart(frame: pd.DataFrame) -> alt.TopLevelMixin:
    grouped = (
        frame.groupby("branch")
        .agg(students=("student_id", "count"), placed=("placed", "sum"), rate=("placed", "mean"))
        .reset_index()
    )
    grouped["placement_rate"] = (grouped["rate"] * 100).round(1)
    grouped["label"] = grouped["branch"].map(BRANCH_LABELS)
    order = grouped.sort_values("placement_rate", ascending=False)["label"].tolist()
    base = alt.Chart(grouped).encode(
        y=alt.Y("label:N", title=None, sort=order, axis=alt.Axis(labelLimit=200)),
        x=alt.X(
            "placement_rate:Q",
            title="Placement rate (%)",
            scale=alt.Scale(domain=[0, 112]),
            axis=alt.Axis(values=[0, 25, 50, 75, 100]),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Branch"),
            alt.Tooltip("students:Q", title="Students", format=","),
            alt.Tooltip("placed:Q", title="Placed", format=","),
            alt.Tooltip("placement_rate:Q", title="Placement rate (%)", format=".1f"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=6, height=22).encode(
        color=alt.Color("branch:N", scale=alt.Scale(domain=BRANCHES, range=BRANCH_COLORS), legend=None)
    )
    labels = base.mark_text(align="left", dx=6, color="#dbeaff", font="JetBrains Mono", fontSize=10.5).encode(
        text=alt.Text("placement_rate:Q", format=".1f")
    )
    return style_chart(bars + labels, height=282)


def _cgpa_chart(frame: pd.DataFrame) -> alt.TopLevelMixin | None:
    work = frame.copy()
    work["cgpa_band"] = pd.cut(work["cgpa"], bins=CGPA_BINS, right=False, labels=CGPA_LABELS)
    grouped = (
        work.groupby("cgpa_band", observed=True)
        .agg(students=("student_id", "count"), placed=("placed", "sum"), rate=("placed", "mean"))
        .reset_index()
        .sort_values("cgpa_band")
    )
    if grouped.empty:
        return None
    grouped["placement_rate"] = (grouped["rate"] * 100).round(1)
    grouped["cgpa_band"] = grouped["cgpa_band"].astype(str)
    order = [label for label in CGPA_LABELS if label in set(grouped["cgpa_band"])]
    base = alt.Chart(grouped).encode(
        x=alt.X(
            "cgpa_band:O",
            title="CGPA band",
            sort=order,
            axis=alt.Axis(labelAngle=-35, labelFontSize=10),
        ),
        y=alt.Y(
            "placement_rate:Q",
            title="Placement rate (%)",
            scale=alt.Scale(domain=[0, 100]),
            axis=alt.Axis(values=[0, 25, 50, 75, 100]),
        ),
        tooltip=[
            alt.Tooltip("cgpa_band:O", title="CGPA band"),
            alt.Tooltip("students:Q", title="Students", format=","),
            alt.Tooltip("placed:Q", title="Placed", format=","),
            alt.Tooltip("placement_rate:Q", title="Placement rate (%)", format=".1f"),
        ],
    )
    area = base.mark_area(color="#5ee7ff", opacity=0.09)
    line = base.mark_line(color="#5ee7ff", strokeWidth=2.4)
    points = base.mark_point(filled=True, size=62, color="#b8f26b", stroke="#07101f", strokeWidth=1.4)
    return style_chart(area + line + points, height=282)


def _rate_by_category(
    frame: pd.DataFrame,
    column: str,
    order: list[str],
    x_title: str,
    bar_height: int = 16,
) -> alt.TopLevelMixin | None:
    grouped = frame.groupby(column, observed=True).agg(students=("student_id", "count"), rate=("placed", "mean")).reset_index()
    if grouped.empty:
        return None
    grouped["category"] = grouped[column].astype(str)
    grouped["placement_rate"] = (grouped["rate"] * 100).round(1)
    present = [label for label in order if label in set(grouped["category"])]
    base = alt.Chart(grouped).encode(
        x=alt.X("category:N", title=x_title, sort=present, axis=alt.Axis(labelAngle=0, labelFontSize=11)),
        y=alt.Y(
            "placement_rate:Q",
            title="Placement rate (%)",
            scale=alt.Scale(domain=[0, 108]),
            axis=alt.Axis(values=[0, 25, 50, 75, 100]),
        ),
        tooltip=[
            alt.Tooltip("category:N", title=x_title),
            alt.Tooltip("students:Q", title="Students", format=","),
            alt.Tooltip("placement_rate:Q", title="Placement rate (%)", format=".1f"),
        ],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        color=alt.Color(
            "placement_rate:Q",
            scale=alt.Scale(range=["#3566ee", "#5ee7ff", "#b8f26b"]),
            legend=None,
        )
    )
    labels = base.mark_text(dy=-8, color="#e2f1ff", font="JetBrains Mono", fontSize=10).encode(
        text=alt.Text("placement_rate:Q", format=".1f")
    )
    return style_chart(bars + labels, height=236)


def _skill_chart(frame: pd.DataFrame) -> alt.TopLevelMixin | None:
    if frame["placed"].nunique() < 2:
        return None
    grouped = frame.groupby("placed")[SKILL_COLS].mean().reset_index()
    long = grouped.melt(id_vars="placed", value_vars=SKILL_COLS, var_name="skill", value_name="mean_score")
    long["skill_label"] = long["skill"].map(SKILL_MAP)
    long["outcome"] = long["placed"].map({1: "Placed", 0: "Not placed"})
    long["mean_score"] = long["mean_score"].round(1)
    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadiusEnd=4, height=10)
        .encode(
            y=alt.Y("skill_label:N", title=None, sort=SKILL_LABELS),
            x=alt.X("mean_score:Q", title="Mean score (0–100)", scale=alt.Scale(domain=[0, 100])),
            yOffset=alt.YOffset("outcome:N", sort=["Placed", "Not placed"]),
            color=alt.Color(
                "outcome:N",
                scale=alt.Scale(domain=["Placed", "Not placed"], range=["#5ee7ff", "#5a6f93"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("skill_label:N", title="Signal"),
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("mean_score:Q", title="Mean score", format=".1f"),
            ],
        )
    )
    return style_chart(chart, height=236)


def _salary_box(frame: pd.DataFrame) -> alt.TopLevelMixin:
    present = [b for b in BRANCHES if b in set(frame["branch"])]
    chart = (
        alt.Chart(frame)
        .mark_boxplot(extent="min-max", size=24)
        .encode(
            x=alt.X("branch:N", title=None, sort=present),
            y=alt.Y("salary_lpa:Q", title="Package (LPA)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "branch:N",
                scale=alt.Scale(domain=BRANCHES, range=BRANCH_COLORS),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("branch:N", title="Branch"),
                alt.Tooltip("salary_lpa:Q", title="Package (LPA)", format=".1f"),
            ],
        )
    )
    return style_chart(chart, height=280)


def _salary_scatter(frame: pd.DataFrame) -> alt.TopLevelMixin:
    sample = frame.sample(n=min(800, len(frame)), random_state=42)
    base = alt.Chart(sample).encode(
        x=alt.X("coding_score:Q", title="Coding score", scale=alt.Scale(domain=[20, 100])),
        y=alt.Y("salary_lpa:Q", title="Package (LPA)", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("branch:N", title="Branch"),
            alt.Tooltip("coding_score:Q", title="Coding score"),
            alt.Tooltip("technical_score:Q", title="Technical score"),
            alt.Tooltip("cgpa:Q", title="CGPA", format=".2f"),
            alt.Tooltip("salary_lpa:Q", title="Package (LPA)", format=".1f"),
        ],
    )
    points = base.mark_circle(size=42, opacity=0.62, stroke="rgba(255,255,255,.08)", strokeWidth=0.4).encode(
        color=alt.Color(
            "branch:N",
            scale=alt.Scale(domain=BRANCHES, range=BRANCH_COLORS),
            legend=alt.Legend(title=None, columns=3, orient="top"),
        )
    )
    slope, intercept = np.polyfit(sample["coding_score"].to_numpy(dtype=float), sample["salary_lpa"].to_numpy(dtype=float), 1)
    xs = np.linspace(sample["coding_score"].min(), sample["coding_score"].max(), 50)
    trend_df = pd.DataFrame({"coding_score": xs, "salary_lpa": slope * xs + intercept})
    trend = (
        alt.Chart(trend_df)
        .mark_line(color="#eef6ff", strokeWidth=1.5, strokeDash=[5, 4], opacity=0.72)
        .encode(
            x=alt.X("coding_score:Q", scale=alt.Scale(domain=[20, 100])),
            y=alt.Y("salary_lpa:Q", scale=alt.Scale(zero=False)),
        )
    )
    return style_chart(points + trend, height=280)


def _insight_tile(label: str, value: str, sub: str) -> str:
    return f'<div class="insight-tile"><span>{ui.esc(label)}</span><strong>{value}</strong><em>{sub}</em></div>'


def _with_unit(number: str, unit: str, tone: str = "") -> str:
    cls = f" class='{tone}'" if tone else ""
    return f"{number}<small{cls}>{unit}</small>"


def render(data: pd.DataFrame) -> None:
    st.markdown(
        ui.page_header(
            "02 / Cohort analytics",
            "What moves <span class='grad-text'>placement outcomes</span>",
            "Filter the cohort, test assumptions and see which academic, skill and experience signals separate placed students from the rest.",
        ),
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns([1.45, 1.1, 0.9], gap="medium")
    with f1:
        branches = st.pills(
            "Branch",
            options=BRANCHES,
            selection_mode="multi",
            default=BRANCHES,
            key="an_branches",
            help="Select one or more branches. CSE, IT, ECE, EEE, MECH and CIVIL.",
            width="stretch",
        )
    with f2:
        cgpa_range = st.slider("CGPA range", 5.0, 10.0, (5.0, 10.0), 0.1, key="an_cgpa")
    with f3:
        internship_filter = st.selectbox(
            "Internships",
            ["All students", "At least one", "None yet"],
            key="an_internships",
        )

    if not branches:
        st.markdown(ui.empty_state("No branch selected", "Select at least one branch pill to explore the cohort.", "layers"), unsafe_allow_html=True)
        return

    frame = data[data["branch"].isin(branches) & data["cgpa"].between(cgpa_range[0], cgpa_range[1])].copy()
    if internship_filter == "At least one":
        frame = frame[frame["internships_count"] >= 1]
    elif internship_filter == "None yet":
        frame = frame[frame["internships_count"] == 0]

    cap_col, dl_col = st.columns([0.76, 0.24], vertical_alignment="center")
    with cap_col:
        st.markdown(
            f'<div class="filter-caption">Showing {len(frame):,} of {len(data):,} students · CGPA {cgpa_range[0]:.1f}–{cgpa_range[1]:.1f} · {ui.esc(internship_filter.lower())}</div>',
            unsafe_allow_html=True,
        )
    with dl_col:
        st.download_button(
            "Download filtered CSV",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name="nexus_filtered_students.csv",
            mime="text/csv",
            key="an_download",
            width="stretch",
        )

    if frame.empty:
        st.markdown(
            ui.empty_state("No students match these filters", "Widen the CGPA range, pick more branches or change the internship filter.", "target"),
            unsafe_allow_html=True,
        )
        return

    total = len(frame)
    placed = int(frame["placed"].sum())
    rate = float(frame["placed"].mean()) * 100.0
    placed_frame = frame[frame["placed"] == 1]

    with_intern = frame[frame["internships_count"] >= 1]
    without_intern = frame[frame["internships_count"] == 0]
    if len(with_intern) and len(without_intern):
        lift = (with_intern["placed"].mean() - without_intern["placed"].mean()) * 100.0
        if lift >= 0:
            intern_value = _with_unit(f"+{lift:.1f}", "pts", "pos")
        else:
            intern_value = _with_unit(f"{lift:.1f}", "pts", "neg")
        intern_sub = f"With {with_intern['placed'].mean() * 100:.1f}% · without {without_intern['placed'].mean() * 100:.1f}%"
    else:
        intern_value = "—"
        intern_sub = "Needs both groups in the current view"

    clean = frame[frame["backlogs"] == 0]
    backlogged = frame[frame["backlogs"] >= 1]
    if len(clean) and len(backlogged):
        gap = (clean["placed"].mean() - backlogged["placed"].mean()) * 100.0
        if gap >= 0:
            backlog_value = _with_unit(f"+{gap:.1f}", "pts", "pos")
        else:
            backlog_value = _with_unit(f"{gap:.1f}", "pts", "neg")
        backlog_sub = f"No backlog {clean['placed'].mean() * 100:.1f}% · with backlog {backlogged['placed'].mean() * 100:.1f}%"
    else:
        backlog_value = "—"
        backlog_sub = "Needs both groups in the current view"

    tiles = [
        _insight_tile("Placement rate", f"{rate:.1f}%", f"{placed:,} placed of {total:,} students"),
        _insight_tile(
            "Average package",
            _with_unit(ui.fmt_lpa(placed_frame["salary_lpa"].mean(), 2), "LPA") if len(placed_frame) else "—",
            f"Median {ui.fmt_lpa(placed_frame['salary_lpa'].median())} LPA · placed only" if len(placed_frame) else "No placed students in this view",
        ),
        _insight_tile("Internship lift", intern_value, intern_sub),
        _insight_tile("Backlog penalty", backlog_value, backlog_sub),
    ]
    st.markdown(f'<div class="insight-strip">{"".join(tiles)}</div>', unsafe_allow_html=True)

    # Row A: branch + CGPA
    left, right = st.columns([1.15, 1.0], gap="medium")
    with left:
        ui.chart_card(
            "an_branch",
            "Placement rate by branch",
            "Filtered view · hover for student counts and placed totals",
            _branch_chart(frame),
            "Branch split",
        )
    with right:
        cgpa_chart = _cgpa_chart(frame)
        if cgpa_chart is None:
            with st.container(border=True, key="card_an_cgpa"):
                st.markdown(ui.panel_header("Placement rate by CGPA band", "Not enough CGPA variation in this view.", "Academic gradient"), unsafe_allow_html=True)
                st.markdown(ui.empty_state("No CGPA bands to plot", "Widen the CGPA range to see the trend.", "layers"), unsafe_allow_html=True)
        else:
            ui.chart_card(
                "an_cgpa",
                "Placement rate by CGPA band",
                "Filtered view · each point is a 0.5-point CGPA band",
                cgpa_chart,
                "Academic gradient",
            )

    # Row B: internships, backlogs, skills
    col_a, col_b, col_c = st.columns(3, gap="medium")
    with col_a:
        chart = _rate_by_category(frame, "internships_count", ["0", "1", "2", "3"], "Internships completed")
        if chart is not None:
            ui.chart_card("an_intern", "Internship impact", "Placement rate by internships completed", chart, "Experience")
    with col_b:
        backlog_frame = frame.copy()
        backlog_frame["backlog_bucket"] = backlog_frame["backlogs"].clip(upper=3).astype(str).replace({"3": "3+"})
        chart = _rate_by_category(backlog_frame, "backlog_bucket", ["0", "1", "2", "3+"], "Active backlogs")
        if chart is not None:
            ui.chart_card("an_backlog", "Backlog impact", "Placement rate by active backlog count", chart, "Academic risk")
    with col_c:
        skill_chart = _skill_chart(frame)
        with st.container(border=True, key="card_an_skills"):
            st.markdown(
                ui.panel_header("Skill profile: placed vs not", "Mean scores (0–100) across four skill signals.", "Skill signature"),
                unsafe_allow_html=True,
            )
            if skill_chart is None:
                st.markdown(ui.empty_state("Only one outcome group is present", "Change the filters to include both placed and not placed students.", "layers"), unsafe_allow_html=True)
            else:
                st.altair_chart(skill_chart, width="stretch", theme=None)

    # Row C: salary view for placed students
    if placed_frame.empty:
        with st.container(border=True, key="card_an_salary_empty"):
            st.markdown(ui.panel_header("Package outcomes", "Compensation view needs at least one placed student.", "Compensation"), unsafe_allow_html=True)
            st.markdown(ui.empty_state("No placed students in this view", "Adjust the filters to include placed students and explore package patterns.", "wallet"), unsafe_allow_html=True)
    else:
        left, right = st.columns([1.0, 1.0], gap="medium")
        with left:
            ui.chart_card(
                "an_salary_box",
                "Package spread by branch",
                "Placed students only · box = middle 50%, whiskers = min–max",
                _salary_box(placed_frame),
                "Compensation",
            )
        with right:
            ui.chart_card(
                "an_salary_scatter",
                "Coding score vs package",
                "Placed students · up to 800 points · dashed line = linear trend",
                _salary_scatter(placed_frame),
                "Skill premium",
            )
