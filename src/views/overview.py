"""Command Center — executive overview of the cohort and model."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from .. import ui
from ..config import BRANCHES, BRANCH_LABELS, COHORT_LABEL, FEATURES
from ..database import count_predictions, load_predictions

SALARY_LABELS = ["3–5", "5–7", "7–9", "9–11", "11–13", "13–15", "15–18", "18–22", "22–28", "28+"]


def _hero_html(total: int, placement_rate: float, auc: float, model_name: str) -> str:
    return f"""
<div class="nexus-hero">
  <div class="hero-copy">
    <div class="hero-eyebrow"><span class="pulse-dot"></span> Placement intelligence · {COHORT_LABEL} cohort</div>
    <h1>Decode potential.<br><span class="grad-text">Predict placement.</span></h1>
    <p>NEXUS turns academic, skill and readiness signals into clear placement probabilities, projected packages and the next best action for every student.</p>
    <div class="hero-pills">
      <span class="hero-pill"><b>{len(FEATURES)}</b> signals</span>
      <span class="hero-pill"><b>{total:,}</b> student profiles</span>
      <span class="hero-pill">{placement_rate * 100:.1f}% <b>placed</b></span>
      <span class="hero-pill">ROC-AUC <b>{auc:.3f}</b></span>
    </div>
  </div>
  <div class="hero-visual">
    <svg class="orb-svg" viewBox="0 0 360 300" role="img" aria-label="Abstract placement intelligence network">
      <defs>
        <linearGradient id="orbLine" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#5ee7ff"/>
          <stop offset="1" stop-color="#a78bfa"/>
        </linearGradient>
        <radialGradient id="orbCore">
          <stop offset="0" stop-color="#9cf3ff" stop-opacity=".95"/>
          <stop offset=".48" stop-color="#4f8cff" stop-opacity=".55"/>
          <stop offset="1" stop-color="#4f8cff" stop-opacity="0"/>
        </radialGradient>
        <radialGradient id="orbHalo">
          <stop offset="0" stop-color="#4f8cff" stop-opacity=".28"/>
          <stop offset="1" stop-color="#4f8cff" stop-opacity="0"/>
        </radialGradient>
      </defs>
      <circle cx="180" cy="150" r="132" fill="url(#orbHalo)"/>
      <circle cx="180" cy="150" r="122" fill="none" stroke="rgba(130,165,225,.16)" stroke-dasharray="2 8"/>
      <circle cx="180" cy="150" r="93" fill="none" stroke="rgba(130,165,225,.11)"/>
      <ellipse cx="180" cy="150" rx="154" ry="57" fill="none" stroke="url(#orbLine)" stroke-opacity=".5" stroke-width="1.2" transform="rotate(-24 180 150)"/>
      <ellipse cx="180" cy="150" rx="138" ry="50" fill="none" stroke="url(#orbLine)" stroke-opacity=".36" stroke-width="1.1" transform="rotate(36 180 150)"/>
      <ellipse cx="180" cy="150" rx="114" ry="104" fill="none" stroke="rgba(155,185,240,.18)" stroke-width="1" stroke-dasharray="3 7" transform="rotate(12 180 150)"/>
      <path d="M180 150 L58 174 M180 150 L306 112 M180 150 L118 62 M180 150 L266 238 M180 150 L92 232 M180 150 L252 70" stroke="rgba(94,231,255,.2)" stroke-width="1"/>
      <circle cx="180" cy="150" r="54" fill="url(#orbCore)"/>
      <circle cx="180" cy="150" r="34" fill="#081120" stroke="url(#orbLine)" stroke-width="1.6"/>
      <circle cx="180" cy="150" r="29" fill="none" stroke="rgba(94,231,255,.22)" stroke-width="1" stroke-dasharray="2 4"/>
      <text x="180" y="160" text-anchor="middle" font-family="Space Grotesk, Segoe UI, sans-serif" font-size="29" font-weight="700" fill="#eefaff">N</text>
      <g>
        <circle cx="58" cy="174" r="11" fill="rgba(94,231,255,.12)"/><circle cx="58" cy="174" r="4" fill="#5ee7ff"/>
        <circle cx="306" cy="112" r="11" fill="rgba(167,139,250,.13)"/><circle cx="306" cy="112" r="4" fill="#a78bfa"/>
        <circle cx="118" cy="62" r="10" fill="rgba(184,242,107,.11)"/><circle cx="118" cy="62" r="3.6" fill="#b8f26b"/>
        <circle cx="266" cy="238" r="10" fill="rgba(94,231,255,.11)"/><circle cx="266" cy="238" r="3.6" fill="#5ee7ff"/>
        <circle cx="92" cy="232" r="9" fill="rgba(167,139,250,.11)"/><circle cx="92" cy="232" r="3.4" fill="#a78bfa"/>
        <circle cx="252" cy="70" r="9" fill="rgba(255,197,107,.11)"/><circle cx="252" cy="70" r="3.4" fill="#ffc56b"/>
      </g>
    </svg>
    <div class="hero-chip chip-a"><span>ROC-AUC</span><b>{auc:.3f}</b></div>
    <div class="hero-chip chip-b"><span>Cohort</span><b>{total:,} profiles</b></div>
    <div class="hero-chip chip-c"><span>Model status</span><b>● ONLINE</b></div>
  </div>
</div>
"""


def _branch_chart(df: pd.DataFrame) -> alt.TopLevelMixin:
    branch = (
        df.groupby("branch")
        .agg(
            students=("student_id", "count"),
            placed=("placed", "sum"),
            rate=("placed", "mean"),
            avg_pay=("salary_lpa", "mean"),
        )
        .reset_index()
    )
    branch["placement_rate"] = (branch["rate"] * 100).round(1)
    branch["label"] = branch["branch"].map(BRANCH_LABELS)
    branch["avg_pay"] = branch["avg_pay"].round(2)
    order = branch.sort_values("placement_rate", ascending=False)["label"].tolist()

    base = alt.Chart(branch).encode(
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
            alt.Tooltip("avg_pay:Q", title="Avg package (LPA)", format=".2f"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=6, height=23).encode(
        color=alt.Color(
            "branch:N",
            scale=alt.Scale(domain=BRANCHES, range=ui.BRANCH_COLORS),
            legend=None,
        )
    )
    labels = base.mark_text(align="left", dx=6, color="#dbeaff", font="JetBrains Mono", fontSize=10.5).encode(
        text=alt.Text("placement_rate:Q", format=".1f")
    )
    return ui.style_chart(bars + labels, height=298)


def _salary_chart(placed: pd.DataFrame) -> alt.TopLevelMixin:
    frame = placed.copy()
    bins = [3, 5, 7, 9, 11, 13, 15, 18, 22, 28, 60]
    frame["salary_band"] = pd.cut(frame["salary_lpa"], bins=bins, right=False, labels=SALARY_LABELS)
    hist = (
        frame.groupby("salary_band", observed=False)
        .agg(students=("student_id", "count"), avg_salary=("salary_lpa", "mean"))
        .reset_index()
    )
    hist["avg_salary"] = hist["avg_salary"].round(2)
    chart = (
        alt.Chart(hist)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X(
                "salary_band:O",
                title="Package band (LPA)",
                sort=SALARY_LABELS,
                axis=alt.Axis(labelAngle=0, labelFontSize=10, labelOverlap=True),
            ),
            y=alt.Y("students:Q", title="Students"),
            color=alt.Color(
                "students:Q",
                scale=alt.Scale(range=["#2d63e8", "#5ee7ff", "#b8f26b"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("salary_band:O", title="Package band (LPA)"),
                alt.Tooltip("students:Q", title="Students", format=","),
                alt.Tooltip("avg_salary:Q", title="Avg package (LPA)", format=".2f"),
            ],
        )
    )
    return ui.style_chart(chart, height=262)


def _scatter_chart(placed: pd.DataFrame) -> alt.TopLevelMixin:
    sample = placed.sample(n=min(800, len(placed)), random_state=42)
    base = alt.Chart(sample).encode(
        x=alt.X("technical_score:Q", title="Technical score", scale=alt.Scale(domain=[25, 100])),
        y=alt.Y("salary_lpa:Q", title="Package (LPA)", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("branch:N", title="Branch"),
            alt.Tooltip("technical_score:Q", title="Technical score"),
            alt.Tooltip("coding_score:Q", title="Coding score"),
            alt.Tooltip("cgpa:Q", title="CGPA", format=".2f"),
            alt.Tooltip("salary_lpa:Q", title="Package (LPA)", format=".1f"),
        ],
    )
    points = base.mark_circle(size=42, opacity=0.62, stroke="rgba(255,255,255,.08)", strokeWidth=0.4).encode(
        color=alt.Color(
            "branch:N",
            scale=alt.Scale(domain=BRANCHES, range=ui.BRANCH_COLORS),
            legend=alt.Legend(title=None, columns=3, orient="top"),
        )
    )
    slope, intercept = np.polyfit(sample["technical_score"].to_numpy(dtype=float), sample["salary_lpa"].to_numpy(dtype=float), 1)
    xs = np.linspace(sample["technical_score"].min(), sample["technical_score"].max(), 50)
    trend_df = pd.DataFrame({"technical_score": xs, "salary_lpa": slope * xs + intercept})
    trend = (
        alt.Chart(trend_df)
        .mark_line(color="#eef6ff", strokeWidth=1.5, strokeDash=[5, 4], opacity=0.72)
        .encode(
            x=alt.X("technical_score:Q", scale=alt.Scale(domain=[25, 100])),
            y=alt.Y("salary_lpa:Q", scale=alt.Scale(zero=False)),
        )
    )
    return ui.style_chart(points + trend, height=262)


def _drivers_panel(metrics: dict) -> str:
    top = metrics["feature_importance"][:6]
    max_value = max(item["importance"] for item in top) or 1.0
    rows = []
    for item in top:
        width = max(5.0, item["importance"] / max_value * 100.0)
        rows.append(
            f'<div class="mini-driver">'
            f'<span class="mini-driver-label">{ui.esc(item["label"])}</span>'
            f'<span class="mini-driver-track"><span class="mini-driver-fill" style="width:{width:.0f}%"></span></span>'
            f'<span class="mini-driver-val">{item["importance"] * 100:.1f}%</span>'
            f"</div>"
        )
    return (
        '<div class="panel">'
        '<div class="chart-head"><div class="panel-eyebrow">Explainability</div>'
        "<h3>What drives placement?</h3>"
        "<p>Permutation importance: the drop in holdout ROC-AUC when one signal is shuffled.</p></div>"
        f'{"".join(rows)}'
        f'<div class="panel-note">Model-agnostic · 5 repeats · {ui.esc(metrics["selected_model"])}</div>'
        "</div>"
    )


def render(data: pd.DataFrame, bundle: dict, metrics: dict) -> None:
    dataset = metrics["dataset"]
    test = metrics["test"]
    total = dataset["total_students"]
    placed_df = data[data["placed"] == 1]
    placement_rate = float(data["placed"].mean())
    avg_package = float(placed_df["salary_lpa"].mean())
    median_package = float(placed_df["salary_lpa"].median())
    highest_package = float(placed_df["salary_lpa"].max())

    candidates = metrics["candidates"]
    selected = next((c for c in candidates if c["name"] == metrics["selected_model"]), candidates[0])

    st.markdown(_hero_html(total, placement_rate, test["roc_auc"], metrics["selected_model"]), unsafe_allow_html=True)

    cards = [
        ui.kpi_card(
            "Cohort size",
            f"{total:,}",
            f"<b style='color:#cfe3fb;font-weight:500;'>Synthetic {COHORT_LABEL} cohort</b> · 6 branches",
            "users",
            "cyan",
        ),
        ui.kpi_card(
            "Placement rate",
            f"{placement_rate * 100:.1f}<em>%</em>",
            f"{int(data['placed'].sum()):,} placed · {int((data['placed'] == 0).sum()):,} still seeking",
            "target",
            "lime",
        ),
        ui.kpi_card(
            "Average package",
            f"{ui.fmt_lpa(avg_package, 2)}<em>LPA</em>",
            f"Median {ui.fmt_lpa(median_package)} LPA · top {ui.fmt_lpa(highest_package)} LPA",
            "wallet",
            "violet",
        ),
        ui.kpi_card(
            "Model ROC-AUC",
            f"{test['roc_auc']:.3f}",
            f"5-fold CV {selected['cv_auc_mean']:.3f} ± {selected['cv_auc_std']:.3f} · 12 signals",
            "pulse",
            "blue",
        ),
    ]
    st.markdown(ui.kpi_grid(cards), unsafe_allow_html=True)
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.42, 1.0], gap="medium")
    with left:
        ui.chart_card(
            "branch_rate",
            "Placement rate by branch",
            f"Share of students placed in each branch · {total:,} profiles · hover for details",
            _branch_chart(data),
            "Cohort landscape",
        )
    with right:
        st.markdown(_drivers_panel(metrics), unsafe_allow_html=True)

    left, right = st.columns([1.0, 1.0], gap="medium")
    with left:
        ui.chart_card(
            "salary_hist",
            "Package distribution",
            f"Placed students only · average {ui.fmt_lpa(avg_package, 2)} LPA · median {ui.fmt_lpa(median_package)} LPA",
            _salary_chart(placed_df),
            "Compensation",
        )
    with right:
        ui.chart_card(
            "salary_scatter",
            "Technical depth vs package",
            "Placed students · 800-point sample · dashed line = linear trend",
            _scatter_chart(placed_df),
            "Skill premium",
        )

    recent = load_predictions(limit=6)
    try:
        recent_count = count_predictions()
    except Exception:
        recent_count = len(recent)

    st.markdown(
        '<div class="panel">'
        '<div class="chart-head"><div class="panel-eyebrow">Prediction log</div>'
        "<h3>Recent predictions</h3>"
        f"<p>{recent_count:,} saved call{'s' if recent_count != 1 else ''} in SQLite · latest six shown. Submit a profile to add yours.</p></div>"
        f"{ui.recent_predictions_html(recent)}"
        "</div>",
        unsafe_allow_html=True,
    )
