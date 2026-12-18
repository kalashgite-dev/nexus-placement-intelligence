"""Model Lab — evaluation, threshold simulation and explainability."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from .. import ui
from ..model import classification_at_threshold


def _leaderboard_html(metrics: dict) -> str:
    rows = []
    selected_name = metrics["selected_model"]
    for item in metrics["candidates"]:
        selected = item["name"] == selected_name
        row_class = ' class="selected"' if selected else ""
        dot_class = "model-dot on" if selected else "model-dot"
        tag = '<span class="sel-tag">Selected</span>' if selected else ""
        rows.append(
            f"<tr{row_class}>"
            f'<td class="model-name"><span class="model-chip"><span class="{dot_class}"></span>{ui.esc(item["name"])}</span>{tag}</td>'
            f'<td class="num">{item["cv_auc_mean"]:.4f} <span style="color:#6b7f9e;">± {item["cv_auc_std"]:.4f}</span></td>'
            f'<td class="num strong">{item["test_auc"]:.4f}</td>'
            f'<td class="num">{item["test_f1"]:.4f}</td>'
            f'<td class="num">{item["test_accuracy"] * 100:.1f}%</td>'
            f'<td class="num muted">{item["fit_seconds"]:.1f}s</td>'
            f"</tr>"
        )
    return (
        '<div class="panel">'
        '<div class="chart-head"><div class="panel-eyebrow">Model leaderboard</div>'
        "<h3>Three candidates, one selection rule</h3>"
        "<p>Models are ranked by 5-fold cross-validated ROC-AUC on the training split. The holdout column is reported after selection.</p></div>"
        '<div class="table-scroll"><table class="data-table leaderboard">'
        "<thead><tr><th>Model</th><th class='num'>CV ROC-AUC</th><th class='num'>Holdout ROC-AUC</th><th class='num'>Holdout F1</th><th class='num'>Holdout accuracy</th><th class='num'>CV + fit time</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        f'<div class="panel-note">Threshold 0.50 · holdout n = {metrics["dataset"]["test_size"]} · positive class = placed</div>'
        "</div>"
    )


def _metrics_strip(computed: dict) -> str:
    tiles = [
        ("cyan", "Precision", f"{computed['precision'] * 100:.1f}%", "correct of predicted placed"),
        ("lime", "Recall", f"{computed['recall'] * 100:.1f}%", "placed students caught"),
        ("violet", "F1 score", f"{computed['f1']:.3f}", "precision–recall balance"),
        ("amber", "Accuracy", f"{computed['accuracy'] * 100:.1f}%", "all holdout students"),
    ]
    parts = []
    for accent, label, value, note in tiles:
        parts.append(
            f'<div class="metric-tile {accent}"><span>{label}</span><strong>{value}</strong><em>{note}</em></div>'
        )
    return f'<div class="metric-strip">{"".join(parts)}</div>'


def _confusion_html(cm: dict) -> str:
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    actual_neg = max(tn + fp, 1)
    actual_pos = max(fn + tp, 1)

    def cell(cls: str, label: str, value: int, share: float) -> str:
        return (
            f'<td class="{cls}"><span>{label}</span><strong>{value}</strong>'
            f"<em>{share * 100:.0f}% of row</em></td>"
        )

    return (
        '<div class="cm-block"><div class="cm-heading">Confusion matrix · holdout set</div>'
        '<div class="cm-wrap"><table class="cm-table">'
        "<thead><tr><th class='row-head'>Actual ↓ / Predicted →</th><th>Not placed</th><th>Placed</th></tr></thead>"
        "<tbody>"
        "<tr><th class='row-head'>Not placed</th>"
        f"{cell('tn', 'True negative', tn, tn / actual_neg)}"
        f"{cell('fp', 'False positive', fp, fp / actual_neg)}"
        "</tr>"
        "<tr><th class='row-head'>Placed</th>"
        f"{cell('fn', 'False negative', fn, fn / actual_pos)}"
        f"{cell('tp', 'True positive', tp, tp / actual_pos)}"
        "</tr>"
        "</tbody></table></div></div>"
    )


def _roc_chart(metrics: dict) -> alt.TopLevelMixin:
    roc_df = pd.DataFrame(metrics["roc_curve"]).sort_values("fpr")
    model_df = roc_df.assign(series="Model")
    chance_df = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "series": "Random"})
    curve = pd.concat([model_df, chance_df], ignore_index=True)
    chart = (
        alt.Chart(curve)
        .mark_line(interpolate="monotone", strokeWidth=2.2)
        .encode(
            x=alt.X(
                "fpr:Q",
                title="False positive rate",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1.0], format=".2f"),
            ),
            y=alt.Y(
                "tpr:Q",
                title="True positive rate",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1.0], format=".2f"),
            ),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=["Model", "Random"], range=["#5ee7ff", "#7287a7"]),
                legend=None,
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=["Model", "Random"], range=[[1, 0], [4, 4]]),
                legend=None,
            ),
            order=alt.Order("fpr:Q", sort="ascending"),
            tooltip=[
                alt.Tooltip("series:N", title="Curve"),
                alt.Tooltip("fpr:Q", title="False positive rate", format=".3f"),
                alt.Tooltip("tpr:Q", title="True positive rate", format=".3f"),
            ],
        )
    )
    return ui.style_chart(chart, height=276)


def _importance_chart(metrics: dict) -> alt.TopLevelMixin:
    frame = pd.DataFrame(metrics["feature_importance"])
    max_value = float(frame["importance"].max()) or 1.0
    order = frame.sort_values("importance", ascending=False)["label"].tolist()
    base = alt.Chart(frame).encode(
        y=alt.Y("label:N", title=None, sort=order, axis=alt.Axis(labelLimit=150)),
        x=alt.X(
            "importance:Q",
            title="Share of total importance",
            scale=alt.Scale(domain=[0, max_value * 1.2]),
            axis=alt.Axis(format=".0%"),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Signal"),
            alt.Tooltip("importance:Q", title="Share of importance", format=".1%"),
            alt.Tooltip("raw_auc_drop:Q", title="Raw AUC drop", format=".4f"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=5, height=14).encode(
        color=alt.Color(
            "importance:Q",
            scale=alt.Scale(range=["#3566ee", "#5ee7ff", "#b8f26b"]),
            legend=None,
        )
    )
    labels = base.mark_text(align="left", dx=5, color="#cfe6ff", font="JetBrains Mono", fontSize=10).encode(
        text=alt.Text("importance:Q", format=".1%")
    )
    return ui.style_chart(bars + labels, height=350)


def _pipeline_panel(metrics: dict) -> str:
    steps = [
        (
            "Data layer",
            f"{metrics['dataset']['total_students']:,} profiles are seeded into SQLite. An 80/20 stratified split keeps the placement rate balanced in both parts.",
        ),
        (
            "Preprocessing pipeline",
            "Numeric signals are standardized and branch is one-hot encoded inside one ColumnTransformer, so there is no train/test leakage.",
        ),
        (
            "Model selection",
            "Gradient Boosting, Random Forest and Logistic Regression compete on 5-fold CV ROC-AUC. The winner is refit on the full cohort.",
        ),
        (
            "Explain and act",
            "Counterfactual drivers compare a student with a typical peer. What-if actions score realistic improvements with the same model.",
        ),
    ]
    step_html = "".join(
        f'<div class="step-row"><span class="step-num">{i:02d}</span><div><strong>{title}</strong><p>{text}</p></div></div>'
        for i, (title, text) in enumerate(steps, start=1)
    )
    salary = metrics["salary"]
    return (
        '<div class="panel">'
        '<div class="chart-head"><div class="panel-eyebrow">Method</div>'
        "<h3>From raw profile to decision</h3>"
        "<p>Every step is reproducible from <span style='font-family:var(--mono);font-size:.7rem;color:#a9c4e6;'>python train.py</span>.</p></div>"
        f'<div class="steps">{step_html}</div>'
        '<div class="salary-strip">'
        f'<div><span>Salary R²</span><b>{salary["cv_r2_mean"]:.3f}</b></div>'
        f'<div><span>Salary MAE</span><b>{ui.fmt_lpa(salary["mae_lpa"], 2)}</b></div>'
        f'<div><span>Salary RMSE</span><b>{ui.fmt_lpa(salary["rmse_lpa"], 2)}</b></div>'
        "</div>"
        '<div class="panel-note">Salary model: Random Forest regressor trained on placed students only</div>'
        "</div>"
    )


def render(bundle: dict, metrics: dict) -> None:
    st.markdown(
        ui.page_header(
            "04 / Model lab",
            "Transparent models. <span class='grad-text'>Measured performance.</span>",
            "Inspect the leaderboard, move the decision threshold, and see which signals earn their place in the final model.",
        ),
        unsafe_allow_html=True,
    )

    test = metrics["test"]
    dataset = metrics["dataset"]
    selected_name = metrics["selected_model"]
    selected = next((c for c in metrics["candidates"] if c["name"] == selected_name), metrics["candidates"][0])
    salary = metrics["salary"]

    cards = [
        ui.kpi_card("Selected model", ui.esc(selected_name), "Winner by 5-fold CV ROC-AUC", "cpu", "cyan", "xs"),
        ui.kpi_card("ROC-AUC", f"{test['roc_auc']:.3f}", f"Holdout · CV {selected['cv_auc_mean']:.3f} ± {selected['cv_auc_std']:.3f}", "pulse", "lime"),
        ui.kpi_card("F1 score", f"{test['f1']:.3f}", "Balance of precision and recall at 0.50", "target", "violet"),
        ui.kpi_card("Accuracy", f"{test['accuracy'] * 100:.1f}%", f"{dataset['test_size']} held-out students", "check", "blue"),
        ui.kpi_card("Salary model R²", f"{salary['cv_r2_mean']:.3f}", f"MAE {ui.fmt_lpa(salary['mae_lpa'], 2)} LPA on held-out placed students", "wallet", "amber"),
    ]
    st.markdown(ui.kpi_grid(cards), unsafe_allow_html=True)
    st.markdown(
        f'<div class="filter-caption" style="margin-top:12px;">Holdout {dataset["test_size"]} students · {dataset["train_size"]} for training · {len(metrics["feature_importance"])} signals · trained {ui.esc(metrics["trained_at"].replace("T", " "))}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(_leaderboard_html(metrics), unsafe_allow_html=True)
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.08, 0.92], gap="medium")
    with left:
        with st.container(border=True, key="card_threshold"):
            st.markdown(
                ui.panel_header(
                    "Decision threshold simulator",
                    "Move the cut-off to trade precision against recall on the holdout set.",
                    "What-if evaluation",
                ),
                unsafe_allow_html=True,
            )
            threshold = st.slider("Decision threshold", 0.20, 0.80, 0.50, 0.05, key="lab_threshold")
            holdout = metrics["holdout"]
            computed = classification_at_threshold(holdout["y_true"], holdout["y_prob"], threshold)
            st.markdown(_metrics_strip(computed), unsafe_allow_html=True)
            st.markdown(_confusion_html(computed["confusion_matrix"]), unsafe_allow_html=True)
            st.markdown(
                f'<div class="threshold-note">At <b style="color:#cfe8ff;">{threshold:.2f}</b>, the model flags '
                f'<b style="color:#cfe8ff;">{computed["predicted_placed"]}</b> of {dataset["test_size"]} holdout students as likely placed. '
                "Lower the threshold to catch more at-risk students; raise it to reduce false alarms.</div>",
                unsafe_allow_html=True,
            )
    with right:
        ui.chart_card(
            "roc",
            "ROC curve",
            f"Holdout discrimination · ROC-AUC {test['roc_auc']:.3f} · dashed line = random guessing",
            _roc_chart(metrics),
            "Discrimination",
        )

    left, right = st.columns([1.08, 0.92], gap="medium")
    with left:
        ui.chart_card(
            "importance",
            "Permutation importance",
            "Normalized drop in holdout ROC-AUC when one signal is shuffled · 5 repeats",
            _importance_chart(metrics),
            "Signal ranking",
        )
    with right:
        st.markdown(_pipeline_panel(metrics), unsafe_allow_html=True)
