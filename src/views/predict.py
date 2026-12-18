"""Predict Student — profile form, probability result, drivers and actions."""

from __future__ import annotations

import streamlit as st

from .. import ui
from ..config import BRANCHES, BRANCH_LABELS, BRANCH_SHORT_LABELS, DEFAULT_INPUT, FEATURES, PROFILES
from ..database import save_prediction
from ..model import predict_student

WIDGET_KEYS = {
    "branch": "p_branch",
    "cgpa": "p_cgpa",
    "backlogs": "p_backlogs",
    "aptitude_score": "p_aptitude_score",
    "technical_score": "p_technical_score",
    "communication_score": "p_communication_score",
    "coding_score": "p_coding_score",
    "internships_count": "p_internships_count",
    "projects_count": "p_projects_count",
    "certifications_count": "p_certifications_count",
    "hackathons_count": "p_hackathons_count",
    "mock_interviews": "p_mock_interviews",
}


def _init_state() -> None:
    for feature in FEATURES:
        key = WIDGET_KEYS[feature]
        if key not in st.session_state:
            st.session_state[key] = DEFAULT_INPUT[feature]
    st.session_state.setdefault("p_name", "")


def _load_profile(profile_key: str) -> None:
    values = DEFAULT_INPUT if profile_key == "reset" else PROFILES[profile_key]
    for feature, value in values.items():
        st.session_state[WIDGET_KEYS[feature]] = value
    if profile_key == "reset":
        st.session_state["p_name"] = ""


def _collect_inputs() -> dict:
    return {
        "branch": st.session_state["p_branch"],
        "cgpa": round(float(st.session_state["p_cgpa"]), 2),
        "backlogs": int(st.session_state["p_backlogs"]),
        "aptitude_score": int(st.session_state["p_aptitude_score"]),
        "technical_score": int(st.session_state["p_technical_score"]),
        "communication_score": int(st.session_state["p_communication_score"]),
        "coding_score": int(st.session_state["p_coding_score"]),
        "internships_count": int(st.session_state["p_internships_count"]),
        "projects_count": int(st.session_state["p_projects_count"]),
        "certifications_count": int(st.session_state["p_certifications_count"]),
        "hackathons_count": int(st.session_state["p_hackathons_count"]),
        "mock_interviews": int(st.session_state["p_mock_interviews"]),
    }


def _result_card(result: dict) -> str:
    band = result["band"]
    inputs = result["inputs"]
    saved_id = result.get("saved_id")
    is_preview = saved_id is None
    badge = (
        '<span class="pill pill-preview"><i></i>Sample preview</span>'
        if is_preview
        else f'<span class="pill pill-cyan"><i></i>Saved #{int(saved_id)}</span>'
    )
    call_icon = "check" if result["predicted_placed"] else "bolt"
    backlog_count = int(inputs["backlogs"])
    internship_count = int(inputs["internships_count"])
    sub_parts = [
        f"<b>{ui.esc(inputs['branch'])}</b> · {ui.esc(BRANCH_LABELS[inputs['branch']])}",
        f"CGPA {float(inputs['cgpa']):.2f}",
        f"{internship_count} internship{'s' if internship_count != 1 else ''}",
        f"{backlog_count} backlog{'s' if backlog_count != 1 else ''}",
    ]
    gauge = ui.gauge_svg(result["probability"], band["key"], band["color"])
    return (
        f'<div class="result-card band-{band["key"]}">'
        '<div class="result-top">'
        f"{gauge}"
        '<div class="result-meta">'
        f'<div class="result-badges">{ui.risk_pill(band)}{badge}</div>'
        f'<h2 class="result-name">{ui.esc(result["student_name"])}</h2>'
        f'<p class="result-sub">{" · ".join(sub_parts)}</p>'
        f'<div class="result-callout">{ui.svg_icon(call_icon, 13)} {ui.esc(result["outcome_label"])} · {ui.esc(band["tone"])}</div>'
        "</div>"
        "</div>"
        '<div class="result-mini-grid">'
        '<div class="result-mini"><span>Projected package if placed</span>'
        f'<strong>{ui.fmt_lpa(result["salary_lpa"])} <small style="font-size:.72rem;font-weight:500;color:#93a9c8;">LPA</small></strong>'
        f'<em>Likely range {ui.fmt_lpa(result["salary_low_lpa"])} – {ui.fmt_lpa(result["salary_high_lpa"])} LPA</em></div>'
        '<div class="result-mini"><span>Best-fit hiring track</span>'
        f'<strong>{ui.esc(result["track"])}</strong>'
        "<em>Heuristic from branch, skills and projects</em></div>"
        "</div>"
        '<div class="result-foot">'
        f'<span>Model · <b>{ui.esc(result["selected_model"])}</b></span>'
        f'<span>Threshold <b>{float(result["threshold"]):.2f}</b></span>'
        f'<span>Signal band <b>{ui.esc(band["range"])}</b></span>'
        "</div>"
        "</div>"
    )


def _drivers_html(result: dict) -> str:
    positive = [item for item in result["drivers"]["positive"] if item["delta"] >= 0.004][:3]
    negative = [item for item in result["drivers"]["negative"] if item["delta"] <= -0.004][:2]

    if not positive and not negative:
        body = (
            '<div class="driver-empty">This profile sits close to the typical student on every signal. '
            "Small changes to skills or experience can still move the probability.</div>"
        )
    else:
        body = ""
        if positive:
            body += (
                '<div class="driver-group-label"><span class="pulse-dot" style="background:#b8f26b;"></span>'
                "Strengths vs typical student</div>"
                + ui.driver_rowsHtml(positive, "pos")
            )
        if negative:
            body += (
                '<div class="driver-group-label"><span class="pulse-dot" style="background:#ff7292;box-shadow:0 0 10px rgba(255,114,146,.85);"></span>'
                "Risk flags vs typical student</div>"
                + ui.driver_rowsHtml(negative, "neg")
            )
        else:
            body += '<div class="driver-empty">No material risk flags against the typical student.</div>'

    return (
        '<div class="panel">'
        '<div class="chart-head"><div class="panel-eyebrow">Explainability</div>'
        "<h3>Why this prediction?</h3>"
        "<p>Each signal's push on the probability, compared with the typical student. Signals are tested one at a time with the same model.</p></div>"
        f"{body}"
        '<div class="panel-note">Counterfactual drivers · not additive · hold other inputs fixed</div>'
        "</div>"
    )


def _actions_html(result: dict) -> str:
    actions = [item for item in result["actions"] if item["lift_pts"] >= 0.1]
    if not actions:
        body = (
            '<div class="driver-empty">This profile is already near the model ceiling on the main signals. '
            "Keep mock interviews and projects active, and focus on interview consistency.</div>"
        )
    else:
        cards = []
        for index, action in enumerate(actions, start=1):
            cards.append(
                '<div class="action-card">'
                f'<span class="action-index">{index:02d}</span>'
                '<div class="action-body">'
                f'<div class="action-title"><strong>{ui.esc(action["title"])}</strong>'
                f'<span class="action-lift">+{action["lift_pts"]:.1f} pts</span></div>'
                f'<div class="action-change">{ui.esc(action["change"])}</div>'
                f'<div class="action-detail">{ui.esc(action["detail"])}</div>'
                "</div></div>"
            )
        body = f'<div class="action-list">{"".join(cards)}</div>'

    return (
        '<div class="panel">'
        '<div class="chart-head"><div class="panel-eyebrow">Next best actions</div>'
        "<h3>Where to focus next</h3>"
        "<p>Model-scored what-if moves, ranked by expected lift in placement probability. Each move changes one signal.</p></div>"
        f"{body}"
        '<div class="panel-note">Expected lift in percentage points · one change at a time</div>'
        "</div>"
    )


def _render_quick_profiles() -> None:
    st.markdown(
        '<div class="profile-bar"><div class="profile-bar-label"><b>Try a sample profile</b>'
        "<span>Load a starting point, then fine-tune every input.</span></div></div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(4, gap="small")
    specs = [
        ("high", "High performer", "CGPA 9.10 · 2 internships · strong coding"),
        ("steady", "Steady achiever", "CGPA 7.00 · 1 internship · balanced skills"),
        ("risk", "Needs support", "CGPA 6.80 · 1 backlog · no internship"),
        ("reset", "Reset defaults", "Return every field to the default profile"),
    ]
    for col, (profile_key, label, help_text) in zip(cols, specs):
        with col:
            st.button(
                label,
                key=f"btn_profile_{profile_key}",
                on_click=_load_profile,
                args=(profile_key,),
                help=help_text,
                width="stretch",
            )


def _render_form() -> bool:
    with st.form("prediction_form", border=False):
        st.markdown(
            '<div class="form-intro"><div><h3>Student profile</h3>'
            "<p>Twelve signals feed the trained model. Submit to score the profile and save the call.</p></div>"
            '<span class="pill pill-cyan">Live engine</span></div>',
            unsafe_allow_html=True,
        )

        name_col, branch_col = st.columns([1.08, 1.0], gap="small")
        with name_col:
            st.text_input(
                "Student name or ID",
                key="p_name",
                placeholder="e.g. Ananya Sharma",
                max_chars=40,
            )
        with branch_col:
            st.selectbox(
                "Branch",
                options=BRANCHES,
                key="p_branch",
                format_func=lambda code: f"{code} · {BRANCH_SHORT_LABELS[code]}",
            )

        st.markdown('<div class="form-divider"><span>01</span> Academic foundation</div>', unsafe_allow_html=True)
        cgpa_col, backlog_col = st.columns([1.3, 0.7], gap="small")
        with cgpa_col:
            st.slider("CGPA / 10", min_value=5.5, max_value=10.0, step=0.05, format="%.2f", key="p_cgpa")
        with backlog_col:
            st.slider("Active backlogs", min_value=0, max_value=6, step=1, key="p_backlogs")

        st.markdown('<div class="form-divider"><span>02</span> Skill signals</div>', unsafe_allow_html=True)
        s1, s2 = st.columns(2, gap="small")
        with s1:
            st.slider("Aptitude / 100", min_value=0, max_value=100, step=1, key="p_aptitude_score")
        with s2:
            st.slider("Technical / 100", min_value=0, max_value=100, step=1, key="p_technical_score")
        s3, s4 = st.columns(2, gap="small")
        with s3:
            st.slider("Communication / 100", min_value=0, max_value=100, step=1, key="p_communication_score")
        with s4:
            st.slider("Coding / 100", min_value=0, max_value=100, step=1, key="p_coding_score")

        st.markdown('<div class="form-divider"><span>03</span> Experience &amp; readiness</div>', unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3, gap="small")
        with e1:
            st.number_input("Internships", min_value=0, max_value=3, step=1, key="p_internships_count")
        with e2:
            st.number_input("Projects", min_value=0, max_value=6, step=1, key="p_projects_count")
        with e3:
            st.number_input("Certifications", min_value=0, max_value=6, step=1, key="p_certifications_count")
        e4, e5, _ = st.columns(3, gap="small")
        with e4:
            st.number_input("Hackathons", min_value=0, max_value=5, step=1, key="p_hackathons_count")
        with e5:
            st.number_input("Mock interviews", min_value=0, max_value=3, step=1, key="p_mock_interviews")

        return st.form_submit_button("Run placement prediction  →", type="primary", width="stretch")


def render(bundle: dict, metrics: dict) -> None:
    _init_state()
    st.markdown(
        ui.page_header(
            "03 / Prediction engine",
            "Predict a student's <span class='grad-text'>placement trajectory.</span>",
            "Enter academic, skill and readiness signals. NEXUS returns a calibrated probability, a projected package, the reasons behind the call and the moves that matter most.",
        ),
        unsafe_allow_html=True,
    )

    _render_quick_profiles()
    st.markdown('<div class="section-gap" style="height:8px;"></div>', unsafe_allow_html=True)

    form_col, result_col = st.columns([0.98, 1.02], gap="large")

    with form_col:
        submitted = _render_form()

    if submitted:
        inputs = _collect_inputs()
        result = predict_student(inputs, bundle)
        student_name = (st.session_state.get("p_name") or "").strip() or "Unnamed student"
        result["student_name"] = student_name
        top_action = result["actions"][0]["title"] if result["actions"] else None
        record = dict(inputs)
        record.update(
            {
                "student_name": student_name,
                "probability": float(result["probability"]),
                "placed_prediction": int(result["predicted_placed"]),
                "risk_band": result["band"]["key"],
                "projected_salary_lpa": float(result["salary_lpa"]),
                "top_action": top_action,
                "model_version": result["model_version"],
            }
        )
        result["saved_id"] = save_prediction(record)
        st.session_state["last_prediction"] = result
        st.rerun()

    result = st.session_state.get("last_prediction")
    if result is None:
        result = predict_student(DEFAULT_INPUT, bundle)
        result["student_name"] = "Sample profile"
        result["saved_id"] = None

    with result_col:
        card_html = _result_card(result)
        if result.get("saved_id") is None:
            card_html += (
                '<div class="info-banner">'
                f'{ui.svg_icon("spark", 14)}'
                "<span>This is a sample preview for the default profile. Submit the form to score your inputs and save the call to the prediction log.</span>"
                "</div>"
            )
        st.markdown(card_html, unsafe_allow_html=True)
        st.markdown(_drivers_html(result), unsafe_allow_html=True)
        st.markdown(_actions_html(result), unsafe_allow_html=True)
