"""NEXUS · AI-Powered Student Placement Prediction System (Streamlit app)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="NEXUS · Placement Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.config import COPYRIGHT_NOTICE, PROJECT_REPO_URL
from src.database import count_predictions, init_database, load_students
from src.model import ensure_ready, load_bundle, load_metrics
from src.ui import inject_css
from src.views import analytics, model_lab, overview, predict, sql_studio

inject_css()

NAV = [
    ("01 / Command Center", "overview"),
    ("02 / Predict Student", "predict"),
    ("03 / Analytics", "analytics"),
    ("04 / Model Lab", "model"),
    ("05 / SQL Studio", "sql"),
]


@st.cache_resource(show_spinner=False)
def get_bundle() -> dict:
    ensure_ready()
    return load_bundle()


@st.cache_data(show_spinner=False)
def get_students():
    init_database(force=False)
    return load_students()


bundle = get_bundle()
metrics = load_metrics(bundle)
data = get_students()


def sidebar(bundle: dict, metrics: dict) -> str:
    st.sidebar.markdown(
        '<div class="side-brand">'
        '<div class="side-mark">N</div>'
        '<div><div class="side-brand-name">NEXUS</div>'
        '<span class="side-brand-sub">Placement Intelligence</span></div>'
        "</div>"
        '<div class="side-label">Workspace</div>',
        unsafe_allow_html=True,
    )

    labels = [label for label, _ in NAV]
    selected = st.sidebar.radio("Workspace", labels, key="nav", label_visibility="collapsed")
    page = dict(NAV)[selected]

    try:
        saved_calls = count_predictions()
    except Exception:
        saved_calls = 0

    test = metrics["test"]
    st.sidebar.markdown('<div class="side-divider"></div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="side-foot">'
        '<div class="side-foot-title">SYSTEM STATUS</div>'
        f'<div class="side-foot-row"><span>Model</span><b>{metrics["selected_model"]}</b></div>'
        f'<div class="side-foot-row"><span>ROC-AUC</span><b>{test["roc_auc"]:.3f}</b></div>'
        f'<div class="side-foot-row"><span>Cohort</span><b>{metrics["dataset"]["total_students"]:,} students</b></div>'
        f'<div class="side-foot-row"><span>Saved calls</span><b>{saved_calls:,}</b></div>'
        '<div class="side-status"><span class="pulse-dot"></span> System operational</div>'
        "</div>"
        '<div class="side-note">NEXUS is an educational project. The cohort data is synthetic. '
        "Use predictions as decision support, never as the only reason for a hiring or admission decision.</div>"
        f'<div class="side-copy">{COPYRIGHT_NOTICE}</div>',
        unsafe_allow_html=True,
    )
    return page


page = sidebar(bundle, metrics)

if page == "overview":
    overview.render(data, bundle, metrics)
elif page == "predict":
    predict.render(bundle, metrics)
elif page == "analytics":
    analytics.render(data)
elif page == "model":
    model_lab.render(bundle, metrics)
elif page == "sql":
    sql_studio.render()

LEGAL_DOCS = [
    ("Terms of Service", "TERMS_OF_SERVICE.md"),
    ("Privacy Policy", "PRIVACY_POLICY.md"),
    ("Cookie Policy", "COOKIE_POLICY.md"),
    ("Contact Us", "CONTACT.md"),
]


def legal_footer() -> None:
    links = '<span class="site-footer-sep">·</span>'.join(
        f'<a href="{PROJECT_REPO_URL}/blob/main/{filename}" target="_blank" rel="noopener noreferrer">{label}</a>'
        for label, filename in LEGAL_DOCS
    )
    st.markdown(
        '<div class="site-footer">'
        f'<div class="site-footer-links">{links}</div>'
        f'<div class="site-footer-copy">{COPYRIGHT_NOTICE}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


legal_footer()
