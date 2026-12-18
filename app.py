"""CareerLens AI — Main Streamlit multipage application entrypoint."""

from __future__ import annotations

import streamlit as st

from config import ASSETS_DIR
from ui_helpers import init_session_state, render_sidebar_status

st.set_page_config(
    page_icon=":material/analytics:",
    layout="wide",
)

brand_logo = ASSETS_DIR / "logo_brand.svg"
icon_logo = ASSETS_DIR / "logo.svg"
if brand_logo.exists() and icon_logo.exists():
    st.logo(str(brand_logo), size=36, icon_image=str(icon_logo), icon_size=30)
elif icon_logo.exists():
    st.logo(str(icon_logo), size="large")

init_session_state()

pages = [
    st.Page(
        "app_pages/home.py",
        title="Home & Upload",
        icon=":material/home:",
        default=True,
        help="Upload a resume in memory, load a demo profile, and optionally paste a target job description.",
    ),
    st.Page(
        "app_pages/dashboard.py",
        title="Quality Dashboard",
        icon=":material/dashboard:",
        help="View transparent heuristic quality scores, rubric breakdown, and extracted skills.",
    ),
    st.Page(
        "app_pages/job_matching.py",
        title="Job Matching & Gaps",
        icon=":material/work_outline:",
        help="Explore TF-IDF job description match, 120 synthetic role recommendations, and skill gaps.",
    ),
    st.Page(
        "app_pages/ai_guidance.py",
        title="AI Guidance & Roadmap",
        icon=":material/auto_awesome:",
        help="Review PII-minimized Gemini AI career advice or deterministic offline roadmap.",
    ),
    st.Page(
        "app_pages/export_report.py",
        title="Export & Dataset",
        icon=":material/download:",
        help="Download PDF or Markdown analysis reports and inspect the synthetic job catalog.",
    ),
]

current_page = st.navigation(pages, position="sidebar")
current_page.run()
render_sidebar_status()
