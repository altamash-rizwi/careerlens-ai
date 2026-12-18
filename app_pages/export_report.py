"""Downloadable analysis report generator and synthetic dataset explorer."""

from __future__ import annotations

import streamlit as st

from config import JOB_DOMAINS
from report_generator import generate_markdown_report, generate_pdf_report
from ui_helpers import get_cached_jobs_df, get_cached_skills_df

st.title("Export & Dataset Explorer", icon=":material/download:", anchor=False)

parsed = st.session_state.get("parsed_resume")
quality = st.session_state.get("quality_report")
skills_res = st.session_state.get("skills_result")
all_recs = st.session_state.get("all_recommendations")
skill_gaps = st.session_state.get("skill_gaps")
guidance = st.session_state.get("guidance_result")
jd_match = st.session_state.get("jd_match_result")

with st.container(border=True):
    st.subheader("Downloadable analysis report", icon=":material/picture_as_pdf:")
    if parsed and quality and skills_res and all_recs and skill_gaps and guidance:
        pdf_bytes = generate_pdf_report(
            parsed=parsed,
            skills_res=skills_res,
            quality=quality,
            recommendations=all_recs[:10],
            skill_gaps=skill_gaps,
            guidance=guidance,
            jd_match=jd_match,
        )
        md_text = generate_markdown_report(
            parsed=parsed,
            skills_res=skills_res,
            quality=quality,
            recommendations=all_recs[:10],
            skill_gaps=skill_gaps,
            guidance=guidance,
            jd_match=jd_match,
        )

        with st.container(horizontal=True):
            st.download_button(
                "Download PDF analysis report",
                data=pdf_bytes,
                file_name="careerlens_analysis_report.pdf",
                mime="application/pdf",
                type="primary",
                icon=":material/picture_as_pdf:",
                key="download_pdf_btn",
            )
            st.download_button(
                "Download Markdown report",
                data=md_text,
                file_name="careerlens_analysis_report.md",
                mime="text/markdown",
                icon=":material/markdown:",
                key="download_md_btn",
            )

        with st.expander("Preview Markdown report"):
            st.markdown(md_text)
    else:
        st.info(
            "Analyze a resume on Home & Upload first to generate a personalized PDF and Markdown career analysis report.",
            icon=":material/info:",
        )
        st.page_link("app_pages/home.py", label="Go to Home & Upload", icon=":material/home:")

st.space("small")

with st.container(border=True):
    st.subheader("Synthetic job profiles catalog", icon=":material/dataset:")
    jobs_df = get_cached_jobs_df()
    st.caption(
        f"Inspect all {len(jobs_df)} synthetic career profiles across {len(JOB_DOMAINS)} domains. "
        "Every entry is clearly labeled as a simulated career profile for educational evaluation."
    )

    f1, f2 = st.columns([2, 2])
    domain_pick = f1.multiselect(
        "Filter catalog by domain",
        options=list(JOB_DOMAINS),
        default=[],
        placeholder="All domains",
        key="catalog_domain_filter",
    )
    search_kw = f2.text_input(
        "Search job title or skill",
        placeholder="e.g., FastAPI, Kubernetes, Data Scientist...",
        key="catalog_search",
    )

    view_df = jobs_df[["job_id", "job_title", "domain", "experience_level", "education", "required_skills", "dataset_label"]].copy()
    if domain_pick:
        view_df = view_df[view_df["domain"].isin(domain_pick)]
    if search_kw.strip():
        kw = search_kw.strip().lower()
        mask = (
            view_df["job_title"].str.lower().str.contains(kw, na=False)
            | view_df["required_skills"].str.lower().str.contains(kw, na=False)
            | view_df["domain"].str.lower().str.contains(kw, na=False)
        )
        view_df = view_df[mask]

    st.dataframe(
        view_df,
        hide_index=True,
        width="stretch",
        height=360,
        alt=f"Table of {len(view_df)} synthetic job profiles showing title, domain, experience level, education, and required skills.",
    )

with st.container(border=True):
    st.subheader("Curated skills taxonomy (skills.json)", icon=":material/category:")
    skills_df = get_cached_skills_df()
    st.dataframe(
        skills_df,
        hide_index=True,
        width="stretch",
        height=300,
        alt=f"Table of {len(skills_df)} curated technical and domain skills with categories, aliases, and learning tips.",
    )
