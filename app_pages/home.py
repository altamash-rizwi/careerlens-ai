"""Landing page, prominent resume upload workspace, and sample profile loader."""

from __future__ import annotations

import streamlit as st

from config import APP_NAME, APP_TAGLINE, MAX_UPLOAD_SIZE_MB
from resume_parser import ResumeParseError, parse_resume_bytes
from ui_helpers import (
    SAMPLE_JD_TEXT,
    clear_analysis_state,
    get_cached_jobs_df,
    load_sample_resume,
    run_full_analysis,
)

st.title(APP_NAME, icon=":material/analytics:", anchor=False)
st.markdown(f"**{APP_TAGLINE}**")
st.caption(
    "Upload your resume to evaluate transparent rubric quality, match against 120 synthetic career profiles "
    "with TF-IDF cosine similarity, and generate a personalized skill-gap roadmap."
)

st.space("small")

left_col, right_col = st.columns([3, 2], vertical_alignment="top")

with left_col:
    with st.container(border=True):
        st.subheader("Upload & analyze your resume", icon=":material/upload_file:")
        st.markdown(
            f":blue-badge[Max {MAX_UPLOAD_SIZE_MB} MB] :green-badge[PDF, DOCX, TXT] :gray-badge[In-Memory Only]"
        )

        uploader_key = f"resume_file_uploader_{st.session_state.get('uploader_nonce', 0)}"
        uploaded_file = st.file_uploader(
            "Choose a resume file (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt"],
            key=uploader_key,
            help=f"Strict {MAX_UPLOAD_SIZE_MB} MB limit. Empty, encrypted, corrupted, or scanned image-only PDFs are safely rejected.",
        )

        current_sig = (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
        prev_origin = st.session_state.get("resume_origin")
        prev_sig = st.session_state.get("uploaded_file_sig")

        # Prevent stale results when an uploaded file is removed or swapped for a different file
        if prev_origin == "upload" and current_sig != prev_sig:
            clear_analysis_state(keep_jd=True)
            if current_sig is None:
                st.info(
                    "Uploaded resume removed. Previous analysis results have been cleared.",
                    icon=":material/info:",
                )

        jd_input = st.text_area(
            "Optional target job description",
            value=st.session_state.get("jd_text", ""),
            height=135,
            key="home_jd_textarea",
            placeholder="Paste a target job description here to measure TF-IDF cosine similarity and skill alignment...",
        )

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            analyze_clicked = st.button(
                "Analyze uploaded resume",
                type="primary",
                icon=":material/play_arrow:",
                key="analyze_uploaded_btn",
                width="stretch",
                disabled=uploaded_file is None,
            )
        with btn_col2:
            sample_clicked = st.button(
                "Load sample resume & JD",
                type="secondary",
                icon=":material/science:",
                key="load_sample_btn",
                width="stretch",
                help="Runs the full pipeline on an in-memory synthetic student resume so you can explore every dashboard.",
            )

        if analyze_clicked and uploaded_file is not None:
            with st.spinner("Validating file, extracting skills, and running TF-IDF matching..."):
                clear_analysis_state(keep_jd=True)
                try:
                    raw_bytes = uploaded_file.getvalue()
                    parsed = parse_resume_bytes(raw_bytes, uploaded_file.name)
                    run_full_analysis(parsed, jd_text=jd_input)
                    st.session_state.resume_origin = "upload"
                    st.session_state.uploaded_file_sig = current_sig
                    st.session_state.target_role_input = ""
                    st.session_state.gemini_consent = False
                    st.success(
                        f"Analyzed `{parsed.filename}` ({parsed.word_count} words, "
                        f"{len(st.session_state.skills_result.skills)} skills detected).",
                        title="Analysis complete",
                        icon=":material/check_circle:",
                    )
                except ResumeParseError as exc:
                    st.error(
                        str(exc),
                        title="Could not process uploaded file",
                        icon=":material/error:",
                    )
                except Exception as exc:
                    st.error(
                        f"Unexpected error during analysis: {exc}",
                        title="Analysis failed",
                        icon=":material/error:",
                    )

        if sample_clicked:
            with st.spinner("Loading synthetic sample profile and computing matches..."):
                load_sample_resume(include_sample_jd=True)
            st.success(
                "Loaded synthetic sample resume (`sample_alex_morgan_resume.txt`) and sample Data Science JD.",
                title="Sample profile ready",
                icon=":material/check_circle:",
            )

with right_col:
    with st.container(border=True):
        st.subheader("Session summary", icon=":material/summarize:")
        parsed = st.session_state.get("parsed_resume")
        quality = st.session_state.get("quality_report")
        skills_res = st.session_state.get("skills_result")
        recs = st.session_state.get("all_recommendations")

        if parsed and quality and skills_res and recs:
            st.metric(
                "Heuristic quality score",
                f"{quality.total_score} / {quality.max_score}",
                delta=quality.rating_band,
                border=True,
            )
            m1, m2 = st.columns(2)
            m1.metric("Detected skills", str(len(skills_res.skills)), border=True)
            m2.metric("Top synthetic match", f"{recs[0].composite_match_pct}%", border=True)

            st.caption(f"Best matched synthetic role: **{recs[0].job_title}** ({recs[0].domain})")
            for warning_msg in parsed.warnings:
                st.warning(warning_msg, icon=":material/warning:")

            st.markdown("**Explore results**")
            with st.container(horizontal=True):
                st.page_link("app_pages/dashboard.py", label="Quality Dashboard", icon=":material/dashboard:")
                st.page_link("app_pages/job_matching.py", label="Job Matches", icon=":material/work_outline:")
                st.page_link("app_pages/ai_guidance.py", label="AI Roadmap", icon=":material/auto_awesome:")

            if st.button(
                "Clear session & reset",
                icon=":material/delete_sweep:",
                type="tertiary",
                key="clear_session_btn",
            ):
                clear_analysis_state(keep_jd=False, reset_uploader=True)
                st.rerun()
        else:
            st.info(
                "Select a resume file on the left and click **Analyze uploaded resume**, or click **Load sample resume & JD** to explore the dashboards immediately.",
                title="Ready to analyze",
                icon=":material/info:",
            )
            with st.expander("Preview sample job description used in demo mode"):
                st.text(SAMPLE_JD_TEXT.strip())

st.space("small")

# Platform methodology highlights below the primary upload workspace
col_a, col_b, col_c = st.columns(3)
with col_a:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/fact_check: Transparent quality rubric**")
        st.caption(
            "Inspectable 100-point heuristic breakdown across sections, quantified outcomes, skills, readability, and length — never a black-box ATS claim."
        )
with col_b:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/hub: TF-IDF & skill-gap matching**")
        st.caption(
            f"Matches your resume against {len(get_cached_jobs_df())} clearly labeled synthetic career profiles across 10 domains plus any pasted job description."
        )
with col_c:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/shield_lock: Privacy-first & offline-ready**")
        st.caption(
            "Uploads are parsed strictly in memory and never saved to disk. External Gemini AI requires explicit consent after automatic PII redaction."
        )
