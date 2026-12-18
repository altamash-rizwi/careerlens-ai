"""Gemini AI career improvement suggestions, PII minimization, and learning roadmap."""

from __future__ import annotations

import streamlit as st

from ai_analyzer import generate_career_guidance, minimize_pii
from config import get_gemini_api_key, get_gemini_model

st.title("AI Guidance & Roadmap", icon=":material/auto_awesome:", anchor=False)

parsed = st.session_state.get("parsed_resume")
quality = st.session_state.get("quality_report")
skills_res = st.session_state.get("skills_result")
all_recs = st.session_state.get("all_recommendations")
skill_gaps = st.session_state.get("skill_gaps")
jd_match = st.session_state.get("jd_match_result")

if not (parsed and quality and skills_res and all_recs and skill_gaps):
    st.warning(
        "Analyze a resume on Home & Upload before generating personalized career guidance and a learning roadmap.",
        title="Resume required",
        icon=":material/upload_file:",
    )
    st.page_link("app_pages/home.py", label="Go to Home & Upload", icon=":material/home:")
    st.stop()

redaction_preview = minimize_pii(parsed.text)
api_key_available = bool(get_gemini_api_key())

with st.container(border=True):
    st.subheader("Privacy controls & analysis mode", icon=":material/privacy_tip:")

    p_col1, p_col2 = st.columns([3, 2], vertical_alignment="top")
    with p_col1:
        mode = st.segmented_control(
            "Guidance engine",
            options=["Offline Deterministic Engine", "Google Gemini AI"],
            default="Google Gemini AI" if api_key_available else "Offline Deterministic Engine",
            key="guidance_mode_select",
        )
        target_role = st.text_input(
            "Target role focus (optional)",
            value=st.session_state.get("target_role_input") or all_recs[0].job_title,
            key="guidance_target_role",
            help="Tailors improvement priorities and the 3-phase learning roadmap toward this role.",
        )
        st.session_state.target_role_input = target_role

    with p_col2:
        st.markdown("**Automatic PII minimization summary**")
        st.caption(
            f"Redacted before any external API call: "
            f"{redaction_preview.redactions_applied['emails']} email(s), "
            f"{redaction_preview.redactions_applied['phones']} phone(s), "
            f"{redaction_preview.redactions_applied['urls']} URL(s), "
            f"{redaction_preview.redactions_applied['header_or_address']} name/address line(s)."
        )
        st.caption(
            f"Environment status: `GEMINI_API_KEY` is {'detected' if api_key_available else 'not set'} "
            f"(configured model: `{get_gemini_model()}`)."
        )

    with st.expander("Inspect exact PII-redacted text sent if Gemini is enabled"):
        st.code(redaction_preview.redacted_text, language="text")

    use_gemini = mode == "Google Gemini AI"
    consent_given = False
    if use_gemini:
        consent_given = st.checkbox(
            "I give explicit consent to send the PII-redacted resume text and skill summary above to the Google Gemini API.",
            value=bool(st.session_state.get("gemini_consent", False)),
            key="gemini_consent_checkbox",
        )
        st.session_state.gemini_consent = consent_given
        if not api_key_available:
            st.warning(
                "No `GEMINI_API_KEY` was found in environment variables. Running will automatically use the deterministic offline fallback.",
                icon=":material/key_off:",
            )

    run_btn = st.button(
        "Generate career guidance & roadmap",
        type="primary",
        icon=":material/auto_awesome:",
        key="run_guidance_btn",
    )

if run_btn:
    with st.spinner("Generating career guidance and personalized learning roadmap..."):
        result = generate_career_guidance(
            parsed=parsed,
            skills_res=skills_res,
            quality=quality,
            recommendations=all_recs,
            skill_gaps=skill_gaps,
            jd_match=jd_match,
            target_role=target_role.strip() or None,
            user_consent=consent_given,
            use_gemini=use_gemini,
        )
        st.session_state.guidance_result = result

guidance = st.session_state.get("guidance_result")
if guidance is not None:
    if guidance.source == "gemini":
        st.success(
            guidance.status_note,
            title=f"AI-generated guidance ({guidance.model_used})",
            icon=":material/auto_awesome:",
        )
    else:
        st.info(
            guidance.status_note,
            title="Offline deterministic analysis (no external AI used)",
            icon=":material/offline_bolt:",
        )

    with st.container(border=True):
        st.subheader("Executive summary", icon=":material/summarize:")
        st.write(guidance.executive_summary)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True, height="stretch"):
            st.subheader("Resume improvement suggestions", icon=":material/edit_note:")
            for tip in guidance.resume_improvements:
                st.markdown(f"- {tip}")
    with c2:
        with st.container(border=True, height="stretch"):
            st.subheader("Bullet rewrite guidance", icon=":material/format_list_bulleted:")
            for bullet_tip in guidance.bullet_rewrite_guidance:
                st.markdown(f"- {bullet_tip}")

    st.subheader("Personalized 3-phase learning roadmap", icon=":material/route:")
    for phase in guidance.learning_roadmap:
        with st.container(border=True):
            st.markdown(f"**{phase.phase}**")
            if phase.focus_skills:
                st.markdown(" ".join(f":blue-badge[{s}]" for s in phase.focus_skills))
            for action in phase.actions:
                st.markdown(f"- {action}")
            if phase.milestone_project:
                st.caption(f"Milestone project: **{phase.milestone_project}**")
