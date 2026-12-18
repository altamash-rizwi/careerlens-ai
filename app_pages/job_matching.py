"""TF-IDF job description matching, synthetic job recommendations, and skill-gap analysis."""

from __future__ import annotations

import streamlit as st

from config import EXPERIENCE_LEVELS, JOB_DOMAINS
from job_matcher import analyze_skill_gaps, match_resume_to_jd, recommend_jobs
from ui_helpers import (
    SAMPLE_JD_TEXT,
    build_domain_readiness_figure,
    build_jd_overlap_figure,
    build_job_recommendations_figure,
    build_skill_gap_figure,
    get_cached_jobs_df,
)

st.title("Job Matching & Skill Gaps", icon=":material/work_outline:", anchor=False)

parsed = st.session_state.get("parsed_resume")
skills_res = st.session_state.get("skills_result")

if not (parsed and skills_res):
    st.warning(
        "Upload a resume or load the sample resume on Home & Upload first to compute job similarity and skill gaps.",
        title="Resume required",
        icon=":material/upload_file:",
    )
    st.page_link("app_pages/home.py", label="Go to Home & Upload", icon=":material/home:")
    st.stop()

jobs_df = get_cached_jobs_df()

tab_jd, tab_recs, tab_gaps = st.tabs(
    [
        ":material/description: Target job description match",
        ":material/recommend: Recommended synthetic jobs",
        ":material/analytics: Skill-gap & domain readiness",
    ]
)

with tab_jd:
    with st.container(border=True):
        st.subheader("Compare resume against a target job description", icon=":material/compare_arrows:")
        with st.form("jd_match_form", border=False):
            jd_text_val = st.text_area(
                "Target job description text",
                value=st.session_state.get("jd_text", ""),
                height=160,
                placeholder="Paste any job description here to compute TF-IDF cosine similarity and skill overlap...",
            )
            with st.container(horizontal=True):
                submit_jd = st.form_submit_button("Compute JD match", type="primary", icon=":material/calculate:")
                fill_sample_jd = st.form_submit_button("Use sample Data Science JD", icon=":material/science:")

        if fill_sample_jd:
            st.session_state.jd_text = SAMPLE_JD_TEXT
            st.session_state.jd_match_result = match_resume_to_jd(parsed.text, skills_res.skills, SAMPLE_JD_TEXT)
            st.rerun()

        if submit_jd:
            clean_jd = jd_text_val.strip()
            if not clean_jd:
                st.error("Please paste a non-empty job description before running JD matching.", icon=":material/error:")
            else:
                st.session_state.jd_text = clean_jd
                st.session_state.jd_match_result = match_resume_to_jd(parsed.text, skills_res.skills, clean_jd)

    jd_match = st.session_state.get("jd_match_result")
    if jd_match is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Composite alignment", f"{jd_match.composite_match_pct}%", border=True, height="stretch")
        m2.metric("TF-IDF cosine similarity", f"{jd_match.tfidf_similarity_pct}%", border=True, height="stretch")
        m3.metric("JD skill match", f"{jd_match.skill_match_pct}%", border=True, height="stretch")

        c_left, c_right = st.columns([2, 3])
        with c_left:
            with st.container(border=True, height="stretch"):
                st.plotly_chart(
                    build_jd_overlap_figure(jd_match),
                    width="stretch",
                    alt=f"Donut chart showing {len(jd_match.matched_skills)} matched skills and {len(jd_match.missing_skills)} missing skills against the target job description.",
                )
        with c_right:
            with st.container(border=True, height="stretch"):
                st.markdown("**Matched skills**")
                if jd_match.matched_skills:
                    st.markdown(" ".join(f":green-badge[{s}]" for s in jd_match.matched_skills))
                else:
                    st.caption("No overlapping taxonomy skills detected.")

                st.space("small")
                st.markdown("**Missing skills from JD**")
                if jd_match.missing_skills:
                    st.markdown(" ".join(f":orange-badge[{s}]" for s in jd_match.missing_skills))
                else:
                    st.success("All taxonomy skills detected in the JD are present on your resume!", icon=":material/check_circle:")

                st.space("small")
                st.markdown("**Top shared TF-IDF terms**")
                st.caption(", ".join(jd_match.top_shared_terms) if jd_match.top_shared_terms else "None")
    else:
        st.info(
            "Paste a target job description above or click **Use sample Data Science JD** to compute TF-IDF similarity and exact missing skills.",
            icon=":material/info:",
        )

with tab_recs:
    st.info(
        f"Recommendations below come from our local synthetic dataset of {len(jobs_df)} simulated career profiles "
        "across 10 domains — created for educational matching and skill-gap analysis, not live vacancies.",
        title="Synthetic job catalog notice",
        icon=":material/science:",
    )

    with st.container(border=True):
        f_col1, f_col2, f_col3 = st.columns([2, 2, 1], vertical_alignment="bottom")
        selected_domains = f_col1.multiselect(
            "Filter by domain",
            options=list(JOB_DOMAINS),
            default=[],
            placeholder="All 10 domains",
            key="rec_domain_filter",
        )
        selected_levels = f_col2.pills(
            "Experience level",
            options=list(EXPERIENCE_LEVELS),
            selection_mode="multi",
            key="rec_level_filter",
        )
        top_n = f_col3.slider("Top roles", min_value=3, max_value=15, value=8, key="rec_top_n")

    filtered_recs = recommend_jobs(
        resume_text=parsed.text,
        resume_skills=skills_res.skills,
        jobs_df=jobs_df,
        domains=selected_domains or None,
        experience_levels=list(selected_levels) if selected_levels else None,
        top_n=top_n,
    )

    if not filtered_recs:
        st.warning("No synthetic job profiles match the selected filters. Broaden your domain or level selection.")
    else:
        with st.container(border=True):
            st.plotly_chart(
                build_job_recommendations_figure(filtered_recs),
                width="stretch",
                alt="Grouped horizontal bar chart comparing composite match, TF-IDF similarity, and skill match percentages across top recommended synthetic roles.",
            )

        st.subheader(f"Recommended synthetic job cards ({len(filtered_recs)})", icon=":material/badge:")
        for rec in filtered_recs:
            with st.container(border=True):
                head_l, head_r = st.columns([3, 1], vertical_alignment="center")
                with head_l:
                    st.markdown(
                        f"**{rec.job_title}**  :blue-badge[{rec.domain}] :violet-badge[{rec.experience_level}] :gray-badge[Synthetic: {rec.job_id}]"
                    )
                    st.caption(f"Typical education: {rec.education}")
                with head_r:
                    st.metric("Composite match", f"{rec.composite_match_pct}%")

                st.write(rec.job_description)
                st.caption(
                    f"TF-IDF cosine similarity: **{rec.tfidf_similarity_pct}%** | "
                    f"Required skill coverage: **{rec.skill_match_pct}%** ({len(rec.matched_skills)}/{len(rec.required_skills)} skills)"
                )

                m_col, g_col = st.columns(2)
                with m_col:
                    st.markdown("**Matched skills:** " + (" ".join(f":green-badge[{s}]" for s in rec.matched_skills) or "_None_"))
                with g_col:
                    st.markdown("**Missing skills:** " + (" ".join(f":orange-badge[{s}]" for s in rec.missing_skills) or ":green-badge[None]"))

with tab_gaps:
    all_recs = st.session_state.get("all_recommendations") or []
    gap_domain = st.selectbox(
        "Scope skill-gap analysis to domain",
        options=["All Domains (Top 10 Overall Matches)", *JOB_DOMAINS],
        key="gap_domain_scope",
    )

    if gap_domain == "All Domains (Top 10 Overall Matches)":
        scoped_recs = all_recs[:10]
        scope_label = "Top 10 Overall Synthetic Matches"
    else:
        scoped_recs = [r for r in all_recs if r.domain == gap_domain][:6]
        scope_label = f"{gap_domain} (Top 6 Roles)"

    scoped_gaps = analyze_skill_gaps(
        recommendations=scoped_recs,
        all_domain_recommendations=all_recs,
        target_scope=scope_label,
    )

    g_left, g_right = st.columns(2)
    with g_left:
        with st.container(border=True, height="stretch"):
            if scoped_gaps.top_gaps:
                st.plotly_chart(
                    build_skill_gap_figure(scoped_gaps),
                    width="stretch",
                    alt="Horizontal bar chart ranking missing skills by how frequently they appear in top matched roles.",
                )
            else:
                st.success("Zero skill gaps detected for the selected roles!", icon=":material/check_circle:")
    with g_right:
        with st.container(border=True, height="stretch"):
            st.plotly_chart(
                build_domain_readiness_figure(scoped_gaps),
                width="stretch",
                alt="Horizontal bar chart comparing candidate readiness across all ten technology career domains.",
            )

    if scoped_gaps.top_gaps:
        with st.container(border=True):
            st.subheader("Prioritized skill-gap action table", icon=":material/school:")
            for item in scoped_gaps.top_gaps[:10]:
                badge_color = "red" if item.priority == "High" else ("orange" if item.priority == "Medium" else "blue")
                st.markdown(
                    f":{badge_color}-badge[{item.priority}] **{item.skill}** ({item.category}, {item.difficulty}) "
                    f"— requested in {item.demand_count}/{scoped_gaps.total_jobs_analyzed} roles ({item.demand_pct}%)"
                )
                st.caption(f"Recommended action: {item.learning_tip}")
