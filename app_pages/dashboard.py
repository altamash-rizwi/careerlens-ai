"""Resume quality assessment dashboard and extracted skill taxonomy view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui_helpers import (
    build_criteria_bar_figure,
    build_quality_gauge_figure,
    build_skill_category_figure,
)

st.title("Quality Dashboard", icon=":material/dashboard:", anchor=False)

parsed = st.session_state.get("parsed_resume")
quality = st.session_state.get("quality_report")
skills_res = st.session_state.get("skills_result")

if not (parsed and quality and skills_res):
    st.warning(
        "No resume has been analyzed in this session yet. Upload a resume or load the sample profile to view quality diagnostics.",
        title="Resume required",
        icon=":material/upload_file:",
    )
    st.page_link("app_pages/home.py", label="Go to Home & Upload", icon=":material/home:")
    st.stop()

st.caption(f"Analyzing `{parsed.filename}` ({parsed.file_type}, {parsed.word_count} words, ~{parsed.page_count} page(s))")

st.info(
    quality.score_disclaimer,
    title="Transparent heuristic rubric (non-ATS)",
    icon=":material/info:",
)

# Top KPI row
with st.grid(4):
    st.metric(
        "Heuristic score",
        f"{quality.total_score} / {quality.max_score}",
        delta=quality.rating_band,
        border=True,
        height="stretch",
    )
    st.metric(
        "Extracted skills",
        str(len(skills_res.skills)),
        delta=f"{len(skills_res.by_category)} categories",
        border=True,
        height="stretch",
    )
    st.metric(
        "Quantified metrics",
        str(quality.quantified_metrics_found),
        delta=f"{quality.action_verbs_found} action verbs",
        border=True,
        height="stretch",
    )
    st.metric(
        "Detected sections",
        f"{len(parsed.detected_sections)} / 6",
        delta=f"{quality.bullet_lines_count} bullet lines",
        border=True,
        height="stretch",
    )

# Interactive Plotly charts row
chart_left, chart_right = st.columns([2, 3])
with chart_left:
    with st.container(border=True, height="stretch"):
        gauge_fig = build_quality_gauge_figure(quality)
        st.plotly_chart(
            gauge_fig,
            width="stretch",
            alt=f"Heuristic resume quality gauge showing {quality.total_score} out of {quality.max_score}, rated {quality.rating_band}.",
        )
with chart_right:
    with st.container(border=True, height="stretch"):
        bar_fig = build_criteria_bar_figure(quality)
        st.plotly_chart(
            bar_fig,
            width="stretch",
            alt="Horizontal bar chart comparing percentage scores across the five transparent resume rubric criteria.",
        )

# Rubric table + Strengths/Improvements
with st.container(border=True):
    st.subheader("Transparent scoring breakdown", icon=":material/rule:")
    rubric_df = pd.DataFrame(
        [
            {
                "Criterion": c.label,
                "Score": c.score,
                "Max Points": c.max_score,
                "Attainment (%)": c.percentage,
                "Transparent Rationale": c.rationale,
            }
            for c in quality.criteria
        ]
    )
    st.dataframe(
        rubric_df,
        hide_index=True,
        width="stretch",
        alt="Table detailing exact points, weights, and rationale for each heuristic resume quality criterion.",
    )

str_col, imp_col = st.columns(2)
with str_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Observed strengths", icon=":material/check_circle:")
        if quality.strengths:
            for item in quality.strengths:
                st.markdown(f"- :green[:material/check:] {item}")
        else:
            st.caption("No rubric threshold strengths met yet; see improvement checklist.")

        st.markdown("**Detected sections**")
        if parsed.detected_sections:
            st.markdown(" ".join(f":blue-badge[{sec}]" for sec in parsed.detected_sections))
        else:
            st.caption("No standard section headings detected.")

with imp_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Improvement checklist", icon=":material/checklist:")
        if quality.improvement_checklist:
            for item in quality.improvement_checklist:
                st.markdown(f"- :orange[:material/arrow_right:] {item}")
        else:
            st.success("All core heuristic checks satisfied!", icon=":material/verified:")

# Skills section
with st.container(border=True):
    st.subheader("Extracted skills inventory", icon=":material/psychology:")
    if skills_res.skills:
        sk_chart_col, sk_list_col = st.columns([3, 2])
        with sk_chart_col:
            cat_fig = build_skill_category_figure(skills_res)
            st.plotly_chart(
                cat_fig,
                width="stretch",
                alt="Horizontal bar chart of detected resume skills grouped by technology category.",
            )
        with sk_list_col:
            for category, skill_names in skills_res.by_category.items():
                st.markdown(f"**{category}**")
                st.markdown(" ".join(f":violet-badge[{s}]" for s in skill_names))
    else:
        st.warning(
            "No taxonomy skills matched in the uploaded text. Ensure core tools and languages are explicitly named.",
            icon=":material/warning:",
        )
