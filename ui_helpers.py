"""Shared Streamlit state helpers, cached data loaders, and Plotly visualizations."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai_analyzer import CareerGuidanceResult, generate_career_guidance
from config import APP_NAME, APP_TAGLINE, JOBS_CSV_PATH, SKILLS_JSON_PATH, get_gemini_api_key
from job_matcher import (
    JobDescriptionMatchResult,
    JobRecommendation,
    SkillGapSummary,
    analyze_skill_gaps,
    load_jobs_dataset,
    match_resume_to_jd,
    recommend_jobs,
)
from resume_parser import ParsedResume, build_parsed_resume_from_text
from resume_scorer import ResumeQualityReport, assess_resume_quality
from skill_extractor import SkillExtractionResult, extract_skills, load_skill_catalog

SAMPLE_RESUME_TEXT = """Alex Morgan
alex.morgan@example.com | +1-555-014-8820 | https://github.com/alexmorgan-dev | https://linkedin.com/in/alexmorgan

Summary
Computer Science graduate focused on Python backend development, data analysis, and applied machine learning. Built reproducible APIs and analytics dashboards with automated tests.

Education
Bachelor of Science in Computer Science, State University (2022 - 2026)
Coursework: Data Structures, Algorithms, Database Systems, Machine Learning, Cloud Computing

Experience
Software Engineering Intern, FinMetrics Lab (May 2025 - Aug 2025)
- Built 4 FastAPI endpoints backed by PostgreSQL, reducing report query latency by 35%.
- Automated data validation and unit testing with pytest, achieving 88% test coverage across 120+ test cases.
- Containerized local development services with Docker and maintained CI/CD checks in GitHub Actions.

Data Analytics Teaching Assistant, State University (Sep 2024 - Apr 2025)
- Mentored 45+ students on Python, Pandas, NumPy, SQL joins, and statistical hypothesis testing.
- Created interactive Plotly dashboards to visualize weekly assignment completion metrics.

Projects
SmartDoc Classifier & Search API
- Trained a TF-IDF and scikit-learn text classifier across 10,000+ documents, reaching 91% validation F1 score.
- Deployed a REST API with Flask and SQLite, documented with OpenAPI and Git workflows.

Technical Skills
Python, SQL, PostgreSQL, FastAPI, Flask, Pandas, NumPy, scikit-learn, Data Visualization, Docker, Git, Automated Testing, REST APIs, Linux, CI/CD
"""

SAMPLE_JD_TEXT = """Junior Data Scientist / ML Engineer
We are seeking an analytical engineer to build predictive models, clean structured datasets, and deploy reliable Python APIs.
Required skills: Python, SQL, Pandas, NumPy, scikit-learn, Statistics, Feature Engineering, XGBoost, Docker, Git, Automated Testing, AWS.
Responsibilities include exploratory data analysis, model validation, containerizing inference endpoints with Docker, and collaborating in Agile sprints.
"""


def init_session_state() -> None:
    """Initialize all CareerLens AI session state keys safely."""
    defaults: dict[str, object] = {
        "parsed_resume": None,
        "skills_result": None,
        "quality_report": None,
        "all_recommendations": None,
        "skill_gaps": None,
        "jd_text": "",
        "jd_match_result": None,
        "guidance_result": None,
        "gemini_consent": False,
        "target_role_input": "",
        "resume_origin": None,
        "uploaded_file_sig": None,
        "uploader_nonce": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_data(ttl="1h")
def get_cached_jobs_df() -> pd.DataFrame:
    """Load and cache the synthetic jobs dataset."""
    return load_jobs_dataset(JOBS_CSV_PATH)


@st.cache_data(ttl="1h")
def get_cached_skills_df() -> pd.DataFrame:
    """Return skills.json catalog as a displayable DataFrame."""
    catalog = load_skill_catalog(SKILLS_JSON_PATH)
    return pd.DataFrame(
        [
            {
                "Skill": item.canonical,
                "Category": item.category,
                "Difficulty": item.difficulty,
                "Aliases": ", ".join(item.aliases) if item.aliases else "-",
                "Learning Tip": item.learning_tip,
            }
            for item in catalog
        ]
    )


def run_full_analysis(parsed: ParsedResume, jd_text: str = "") -> None:
    """Run extraction, heuristic scoring, job recommendations, skill gaps, and offline guidance."""
    skills_res = extract_skills(parsed.text)
    quality = assess_resume_quality(parsed, skills_res)
    jobs_df = get_cached_jobs_df()
    all_recs = recommend_jobs(
        resume_text=parsed.text,
        resume_skills=skills_res.skills,
        jobs_df=jobs_df,
        top_n=len(jobs_df),
    )
    top_recs = all_recs[:10]
    gaps = analyze_skill_gaps(
        recommendations=top_recs,
        all_domain_recommendations=all_recs,
        target_scope="Top 10 Recommended Synthetic Roles",
    )

    clean_jd = (jd_text or "").strip()
    jd_match: JobDescriptionMatchResult | None = None
    if clean_jd:
        jd_match = match_resume_to_jd(parsed.text, skills_res.skills, clean_jd)

    # Generate immediate deterministic offline guidance (user can optionally request Gemini on AI page)
    offline_guidance = generate_career_guidance(
        parsed=parsed,
        skills_res=skills_res,
        quality=quality,
        recommendations=top_recs,
        skill_gaps=gaps,
        jd_match=jd_match,
        user_consent=False,
        use_gemini=False,
    )

    st.session_state.parsed_resume = parsed
    st.session_state.skills_result = skills_res
    st.session_state.quality_report = quality
    st.session_state.all_recommendations = all_recs
    st.session_state.skill_gaps = gaps
    st.session_state.jd_text = clean_jd
    st.session_state.jd_match_result = jd_match
    st.session_state.guidance_result = offline_guidance


def load_sample_resume(include_sample_jd: bool = True) -> None:
    """Load an in-memory synthetic sample resume for instant demonstration."""
    parsed = build_parsed_resume_from_text(
        text=SAMPLE_RESUME_TEXT,
        filename="sample_alex_morgan_resume.txt",
        file_type="TXT (Sample)",
        page_count=1,
    )
    jd = SAMPLE_JD_TEXT if include_sample_jd else st.session_state.get("jd_text", "")
    run_full_analysis(parsed, jd_text=jd)
    st.session_state.resume_origin = "sample"
    st.session_state.uploaded_file_sig = None
    st.session_state.target_role_input = ""
    st.session_state.gemini_consent = False


def clear_analysis_state(keep_jd: bool = False, reset_uploader: bool = False) -> None:
    """Clear current uploaded resume and derived analytics from session memory."""
    for key in (
        "parsed_resume",
        "skills_result",
        "quality_report",
        "all_recommendations",
        "skill_gaps",
        "jd_match_result",
        "guidance_result",
        "resume_origin",
        "uploaded_file_sig",
    ):
        st.session_state[key] = None
    st.session_state.target_role_input = ""
    st.session_state.gemini_consent = False
    if not keep_jd:
        st.session_state.jd_text = ""
    if reset_uploader:
        st.session_state.uploader_nonce = int(st.session_state.get("uploader_nonce", 0)) + 1


def render_sidebar_status() -> None:
    """Render sidebar brand summary, active resume status, and privacy notice."""
    with st.sidebar:
        st.markdown(f"### {APP_NAME}")
        st.caption(APP_TAGLINE)

        parsed: ParsedResume | None = st.session_state.get("parsed_resume")
        quality: ResumeQualityReport | None = st.session_state.get("quality_report")
        api_ready = bool(get_gemini_api_key())

        with st.container(border=True):
            if parsed and quality:
                st.markdown(f"**Active resume:** `{parsed.filename}`")
                st.caption(
                    f"{parsed.word_count} words | Heuristic score: {quality.total_score}/{quality.max_score} ({quality.rating_band})"
                )
            else:
                st.markdown("**No resume loaded**")
                st.caption("Upload a PDF, DOCX, or TXT file on Home & Upload, or try the sample resume.")

        st.caption(
            f"Gemini API key: {'Configured' if api_ready else 'Not configured (offline fallback active)'}"
        )
        st.caption("Privacy: Resumes are processed in memory and never stored permanently.")


def build_quality_gauge_figure(quality: ResumeQualityReport) -> go.Figure:
    """Create a Plotly indicator gauge for the heuristic resume quality score."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=quality.total_score,
            number={"suffix": f" / {quality.max_score}", "font": {"size": 28}},
            title={"text": f"Heuristic Quality ({quality.rating_band})", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#4F46E5"},
                "steps": [
                    {"range": [0, 45], "color": "rgba(220, 38, 38, 0.18)"},
                    {"range": [45, 65], "color": "rgba(234, 88, 12, 0.18)"},
                    {"range": [65, 82], "color": "rgba(11, 132, 229, 0.18)"},
                    {"range": [82, 100], "color": "rgba(22, 163, 74, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#0F9D8A", "width": 3},
                    "thickness": 0.75,
                    "value": 82,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=35, r=35, t=50, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_criteria_bar_figure(quality: ResumeQualityReport) -> go.Figure:
    """Create a horizontal Plotly bar chart showing percentage attainment per rubric criterion."""
    labels = [c.label for c in quality.criteria][::-1]
    pcts = [c.percentage for c in quality.criteria][::-1]
    texts = [f"{c.score}/{c.max_score} ({c.percentage}%)" for c in quality.criteria][::-1]

    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=labels,
            orientation="h",
            text=texts,
            textposition="auto",
            marker_color="#4F46E5",
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Transparent rubric attainment (%)",
        xaxis=dict(range=[0, 105], title="Score %"),
        yaxis=dict(title=None),
        height=270,
        margin=dict(l=10, r=20, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_skill_category_figure(skills_res: SkillExtractionResult) -> go.Figure:
    """Create a horizontal Plotly bar chart of extracted skill counts by category."""
    items = sorted(skills_res.by_category.items(), key=lambda kv: len(kv[1]))
    cats = [k for k, _ in items]
    counts = [len(v) for _, v in items]
    hover = [", ".join(v) for _, v in items]

    fig = go.Figure(
        go.Bar(
            x=counts,
            y=cats,
            orientation="h",
            text=counts,
            textposition="outside",
            customdata=hover,
            marker_color="#0F9D8A",
            hovertemplate="<b>%{y}</b><br>Count: %{x}<br>Skills: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Extracted skills by category",
        xaxis=dict(title="Detected skills", dtick=1),
        yaxis=dict(title=None),
        height=max(260, 48 + 34 * len(cats)),
        margin=dict(l=10, r=30, t=45, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_job_recommendations_figure(recs: list[JobRecommendation]) -> go.Figure:
    """Create a grouped horizontal Plotly chart comparing TF-IDF, Skill Match, and Composite scores."""
    ordered = list(reversed(recs))
    titles = [f"{r.job_title} ({r.experience_level})" for r in ordered]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Composite Match %",
            y=titles,
            x=[r.composite_match_pct for r in ordered],
            orientation="h",
            marker_color="#4F46E5",
        )
    )
    fig.add_trace(
        go.Bar(
            name="TF-IDF Similarity %",
            y=titles,
            x=[r.tfidf_similarity_pct for r in ordered],
            orientation="h",
            marker_color="#0B84E5",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Required Skill Match %",
            y=titles,
            x=[r.skill_match_pct for r in ordered],
            orientation="h",
            marker_color="#0F9D8A",
        )
    )
    fig.update_layout(
        title=dict(text="Top synthetic job matches: composite vs TF-IDF vs skill coverage", y=0.96),
        barmode="group",
        xaxis=dict(range=[0, 105], title="Match (%)"),
        yaxis=dict(title=None),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=max(340, 80 + 48 * len(ordered)),
        margin=dict(l=10, r=20, t=82, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_skill_gap_figure(skill_gaps: SkillGapSummary) -> go.Figure:
    """Create a Plotly bar chart visualizing priority missing skills."""
    top = list(reversed(skill_gaps.top_gaps[:12]))
    skills = [f"{g.skill} [{g.priority}]" for g in top]
    pcts = [g.demand_pct for g in top]
    colors = [
        "#DC2626" if g.priority == "High" else ("#EA580C" if g.priority == "Medium" else "#0B84E5")
        for g in top
    ]

    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=skills,
            orientation="h",
            text=[f"{g.demand_count}/{skill_gaps.total_jobs_analyzed} roles ({g.demand_pct}%)" for g in top],
            textposition="auto",
            marker_color=colors,
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Most requested missing skills ({skill_gaps.target_scope})",
        xaxis=dict(range=[0, 110], title="Share of analyzed roles requesting skill (%)"),
        yaxis=dict(title=None),
        height=max(280, 60 + 34 * len(top)),
        margin=dict(l=10, r=25, t=45, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_domain_readiness_figure(skill_gaps: SkillGapSummary) -> go.Figure:
    """Create a Plotly bar chart comparing readiness across all 10 technology domains."""
    rows = list(reversed(skill_gaps.domain_readiness))
    domains = [str(r["domain"]) for r in rows]
    avg_comp = [float(r["avg_composite_pct"]) for r in rows]
    best_roles = [str(r["best_role"]) for r in rows]

    fig = go.Figure(
        go.Bar(
            x=avg_comp,
            y=domains,
            orientation="h",
            text=[f"{val}%" for val in avg_comp],
            textposition="auto",
            customdata=best_roles,
            marker_color="#7C3AED",
            hovertemplate="<b>%{y}</b><br>Top-5 Avg Match: %{x}%<br>Best fit role: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Domain readiness across 10 career tracks (top-5 role average)",
        xaxis=dict(range=[0, 105], title="Average Composite Match (%)"),
        yaxis=dict(title=None),
        height=390,
        margin=dict(l=10, r=25, t=45, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_jd_overlap_figure(jd_match: JobDescriptionMatchResult) -> go.Figure:
    """Create a Plotly donut chart of matched vs missing skills for a pasted JD."""
    matched_n = len(jd_match.matched_skills)
    missing_n = len(jd_match.missing_skills)
    fig = go.Figure(
        go.Pie(
            labels=["Matched skills", "Missing skills"],
            values=[matched_n, missing_n] if (matched_n + missing_n) > 0 else [1, 0],
            hole=0.58,
            marker=dict(colors=["#16A34A", "#EA580C"]),
            textinfo="label+value",
        )
    )
    fig.update_layout(
        title="Target JD skill coverage",
        height=260,
        margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
    )
    return fig
