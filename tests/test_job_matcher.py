"""Unit tests for TF-IDF job matching, synthetic dataset recommendations, and skill gaps."""

from __future__ import annotations

import pytest

from config import JOB_DOMAINS
from job_matcher import (
    analyze_skill_gaps,
    load_jobs_dataset,
    match_resume_to_jd,
    recommend_jobs,
)
from skill_extractor import extract_skills


def test_synthetic_dataset_completeness_and_labeling() -> None:
    df = load_jobs_dataset()
    assert len(df) >= 100
    assert set(JOB_DOMAINS).issubset(set(df["domain"].unique()))
    assert (df["is_synthetic"].astype(str) == "True").all()


def test_match_resume_to_jd() -> None:
    resume = "Built Python FastAPI microservices, SQL queries, Pandas pipelines, and Docker containers."
    jd = "Looking for a Python engineer skilled in FastAPI, SQL, Docker, Kubernetes, and AWS."
    resume_skills = extract_skills(resume).skills

    result = match_resume_to_jd(resume, resume_skills, jd)
    assert 0.0 <= result.tfidf_similarity_pct <= 100.0
    assert set(["Python", "FastAPI", "SQL", "Docker"]).issubset(set(result.matched_skills))
    assert set(["Kubernetes", "AWS"]).issubset(set(result.missing_skills))

    with pytest.raises(ValueError):
        match_resume_to_jd(resume, resume_skills, "   ")


def test_recommend_jobs_and_skill_gaps() -> None:
    df = load_jobs_dataset()
    resume = (
        "Data Science candidate experienced in Python, Pandas, NumPy, SQL, scikit-learn, "
        "Statistics, and Data Visualization with Git."
    )
    skills = extract_skills(resume).skills

    recs = recommend_jobs(resume, skills, df, domains=["Data Science"], top_n=5)
    assert len(recs) == 5
    assert all(r.domain == "Data Science" for r in recs)
    assert recs[0].composite_match_pct >= recs[-1].composite_match_pct

    all_recs = recommend_jobs(resume, skills, df, top_n=len(df))
    gaps = analyze_skill_gaps(recs, all_domain_recommendations=all_recs)
    assert gaps.total_jobs_analyzed == 5
    assert len(gaps.domain_readiness) == len(JOB_DOMAINS)
