"""TF-IDF + cosine similarity job matching, dataset recommendations, and skill-gap analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import JOBS_CSV_PATH, SKILLS_JSON_PATH
from skill_extractor import extract_skills, get_skill_metadata_map


@dataclass(frozen=True)
class JobDescriptionMatchResult:
    """Result of matching a resume against a user-provided job description."""

    tfidf_similarity_pct: float
    skill_match_pct: float
    composite_match_pct: float
    matched_skills: list[str]
    missing_skills: list[str]
    extra_resume_skills: list[str]
    top_shared_terms: list[str]


@dataclass(frozen=True)
class JobRecommendation:
    """Single recommended synthetic job profile with transparent similarity & skill metrics."""

    job_id: str
    job_title: str
    domain: str
    experience_level: str
    education: str
    job_description: str
    required_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    tfidf_similarity_pct: float
    skill_match_pct: float
    composite_match_pct: float
    dataset_label: str


@dataclass(frozen=True)
class SkillGapItem:
    """Aggregated missing skill prioritized by demand across top matched jobs."""

    skill: str
    category: str
    difficulty: str
    demand_count: int
    demand_pct: float
    priority: str
    learning_tip: str


@dataclass(frozen=True)
class SkillGapSummary:
    """Aggregated skill-gap and domain readiness summary."""

    target_scope: str
    total_jobs_analyzed: int
    top_gaps: list[SkillGapItem] = field(default_factory=list)
    domain_readiness: list[dict[str, float | str]] = field(default_factory=list)


def load_jobs_dataset(csv_path: Path = JOBS_CSV_PATH) -> pd.DataFrame:
    """Load the synthetic job profiles CSV and ensure required columns exist."""
    df = pd.read_csv(csv_path)
    required_cols = {
        "job_id",
        "job_title",
        "domain",
        "experience_level",
        "education",
        "required_skills",
        "job_description",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Jobs dataset is missing required columns: {sorted(missing)}")

    df = df.fillna("")
    df["skills_list"] = df["required_skills"].apply(
        lambda val: [s.strip() for s in str(val).split(";") if s.strip()]
    )
    df["combined_text"] = (
        df["job_title"].astype(str)
        + " "
        + df["domain"].astype(str)
        + " "
        + df["required_skills"].astype(str)
        + " "
        + df["job_description"].astype(str)
    )
    return df


def _compute_skill_overlap(
    resume_skills: list[str],
    required_skills: list[str],
) -> tuple[list[str], list[str], float]:
    resume_set = set(resume_skills)
    req_unique = list(dict.fromkeys(required_skills))
    matched = [s for s in req_unique if s in resume_set]
    missing = [s for s in req_unique if s not in resume_set]
    pct = round((len(matched) / len(req_unique)) * 100.0, 1) if req_unique else 0.0
    return matched, missing, pct


def match_resume_to_jd(
    resume_text: str,
    resume_skills: list[str],
    jd_text: str,
    skills_path: Path = SKILLS_JSON_PATH,
) -> JobDescriptionMatchResult:
    """Compare a resume against a pasted target job description using TF-IDF & skill overlap."""
    clean_jd = (jd_text or "").strip()
    if not clean_jd:
        raise ValueError("Job description text cannot be empty.")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=5000,
    )
    matrix = vectorizer.fit_transform([resume_text, clean_jd])
    sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
    tfidf_pct = round(max(0.0, min(100.0, sim * 100.0)), 1)

    # Identify top shared TF-IDF terms contributing to the similarity
    feature_names = np.array(vectorizer.get_feature_names_out())
    product = matrix[0].multiply(matrix[1]).toarray().ravel()
    top_indices = product.argsort()[::-1]
    shared_terms = [str(feature_names[i]) for i in top_indices if product[i] > 0][:10]

    jd_skills = extract_skills(clean_jd, skills_path=skills_path).skills
    matched, missing, skill_pct = _compute_skill_overlap(resume_skills, jd_skills)
    extra = [s for s in resume_skills if s not in set(jd_skills)]

    if jd_skills:
        composite = round(0.55 * tfidf_pct + 0.45 * skill_pct, 1)
    else:
        composite = tfidf_pct

    return JobDescriptionMatchResult(
        tfidf_similarity_pct=tfidf_pct,
        skill_match_pct=skill_pct,
        composite_match_pct=composite,
        matched_skills=matched,
        missing_skills=missing,
        extra_resume_skills=extra,
        top_shared_terms=shared_terms,
    )


def recommend_jobs(
    resume_text: str,
    resume_skills: list[str],
    jobs_df: pd.DataFrame,
    domains: list[str] | None = None,
    experience_levels: list[str] | None = None,
    top_n: int = 10,
) -> list[JobRecommendation]:
    """Rank synthetic job profiles against the resume using TF-IDF + skill overlap."""
    filtered = jobs_df.copy()
    if domains:
        filtered = filtered[filtered["domain"].isin(domains)]
    if experience_levels:
        filtered = filtered[filtered["experience_level"].isin(experience_levels)]

    if filtered.empty:
        return []

    corpus = filtered["combined_text"].tolist() + [resume_text]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=6000,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    job_vectors = tfidf_matrix[:-1]
    resume_vector = tfidf_matrix[-1:]
    similarities = cosine_similarity(resume_vector, job_vectors).ravel()

    recommendations: list[JobRecommendation] = []
    for idx, (_, row) in enumerate(filtered.iterrows()):
        req_skills: list[str] = list(row["skills_list"])
        matched, missing, skill_pct = _compute_skill_overlap(resume_skills, req_skills)
        tfidf_pct = round(max(0.0, min(100.0, float(similarities[idx]) * 100.0)), 1)
        composite = round(0.60 * tfidf_pct + 0.40 * skill_pct, 1)

        recommendations.append(
            JobRecommendation(
                job_id=str(row["job_id"]),
                job_title=str(row["job_title"]),
                domain=str(row["domain"]),
                experience_level=str(row["experience_level"]),
                education=str(row["education"]),
                job_description=str(row["job_description"]),
                required_skills=req_skills,
                matched_skills=matched,
                missing_skills=missing,
                tfidf_similarity_pct=tfidf_pct,
                skill_match_pct=skill_pct,
                composite_match_pct=composite,
                dataset_label=str(row.get("dataset_label", "Synthetic Career Profile")),
            )
        )

    recommendations.sort(
        key=lambda r: (r.composite_match_pct, r.skill_match_pct, r.tfidf_similarity_pct),
        reverse=True,
    )
    return recommendations[:top_n]


def analyze_skill_gaps(
    recommendations: list[JobRecommendation],
    all_domain_recommendations: list[JobRecommendation] | None = None,
    target_scope: str = "Top Recommended Roles",
    skills_path: Path = SKILLS_JSON_PATH,
) -> SkillGapSummary:
    """Aggregate missing skills across recommended roles and compute domain readiness."""
    if not recommendations:
        return SkillGapSummary(target_scope=target_scope, total_jobs_analyzed=0)

    metadata = get_skill_metadata_map(skills_path)
    missing_counts: dict[str, int] = {}
    for rec in recommendations:
        for skill in rec.missing_skills:
            missing_counts[skill] = missing_counts.get(skill, 0) + 1

    total = len(recommendations)
    gap_items: list[SkillGapItem] = []
    for skill, count in sorted(missing_counts.items(), key=lambda x: (-x[1], x[0])):
        pct = round((count / total) * 100.0, 1)
        if pct >= 50.0 or count >= 3:
            priority = "High"
        elif pct >= 25.0 or count == 2:
            priority = "Medium"
        else:
            priority = "Foundational"

        entry = metadata.get(skill)
        gap_items.append(
            SkillGapItem(
                skill=skill,
                category=entry.category if entry else "General",
                difficulty=entry.difficulty if entry else "Core",
                demand_count=count,
                demand_pct=pct,
                priority=priority,
                learning_tip=(
                    entry.learning_tip
                    if entry and entry.learning_tip
                    else f"Build a focused hands-on project applying {skill}."
                ),
            )
        )

    # Compute average match score by domain across the full catalog if provided
    source_for_domains = all_domain_recommendations or recommendations
    domain_buckets: dict[str, list[JobRecommendation]] = {}
    for rec in source_for_domains:
        domain_buckets.setdefault(rec.domain, []).append(rec)

    domain_readiness: list[dict[str, float | str]] = []
    for domain, recs in domain_buckets.items():
        top_k = sorted(recs, key=lambda r: r.composite_match_pct, reverse=True)[:5]
        avg_match = round(sum(r.composite_match_pct for r in top_k) / len(top_k), 1)
        avg_skill = round(sum(r.skill_match_pct for r in top_k) / len(top_k), 1)
        domain_readiness.append(
            {
                "domain": domain,
                "avg_composite_pct": avg_match,
                "avg_skill_match_pct": avg_skill,
                "best_role": top_k[0].job_title,
            }
        )
    domain_readiness.sort(key=lambda d: float(d["avg_composite_pct"]), reverse=True)

    return SkillGapSummary(
        target_scope=target_scope,
        total_jobs_analyzed=total,
        top_gaps=gap_items,
        domain_readiness=domain_readiness,
    )
