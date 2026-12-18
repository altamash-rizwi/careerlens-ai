"""Unit tests for transparent heuristic resume quality scoring."""

from __future__ import annotations

from config import SCORING_WEIGHTS
from resume_parser import build_parsed_resume_from_text
from resume_scorer import assess_resume_quality
from skill_extractor import extract_skills


def test_strong_resume_scores_higher_than_minimal_resume() -> None:
    strong_text = """Alex Morgan
alex@example.com | +1-555-234-5678 | https://github.com/alexm

Summary
Software engineer focused on Python, FastAPI, Docker, SQL, and automated testing.

Experience
- Built 5 REST APIs with FastAPI and PostgreSQL, reducing latency by 40%.
- Deployed Docker containers via CI/CD, achieving 92% pytest coverage across 150+ tests.
- Mentored 12 junior students on Python, Pandas, and Git workflows.

Projects
- Designed an ML classifier using scikit-learn and TF-IDF across 8,000+ records.

Education
B.S. in Computer Science

Skills
Python, FastAPI, SQL, PostgreSQL, Docker, CI/CD, Git, Automated Testing, Pandas, scikit-learn, Linux
""" + (" Additional detailed project engineering impact description." * 28)

    weak_text = (
        "My background includes helping with office work and learning computers at college "
        "during the last two semesters and doing assignments."
    )

    strong_parsed = build_parsed_resume_from_text(strong_text, filename="strong.txt")
    weak_parsed = build_parsed_resume_from_text(weak_text, filename="weak.txt")

    strong_report = assess_resume_quality(strong_parsed, extract_skills(strong_text))
    weak_report = assess_resume_quality(weak_parsed, extract_skills(weak_text))

    assert sum(SCORING_WEIGHTS.values()) == 100
    assert strong_report.max_score == 100
    assert strong_report.total_score > weak_report.total_score + 30
    assert "not an official employer ATS score" in strong_report.score_disclaimer
    assert len(strong_report.criteria) == 5
