"""Unit tests for skill taxonomy extraction."""

from __future__ import annotations

from skill_extractor import extract_skills


def test_extracts_canonical_and_alias_skills() -> None:
    sample = (
        "Proficient in Python3, SQL, sklearn, k8s, github actions, ReactJS, "
        "C++, C#, and PostgreSQL with RESTful APIs."
    )
    res = extract_skills(sample)
    expected = {
        "Python",
        "SQL",
        "scikit-learn",
        "Kubernetes",
        "CI/CD",
        "React",
        "C++",
        "C#",
        "PostgreSQL",
        "REST APIs",
    }
    assert expected.issubset(set(res.skills))
    assert "Programming Languages" in res.by_category


def test_avoids_false_positives_on_common_english_words() -> None:
    text = "I want to go to the store and build something new with javaScript and python."
    res = extract_skills(text)
    assert "Go" not in res.skills
    assert "JavaScript" in res.skills
    assert "Python" in res.skills


def test_handles_empty_text() -> None:
    res = extract_skills("   ")
    assert res.skills == []
    assert res.by_category == {}
