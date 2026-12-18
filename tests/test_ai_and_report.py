"""Unit tests for PII minimization, Gemini consent/fallback, and PDF/Markdown reports."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from ai_analyzer import generate_career_guidance, generate_offline_guidance, minimize_pii
from config import GEMINI_FALLBACK_MODELS, get_gemini_candidate_models, get_gemini_model
from job_matcher import analyze_skill_gaps, load_jobs_dataset, match_resume_to_jd, recommend_jobs
from report_generator import generate_markdown_report, generate_pdf_report
from resume_parser import build_parsed_resume_from_text
from resume_scorer import assess_resume_quality
from skill_extractor import extract_skills


def _build_fixture_bundle():
    resume_text = (
        "Jordan Taylor\njordan.taylor@example.com | +1 555 222 9988 | https://github.com/jtaylor\n"
        "Summary\nPython developer with SQL, FastAPI, Docker, and automated testing experience.\n"
        "Experience\n- Built REST APIs with FastAPI and PostgreSQL, reducing latency by 25%.\n"
        "- Wrote 60+ pytest unit tests and CI/CD checks.\n"
        "Education\nBachelor of Science in Computer Science\n"
        "Skills\nPython, SQL, PostgreSQL, FastAPI, Docker, Git, Automated Testing, REST APIs, CI/CD\n"
    )
    parsed = build_parsed_resume_from_text(resume_text, filename="jordan.txt")
    skills_res = extract_skills(parsed.text)
    quality = assess_resume_quality(parsed, skills_res)
    df = load_jobs_dataset()
    recs = recommend_jobs(parsed.text, skills_res.skills, df, top_n=10)
    gaps = analyze_skill_gaps(recs, all_domain_recommendations=recs)
    jd_match = match_resume_to_jd(parsed.text, skills_res.skills, "Seeking Python, FastAPI, AWS, Kubernetes developer.")
    return parsed, skills_res, quality, recs, gaps, jd_match


def test_pii_redaction_strips_identifiers() -> None:
    raw = (
        "Alice Johnson\nalice@company.com | 555-987-6543 | https://linkedin.com/in/alicej\n"
        "123 Main Street, 94105\nPython and SQL developer."
    )
    redacted = minimize_pii(raw)
    assert "alice@company.com" not in redacted.redacted_text
    assert "555-987-6543" not in redacted.redacted_text
    assert "linkedin.com" not in redacted.redacted_text
    assert "Alice Johnson" not in redacted.redacted_text
    assert redacted.redactions_applied["emails"] == 1
    assert redacted.redactions_applied["phones"] == 1
    assert redacted.redactions_applied["urls"] == 1


def test_consent_and_missing_key_enforce_offline_fallback(monkeypatch) -> None:
    parsed, skills_res, quality, recs, gaps, jd_match = _build_fixture_bundle()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")

    no_consent = generate_career_guidance(
        parsed, skills_res, quality, recs, gaps, jd_match, user_consent=False, use_gemini=True
    )
    assert no_consent.source == "offline"
    assert "consent" in no_consent.status_note.lower()

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    no_key = generate_career_guidance(
        parsed, skills_res, quality, recs, gaps, jd_match, user_consent=True, use_gemini=True
    )
    assert no_key.source == "offline"
    assert len(no_key.learning_roadmap) == 3


def test_gemini_success_and_error_fallback(monkeypatch) -> None:
    parsed, skills_res, quality, recs, gaps, jd_match = _build_fixture_bundle()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-value")

    valid_payload = {
        "executive_summary": "Solid Python backend foundation aligned with mid-level API engineering.",
        "resume_improvements": ["Add throughput metrics to API project.", "Highlight AWS fundamentals when learned."],
        "bullet_rewrite_guidance": ["Lead with measurable performance outcomes."],
        "learning_roadmap": [
            {
                "phase": "Phase 1: Cloud Foundations (Weeks 1-2)",
                "focus_skills": ["AWS"],
                "actions": ["Deploy FastAPI container to AWS."],
                "milestone_project": "Cloud-hosted FastAPI service",
            }
        ],
    }

    class FakeModelsOK:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text=json.dumps(valid_payload))

    class FakeClientOK:
        def __init__(self, **kwargs):
            self.models = FakeModelsOK()

    fake_types = SimpleNamespace(
        HttpOptions=lambda **kw: kw,
        GenerateContentConfig=lambda **kw: kw,
    )
    fake_google = SimpleNamespace(genai=SimpleNamespace(Client=FakeClientOK, types=fake_types))
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_google.genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    ai_res = generate_career_guidance(
        parsed, skills_res, quality, recs, gaps, jd_match, user_consent=True, use_gemini=True
    )
    assert ai_res.source == "gemini"
    assert "Solid Python backend" in ai_res.executive_summary

    class FakeModelsErr:
        def generate_content(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")

    class FakeClientErr:
        def __init__(self, **kwargs):
            self.models = FakeModelsErr()

    fake_google.genai.Client = FakeClientErr
    err_res = generate_career_guidance(
        parsed, skills_res, quality, recs, gaps, jd_match, user_consent=True, use_gemini=True
    )
    assert err_res.source == "offline"
    assert "fallback" in err_res.status_note.lower()


def test_pdf_and_markdown_report_generation() -> None:
    parsed, skills_res, quality, recs, gaps, jd_match = _build_fixture_bundle()
    guidance = generate_career_guidance(
        parsed, skills_res, quality, recs, gaps, jd_match, user_consent=False, use_gemini=False
    )

    pdf_bytes = generate_pdf_report(parsed, skills_res, quality, recs, gaps, guidance, jd_match)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500

    md = generate_markdown_report(parsed, skills_res, quality, recs, gaps, guidance, jd_match)
    assert "# CareerLens AI Analysis Report" in md
    assert "Target Job Description Match" in md


def test_gemini_model_env_respected_and_individual_errors_diagnosed(monkeypatch) -> None:
    parsed, skills_res, quality, recs, gaps, jd_match = _build_fixture_bundle()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-value")
    monkeypatch.setenv("GEMINI_MODEL", "models/gemini-custom-flash")

    assert get_gemini_model() == "gemini-custom-flash"
    candidates = get_gemini_candidate_models()
    assert candidates[0] == "gemini-custom-flash"
    for fallback_model in GEMINI_FALLBACK_MODELS:
        assert fallback_model in candidates
        assert "gemini-2.0-flash" not in candidates

    attempted_models: list[str] = []

    class FakeModelsPerModelErrors:
        def generate_content(self, **kwargs):
            model = kwargs["model"]
            attempted_models.append(model)
            if model == "gemini-custom-flash":
                raise RuntimeError("404 NOT_FOUND: model no longer available")
            if model == GEMINI_FALLBACK_MODELS[0]:
                raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")
            raise RuntimeError("503 UNAVAILABLE high demand")

    class FakeClientErr:
        def __init__(self, **kwargs):
            self.models = FakeModelsPerModelErrors()

    fake_types = SimpleNamespace(
        HttpOptions=lambda **kw: kw,
        GenerateContentConfig=lambda **kw: kw,
    )
    fake_google = SimpleNamespace(genai=SimpleNamespace(Client=FakeClientErr, types=fake_types))
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_google.genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    err_res = generate_career_guidance(
        parsed, skills_res, quality, recs, gaps, jd_match, user_consent=True, use_gemini=True
    )
    assert err_res.source == "offline"
    assert attempted_models[0] == "gemini-custom-flash"
    assert len(err_res.model_errors) == len(candidates)
    assert any("gemini-custom-flash: 404" in e for e in err_res.model_errors)
    assert any("429 rate limit" in e for e in err_res.model_errors)
    assert "gemini-custom-flash" in err_res.status_note
    assert "429" in err_res.status_note
    assert "503" in err_res.status_note


def test_offline_roadmap_prioritizes_jd_and_target_role_without_repetition() -> None:
    from ui_helpers import SAMPLE_JD_TEXT, SAMPLE_RESUME_TEXT

    parsed = build_parsed_resume_from_text(SAMPLE_RESUME_TEXT, filename="sample.txt")
    skills_res = extract_skills(parsed.text)
    quality = assess_resume_quality(parsed, skills_res)
    df = load_jobs_dataset()
    all_recs = recommend_jobs(parsed.text, skills_res.skills, df, top_n=len(df))
    gaps = analyze_skill_gaps(all_recs[:10], all_domain_recommendations=all_recs)
    jd_match = match_resume_to_jd(parsed.text, skills_res.skills, SAMPLE_JD_TEXT)

    guidance = generate_offline_guidance(
        parsed=parsed,
        skills_res=skills_res,
        quality=quality,
        recommendations=all_recs,
        skill_gaps=gaps,
        jd_match=jd_match,
        target_role="Junior Data Scientist",
    )
    p1_skills = set(guidance.learning_roadmap[0].focus_skills)
    p2_skills = set(guidance.learning_roadmap[1].focus_skills)
    combined = p1_skills | p2_skills

    assert set(jd_match.missing_skills).issubset(combined)
    assert p1_skills.isdisjoint(p2_skills)
    assert "PyTorch" not in combined
    assert "Redis" not in combined

    role_only = generate_offline_guidance(
        parsed=parsed,
        skills_res=skills_res,
        quality=quality,
        recommendations=all_recs,
        skill_gaps=gaps,
        jd_match=None,
        target_role="Data Scientist - Tabular Modeling",
    )
    role_p1_p2 = set(role_only.learning_roadmap[0].focus_skills) | set(
        role_only.learning_roadmap[1].focus_skills
    )
    assert {"Feature Engineering", "XGBoost"}.issubset(role_p1_p2)
