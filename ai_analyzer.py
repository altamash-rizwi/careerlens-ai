"""Gemini AI career advisor with PII minimization, consent gating, and offline fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from config import (
    GEMINI_MAX_RESUME_CHARS,
    GEMINI_TIMEOUT_SECONDS,
    get_gemini_api_key,
    get_gemini_candidate_models,
)
from job_matcher import JobDescriptionMatchResult, JobRecommendation, SkillGapSummary
from resume_parser import ParsedResume
from resume_scorer import ResumeQualityReport
from skill_extractor import SkillExtractionResult, get_skill_metadata_map

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\b\d{10}\b)")
_URL_RE = re.compile(r"(?i)https?://\S+|(?:www\.|linkedin\.com/in/|github\.com/)\S+")
_HEADER_NAME_RE = re.compile(r"^[A-Z][a-z]+(?:\s+[A-Z][a-zA-Z.'-]+){1,3}$")
_LOCATION_LINE_RE = re.compile(
    r"(?i)\b(?:street|st\.|avenue|ave\.|road|rd\.|blvd|apt|suite|zip|pin\s*code)\b.*\d{3,6}"
)


@dataclass(frozen=True)
class PIIRedactionResult:
    """Result of stripping personal identifiers before external API transmission."""

    redacted_text: str
    redactions_applied: dict[str, int]
    was_truncated: bool


@dataclass(frozen=True)
class RoadmapPhase:
    """Single stage of a personalized learning roadmap."""

    phase: str
    focus_skills: list[str]
    actions: list[str]
    milestone_project: str


@dataclass(frozen=True)
class CareerGuidanceResult:
    """Unified output for either Gemini AI or deterministic offline analysis."""

    source: str  # "gemini" or "offline"
    model_used: str
    status_note: str
    executive_summary: str
    resume_improvements: list[str] = field(default_factory=list)
    bullet_rewrite_guidance: list[str] = field(default_factory=list)
    learning_roadmap: list[RoadmapPhase] = field(default_factory=list)
    pii_redactions: dict[str, int] = field(default_factory=dict)
    model_errors: list[str] = field(default_factory=list)


def minimize_pii(text: str, max_chars: int = GEMINI_MAX_RESUME_CHARS) -> PIIRedactionResult:
    """Redact emails, phone numbers, URLs, addresses, and candidate header names."""
    redactions: dict[str, int] = {
        "emails": 0,
        "phones": 0,
        "urls": 0,
        "header_or_address": 0,
    }

    lines = text.splitlines()
    if lines:
        first_line = lines[0].strip()
        if _HEADER_NAME_RE.match(first_line):
            lines[0] = "[CANDIDATE_NAME_REDACTED]"
            redactions["header_or_address"] += 1

    processed_lines: list[str] = []
    for ln in lines:
        if _LOCATION_LINE_RE.search(ln):
            processed_lines.append("[ADDRESS_REDACTED]")
            redactions["header_or_address"] += 1
        else:
            processed_lines.append(ln)

    cleaned = "\n".join(processed_lines)
    cleaned, email_n = _EMAIL_RE.subn("[EMAIL_REDACTED]", cleaned)
    cleaned, url_n = _URL_RE.subn("[URL_REDACTED]", cleaned)
    cleaned, phone_n = _PHONE_RE.subn("[PHONE_REDACTED]", cleaned)

    redactions["emails"] = email_n
    redactions["urls"] = url_n
    redactions["phones"] = phone_n

    was_truncated = len(cleaned) > max_chars
    if was_truncated:
        cleaned = cleaned[:max_chars].rstrip() + "\n...[TRUNCATED_FOR_PRIVACY]"

    return PIIRedactionResult(
        redacted_text=cleaned,
        redactions_applied=redactions,
        was_truncated=was_truncated,
    )


_DIFFICULTY_RANK: dict[str, int] = {
    "Core": 0,
    "Foundational": 0,
    "Intermediate": 1,
    "Advanced": 2,
}


def _find_target_recommendations(
    recommendations: list[JobRecommendation],
    target_role: str | None,
) -> list[JobRecommendation]:
    """Find synthetic job recommendations matching the user-selected target role."""
    query = (target_role or "").strip().lower()
    if not query or not recommendations:
        return []

    exact = [r for r in recommendations if r.job_title.strip().lower() == query]
    if exact:
        return exact

    substring = [
        r
        for r in recommendations
        if query in r.job_title.lower() or r.job_title.lower() in query
    ]
    if substring:
        return sorted(substring, key=lambda r: r.composite_match_pct, reverse=True)[:5]

    query_tokens = {tok for tok in re.findall(r"[a-z0-9]+", query) if len(tok) >= 2}
    if not query_tokens:
        return []

    scored: list[tuple[int, float, JobRecommendation]] = []
    for rec in recommendations:
        rec_tokens = set(re.findall(r"[a-z0-9]+", f"{rec.job_title} {rec.domain}".lower()))
        overlap = len(query_tokens & rec_tokens)
        if overlap > 0:
            scored.append((overlap, rec.composite_match_pct, rec))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:5]]


def _prioritize_roadmap_skills(
    resume_skills: list[str],
    recommendations: list[JobRecommendation],
    skill_gaps: SkillGapSummary,
    jd_match: JobDescriptionMatchResult | None,
    target_recs: list[JobRecommendation],
    focus_domain: str,
) -> tuple[list[str], dict[str, str]]:
    """Order missing skills respecting pasted JD gaps, selected target role, and domain."""
    metadata = get_skill_metadata_map()
    resume_set = set(resume_skills)
    tip_by_skill: dict[str, str] = {
        gap.skill: gap.learning_tip for gap in skill_gaps.top_gaps if gap.learning_tip
    }
    for skill_name, entry in metadata.items():
        if entry.learning_tip:
            tip_by_skill.setdefault(skill_name, entry.learning_tip)

    def _difficulty_of(skill: str) -> int:
        entry = metadata.get(skill)
        if entry:
            return _DIFFICULTY_RANK.get(entry.difficulty, 1)
        return 1

    target_missing_set: set[str] = {
        s for rec in target_recs for s in rec.missing_skills if s not in resume_set
    }

    ordered: list[str] = []
    seen: set[str] = set()

    def _add(skill: str) -> None:
        if skill and skill not in resume_set and skill not in seen:
            seen.add(skill)
            ordered.append(skill)

    # 1. Explicit pasted Job Description missing skills take highest priority.
    if jd_match and jd_match.missing_skills:
        jd_ranked = sorted(
            enumerate(jd_match.missing_skills),
            key=lambda item: (
                0 if item[1] in target_missing_set else 1,
                _difficulty_of(item[1]),
                item[0],
            ),
        )
        for _, skill in jd_ranked:
            _add(skill)

    # 2. Missing skills from synthetic profiles matching the selected target role.
    if target_recs:
        role_counts: dict[str, int] = {}
        for rec in target_recs:
            for skill in rec.missing_skills:
                if skill not in resume_set:
                    role_counts[skill] = role_counts.get(skill, 0) + 1
        for skill, _ in sorted(
            role_counts.items(),
            key=lambda kv: (-kv[1], _difficulty_of(kv[0]), kv[0]),
        ):
            _add(skill)

        # Supplement from other roles in the same domain before pulling unrelated domains.
        domain_counts: dict[str, int] = {}
        for rec in recommendations:
            if rec.domain == focus_domain:
                for skill in rec.missing_skills:
                    if skill not in resume_set:
                        domain_counts[skill] = domain_counts.get(skill, 0) + 1
        for skill, _ in sorted(
            domain_counts.items(),
            key=lambda kv: (-kv[1], _difficulty_of(kv[0]), kv[0]),
        ):
            _add(skill)

    # 3. Fallback to general catalog gaps only if JD + target role didn't already fill roadmap slots.
    for gap in skill_gaps.top_gaps:
        _add(gap.skill)

    return ordered, tip_by_skill


def generate_offline_guidance(
    parsed: ParsedResume,
    skills_res: SkillExtractionResult,
    quality: ResumeQualityReport,
    recommendations: list[JobRecommendation],
    skill_gaps: SkillGapSummary,
    jd_match: JobDescriptionMatchResult | None = None,
    target_role: str | None = None,
    status_note: str = "Deterministic offline analysis generated locally without external API calls.",
    pii_redactions: dict[str, int] | None = None,
    model_errors: list[str] | None = None,
) -> CareerGuidanceResult:
    """Build deterministic, evidence-backed guidance and a 3-phase learning roadmap."""
    top_rec = max(recommendations, key=lambda r: r.composite_match_pct) if recommendations else None
    target_recs = _find_target_recommendations(recommendations, target_role)
    clean_target = (target_role or "").strip()
    focus_role = clean_target or (top_rec.job_title if top_rec else "your target technology role")
    focus_domain = (
        target_recs[0].domain
        if target_recs
        else (top_rec.domain if top_rec else "Software & Data Technology")
    )

    summary_parts = [
        f"Your resume scored {quality.total_score}/{quality.max_score} ({quality.rating_band}) "
        f"on our transparent heuristic rubric across {parsed.word_count} words and {len(skills_res.skills)} detected skills."
    ]
    if top_rec:
        summary_parts.append(
            f"The closest synthetic profile in our catalog is {top_rec.job_title} ({top_rec.domain}) "
            f"at {top_rec.composite_match_pct}% composite match ({top_rec.skill_match_pct}% required-skill coverage)."
        )
    if target_recs and clean_target and (not top_rec or target_recs[0].job_title != top_rec.job_title):
        tr = target_recs[0]
        summary_parts.append(
            f"Target role focus ({tr.job_title}, {tr.domain}) has {tr.skill_match_pct}% required-skill coverage"
            + (f" with missing skills: {', '.join(tr.missing_skills)}." if tr.missing_skills else ".")
        )
    if jd_match:
        summary_parts.append(
            f"Against your pasted job description, TF-IDF cosine similarity is {jd_match.tfidf_similarity_pct}% "
            f"with {len(jd_match.matched_skills)} matched and {len(jd_match.missing_skills)} missing skills."
        )

    improvements = list(quality.improvement_checklist)
    if jd_match and jd_match.missing_skills:
        improvements.append(
            f"Target job description alignment: close gaps in {', '.join(jd_match.missing_skills[:5])} "
            "only where you have genuine coursework, projects, or experience."
        )
    if target_recs and target_recs[0].missing_skills:
        role_missing = [
            s for s in target_recs[0].missing_skills if not jd_match or s not in set(jd_match.missing_skills)
        ]
        if role_missing:
            improvements.append(
                f"Target role ({target_recs[0].job_title}) alignment: prioritize hands-on practice in "
                f"{', '.join(role_missing[:4])}."
            )
    if not improvements:
        improvements.append(
            "Your resume covers all core structural checks. Tailor top summary and project bullets to mirror target role terminology."
        )

    bullet_guidance = [
        "Use the Action + Context + Measurable Outcome pattern (e.g., 'Built [tool/feature] using [skill], reducing [metric] by [X]%').",
        "Keep bullet points concise (1-2 lines each) and place your strongest technical projects near the top.",
        "Only list skills you can explain in an interview; demonstrate newly learned skills through small, verifiable GitHub projects.",
    ]
    if quality.quantified_metrics_found < 3:
        bullet_guidance.insert(
            0,
            f"Only {quality.quantified_metrics_found} quantified metric(s) were detected. Review your Experience and Projects "
            "for real counts, latency/time savings, dataset sizes, or test coverage percentages you actually achieved.",
        )

    prioritized_skills, tip_by_skill = _prioritize_roadmap_skills(
        resume_skills=skills_res.skills,
        recommendations=recommendations,
        skill_gaps=skill_gaps,
        jd_match=jd_match,
        target_recs=target_recs,
        focus_domain=focus_domain,
    )

    if len(prioritized_skills) >= 5:
        phase1_skills = prioritized_skills[:2]
        phase2_skills = prioritized_skills[2:5]
    elif len(prioritized_skills) == 4:
        phase1_skills = prioritized_skills[:2]
        phase2_skills = prioritized_skills[2:4]
    elif len(prioritized_skills) == 3:
        phase1_skills = prioritized_skills[:2]
        phase2_skills = prioritized_skills[2:3]
    elif len(prioritized_skills) == 2:
        phase1_skills = prioritized_skills[:1]
        phase2_skills = prioritized_skills[1:2]
    elif len(prioritized_skills) == 1:
        phase1_skills = prioritized_skills[:1]
        phase2_skills = []
    else:
        phase1_skills = []
        phase2_skills = []

    phase3_skills = list(dict.fromkeys(phase1_skills[:2] + phase2_skills[:2]))

    def _tip_for(skill: str) -> str:
        return tip_by_skill.get(skill) or f"Build a focused hands-on project applying {skill}."

    phase1_actions = [
        f"{skill}: {_tip_for(skill)}" for skill in phase1_skills
    ] or [f"Strengthen core fundamentals aligned with {focus_role} and verify them with clean unit tests."]

    phase2_actions = [
        f"{skill}: {_tip_for(skill)}" for skill in phase2_skills
    ] or [
        f"Integrate your core {focus_domain} workflow into an end-to-end reproducible project with automated tests and documentation."
    ]

    phase1_milestone = (
        f"Build a focused mini-project practicing {', '.join(phase1_skills)} with a clear README and unit tests."
        if phase1_skills
        else f"Complete a scoped technical exercise targeting {focus_role} with reproducible tests."
    )
    phase2_milestone = (
        f"Combine {', '.join(phase2_skills[:2])} into an end-to-end portfolio app aligned with {focus_role}."
        if phase2_skills
        else f"Extend your Phase 1 work into an end-to-end portfolio deliverable for {focus_role}."
    )

    roadmap = [
        RoadmapPhase(
            phase="Phase 1: Immediate Core Gaps (Weeks 1-2)",
            focus_skills=phase1_skills,
            actions=phase1_actions,
            milestone_project=phase1_milestone,
        ),
        RoadmapPhase(
            phase="Phase 2: Applied Integration (Weeks 3-6)",
            focus_skills=phase2_skills,
            actions=phase2_actions,
            milestone_project=phase2_milestone,
        ),
        RoadmapPhase(
            phase="Phase 3: Role Readiness & Portfolio Polish (Weeks 7-10)",
            focus_skills=phase3_skills,
            actions=[
                f"Tailor resume bullets to highlight verified outcomes relevant to {focus_role}.",
                "Document architecture diagrams, setup commands, and reproducible test results on GitHub.",
                "Practice explaining trade-offs, edge cases, and metrics from your projects.",
            ],
            milestone_project=f"Publish a capstone repository & updated resume targeted at {focus_role}.",
        ),
    ]

    return CareerGuidanceResult(
        source="offline",
        model_used="Deterministic Offline Engine",
        status_note=status_note,
        executive_summary=" ".join(summary_parts),
        resume_improvements=improvements[:7],
        bullet_rewrite_guidance=bullet_guidance,
        learning_roadmap=roadmap,
        pii_redactions=dict(pii_redactions or {}),
        model_errors=list(model_errors or []),
    )


def _build_gemini_prompt(
    redacted_resume: str,
    skills_res: SkillExtractionResult,
    quality: ResumeQualityReport,
    recommendations: list[JobRecommendation],
    skill_gaps: SkillGapSummary,
    jd_match: JobDescriptionMatchResult | None,
    target_role: str | None,
) -> str:
    target_recs = _find_target_recommendations(recommendations, target_role)
    ordered_recs: list[JobRecommendation] = []
    seen_ids: set[str] = set()
    for rec in [*target_recs, *recommendations]:
        if rec.job_id not in seen_ids:
            seen_ids.add(rec.job_id)
            ordered_recs.append(rec)
    top_roles_summary = [
        {
            "title": r.job_title,
            "domain": r.domain,
            "level": r.experience_level,
            "composite_match_pct": r.composite_match_pct,
            "missing_skills": r.missing_skills,
        }
        for r in ordered_recs[:5]
    ]
    top_gaps = [
        {"skill": g.skill, "priority": g.priority, "category": g.category}
        for g in skill_gaps.top_gaps[:8]
    ]
    rubric_summary = [
        {"criterion": c.label, "score": c.score, "max": c.max_score, "rationale": c.rationale}
        for c in quality.criteria
    ]

    context = {
        "target_role": target_role or (recommendations[0].job_title if recommendations else "General Tech Role"),
        "detected_skills": skills_res.skills,
        "heuristic_quality_score": quality.total_score,
        "rubric_breakdown": rubric_summary,
        "top_matched_synthetic_roles": top_roles_summary,
        "priority_skill_gaps": top_gaps,
        "pasted_jd_match": (
            {
                "tfidf_similarity_pct": jd_match.tfidf_similarity_pct,
                "skill_match_pct": jd_match.skill_match_pct,
                "missing_skills": jd_match.missing_skills,
            }
            if jd_match
            else None
        ),
    }

    return (
        "You are CareerLens AI, a rigorous and honest career coach.\n"
        "STRICT RULES:\n"
        "1. NEVER invent or fabricate candidate experience, degrees, employers, metrics, or skills not present in the resume.\n"
        "2. Base every suggestion strictly on the PII-redacted resume text and structured analytics below.\n"
        "3. Return ONLY valid JSON matching the exact schema:\n"
        "{\n"
        '  "executive_summary": "2-3 concise sentences",\n'
        '  "resume_improvements": ["4 to 6 concrete, honest improvements"],\n'
        '  "bullet_rewrite_guidance": ["3 to 4 actionable rewrite patterns/tips without fabricating facts"],\n'
        '  "learning_roadmap": [\n'
        "    {\n"
        '      "phase": "Phase 1: ...",\n'
        '      "focus_skills": ["..."],\n'
        '      "actions": ["..."],\n'
        '      "milestone_project": "..."\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"STRUCTURED ANALYTICS:\n{json.dumps(context, indent=2)}\n\n"
        f"PII-REDACTED RESUME TEXT:\n{redacted_resume}\n"
    )


def _summarize_model_error(exc: Exception) -> tuple[str, bool]:
    """Return a concise diagnostic string and whether the error is a fatal auth failure."""
    err_str = " ".join(str(exc).split())
    lower = err_str.lower()

    if "401" in lower or "403" in lower or "api key" in lower or "permission" in lower or "unauthenticated" in lower:
        return "authentication failed (401/403 - check GEMINI_API_KEY)", True
    if "404" in lower or "not_found" in lower or "not found" in lower:
        if "no longer available" in lower:
            return "404 model no longer available", False
        return "404 model not found or unsupported", False
    if "429" in lower or "resource_exhausted" in lower or "quota" in lower or "rate" in lower:
        return "429 rate limit or quota exceeded", False
    if "503" in lower or "unavailable" in lower or "high demand" in lower:
        return "503 model temporarily unavailable", False
    if "504" in lower or "deadline" in lower or "timeout" in lower or "timed out" in lower:
        return "request timed out (deadline exceeded)", False
    if isinstance(exc, (ValueError, json.JSONDecodeError)):
        return f"invalid structured response ({str(exc)[:80]})", False

    detail = err_str[:90] if err_str else type(exc).__name__
    return f"{type(exc).__name__}: {detail}", False


def _parse_gemini_json(
    raw_text: str,
    pii_redactions: dict[str, int],
    model_used: str,
    prior_errors: list[str] | None = None,
) -> CareerGuidanceResult:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    data: dict[str, Any] = json.loads(cleaned)
    roadmap_phases: list[RoadmapPhase] = []
    for item in data.get("learning_roadmap", [])[:4]:
        if isinstance(item, dict):
            roadmap_phases.append(
                RoadmapPhase(
                    phase=str(item.get("phase", "Learning Phase")),
                    focus_skills=[str(s) for s in item.get("focus_skills", [])][:5],
                    actions=[str(a) for a in item.get("actions", [])][:5],
                    milestone_project=str(item.get("milestone_project", "")),
                )
            )

    summary = str(data.get("executive_summary", "")).strip()
    improvements = [str(x).strip() for x in data.get("resume_improvements", []) if str(x).strip()]
    bullets = [str(x).strip() for x in data.get("bullet_rewrite_guidance", []) if str(x).strip()]

    if not summary or not improvements or not roadmap_phases:
        raise ValueError("Gemini response missed required structured fields.")

    status_note = f"Generated live via Gemini ({model_used}) after PII redaction and explicit user consent."
    if prior_errors:
        status_note += f" Fallback used after prior failure(s): {'; '.join(prior_errors)}."

    return CareerGuidanceResult(
        source="gemini",
        model_used=model_used,
        status_note=status_note,
        executive_summary=summary,
        resume_improvements=improvements[:7],
        bullet_rewrite_guidance=bullets[:5],
        learning_roadmap=roadmap_phases,
        pii_redactions=pii_redactions,
        model_errors=list(prior_errors or []),
    )


def generate_career_guidance(
    parsed: ParsedResume,
    skills_res: SkillExtractionResult,
    quality: ResumeQualityReport,
    recommendations: list[JobRecommendation],
    skill_gaps: SkillGapSummary,
    jd_match: JobDescriptionMatchResult | None = None,
    target_role: str | None = None,
    user_consent: bool = False,
    use_gemini: bool = True,
) -> CareerGuidanceResult:
    """Generate career guidance via Gemini (when consented & configured) or offline fallback."""
    redaction = minimize_pii(parsed.text)

    if not use_gemini:
        return generate_offline_guidance(
            parsed=parsed,
            skills_res=skills_res,
            quality=quality,
            recommendations=recommendations,
            skill_gaps=skill_gaps,
            jd_match=jd_match,
            target_role=target_role,
            status_note="Offline mode selected by user. Generated deterministically on your device.",
            pii_redactions=redaction.redactions_applied,
        )

    if not user_consent:
        return generate_offline_guidance(
            parsed=parsed,
            skills_res=skills_res,
            quality=quality,
            recommendations=recommendations,
            skill_gaps=skill_gaps,
            jd_match=jd_match,
            target_role=target_role,
            status_note=(
                "External AI transmission requires explicit consent. Showing deterministic offline analysis instead."
            ),
            pii_redactions=redaction.redactions_applied,
        )

    api_key = get_gemini_api_key()
    if not api_key:
        return generate_offline_guidance(
            parsed=parsed,
            skills_res=skills_res,
            quality=quality,
            recommendations=recommendations,
            skill_gaps=skill_gaps,
            jd_match=jd_match,
            target_role=target_role,
            status_note=(
                "GEMINI_API_KEY is not configured in the environment. Showing deterministic offline fallback."
            ),
            pii_redactions=redaction.redactions_applied,
        )

    prompt = _build_gemini_prompt(
        redacted_resume=redaction.redacted_text,
        skills_res=skills_res,
        quality=quality,
        recommendations=recommendations,
        skill_gaps=skill_gaps,
        jd_match=jd_match,
        target_role=target_role,
    )

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        return generate_offline_guidance(
            parsed=parsed,
            skills_res=skills_res,
            quality=quality,
            recommendations=recommendations,
            skill_gaps=skill_gaps,
            jd_match=jd_match,
            target_role=target_role,
            status_note=f"Google GenAI SDK unavailable ({exc}). Showing deterministic offline fallback.",
            pii_redactions=redaction.redactions_applied,
        )

    attempt_errors: list[str] = []
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_SECONDS * 1000),
    )

    for model_name in get_gemini_candidate_models():
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    response_mime_type="application/json",
                ),
            )
            raw_text = getattr(response, "text", "") or ""
            if not raw_text:
                raise ValueError("Empty response returned by Gemini API.")
            return _parse_gemini_json(
                raw_text,
                redaction.redactions_applied,
                model_name,
                prior_errors=attempt_errors,
            )
        except Exception as exc:
            diag, is_auth_fatal = _summarize_model_error(exc)
            attempt_errors.append(f"{model_name}: {diag}")
            if is_auth_fatal:
                break

    diagnostics = "; ".join(attempt_errors) if attempt_errors else "no candidate models configured"
    return generate_offline_guidance(
        parsed=parsed,
        skills_res=skills_res,
        quality=quality,
        recommendations=recommendations,
        skill_gaps=skill_gaps,
        jd_match=jd_match,
        target_role=target_role,
        status_note=f"Gemini unavailable ({diagnostics}). Showing deterministic offline fallback.",
        pii_redactions=redaction.redactions_applied,
        model_errors=attempt_errors,
    )
