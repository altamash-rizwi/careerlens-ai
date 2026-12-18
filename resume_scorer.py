"""Transparent heuristic resume quality assessment (explicitly non-ATS)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from config import SCORING_WEIGHTS
from resume_parser import ParsedResume
from skill_extractor import SkillExtractionResult

_QUANTIFIED_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\$\s?\d+(?:,\d{3})*(?:\.\d+)?[kKmMbB]?|"
    r"\b\d+(?:\.\d+)?x\b|\b\d+\+\s*(?:users|clients|projects|requests|records|models|endpoints|tickets|hours|days|months|years))",
    re.IGNORECASE,
)

_ACTION_VERBS: frozenset[str] = frozenset(
    {
        "achieved",
        "architected",
        "automated",
        "built",
        "collaborated",
        "created",
        "decreased",
        "delivered",
        "deployed",
        "designed",
        "developed",
        "engineered",
        "evaluated",
        "executed",
        "implemented",
        "improved",
        "increased",
        "integrated",
        "launched",
        "led",
        "managed",
        "mentored",
        "migrated",
        "modeled",
        "monitored",
        "optimized",
        "orchestrated",
        "reduced",
        "refactored",
        "resolved",
        "scaled",
        "streamlined",
        "tested",
        "trained",
    }
)


@dataclass(frozen=True)
class CriterionScore:
    """Detailed score for a single transparent rubric criterion."""

    key: str
    label: str
    score: float
    max_score: int
    percentage: float
    rationale: str


@dataclass(frozen=True)
class ResumeQualityReport:
    """Complete heuristic resume quality assessment."""

    total_score: float
    max_score: int
    rating_band: str
    score_disclaimer: str
    criteria: list[CriterionScore] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    improvement_checklist: list[str] = field(default_factory=list)
    quantified_metrics_found: int = 0
    action_verbs_found: int = 0
    bullet_lines_count: int = 0


def _score_sections(parsed: ParsedResume) -> tuple[CriterionScore, list[str], list[str]]:
    max_pts = SCORING_WEIGHTS["sections_structure"]
    core_sections = ["Experience", "Education", "Skills"]
    bonus_sections = ["Summary / Profile", "Projects", "Certifications"]

    present = set(parsed.detected_sections)
    core_hits = sum(1 for s in core_sections if s in present)
    bonus_hits = sum(1 for s in bonus_sections if s in present)

    raw = (core_hits / len(core_sections)) * 18.0 + min(bonus_hits, 2) * 3.5
    score = round(min(float(max_pts), raw), 1)

    missing_core = [s for s in core_sections if s not in present]
    strengths: list[str] = []
    tips: list[str] = []
    if core_hits == len(core_sections):
        strengths.append("Includes all core resume sections (Experience, Education, Skills).")
    else:
        tips.append(f"Add clear headings for missing core section(s): {', '.join(missing_core)}.")
    if "Projects" not in present:
        tips.append("Consider adding a dedicated Projects section to showcase applied work.")

    rationale = f"Detected {len(present)} standard section(s): {', '.join(sorted(present)) or 'None'}."
    return (
        CriterionScore(
            key="sections_structure",
            label="Sections & Structure",
            score=score,
            max_score=max_pts,
            percentage=round((score / max_pts) * 100, 1),
            rationale=rationale,
        ),
        strengths,
        tips,
    )


def _score_impact(parsed: ParsedResume) -> tuple[CriterionScore, int, int, list[str], list[str]]:
    max_pts = SCORING_WEIGHTS["quantified_impact"]
    quant_matches = _QUANTIFIED_RE.findall(parsed.text)
    words_lower = set(re.findall(r"\b[a-z]+\b", parsed.text.lower()))
    verbs_found = sorted(words_lower & _ACTION_VERBS)

    quant_pts = min(13.0, len(quant_matches) * 2.6)
    verb_pts = min(12.0, len(verbs_found) * 1.5)
    score = round(min(float(max_pts), quant_pts + verb_pts), 1)

    strengths: list[str] = []
    tips: list[str] = []
    if len(quant_matches) >= 3:
        strengths.append(f"Uses {len(quant_matches)} quantified outcome/metric indicator(s).")
    else:
        tips.append(
            "Quantify achievements with concrete metrics (e.g., '% latency reduced', 'users served', 'test coverage %')."
        )
    if len(verbs_found) >= 5:
        strengths.append(f"Strong action-oriented phrasing ({len(verbs_found)} distinct action verbs detected).")
    else:
        tips.append("Start experience bullet points with strong action verbs (e.g., Built, Automated, Reduced, Deployed).")

    rationale = f"Found {len(quant_matches)} metric/number indicator(s) and {len(verbs_found)} distinct action verb(s)."
    return (
        CriterionScore(
            key="quantified_impact",
            label="Quantified Impact & Action Verbs",
            score=score,
            max_score=max_pts,
            percentage=round((score / max_pts) * 100, 1),
            rationale=rationale,
        ),
        len(quant_matches),
        len(verbs_found),
        strengths,
        tips,
    )


def _score_skills(skills_res: SkillExtractionResult) -> tuple[CriterionScore, list[str], list[str]]:
    max_pts = SCORING_WEIGHTS["skill_coverage"]
    skill_count = len(skills_res.skills)
    cat_count = len(skills_res.by_category)

    # Reward balanced skill breadth up to 14 skills and 4 categories without rewarding keyword stuffing
    count_pts = min(16.0, (skill_count / 12.0) * 16.0)
    cat_pts = min(9.0, (cat_count / 4.0) * 9.0)
    score = round(min(float(max_pts), count_pts + cat_pts), 1)

    strengths: list[str] = []
    tips: list[str] = []
    if skill_count >= 8:
        strengths.append(f"Recognizes {skill_count} verifiable technical/domain skills across {cat_count} categories.")
    else:
        tips.append(
            "List core tools, languages, frameworks, and methodologies explicitly in a Skills section for clarity."
        )

    rationale = f"Matched {skill_count} taxonomy skill(s) across {cat_count} skill category/categories."
    return (
        CriterionScore(
            key="skill_coverage",
            label="Technical & Domain Skills",
            score=score,
            max_score=max_pts,
            percentage=round((score / max_pts) * 100, 1),
            rationale=rationale,
        ),
        strengths,
        tips,
    )


def _score_contact_readability(parsed: ParsedResume) -> tuple[CriterionScore, int, list[str], list[str]]:
    max_pts = SCORING_WEIGHTS["contact_readability"]
    bullet_lines = [
        ln for ln in parsed.text.splitlines() if re.match(r"^\s*(?:[-*•▪◦]|\d+\.)\s+", ln)
    ]

    pts = 0.0
    if parsed.has_email:
        pts += 4.5
    if parsed.has_phone:
        pts += 3.0
    if parsed.has_links:
        pts += 3.5
    if len(bullet_lines) >= 5:
        pts += 4.0
    elif len(bullet_lines) >= 2:
        pts += 2.0

    score = round(min(float(max_pts), pts), 1)

    strengths: list[str] = []
    tips: list[str] = []
    if parsed.has_email and parsed.has_links:
        strengths.append("Contact email and portfolio/profile links (e.g., GitHub/LinkedIn) are present.")
    else:
        missing_contact = []
        if not parsed.has_email:
            missing_contact.append("email")
        if not parsed.has_links:
            missing_contact.append("GitHub/LinkedIn/portfolio URL")
        if missing_contact:
            tips.append(f"Include verifiable contact details: {', '.join(missing_contact)}.")

    if len(bullet_lines) < 5:
        tips.append("Use concise bullet points in Experience and Projects so reviewers can scan key outcomes quickly.")

    rationale = (
        f"Email: {'Yes' if parsed.has_email else 'No'}, Phone: {'Yes' if parsed.has_phone else 'No'}, "
        f"Links: {'Yes' if parsed.has_links else 'No'}, Bullet lines: {len(bullet_lines)}."
    )
    return (
        CriterionScore(
            key="contact_readability",
            label="Contact & Readability",
            score=score,
            max_score=max_pts,
            percentage=round((score / max_pts) * 100, 1),
            rationale=rationale,
        ),
        len(bullet_lines),
        strengths,
        tips,
    )


def _score_length(parsed: ParsedResume) -> tuple[CriterionScore, list[str], list[str]]:
    max_pts = SCORING_WEIGHTS["length_conciseness"]
    wc = parsed.word_count

    if 250 <= wc <= 850:
        score = float(max_pts)
        note = "Ideal length for a concise 1–2 page resume."
    elif 150 <= wc < 250 or 850 < wc <= 1200:
        score = 7.5
        note = "Acceptable length; minor trimming or expansion could improve balance."
    elif wc < 150:
        score = max(2.0, round((wc / 150.0) * 6.0, 1))
        note = "Resume is brief; expand project outcomes and responsibilities."
    else:
        score = 5.5
        note = "Resume is lengthy; tighten older or redundant bullets for readability."

    strengths: list[str] = []
    tips: list[str] = []
    if 250 <= wc <= 850:
        strengths.append(f"Well-proportioned length ({wc} words across ~{parsed.page_count} page(s)).")
    elif wc < 250:
        tips.append(f"Resume is fairly short ({wc} words). Add concrete project details and measurable results.")
    elif wc > 850:
        tips.append(f"Resume is dense ({wc} words). Trim repetitive bullets to keep key achievements prominent.")

    return (
        CriterionScore(
            key="length_conciseness",
            label="Length & Conciseness",
            score=round(score, 1),
            max_score=max_pts,
            percentage=round((score / max_pts) * 100, 1),
            rationale=f"{wc} words (~{parsed.page_count} page(s)). {note}",
        ),
        strengths,
        tips,
    )


def assess_resume_quality(
    parsed: ParsedResume,
    skills_res: SkillExtractionResult,
) -> ResumeQualityReport:
    """Compute a transparent heuristic resume quality assessment (0–100)."""
    sec_crit, s1, t1 = _score_sections(parsed)
    imp_crit, quant_cnt, verb_cnt, s2, t2 = _score_impact(parsed)
    skl_crit, s3, t3 = _score_skills(skills_res)
    con_crit, bullet_cnt, s4, t4 = _score_contact_readability(parsed)
    len_crit, s5, t5 = _score_length(parsed)

    criteria = [sec_crit, imp_crit, skl_crit, con_crit, len_crit]
    total = round(sum(c.score for c in criteria), 1)

    if total >= 82:
        band = "Strong"
    elif total >= 65:
        band = "Competitive"
    elif total >= 45:
        band = "Developing"
    else:
        band = "Needs Strengthening"

    return ResumeQualityReport(
        total_score=total,
        max_score=sum(SCORING_WEIGHTS.values()),
        rating_band=band,
        score_disclaimer=(
            "Heuristic educational quality rubric based on structure, quantified impact, skill clarity, "
            "contact completeness, and length — not an official employer ATS score."
        ),
        criteria=criteria,
        strengths=s1 + s2 + s3 + s4 + s5,
        improvement_checklist=t1 + t2 + t3 + t4 + t5,
        quantified_metrics_found=quant_cnt,
        action_verbs_found=verb_cnt,
        bullet_lines_count=bullet_cnt,
    )
