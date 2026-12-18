"""Downloadable PDF and Markdown analysis report generation."""

from __future__ import annotations

from datetime import datetime
from fpdf import FPDF

from ai_analyzer import CareerGuidanceResult
from config import APP_NAME, APP_VERSION
from job_matcher import JobDescriptionMatchResult, JobRecommendation, SkillGapSummary
from resume_parser import ParsedResume
from resume_scorer import ResumeQualityReport
from skill_extractor import SkillExtractionResult

_CHAR_REPLACEMENTS = {
    "\u2014": "--",
    "\u2013": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2022": "*",
    "\u25aa": "*",
    "\u25e6": "*",
    "\u2192": "->",
    "\u2265": ">=",
    "\u2264": "<=",
    "\u00a0": " ",
}


def _pdf_safe(text: str) -> str:
    """Convert Unicode punctuation into Latin-1-safe characters for core PDF fonts."""
    out = str(text or "")
    for src, dst in _CHAR_REPLACEMENTS.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", errors="replace").decode("latin-1")


class _AnalysisPDF(FPDF):
    """Styled FPDF document with clean header and footer."""

    def header(self) -> None:
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(79, 70, 229)
        self.cell(0, 8, _pdf_safe(f"{APP_NAME} v{APP_VERSION} - Resume & Career Analysis Report"), align="L")
        self.ln(6)
        self.set_draw_color(226, 228, 236)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            8,
            _pdf_safe(
                f"Page {self.page_no()} | Heuristic educational evaluation & synthetic job catalog (non-ATS)"
            ),
            align="C",
        )


def _section_title(pdf: FPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 21, 28)
    pdf.cell(0, 8, _pdf_safe(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(79, 70, 229)
    pdf.line(10, pdf.get_y(), 75, pdf.get_y())
    pdf.ln(3)


def _body_text(pdf: FPDF, text: str, bold: bool = False) -> None:
    pdf.set_font("Helvetica", "B" if bold else "", 10)
    pdf.set_text_color(40, 44, 56)
    pdf.multi_cell(0, 5.5, _pdf_safe(text), new_x="LMARGIN", new_y="NEXT")


def generate_pdf_report(
    parsed: ParsedResume,
    skills_res: SkillExtractionResult,
    quality: ResumeQualityReport,
    recommendations: list[JobRecommendation],
    skill_gaps: SkillGapSummary,
    guidance: CareerGuidanceResult,
    jd_match: JobDescriptionMatchResult | None = None,
) -> bytes:
    """Render a structured downloadable PDF analysis report in memory."""
    pdf = _AnalysisPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Overview
    _section_title(pdf, "1. Document Overview & Methodology Notice")
    _body_text(
        pdf,
        f"Source File: {parsed.filename} ({parsed.file_type}) | Words: {parsed.word_count} | "
        f"Estimated Pages: {parsed.page_count} | Generated: {generated_at}",
    )
    _body_text(pdf, f"Disclaimer: {quality.score_disclaimer}")
    _body_text(
        pdf,
        "Job Catalog Notice: Job recommendations are computed against a synthetic 120-profile "
        "career catalog using TF-IDF + cosine similarity and skill overlap (not live job vacancies).",
    )

    # Quality Score
    _section_title(pdf, f"2. Heuristic Resume Quality Assessment: {quality.total_score}/{quality.max_score} ({quality.rating_band})")
    for crit in quality.criteria:
        _body_text(pdf, f"- {crit.label}: {crit.score}/{crit.max_score} ({crit.percentage}%) -- {crit.rationale}")

    if quality.strengths:
        pdf.ln(2)
        _body_text(pdf, "Observed Strengths:", bold=True)
        for s in quality.strengths:
            _body_text(pdf, f"  * {s}")

    if quality.improvement_checklist:
        pdf.ln(2)
        _body_text(pdf, "Actionable Checklist:", bold=True)
        for item in quality.improvement_checklist:
            _body_text(pdf, f"  * {item}")

    # Skills
    _section_title(pdf, f"3. Extracted Skills ({len(skills_res.skills)} Detected)")
    if skills_res.by_category:
        for cat, items in skills_res.by_category.items():
            _body_text(pdf, f"- {cat}: {', '.join(items)}")
    else:
        _body_text(pdf, "No taxonomy skills detected in the uploaded text.")

    # Optional JD match
    if jd_match is not None:
        _section_title(pdf, "4. Target Job Description Match (TF-IDF + Skill Overlap)")
        _body_text(
            pdf,
            f"Composite Match: {jd_match.composite_match_pct}% | "
            f"TF-IDF Cosine Similarity: {jd_match.tfidf_similarity_pct}% | "
            f"Skill Match: {jd_match.skill_match_pct}%",
            bold=True,
        )
        _body_text(pdf, f"Matched Skills: {', '.join(jd_match.matched_skills) or 'None'}")
        _body_text(pdf, f"Missing Skills: {', '.join(jd_match.missing_skills) or 'None'}")
        if jd_match.top_shared_terms:
            _body_text(pdf, f"Top Shared Keywords: {', '.join(jd_match.top_shared_terms)}")

    # Recommendations
    sec_num = 5 if jd_match is not None else 4
    _section_title(pdf, f"{sec_num}. Top Recommended Synthetic Job Profiles")
    for idx, rec in enumerate(recommendations[:7], start=1):
        _body_text(
            pdf,
            f"{idx}. {rec.job_title} [{rec.domain} | {rec.experience_level}] -- "
            f"Composite: {rec.composite_match_pct}% (TF-IDF: {rec.tfidf_similarity_pct}%, "
            f"Skills: {rec.skill_match_pct}%)",
            bold=True,
        )
        _body_text(
            pdf,
            f"   Matched: {', '.join(rec.matched_skills) or 'None'} | "
            f"Missing: {', '.join(rec.missing_skills) or 'None'}",
        )

    # Skill gaps
    sec_num += 1
    _section_title(pdf, f"{sec_num}. Priority Skill Gaps ({skill_gaps.target_scope})")
    if skill_gaps.top_gaps:
        for gap in skill_gaps.top_gaps[:8]:
            _body_text(
                pdf,
                f"- [{gap.priority}] {gap.skill} ({gap.category}) -- requested in {gap.demand_count}/"
                f"{skill_gaps.total_jobs_analyzed} top roles ({gap.demand_pct}%)",
            )
    else:
        _body_text(pdf, "No missing skills identified across the selected target roles.")

    # Career Guidance & Roadmap
    sec_num += 1
    source_badge = "Gemini AI Analysis" if guidance.source == "gemini" else "Deterministic Offline Analysis"
    _section_title(pdf, f"{sec_num}. Career Guidance & Learning Roadmap ({source_badge})")
    _body_text(pdf, f"Source Status: {guidance.status_note}")
    pdf.ln(1)
    _body_text(pdf, guidance.executive_summary)

    pdf.ln(2)
    _body_text(pdf, "Resume Improvement Recommendations:", bold=True)
    for tip in guidance.resume_improvements:
        _body_text(pdf, f"  * {tip}")

    pdf.ln(2)
    _body_text(pdf, "Personalized Learning Roadmap:", bold=True)
    for phase in guidance.learning_roadmap:
        _body_text(pdf, f"{phase.phase} (Focus: {', '.join(phase.focus_skills)})", bold=True)
        for act in phase.actions:
            _body_text(pdf, f"  - {act}")
        if phase.milestone_project:
            _body_text(pdf, f"  Milestone Project: {phase.milestone_project}")

    raw_output = pdf.output()
    return bytes(raw_output)


def generate_markdown_report(
    parsed: ParsedResume,
    skills_res: SkillExtractionResult,
    quality: ResumeQualityReport,
    recommendations: list[JobRecommendation],
    skill_gaps: SkillGapSummary,
    guidance: CareerGuidanceResult,
    jd_match: JobDescriptionMatchResult | None = None,
) -> str:
    """Render a structured Markdown summary report."""
    lines: list[str] = [
        f"# {APP_NAME} Analysis Report",
        "",
        f"- **File:** `{parsed.filename}` ({parsed.file_type}, {parsed.word_count} words)",
        f"- **Heuristic Quality Score:** **{quality.total_score}/{quality.max_score}** ({quality.rating_band})",
        f"- **Guidance Engine:** `{guidance.model_used}` ({guidance.source})",
        "",
        f"> **Disclaimer:** {quality.score_disclaimer}",
        "",
        "## Quality Breakdown",
        "",
        "| Criterion | Score | Max | Rationale |",
        "|---|---:|---:|---|",
    ]
    for c in quality.criteria:
        lines.append(f"| {c.label} | {c.score} | {c.max_score} | {c.rationale} |")

    lines.extend(["", f"## Extracted Skills ({len(skills_res.skills)})", ""])
    for cat, items in skills_res.by_category.items():
        lines.append(f"- **{cat}:** {', '.join(items)}")

    if jd_match:
        lines.extend(
            [
                "",
                "## Target Job Description Match",
                "",
                f"- **Composite Match:** {jd_match.composite_match_pct}%",
                f"- **TF-IDF Cosine Similarity:** {jd_match.tfidf_similarity_pct}%",
                f"- **Skill Match:** {jd_match.skill_match_pct}%",
                f"- **Matched Skills:** {', '.join(jd_match.matched_skills) or 'None'}",
                f"- **Missing Skills:** {', '.join(jd_match.missing_skills) or 'None'}",
            ]
        )

    lines.extend(["", "## Top Synthetic Job Recommendations", ""])
    for idx, rec in enumerate(recommendations[:7], start=1):
        lines.append(
            f"{idx}. **{rec.job_title}** ({rec.domain}, {rec.experience_level}) — "
            f"Composite **{rec.composite_match_pct}%** (TF-IDF {rec.tfidf_similarity_pct}%, Skills {rec.skill_match_pct}%)"
        )
        lines.append(f"   - Missing skills: {', '.join(rec.missing_skills) or 'None'}")

    lines.extend(["", "## Priority Skill Gaps", ""])
    for g in skill_gaps.top_gaps[:8]:
        lines.append(f"- **[{g.priority}] {g.skill}** ({g.category}) — in {g.demand_count}/{skill_gaps.total_jobs_analyzed} roles")

    lines.extend(["", "## Career Guidance & Learning Roadmap", "", guidance.executive_summary, ""])
    for phase in guidance.learning_roadmap:
        lines.append(f"### {phase.phase}")
        lines.append(f"- **Focus skills:** {', '.join(phase.focus_skills)}")
        for act in phase.actions:
            lines.append(f"- {act}")
        if phase.milestone_project:
            lines.append(f"- **Milestone project:** {phase.milestone_project}")
        lines.append("")

    return "\n".join(lines)
