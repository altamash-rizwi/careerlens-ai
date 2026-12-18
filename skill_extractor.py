"""Taxonomy-based technical and domain skill extraction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from config import SKILLS_JSON_PATH


@dataclass(frozen=True)
class SkillEntry:
    """Metadata for a single canonical skill in skills.json."""

    canonical: str
    category: str
    aliases: tuple[str, ...]
    difficulty: str
    learning_tip: str


@dataclass(frozen=True)
class SkillExtractionResult:
    """Extracted skills grouped by canonical name and category."""

    skills: list[str]
    by_category: dict[str, list[str]]
    match_counts: dict[str, int] = field(default_factory=dict)


# Short or ambiguous terms that must match case-sensitively to avoid English false positives
_CASE_SENSITIVE_TERMS: frozenset[str] = frozenset({"Go", "TS", "JS", "TF", "PD", "NP"})


def _compile_term_pattern(term: str) -> re.Pattern[str]:
    """Compile a boundary-aware regex for a skill name or alias."""
    escaped = re.escape(term)
    flags = 0 if term in _CASE_SENSITIVE_TERMS else re.IGNORECASE
    # Allow sentence-ending periods (e.g., "Python." or "AWS.") while blocking dot-joined identifiers (e.g., "foo.py")
    return re.compile(rf"(?<![A-Za-z0-9_+#]){escaped}(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9])", flags)


@lru_cache(maxsize=4)
def load_skill_catalog(skills_path: Path = SKILLS_JSON_PATH) -> tuple[SkillEntry, ...]:
    """Load and cache skill definitions from dataset/skills.json."""
    with skills_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    entries: list[SkillEntry] = []
    for item in payload.get("skills", []):
        entries.append(
            SkillEntry(
                canonical=item["canonical"],
                category=item["category"],
                aliases=tuple(item.get("aliases", [])),
                difficulty=item.get("difficulty", "Core"),
                learning_tip=item.get("learning_tip", ""),
            )
        )
    return tuple(entries)


@lru_cache(maxsize=4)
def _compiled_catalog(
    skills_path: Path = SKILLS_JSON_PATH,
) -> tuple[tuple[SkillEntry, tuple[re.Pattern[str], ...]], ...]:
    """Precompile regex patterns for every canonical skill and its aliases."""
    compiled: list[tuple[SkillEntry, tuple[re.Pattern[str], ...]]] = []
    for entry in load_skill_catalog(skills_path):
        terms = (entry.canonical, *entry.aliases)
        patterns = tuple(_compile_term_pattern(t) for t in terms if t.strip())
        compiled.append((entry, patterns))
    return tuple(compiled)


def get_skill_metadata_map(skills_path: Path = SKILLS_JSON_PATH) -> dict[str, SkillEntry]:
    """Return a mapping of canonical skill name -> SkillEntry."""
    return {entry.canonical: entry for entry in load_skill_catalog(skills_path)}


def extract_skills(
    text: str,
    skills_path: Path = SKILLS_JSON_PATH,
) -> SkillExtractionResult:
    """Extract canonical skills from resume or job description text.

    Args:
        text: Input text to scan for skills.
        skills_path: Optional override path to skills.json.

    Returns:
        SkillExtractionResult with sorted canonical skills, category grouping, and match counts.
    """
    if not text or not text.strip():
        return SkillExtractionResult(skills=[], by_category={}, match_counts={})

    found_skills: list[str] = []
    by_category: dict[str, list[str]] = {}
    match_counts: dict[str, int] = {}

    for entry, patterns in _compiled_catalog(skills_path):
        total_hits = 0
        for pattern in patterns:
            hits = pattern.findall(text)
            total_hits += len(hits)
        if total_hits > 0:
            found_skills.append(entry.canonical)
            by_category.setdefault(entry.category, []).append(entry.canonical)
            match_counts[entry.canonical] = total_hits

    found_skills.sort(key=str.lower)
    for cat in by_category:
        by_category[cat].sort(key=str.lower)

    return SkillExtractionResult(
        skills=found_skills,
        by_category=dict(sorted(by_category.items())),
        match_counts=match_counts,
    )
