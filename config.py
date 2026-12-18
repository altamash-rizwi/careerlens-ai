"""Central configuration and constants for CareerLens AI."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env if present (never overrides real env vars)
load_dotenv(override=False)

BASE_DIR: Path = Path(__file__).resolve().parent
DATASET_DIR: Path = BASE_DIR / "dataset"
ASSETS_DIR: Path = BASE_DIR / "assets"
APP_PAGES_DIR: Path = BASE_DIR / "app_pages"

JOBS_CSV_PATH: Path = DATASET_DIR / "jobs.csv"
SKILLS_JSON_PATH: Path = DATASET_DIR / "skills.json"

APP_NAME: str = "CareerLens AI"
APP_TAGLINE: str = "AI-Powered Resume Intelligence, TF-IDF Job Matching & Career Roadmaps"
APP_VERSION: str = "1.0.0"

# Upload validation limits
ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt")
MAX_UPLOAD_SIZE_MB: int = 5
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MIN_RESUME_CHARS: int = 80
SCANNED_PDF_MIN_CHARS_PER_PAGE: int = 40

# Transparent heuristic quality scoring rubric (total = 100 points)
# Note: Explicitly heuristic & educational — never represented as an official ATS score.
SCORING_WEIGHTS: dict[str, int] = {
    "sections_structure": 25,
    "quantified_impact": 25,
    "skill_coverage": 25,
    "contact_readability": 15,
    "length_conciseness": 10,
}

# Required synthetic job domains (10 domains)
JOB_DOMAINS: tuple[str, ...] = (
    "Software Development",
    "Web Development",
    "Data Science",
    "Artificial Intelligence",
    "Machine Learning",
    "Cloud Computing",
    "Cybersecurity",
    "DevOps",
    "IT Support",
    "Business Analytics",
)

EXPERIENCE_LEVELS: tuple[str, ...] = (
    "Entry-Level",
    "Mid-Level",
    "Senior",
)

# Gemini configuration (read strictly from environment variables)
FALLBACK_DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.7-flash",
)
GEMINI_TIMEOUT_SECONDS: int = 30
GEMINI_MAX_RESUME_CHARS: int = 6000


def get_gemini_model() -> str:
    """Return the configured Gemini model from GEMINI_MODEL or the supported default."""
    raw = os.getenv("GEMINI_MODEL", "").strip()
    if raw.startswith("models/"):
        raw = raw[len("models/") :].strip()
    return raw or FALLBACK_DEFAULT_GEMINI_MODEL


def get_gemini_candidate_models() -> tuple[str, ...]:
    """Return ordered unique Gemini model candidates starting with GEMINI_MODEL."""
    return tuple(dict.fromkeys((get_gemini_model(), *GEMINI_FALLBACK_MODELS)))


DEFAULT_GEMINI_MODEL: str = get_gemini_model()


def get_gemini_api_key() -> str | None:
    """Return the configured Gemini API key from environment variables, if set."""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val and val != "your_gemini_api_key_here":
            return val
    return None
