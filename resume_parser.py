"""In-memory resume validation and text extraction for PDF, DOCX, and TXT files."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document
import pymupdf

from config import (
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    MIN_RESUME_CHARS,
    SCANNED_PDF_MIN_CHARS_PER_PAGE,
)


class ResumeParseError(ValueError):
    """Raised when an uploaded resume cannot be safely validated or parsed."""


@dataclass(frozen=True)
class ParsedResume:
    """Structured result of an in-memory resume parse."""

    filename: str
    file_type: str
    text: str
    word_count: int
    char_count: int
    page_count: int
    detected_sections: list[str] = field(default_factory=list)
    has_email: bool = False
    has_phone: bool = False
    has_links: bool = False
    warnings: list[str] = field(default_factory=list)


_SECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "Summary / Profile": re.compile(r"(?im)^\s*(professional\s+)?(summary|profile|objective|about\s+me)\b"),
    "Experience": re.compile(r"(?im)^\s*(work\s+|professional\s+)?(experience|employment|internships?)\b"),
    "Education": re.compile(r"(?im)^\s*(education|academic\s+background|qualifications?)\b"),
    "Skills": re.compile(r"(?im)^\s*(technical\s+|core\s+)?(skills|competencies|technologies|tools)\b"),
    "Projects": re.compile(r"(?im)^\s*(projects|key\s+projects|academic\s+projects|portfolio)\b"),
    "Certifications": re.compile(r"(?im)^\s*(certifications?|licenses?|awards?|achievements?)\b"),
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{10})")
_LINK_RE = re.compile(r"(?i)(https?://\S+|github\.com/\S+|linkedin\.com/\S+)")


def _normalize_text(raw_text: str) -> str:
    """Clean extracted whitespace while preserving line structure."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_pdf(raw_bytes: bytes) -> tuple[str, int, list[str]]:
    """Extract text from a PDF byte buffer using PyMuPDF with encryption and scanned-PDF checks."""
    warnings: list[str] = []
    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        raise ResumeParseError(
            "This PDF appears corrupted or malformed and could not be opened."
        ) from exc

    try:
        if doc.is_encrypted or doc.needs_pass:
            raise ResumeParseError(
                "This PDF is password-protected or encrypted. Please remove the password and upload an unlocked PDF."
            )

        page_count = len(doc)
        if page_count == 0:
            raise ResumeParseError("The uploaded PDF contains zero pages.")

        page_texts: list[str] = []
        for idx, page in enumerate(doc):
            try:
                extracted = page.get_text("text") or ""
            except Exception:
                extracted = ""
                warnings.append(f"Page {idx + 1} could not be fully decoded.")
            page_texts.append(extracted)
    finally:
        doc.close()

    combined = _normalize_text("\n\n".join(page_texts))
    alnum_count = sum(ch.isalnum() for ch in combined)

    if alnum_count == 0:
        raise ResumeParseError(
            "No selectable text was found in this PDF. It appears to be a scanned or image-only PDF. "
            "Please upload a text-based PDF, DOCX, or TXT file."
        )

    if alnum_count < MIN_RESUME_CHARS or (alnum_count / max(page_count, 1)) < SCANNED_PDF_MIN_CHARS_PER_PAGE:
        raise ResumeParseError(
            "Very little selectable text was extracted from this PDF (likely a scanned image PDF or sparse file). "
            "Please upload a searchable text-based PDF, DOCX, or TXT resume."
        )

    return combined, page_count, warnings


def _extract_docx(raw_bytes: bytes) -> tuple[str, int, list[str]]:
    """Extract paragraphs and table text from a DOCX byte buffer."""
    try:
        doc = Document(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ResumeParseError(
            "This DOCX file appears invalid or corrupted and could not be parsed."
        ) from exc

    parts: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(dict.fromkeys(row_cells)))

    combined = _normalize_text("\n".join(parts))
    if sum(ch.isalnum() for ch in combined) < MIN_RESUME_CHARS:
        raise ResumeParseError(
            "The DOCX file is empty or contains too little text to analyze as a resume."
        )

    estimated_pages = max(1, round(len(combined.split()) / 450))
    return combined, estimated_pages, []


def _extract_txt(raw_bytes: bytes) -> tuple[str, int, list[str]]:
    """Decode plain-text resumes with UTF-8 / Latin-1 fallback and binary guard."""
    if b"\x00" in raw_bytes[:4096]:
        raise ResumeParseError("The uploaded .txt file appears to contain binary data rather than plain text.")

    warnings: list[str] = []
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1", errors="replace")
        warnings.append("Decoded text using fallback Latin-1 encoding; some symbols may vary.")

    combined = _normalize_text(decoded)
    if sum(ch.isalnum() for ch in combined) < MIN_RESUME_CHARS:
        raise ResumeParseError(
            "The TXT file is empty or too short (minimum 80 alphanumeric characters required)."
        )

    estimated_pages = max(1, round(len(combined.split()) / 450))
    return combined, estimated_pages, warnings


def parse_resume_bytes(raw_bytes: bytes, filename: str) -> ParsedResume:
    """Validate and extract text from an uploaded resume purely in memory.

    Args:
        raw_bytes: Raw file contents read from upload buffer.
        filename: Original uploaded filename for extension validation.

    Returns:
        ParsedResume containing normalized text and structural metadata.

    Raises:
        ResumeParseError: If the file is empty, oversized, unsupported, encrypted, or unreadable.
    """
    safe_name = Path(filename or "resume").name
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(ALLOWED_EXTENSIONS)
        raise ResumeParseError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload one of: {allowed_str}."
        )

    if not raw_bytes:
        raise ResumeParseError("The uploaded file is empty (0 bytes).")

    if len(raw_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise ResumeParseError(
            f"File size exceeds the {MAX_UPLOAD_SIZE_MB} MB limit. Please upload a smaller resume."
        )

    if ext == ".pdf":
        text, page_count, warnings = _extract_pdf(raw_bytes)
    elif ext == ".docx":
        text, page_count, warnings = _extract_docx(raw_bytes)
    else:
        text, page_count, warnings = _extract_txt(raw_bytes)

    return build_parsed_resume_from_text(
        text=text,
        filename=safe_name,
        file_type=ext.lstrip(".").upper(),
        page_count=page_count,
        warnings=warnings,
    )


def build_parsed_resume_from_text(
    text: str,
    filename: str = "sample_resume.txt",
    file_type: str = "TXT",
    page_count: int = 1,
    warnings: list[str] | None = None,
) -> ParsedResume:
    """Construct a ParsedResume object from validated text (used by parser and demo mode)."""
    normalized = _normalize_text(text)
    if sum(ch.isalnum() for ch in normalized) < MIN_RESUME_CHARS:
        raise ResumeParseError(
            "Resume text is too short to analyze reliably (minimum 80 alphanumeric characters required)."
        )

    detected_sections = [
        section for section, pattern in _SECTION_PATTERNS.items() if pattern.search(normalized)
    ]
    words = normalized.split()

    return ParsedResume(
        filename=filename,
        file_type=file_type,
        text=normalized,
        word_count=len(words),
        char_count=len(normalized),
        page_count=page_count,
        detected_sections=detected_sections,
        has_email=bool(_EMAIL_RE.search(normalized)),
        has_phone=bool(_PHONE_RE.search(normalized)),
        has_links=bool(_LINK_RE.search(normalized)),
        warnings=list(warnings or []),
    )
