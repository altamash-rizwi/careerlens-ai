"""Unit tests for in-memory resume parsing and edge-case validation."""

from __future__ import annotations

import io

import pymupdf
import pytest
from docx import Document
from fpdf import FPDF

from config import MAX_UPLOAD_SIZE_BYTES
from resume_parser import ResumeParseError, parse_resume_bytes


def _make_sample_text_bytes() -> bytes:
    text = (
        "Jordan Lee\njordan.lee@example.com\nhttps://github.com/jordanlee\n\n"
        "Summary\nSoftware engineer with Python, FastAPI, SQL, Docker, and Git experience.\n\n"
        "Experience\n- Built REST APIs with FastAPI and PostgreSQL, improving throughput by 30%.\n"
        "- Automated CI/CD test suites using pytest and GitHub Actions.\n\n"
        "Education\nB.S. in Computer Science\n"
    )
    return text.encode("utf-8")


def _make_pdf_bytes(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    if text:
        pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_valid_txt() -> None:
    parsed = parse_resume_bytes(_make_sample_text_bytes(), "resume.txt")
    assert parsed.file_type == "TXT"
    assert parsed.has_email is True
    assert parsed.has_links is True
    assert "Experience" in parsed.detected_sections
    assert parsed.word_count > 25


def test_parse_valid_pdf() -> None:
    pdf_bytes = _make_pdf_bytes(_make_sample_text_bytes().decode("utf-8"))
    parsed = parse_resume_bytes(pdf_bytes, "candidate_cv.pdf")
    assert parsed.file_type == "PDF"
    assert parsed.page_count == 1
    assert "FastAPI" in parsed.text


def test_parse_valid_docx() -> None:
    docx_bytes = _make_docx_bytes(_make_sample_text_bytes().decode("utf-8").splitlines())
    parsed = parse_resume_bytes(docx_bytes, "resume.docx")
    assert parsed.file_type == "DOCX"
    assert "PostgreSQL" in parsed.text


def test_reject_empty_and_unsupported_files() -> None:
    with pytest.raises(ResumeParseError, match="Unsupported file format"):
        parse_resume_bytes(b"hello world", "malware.exe")

    with pytest.raises(ResumeParseError, match="empty"):
        parse_resume_bytes(b"", "empty.txt")


def test_reject_oversized_file() -> None:
    oversized = b"a" * (MAX_UPLOAD_SIZE_BYTES + 10)
    with pytest.raises(ResumeParseError, match="exceeds"):
        parse_resume_bytes(oversized, "huge.txt")


def test_reject_encrypted_pdf() -> None:
    raw_pdf = _make_pdf_bytes(_make_sample_text_bytes().decode("utf-8"))
    doc = pymupdf.open(stream=raw_pdf, filetype="pdf")
    encrypted_bytes = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner123",
    )
    doc.close()

    with pytest.raises(ResumeParseError, match="password-protected or encrypted"):
        parse_resume_bytes(encrypted_bytes, "locked.pdf")


def test_reject_scanned_empty_pdf() -> None:
    blank_pdf = _make_pdf_bytes("")
    with pytest.raises(ResumeParseError, match="scanned or image-only"):
        parse_resume_bytes(blank_pdf, "scanned.pdf")


def test_reject_corrupted_pdf_and_docx() -> None:
    with pytest.raises(ResumeParseError):
        parse_resume_bytes(b"%PDF-corrupted-garbage-bytes", "broken.pdf")

    with pytest.raises(ResumeParseError):
        parse_resume_bytes(b"not-a-valid-zip-docx", "broken.docx")
