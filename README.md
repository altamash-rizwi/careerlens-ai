# CareerLens AI

**CareerLens AI** is a privacy-first, transparent resume intelligence, job-matching, and career-roadmap application built with Python, Streamlit, scikit-learn, PyMuPDF, Plotly, and optional Google Gemini AI integration.

> **Important Notices**
> - **Non-ATS Heuristic Scoring:** Quality scores use a transparent, inspectable 100-point educational rubric—never represented as an official employer Applicant Tracking System (ATS) score.
> - **Synthetic Job Catalog:** The included `dataset/jobs.csv` contains **120 clearly labeled synthetic career profiles** across 10 technology domains for educational matching and skill-gap analysis, not real vacancies.
> - **Privacy & In-Memory Processing:** Uploaded resumes (`.pdf`, `.docx`, `.txt`) are processed strictly in memory and are never stored permanently. External Gemini API calls require explicit user consent and apply automatic PII redaction first.

## Key Features

1. **In-Memory Resume Parsing & Validation (`resume_parser.py`)**
   - Supports `.pdf` (via PyMuPDF), `.docx` (via `python-docx`), and `.txt` files up to 5 MB.
   - Gracefully rejects empty, oversized, unsupported, corrupted, password-protected/encrypted, and scanned image-only PDFs.
   - Automatically clears previous analysis results when an uploaded resume is removed or swapped.
2. **Curated Skill Taxonomy Extraction (`skill_extractor.py`)**
   - Boundary-aware regex matching across 60 canonical skills and aliases defined in `dataset/skills.json`.
   - Case-sensitive guards for short ambiguous tokens (e.g., `Go`, `TS`, `JS`).
3. **Transparent Heuristic Resume Quality Assessment (`resume_scorer.py`)**
   - 100-point breakdown across 5 criteria: Sections & Structure (25), Quantified Impact & Action Verbs (25), Technical & Domain Skills (25), Contact & Readability (15), Length & Conciseness (10).
4. **TF-IDF + Cosine Similarity Job Matching (`job_matcher.py`)**
   - Compares resumes against any pasted Job Description and against 120 synthetic profiles across 10 domains (`Software Development`, `Web Development`, `Data Science`, `Artificial Intelligence`, `Machine Learning`, `Cloud Computing`, `Cybersecurity`, `DevOps`, `IT Support`, `Business Analytics`).
   - Surfaces matched skills, missing skills, shared TF-IDF keywords, and prioritized domain skill gaps.
5. **Consent-Gated Gemini AI + Deterministic Offline Fallback (`ai_analyzer.py`)**
   - Reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) strictly from environment variables—never hardcoded.
   - Redacts emails, phone numbers, URLs, and candidate name/address headers before transmission.
   - Uses `GEMINI_MODEL` (default `gemini-3.5-flash-lite`, with `gemini-3.1-flash-lite` and `gemini-3.7-flash` fallbacks), reports per-model failure diagnostics, and falls back cleanly to a role- and JD-aware deterministic 3-phase learning roadmap engine when offline or unconfigured.
6. **Interactive Multi-Page Streamlit Dashboard & Export (`app.py`, `report_generator.py`)**
   - 5-page `st.navigation` workspace supporting dual light/dark themes, interactive Plotly charts, recommended job cards, dataset explorer, and downloadable PDF & Markdown reports.

## Screenshots

| Home & Upload | Quality Dashboard (Light) |
|---|---|
| ![Home and Upload](assets/screenshots/home_landing.png) | ![Quality Dashboard](assets/screenshots/quality_dashboard.png) |

| Synthetic Job Recommendations | AI Guidance & 3-Phase Roadmap |
|---|---|
| ![Recommended Jobs](assets/screenshots/recommended_jobs.png) | ![AI Guidance and Roadmap](assets/screenshots/ai_guidance_roadmap.png) |

| Quality Dashboard (Dark Mode) |
|---|
| ![Dark Mode Quality Dashboard](assets/screenshots/dark_mode_dashboard.png) |

## Architecture & Project Structure

```text
CareerLens-AI/
├── app.py                  # Main Streamlit multipage entrypoint (st.navigation)
├── config.py               # Central paths, rubric weights, validation & Gemini config
├── ui_helpers.py           # Session state, cached loaders, Plotly chart builders
├── resume_parser.py        # In-memory PDF/DOCX/TXT parser & validation
├── skill_extractor.py      # Taxonomy-driven canonical skill extraction
├── resume_scorer.py        # Transparent 100-point heuristic quality rubric
├── job_matcher.py          # TF-IDF cosine similarity & skill-gap aggregation
├── ai_analyzer.py          # PII redactor, Gemini client & offline fallback roadmap
├── report_generator.py     # Downloadable PDF (fpdf2) & Markdown report builder
├── app_pages/
│   ├── home.py             # Landing page, resume upload & sample demo loader
│   ├── dashboard.py        # Quality dashboard, rubric table & skill inventory
│   ├── job_matching.py     # JD match, synthetic job cards & skill-gap charts
│   ├── ai_guidance.py      # Consent gate, PII preview, Gemini/offline roadmap
│   └── export_report.py    # PDF/Markdown export & synthetic dataset explorer
├── dataset/
│   ├── jobs.csv            # 120 labeled synthetic job profiles across 10 domains
│   └── skills.json         # 60 canonical skills, aliases, categories & learning tips
├── assets/
│   ├── logo.svg            # Square app icon
│   ├── logo_brand.svg      # Sidebar wordmark brand badge
│   └── screenshots/        # Verified UI screenshots
├── tests/                  # Pytest unit & Streamlit AppTest UI integration suite
├── .streamlit/config.toml  # Dual light/dark accessible theme configuration
├── pytest.ini              # Pytest configuration
├── .env.example            # Template for optional GEMINI_API_KEY
├── .gitignore
└── requirements.txt
```

## Algorithms Explained

- **Skill Extraction:** Compiles boundary-aware regular expressions over `dataset/skills.json` canonical terms and aliases, allowing sentence-ending punctuation while blocking substring/file-extension collisions (e.g., `script.py`), and matching short ambiguous tokens (`Go`, `TS`, `JS`, `TF`, `PD`, `NP`) case-sensitively.
- **Heuristic Resume Quality Rubric (0–100):** Evaluates five weighted criteria—Sections & Structure (25), Quantified Impact & Action Verbs (25), Technical & Domain Skills (25), Contact & Readability (15), and Length & Conciseness (10)—returning exact numeric scores and transparent rationales.
- **TF-IDF + Cosine Similarity:** Fits `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)` on normalized resume and job texts and computes cosine similarity. Composite alignment weights TF-IDF similarity and required-skill overlap (`60% / 40%` for the 120-profile catalog; `55% / 45%` for pasted JDs).
- **Skill-Gap Prioritization:** Counts missing required skills across top matched roles and classifies each as `High` (`>=50%` or `>=3` roles), `Medium` (`>=25%` or `2` roles), or `Foundational`.
- **PII Minimization:** Before any consented Gemini API request (`gemini-3.5-flash-lite`), emails, phone numbers, URLs, candidate header names, and address lines are redacted locally and payload length is capped at 6,000 characters.

## Setup & Running Locally

### Recommended Python Version
- **Deployment / Production:** **Python 3.11 or 3.12** (verified end-to-end in an isolated Python **3.12.12** `.venv` with zero DLL issues and all 24 tests passing even with `anyio` enabled).
- *Note on Python 3.14 on Windows:* If running on Python 3.14 Windows, `pytest.ini` includes `-p no:anyio` to avoid an `anyio` + `vcomp140.dll` initialization-order issue (`WinError 1114`) during `pytest` collection.

### Installation & Launch
1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Optional — Configure Gemini API Key:**
   ```bash
   copy .env.example .env   # macOS/Linux: cp .env.example .env
   ```
   Edit `.env` (never committed to Git) and set:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
   Without a key, CareerLens AI runs fully offline using its deterministic guidance and 3-phase roadmap engine.

4. **Launch the application:**
   ```bash
   streamlit run app.py
   ```

5. **Run the automated test suite:**
   ```bash
   pytest -v
   ```

## Dataset & Known Limitations

- **Synthetic Dataset Limitations:** `dataset/jobs.csv` contains 120 simulated career profiles (12 per domain across 10 domains) created strictly for educational matching and skill-gap demonstrations—never live job postings.
- **Scanned PDFs:** Rasterized/image-only PDFs without selectable text are rejected with a clear message; users must run OCR externally or upload a text-based PDF/DOCX/TXT.
- **Taxonomy Scope:** Skill detection and skill-gap recommendations reflect the 60 curated skills in `dataset/skills.json`.
- **Lexical Matching:** TF-IDF captures lexical/n-gram overlap rather than deep semantic paraphrasing.
- **External AI:** Live Gemini API calls require a valid `GEMINI_API_KEY`, network connectivity, and explicit user consent; all tests in `tests/test_ai_and_report.py` verify Gemini handling via mocked SDK responses rather than live API calls.
