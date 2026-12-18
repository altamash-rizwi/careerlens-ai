"""Headless Streamlit AppTest integration tests across all multipage views and state lifecycles."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_boots_and_navigates_after_sample_load() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert any("CareerLens AI" in t.value for t in at.title)

    # Load sample resume & JD via Home button
    at.button(key="load_sample_btn").click().run()
    assert not at.exception
    assert at.session_state["parsed_resume"] is not None
    assert at.session_state["quality_report"] is not None
    assert len(at.metric) >= 3

    # Navigate to Quality Dashboard
    at.switch_page("app_pages/dashboard.py").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 3
    assert len(at.dataframe) >= 1

    # Navigate to Job Matching & Skill Gaps
    at.switch_page("app_pages/job_matching.py").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 3

    # Navigate to AI Guidance & Roadmap and generate offline guidance
    at.switch_page("app_pages/ai_guidance.py").run()
    assert not at.exception
    at.button(key="run_guidance_btn").click().run()
    assert not at.exception
    assert at.session_state["guidance_result"] is not None

    # Navigate to Export & Dataset Explorer and verify both download buttons exist
    at.switch_page("app_pages/export_report.py").run()
    assert not at.exception
    assert len(at.dataframe) >= 2
    assert len(at.get("download_button")) == 2


def test_clear_session_and_invalid_upload_prevent_stale_state() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    # Load sample resume first
    at.button(key="load_sample_btn").click().run()
    assert at.session_state["parsed_resume"] is not None

    # Clicking Clear session wipes all previous results and increments uploader nonce
    at.button(key="clear_session_btn").click().run()
    assert not at.exception
    assert at.session_state["parsed_resume"] is None
    assert at.session_state["skills_result"] is None
    assert at.session_state["quality_report"] is None
    assert at.session_state["all_recommendations"] is None
    assert at.session_state["skill_gaps"] is None
    assert at.session_state["jd_match_result"] is None
    assert at.session_state["guidance_result"] is None
    assert at.session_state["uploader_nonce"] == 1


def test_upload_flow_and_replacement_clears_stale_results() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    resume_a = (
        "Casey Rivera\ncasey@example.com\nhttps://github.com/casey\n"
        "Summary\nPython FastAPI and SQL developer.\n"
        "Experience\n- Built 3 FastAPI services and PostgreSQL schemas.\n"
        "Education\nB.S. Computer Science\n"
        "Skills\nPython, FastAPI, SQL, PostgreSQL, Docker, Git\n"
    ).encode("utf-8")

    # Upload resume A (triggers rerun enabling Analyze button), then analyze
    at.file_uploader[0].upload("resume_a.txt", resume_a).run()
    at.button(key="analyze_uploaded_btn").click().run()
    assert not at.exception
    assert at.session_state["parsed_resume"].filename == "resume_a.txt"
    assert at.session_state["resume_origin"] == "upload"

    # Replacing with a different uploaded file clears stale resume_a results immediately
    resume_b = (
        "Taylor Kim\ntaylor@example.com\n"
        "Summary\nCybersecurity analyst skilled in SIEM, Linux, Network Security, Python.\n"
        "Experience\n- Triaged 50+ security alerts weekly in Splunk.\n"
        "Education\nB.S. Cybersecurity\n"
    ).encode("utf-8")
    at.file_uploader[0].upload("resume_b.txt", resume_b).run()
    assert not at.exception
    assert at.session_state["parsed_resume"] is None
    assert at.session_state["quality_report"] is None

    # Analyzing resume_b populates fresh results
    at.button(key="analyze_uploaded_btn").click().run()
    assert not at.exception
    assert at.session_state["parsed_resume"].filename == "resume_b.txt"

    # Uploading a corrupted/empty resume and clicking Analyze clears stale resume_b results and shows error
    at.file_uploader[0].upload("broken.txt", b"short").run()
    at.button(key="analyze_uploaded_btn").click().run()
    assert not at.exception
    assert at.session_state["parsed_resume"] is None
    assert len(at.error) >= 1
