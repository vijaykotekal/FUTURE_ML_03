"""Unit tests for Phase 5 job description parsing and safe Kaggle chunked import."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import sessionmaker

from config.settings import KAGGLE_JOB_DESC_CSV
from database.db import create_db_engine, init_db
from modules.job_parser import (
    create_job_from_parsed,
    parse_job_description,
    sample_kaggle_jobs,
    update_job_and_bump_version,
)


@pytest.fixture()
def db_session():
    eng = create_db_engine("sqlite:///:memory:")
    init_db(eng)
    SessionFactory = sessionmaker(bind=eng, autocommit=False, autoflush=False, expire_on_commit=False)
    session = SessionFactory()
    try:
        yield session
    finally:
        session.close()
        eng.dispose()


def test_mandatory_vs_preferred_skill_classification():
    jd = (
        "Requirements\n"
        "Strong proficiency in Python, SQL, and Scikit-learn.\n"
        "Must have hands-on experience with Docker and REST API development.\n"
        "Nice to Have\n"
        "Familiarity with AWS, Kubernetes, and Terraform is a plus.\n"
    )
    parsed = parse_job_description("Machine Learning Engineer", jd)
    mand_names = {r.skill_name for r in parsed.mandatory_skills}
    pref_names = {r.skill_name for r in parsed.preferred_skills}

    assert {"Python", "SQL", "Scikit-learn", "Docker", "REST API"}.issubset(mand_names)
    assert {"AWS", "Kubernetes", "Terraform"}.issubset(pref_names)
    assert mand_names.isdisjoint(pref_names)


def test_mandatory_overrides_preferred_when_skill_in_both():
    jd = (
        "Nice to have: Python familiarity.\n"
        "Requirements: Must have strong proficiency in Python for production APIs."
    )
    parsed = parse_job_description("Backend Engineer", jd)
    mand = {r.skill_name for r in parsed.mandatory_skills}
    pref = {r.skill_name for r in parsed.preferred_skills}
    assert "Python" in mand
    assert "Python" not in pref


def test_experience_and_education_extraction():
    jd = "Looking for 3-5 years of experience in backend systems. B.Tech or M.Tech preferred."
    parsed = parse_job_description("Software Engineer", jd)
    assert parsed.min_experience_years == 3.0
    assert parsed.max_experience_years == 5.0
    assert parsed.preferred_education in ("B.Tech", "M.Tech")

    fresher_jd = "Entry-level fresher role for Python developers."
    parsed_fresher = parse_job_description("Junior Dev", fresher_jd)
    assert parsed_fresher.min_experience_years == 0.0
    assert parsed_fresher.preferred_education is None


def test_ambiguity_detection_flags_mismatch_and_buzzwords():
    jd = "Seeking a rockstar ninja with 7+ years of experience in Python."
    parsed = parse_job_description("Junior Data Science Intern", jd)
    joined = " ".join(parsed.ambiguity_flags).lower()
    assert "mismatch" in joined
    assert "buzzword" in joined


def test_job_persistence_and_version_bump(db_session):
    jd = "Requirements: Python, PostgreSQL, FastAPI. Minimum 2 years of experience."
    parsed = parse_job_description("API Developer", jd)
    job = create_job_from_parsed(db_session, parsed, department="Engineering")
    db_session.commit()

    assert job.version == 1
    assert len(job.requirements) >= 3

    updated = update_job_and_bump_version(
        db_session,
        job.id,
        title="Senior API Developer",
        min_experience_years=4.0,
    )
    db_session.commit()
    assert updated.version == 2
    assert updated.title == "Senior API Developer"
    assert updated.min_experience_years == 4.0


def test_kaggle_job_descriptions_chunked_import_strips_preference():
    if not KAGGLE_JOB_DESC_CSV or not KAGGLE_JOB_DESC_CSV.exists():
        pytest.skip("Kaggle job_descriptions.csv not available.")
    jobs = sample_kaggle_jobs(limit=5, keyword_filter="Python", chunk_size=1000, max_chunks=3)
    assert len(jobs) >= 1
    first = jobs[0]["parsed"]
    assert "Preference" in first.stripped_sensitive_fields
    assert first.title
    assert len(first.description) > 20
