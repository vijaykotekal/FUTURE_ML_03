"""Unit tests for Phase 2 database schema, constraints, and repository queries."""

from __future__ import annotations

import json
import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from config.scoring_config import ScoringWeights
from database.db import create_db_engine, init_db
from database.models import CandidateSkill, Resume, ScreeningResult, User
from database.repository import (
    add_job_requirement,
    add_recruiter_note,
    create_candidate,
    create_job,
    create_scoring_config,
    create_screening_session,
    find_resume_by_hash,
    get_dashboard_metrics,
    get_default_scoring_config,
    update_candidate_status,
)


@pytest.fixture()
def db_session():
    """Provide an isolated in-memory SQLite database for every test."""
    eng = create_db_engine("sqlite:///:memory:")
    init_db(eng)
    SessionFactory = sessionmaker(bind=eng, autocommit=False, autoflush=False, expire_on_commit=False)
    session = SessionFactory()
    try:
        yield session
    finally:
        session.close()
        eng.dispose()


def test_default_scoring_config_created_and_sums_to_100(db_session):
    cfg = get_default_scoring_config(db_session)
    assert cfg.is_default is True
    total = cfg.skill_weight + cfg.similarity_weight + cfg.experience_weight + cfg.education_weight
    assert abs(total - 100.0) < 1e-6


def test_invalid_scoring_weights_rejected():
    bad = ScoringWeights(skill_weight=60, similarity_weight=30, experience_weight=10, education_weight=10)
    with pytest.raises(ValueError, match="100%"):
        bad.validate()


def test_scoring_config_db_constraint_enforced(db_session):
    bad_cfg = create_scoring_config(
        db_session,
        name="Valid Custom",
        weights=ScoringWeights(skill_weight=40, similarity_weight=40, experience_weight=10, education_weight=10),
    )
    assert bad_cfg.id is not None

    from database.models import ScoringConfiguration

    invalid = ScoringConfiguration(
        name="Invalid Sum",
        skill_weight=80,
        similarity_weight=40,
        experience_weight=10,
        education_weight=10,
        mandatory_skill_share=75,
        preferred_skill_share=25,
    )
    db_session.add(invalid)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_empty_database_dashboard_returns_real_zeros(db_session):
    metrics = get_dashboard_metrics(db_session)
    assert metrics["total_resumes"] == 0
    assert metrics["processed_resumes"] == 0
    assert metrics["failed_resumes"] == 0
    assert metrics["active_jobs"] == 0
    assert metrics["candidates_screened"] == 0
    assert metrics["shortlisted_candidates"] == 0
    assert metrics["average_matching_score"] is None
    assert metrics["skill_distribution"] == []


def test_job_candidate_resume_screening_and_metrics_flow(db_session):
    user = User(
        username="rec1",
        email="rec1@example.com",
        full_name="Test Recruiter",
        password_hash="hashed-placeholder-for-db-test",
        role="recruiter",
    )
    db_session.add(user)
    db_session.flush()

    job = create_job(
        db_session,
        title="Python ML Engineer",
        description="Looking for Python, Scikit-learn, and SQL.",
        department="AI",
        min_experience_years=1.0,
        preferred_education="BTech",
        created_by=user.id,
    )
    add_job_requirement(db_session, job.id, "Python", "mandatory", 2.0, "manual")
    add_job_requirement(db_session, job.id, "SQL", "preferred", 1.0, "extracted")

    cand = create_candidate(db_session, full_name=None, email="c1@example.com", total_experience_years=2.0)
    resume = Resume(
        candidate_id=cand.id,
        original_filename="c1.pdf",
        file_type=".pdf",
        file_size_bytes=12345,
        sha256_hash="a" * 64,
        page_count=1,
        extraction_status="success",
        raw_text="Experienced in Python and Scikit-learn.",
    )
    db_session.add(resume)
    db_session.flush()

    # Duplicate hash detection works
    assert find_resume_by_hash(db_session, "a" * 64).id == resume.id
    assert find_resume_by_hash(db_session, "b" * 64) is None

    db_session.add(
        CandidateSkill(
            candidate_id=cand.id,
            resume_id=resume.id,
            skill_name="Python",
            normalized_key="python",
            category="Programming Language",
            evidence_sentence="Experienced in Python and Scikit-learn.",
            page_number=1,
            verification_status="Verified from resume text",
            confidence=0.95,
        )
    )

    cfg = get_default_scoring_config(db_session)
    scr_session = create_screening_session(
        db_session,
        job=job,
        weights_snapshot={"skill_weight": cfg.skill_weight},
        requirements_snapshot=[{"skill": "Python", "type": "mandatory"}],
        scoring_config_id=cfg.id,
        created_by=user.id,
    )

    result = ScreeningResult(
        session_id=scr_session.id,
        candidate_id=cand.id,
        resume_id=resume.id,
        final_score=78.5,
        skill_score=80.0,
        similarity_score=70.0,
        experience_score=100.0,
        education_score=None,
        experience_available=True,
        education_available=False,
        rank=1,
        matched_mandatory_json=json.dumps(["Python"]),
    )
    db_session.add(result)
    db_session.flush()

    update_candidate_status(db_session, cand.id, "Shortlisted", job.id, user.id, "Strong ML fit")
    add_recruiter_note(db_session, cand.id, "Schedule technical round", job.id, user.id)
    db_session.commit()

    metrics = get_dashboard_metrics(db_session)
    assert metrics["total_resumes"] == 1
    assert metrics["processed_resumes"] == 1
    assert metrics["active_jobs"] == 1
    assert metrics["candidates_screened"] == 1
    assert metrics["shortlisted_candidates"] == 1
    assert metrics["average_matching_score"] == 78.5
    assert metrics["skill_distribution"] == [{"skill": "Python", "count": 1}]
    assert len(metrics["recent_activities"]) >= 3


def test_score_bounds_constraint_enforced(db_session):
    job = create_job(db_session, "Role", "Desc")
    cand = create_candidate(db_session)
    resume = Resume(
        candidate_id=cand.id,
        original_filename="r.txt",
        file_type=".txt",
        file_size_bytes=50,
        sha256_hash="c" * 64,
        extraction_status="success",
    )
    db_session.add(resume)
    db_session.flush()

    scr = create_screening_session(db_session, job, {}, [])
    bad_result = ScreeningResult(
        session_id=scr.id,
        candidate_id=cand.id,
        resume_id=resume.id,
        final_score=150.0,  # Invalid: > 100
        skill_score=50.0,
        similarity_score=50.0,
        rank=1,
    )
    db_session.add(bad_result)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()
