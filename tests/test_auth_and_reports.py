"""Unit tests for Phase 11-12 Argon2 authentication and ReportLab PDF generation."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import sessionmaker

from database.db import create_db_engine, init_db
from modules.report_generator import generate_candidate_decision_pdf
from services.auth_service import (
    authenticate_user,
    create_user,
    has_any_user,
    hash_password,
    verify_password,
)


def test_argon2_password_hashing_never_stores_plaintext():
    hashed = hash_password("StrongPass!123")
    assert "StrongPass!123" not in hashed
    assert hashed.startswith("$argon2")
    assert verify_password("StrongPass!123", hashed) is True
    assert verify_password("WrongPass!123", hashed) is False


def test_user_creation_login_and_duplicate_rejection():
    eng = create_db_engine("sqlite:///:memory:")
    init_db(eng)
    SessionFactory = sessionmaker(bind=eng, autocommit=False, autoflush=False, expire_on_commit=False)
    session = SessionFactory()
    try:
        assert has_any_user(session) is False
        admin = create_user(session, "admin", "admin@hiresense.local", "Admin User", "SecurePass123", role="admin")
        session.commit()
        assert has_any_user(session) is True
        assert admin.role == "admin"

        # Login by username or email works
        assert authenticate_user(session, "admin", "SecurePass123") is not None
        assert authenticate_user(session, "admin@hiresense.local", "SecurePass123") is not None
        assert authenticate_user(session, "admin", "badpassword") is None

        # Duplicate rejected
        with pytest.raises(ValueError, match="already exists"):
            create_user(session, "admin", "other@example.com", "Other", "SecurePass123")

        # Short password rejected
        with pytest.raises(ValueError, match="8 characters"):
            create_user(session, "rec2", "rec2@example.com", "Rec Two", "short")
    finally:
        session.close()
        eng.dispose()


def test_pdf_decision_report_generates_valid_pdf_bytes():
    pdf_bytes = generate_candidate_decision_pdf(
        candidate_code="CND-12345678",
        display_name="Priya Sharma",
        job_title="ML Engineer",
        department="AI",
        resume_filename="priya.pdf",
        rank=1,
        final_score=84.5,
        skill_score=88.0,
        similarity_score=76.0,
        experience_score=100.0,
        education_score=100.0,
        experience_years=3.0,
        highest_degree="B.Tech",
        matched_mandatory=["Python", "SQL", "Scikit-learn"],
        missing_mandatory=["Docker"],
        matched_preferred=["AWS"],
        missing_preferred=[],
        additional_skills=["Git", "Pandas"],
        explanation_reasons=["Matched 3/4 mandatory skills."],
        evidence_records=[
            {
                "skill_name": "Python",
                "verification_status": "Verified from resume text",
                "page_number": 1,
                "evidence_sentence": "Built ML pipelines using Python and Scikit-learn.",
            }
        ],
        uncertainty_flags=[
            {
                "category": "Single-Mention Skill",
                "label": "Requires manual verification",
                "detail": "'AWS' appears once without clear project context.",
            }
        ],
        effective_weights={"skills": 50.0, "similarity": 30.0, "experience": 10.0, "education": 10.0},
        session_code="SCR-TEST0001",
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2000
