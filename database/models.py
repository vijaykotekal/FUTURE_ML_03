"""SQLAlchemy 2.x ORM models for HireSense AI.

Tables (14 normalized entities):
1.  users                     - Admin & Recruiter accounts (password hashes only)
2.  jobs                      - Versioned job descriptions
3.  job_requirements          - Mandatory & preferred skills per job
4.  candidates                - Candidate master records
5.  resumes                   - Uploaded resume files & extraction metadata
6.  resume_versions           - Snapshots for side-by-side version comparison
7.  extracted_skills          - Canonical skill dictionary
8.  candidate_skills          - Skills extracted per resume with evidence & status
9.  scoring_configurations    - Configurable weighted scoring presets (sum = 100%)
10. screening_sessions        - Immutable snapshots for reproducible screening runs
11. screening_results         - Per-candidate scores, gaps, explanations & rank
12. recruiter_notes           - Human reviewer notes per candidate/job
13. candidate_status_history  - Status transition trail (human decision-making)
14. audit_logs                - Security, fairness & criteria change audit trail
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="recruiter")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    __table_args__ = (
        CheckConstraint("role IN ('admin', 'recruiter')", name="ck_user_role"),
    )

    jobs_created: Mapped[list["Job"]] = relationship(back_populates="creator")
    notes: Mapped[list["RecruiterNote"]] = relationship(back_populates="author")


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    department: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    min_experience_years: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    preferred_education: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    source_dataset_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    created_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )

    creator: Mapped[Optional["User"]] = relationship(back_populates="jobs_created")
    requirements: Mapped[list["JobRequirement"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )
    screening_sessions: Mapped[list["ScreeningSession"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class JobRequirement(Base):
    __tablename__ = "job_requirements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[int] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    skill_name: Mapped[str] = mapped_column(String(150), nullable=False)
    normalized_key: Mapped[str] = mapped_column(String(150), nullable=False, index=True)
    requirement_type: Mapped[str] = mapped_column(String(20), nullable=False, default="mandatory")
    importance_weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    source: Mapped[str] = mapped_column(String(20), nullable=False, default="manual")
    source_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    __table_args__ = (
        CheckConstraint(
            "requirement_type IN ('mandatory', 'preferred')", name="ck_job_req_type"
        ),
        CheckConstraint("importance_weight > 0", name="ck_job_req_weight_pos"),
        UniqueConstraint("job_id", "normalized_key", name="uq_job_skill"),
    )

    job: Mapped["Job"] = relationship(back_populates="requirements")


class Candidate(Base):
    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    full_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    phone: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    education_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    highest_degree: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    university: Mapped[Optional[str]] = mapped_column(String(250), nullable=True)
    total_experience_years: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    experience_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    current_status: Mapped[str] = mapped_column(String(40), nullable=False, default="New")
    source_category: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )

    resumes: Mapped[list["Resume"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )
    versions: Mapped[list["ResumeVersion"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )
    skills: Mapped[list["CandidateSkill"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )
    notes: Mapped[list["RecruiterNote"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )
    status_history: Mapped[list["CandidateStatusHistory"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )


class Resume(Base):
    __tablename__ = "resumes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), nullable=True, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    file_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    extraction_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="pending", index=True
    )
    extraction_method: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    extraction_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_scanned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    duplicate_of_resume_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True
    )
    raw_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pages_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    parsed_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    extraction_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    uploaded_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    __table_args__ = (
        CheckConstraint(
            "extraction_status IN ('pending', 'success', 'failed', 'duplicate')",
            name="ck_resume_extraction_status",
        ),
        CheckConstraint(
            "extraction_confidence IS NULL OR "
            "(extraction_confidence >= 0 AND extraction_confidence <= 100)",
            name="ck_resume_confidence_range",
        ),
    )

    candidate: Mapped[Optional["Candidate"]] = relationship(back_populates="resumes")
    skills: Mapped[list["CandidateSkill"]] = relationship(
        back_populates="resume", cascade="all, delete-orphan"
    )
    versions: Mapped[list["ResumeVersion"]] = relationship(
        back_populates="resume", cascade="all, delete-orphan"
    )


class ResumeVersion(Base):
    __tablename__ = "resume_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    resume_id: Mapped[int] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    raw_text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    parsed_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    __table_args__ = (
        UniqueConstraint("candidate_id", "version_number", name="uq_candidate_version"),
    )

    candidate: Mapped["Candidate"] = relationship(back_populates="versions")
    resume: Mapped["Resume"] = relationship(back_populates="versions")


class ExtractedSkill(Base):
    """Canonical skill taxonomy table (seeded from curated dict + optional O*NET)."""

    __tablename__ = "extracted_skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    skill_name: Mapped[str] = mapped_column(String(150), nullable=False)
    normalized_key: Mapped[str] = mapped_column(String(150), unique=True, nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(80), nullable=False, default="Technical")
    source_dictionary: Mapped[str] = mapped_column(String(80), nullable=False, default="curated")

    candidate_links: Mapped[list["CandidateSkill"]] = relationship(back_populates="skill")


class CandidateSkill(Base):
    __tablename__ = "candidate_skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    resume_id: Mapped[int] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    skill_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("extracted_skills.id", ondelete="SET NULL"), nullable=True
    )
    skill_name: Mapped[str] = mapped_column(String(150), nullable=False)
    normalized_key: Mapped[str] = mapped_column(String(150), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(80), nullable=False, default="Technical")
    evidence_sentence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    mention_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    verification_status: Mapped[str] = mapped_column(
        String(60), nullable=False, default="Requires manual verification"
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    is_manual_override: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (
        UniqueConstraint("resume_id", "normalized_key", name="uq_resume_skill"),
    )

    candidate: Mapped["Candidate"] = relationship(back_populates="skills")
    resume: Mapped["Resume"] = relationship(back_populates="skills")
    skill: Mapped[Optional["ExtractedSkill"]] = relationship(back_populates="candidate_links")


class ScoringConfiguration(Base):
    __tablename__ = "scoring_configurations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    skill_weight: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)
    similarity_weight: Mapped[float] = mapped_column(Float, nullable=False, default=30.0)
    experience_weight: Mapped[float] = mapped_column(Float, nullable=False, default=10.0)
    education_weight: Mapped[float] = mapped_column(Float, nullable=False, default=10.0)
    mandatory_skill_share: Mapped[float] = mapped_column(Float, nullable=False, default=75.0)
    preferred_skill_share: Mapped[float] = mapped_column(Float, nullable=False, default=25.0)
    is_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    __table_args__ = (
        CheckConstraint(
            "ABS((skill_weight + similarity_weight + experience_weight + education_weight) - 100.0) < 0.05",
            name="ck_scoring_weights_sum_100",
        ),
        CheckConstraint(
            "ABS((mandatory_skill_share + preferred_skill_share) - 100.0) < 0.05",
            name="ck_skill_shares_sum_100",
        ),
    )


class ScreeningSession(Base):
    """Immutable snapshot of a screening run for full reproducibility."""

    __tablename__ = "screening_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    job_id: Mapped[int] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    scoring_config_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("scoring_configurations.id", ondelete="SET NULL"), nullable=True
    )
    weights_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    requirements_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    algorithm_version: Mapped[str] = mapped_column(String(50), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    job: Mapped["Job"] = relationship(back_populates="screening_sessions")
    results: Mapped[list["ScreeningResult"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class ScreeningResult(Base):
    __tablename__ = "screening_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("screening_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    resume_id: Mapped[int] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False
    )
    resume_version_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("resume_versions.id", ondelete="SET NULL"), nullable=True
    )
    final_score: Mapped[float] = mapped_column(Float, nullable=False)
    skill_score: Mapped[float] = mapped_column(Float, nullable=False)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    experience_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    education_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    experience_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    education_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    matched_mandatory_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    missing_mandatory_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    matched_preferred_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    missing_preferred_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    additional_skills_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    explanation_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    fairness_flags_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    __table_args__ = (
        CheckConstraint("final_score >= 0 AND final_score <= 100", name="ck_final_score_bounds"),
        CheckConstraint("skill_score >= 0 AND skill_score <= 100", name="ck_skill_score_bounds"),
        CheckConstraint(
            "similarity_score >= 0 AND similarity_score <= 100",
            name="ck_sim_score_bounds",
        ),
        UniqueConstraint("session_id", "candidate_id", name="uq_session_candidate"),
    )

    session: Mapped["ScreeningSession"] = relationship(back_populates="results")


class RecruiterNote(Base):
    __tablename__ = "recruiter_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("jobs.id", ondelete="SET NULL"), nullable=True
    )
    author_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    note_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    candidate: Mapped["Candidate"] = relationship(back_populates="notes")
    author: Mapped[Optional["User"]] = relationship(back_populates="notes")


class CandidateStatusHistory(Base):
    __tablename__ = "candidate_status_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("jobs.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    changed_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    candidate: Mapped["Candidate"] = relationship(back_populates="status_history")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    action: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(60), nullable=False)
    entity_id: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


Index("ix_audit_entity", AuditLog.entity_type, AuditLog.entity_id)
