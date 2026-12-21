"""Data access repository for HireSense AI (real DB queries only)."""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from config.scoring_config import ScoringWeights
from config.settings import ALGORITHM_VERSION, CANDIDATE_STATUSES
from database.models import (
    AuditLog,
    Candidate,
    CandidateSkill,
    CandidateStatusHistory,
    Job,
    JobRequirement,
    RecruiterNote,
    Resume,
    ScoringConfiguration,
    ScreeningResult,
    ScreeningSession,
)


def _generate_code(prefix: str) -> str:
    """Generate a short human-readable unique identifier."""
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


# ---------------------------------------------------------------------------
# Audit Logging
# ---------------------------------------------------------------------------

def log_audit_event(
    session: Session,
    action: str,
    entity_type: str,
    entity_id: str | int | None = None,
    actor_id: int | None = None,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    """Persist an auditable action (criteria edits, uploads, status changes, etc.)."""
    entry = AuditLog(
        actor_id=actor_id,
        action=action,
        entity_type=entity_type,
        entity_id=str(entity_id) if entity_id is not None else None,
        details_json=json.dumps(details or {}, default=str),
    )
    session.add(entry)
    session.flush()
    return entry


# ---------------------------------------------------------------------------
# Jobs & Requirements
# ---------------------------------------------------------------------------

def create_job(
    session: Session,
    title: str,
    description: str,
    department: str | None = None,
    min_experience_years: float | None = None,
    preferred_education: str | None = None,
    created_by: int | None = None,
    source_dataset_id: str | None = None,
) -> Job:
    """Create a new job description record."""
    if not title or not title.strip():
        raise ValueError("Job title cannot be empty.")
    if not description or not description.strip():
        raise ValueError("Job description cannot be empty.")

    job = Job(
        job_code=_generate_code("JOB"),
        title=title.strip(),
        department=department.strip() if department else None,
        description=description.strip(),
        min_experience_years=min_experience_years,
        preferred_education=preferred_education.strip() if preferred_education else None,
        created_by=created_by,
        source_dataset_id=source_dataset_id,
    )
    session.add(job)
    session.flush()
    log_audit_event(session, "job_created", "job", job.id, created_by, {"title": job.title})
    return job


def add_job_requirement(
    session: Session,
    job_id: int,
    skill_name: str,
    requirement_type: str = "mandatory",
    importance_weight: float = 1.0,
    source: str = "manual",
    source_text: str | None = None,
) -> JobRequirement:
    """Add or update a single skill requirement on a job."""
    normalized = skill_name.strip().lower()
    if not normalized:
        raise ValueError("Skill name cannot be empty.")
    if requirement_type not in ("mandatory", "preferred"):
        raise ValueError("requirement_type must be 'mandatory' or 'preferred'.")
    if importance_weight <= 0:
        raise ValueError("importance_weight must be greater than 0.")

    existing = session.execute(
        select(JobRequirement).where(
            JobRequirement.job_id == job_id, JobRequirement.normalized_key == normalized
        )
    ).scalar_one_or_none()
    if existing:
        existing.skill_name = skill_name.strip()
        existing.requirement_type = requirement_type
        existing.importance_weight = importance_weight
        existing.source = source
        existing.source_text = source_text
        session.flush()
        return existing

    req = JobRequirement(
        job_id=job_id,
        skill_name=skill_name.strip(),
        normalized_key=normalized,
        requirement_type=requirement_type,
        importance_weight=importance_weight,
        source=source,
        source_text=source_text,
    )
    session.add(req)
    session.flush()
    return req


def list_jobs(session: Session, active_only: bool = False) -> list[Job]:
    """Return jobs ordered newest first with requirements eagerly loaded."""
    stmt = select(Job).options(selectinload(Job.requirements)).order_by(Job.created_at.desc())
    if active_only:
        stmt = stmt.where(Job.is_active.is_(True))
    return list(session.execute(stmt).scalars().all())


# ---------------------------------------------------------------------------
# Candidates, Resumes & Duplicates
# ---------------------------------------------------------------------------

def find_resume_by_hash(session: Session, sha256_hash: str) -> Resume | None:
    """Return the first non-duplicate resume matching a SHA-256 content hash."""
    return session.execute(
        select(Resume)
        .where(Resume.sha256_hash == sha256_hash, Resume.is_duplicate.is_(False))
        .order_by(Resume.uploaded_at.asc())
    ).scalars().first()


def create_candidate(
    session: Session,
    full_name: str | None = None,
    email: str | None = None,
    phone: str | None = None,
    highest_degree: str | None = None,
    university: str | None = None,
    total_experience_years: float | None = None,
    source_category: str | None = None,
) -> Candidate:
    """Create a new candidate record without fabricating absent fields."""
    candidate = Candidate(
        candidate_code=_generate_code("CND"),
        full_name=full_name.strip() if full_name else None,
        email=email.strip().lower() if email else None,
        phone=phone.strip() if phone else None,
        highest_degree=highest_degree.strip() if highest_degree else None,
        university=university.strip() if university else None,
        total_experience_years=total_experience_years,
        source_category=source_category,
    )
    session.add(candidate)
    session.flush()
    return candidate


def update_candidate_status(
    session: Session,
    candidate_id: int,
    new_status: str,
    job_id: int | None = None,
    changed_by: int | None = None,
    comment: str | None = None,
) -> CandidateStatusHistory:
    """Update a candidate's workflow status and append an audit history entry."""
    if new_status not in CANDIDATE_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Allowed: {CANDIDATE_STATUSES}")
    candidate = session.get(Candidate, candidate_id)
    if candidate is None:
        raise ValueError(f"Candidate ID {candidate_id} not found.")

    old_status = candidate.current_status
    candidate.current_status = new_status
    history = CandidateStatusHistory(
        candidate_id=candidate_id,
        job_id=job_id,
        status=new_status,
        changed_by=changed_by,
        comment=comment,
    )
    session.add(history)
    session.flush()
    log_audit_event(
        session,
        "candidate_status_changed",
        "candidate",
        candidate_id,
        changed_by,
        {"old_status": old_status, "new_status": new_status, "job_id": job_id},
    )
    return history


def add_recruiter_note(
    session: Session,
    candidate_id: int,
    note_text: str,
    job_id: int | None = None,
    author_id: int | None = None,
) -> RecruiterNote:
    """Attach a recruiter note to a candidate."""
    if not note_text or not note_text.strip():
        raise ValueError("Note text cannot be empty.")
    note = RecruiterNote(
        candidate_id=candidate_id,
        job_id=job_id,
        author_id=author_id,
        note_text=note_text.strip(),
    )
    session.add(note)
    session.flush()
    return note


# ---------------------------------------------------------------------------
# Scoring Configs & Reproducible Screening Sessions
# ---------------------------------------------------------------------------

def get_default_scoring_config(session: Session) -> ScoringConfiguration:
    """Fetch the active default scoring configuration."""
    cfg = session.execute(
        select(ScoringConfiguration).where(ScoringConfiguration.is_default.is_(True))
    ).scalar_one_or_none()
    if cfg is None:
        raise RuntimeError("Default scoring configuration is missing. Run init_db() first.")
    return cfg


def create_scoring_config(
    session: Session,
    name: str,
    weights: ScoringWeights,
    created_by: int | None = None,
    set_as_default: bool = False,
) -> ScoringConfiguration:
    """Validate and persist a custom scoring weight configuration."""
    weights.validate()
    if set_as_default:
        current_defaults = session.execute(
            select(ScoringConfiguration).where(ScoringConfiguration.is_default.is_(True))
        ).scalars().all()
        for cfg in current_defaults:
            cfg.is_default = False

    cfg = ScoringConfiguration(
        name=name.strip(),
        skill_weight=weights.skill_weight,
        similarity_weight=weights.similarity_weight,
        experience_weight=weights.experience_weight,
        education_weight=weights.education_weight,
        mandatory_skill_share=weights.mandatory_skill_share,
        preferred_skill_share=weights.preferred_skill_share,
        is_default=set_as_default,
        created_by=created_by,
    )
    session.add(cfg)
    session.flush()
    log_audit_event(
        session,
        "scoring_config_created",
        "scoring_configuration",
        cfg.id,
        created_by,
        {"name": cfg.name, **weights.to_dict()},
    )
    return cfg


def create_screening_session(
    session: Session,
    job: Job,
    weights_snapshot: dict[str, Any],
    requirements_snapshot: list[dict[str, Any]],
    scoring_config_id: int | None = None,
    created_by: int | None = None,
    notes: str | None = None,
) -> ScreeningSession:
    """Create an immutable screening session record for reproducibility."""
    scr_session = ScreeningSession(
        session_code=_generate_code("SCR"),
        job_id=job.id,
        job_version=job.version,
        scoring_config_id=scoring_config_id,
        weights_snapshot_json=json.dumps(weights_snapshot),
        requirements_snapshot_json=json.dumps(requirements_snapshot),
        algorithm_version=ALGORITHM_VERSION,
        notes=notes,
        created_by=created_by,
    )
    session.add(scr_session)
    session.flush()
    log_audit_event(
        session,
        "screening_session_created",
        "screening_session",
        scr_session.id,
        created_by,
        {"job_id": job.id, "job_version": job.version, "algorithm": ALGORITHM_VERSION},
    )
    return scr_session


# ---------------------------------------------------------------------------
# Real-Time Dashboard Metrics (Zero Hardcoded Numbers)
# ---------------------------------------------------------------------------

def get_dashboard_metrics(session: Session) -> dict[str, Any]:
    """Compute live dashboard KPIs strictly from SQLite records."""
    total_resumes = session.scalar(select(func.count(Resume.id))) or 0
    processed_resumes = (
        session.scalar(
            select(func.count(Resume.id)).where(Resume.extraction_status == "success")
        )
        or 0
    )
    failed_resumes = (
        session.scalar(
            select(func.count(Resume.id)).where(Resume.extraction_status == "failed")
        )
        or 0
    )
    duplicate_resumes = (
        session.scalar(select(func.count(Resume.id)).where(Resume.is_duplicate.is_(True))) or 0
    )
    active_jobs = (
        session.scalar(select(func.count(Job.id)).where(Job.is_active.is_(True))) or 0
    )
    candidates_screened = (
        session.scalar(select(func.count(func.distinct(ScreeningResult.candidate_id)))) or 0
    )
    shortlisted = (
        session.scalar(
            select(func.count(Candidate.id)).where(Candidate.current_status == "Shortlisted")
        )
        or 0
    )
    avg_score_raw = session.scalar(select(func.avg(ScreeningResult.final_score)))
    avg_score = round(float(avg_score_raw), 2) if avg_score_raw is not None else None

    top_skills_rows = session.execute(
        select(CandidateSkill.skill_name, func.count(CandidateSkill.id).label("cnt"))
        .group_by(CandidateSkill.skill_name)
        .order_by(func.count(CandidateSkill.id).desc())
        .limit(15)
    ).all()
    skill_distribution = [{"skill": row[0], "count": row[1]} for row in top_skills_rows]

    recent_audit = session.execute(
        select(AuditLog).order_by(AuditLog.created_at.desc()).limit(10)
    ).scalars().all()

    return {
        "total_resumes": total_resumes,
        "processed_resumes": processed_resumes,
        "failed_resumes": failed_resumes,
        "duplicate_resumes": duplicate_resumes,
        "active_jobs": active_jobs,
        "candidates_screened": candidates_screened,
        "shortlisted_candidates": shortlisted,
        "average_matching_score": avg_score,
        "skill_distribution": skill_distribution,
        "recent_activities": [
            {
                "action": log.action,
                "entity_type": log.entity_type,
                "entity_id": log.entity_id,
                "created_at": log.created_at.isoformat() if log.created_at else None,
            }
            for log in recent_audit
        ],
    }
