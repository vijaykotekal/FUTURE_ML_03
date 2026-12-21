"""Screening orchestration service connecting NLP, scoring, ranking & SQLite."""

from __future__ import annotations

import json
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from config.scoring_config import ScoringWeights
from database.models import (
    Candidate,
    CandidateSkill,
    Job,
    Resume,
    ResumeVersion,
    ScreeningResult,
    ScreeningSession,
)
from database.repository import (
    create_screening_session,
    get_default_scoring_config,
    list_jobs,
)
from modules.ranking_engine import RankedCandidate, rank_candidates
from modules.scoring_engine import RequirementItem, compute_weighted_score
from modules.similarity_engine import compute_batch_similarity


def _weights_from_db_config(session: Session, scoring_config_id: int | None = None) -> tuple[ScoringWeights, int | None]:
    if scoring_config_id is not None:
        from database.models import ScoringConfiguration

        cfg = session.get(ScoringConfiguration, scoring_config_id)
        if cfg is None:
            raise ValueError(f"Scoring configuration ID {scoring_config_id} not found.")
    else:
        cfg = get_default_scoring_config(session)

    weights = ScoringWeights(
        skill_weight=cfg.skill_weight,
        similarity_weight=cfg.similarity_weight,
        experience_weight=cfg.experience_weight,
        education_weight=cfg.education_weight,
        mandatory_skill_share=cfg.mandatory_skill_share,
        preferred_skill_share=cfg.preferred_skill_share,
    )
    weights.validate()
    return weights, cfg.id


def _latest_resumes_for_candidates(
    session: Session,
    candidate_ids: Sequence[int] | None = None,
) -> list[tuple[Candidate, Resume]]:
    """Fetch the latest successful non-duplicate resume for each eligible candidate."""
    stmt = (
        select(Candidate, Resume)
        .join(Resume, Resume.candidate_id == Candidate.id)
        .where(
            Resume.extraction_status == "success",
            Resume.is_duplicate.is_(False),
            Resume.raw_text.is_not(None),
        )
        .order_by(Candidate.id.asc(), Resume.uploaded_at.desc(), Resume.id.desc())
    )
    if candidate_ids is not None:
        stmt = stmt.where(Candidate.id.in_(list(candidate_ids)))

    rows = session.execute(stmt).all()
    latest: dict[int, tuple[Candidate, Resume]] = {}
    for cand, res in rows:
        if cand.id not in latest:
            latest[cand.id] = (cand, res)
    return list(latest.values())


def run_screening_session(
    session: Session,
    job_id: int,
    weights: ScoringWeights | None = None,
    scoring_config_id: int | None = None,
    candidate_ids: Sequence[int] | None = None,
    created_by: int | None = None,
    notes: str | None = None,
) -> tuple[ScreeningSession, list[RankedCandidate]]:
    """Execute a complete reproducible screening run and persist results to SQLite."""
    job = session.get(Job, job_id)
    if job is None:
        raise ValueError(f"Job ID {job_id} not found.")

    if weights is not None:
        weights.validate()
        active_weights = weights
        cfg_id = scoring_config_id
    else:
        active_weights, cfg_id = _weights_from_db_config(session, scoring_config_id)

    req_items = [
        RequirementItem(
            skill_name=r.skill_name,
            normalized_key=r.normalized_key,
            requirement_type=r.requirement_type,
            importance_weight=r.importance_weight,
        )
        for r in job.requirements
    ]
    req_snapshot = [
        {
            "skill_name": r.skill_name,
            "requirement_type": r.requirement_type,
            "importance_weight": r.importance_weight,
        }
        for r in job.requirements
    ]

    scr_session = create_screening_session(
        session=session,
        job=job,
        weights_snapshot=active_weights.to_dict(),
        requirements_snapshot=req_snapshot,
        scoring_config_id=cfg_id,
        created_by=created_by,
        notes=notes,
    )

    pairs = _latest_resumes_for_candidates(session, candidate_ids=candidate_ids)
    if not pairs:
        return scr_session, []

    # Build combined JD text including explicit skill names for TF-IDF vectorization
    jd_text = f"{job.title}\n{job.description}\n" + " ".join(r.skill_name for r in job.requirements)
    resume_texts = [res.raw_text or "" for _, res in pairs]
    # Mask personal identifiers (name/email/phone) before vectorizing for fairness
    sensitive_terms = [
        [t for t in (cand.full_name, cand.email, cand.phone) if t]
        for cand, _ in pairs
    ]

    sim_results = compute_batch_similarity(
        job_text=jd_text,
        resume_texts=resume_texts,
        sensitive_terms_per_resume=sensitive_terms,
    )

    unranked: list[RankedCandidate] = []
    temp_meta: dict[int, tuple[int | None, str, str]] = {}

    for (cand, res), sim in zip(pairs, sim_results):
        cand_skills_rows = session.execute(
            select(CandidateSkill).where(CandidateSkill.resume_id == res.id)
        ).scalars().all()
        skill_names = [cs.skill_name for cs in cand_skills_rows]

        breakdown = compute_weighted_score(
            candidate_skills=skill_names,
            job_requirements=req_items,
            similarity_score=sim.similarity_score,
            candidate_experience_years=cand.total_experience_years,
            job_min_experience_years=job.min_experience_years,
            candidate_degree=cand.highest_degree,
            job_preferred_education=job.preferred_education,
            weights=active_weights,
        )

        # Look up matching ResumeVersion ID for session reproducibility
        ver = session.execute(
            select(ResumeVersion)
            .where(ResumeVersion.resume_id == res.id)
            .order_by(ResumeVersion.version_number.desc())
        ).scalars().first()

        explanation_payload = {
            "reasons": breakdown.explanation_reasons,
            "shared_terms": sim.shared_terms,
            "similarity_note": sim.note,
            "configured_weights": breakdown.configured_weights,
            "effective_weights": breakdown.effective_weights,
            "unavailable_components": breakdown.unavailable_components,
            "mandatory_coverage_pct": breakdown.mandatory_coverage_pct,
            "preferred_coverage_pct": breakdown.preferred_coverage_pct,
        }
        temp_meta[cand.id] = (ver.id if ver else None, json.dumps(explanation_payload), json.dumps([]))

        unranked.append(
            RankedCandidate(
                rank=0,
                candidate_id=cand.id,
                candidate_code=cand.candidate_code,
                display_name=cand.full_name or cand.candidate_code,
                resume_id=res.id,
                resume_filename=res.original_filename,
                final_score=breakdown.final_score,
                skill_score=breakdown.skill_score,
                similarity_score=breakdown.similarity_score,
                experience_score=breakdown.experience_score,
                education_score=breakdown.education_score,
                experience_available=breakdown.experience_available,
                education_available=breakdown.education_available,
                mandatory_coverage_pct=breakdown.mandatory_coverage_pct,
                preferred_coverage_pct=breakdown.preferred_coverage_pct,
                matched_mandatory=breakdown.matched_mandatory,
                missing_mandatory=breakdown.missing_mandatory,
                matched_preferred=breakdown.matched_preferred,
                missing_preferred=breakdown.missing_preferred,
                additional_skills=breakdown.additional_skills,
                experience_years=cand.total_experience_years,
                highest_degree=cand.highest_degree,
                screening_status=cand.current_status,
                shared_terms=sim.shared_terms,
                explanation_reasons=breakdown.explanation_reasons,
                effective_weights=breakdown.effective_weights,
                unavailable_components=breakdown.unavailable_components,
            )
        )

    ranked = rank_candidates(unranked)

    for rc in ranked:
        ver_id, expl_json, fairness_json = temp_meta[rc.candidate_id]
        session.add(
            ScreeningResult(
                session_id=scr_session.id,
                candidate_id=rc.candidate_id,
                resume_id=rc.resume_id,
                resume_version_id=ver_id,
                final_score=rc.final_score,
                skill_score=rc.skill_score,
                similarity_score=rc.similarity_score,
                experience_score=rc.experience_score,
                education_score=rc.education_score,
                experience_available=rc.experience_available,
                education_available=rc.education_available,
                rank=rc.rank,
                matched_mandatory_json=json.dumps(rc.matched_mandatory),
                missing_mandatory_json=json.dumps(rc.missing_mandatory),
                matched_preferred_json=json.dumps(rc.matched_preferred),
                missing_preferred_json=json.dumps(rc.missing_preferred),
                additional_skills_json=json.dumps(rc.additional_skills),
                explanation_json=expl_json,
                fairness_flags_json=fairness_json,
            )
        )
    session.flush()
    return scr_session, ranked


def get_session_rankings(session: Session, session_id: int) -> list[RankedCandidate]:
    """Reconstruct saved rankings directly from SQLite (reproducible history)."""
    rows = session.execute(
        select(ScreeningResult, Candidate, Resume)
        .join(Candidate, Candidate.id == ScreeningResult.candidate_id)
        .join(Resume, Resume.id == ScreeningResult.resume_id)
        .where(ScreeningResult.session_id == session_id)
        .order_by(ScreeningResult.rank.asc())
    ).all()

    ranked: list[RankedCandidate] = []
    for res_row, cand, resume in rows:
        expl = json.loads(res_row.explanation_json or "{}")
        ranked.append(
            RankedCandidate(
                rank=res_row.rank,
                candidate_id=cand.id,
                candidate_code=cand.candidate_code,
                display_name=cand.full_name or cand.candidate_code,
                resume_id=resume.id,
                resume_filename=resume.original_filename,
                final_score=res_row.final_score,
                skill_score=res_row.skill_score,
                similarity_score=res_row.similarity_score,
                experience_score=res_row.experience_score,
                education_score=res_row.education_score,
                experience_available=res_row.experience_available,
                education_available=res_row.education_available,
                mandatory_coverage_pct=expl.get("mandatory_coverage_pct"),
                preferred_coverage_pct=expl.get("preferred_coverage_pct"),
                matched_mandatory=json.loads(res_row.matched_mandatory_json or "[]"),
                missing_mandatory=json.loads(res_row.missing_mandatory_json or "[]"),
                matched_preferred=json.loads(res_row.matched_preferred_json or "[]"),
                missing_preferred=json.loads(res_row.missing_preferred_json or "[]"),
                additional_skills=json.loads(res_row.additional_skills_json or "[]"),
                experience_years=cand.total_experience_years,
                highest_degree=cand.highest_degree,
                screening_status=cand.current_status,
                shared_terms=expl.get("shared_terms", []),
                explanation_reasons=expl.get("reasons", []),
                effective_weights=expl.get("effective_weights", {}),
                unavailable_components=expl.get("unavailable_components", []),
                fairness_flags=json.loads(res_row.fairness_flags_json or "[]"),
            )
        )
    return ranked


def evaluate_candidate_across_jobs(
    session: Session,
    candidate_id: int,
    weights: ScoringWeights | None = None,
) -> list[dict[str, Any]]:
    """Feature 5: Score one candidate against ALL active jobs using the same resume."""
    cand = session.get(Candidate, candidate_id)
    if cand is None:
        raise ValueError(f"Candidate ID {candidate_id} not found.")

    pairs = _latest_resumes_for_candidates(session, candidate_ids=[candidate_id])
    if not pairs:
        return []
    _, resume = pairs[0]

    skill_names = [
        cs.skill_name
        for cs in session.execute(
            select(CandidateSkill).where(CandidateSkill.resume_id == resume.id)
        ).scalars().all()
    ]
    active_weights = weights if weights is not None else _weights_from_db_config(session)[0]
    sensitive = [t for t in (cand.full_name, cand.email, cand.phone) if t]

    jobs = list_jobs(session, active_only=True)
    matches: list[dict[str, Any]] = []
    for job in jobs:
        req_items = [
            RequirementItem(
                skill_name=r.skill_name,
                normalized_key=r.normalized_key,
                requirement_type=r.requirement_type,
                importance_weight=r.importance_weight,
            )
            for r in job.requirements
        ]
        jd_text = f"{job.title}\n{job.description}\n" + " ".join(r.skill_name for r in job.requirements)
        sim = compute_batch_similarity(jd_text, [resume.raw_text or ""], [sensitive])[0]
        bd = compute_weighted_score(
            candidate_skills=skill_names,
            job_requirements=req_items,
            similarity_score=sim.similarity_score,
            candidate_experience_years=cand.total_experience_years,
            job_min_experience_years=job.min_experience_years,
            candidate_degree=cand.highest_degree,
            job_preferred_education=job.preferred_education,
            weights=active_weights,
        )
        matches.append(
            {
                "job_id": job.id,
                "job_title": job.title,
                "department": job.department,
                "final_score": bd.final_score,
                "skill_score": bd.skill_score,
                "similarity_score": bd.similarity_score,
                "matched_mandatory": bd.matched_mandatory,
                "missing_mandatory": bd.missing_mandatory,
                "matched_preferred": bd.matched_preferred,
                "missing_preferred": bd.missing_preferred,
                "explanation_reasons": bd.explanation_reasons,
            }
        )

    matches.sort(key=lambda m: (-m["final_score"], -m["skill_score"], m["job_title"].lower()))
    return matches
