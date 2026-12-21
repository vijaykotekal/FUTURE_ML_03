"""Service layer orchestrating resume upload, storage, parsing, deduplication & deletion."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from config.settings import UPLOADS_DIR
from database.models import Candidate, CandidateSkill, ExtractedSkill, Resume, ResumeVersion
from database.repository import create_candidate, find_resume_by_hash, log_audit_event
from modules.duplicate_detector import (
    DEFAULT_CONTENT_SIMILARITY_THRESHOLD,
    find_near_duplicate_by_text,
)
from modules.resume_parser import (
    ExtractionResult,
    compute_sha256,
    extract_zip_resumes,
    parse_resume_bytes,
    sanitize_filename,
)
from modules.skill_extractor import extract_resume_profile


@dataclass
class IngestionOutcome:
    """Summary of one uploaded file after validation, parsing, and DB persistence."""

    resume_id: int | None
    candidate_id: int | None
    original_filename: str
    status: str  # 'success' | 'failed' | 'duplicate'
    message: str
    page_count: int = 0
    is_scanned: bool = False
    duplicate_of_resume_id: int | None = None
    duplicate_type: str | None = None
    similarity_score: float = 0.0
    warnings: list[str] | None = None


def _save_upload_safely(filename: str, content: bytes, uploads_dir: Path = UPLOADS_DIR) -> tuple[str, Path]:
    """Store uploaded bytes under a UUID-prefixed safe filename to prevent overwrites."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    stored_name = f"{uuid.uuid4().hex[:12]}_{safe_name}"
    target_path = (uploads_dir / stored_name).resolve()
    # Final defense-in-depth check that target stays inside uploads_dir
    if uploads_dir.resolve() not in target_path.parents:
        raise ValueError("Resolved upload path escapes the configured uploads directory.")
    target_path.write_bytes(content)
    return stored_name, target_path


def _record_failed_result(
    session: Session,
    result: ExtractionResult,
    uploaded_by: int | None = None,
) -> IngestionOutcome:
    """Persist a failed extraction record so dashboard failure counts stay accurate."""
    resume = Resume(
        candidate_id=None,
        original_filename=result.original_filename,
        file_type=result.file_type,
        file_size_bytes=result.file_size_bytes,
        sha256_hash=result.sha256_hash or compute_sha256(result.original_filename.encode("utf-8")),
        page_count=result.page_count,
        extraction_status="failed",
        extraction_method=result.extraction_method,
        extraction_error=result.extraction_error,
        is_scanned=result.is_scanned,
        is_duplicate=False,
        uploaded_by=uploaded_by,
    )
    session.add(resume)
    session.flush()
    log_audit_event(
        session,
        "resume_extraction_failed",
        "resume",
        resume.id,
        uploaded_by,
        {"filename": result.original_filename, "error": result.extraction_error},
    )
    return IngestionOutcome(
        resume_id=resume.id,
        candidate_id=None,
        original_filename=result.original_filename,
        status="failed",
        message=result.extraction_error or "Unknown extraction error.",
        page_count=result.page_count,
        is_scanned=result.is_scanned,
        warnings=result.warnings,
    )


def ingest_resume_bytes(
    session: Session,
    filename: str,
    content: bytes,
    uploaded_by: int | None = None,
    candidate_id: int | None = None,
    uploads_dir: Path = UPLOADS_DIR,
    similarity_threshold: float = DEFAULT_CONTENT_SIMILARITY_THRESHOLD,
    source_category: str | None = None,
    allow_new_version_for_candidate: bool = False,
) -> IngestionOutcome:
    """Validate, parse, deduplicate, save, and register a single resume."""
    safe_name = sanitize_filename(filename)
    file_hash = compute_sha256(content)

    # 1. Exact SHA-256 duplicate check before parsing (fast path)
    if not allow_new_version_for_candidate:
        exact_dup = find_resume_by_hash(session, file_hash)
        if exact_dup is not None:
            dup_record = Resume(
                candidate_id=exact_dup.candidate_id,
                original_filename=safe_name,
                file_type=Path(safe_name).suffix.lower() or exact_dup.file_type,
                file_size_bytes=len(content),
                sha256_hash=file_hash,
                extraction_status="duplicate",
                extraction_error=(
                    f"Exact duplicate (SHA-256 match) of '{exact_dup.original_filename}' "
                    f"(Resume ID #{exact_dup.id})."
                ),
                is_duplicate=True,
                duplicate_of_resume_id=exact_dup.id,
                uploaded_by=uploaded_by,
            )
            session.add(dup_record)
            session.flush()
            log_audit_event(
                session,
                "resume_duplicate_detected",
                "resume",
                dup_record.id,
                uploaded_by,
                {"type": "exact_hash", "matched_resume_id": exact_dup.id, "filename": safe_name},
            )
            return IngestionOutcome(
                resume_id=dup_record.id,
                candidate_id=exact_dup.candidate_id,
                original_filename=safe_name,
                status="duplicate",
                message=dup_record.extraction_error or "Exact duplicate detected.",
                duplicate_of_resume_id=exact_dup.id,
                duplicate_type="exact_hash",
                similarity_score=1.0,
            )

    # 2. Extract text + page references
    parsed = parse_resume_bytes(safe_name, content)
    if parsed.extraction_status != "success":
        return _record_failed_result(session, parsed, uploaded_by=uploaded_by)

    # 3. Near-duplicate check by TF-IDF content similarity (unless uploading new version)
    if not allow_new_version_for_candidate:
        existing_rows = session.execute(
            select(Resume.id, Resume.original_filename, Resume.raw_text).where(
                Resume.extraction_status == "success",
                Resume.is_duplicate.is_(False),
                Resume.raw_text.is_not(None),
            )
        ).all()
        near_dup = find_near_duplicate_by_text(
            parsed.raw_text,
            [(r[0], r[1], r[2]) for r in existing_rows],
            threshold=similarity_threshold,
        )
        if near_dup.is_duplicate:
            dup_record = Resume(
                candidate_id=None,
                original_filename=safe_name,
                file_type=parsed.file_type,
                file_size_bytes=parsed.file_size_bytes,
                sha256_hash=file_hash,
                page_count=parsed.page_count,
                extraction_status="duplicate",
                extraction_method=parsed.extraction_method,
                extraction_error=(
                    f"Near-duplicate content ({near_dup.similarity_score * 100:.1f}% similarity) "
                    f"with '{near_dup.matched_filename}' (Resume ID #{near_dup.matched_resume_id})."
                ),
                is_duplicate=True,
                duplicate_of_resume_id=near_dup.matched_resume_id,
                uploaded_by=uploaded_by,
            )
            session.add(dup_record)
            session.flush()
            log_audit_event(
                session,
                "resume_duplicate_detected",
                "resume",
                dup_record.id,
                uploaded_by,
                {
                    "type": "content_similarity",
                    "matched_resume_id": near_dup.matched_resume_id,
                    "similarity": near_dup.similarity_score,
                    "filename": safe_name,
                },
            )
            return IngestionOutcome(
                resume_id=dup_record.id,
                candidate_id=None,
                original_filename=safe_name,
                status="duplicate",
                message=dup_record.extraction_error or "Near-duplicate detected.",
                page_count=parsed.page_count,
                duplicate_of_resume_id=near_dup.matched_resume_id,
                duplicate_type="content_similarity",
                similarity_score=near_dup.similarity_score,
            )

    # 4. Persist file safely on disk
    stored_name, stored_path = _save_upload_safely(safe_name, content, uploads_dir=uploads_dir)

    # 5. Attach to existing candidate (for resume version update) or create new blank candidate
    if candidate_id is not None:
        candidate = session.get(Candidate, candidate_id)
        if candidate is None:
            raise ValueError(f"Candidate ID {candidate_id} not found.")
    else:
        candidate = create_candidate(session, source_category=source_category)

    resume = Resume(
        candidate_id=candidate.id,
        original_filename=safe_name,
        stored_filename=stored_name,
        file_path=str(stored_path),
        file_type=parsed.file_type,
        file_size_bytes=parsed.file_size_bytes,
        sha256_hash=file_hash,
        page_count=parsed.page_count,
        extraction_status="success",
        extraction_method=parsed.extraction_method,
        is_scanned=parsed.is_scanned,
        is_duplicate=False,
        raw_text=parsed.raw_text,
        pages_json=parsed.pages_to_json(),
        uploaded_by=uploaded_by,
    )
    session.add(resume)
    session.flush()

    # 6. Run NLP profile & skill extraction with evidence traceability
    page_tuples = [(p.page_number, p.text) for p in parsed.pages] if parsed.pages else None
    profile = extract_resume_profile(parsed.raw_text, pages=page_tuples)
    resume.parsed_json = profile.to_json()
    resume.extraction_confidence = profile.overall_confidence

    # Populate candidate fields only when not already manually corrected
    if candidate.full_name is None and profile.candidate_name.value:
        candidate.full_name = profile.candidate_name.value
    if candidate.email is None and profile.email.value:
        candidate.email = profile.email.value
    if candidate.phone is None and profile.phone.value:
        candidate.phone = profile.phone.value
    if candidate.highest_degree is None and profile.highest_degree.value:
        candidate.highest_degree = profile.highest_degree.value
    if candidate.university is None and profile.university.value:
        candidate.university = profile.university.value
    if candidate.total_experience_years is None and profile.years_of_experience.value is not None:
        candidate.total_experience_years = profile.years_of_experience.value
    if candidate.education_summary is None and profile.education_entries:
        candidate.education_summary = "\n".join(profile.education_entries)
    if candidate.experience_summary is None and profile.experience_entries:
        candidate.experience_summary = "\n".join(profile.experience_entries)

    # Persist canonical ExtractedSkill dictionary entries & CandidateSkill evidence links
    for sk in profile.skills:
        dict_row = session.execute(
            select(ExtractedSkill).where(ExtractedSkill.normalized_key == sk.normalized_key)
        ).scalar_one_or_none()
        if dict_row is None:
            dict_row = ExtractedSkill(
                skill_name=sk.skill_name,
                normalized_key=sk.normalized_key,
                category=sk.category,
                source_dictionary="curated",
            )
            session.add(dict_row)
            session.flush()
        session.add(
            CandidateSkill(
                candidate_id=candidate.id,
                resume_id=resume.id,
                skill_id=dict_row.id,
                skill_name=sk.skill_name,
                normalized_key=sk.normalized_key,
                category=sk.category,
                evidence_sentence=sk.evidence_sentence,
                page_number=sk.page_number,
                mention_count=sk.mention_count,
                verification_status=sk.verification_status,
                confidence=sk.confidence,
            )
        )

    # 7. Create version snapshot (supports Resume Version Comparison in Phase 9)
    max_ver = session.scalar(
        select(func.max(ResumeVersion.version_number)).where(
            ResumeVersion.candidate_id == candidate.id
        )
    ) or 0
    snapshot = {
        "filename": safe_name,
        "page_count": parsed.page_count,
        "char_count": len(parsed.raw_text),
        "raw_text": parsed.raw_text,
        "skills": [s.skill_name for s in profile.skills],
        "education": profile.education_entries,
        "highest_degree": profile.highest_degree.value,
        "projects": profile.projects,
        "experience_years": profile.years_of_experience.value,
        "certifications": profile.certifications,
    }
    session.add(
        ResumeVersion(
            candidate_id=candidate.id,
            resume_id=resume.id,
            version_number=max_ver + 1,
            raw_text_hash=compute_sha256(parsed.raw_text.encode("utf-8")),
            parsed_snapshot_json=json.dumps(snapshot, ensure_ascii=False),
            notes="NLP-parsed resume snapshot",
        )
    )
    session.flush()

    log_audit_event(
        session,
        "resume_uploaded",
        "resume",
        resume.id,
        uploaded_by,
        {
            "filename": safe_name,
            "candidate_id": candidate.id,
            "pages": parsed.page_count,
            "method": parsed.extraction_method,
        },
    )

    return IngestionOutcome(
        resume_id=resume.id,
        candidate_id=candidate.id,
        original_filename=safe_name,
        status="success",
        message=f"Extracted {len(parsed.raw_text)} characters from {parsed.page_count} page(s) via {parsed.extraction_method}.",
        page_count=parsed.page_count,
        is_scanned=parsed.is_scanned,
        warnings=parsed.warnings,
    )


def ingest_batch(
    session: Session,
    files: list[tuple[str, bytes]],
    uploaded_by: int | None = None,
    uploads_dir: Path = UPLOADS_DIR,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[IngestionOutcome]:
    """Process a batch of uploaded files (PDF, DOCX, TXT, and ZIP archives)."""
    expanded_files: list[tuple[str, bytes]] = []
    outcomes: list[IngestionOutcome] = []

    for fname, fbytes in files:
        if Path(fname).suffix.lower() == ".zip":
            valid_entries, zip_errors = extract_zip_resumes(fname, fbytes)
            expanded_files.extend(valid_entries)
            for err in zip_errors:
                outcomes.append(_record_failed_result(session, err, uploaded_by=uploaded_by))
        else:
            expanded_files.append((fname, fbytes))

    total = len(expanded_files)
    for idx, (fname, fbytes) in enumerate(expanded_files, start=1):
        if progress_callback:
            progress_callback(idx, total, fname)
        outcomes.append(
            ingest_resume_bytes(
                session=session,
                filename=fname,
                content=fbytes,
                uploaded_by=uploaded_by,
                uploads_dir=uploads_dir,
            )
        )
    return outcomes


def delete_resume(session: Session, resume_id: int, actor_id: int | None = None) -> bool:
    """Safely remove a stored resume file and its database record."""
    resume = session.get(Resume, resume_id)
    if resume is None:
        return False

    stored_path = Path(resume.file_path) if resume.file_path else None
    filename = resume.original_filename
    candidate_id = resume.candidate_id

    if stored_path and stored_path.exists():
        stored_path.unlink(missing_ok=True)

    session.delete(resume)
    session.flush()

    # Clean up orphan candidate if it has no remaining resumes
    if candidate_id is not None:
        remaining = session.scalar(
            select(func.count(Resume.id)).where(Resume.candidate_id == candidate_id)
        ) or 0
        if remaining == 0:
            candidate = session.get(Candidate, candidate_id)
            if candidate is not None:
                session.delete(candidate)
                session.flush()

    log_audit_event(
        session,
        "resume_deleted",
        "resume",
        resume_id,
        actor_id,
        {"filename": filename},
    )
    return True
