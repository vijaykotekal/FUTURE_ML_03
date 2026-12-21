"""Job description parsing, requirement extraction, and safe chunked dataset import.

Extracts mandatory vs. preferred skills, minimum experience, and education
requirements from free-text job descriptions, allowing manual recruiter edits.
Explicitly strips protected/sensitive columns (such as `Preference`) when
importing rows from the Kaggle Job Description dataset.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from config.settings import KAGGLE_JOB_DESC_CSV, PROTECTED_ATTRIBUTES
from database.models import Job
from database.repository import add_job_requirement, create_job, log_audit_event
from modules.skill_extractor import _DEGREE_PATTERNS, extract_skills
from modules.text_preprocessing import normalize_whitespace, split_sentences_with_pages

# Cues distinguishing preferred ("nice to have") vs mandatory skills
_PREFERRED_CUES: re.Pattern[str] = re.compile(
    r"\b(preferred|nice[\s-]+to[\s-]+have|good[\s-]+to[\s-]+have|bonus|plus|"
    r"optional|desired|desirable|advantage(?:ous)?|added\s+advantage|"
    r"exposure\s+to|familiarity\s+with|ideally|a\s+plus|would\s+be\s+great)\b",
    re.IGNORECASE,
)

_MANDATORY_CUES: re.Pattern[str] = re.compile(
    r"\b(required|must[\s-]+have|mandatory|essential|minimum|strong\s+proficiency|"
    r"proven\s+experience|proficient\s+in|hands[\s-]+on\s+experience|"
    r"deep\s+understanding|solid\s+understanding|core\s+skills?|expertise\s+in)\b",
    re.IGNORECASE,
)

_PREFERRED_HEADERS: frozenset[str] = frozenset(
    {
        "preferred qualifications", "preferred skills", "nice to have",
        "good to have", "bonus skills", "desired skills", "optional skills",
        "additional qualifications", "plus",
    }
)

_MANDATORY_HEADERS: frozenset[str] = frozenset(
    {
        "requirements", "required skills", "mandatory skills",
        "must have", "minimum qualifications", "basic qualifications",
        "qualifications", "core competencies", "technical requirements",
        "what you bring", "key requirements",
    }
)

_AMBIGUOUS_PHRASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:rockstar|ninja|guru|wizard|superhero)\b", re.IGNORECASE),
     "Informal/ambiguous role buzzword detected (prefer concrete skill criteria)."),
    (re.compile(r"\blike\s+a\s+family\b|\bwear\s+many\s+hats\b", re.IGNORECASE),
     "Vague cultural phrase detected; consider specifying measurable responsibilities."),
    (re.compile(r"\b(?:extreme\s+pressure|work\s+hard\s+play\s+hard|fast[\s-]+paced\s+ninja)\b", re.IGNORECASE),
     "Ambiguous workload expectation phrasing detected."),
]

# Columns strictly dropped when reading Kaggle job_descriptions.csv
_SENSITIVE_JD_COLUMNS: frozenset[str] = frozenset(
    set(PROTECTED_ATTRIBUTES) | {"contact person", "contact", "latitude", "longitude"}
)


@dataclass
class ParsedRequirement:
    """One skill requirement extracted from a job description."""

    skill_name: str
    normalized_key: str
    category: str
    requirement_type: str = "mandatory"  # 'mandatory' | 'preferred'
    importance_weight: float = 1.0
    source_text: str | None = None


@dataclass
class ParsedJobDescription:
    """Structured requirements parsed from a raw JD (ready for recruiter review)."""

    title: str
    description: str
    mandatory_skills: list[ParsedRequirement] = field(default_factory=list)
    preferred_skills: list[ParsedRequirement] = field(default_factory=list)
    min_experience_years: float | None = None
    max_experience_years: float | None = None
    preferred_education: str | None = None
    ambiguity_flags: list[str] = field(default_factory=list)
    stripped_sensitive_fields: list[str] = field(default_factory=list)

    @property
    def all_requirements(self) -> list[ParsedRequirement]:
        return self.mandatory_skills + self.preferred_skills


def _extract_experience_range(text: str) -> tuple[float | None, float | None]:
    """Parse min/max years of experience from a JD without inventing absent values."""
    # Range: "3 to 5 years" or "3-5+ yrs"
    range_pat = re.compile(
        r"\b(\d{1,2}(?:\.\d)?)\s*(?:to|-|–|—)\s*(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\b",
        re.IGNORECASE,
    )
    m = range_pat.search(text)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        if 0 <= lo <= hi <= 40:
            return lo, hi

    # Minimum: "minimum 3 years", "at least 2 years", "5+ years"
    min_pat = re.compile(
        r"(?:\b(?:minimum(?:\s+of)?|at\s+least|min\.?)\s+(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\b"
        r"|\b(\d{1,2}(?:\.\d)?)\s*\+\s*(?:years?|yrs?)\b"
        r"|\b(\d{1,2}(?:\.\d)?)\s*(?:years?|yrs?)\s+(?:of\s+)?experience\b)",
        re.IGNORECASE,
    )
    m2 = min_pat.search(text)
    if m2:
        val_str = next((g for g in m2.groups() if g is not None), None)
        if val_str is not None:
            yrs = float(val_str)
            if 0 <= yrs <= 40:
                return yrs, None

    if re.search(r"\b(?:fresher|entry[\s-]+level|no\s+experience\s+required|0\s+years?)\b", text, re.IGNORECASE):
        return 0.0, None

    return None, None


def _extract_education_requirement(text: str) -> str | None:
    """Return the first canonical degree requirement detected in a JD, or None."""
    for pat_str, canon_deg in _DEGREE_PATTERNS:
        if re.search(pat_str, text, re.IGNORECASE):
            return canon_deg
    return None


def parse_job_description(
    title: str,
    description: str,
    explicit_experience_text: str | None = None,
    explicit_education_text: str | None = None,
    extra_skills_text: str | None = None,
) -> ParsedJobDescription:
    """Analyze a job description into mandatory/preferred skills and criteria."""
    norm_title = (title or "").strip()
    norm_desc = normalize_whitespace(description or "")
    combined_for_skills = "\n".join(p for p in (norm_desc, extra_skills_text or "") if p.strip())

    # Track current section polarity (mandatory vs preferred) line by line
    current_mode: str = "mandatory"
    req_acc: dict[str, dict[str, Any]] = {}

    for _, line in split_sentences_with_pages(combined_for_skills):
        header_clean = re.sub(r"[^a-zA-Z\s]", "", line).strip().lower()
        if len(header_clean.split()) <= 4:
            if header_clean in _PREFERRED_HEADERS:
                current_mode = "preferred"
                continue
            if header_clean in _MANDATORY_HEADERS:
                current_mode = "mandatory"
                continue

        # Determine line-level requirement polarity
        line_mode = current_mode
        if _PREFERRED_CUES.search(line):
            line_mode = "preferred"
        elif _MANDATORY_CUES.search(line):
            line_mode = "mandatory"

        for sk in extract_skills(line):
            key = sk.normalized_key
            if key not in req_acc:
                req_acc[key] = {
                    "skill_name": sk.skill_name,
                    "normalized_key": key,
                    "category": sk.category,
                    "requirement_type": line_mode,
                    "mentions": 1,
                    "source_text": line[:240],
                }
            else:
                req_acc[key]["mentions"] += 1
                # Mandatory always overrides preferred if a skill appears in both contexts
                if line_mode == "mandatory":
                    req_acc[key]["requirement_type"] = "mandatory"
                    req_acc[key]["source_text"] = line[:240]

    mandatory: list[ParsedRequirement] = []
    preferred: list[ParsedRequirement] = []
    for data in req_acc.values():
        mentions = data["mentions"]
        # Assign higher base weight for mandatory or repeatedly emphasized skills
        if data["requirement_type"] == "mandatory":
            weight = min(3.0, 1.0 + 0.25 * (mentions - 1))
        else:
            weight = min(1.5, 0.75 + 0.15 * (mentions - 1))

        req = ParsedRequirement(
            skill_name=data["skill_name"],
            normalized_key=data["normalized_key"],
            category=data["category"],
            requirement_type=data["requirement_type"],
            importance_weight=round(weight, 2),
            source_text=data["source_text"],
        )
        if req.requirement_type == "mandatory":
            mandatory.append(req)
        else:
            preferred.append(req)

    mandatory.sort(key=lambda r: (-r.importance_weight, r.skill_name.lower()))
    preferred.sort(key=lambda r: (-r.importance_weight, r.skill_name.lower()))

    exp_source = explicit_experience_text or norm_desc
    min_exp, max_exp = _extract_experience_range(exp_source)
    edu_source = explicit_education_text or norm_desc
    pref_edu = _extract_education_requirement(edu_source)

    # Ambiguity & quality checks (helps recruiters write fairer, clearer JDs)
    ambiguity_flags: list[str] = []
    if len(norm_desc) < 50:
        ambiguity_flags.append(
            "Job description is very short (< 50 characters); extracted requirements may be incomplete."
        )
    if not mandatory and not preferred:
        ambiguity_flags.append(
            "No technical or professional skills could be automatically extracted. Please add requirements manually."
        )
    if (
        min_exp is not None
        and min_exp >= 5.0
        and re.search(r"\b(intern|fresher|junior|entry[\s-]+level|graduate\s+trainee)\b", norm_title, re.IGNORECASE)
    ):
        ambiguity_flags.append(
            f"Possible mismatch: title '{norm_title}' suggests junior/entry level, but JD requests {min_exp:g}+ years of experience."
        )
    for pat, msg in _AMBIGUOUS_PHRASES:
        if pat.search(norm_desc):
            ambiguity_flags.append(msg)

    return ParsedJobDescription(
        title=norm_title,
        description=norm_desc,
        mandatory_skills=mandatory,
        preferred_skills=preferred,
        min_experience_years=min_exp,
        max_experience_years=max_exp,
        preferred_education=pref_edu,
        ambiguity_flags=ambiguity_flags,
    )


def create_job_from_parsed(
    session: Session,
    parsed: ParsedJobDescription,
    department: str | None = None,
    created_by: int | None = None,
    source_dataset_id: str | None = None,
) -> Job:
    """Persist a ParsedJobDescription and all its requirements in SQLite."""
    job = create_job(
        session=session,
        title=parsed.title,
        description=parsed.description,
        department=department,
        min_experience_years=parsed.min_experience_years,
        preferred_education=parsed.preferred_education,
        created_by=created_by,
        source_dataset_id=source_dataset_id,
    )
    for req in parsed.all_requirements:
        add_job_requirement(
            session=session,
            job_id=job.id,
            skill_name=req.skill_name,
            requirement_type=req.requirement_type,
            importance_weight=req.importance_weight,
            source="extracted",
            source_text=req.source_text,
        )
    return job


def update_job_and_bump_version(
    session: Session,
    job_id: int,
    title: str | None = None,
    description: str | None = None,
    department: str | None = None,
    min_experience_years: float | None = None,
    preferred_education: str | None = None,
    actor_id: int | None = None,
) -> Job:
    """Update job fields and increment version so old screening sessions stay reproducible."""
    job = session.get(Job, job_id)
    if job is None:
        raise ValueError(f"Job ID {job_id} not found.")

    if title is not None and title.strip():
        job.title = title.strip()
    if description is not None and description.strip():
        job.description = description.strip()
    if department is not None:
        job.department = department.strip() or None
    job.min_experience_years = min_experience_years
    job.preferred_education = preferred_education.strip() if preferred_education else None
    job.version += 1
    session.flush()

    log_audit_event(
        session,
        "job_updated",
        "job",
        job.id,
        actor_id,
        {"new_version": job.version, "title": job.title},
    )
    return job


def sample_kaggle_jobs(
    csv_path: Path | None = None,
    limit: int = 20,
    keyword_filter: str | None = None,
    chunk_size: int = 2000,
    max_chunks: int = 5,
) -> list[dict[str, Any]]:
    """Safely stream and sample jobs from the 1.74 GB Kaggle job_descriptions.csv.

    Never loads the entire CSV into memory and strictly strips sensitive columns
    (including `Preference`, which may contain gender values).
    """
    target = csv_path or KAGGLE_JOB_DESC_CSV
    if not target or not target.exists():
        return []

    import pandas as pd

    results: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    kw = keyword_filter.strip().lower() if keyword_filter else None

    reader = pd.read_csv(target, chunksize=chunk_size, low_memory=False)
    for chunk_idx, chunk in enumerate(reader):
        if chunk_idx >= max_chunks or len(results) >= limit:
            break

        # Detect & drop sensitive/protected columns transparently
        stripped_cols = [c for c in chunk.columns if c.strip().lower() in _SENSITIVE_JD_COLUMNS]

        for _, row in chunk.iterrows():
            title = str(row.get("Role") or row.get("Job Title") or "").strip()
            job_family = str(row.get("Job Title") or "").strip()
            desc = str(row.get("Job Description") or "").strip()
            skills_raw = str(row.get("skills") or "").strip()
            resp = str(row.get("Responsibilities") or "").strip()
            if not title or not desc or desc.lower() == "nan":
                continue

            if kw and kw not in f"{title} {job_family} {desc} {skills_raw}".lower():
                continue

            dedup_key = hashlib.sha256(f"{title}|{desc}".encode("utf-8")).hexdigest()
            if dedup_key in seen_hashes:
                continue
            seen_hashes.add(dedup_key)

            full_desc = "\n".join(p for p in (desc, resp if resp.lower() != "nan" else "") if p)
            parsed = parse_job_description(
                title=title,
                description=full_desc,
                explicit_experience_text=str(row.get("Experience") or ""),
                explicit_education_text=str(row.get("Qualifications") or ""),
                extra_skills_text=skills_raw if skills_raw.lower() != "nan" else "",
            )
            parsed.stripped_sensitive_fields = stripped_cols

            results.append(
                {
                    "source_dataset_id": str(row.get("Job Id") or ""),
                    "department": job_family or None,
                    "company": str(row.get("Company") or "").strip() or None,
                    "parsed": parsed,
                }
            )
            if len(results) >= limit:
                break

    return results
