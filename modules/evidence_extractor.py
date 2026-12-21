"""Evidence traceability and non-accusatory resume ambiguity detection (Features 2 & 3).

Every matched skill maps back to its exact supporting resume sentence and page
number whenever available. When evidence is weak, conflicting, or absent, the
module flags it respectfully for human verification without accusing candidates.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Sequence


@dataclass
class EvidenceRecord:
    """Traceability record linking one job requirement to resume evidence."""

    skill_name: str
    requirement_type: str  # 'mandatory' | 'preferred' | 'additional'
    evidence_sentence: str | None
    page_number: int | None
    mention_count: int
    verification_status: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UncertaintyFlag:
    """One item in the non-accusatory Resume Ambiguity & Verification Report."""

    category: str
    label: str  # Verified from resume text | Requires manual verification | Information unavailable | Extraction uncertain
    detail: str
    source_snippet: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_requirement_evidence(
    matched_skills: Sequence[str],
    candidate_skills: Sequence[dict[str, Any]],
    requirement_types: dict[str, str] | None = None,
) -> list[EvidenceRecord]:
    """Attach exact resume sentence + page reference for each matched requirement.

    `candidate_skills` items may be dicts or ORM objects exposing skill_name,
    evidence_sentence, page_number, mention_count, verification_status, confidence.
    """
    lookup: dict[str, dict[str, Any]] = {}
    for item in candidate_skills:
        if isinstance(item, dict):
            name = item.get("skill_name", "")
            lookup[name.strip().lower()] = item
        else:
            name = getattr(item, "skill_name", "")
            lookup[name.strip().lower()] = {
                "skill_name": name,
                "evidence_sentence": getattr(item, "evidence_sentence", None),
                "page_number": getattr(item, "page_number", None),
                "mention_count": getattr(item, "mention_count", 1),
                "verification_status": getattr(item, "verification_status", "Requires manual verification"),
                "confidence": getattr(item, "confidence", 0.5),
            }

    req_map = {k.strip().lower(): v for k, v in (requirement_types or {}).items()}
    records: list[EvidenceRecord] = []

    for sk in matched_skills:
        key = sk.strip().lower()
        info = lookup.get(key)
        req_type = req_map.get(key, "mandatory")
        if not info or not info.get("evidence_sentence"):
            records.append(
                EvidenceRecord(
                    skill_name=sk,
                    requirement_type=req_type,
                    evidence_sentence=None,
                    page_number=info.get("page_number") if info else None,
                    mention_count=info.get("mention_count", 0) if info else 0,
                    verification_status="Requires manual verification",
                    confidence=0.4,
                )
            )
        else:
            records.append(
                EvidenceRecord(
                    skill_name=info.get("skill_name", sk),
                    requirement_type=req_type,
                    evidence_sentence=info.get("evidence_sentence"),
                    page_number=info.get("page_number"),
                    mention_count=int(info.get("mention_count", 1)),
                    verification_status=info.get("verification_status", "Requires manual verification"),
                    confidence=float(info.get("confidence", 0.6)),
                )
            )

    return records


def detect_resume_uncertainties(
    raw_text: str,
    profile_dict: dict[str, Any] | None,
    candidate_skills: Sequence[dict[str, Any]],
    job_ambiguity_flags: Sequence[str] | None = None,
) -> list[UncertaintyFlag]:
    """Generate a transparent, non-accusatory uncertainty report for recruiter review."""
    flags: list[UncertaintyFlag] = []
    profile = profile_dict or {}
    text = raw_text or ""

    # 1. Skills mentioned only once without supporting context
    for item in candidate_skills:
        if isinstance(item, dict):
            sk_name = item.get("skill_name", "")
            status = item.get("verification_status", "")
            evidence = item.get("evidence_sentence")
            mentions = int(item.get("mention_count", 1))
        else:
            sk_name = getattr(item, "skill_name", "")
            status = getattr(item, "verification_status", "")
            evidence = getattr(item, "evidence_sentence", None)
            mentions = int(getattr(item, "mention_count", 1))

        if status == "Requires manual verification" and mentions == 1:
            flags.append(
                UncertaintyFlag(
                    category="Single-Mention Skill",
                    label="Requires manual verification",
                    detail=(
                        f"'{sk_name}' appears once without clear project or work-experience context."
                    ),
                    source_snippet=evidence[:180] if evidence else None,
                )
            )

    # 2. Missing or inferred experience duration
    years_info = profile.get("years_of_experience") or {}
    if isinstance(years_info, dict):
        yrs_val = years_info.get("value")
        yrs_status = years_info.get("status", "Information unavailable")
        if yrs_val is None:
            flags.append(
                UncertaintyFlag(
                    category="Experience Duration",
                    label="Information unavailable",
                    detail="Total years of experience could not be reliably inferred from the resume.",
                )
            )
        elif yrs_status != "Verified from resume text":
            flags.append(
                UncertaintyFlag(
                    category="Experience Duration",
                    label="Requires manual verification",
                    detail=(
                        f"Experience ({yrs_val} yr(s)) was estimated from date ranges rather than explicitly stated."
                    ),
                    source_snippet=years_info.get("source_text"),
                )
            )

    # 3. Potentially conflicting or reversed year ranges (e.g., 2024 - 2021 or far-future year)
    current_year = datetime.now().year
    range_pat = re.compile(r"\b(19\d{2}|20\d{2})\s*[-–—to]+\s*(19\d{2}|20\d{2})\b", re.IGNORECASE)
    for m in range_pat.finditer(text):
        start_yr, end_yr = int(m.group(1)), int(m.group(2))
        if end_yr < start_yr:
            flags.append(
                UncertaintyFlag(
                    category="Date Range Conflict",
                    label="Requires manual verification",
                    detail=f"Detected reversed date range ({start_yr}–{end_yr}); please verify timeline manually.",
                    source_snippet=text[max(0, m.start() - 30): m.end() + 30].replace("\n", " "),
                )
            )
        elif end_yr > current_year + 5:
            flags.append(
                UncertaintyFlag(
                    category="Date Range Anomaly",
                    label="Extraction uncertain",
                    detail=f"Detected distant future end year ({end_yr}); confirm whether this is expected graduation or a typo.",
                    source_snippet=text[max(0, m.start() - 30): m.end() + 30].replace("\n", " "),
                )
            )

    # 4. Incomplete certification entries
    for cert in profile.get("certifications") or []:
        if len(cert.strip().split()) <= 2:
            flags.append(
                UncertaintyFlag(
                    category="Certification Detail",
                    label="Requires manual verification",
                    detail=f"Certification entry '{cert}' appears incomplete (issuer or credential date missing).",
                    source_snippet=cert,
                )
            )

    # 5. Missing key structured metadata
    for field_key, label_name in (
        ("email", "Email address"),
        ("highest_degree", "Highest degree"),
        ("university", "University / institution"),
    ):
        info = profile.get(field_key) or {}
        if isinstance(info, dict) and info.get("value") is None:
            flags.append(
                UncertaintyFlag(
                    category="Missing Field",
                    label="Information unavailable",
                    detail=f"{label_name} was not extracted from the resume text.",
                )
            )

    # 6. Ambiguous JD requirements (so recruiters see issues on BOTH sides)
    for jf in job_ambiguity_flags or []:
        flags.append(
            UncertaintyFlag(
                category="Job Requirement Ambiguity",
                label="Requires manual verification",
                detail=jf,
            )
        )

    return flags
