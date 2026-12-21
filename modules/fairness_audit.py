"""Screening Policy & Fairness Audit module (Feature 8).

Promotes transparent, responsible recruitment AI by:
- Documenting excluded protected/sensitive attributes
- Masking personal identifiers from ranking signals
- Flagging potentially biased or unrelated language in job descriptions
- Exposing exact active ranking criteria and honest system limitations
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from config.settings import PROTECTED_ATTRIBUTES

# Patterns flagging potentially protected or job-unrelated requirements in JDs
_SENSITIVE_JD_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("Gender / Sex", re.compile(r"\b(male\s+only|female\s+only|males?\s+preferred|females?\s+preferred|he/she\s+must|young\s+man|young\s+woman|gentleman|lady)\b", re.IGNORECASE),
     "Gender-specific requirement detected. Evaluate whether this should be removed."),
    ("Age", re.compile(r"\b(age\s+(?:under|below|between|above|limit)|under\s+\d{2}\s+years?\s+old|young\s+and\s+energetic|recent\s+grad\s+only|digital\s+native)\b", re.IGNORECASE),
     "Possible age-related phrasing detected; prefer objective skill/experience criteria."),
    ("Marital Status", re.compile(r"\b(unmarried|married\s+only|single\s+candidates?|bachelor\s+status|family\s+status)\b", re.IGNORECASE),
     "Marital-status reference detected. Excluded from scoring."),
    ("Religion / Caste / Race", re.compile(r"\b(religion|caste|community\s+preference|ethnicity|race\s+preference|fair\s+skin|good\s+looking|photograph\s+required)\b", re.IGNORECASE),
     "Protected personal or appearance attribute detected; review JD policy."),
    ("Nationality / Language Proxy", re.compile(r"\b(native\s+english\s+speaker|citizens?\s+only\s+unless\s+required)\b", re.IGNORECASE),
     "Consider specifying required language proficiency level rather than native status."),
]

_RESUME_SENSITIVE_LABELS: list[tuple[str, re.Pattern[str]]] = [
    ("Date of Birth / Age", re.compile(r"\b(?:dob|date\s+of\s+birth|age\s*[:\-]\s*\d{2})\b", re.IGNORECASE)),
    ("Gender", re.compile(r"\b(?:gender|sex)\s*[:\-]\s*(?:male|female|non[\s-]binary|other)\b", re.IGNORECASE)),
    ("Marital Status", re.compile(r"\b(?:marital\s+status)\s*[:\-]\s*(?:single|married|divorced|widowed)\b", re.IGNORECASE)),
    ("Religion / Caste", re.compile(r"\b(?:religion|caste)\s*[:\-]\s*[A-Za-z]+", re.IGNORECASE)),
    ("Nationality", re.compile(r"\b(?:nationality)\s*[:\-]\s*[A-Za-z]+", re.IGNORECASE)),
]

TRANSPARENT_LIMITATIONS: list[str] = [
    "Excluding protected attributes from scoring does NOT guarantee a completely unbiased system.",
    "Indirect proxies (e.g., university prestige, employment gaps, formatting quality, or English phrasing fluency) can still influence TF-IDF and heuristic metrics.",
    "TF-IDF cosine similarity measures wording overlap — a qualified candidate using different terminology may score lower than expected.",
    "Skill extraction relies on dictionaries and regex patterns; emerging or niche tools may require manual review.",
    "HireSense AI is strictly a human decision-support tool and must never be used to automatically hire or reject candidates.",
]


@dataclass
class FairnessAuditReport:
    """Structured fairness and screening policy report for recruiter transparency."""

    excluded_attributes: list[str] = field(default_factory=lambda: list(PROTECTED_ATTRIBUTES))
    stripped_dataset_columns: list[str] = field(default_factory=list)
    flagged_jd_clauses: list[dict[str, str]] = field(default_factory=list)
    active_scoring_weights: dict[str, float] = field(default_factory=dict)
    active_requirements_summary: dict[str, list[str]] = field(default_factory=dict)
    tie_breaker_policy: list[str] = field(
        default_factory=lambda: [
            "1. Final Weighted Score (highest first)",
            "2. Mandatory Skill Coverage % (highest first)",
            "3. Overall Skill Score % (highest first)",
            "4. TF-IDF Text Similarity % (highest first)",
            "5. Candidate Code (alphabetical — never candidate name)",
        ]
    )
    limitations: list[str] = field(default_factory=lambda: list(TRANSPARENT_LIMITATIONS))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_job_and_criteria(
    job_title: str,
    job_description: str,
    mandatory_skills: Sequence[str],
    preferred_skills: Sequence[str],
    scoring_weights: dict[str, float],
    stripped_dataset_columns: Sequence[str] | None = None,
) -> FairnessAuditReport:
    """Audit a job description and scoring configuration for fairness transparency."""
    combined = f"{job_title or ''}\n{job_description or ''}"
    flagged: list[dict[str, str]] = []

    for category, pat, advice in _SENSITIVE_JD_PATTERNS:
        for m in pat.finditer(combined):
            flagged.append(
                {
                    "category": category,
                    "matched_phrase": m.group(0),
                    "recommendation": advice,
                }
            )

    return FairnessAuditReport(
        stripped_dataset_columns=list(stripped_dataset_columns or []),
        flagged_jd_clauses=flagged,
        active_scoring_weights=dict(scoring_weights),
        active_requirements_summary={
            "mandatory": list(mandatory_skills),
            "preferred": list(preferred_skills),
        },
    )


def detect_ignored_sensitive_fields_in_resume(raw_text: str) -> list[str]:
    """Identify sensitive personal attributes present in a resume that scoring ignores."""
    found: list[str] = []
    text = raw_text or ""
    for label, pat in _RESUME_SENSITIVE_LABELS:
        if pat.search(text):
            found.append(label)
    return found
