"""Resume Version Comparison engine (Feature 6).

Compares two parsed ResumeVersion snapshots side-by-side to identify added/removed
skills, projects, certifications, education/experience updates, and optional
match-score deltas — without assuming every textual change is an improvement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from config.scoring_config import DEFAULT_SCORING_WEIGHTS, ScoringWeights
from modules.scoring_engine import RequirementItem, compute_weighted_score
from modules.similarity_engine import compute_single_similarity


@dataclass
class VersionDiff:
    """Structured comparison between an older and newer resume version."""

    old_filename: str
    new_filename: str
    added_skills: list[str] = field(default_factory=list)
    removed_skills: list[str] = field(default_factory=list)
    unchanged_skills: list[str] = field(default_factory=list)
    added_projects: list[str] = field(default_factory=list)
    removed_projects: list[str] = field(default_factory=list)
    added_certifications: list[str] = field(default_factory=list)
    removed_certifications: list[str] = field(default_factory=list)
    old_degree: str | None = None
    new_degree: str | None = None
    education_changed: bool = False
    old_experience_years: float | None = None
    new_experience_years: float | None = None
    experience_changed: bool = False
    text_similarity_pct: float = 0.0
    old_score: float | None = None
    new_score: float | None = None
    score_delta: float | None = None
    note: str = (
        "Changes between resume versions do not automatically indicate an improvement. "
        "Please verify newly added or edited claims during manual review."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _diff_lists(old_items: Sequence[str], new_items: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    old_map = {s.strip().lower(): s.strip() for s in old_items if s and s.strip()}
    new_map = {s.strip().lower(): s.strip() for s in new_items if s and s.strip()}
    added = sorted(new_map[k] for k in new_map if k not in old_map)
    removed = sorted(old_map[k] for k in old_map if k not in new_map)
    unchanged = sorted(new_map[k] for k in new_map if k in old_map)
    return added, removed, unchanged


def compare_resume_versions(
    old_snapshot: dict[str, Any],
    new_snapshot: dict[str, Any],
    job_text: str | None = None,
    job_requirements: Sequence[RequirementItem] | None = None,
    job_min_experience_years: float | None = None,
    job_preferred_education: str | None = None,
    weights: ScoringWeights = DEFAULT_SCORING_WEIGHTS,
) -> VersionDiff:
    """Compare two ResumeVersion snapshot dicts and optionally compute score delta."""
    added_sk, removed_sk, same_sk = _diff_lists(
        old_snapshot.get("skills", []), new_snapshot.get("skills", [])
    )
    added_pr, removed_pr, _ = _diff_lists(
        old_snapshot.get("projects", []), new_snapshot.get("projects", [])
    )
    added_ce, removed_ce, _ = _diff_lists(
        old_snapshot.get("certifications", []), new_snapshot.get("certifications", [])
    )

    old_deg = old_snapshot.get("highest_degree")
    new_deg = new_snapshot.get("highest_degree")
    old_exp = old_snapshot.get("experience_years")
    new_exp = new_snapshot.get("experience_years")

    old_text = old_snapshot.get("raw_text", "")
    new_text = new_snapshot.get("raw_text", "")
    ver_sim = compute_single_similarity(old_text, new_text).similarity_score if (old_text and new_text) else 0.0

    old_score = new_score = delta = None
    if job_text and job_requirements is not None:
        sim_old = compute_single_similarity(job_text, old_text).similarity_score
        sim_new = compute_single_similarity(job_text, new_text).similarity_score
        old_bd = compute_weighted_score(
            candidate_skills=old_snapshot.get("skills", []),
            job_requirements=job_requirements,
            similarity_score=sim_old,
            candidate_experience_years=old_exp,
            job_min_experience_years=job_min_experience_years,
            candidate_degree=old_deg,
            job_preferred_education=job_preferred_education,
            weights=weights,
        )
        new_bd = compute_weighted_score(
            candidate_skills=new_snapshot.get("skills", []),
            job_requirements=job_requirements,
            similarity_score=sim_new,
            candidate_experience_years=new_exp,
            job_min_experience_years=job_min_experience_years,
            candidate_degree=new_deg,
            job_preferred_education=job_preferred_education,
            weights=weights,
        )
        old_score = old_bd.final_score
        new_score = new_bd.final_score
        delta = round(new_score - old_score, 2)

    return VersionDiff(
        old_filename=old_snapshot.get("filename", "v1"),
        new_filename=new_snapshot.get("filename", "v2"),
        added_skills=added_sk,
        removed_skills=removed_sk,
        unchanged_skills=same_sk,
        added_projects=added_pr,
        removed_projects=removed_pr,
        added_certifications=added_ce,
        removed_certifications=removed_ce,
        old_degree=old_deg,
        new_degree=new_deg,
        education_changed=(old_deg != new_deg),
        old_experience_years=old_exp,
        new_experience_years=new_exp,
        experience_changed=(old_exp != new_exp),
        text_similarity_pct=ver_sim,
        old_score=old_score,
        new_score=new_score,
        score_delta=delta,
    )
