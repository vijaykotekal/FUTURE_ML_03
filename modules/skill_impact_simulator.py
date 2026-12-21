"""Skill Impact Simulator (Feature 1).

Simulates how a candidate's matching score responds when a recruiter edits JOB
requirements or weights (importance, mandatory/preferred status, additions,
removals, experience threshold). Never mutates the candidate's resume data or
implies that the candidate acquired new skills.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from config.scoring_config import DEFAULT_SCORING_WEIGHTS, ScoringWeights
from modules.scoring_engine import RequirementItem, ScoreBreakdown, compute_weighted_score


@dataclass
class SimulationResult:
    """Before-and-after comparison produced by the Skill Impact Simulator."""

    baseline: ScoreBreakdown
    simulated: ScoreBreakdown
    old_final_score: float
    new_final_score: float
    delta_final_score: float
    old_skill_score: float
    new_skill_score: float
    delta_skill_score: float
    changes_summary: list[str] = field(default_factory=list)
    note: str = (
        "This simulation models changes to JOB requirements and weights only. "
        "It does not alter the candidate's resume or claim the candidate gained new skills."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _describe_changes(
    base_reqs: Sequence[RequirementItem],
    sim_reqs: Sequence[RequirementItem],
    base_min_exp: float | None,
    sim_min_exp: float | None,
    base_pref_edu: str | None,
    sim_pref_edu: str | None,
    base_weights: ScoringWeights,
    sim_weights: ScoringWeights,
) -> list[str]:
    """Generate plain-English bullets identifying every requirement/weight difference."""
    notes: list[str] = []
    base_map = {r.key(): r for r in base_reqs}
    sim_map = {r.key(): r for r in sim_reqs}

    for k, sr in sim_map.items():
        if k not in base_map:
            notes.append(f"Added {sr.requirement_type} skill '{sr.skill_name}' (weight {sr.importance_weight:g}).")
        else:
            br = base_map[k]
            if br.requirement_type != sr.requirement_type:
                notes.append(
                    f"Changed '{sr.skill_name}' from {br.requirement_type} to {sr.requirement_type}."
                )
            if abs(br.importance_weight - sr.importance_weight) > 1e-6:
                notes.append(
                    f"Changed importance weight of '{sr.skill_name}' from {br.importance_weight:g} to {sr.importance_weight:g}."
                )

    for k, br in base_map.items():
        if k not in sim_map:
            notes.append(f"Removed {br.requirement_type} skill '{br.skill_name}'.")

    if base_min_exp != sim_min_exp:
        notes.append(
            f"Changed minimum experience requirement from {base_min_exp if base_min_exp is not None else 'None'} "
            f"to {sim_min_exp if sim_min_exp is not None else 'None'} year(s)."
        )

    if base_pref_edu != sim_pref_edu:
        notes.append(
            f"Changed preferred education from '{base_pref_edu or 'None'}' to '{sim_pref_edu or 'None'}'."
        )

    for field_name, label in (
        ("skill_weight", "Skill Match weight"),
        ("similarity_weight", "Text Similarity weight"),
        ("experience_weight", "Experience weight"),
        ("education_weight", "Education weight"),
    ):
        bv = getattr(base_weights, field_name)
        sv = getattr(sim_weights, field_name)
        if abs(bv - sv) > 1e-6:
            notes.append(f"Adjusted {label} from {bv:g}% to {sv:g}%.")

    if not notes:
        notes.append("No job requirement or weight changes detected.")
    return notes


def simulate_requirement_changes(
    candidate_skills: Sequence[str],
    similarity_score: float,
    base_requirements: Sequence[RequirementItem],
    sim_requirements: Sequence[RequirementItem],
    candidate_experience_years: float | None = None,
    candidate_degree: str | None = None,
    base_min_experience_years: float | None = None,
    sim_min_experience_years: float | None = None,
    base_preferred_education: str | None = None,
    sim_preferred_education: str | None = None,
    base_weights: ScoringWeights = DEFAULT_SCORING_WEIGHTS,
    sim_weights: ScoringWeights = DEFAULT_SCORING_WEIGHTS,
) -> SimulationResult:
    """Compare baseline and simulated scores immediately after modifying job criteria."""
    baseline = compute_weighted_score(
        candidate_skills=candidate_skills,
        job_requirements=base_requirements,
        similarity_score=similarity_score,
        candidate_experience_years=candidate_experience_years,
        job_min_experience_years=base_min_experience_years,
        candidate_degree=candidate_degree,
        job_preferred_education=base_preferred_education,
        weights=base_weights,
    )
    simulated = compute_weighted_score(
        candidate_skills=candidate_skills,
        job_requirements=sim_requirements,
        similarity_score=similarity_score,
        candidate_experience_years=candidate_experience_years,
        job_min_experience_years=sim_min_experience_years,
        candidate_degree=candidate_degree,
        job_preferred_education=sim_preferred_education,
        weights=sim_weights,
    )
    changes = _describe_changes(
        base_requirements,
        sim_requirements,
        base_min_experience_years,
        sim_min_experience_years,
        base_preferred_education,
        sim_preferred_education,
        base_weights,
        sim_weights,
    )

    return SimulationResult(
        baseline=baseline,
        simulated=simulated,
        old_final_score=baseline.final_score,
        new_final_score=simulated.final_score,
        delta_final_score=round(simulated.final_score - baseline.final_score, 2),
        old_skill_score=baseline.skill_score,
        new_skill_score=simulated.skill_score,
        delta_skill_score=round(simulated.skill_score - baseline.skill_score, 2),
        changes_summary=changes,
    )
