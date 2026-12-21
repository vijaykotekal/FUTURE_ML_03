"""Explainable weighted scoring engine for HireSense AI.

Combines:
1. Skill Match (mandatory + preferred, weighted by requirement importance)
2. TF-IDF Cosine Similarity (phrasing overlap)
3. Experience Relevance (marked Unavailable when missing — never auto-penalized as 0)
4. Education Relevance (marked Unavailable when missing — never auto-penalized as 0)

All configured weights must sum to 100%. Unavailable components are excluded
from the denominator via transparent weight renormalization so recruiters see
both configured and effective weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from config.scoring_config import DEFAULT_SCORING_WEIGHTS, ScoringWeights
from modules.skill_extractor import _DEGREE_RANK


@dataclass
class RequirementItem:
    """Job skill requirement passed into the scoring engine."""

    skill_name: str
    normalized_key: str | None = None
    requirement_type: str = "mandatory"  # 'mandatory' | 'preferred'
    importance_weight: float = 1.0

    def key(self) -> str:
        return (self.normalized_key or self.skill_name).strip().lower()


@dataclass
class ScoreBreakdown:
    """Complete, explainable score report for one candidate against one job."""

    final_score: float  # [0.0, 100.0]
    skill_score: float  # [0.0, 100.0] (0.0 if unavailable, flagged by skill_available)
    similarity_score: float  # [0.0, 100.0]
    experience_score: float | None  # None when unavailable
    education_score: float | None  # None when unavailable
    skill_available: bool
    experience_available: bool
    education_available: bool
    mandatory_coverage_pct: float | None
    preferred_coverage_pct: float | None
    matched_mandatory: list[str] = field(default_factory=list)
    missing_mandatory: list[str] = field(default_factory=list)
    matched_preferred: list[str] = field(default_factory=list)
    missing_preferred: list[str] = field(default_factory=list)
    additional_skills: list[str] = field(default_factory=list)
    configured_weights: dict[str, float] = field(default_factory=dict)
    effective_weights: dict[str, float] = field(default_factory=dict)
    unavailable_components: list[str] = field(default_factory=list)
    explanation_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp_pct(value: float) -> float:
    return round(max(0.0, min(100.0, float(value))), 2)


def _score_experience(
    candidate_years: float | None,
    required_min_years: float | None,
) -> tuple[float | None, bool, str]:
    if required_min_years is None:
        return None, False, "Experience requirement not specified in job description (Unavailable)."
    if candidate_years is None:
        return None, False, "Candidate years of experience could not be reliably extracted (Unavailable)."
    if required_min_years <= 0:
        return 100.0, True, f"Entry-level role (0+ yrs required); candidate shows {candidate_years:g} yr(s)."
    if candidate_years >= required_min_years:
        return 100.0, True, f"Meets experience requirement ({candidate_years:g} yr(s) vs {required_min_years:g}+ required)."
    ratio = _clamp_pct((candidate_years / required_min_years) * 100.0)
    return (
        ratio,
        True,
        f"Below experience target ({candidate_years:g} yr(s) vs {required_min_years:g}+ required -> {ratio:.1f}%).",
    )


def _score_education(
    candidate_degree: str | None,
    preferred_education: str | None,
) -> tuple[float | None, bool, str]:
    if not preferred_education:
        return None, False, "Education requirement not specified in job description (Unavailable)."
    if not candidate_degree:
        return None, False, "Candidate degree could not be extracted from resume (Unavailable)."

    req_rank = _DEGREE_RANK.get(preferred_education, 0)
    cand_rank = _DEGREE_RANK.get(candidate_degree, 0)
    if req_rank == 0 or cand_rank == 0:
        # Case-insensitive string overlap fallback
        if preferred_education.lower() in candidate_degree.lower() or candidate_degree.lower() in preferred_education.lower():
            return 100.0, True, f"Degree matches preference ({candidate_degree})."
        return None, False, f"Could not directly compare '{candidate_degree}' with '{preferred_education}' (Unavailable)."

    if cand_rank >= req_rank:
        return 100.0, True, f"Meets/exceeds education preference ({candidate_degree} vs {preferred_education})."
    diff = req_rank - cand_rank
    score = 70.0 if diff == 1 else (40.0 if diff == 2 else 20.0)
    return score, True, f"Degree level ({candidate_degree}) is below preference ({preferred_education})."


def compute_weighted_score(
    candidate_skills: Sequence[str],
    job_requirements: Sequence[RequirementItem],
    similarity_score: float,
    candidate_experience_years: float | None = None,
    job_min_experience_years: float | None = None,
    candidate_degree: str | None = None,
    job_preferred_education: str | None = None,
    weights: ScoringWeights = DEFAULT_SCORING_WEIGHTS,
) -> ScoreBreakdown:
    """Calculate a normalized, reproducible, explainable match score in [0, 100]."""
    weights.validate()
    sim_clamped = _clamp_pct(similarity_score)

    # Normalize candidate skills while keeping original display labels
    cand_map: dict[str, str] = {}
    for sk in candidate_skills:
        if sk and sk.strip():
            cand_map[sk.strip().lower()] = sk.strip()

    mand_reqs = [r for r in job_requirements if r.requirement_type == "mandatory"]
    pref_reqs = [r for r in job_requirements if r.requirement_type == "preferred"]

    matched_mand, missing_mand = [], []
    matched_pref, missing_pref = [], []

    mand_total_w = sum(max(0.01, r.importance_weight) for r in mand_reqs)
    mand_hit_w = 0.0
    req_keys: set[str] = set()

    for r in mand_reqs:
        k = r.key()
        req_keys.add(k)
        if k in cand_map:
            matched_mand.append(r.skill_name)
            mand_hit_w += max(0.01, r.importance_weight)
        else:
            missing_mand.append(r.skill_name)

    pref_total_w = sum(max(0.01, r.importance_weight) for r in pref_reqs)
    pref_hit_w = 0.0
    for r in pref_reqs:
        k = r.key()
        req_keys.add(k)
        if k in cand_map:
            matched_pref.append(r.skill_name)
            pref_hit_w += max(0.01, r.importance_weight)
        else:
            missing_pref.append(r.skill_name)

    additional = sorted(display for key, display in cand_map.items() if key not in req_keys)

    mand_pct = _clamp_pct((mand_hit_w / mand_total_w) * 100.0) if mand_reqs else None
    pref_pct = _clamp_pct((pref_hit_w / pref_total_w) * 100.0) if pref_reqs else None

    if mand_reqs and pref_reqs:
        skill_available = True
        skill_score = _clamp_pct(
            (weights.mandatory_skill_share / 100.0) * (mand_pct or 0.0)
            + (weights.preferred_skill_share / 100.0) * (pref_pct or 0.0)
        )
    elif mand_reqs:
        skill_available = True
        skill_score = mand_pct or 0.0
    elif pref_reqs:
        skill_available = True
        skill_score = pref_pct or 0.0
    else:
        skill_available = False
        skill_score = 0.0

    exp_score, exp_available, exp_reason = _score_experience(
        candidate_experience_years, job_min_experience_years
    )
    edu_score, edu_available, edu_reason = _score_education(
        candidate_degree, job_preferred_education
    )

    # Assemble active components for transparent weight renormalization
    components: list[tuple[str, float, float | None, bool]] = [
        ("skills", weights.skill_weight, skill_score, skill_available),
        ("similarity", weights.similarity_weight, sim_clamped, True),
        ("experience", weights.experience_weight, exp_score, exp_available),
        ("education", weights.education_weight, edu_score, edu_available),
    ]

    unavailable = [name for name, _, _, avail in components if not avail]
    active_weight_sum = sum(w for _, w, _, avail in components if avail and w > 0)

    effective_weights: dict[str, float] = {}
    if active_weight_sum > 0:
        final_raw = 0.0
        for name, w, val, avail in components:
            if avail and val is not None and w > 0:
                eff = (w / active_weight_sum) * 100.0
                effective_weights[name] = round(eff, 2)
                final_raw += (w / active_weight_sum) * val
            else:
                effective_weights[name] = 0.0
        final_score = _clamp_pct(final_raw)
    else:
        effective_weights = {name: 0.0 for name, _, _, _ in components}
        final_score = 0.0

    # Plain-English explanation bullets
    reasons: list[str] = []
    if skill_available:
        if mand_reqs:
            reasons.append(
                f"Matched {len(matched_mand)}/{len(mand_reqs)} mandatory skills (weighted coverage: {mand_pct:.1f}%)."
            )
        if missing_mand:
            reasons.append(f"Missing mandatory skills: {', '.join(missing_mand)}.")
        if pref_reqs:
            reasons.append(
                f"Matched {len(matched_pref)}/{len(pref_reqs)} preferred skills (weighted coverage: {pref_pct:.1f}%)."
            )
    else:
        reasons.append("No job skill requirements were configured (skill component unavailable).")

    reasons.append(
        f"TF-IDF text similarity score is {sim_clamped:.1f}% (measures wording overlap, not suitability alone)."
    )
    reasons.append(exp_reason)
    reasons.append(edu_reason)
    if unavailable:
        reasons.append(
            f"Unavailable component(s) ({', '.join(unavailable)}) were excluded and remaining weights renormalized to 100%."
        )

    configured_weights = {
        "skills": weights.skill_weight,
        "similarity": weights.similarity_weight,
        "experience": weights.experience_weight,
        "education": weights.education_weight,
    }

    return ScoreBreakdown(
        final_score=final_score,
        skill_score=skill_score,
        similarity_score=sim_clamped,
        experience_score=exp_score,
        education_score=edu_score,
        skill_available=skill_available,
        experience_available=exp_available,
        education_available=edu_available,
        mandatory_coverage_pct=mand_pct,
        preferred_coverage_pct=pref_pct,
        matched_mandatory=matched_mand,
        missing_mandatory=missing_mand,
        matched_preferred=matched_pref,
        missing_preferred=missing_pref,
        additional_skills=additional,
        configured_weights=configured_weights,
        effective_weights=effective_weights,
        unavailable_components=unavailable,
        explanation_reasons=reasons,
    )
