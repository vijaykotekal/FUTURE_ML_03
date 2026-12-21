"""Unit tests for Phase 6 explainable weighted scoring engine."""

from __future__ import annotations

import pytest

from config.scoring_config import ScoringWeights
from modules.scoring_engine import RequirementItem, compute_weighted_score


def test_exact_weighted_formula_and_bounds():
    reqs = [
        RequirementItem("Python", requirement_type="mandatory", importance_weight=1.0),
        RequirementItem("SQL", requirement_type="mandatory", importance_weight=1.0),
        RequirementItem("Docker", requirement_type="preferred", importance_weight=1.0),
    ]
    # Matches 1/2 mandatory (50%) and 1/1 preferred (100%)
    # Skill score = 0.75*50 + 0.25*100 = 62.5
    # Similarity = 80.0, Experience = 100.0 (3 vs 2), Education = 100.0 (B.Tech vs B.Tech)
    # Final = 0.50*62.5 + 0.30*80 + 0.10*100 + 0.10*100 = 31.25 + 24 + 10 + 10 = 75.25
    score = compute_weighted_score(
        candidate_skills=["Python", "Docker", "Git"],
        job_requirements=reqs,
        similarity_score=80.0,
        candidate_experience_years=3.0,
        job_min_experience_years=2.0,
        candidate_degree="B.Tech",
        job_preferred_education="B.Tech",
    )
    assert score.skill_score == 62.5
    assert score.final_score == 75.25
    assert score.matched_mandatory == ["Python"]
    assert score.missing_mandatory == ["SQL"]
    assert score.matched_preferred == ["Docker"]
    assert score.additional_skills == ["Git"]
    assert 0.0 <= score.final_score <= 100.0


def test_unavailable_experience_and_education_are_not_penalized_as_zero():
    reqs = [RequirementItem("Python", requirement_type="mandatory", importance_weight=1.0)]
    score = compute_weighted_score(
        candidate_skills=["Python"],
        job_requirements=reqs,
        similarity_score=60.0,
        candidate_experience_years=None,
        job_min_experience_years=3.0,
        candidate_degree=None,
        job_preferred_education="B.Tech",
    )
    assert score.experience_available is False
    assert score.experience_score is None
    assert score.education_available is False
    assert score.education_score is None
    assert "experience" in score.unavailable_components
    assert "education" in score.unavailable_components
    # Effective weights renormalize 50/30 -> 62.5% / 37.5% => 0.625*100 + 0.375*60 = 85.0
    assert score.final_score == 85.0


def test_changing_skill_importance_changes_final_score():
    reqs_equal = [
        RequirementItem("Python", requirement_type="mandatory", importance_weight=1.0),
        RequirementItem("Kubernetes", requirement_type="mandatory", importance_weight=1.0),
    ]
    reqs_python_heavy = [
        RequirementItem("Python", requirement_type="mandatory", importance_weight=4.0),
        RequirementItem("Kubernetes", requirement_type="mandatory", importance_weight=1.0),
    ]
    s1 = compute_weighted_score(["Python"], reqs_equal, similarity_score=50.0)
    s2 = compute_weighted_score(["Python"], reqs_python_heavy, similarity_score=50.0)
    assert s2.final_score > s1.final_score


def test_invalid_weights_raise_value_error():
    bad_weights = ScoringWeights(skill_weight=50, similarity_weight=50, experience_weight=10, education_weight=0)
    with pytest.raises(ValueError, match="100%"):
        compute_weighted_score(["Python"], [], similarity_score=50.0, weights=bad_weights)
