"""Default scoring weights and validation helpers for HireSense AI."""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ScoringWeights:
    """Configurable weighted scoring breakdown (values are percentages summing to 100.0).

    Default configuration:
        - Skill Match: 50% (split internally: 75% mandatory skills, 25% preferred skills)
        - Text Similarity (TF-IDF Cosine): 30%
        - Experience Relevance: 10%
        - Education Relevance: 10%
    """

    skill_weight: float = 50.0
    similarity_weight: float = 30.0
    experience_weight: float = 10.0
    education_weight: float = 10.0
    mandatory_skill_share: float = 75.0
    preferred_skill_share: float = 25.0

    def validate(self) -> None:
        """Ensure all weights are non-negative and the main/skill weights sum to 100%."""
        values = {
            "skill_weight": self.skill_weight,
            "similarity_weight": self.similarity_weight,
            "experience_weight": self.experience_weight,
            "education_weight": self.education_weight,
            "mandatory_skill_share": self.mandatory_skill_share,
            "preferred_skill_share": self.preferred_skill_share,
        }
        for name, val in values.items():
            if val < 0.0 or val > 100.0:
                raise ValueError(f"{name} must be between 0 and 100 (got {val}).")

        main_sum = (
            self.skill_weight
            + self.similarity_weight
            + self.experience_weight
            + self.education_weight
        )
        if abs(main_sum - 100.0) > 0.01:
            raise ValueError(
                f"Main scoring weights must sum to 100% (got {main_sum:.2f}%)."
            )

        skill_sum = self.mandatory_skill_share + self.preferred_skill_share
        if abs(skill_sum - 100.0) > 0.01:
            raise ValueError(
                f"Mandatory + preferred skill shares must sum to 100% (got {skill_sum:.2f}%)."
            )

    def to_dict(self) -> dict[str, float]:
        """Return a plain dictionary snapshot suitable for JSON persistence."""
        return asdict(self)


DEFAULT_SCORING_WEIGHTS = ScoringWeights()
DEFAULT_SCORING_CONFIG_NAME = "Default Balanced (50/30/10/10)"
