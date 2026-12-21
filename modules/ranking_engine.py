"""Candidate ranking, multi-criteria filtering, skill-gap roadmap & exports.

All ranking decisions are deterministic and based strictly on calculated scores
and requirement coverage — never on names, contact info, or random ordering.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import pandas as pd


@dataclass
class RankedCandidate:
    """One ranked candidate row ready for UI display, filtering, and export."""

    rank: int
    candidate_id: int
    candidate_code: str
    display_name: str  # Name if extracted, else candidate_code (never used in scoring)
    resume_id: int
    resume_filename: str
    final_score: float
    skill_score: float
    similarity_score: float
    experience_score: float | None
    education_score: float | None
    experience_available: bool
    education_available: bool
    mandatory_coverage_pct: float | None
    preferred_coverage_pct: float | None
    matched_mandatory: list[str] = field(default_factory=list)
    missing_mandatory: list[str] = field(default_factory=list)
    matched_preferred: list[str] = field(default_factory=list)
    missing_preferred: list[str] = field(default_factory=list)
    additional_skills: list[str] = field(default_factory=list)
    experience_years: float | None = None
    highest_degree: str | None = None
    screening_status: str = "New"
    shared_terms: list[str] = field(default_factory=list)
    explanation_reasons: list[str] = field(default_factory=list)
    effective_weights: dict[str, float] = field(default_factory=dict)
    unavailable_components: list[str] = field(default_factory=list)
    fairness_flags: list[str] = field(default_factory=list)

    def to_flat_dict(self) -> dict[str, Any]:
        """Flatten nested lists for CSV/Excel/DataFrame export."""
        return {
            "Rank": self.rank,
            "Candidate Code": self.candidate_code,
            "Candidate Name": self.display_name,
            "Final Score (%)": self.final_score,
            "Skill Score (%)": self.skill_score,
            "Text Similarity (%)": self.similarity_score,
            "Experience Score (%)": self.experience_score if self.experience_available else "Unavailable",
            "Education Score (%)": self.education_score if self.education_available else "Unavailable",
            "Mandatory Matched": ", ".join(self.matched_mandatory),
            "Mandatory Missing": ", ".join(self.missing_mandatory),
            "Preferred Matched": ", ".join(self.matched_preferred),
            "Preferred Missing": ", ".join(self.missing_preferred),
            "Additional Skills": ", ".join(self.additional_skills),
            "Experience (Years)": self.experience_years if self.experience_years is not None else "Unavailable",
            "Education": self.highest_degree or "Unavailable",
            "Status": self.screening_status,
            "Resume File": self.resume_filename,
        }


def rank_candidates(candidates: Sequence[RankedCandidate]) -> list[RankedCandidate]:
    """Deterministically rank candidates from highest relevance to lowest.

    Tie-breaker order (zero personal identifiers):
      1. final_score DESC
      2. mandatory_coverage_pct DESC (treated as -1 when unavailable)
      3. skill_score DESC
      4. similarity_score DESC
      5. candidate_code ASC
    """
    ordered = sorted(
        candidates,
        key=lambda c: (
            -c.final_score,
            -(c.mandatory_coverage_pct if c.mandatory_coverage_pct is not None else -1.0),
            -c.skill_score,
            -c.similarity_score,
            c.candidate_code,
        ),
    )
    ranked: list[RankedCandidate] = []
    for idx, item in enumerate(ordered, start=1):
        data = asdict(item)
        data["rank"] = idx
        ranked.append(RankedCandidate(**data))
    return ranked


def filter_rankings(
    ranked: Sequence[RankedCandidate],
    search_query: str | None = None,
    required_skills: Sequence[str] | None = None,
    min_experience: float | None = None,
    max_experience: float | None = None,
    education_query: str | None = None,
    statuses: Sequence[str] | None = None,
    min_score: float | None = None,
) -> list[RankedCandidate]:
    """Filter ranked candidates accurately across multiple criteria."""
    q = (search_query or "").strip().lower()
    skill_filters = {s.strip().lower() for s in (required_skills or []) if s.strip()}
    edu_q = (education_query or "").strip().lower()
    status_set = set(statuses) if statuses else None

    out: list[RankedCandidate] = []
    for c in ranked:
        if q:
            haystack = " ".join(
                [
                    c.candidate_code,
                    c.display_name,
                    c.resume_filename,
                    c.highest_degree or "",
                    " ".join(c.matched_mandatory + c.matched_preferred + c.additional_skills),
                ]
            ).lower()
            if q not in haystack:
                continue

        if skill_filters:
            cand_all_skills = {
                s.lower() for s in (c.matched_mandatory + c.matched_preferred + c.additional_skills)
            }
            if not skill_filters.issubset(cand_all_skills):
                continue

        if min_experience is not None:
            if c.experience_years is None or c.experience_years < min_experience:
                continue

        if max_experience is not None:
            if c.experience_years is None or c.experience_years > max_experience:
                continue

        if edu_q and edu_q not in (c.highest_degree or "").lower():
            continue

        if status_set is not None and c.screening_status not in status_set:
            continue

        if min_score is not None and c.final_score < min_score:
            continue

        out.append(c)
    return out


def sort_rankings(
    ranked: Sequence[RankedCandidate],
    sort_by: str = "final_score",
    ascending: bool = False,
) -> list[RankedCandidate]:
    """Sort candidates by a chosen numeric metric (placing None values last)."""
    valid_keys = {
        "rank",
        "final_score",
        "skill_score",
        "similarity_score",
        "mandatory_coverage_pct",
        "experience_years",
    }
    key_name = sort_by if sort_by in valid_keys else "final_score"

    present = [c for c in ranked if getattr(c, key_name) is not None]
    missing = [c for c in ranked if getattr(c, key_name) is None]
    present.sort(key=lambda c: getattr(c, key_name), reverse=not ascending)
    return present + missing


# ---------------------------------------------------------------------------
# Feature 4: Candidate Skill Gap Roadmap (Informational Only)
# ---------------------------------------------------------------------------

_ROADMAP_GUIDES: dict[str, str] = {
    "docker": "Learn Docker fundamentals: images, containers, Dockerfile, volumes, and docker-compose.",
    "kubernetes": "Study Kubernetes core objects (Pods, Deployments, Services, Ingress) and cluster scaling.",
    "aws": "Understand AWS core services (IAM, EC2, S3, RDS, Lambda) and basic cloud architecture.",
    "azure": "Explore Azure fundamentals (Resource Groups, App Service, Storage, AKS, Entra ID).",
    "gcp": "Learn Google Cloud basics (Cloud Run, BigQuery, Cloud Storage, GKE, IAM).",
    "python": "Strengthen Python data structures, OOP, virtual environments, and standard library modules.",
    "sql": "Practice SQL joins, aggregations, window functions, indexing, and query optimization.",
    "postgresql": "Learn PostgreSQL schema design, JSONB, indexes, CTEs, and transactions.",
    "scikit-learn": "Practice end-to-end ML pipelines (preprocessing, cross-validation, metrics, tuning).",
    "pytorch": "Build neural networks with PyTorch tensors, autograd, DataLoaders, and training loops.",
    "tensorflow": "Learn Keras/TensorFlow model building, callbacks, evaluation, and deployment.",
    "machine learning": "Master supervised/unsupervised learning, bias-variance tradeoff, and validation.",
    "natural language processing": "Study tokenization, TF-IDF, embeddings, NER, and transformer basics.",
    "fastapi": "Build async REST APIs with Pydantic validation, dependency injection, and OpenAPI docs.",
    "django": "Learn Django models, ORM, migrations, authentication, and Django REST Framework.",
    "react": "Practice React components, hooks, state management, routing, and API integration.",
    "react.js": "Practice React components, hooks, state management, routing, and API integration.",
    "node.js": "Understand Node.js event loop, Express routing, middleware, and async error handling.",
    "ci/cd": "Set up automated build, test, and deploy pipelines using GitHub Actions or GitLab CI.",
    "terraform": "Learn Infrastructure as Code (providers, state files, modules, plan/apply workflows).",
    "git": "Practice branching, rebasing, pull requests, conflict resolution, and release tagging.",
    "tableau": "Build interactive dashboards, calculated fields, filters, and data storytelling views.",
    "power bi": "Learn Power Query ETL, DAX measures, star schema modeling, and interactive reports.",
}


def generate_skill_gap_roadmap(
    matched_mandatory: Sequence[str],
    missing_mandatory: Sequence[str],
    missing_preferred: Sequence[str],
    additional_skills: Sequence[str],
) -> dict[str, Any]:
    """Build an informational learning roadmap from missing job requirements."""
    roadmap_steps: list[dict[str, Any]] = []
    step_num = 1

    for sk in missing_mandatory:
        guide = _ROADMAP_GUIDES.get(
            sk.lower(),
            f"Study {sk} fundamentals, official documentation, and build a small hands-on project.",
        )
        roadmap_steps.append(
            {
                "step": step_num,
                "skill": sk,
                "priority": "High (Mandatory requirement)",
                "suggestion": guide,
            }
        )
        step_num += 1

    for sk in missing_preferred:
        guide = _ROADMAP_GUIDES.get(
            sk.lower(),
            f"Explore core concepts of {sk} and apply it to an existing portfolio project.",
        )
        roadmap_steps.append(
            {
                "step": step_num,
                "skill": sk,
                "priority": "Medium (Preferred requirement)",
                "suggestion": guide,
            }
        )
        step_num += 1

    return {
        "present_mandatory": list(matched_mandatory),
        "missing_mandatory": list(missing_mandatory),
        "missing_preferred": list(missing_preferred),
        "additional_skills": list(additional_skills),
        "roadmap_steps": roadmap_steps,
        "disclaimer": (
            "This roadmap is an informational development suggestion only. "
            "Completing these items does not represent a hiring score or guarantee qualification."
        ),
    }


# ---------------------------------------------------------------------------
# Export Helpers (CSV & Excel bytes)
# ---------------------------------------------------------------------------

def rankings_to_dataframe(ranked: Sequence[RankedCandidate]) -> pd.DataFrame:
    """Convert ranked candidates into a clean pandas DataFrame."""
    if not ranked:
        return pd.DataFrame(
            columns=[
                "Rank", "Candidate Code", "Candidate Name", "Final Score (%)",
                "Skill Score (%)", "Text Similarity (%)", "Experience Score (%)",
                "Education Score (%)", "Mandatory Matched", "Mandatory Missing",
                "Preferred Matched", "Preferred Missing", "Additional Skills",
                "Experience (Years)", "Education", "Status", "Resume File",
            ]
        )
    return pd.DataFrame([c.to_flat_dict() for c in ranked])


def export_rankings_csv(ranked: Sequence[RankedCandidate]) -> bytes:
    """Export rankings to UTF-8 CSV bytes."""
    df = rankings_to_dataframe(ranked)
    return df.to_csv(index=False).encode("utf-8-sig")


def export_rankings_excel(ranked: Sequence[RankedCandidate]) -> bytes:
    """Export rankings to XLSX bytes using openpyxl."""
    df = rankings_to_dataframe(ranked)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Candidate Rankings")
    return buf.getvalue()
