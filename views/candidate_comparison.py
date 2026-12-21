"""Page 6: Candidate Comparison Workspace (Feature 10 — 2 to 5 candidates side by side)."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import select

from database.db import get_session
from database.models import CandidateSkill, Resume, ScreeningSession
from modules.evidence_extractor import detect_resume_uncertainties
from services.screening_service import get_session_rankings

st.markdown(
    """
    <div class="hs-hero">
        <h1>⚖️ Candidate Comparison Workspace</h1>
        <p>Compare 2 to 5 candidates side by side across scores, skill coverage, evidence, and uncertainty indicators.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with get_session() as db:
    sessions = db.execute(select(ScreeningSession).order_by(ScreeningSession.created_at.desc())).scalars().all()
    if not sessions:
        st.info("Run a screening session on **Candidate Rankings** first.")
        st.stop()
    sess_opts = {f"{s.session_code} (Job v{s.job_version} • {s.created_at.strftime('%Y-%m-%d %H:%M')})": s.id for s in sessions}

sel_sess_lbl = st.selectbox("Select Screening Session", list(sess_opts.keys()))
with get_session() as db:
    ranked = get_session_rankings(db, sess_opts[sel_sess_lbl])

if len(ranked) < 2:
    st.warning("Need at least 2 screened candidates in this session to compare.")
    st.stop()

cand_opts = {f"#{r.rank} {r.display_name} ({r.candidate_code}) — {r.final_score:.1f}%": r for r in ranked}
default_sel = list(cand_opts.keys())[: min(3, len(cand_opts))]
chosen_labels = st.multiselect("Select 2 to 5 Candidates", list(cand_opts.keys()), default=default_sel, max_selections=5)

if len(chosen_labels) < 2:
    st.info("Please select at least 2 candidates.")
    st.stop()

selected = [cand_opts[lbl] for lbl in chosen_labels]

# Enrich with evidence & uncertainty counts from SQLite
comparison_rows = []
chart_rows = []
with get_session() as db:
    for r in selected:
        skills = db.execute(select(CandidateSkill).where(CandidateSkill.resume_id == r.resume_id)).scalars().all()
        resume = db.get(Resume, r.resume_id)
        profile_dict = json.loads(resume.parsed_json or "{}") if resume else {}
        skill_dicts = [
            {
                "skill_name": s.skill_name,
                "mention_count": s.mention_count,
                "verification_status": s.verification_status,
                "evidence_sentence": s.evidence_sentence,
            }
            for s in skills
        ]
        verified_cnt = sum(1 for s in skill_dicts if s["verification_status"] == "Verified from resume text")
        unc_cnt = len(detect_resume_uncertainties(resume.raw_text or "" if resume else "", profile_dict, skill_dicts))
        projects_cnt = len(profile_dict.get("projects", []))

        comparison_rows.append(
            {
                "Candidate": f"{r.display_name} ({r.candidate_code})",
                "Overall Match (%)": r.final_score,
                "Mandatory Coverage (%)": f"{r.mandatory_coverage_pct:.1f}%" if r.mandatory_coverage_pct is not None else "N/A",
                "Preferred Coverage (%)": f"{r.preferred_coverage_pct:.1f}%" if r.preferred_coverage_pct is not None else "N/A",
                "Text Similarity (%)": r.similarity_score,
                "Experience (Yrs)": f"{r.experience_years:g}" if r.experience_years is not None else "Unavailable",
                "Education": r.highest_degree or "Unavailable",
                "Relevant Projects": projects_cnt,
                "Verified Skills": verified_cnt,
                "Uncertainty Flags": unc_cnt,
                "Missing Mandatory": ", ".join(r.missing_mandatory) or "None",
            }
        )
        chart_rows.extend(
            [
                {"Candidate": r.display_name, "Metric": "Overall Match", "Score": r.final_score},
                {"Candidate": r.display_name, "Metric": "Skill Match", "Score": r.skill_score},
                {"Candidate": r.display_name, "Metric": "Text Similarity", "Score": r.similarity_score},
            ]
        )

fig = px.bar(
    pd.DataFrame(chart_rows),
    x="Metric",
    y="Score",
    color="Candidate",
    barmode="group",
    range_y=[0, 100],
    title="Side-by-Side Score Breakdown",
)
st.plotly_chart(fig, width='stretch')
st.dataframe(pd.DataFrame(comparison_rows), width='stretch', hide_index=True)

st.markdown(
    """
    <div class="hs-disclaimer">
        <strong>Note:</strong> HireSense AI highlights differences across multiple dimensions rather than
        automatically recommending a single candidate based on one percentage score.
    </div>
    """,
    unsafe_allow_html=True,
)
