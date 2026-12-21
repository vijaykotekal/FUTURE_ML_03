"""Page 8: Candidate Skill Gap Analysis & Learning Roadmap (Feature 4)."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import select

from database.db import get_session
from database.models import Candidate, CandidateSkill, Resume
from database.repository import list_jobs
from modules.ranking_engine import generate_skill_gap_roadmap
from modules.scoring_engine import RequirementItem, compute_weighted_score

st.markdown(
    """
    <div class="hs-hero">
        <h1>🗺️ Candidate Skill Gap Roadmap</h1>
        <p>Identify present, missing mandatory, missing preferred, and additional skills with prioritized learning suggestions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with get_session() as db:
    jobs = list_jobs(db, active_only=True)
    cands = db.execute(select(Candidate).order_by(Candidate.created_at.desc())).scalars().all()

if not jobs or not cands:
    st.info("Upload resumes and create at least one job description to analyze skill gaps.")
    st.stop()

c1, c2 = st.columns(2)
job_opts = {f"{j.title} ({j.job_code})": j for j in jobs}
cand_opts = {f"{c.full_name or c.candidate_code} ({c.candidate_code})": c.id for c in cands}

sel_job = job_opts[c1.selectbox("Target Job", list(job_opts.keys()))]
sel_cand_id = cand_opts[c2.selectbox("Candidate", list(cand_opts.keys()))]

with get_session() as db:
    resume = db.execute(
        select(Resume)
        .where(Resume.candidate_id == sel_cand_id, Resume.extraction_status == "success", Resume.is_duplicate.is_(False))
        .order_by(Resume.uploaded_at.desc())
    ).scalars().first()
    if resume is None:
        st.warning("No processed resume found for this candidate.")
        st.stop()
    cand_skills = [
        s.skill_name
        for s in db.execute(select(CandidateSkill).where(CandidateSkill.resume_id == resume.id)).scalars().all()
    ]

reqs = [
    RequirementItem(r.skill_name, r.normalized_key, r.requirement_type, r.importance_weight)
    for r in sel_job.requirements
]
bd = compute_weighted_score(cand_skills, reqs, similarity_score=0.0)
roadmap = generate_skill_gap_roadmap(
    bd.matched_mandatory, bd.missing_mandatory, bd.missing_preferred, bd.additional_skills
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Mandatory Present", len(roadmap["present_mandatory"]))
k2.metric("Missing Mandatory", len(roadmap["missing_mandatory"]))
k3.metric("Missing Preferred", len(roadmap["missing_preferred"]))
k4.metric("Additional Skills", len(roadmap["additional_skills"]))

st.markdown("#### Skill Breakdown")
b1, b2 = st.columns(2)
with b1:
    st.success(f"**Present Mandatory:** {', '.join(roadmap['present_mandatory']) or 'None'}")
    st.info(f"**Additional Candidate Skills:** {', '.join(roadmap['additional_skills']) or 'None'}")
with b2:
    st.error(f"**Missing Mandatory:** {', '.join(roadmap['missing_mandatory']) or 'None'}")
    st.warning(f"**Missing Preferred:** {', '.join(roadmap['missing_preferred']) or 'None'}")

st.markdown("#### Suggested Development Roadmap")
if roadmap["roadmap_steps"]:
    st.dataframe(pd.DataFrame(roadmap["roadmap_steps"]), width='stretch', hide_index=True)
else:
    st.success("All listed job requirements are already present in this candidate's resume!")

st.markdown(f'<div class="hs-disclaimer">{roadmap["disclaimer"]}</div>', unsafe_allow_html=True)
