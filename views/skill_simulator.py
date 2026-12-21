"""Page 7: Interactive Skill Impact Simulator (Feature 1)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import select

from config.scoring_config import ScoringWeights
from database.db import get_session
from database.models import Candidate, CandidateSkill, Job, Resume
from database.repository import get_default_scoring_config, list_jobs
from modules.scoring_engine import RequirementItem
from modules.similarity_engine import compute_single_similarity
from modules.skill_impact_simulator import simulate_requirement_changes

st.markdown(
    """
    <div class="hs-hero">
        <h1>🎛️ Skill Impact Simulator</h1>
        <p>Test how a candidate's score changes when <strong>job requirements</strong> or weights are adjusted — without altering the candidate's resume.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with get_session() as db:
    jobs = list_jobs(db, active_only=True)
    cands = db.execute(select(Candidate).order_by(Candidate.created_at.desc())).scalars().all()
    default_cfg = get_default_scoring_config(db)

if not jobs or not cands:
    st.info("Upload at least one resume and create at least one job description to use the simulator.")
    st.stop()

col_j, col_c = st.columns(2)
job_opts = {f"{j.title} ({j.job_code})": j for j in jobs}
cand_opts = {f"{c.full_name or c.candidate_code} ({c.candidate_code})": c.id for c in cands}

sel_job = job_opts[col_j.selectbox("Job Description", list(job_opts.keys()))]
sel_cand_id = cand_opts[col_c.selectbox("Candidate", list(cand_opts.keys()))]

with get_session() as db:
    cand = db.get(Candidate, sel_cand_id)
    resume = db.execute(
        select(Resume)
        .where(Resume.candidate_id == sel_cand_id, Resume.extraction_status == "success", Resume.is_duplicate.is_(False))
        .order_by(Resume.uploaded_at.desc())
    ).scalars().first()
    if resume is None:
        st.warning("Selected candidate has no processed resume.")
        st.stop()
    cand_skills = [
        s.skill_name
        for s in db.execute(select(CandidateSkill).where(CandidateSkill.resume_id == resume.id)).scalars().all()
    ]
    job_fresh = db.get(Job, sel_job.id)
    base_reqs = [
        RequirementItem(r.skill_name, r.normalized_key, r.requirement_type, r.importance_weight)
        for r in job_fresh.requirements
    ]

jd_text = f"{sel_job.title}\n{sel_job.description}\n" + " ".join(r.skill_name for r in base_reqs)
sim_score_obj = compute_single_similarity(
    jd_text, resume.raw_text or "", sensitive_terms=[t for t in (cand.full_name, cand.email, cand.phone) if t]
)

base_weights = ScoringWeights(
    skill_weight=default_cfg.skill_weight,
    similarity_weight=default_cfg.similarity_weight,
    experience_weight=default_cfg.experience_weight,
    education_weight=default_cfg.education_weight,
    mandatory_skill_share=default_cfg.mandatory_skill_share,
    preferred_skill_share=default_cfg.preferred_skill_share,
)

st.markdown("### Modify Hypothetical Job Requirements")
sim_reqs: list[RequirementItem] = []

for idx, req in enumerate(base_reqs):
    rc1, rc2, rc3, rc4 = st.columns([2, 1.3, 1.5, 0.8])
    rc1.markdown(f"**{req.skill_name}**")
    keep = rc4.checkbox("Keep", value=True, key=f"sim_keep_{idx}")
    new_type = rc2.selectbox(
        "Type",
        ["mandatory", "preferred"],
        index=0 if req.requirement_type == "mandatory" else 1,
        key=f"sim_type_{idx}",
        label_visibility="collapsed",
    )
    new_w = rc3.slider(
        "Weight",
        0.5, 5.0, float(req.importance_weight), 0.5,
        key=f"sim_w_{idx}",
        label_visibility="collapsed",
    )
    if keep:
        sim_reqs.append(RequirementItem(req.skill_name, req.normalized_key, new_type, new_w))

ec1, ec2, ec3 = st.columns(3)
add_skill_name = ec1.text_input("Add hypothetical skill (optional)", placeholder="e.g., Kubernetes")
add_skill_type = ec2.selectbox("New skill type", ["mandatory", "preferred"])
sim_min_exp = ec3.number_input(
    "Simulated min experience (years, -1 = unset)",
    value=float(sel_job.min_experience_years) if sel_job.min_experience_years is not None else -1.0,
    min_value=-1.0,
    step=0.5,
)
if add_skill_name.strip():
    sim_reqs.append(RequirementItem(add_skill_name.strip(), add_skill_name.strip().lower(), add_skill_type, 1.5))

result = simulate_requirement_changes(
    candidate_skills=cand_skills,
    similarity_score=sim_score_obj.similarity_score,
    base_requirements=base_reqs,
    sim_requirements=sim_reqs,
    candidate_experience_years=cand.total_experience_years,
    candidate_degree=cand.highest_degree,
    base_min_experience_years=sel_job.min_experience_years,
    sim_min_experience_years=sim_min_exp if sim_min_exp >= 0 else None,
    base_preferred_education=sel_job.preferred_education,
    sim_preferred_education=sel_job.preferred_education,
    base_weights=base_weights,
    sim_weights=base_weights,
)

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Original Score", f"{result.old_final_score:.2f}%")
m2.metric("Simulated Score", f"{result.new_final_score:.2f}%", delta=f"{result.delta_final_score:+.2f}%")
m3.metric("Skill Match Delta", f"{result.new_skill_score:.2f}%", delta=f"{result.delta_skill_score:+.2f}%")

fig = px.bar(
    pd.DataFrame(
        [
            {"Stage": "Baseline", "Component": "Final Score", "Score": result.old_final_score},
            {"Stage": "Simulated", "Component": "Final Score", "Score": result.new_final_score},
            {"Stage": "Baseline", "Component": "Skill Match", "Score": result.old_skill_score},
            {"Stage": "Simulated", "Component": "Skill Match", "Score": result.new_skill_score},
        ]
    ),
    x="Component",
    y="Score",
    color="Stage",
    barmode="group",
    range_y=[0, 100],
    title="Before vs. After Simulation",
)
st.plotly_chart(fig, width='stretch')

st.markdown("#### What Caused the Change?")
for note in result.changes_summary:
    st.markdown(f"- {note}")

st.markdown(f'<div class="hs-disclaimer">{result.note}</div>', unsafe_allow_html=True)
