"""Page 5: Candidate Rankings — Configurable Weights, Screening Runner, Filters & Export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.scoring_config import ScoringWeights
from config.settings import CANDIDATE_STATUSES
from database.db import get_session
from database.repository import get_default_scoring_config, list_jobs, update_candidate_status
from modules.ranking_engine import (
    export_rankings_csv,
    export_rankings_excel,
    filter_rankings,
    rankings_to_dataframe,
    sort_rankings,
)
from services.screening_service import get_session_rankings, run_screening_session

user = st.session_state.get("user")
if not user:
    st.warning("Please sign in from the main page first.")
    st.stop()

st.markdown(
    """
    <div class="hs-hero">
        <h1>🏆 Candidate Rankings & Screening</h1>
        <p>Configure weights summing to 100%, run reproducible screening sessions, filter, sort, and export results.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with get_session() as db:
    jobs = list_jobs(db, active_only=True)
    default_cfg = get_default_scoring_config(db)

if not jobs:
    st.info("Create at least one active job description on **Manage Jobs** before running screening.")
    st.stop()

job_opts = {f"{j.title} ({j.job_code} • v{j.version})": j.id for j in jobs}
selected_job_label = st.selectbox("Target Job Description", list(job_opts.keys()))
selected_job_id = job_opts[selected_job_label]

with st.expander("⚙️ Configure Scoring Weights (must sum to 100%)", expanded=True):
    wc1, wc2, wc3, wc4 = st.columns(4)
    w_skill = wc1.number_input("Skill Match %", 0.0, 100.0, float(default_cfg.skill_weight), 5.0)
    w_sim = wc2.number_input("TF-IDF Text Similarity %", 0.0, 100.0, float(default_cfg.similarity_weight), 5.0)
    w_exp = wc3.number_input("Experience Relevance %", 0.0, 100.0, float(default_cfg.experience_weight), 5.0)
    w_edu = wc4.number_input("Education Relevance %", 0.0, 100.0, float(default_cfg.education_weight), 5.0)
    total_w = w_skill + w_sim + w_exp + w_edu
    if abs(total_w - 100.0) > 0.01:
        st.error(f"Weights currently sum to **{total_w:.1f}%** — adjust them to equal **100.0%**.")
    else:
        st.success(f"Valid configuration — Total weight: **{total_w:.1f}%**")

    run_notes = st.text_input("Session Notes (optional)", placeholder="e.g., Initial batch review")
    if st.button("🚀 Run Screening Session", type="primary", disabled=(abs(total_w - 100.0) > 0.01)):
        try:
            weights = ScoringWeights(
                skill_weight=w_skill,
                similarity_weight=w_sim,
                experience_weight=w_exp,
                education_weight=w_edu,
                mandatory_skill_share=default_cfg.mandatory_skill_share,
                preferred_skill_share=default_cfg.preferred_skill_share,
            )
            with get_session() as db:
                scr_session, ranked = run_screening_session(
                    session=db,
                    job_id=selected_job_id,
                    weights=weights,
                    created_by=user["id"],
                    notes=run_notes or None,
                )
            st.session_state["last_session_id"] = scr_session.id
            st.session_state["last_session_code"] = scr_session.session_code
            st.success(f"Screening session **`{scr_session.session_code}`** saved with **{len(ranked)}** ranked candidate(s)!")
        except Exception as exc:
            st.error(f"Screening failed: {exc}")

session_id = st.session_state.get("last_session_id")
if not session_id:
    st.info("Click **Run Screening Session** above, or open a saved session from **Screening History**.")
    st.stop()

with get_session() as db:
    ranked_all = get_session_rankings(db, session_id)

if not ranked_all:
    st.warning("No eligible processed resumes were found to rank.")
    st.stop()

# Filter controls
st.markdown(f"### Session `{st.session_state.get('last_session_code', session_id)}` — Filters & Export")
fc1, fc2, fc3, fc4 = st.columns(4)
search_q = fc1.text_input("Search name / ID / skill")
skill_filter = fc2.text_input("Must include skills (comma-sep)")
edu_filter = fc3.text_input("Education contains")
min_score = fc4.slider("Minimum Score %", 0.0, 100.0, 0.0, 1.0)

sc1, sc2, sc3 = st.columns(3)
status_filter = sc1.multiselect("Filter by Status", list(CANDIDATE_STATUSES))
sort_by = sc2.selectbox(
    "Sort By",
    ["final_score", "skill_score", "similarity_score", "mandatory_coverage_pct", "experience_years", "rank"],
)
sort_asc = sc3.checkbox("Sort Ascending", value=False)

filtered = filter_rankings(
    ranked_all,
    search_query=search_q or None,
    required_skills=[s.strip() for s in skill_filter.split(",") if s.strip()] or None,
    education_query=edu_filter or None,
    statuses=status_filter or None,
    min_score=min_score if min_score > 0 else None,
)
filtered = sort_rankings(filtered, sort_by=sort_by, ascending=sort_asc)

df_show = rankings_to_dataframe(filtered).copy()
for _col in ("Experience Score (%)", "Education Score (%)", "Experience (Years)"):
    if _col in df_show.columns:
        df_show[_col] = df_show[_col].astype(str)
st.dataframe(df_show, width='stretch', hide_index=True)

dl1, dl2, _ = st.columns([1, 1, 2])
dl1.download_button(
    "⬇️ Download CSV",
    data=export_rankings_csv(filtered),
    file_name=f"hiresense_rankings_{st.session_state.get('last_session_code', session_id)}.csv",
    mime="text/csv",
)
dl2.download_button(
    "⬇️ Download Excel (.xlsx)",
    data=export_rankings_excel(filtered),
    file_name=f"hiresense_rankings_{st.session_state.get('last_session_code', session_id)}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

# Quick status update panel
st.divider()
st.markdown("#### Quick Candidate Status Update")
qc1, qc2, qc3 = st.columns([2, 1.5, 1])
cand_pick = {f"#{r.rank} {r.display_name} ({r.candidate_code}) — {r.final_score:.1f}%": r.candidate_id for r in filtered}
if cand_pick:
    pick_lbl = qc1.selectbox("Candidate", list(cand_pick.keys()))
    new_stat = qc2.selectbox("New Status", list(CANDIDATE_STATUSES))
    if qc3.button("Apply Status", type="primary"):
        with get_session() as db:
            update_candidate_status(db, cand_pick[pick_lbl], new_stat, job_id=selected_job_id, changed_by=user["id"])
        st.success("Status updated!")
        st.rerun()
