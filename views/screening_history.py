"""Page 9: Screening Session History & Reproducibility (Feature 9)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st
from sqlalchemy import func, select

from database.db import get_session
from database.models import Job, ScreeningResult, ScreeningSession
from modules.ranking_engine import rankings_to_dataframe
from services.screening_service import get_session_rankings

st.markdown(
    """
    <div class="hs-hero">
        <h1>🕒 Screening Session History</h1>
        <p>Reopen immutable past screening runs and inspect the exact weights, requirements, and algorithm version used.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with get_session() as db:
    rows = db.execute(
        select(ScreeningSession, Job.title)
        .join(Job, Job.id == ScreeningSession.job_id)
        .order_by(ScreeningSession.created_at.desc())
    ).all()
    summary = []
    session_meta = {}
    for ss, jt in rows:
        cnt = db.scalar(
            select(func.count(ScreeningResult.id)).where(ScreeningResult.session_id == ss.id)
        ) or 0
        avg_s = db.scalar(
            select(func.avg(ScreeningResult.final_score)).where(ScreeningResult.session_id == ss.id)
        )
        summary.append(
            {
                "Session Code": ss.session_code,
                "Job Title": jt,
                "Job Version": f"v{ss.job_version}",
                "Candidates": cnt,
                "Avg Score (%)": f"{float(avg_s):.2f}" if avg_s is not None else "N/A",
                "Algorithm": ss.algorithm_version,
                "Date": ss.created_at.strftime("%Y-%m-%d %H:%M") if ss.created_at else "",
                "Notes": ss.notes or "",
            }
        )
        session_meta[ss.session_code] = {
            "id": ss.id,
            "job_title": jt,
            "job_version": ss.job_version,
            "algorithm": ss.algorithm_version,
            "weights": json.loads(ss.weights_snapshot_json or "{}"),
            "requirements": json.loads(ss.requirements_snapshot_json or "[]"),
        }

if not summary:
    st.info("No screening sessions saved yet. Run your first session on **Candidate Rankings**.")
    st.stop()

st.dataframe(pd.DataFrame(summary), width='stretch', hide_index=True)

sel_code = st.selectbox("Inspect Saved Session", list(session_meta.keys()))
meta = session_meta[sel_code]

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### Scoring Weights Snapshot")
    st.json(meta["weights"])
with c2:
    st.markdown("#### Requirements Snapshot")
    if meta["requirements"]:
        st.dataframe(pd.DataFrame(meta["requirements"]), width='stretch', hide_index=True)
    else:
        st.caption("No requirements recorded.")

with get_session() as db:
    reloaded = get_session_rankings(db, meta["id"])

st.markdown("#### Reconstructed Candidate Rankings")
_df_hist = rankings_to_dataframe(reloaded).copy()
for _col in ("Experience Score (%)", "Education Score (%)", "Experience (Years)"):
    if _col in _df_hist.columns:
        _df_hist[_col] = _df_hist[_col].astype(str)
st.dataframe(_df_hist, width='stretch', hide_index=True)

if st.button("Open This Session in Candidate Rankings", type="primary"):
    st.session_state["last_session_id"] = meta["id"]
    st.session_state["last_session_code"] = sel_code
    st.success(f"Loaded `{sel_code}` — switch to **Candidate Rankings** in the sidebar.")
