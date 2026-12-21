"""Page 1: Recruiter Dashboard — strictly driven by live SQLite database records."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import func, select

from database.db import get_session
from database.models import Candidate, Job, ScreeningResult, ScreeningSession
from database.repository import get_dashboard_metrics
from services.sample_loader import load_real_dataset_examples


def _kpi_card(label: str, value: str, sub: str = "") -> str:
    return f"""
    <div class="hs-kpi-card">
        <div class="hs-kpi-label">{label}</div>
        <div class="hs-kpi-value">{value}</div>
        <div class="hs-kpi-sub">{sub}</div>
    </div>
    """


st.markdown(
    """
    <div class="hs-hero">
        <h1>📊 Recruiter Intelligence Dashboard</h1>
        <p>Live metrics computed directly from uploaded resumes, jobs, and screening sessions in SQLite.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with get_session() as db:
    metrics = get_dashboard_metrics(db)

if metrics["total_resumes"] == 0 or metrics["active_jobs"] == 0:
    st.info(
        "Want to explore HireSense AI immediately with **real documents**? "
        "Click below to ingest actual PDF resumes from your downloaded Kaggle dataset "
        "(`INFORMATION-TECHNOLOGY`, `ENGINEERING`, `ACCOUNTANT`) and real job descriptions "
        "(with protected `Preference` stripped), then run a real screening session."
    )
    if st.button("🚀 Load Real Dataset Examples (Kaggle PDFs + Jobs)", type="primary"):
        curr_uid = (st.session_state.get("user") or {}).get("id")
        with st.spinner("Ingesting real PDFs, parsing skills, and running TF-IDF screening..."):
            with get_session() as db:
                res = load_real_dataset_examples(db, actor_id=curr_uid, pdfs_per_category=3)
        st.success(
            f"Loaded **{res['resumes_ingested']}** real resume(s), **{res['jobs_created']}** job(s), "
            f"and ran **{res['sessions_run']}** screening session(s)!"
        )
        st.rerun()

with get_session() as db:

    # Latest screening session top candidates chart data
    latest_session = db.execute(
        select(ScreeningSession).order_by(ScreeningSession.created_at.desc())
    ).scalars().first()
    latest_ranking_rows = []
    latest_job_title = None
    if latest_session:
        job_obj = db.get(Job, latest_session.job_id)
        latest_job_title = job_obj.title if job_obj else f"Job #{latest_session.job_id}"
        res_rows = db.execute(
            select(ScreeningResult, Candidate)
            .join(Candidate, Candidate.id == ScreeningResult.candidate_id)
            .where(ScreeningResult.session_id == latest_session.id)
            .order_by(ScreeningResult.rank.asc())
            .limit(12)
        ).all()
        for r, c in res_rows:
            latest_ranking_rows.append(
                {
                    "Candidate": c.full_name or c.candidate_code,
                    "Score (%)": r.final_score,
                    "Skill (%)": r.skill_score,
                    "Similarity (%)": r.similarity_score,
                }
            )

    # Job-wise average score comparison
    job_comp_rows = db.execute(
        select(
            Job.title,
            func.count(ScreeningResult.id).label("screened"),
            func.avg(ScreeningResult.final_score).label("avg_score"),
        )
        .join(ScreeningSession, ScreeningSession.job_id == Job.id)
        .join(ScreeningResult, ScreeningResult.session_id == ScreeningSession.id)
        .group_by(Job.id, Job.title)
        .order_by(func.avg(ScreeningResult.final_score).desc())
    ).all()

    # Recent screening history
    history_rows = db.execute(
        select(ScreeningSession, Job.title)
        .join(Job, Job.id == ScreeningSession.job_id)
        .order_by(ScreeningSession.created_at.desc())
        .limit(8)
    ).all()
    history_data = []
    for ss, jt in history_rows:
        cnt = db.scalar(
            select(func.count(ScreeningResult.id)).where(ScreeningResult.session_id == ss.id)
        ) or 0
        history_data.append(
            {
                "Session": ss.session_code,
                "Job Title": jt,
                "Job Version": f"v{ss.job_version}",
                "Candidates": cnt,
                "Algorithm": ss.algorithm_version,
                "Created": ss.created_at.strftime("%Y-%m-%d %H:%M") if ss.created_at else "",
            }
        )

# KPI Row 1
c1, c2, c3, c4 = st.columns(4)
c1.markdown(_kpi_card("Uploaded Resumes", str(metrics["total_resumes"]), "All uploads incl. duplicates/failed"), unsafe_allow_html=True)
c2.markdown(_kpi_card("Processed Resumes", str(metrics["processed_resumes"]), f"{metrics['duplicate_resumes']} duplicate(s)"), unsafe_allow_html=True)
c3.markdown(_kpi_card("Failed Extractions", str(metrics["failed_resumes"]), "Check Upload Resumes for errors"), unsafe_allow_html=True)
c4.markdown(_kpi_card("Active Jobs", str(metrics["active_jobs"]), "Open screening roles"), unsafe_allow_html=True)

st.write("")
# KPI Row 2
c5, c6, c7, c8 = st.columns(4)
avg_txt = f"{metrics['average_matching_score']:.1f}%" if metrics["average_matching_score"] is not None else "N/A"
c5.markdown(_kpi_card("Candidates Screened", str(metrics["candidates_screened"]), "Unique evaluated candidates"), unsafe_allow_html=True)
c6.markdown(_kpi_card("Shortlisted", str(metrics["shortlisted_candidates"]), "Human-marked status"), unsafe_allow_html=True)
c7.markdown(_kpi_card("Avg Match Score", avg_txt, "Across all saved sessions"), unsafe_allow_html=True)
c8.markdown(_kpi_card("Unique Top Skills", str(len(metrics["skill_distribution"])), "Extracted from real resumes"), unsafe_allow_html=True)

st.write("")

# Charts Row
left_col, right_col = st.columns(2)
with left_col:
    st.markdown("#### Top Candidate Ranking (Latest Session)")
    if latest_ranking_rows:
        df_rank = pd.DataFrame(latest_ranking_rows)
        fig = px.bar(
            df_rank,
            x="Score (%)",
            y="Candidate",
            orientation="h",
            color="Score (%)",
            color_continuous_scale="Blues",
            range_x=[0, 100],
            title=f"Role: {latest_job_title}",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width='stretch')
    else:
        st.info("No screening sessions run yet. Upload resumes, create a job, and run screening on **Candidate Rankings**.")

with right_col:
    st.markdown("#### Candidate Skill Distribution")
    if metrics["skill_distribution"]:
        df_sk = pd.DataFrame(metrics["skill_distribution"])
        fig_sk = px.bar(
            df_sk,
            x="count",
            y="skill",
            orientation="h",
            color="count",
            color_continuous_scale="Teal",
            title="Most Frequent Verified/Extracted Skills",
        )
        fig_sk.update_layout(yaxis={"categoryorder": "total ascending"}, height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_sk, width='stretch')
    else:
        st.info("No extracted skills yet. Upload resumes on **Upload Resumes** to populate real skill analytics.")

# Job-wise comparison
st.markdown("#### Job-Wise Candidate Score Comparison")
if job_comp_rows:
    df_jc = pd.DataFrame(
        [{"Job Title": r[0], "Evaluations": int(r[1]), "Average Score (%)": round(float(r[2]), 2)} for r in job_comp_rows]
    )
    fig_jc = px.bar(
        df_jc,
        x="Job Title",
        y="Average Score (%)",
        text="Evaluations",
        color="Average Score (%)",
        color_continuous_scale="Purples",
        range_y=[0, 100],
    )
    fig_jc.update_traces(texttemplate="%{text} evals", textposition="outside")
    fig_jc.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_jc, width='stretch')
else:
    st.info("Run screening across one or more jobs to compare average candidate scores per role.")

# Screening History + Recent Activities
h_col, a_col = st.columns([1.3, 1])
with h_col:
    st.markdown("#### Recent Screening History")
    if history_data:
        st.dataframe(pd.DataFrame(history_data), width='stretch', hide_index=True)
    else:
        st.caption("No screening history recorded yet.")

with a_col:
    st.markdown("#### Recent Activity Log")
    if metrics["recent_activities"]:
        df_act = pd.DataFrame(metrics["recent_activities"])
        st.dataframe(df_act, width='stretch', hide_index=True)
    else:
        st.caption("No activity logged yet.")
