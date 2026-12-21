"""Page 10: Explainable AI PDF Reports & Session Exports (Feature 7)."""

from __future__ import annotations

import json

import streamlit as st
from sqlalchemy import select

from database.db import get_session
from database.models import CandidateSkill, Job, Resume, ScreeningSession
from modules.evidence_extractor import build_requirement_evidence, detect_resume_uncertainties
from modules.ranking_engine import export_rankings_csv, export_rankings_excel
from modules.report_generator import generate_candidate_decision_pdf
from services.screening_service import get_session_rankings

st.markdown(
    """
    <div class="hs-hero">
        <h1>📄 Reports & Exports</h1>
        <p>Generate downloadable Explainable AI PDF candidate decision reports and CSV/Excel ranking exports.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with get_session() as db:
    sessions = db.execute(
        select(ScreeningSession, Job.title, Job.department)
        .join(Job, Job.id == ScreeningSession.job_id)
        .order_by(ScreeningSession.created_at.desc())
    ).all()
    if not sessions:
        st.info("No screening sessions available yet. Run screening on **Candidate Rankings** first.")
        st.stop()
    sess_opts = {
        f"{ss.session_code} — {jt} ({ss.created_at.strftime('%Y-%m-%d %H:%M')})": (ss.id, ss.session_code, jt, dept)
        for ss, jt, dept in sessions
    }

sel_lbl = st.selectbox("Select Screening Session", list(sess_opts.keys()))
sess_id, sess_code, job_title, department = sess_opts[sel_lbl]

with get_session() as db:
    ranked = get_session_rankings(db, sess_id)

if not ranked:
    st.warning("This session contains no candidate results.")
    st.stop()

st.markdown("#### Full Session Exports")
e1, e2, _ = st.columns([1, 1, 2])
e1.download_button(
    "⬇️ Download Session CSV",
    data=export_rankings_csv(ranked),
    file_name=f"hiresense_{sess_code}.csv",
    mime="text/csv",
)
e2.download_button(
    "⬇️ Download Session Excel",
    data=export_rankings_excel(ranked),
    file_name=f"hiresense_{sess_code}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

st.divider()
st.markdown("#### Explainable AI Candidate Decision Report (PDF)")
cand_opts = {f"#{r.rank} {r.display_name} ({r.candidate_code}) — {r.final_score:.1f}%": r for r in ranked}
target = cand_opts[st.selectbox("Choose Candidate for PDF Report", list(cand_opts.keys()))]

if st.button("Generate PDF Decision Report", type="primary"):
    with get_session() as db:
        resume = db.get(Resume, target.resume_id)
        skills = db.execute(select(CandidateSkill).where(CandidateSkill.resume_id == target.resume_id)).scalars().all()
        profile_dict = json.loads(resume.parsed_json or "{}") if resume else {}
        skill_dicts = [
            {
                "skill_name": s.skill_name,
                "evidence_sentence": s.evidence_sentence,
                "page_number": s.page_number,
                "mention_count": s.mention_count,
                "verification_status": s.verification_status,
                "confidence": s.confidence,
            }
            for s in skills
        ]
        req_types = {
            **{k: "mandatory" for k in target.matched_mandatory},
            **{k: "preferred" for k in target.matched_preferred},
        }
        ev_recs = build_requirement_evidence(
            target.matched_mandatory + target.matched_preferred, skill_dicts, req_types
        )
        unc_flags = detect_resume_uncertainties(resume.raw_text or "" if resume else "", profile_dict, skill_dicts)

    pdf_bytes = generate_candidate_decision_pdf(
        candidate_code=target.candidate_code,
        display_name=target.display_name,
        job_title=job_title,
        department=department,
        resume_filename=target.resume_filename,
        rank=target.rank,
        final_score=target.final_score,
        skill_score=target.skill_score,
        similarity_score=target.similarity_score,
        experience_score=target.experience_score,
        education_score=target.education_score,
        experience_years=target.experience_years,
        highest_degree=target.highest_degree,
        matched_mandatory=target.matched_mandatory,
        missing_mandatory=target.missing_mandatory,
        matched_preferred=target.matched_preferred,
        missing_preferred=target.missing_preferred,
        additional_skills=target.additional_skills,
        explanation_reasons=target.explanation_reasons,
        evidence_records=[e.to_dict() for e in ev_recs],
        uncertainty_flags=[u.to_dict() for u in unc_flags],
        effective_weights=target.effective_weights,
        session_code=sess_code,
    )
    st.session_state["last_pdf_bytes"] = pdf_bytes
    st.session_state["last_pdf_name"] = f"HireSense_Report_{target.candidate_code}_{sess_code}.pdf"
    st.success("PDF decision report generated! Click below to download.")

if "last_pdf_bytes" in st.session_state:
    st.download_button(
        "⬇️ Download PDF Report",
        data=st.session_state["last_pdf_bytes"],
        file_name=st.session_state["last_pdf_name"],
        mime="application/pdf",
        type="primary",
    )
