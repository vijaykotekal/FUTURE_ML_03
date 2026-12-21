"""Page 4: Detailed Resume Analysis — Profile, Evidence, Ambiguity, Multi-Job & Versions."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import select

from config.settings import CANDIDATE_STATUSES
from database.db import get_session
from database.models import (
    Candidate,
    CandidateSkill,
    Job,
    RecruiterNote,
    Resume,
    ResumeVersion,
)
from database.repository import add_recruiter_note, list_jobs, log_audit_event, update_candidate_status
from modules.evidence_extractor import build_requirement_evidence, detect_resume_uncertainties
from modules.fairness_audit import detect_ignored_sensitive_fields_in_resume
from modules.scoring_engine import RequirementItem
from modules.version_comparator import compare_resume_versions
from services.screening_service import evaluate_candidate_across_jobs

user = st.session_state.get("user")
if not user:
    st.warning("Please sign in from the main page first.")
    st.stop()

st.markdown(
    """
    <div class="hs-hero">
        <h1>🔍 Candidate Resume Analysis</h1>
        <p>Inspect extracted profile fields, verify supporting resume evidence, review uncertainties, compare versions, and run multi-job intelligence.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with get_session() as db:
    cands = db.execute(select(Candidate).order_by(Candidate.created_at.desc())).scalars().all()
    if not cands:
        st.info("No candidates available yet. Upload resumes on **Upload Resumes**.")
        st.stop()
    cand_map = {f"{c.full_name or c.candidate_code} ({c.candidate_code}) — {c.current_status}": c.id for c in cands}

selected_label = st.selectbox("Select Candidate", list(cand_map.keys()))
cand_id = cand_map[selected_label]

with get_session() as db:
    cand = db.get(Candidate, cand_id)
    resume = db.execute(
        select(Resume)
        .where(Resume.candidate_id == cand_id, Resume.extraction_status == "success", Resume.is_duplicate.is_(False))
        .order_by(Resume.uploaded_at.desc())
    ).scalars().first()
    if resume is None:
        st.warning("This candidate has no successfully extracted resume.")
        st.stop()

    cand_skills = db.execute(
        select(CandidateSkill).where(CandidateSkill.resume_id == resume.id)
    ).scalars().all()
    versions = db.execute(
        select(ResumeVersion).where(ResumeVersion.candidate_id == cand_id).order_by(ResumeVersion.version_number.asc())
    ).scalars().all()
    notes = db.execute(
        select(RecruiterNote).where(RecruiterNote.candidate_id == cand_id).order_by(RecruiterNote.created_at.desc())
    ).scalars().all()
    jobs = list_jobs(db, active_only=True)

    profile_dict = json.loads(resume.parsed_json or "{}")
    skill_dicts = [
        {
            "skill_name": s.skill_name,
            "category": s.category,
            "mention_count": s.mention_count,
            "evidence_sentence": s.evidence_sentence,
            "page_number": s.page_number,
            "verification_status": s.verification_status,
            "confidence": s.confidence,
        }
        for s in cand_skills
    ]

tab_profile, tab_evidence, tab_multijob, tab_versions, tab_notes = st.tabs(
    ["Profile & Corrections", "Evidence & Ambiguity Report", "Multi-Job Intelligence", "Resume Version Diff", "Status & Notes"]
)

with tab_profile:
    c1, c2, c3 = st.columns(3)
    c1.metric("Extraction Confidence", f"{resume.extraction_confidence or 0:.0f}%")
    c2.metric("Skills Identified", len(skill_dicts))
    c3.metric("Experience", f"{cand.total_experience_years:g} yr(s)" if cand.total_experience_years is not None else "Unavailable")

    ignored_sensitive = detect_ignored_sensitive_fields_in_resume(resume.raw_text or "")
    if ignored_sensitive:
        st.info(
            f"🛡️ **Fairness Notice:** Detected personal field(s) in resume text ({', '.join(ignored_sensitive)}). "
            "These are **strictly excluded** from all ranking signals."
        )

    st.markdown("#### Edit / Correct Extracted Candidate Information")
    with st.form("correct_candidate_form"):
        f1, f2 = st.columns(2)
        new_name = f1.text_input("Full Name", value=cand.full_name or "")
        new_email = f2.text_input("Email", value=cand.email or "")
        f3, f4 = st.columns(2)
        new_phone = f3.text_input("Phone", value=cand.phone or "")
        new_deg = f4.text_input("Highest Degree", value=cand.highest_degree or "")
        f5, f6 = st.columns(2)
        new_uni = f5.text_input("University", value=cand.university or "")
        new_exp = f6.number_input(
            "Total Experience (years, -1 = unavailable)",
            value=float(cand.total_experience_years) if cand.total_experience_years is not None else -1.0,
            min_value=-1.0,
            step=0.5,
        )
        if st.form_submit_button("Save Corrections", type="primary"):
            with get_session() as db:
                c_obj = db.get(Candidate, cand_id)
                c_obj.full_name = new_name.strip() or None
                c_obj.email = new_email.strip().lower() or None
                c_obj.phone = new_phone.strip() or None
                c_obj.highest_degree = new_deg.strip() or None
                c_obj.university = new_uni.strip() or None
                c_obj.total_experience_years = new_exp if new_exp >= 0 else None
                log_audit_event(db, "candidate_profile_corrected", "candidate", cand_id, user["id"])
            st.success("Candidate details updated!")
            st.rerun()

    st.markdown("#### Extracted Skills")
    if skill_dicts:
        st.dataframe(pd.DataFrame(skill_dicts), width='stretch', hide_index=True)
    else:
        st.caption("No skills extracted from this resume.")

    with st.expander("View Raw Extracted Resume Text"):
        st.text(resume.raw_text or "")

with tab_evidence:
    st.markdown("#### Resume Evidence Traceability (Feature 2)")
    if jobs:
        j_opts = {j.title: j for j in jobs}
        sel_j_title = st.selectbox("Map evidence against Job Description", list(j_opts.keys()))
        sel_job = j_opts[sel_j_title]
        req_types = {r.skill_name: r.requirement_type for r in sel_job.requirements}
        matched_names = [
            s["skill_name"] for s in skill_dicts if s["skill_name"].lower() in {k.lower() for k in req_types}
        ]
        ev_recs = build_requirement_evidence(matched_names, skill_dicts, req_types)
        if ev_recs:
            st.dataframe(
                pd.DataFrame([e.to_dict() for e in ev_recs]),
                width='stretch',
                hide_index=True,
            )
        else:
            st.info("No overlapping requirements found between this resume and selected job.")
    else:
        st.info("Create a job description to map evidence against specific requirements.")

    st.markdown("#### Resume Ambiguity & Verification Report (Feature 3)")
    flags = detect_resume_uncertainties(resume.raw_text or "", profile_dict, skill_dicts)
    if flags:
        st.dataframe(
            pd.DataFrame([f.to_dict() for f in flags]),
            width='stretch',
            hide_index=True,
        )
    else:
        st.success("No major extraction uncertainties flagged.")

with tab_multijob:
    st.markdown("#### Multi-Job Candidate Intelligence (Feature 5)")
    if not jobs:
        st.info("Add one or more active job descriptions to compare this candidate across roles.")
    else:
        with get_session() as db:
            multi = evaluate_candidate_across_jobs(db, cand_id)
        if multi:
            df_m = pd.DataFrame(
                [
                    {
                        "Job Title": m["job_title"],
                        "Department": m["department"] or "—",
                        "Match Score (%)": m["final_score"],
                        "Skill Score (%)": m["skill_score"],
                        "Text Sim (%)": m["similarity_score"],
                        "Missing Mandatory": ", ".join(m["missing_mandatory"]) or "None",
                    }
                    for m in multi
                ]
            )
            fig = px.bar(
                df_m,
                x="Match Score (%)",
                y="Job Title",
                orientation="h",
                color="Match Score (%)",
                color_continuous_scale="Blues",
                range_x=[0, 100],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=320)
            st.plotly_chart(fig, width='stretch')
            st.dataframe(df_m, width='stretch', hide_index=True)

with tab_versions:
    st.markdown("#### Resume Version Comparison (Feature 6)")
    if len(versions) < 2:
        st.info("Only 1 resume version exists for this candidate. Upload an updated version on **Upload Resumes** to compare.")
    else:
        v_map = {f"v{v.version_number} — {v.created_at.strftime('%Y-%m-%d %H:%M')}": v for v in versions}
        vc1, vc2 = st.columns(2)
        old_lbl = vc1.selectbox("Older Version", list(v_map.keys()), index=0)
        new_lbl = vc2.selectbox("Newer Version", list(v_map.keys()), index=len(v_map) - 1)
        old_snap = json.loads(v_map[old_lbl].parsed_snapshot_json)
        new_snap = json.loads(v_map[new_lbl].parsed_snapshot_json)

        job_ctx = None
        if jobs:
            j_opts2 = {"(None — skip score delta)": None, **{j.title: j for j in jobs}}
            sel_j2 = st.selectbox("Optional: compare match score against job", list(j_opts2.keys()))
            job_ctx = j_opts2[sel_j2]

        if job_ctx:
            reqs = [
                RequirementItem(r.skill_name, r.normalized_key, r.requirement_type, r.importance_weight)
                for r in job_ctx.requirements
            ]
            diff = compare_resume_versions(
                old_snap, new_snap,
                job_text=f"{job_ctx.title}\n{job_ctx.description}",
                job_requirements=reqs,
                job_min_experience_years=job_ctx.min_experience_years,
                job_preferred_education=job_ctx.preferred_education,
            )
        else:
            diff = compare_resume_versions(old_snap, new_snap)

        d1, d2, d3 = st.columns(3)
        d1.metric("Version Similarity", f"{diff.text_similarity_pct:.1f}%")
        d2.metric("Added Skills", len(diff.added_skills))
        d3.metric("Score Delta", f"{diff.score_delta:+.2f}%" if diff.score_delta is not None else "N/A")
        st.write("**Added Skills:**", ", ".join(diff.added_skills) or "None")
        st.write("**Removed Skills:**", ", ".join(diff.removed_skills) or "None")
        st.write("**Added Projects:**", ", ".join(diff.added_projects) or "None")
        st.write("**Added Certifications:**", ", ".join(diff.added_certifications) or "None")
        st.caption(diff.note)

with tab_notes:
    st.markdown("#### Screening Status & Recruiter Notes")
    with st.form("status_form"):
        curr_idx = CANDIDATE_STATUSES.index(cand.current_status) if cand.current_status in CANDIDATE_STATUSES else 0
        new_status = st.selectbox("Candidate Status", CANDIDATE_STATUSES, index=curr_idx)
        comment = st.text_input("Status Change Comment (optional)")
        if st.form_submit_button("Update Status", type="primary"):
            with get_session() as db:
                update_candidate_status(db, cand_id, new_status, changed_by=user["id"], comment=comment or None)
            st.success(f"Status updated to **{new_status}**.")
            st.rerun()

    with st.form("note_form"):
        note_text = st.text_area("Add Recruiter Note", placeholder="Observation from resume review or interview...")
        if st.form_submit_button("Save Note"):
            if note_text.strip():
                with get_session() as db:
                    add_recruiter_note(db, cand_id, note_text, author_id=user["id"])
                st.success("Note saved.")
                st.rerun()

    if notes:
        for n in notes:
            st.markdown(f"- **{n.created_at.strftime('%Y-%m-%d %H:%M')}**: {n.note_text}")
    else:
        st.caption("No recruiter notes recorded yet.")
