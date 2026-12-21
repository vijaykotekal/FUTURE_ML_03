"""Page 11: Admin Settings, Fairness Audit, Scoring Presets, DB Backup & Audit Logs."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import select

from config.scoring_config import ScoringWeights
from config.settings import USER_ROLES
from database.db import backup_database, get_session
from database.models import AuditLog, ScoringConfiguration
from database.repository import create_scoring_config, list_jobs
from modules.fairness_audit import audit_job_and_criteria
from services.auth_service import create_user, list_users

user = st.session_state.get("user")
if not user:
    st.warning("Please sign in from the main page first.")
    st.stop()
is_admin = user["role"] == "admin"

st.markdown(
    """
    <div class="hs-hero">
        <h1>⚙️ Settings, Fairness Audit & Administration</h1>
        <p>Inspect screening policy & bias safeguards, manage scoring presets, users, and database backups.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_fairness, tab_scoring, tab_users, tab_ops = st.tabs(
    ["Fairness & Policy Audit", "Scoring Presets", "User Management", "Backup & Audit Logs"]
)

with tab_fairness:
    st.markdown("#### Screening Policy & Fairness Audit (Feature 8)")
    with get_session() as db:
        jobs = list_jobs(db, active_only=True)
        cfg = db.execute(select(ScoringConfiguration).where(ScoringConfiguration.is_default.is_(True))).scalar_one_or_none()
        w_dict = (
            {
                "skills": cfg.skill_weight,
                "similarity": cfg.similarity_weight,
                "experience": cfg.experience_weight,
                "education": cfg.education_weight,
            }
            if cfg
            else {}
        )
    if jobs:
        j_opts = {j.title: j for j in jobs}
        sel_j = j_opts[st.selectbox("Audit Job Description", list(j_opts.keys()))]
        report = audit_job_and_criteria(
            job_title=sel_j.title,
            job_description=sel_j.description,
            mandatory_skills=[r.skill_name for r in sel_j.requirements if r.requirement_type == "mandatory"],
            preferred_skills=[r.skill_name for r in sel_j.requirements if r.requirement_type == "preferred"],
            scoring_weights=w_dict,
            stripped_dataset_columns=["Preference"] if sel_j.source_dataset_id else [],
        )
    else:
        report = audit_job_and_criteria("", "", [], [], w_dict)

    st.markdown("**Excluded Protected Attributes (never used in scoring):**")
    st.code(", ".join(report.excluded_attributes))

    st.markdown("**Tie-Breaker Policy:**")
    for line in report.tie_breaker_policy:
        st.markdown(f"- {line}")

    st.markdown("**Flagged Job Description Clauses:**")
    if report.flagged_jd_clauses:
        st.dataframe(pd.DataFrame(report.flagged_jd_clauses), width='stretch', hide_index=True)
    else:
        st.success("No potentially protected or sensitive clauses detected in this job description.")

    st.markdown("**Transparent System Limitations:**")
    for lim in report.limitations:
        st.warning(lim)

with tab_scoring:
    with get_session() as db:
        presets = db.execute(select(ScoringConfiguration).order_by(ScoringConfiguration.created_at.desc())).scalars().all()
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Name": p.name,
                        "Skills %": p.skill_weight,
                        "Similarity %": p.similarity_weight,
                        "Experience %": p.experience_weight,
                        "Education %": p.education_weight,
                        "Mandatory Share %": p.mandatory_skill_share,
                        "Default?": "Yes" if p.is_default else "No",
                    }
                    for p in presets
                ]
            ),
            width='stretch',
            hide_index=True,
        )

    if is_admin:
        with st.form("new_preset_form"):
            st.markdown("#### Create New Default Scoring Preset")
            p_name = st.text_input("Preset Name", placeholder="e.g., Technical Heavy (65/20/10/5)")
            c1, c2, c3, c4 = st.columns(4)
            ps = c1.number_input("Skills %", 0.0, 100.0, 60.0, 5.0)
            pt = c2.number_input("Similarity %", 0.0, 100.0, 20.0, 5.0)
            pe = c3.number_input("Experience %", 0.0, 100.0, 10.0, 5.0)
            pd_w = c4.number_input("Education %", 0.0, 100.0, 10.0, 5.0)
            set_def = st.checkbox("Set as Default", value=True)
            if st.form_submit_button("Save Preset", type="primary"):
                try:
                    w = ScoringWeights(skill_weight=ps, similarity_weight=pt, experience_weight=pe, education_weight=pd_w)
                    with get_session() as db:
                        create_scoring_config(db, p_name, w, created_by=user["id"], set_as_default=set_def)
                    st.success("Scoring preset saved!")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    else:
        st.caption("Only Admin accounts can modify default scoring presets.")

with tab_users:
    if not is_admin:
        st.warning("Admin role required to manage user accounts.")
    else:
        with get_session() as db:
            users = list_users(db)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": u.id,
                            "Username": u.username,
                            "Full Name": u.full_name,
                            "Email": u.email,
                            "Role": u.role,
                            "Active": u.is_active,
                        }
                        for u in users
                    ]
                ),
                width='stretch',
                hide_index=True,
            )
        with st.form("add_user_form"):
            st.markdown("#### Add Recruiter / Admin Account")
            uc1, uc2 = st.columns(2)
            u_name = uc1.text_input("Full Name")
            u_user = uc2.text_input("Username")
            uc3, uc4, uc5 = st.columns(3)
            u_email = uc3.text_input("Email")
            u_pass = uc4.text_input("Password (min 8 chars)", type="password")
            u_role = uc5.selectbox("Role", list(USER_ROLES))
            if st.form_submit_button("Create Account", type="primary"):
                try:
                    with get_session() as db:
                        create_user(db, u_user, u_email, u_name, u_pass, role=u_role, actor_id=user["id"])
                    st.success(f"Created account `{u_user}` ({u_role}).")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

with tab_ops:
    if is_admin:
        st.markdown("#### Database Backup")
        if st.button("Create SQLite Backup Snapshot", type="primary"):
            try:
                bp = backup_database()
                st.success(f"Backup created at `{bp}`")
            except Exception as exc:
                st.error(str(exc))
    else:
        st.caption("Admin role required for database backups.")

    st.markdown("#### Audit Log History")
    with get_session() as db:
        logs = db.execute(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(50)).scalars().all()
        log_rows = [
            {
                "Time": l.created_at.strftime("%Y-%m-%d %H:%M:%S") if l.created_at else "",
                "Action": l.action,
                "Entity": f"{l.entity_type}:{l.entity_id}",
                "Actor ID": l.actor_id,
                "Details": l.details_json,
            }
            for l in logs
        ]
    if log_rows:
        st.dataframe(pd.DataFrame(log_rows), width='stretch', hide_index=True)
    else:
        st.caption("No audit events yet.")
