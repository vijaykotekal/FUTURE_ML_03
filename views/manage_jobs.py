"""Page 3: Job Description Management, Auto-Parsing & Safe Kaggle Importer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import KAGGLE_JOB_DESC_CSV
from database.db import get_session
from database.models import Job, JobRequirement
from database.repository import add_job_requirement, list_jobs, log_audit_event
from modules.job_parser import (
    create_job_from_parsed,
    parse_job_description,
    sample_kaggle_jobs,
    update_job_and_bump_version,
)

user = st.session_state.get("user")
if not user:
    st.warning("Please sign in from the main page first.")
    st.stop()

st.markdown(
    """
    <div class="hs-hero">
        <h1>💼 Job Description Management</h1>
        <p>Create, parse, edit, and version job descriptions with clear mandatory vs. preferred requirements.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_create, tab_manage, tab_kaggle = st.tabs(
    ["Add New Job", "View / Edit Jobs", "Import Sample from Kaggle Dataset"]
)

with tab_create:
    with st.form("create_job_form"):
        c1, c2 = st.columns([2, 1])
        title = c1.text_input("Job Title *", placeholder="e.g., Machine Learning Engineer")
        department = c2.text_input("Company / Department", placeholder="e.g., AI Engineering")
        description = st.text_area(
            "Complete Job Description *",
            height=190,
            placeholder="Paste responsibilities, required skills, nice-to-have skills, experience, and education...",
        )
        c3, c4 = st.columns(2)
        manual_mand = c3.text_input(
            "Extra Mandatory Skills (comma-separated, optional)",
            placeholder="e.g., Python, SQL, Scikit-learn",
        )
        manual_pref = c4.text_input(
            "Extra Preferred Skills (comma-separated, optional)",
            placeholder="e.g., Docker, AWS",
        )
        c5, c6 = st.columns(2)
        override_exp = c5.number_input("Override Min Experience (years, -1 = auto-detect)", value=-1.0, min_value=-1.0, step=0.5)
        override_edu = c6.text_input("Override Preferred Education (blank = auto-detect)", placeholder="e.g., B.Tech")
        submit_job = st.form_submit_button("Analyze & Save Job", type="primary")

    if submit_job:
        if not title.strip() or not description.strip():
            st.error("Both Job Title and Job Description are required.")
        else:
            parsed = parse_job_description(title, description)
            if override_exp >= 0:
                parsed.min_experience_years = override_exp
            if override_edu.strip():
                parsed.preferred_education = override_edu.strip()

            with get_session() as db:
                job = create_job_from_parsed(db, parsed, department=department or None, created_by=user["id"])
                for sk in [s.strip() for s in manual_mand.split(",") if s.strip()]:
                    add_job_requirement(db, job.id, sk, "mandatory", 1.5, source="manual")
                for sk in [s.strip() for s in manual_pref.split(",") if s.strip()]:
                    add_job_requirement(db, job.id, sk, "preferred", 1.0, source="manual")

            st.success(
                f"Saved **{title}** (`{job.job_code}`) with {len(parsed.mandatory_skills)} auto-detected mandatory "
                f"and {len(parsed.preferred_skills)} preferred skills!"
            )
            if parsed.ambiguity_flags:
                for af in parsed.ambiguity_flags:
                    st.warning(af)

with tab_manage:
    with get_session() as db:
        jobs = list_jobs(db)
        job_list = [
            {
                "id": j.id,
                "code": j.job_code,
                "title": j.title,
                "department": j.department or "",
                "version": j.version,
                "min_exp": j.min_experience_years,
                "edu": j.preferred_education or "",
                "description": j.description,
                "requirements": [
                    {
                        "id": r.id,
                        "skill": r.skill_name,
                        "type": r.requirement_type,
                        "weight": r.importance_weight,
                        "source": r.source,
                    }
                    for r in j.requirements
                ],
            }
            for j in jobs
        ]

    if not job_list:
        st.info("No jobs created yet. Use **Add New Job** or import a sample from Kaggle.")
    else:
        options = {f"{j['title']} ({j['code']} • v{j['version']})": j for j in job_list}
        sel_label = st.selectbox("Select Job to View / Edit", list(options.keys()))
        sel = options[sel_label]

        with st.expander("Edit Job Details (bumps job version for reproducibility)", expanded=False):
            with st.form("edit_job_form"):
                e_title = st.text_input("Title", value=sel["title"])
                e_dept = st.text_input("Department", value=sel["department"])
                e_desc = st.text_area("Description", value=sel["description"], height=150)
                c1, c2 = st.columns(2)
                e_exp = c1.number_input("Min Experience (years, -1 = unspecified)", value=sel["min_exp"] if sel["min_exp"] is not None else -1.0, min_value=-1.0, step=0.5)
                e_edu = c2.text_input("Preferred Education", value=sel["edu"])
                save_edit = st.form_submit_button("Save Changes (Create New Version)", type="primary")
            if save_edit:
                with get_session() as db:
                    update_job_and_bump_version(
                        db,
                        sel["id"],
                        title=e_title,
                        description=e_desc,
                        department=e_dept,
                        min_experience_years=e_exp if e_exp >= 0 else None,
                        preferred_education=e_edu or None,
                        actor_id=user["id"],
                    )
                st.success("Job updated and version incremented!")
                st.rerun()

        st.markdown("#### Requirements Breakdown")
        if sel["requirements"]:
            st.dataframe(pd.DataFrame(sel["requirements"]).drop(columns=["id"]), width='stretch', hide_index=True)
        else:
            st.caption("No requirements attached yet.")

        col_add, col_del_req = st.columns(2)
        with col_add:
            with st.form("add_req_form"):
                st.markdown("**Add / Update Skill Requirement**")
                r_skill = st.text_input("Skill Name")
                r_type = st.selectbox("Type", ["mandatory", "preferred"])
                r_weight = st.slider("Importance Weight", 0.5, 5.0, 1.0, 0.5)
                if st.form_submit_button("Add / Update Requirement"):
                    if r_skill.strip():
                        with get_session() as db:
                            add_job_requirement(db, sel["id"], r_skill, r_type, r_weight, source="manual")
                        st.success(f"Saved requirement '{r_skill}'.")
                        st.rerun()
        with col_del_req:
            if sel["requirements"]:
                req_opts = {f"{r['skill']} ({r['type']})": r["id"] for r in sel["requirements"]}
                del_req_lbl = st.selectbox("Remove Requirement", list(req_opts.keys()))
                if st.button("Delete Selected Requirement"):
                    with get_session() as db:
                        obj = db.get(JobRequirement, req_opts[del_req_lbl])
                        if obj:
                            db.delete(obj)
                    st.rerun()

        st.divider()
        if st.button(f"Delete Entire Job ({sel['code']})", type="secondary"):
            with get_session() as db:
                jobj = db.get(Job, sel["id"])
                if jobj:
                    log_audit_event(db, "job_deleted", "job", jobj.id, user["id"], {"title": jobj.title})
                    db.delete(jobj)
            st.success("Job deleted.")
            st.rerun()

with tab_kaggle:
    if not KAGGLE_JOB_DESC_CSV or not KAGGLE_JOB_DESC_CSV.exists():
        st.info("Kaggle `job_descriptions.csv` is not present at the configured path.")
    else:
        st.caption(
            "Reads the 1.74 GB `job_descriptions.csv` safely in small chunks and **automatically strips "
            "protected/sensitive columns** (including `Preference`)."
        )
        kw = st.text_input("Keyword filter (optional)", value="Python")
        lim = st.slider("Number of sample jobs to preview", 1, 15, 5)
        if st.button("Stream Sample Jobs", type="primary"):
            samples = sample_kaggle_jobs(limit=lim, keyword_filter=kw or None)
            st.session_state["kaggle_job_samples"] = samples
            if not samples:
                st.warning("No matching rows found in the first few chunks. Try another keyword.")

        samples = st.session_state.get("kaggle_job_samples", [])
        for idx, item in enumerate(samples):
            p = item["parsed"]
            with st.expander(f"{p.title} — {item['company'] or 'Unknown'} ({len(p.mandatory_skills)} mand / {len(p.preferred_skills)} pref)"):
                st.write(p.description[:400] + ("..." if len(p.description) > 400 else ""))
                st.caption(
                    f"Min Exp: {p.min_experience_years} | Education: {p.preferred_education or 'N/A'} | "
                    f"Stripped columns: `{', '.join(p.stripped_sensitive_fields)}`"
                )
                if st.button(f"Import Job #{idx + 1}", key=f"imp_kg_{idx}"):
                    with get_session() as db:
                        create_job_from_parsed(
                            db,
                            p,
                            department=item["department"],
                            created_by=user["id"],
                            source_dataset_id=item["source_dataset_id"],
                        )
                    st.success(f"Imported '{p.title}' into database!")
