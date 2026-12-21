"""Page 2: Resume Upload & Management (PDF, DOCX, TXT, ZIP batches + version upload)."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import select

from database.db import get_session
from database.models import Candidate, Resume
from services.resume_service import delete_resume, ingest_batch, ingest_resume_bytes

user = st.session_state.get("user")
if not user:
    st.warning("Please sign in from the main page first.")
    st.stop()

st.markdown(
    """
    <div class="hs-hero">
        <h1>📤 Upload & Manage Resumes</h1>
        <p>Batch-upload PDF, DOCX, TXT, or ZIP archives with validation, duplicate detection, and NLP parsing.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_batch, tab_version, tab_manage = st.tabs(
    ["Batch Upload", "Upload Updated Version (Existing Candidate)", "Manage Uploaded Resumes"]
)

with tab_batch:
    uploaded_files = st.file_uploader(
        "Select one or more resumes (PDF, DOCX, TXT) or ZIP archives",
        type=["pdf", "docx", "txt", "zip"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Process & Extract Resumes", type="primary"):
        payload = [(f.name, f.getvalue()) for f in uploaded_files]
        prog = st.progress(0, text="Preparing upload batch...")

        def _on_progress(idx: int, total: int, fname: str) -> None:
            prog.progress(idx / max(total, 1), text=f"Processing {idx}/{total}: {fname}")

        with get_session() as db:
            outcomes = ingest_batch(
                session=db,
                files=payload,
                uploaded_by=user["id"],
                progress_callback=_on_progress,
            )

        prog.progress(1.0, text="Batch processing complete!")
        ok_cnt = sum(1 for o in outcomes if o.status == "success")
        dup_cnt = sum(1 for o in outcomes if o.status == "duplicate")
        fail_cnt = sum(1 for o in outcomes if o.status == "failed")
        st.success(f"Done — **{ok_cnt}** processed, **{dup_cnt}** duplicate(s) flagged, **{fail_cnt}** failed.")

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Filename": o.original_filename,
                        "Status": o.status.upper(),
                        "Pages": o.page_count,
                        "Details / Error Message": o.message,
                    }
                    for o in outcomes
                ]
            ),
            width='stretch',
            hide_index=True,
        )

with tab_version:
    st.caption(
        "Upload an updated resume for an existing candidate to enable **side-by-side Resume Version Comparison**."
    )
    with get_session() as db:
        cands = db.execute(select(Candidate).order_by(Candidate.created_at.desc())).scalars().all()
        cand_opts = {f"{c.full_name or c.candidate_code} ({c.candidate_code})": c.id for c in cands}

    if not cand_opts:
        st.info("Upload at least one resume first before adding an updated version.")
    else:
        selected_label = st.selectbox("Select Candidate", list(cand_opts.keys()))
        ver_file = st.file_uploader(
            "Upload Updated Resume (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt"],
            key="version_uploader",
        )
        if ver_file and st.button("Save New Resume Version", type="primary"):
            with get_session() as db:
                outcome = ingest_resume_bytes(
                    session=db,
                    filename=ver_file.name,
                    content=ver_file.getvalue(),
                    uploaded_by=user["id"],
                    candidate_id=cand_opts[selected_label],
                    allow_new_version_for_candidate=True,
                )
            if outcome.status == "success":
                st.success(f"Saved updated version for **{selected_label}** — {outcome.message}")
            else:
                st.error(outcome.message)

with tab_manage:
    with get_session() as db:
        resumes = db.execute(select(Resume).order_by(Resume.uploaded_at.desc())).scalars().all()
        rows = [
            {
                "ID": r.id,
                "Filename": r.original_filename,
                "Type": r.file_type,
                "Size (KB)": round(r.file_size_bytes / 1024, 1),
                "Pages": r.page_count,
                "Status": r.extraction_status,
                "Confidence (%)": f"{r.extraction_confidence:.0f}%" if r.extraction_confidence is not None else "Unavailable",
                "Duplicate?": "Yes" if r.is_duplicate else "No",
                "Message / Error": r.extraction_error or "",
                "Uploaded": r.uploaded_at.strftime("%Y-%m-%d %H:%M") if r.uploaded_at else "",
            }
            for r in resumes
        ]

    if not rows:
        st.info("No resumes uploaded yet.")
    else:
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
        st.markdown("#### Delete a Resume Record")
        del_opts = {f"#{r['ID']} — {r['Filename']} ({r['Status']})": r["ID"] for r in rows}
        target_label = st.selectbox("Select resume to remove", list(del_opts.keys()))
        if st.button("Delete Selected Resume", type="secondary"):
            with get_session() as db:
                removed = delete_resume(db, del_opts[target_label], actor_id=user["id"])
            if removed:
                st.success(f"Removed {target_label}.")
                st.rerun()
            else:
                st.error("Resume not found.")
