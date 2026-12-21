"""HireSense AI – Main Streamlit Application Entry Point.

Initializes SQLite tables cleanly, loads custom SaaS CSS, enforces Argon2 login
(with safe first-run admin account creation), and routes across all 11 pages.
"""

from __future__ import annotations

import streamlit as st

from config.settings import APP_NAME, APP_TAGLINE, APP_VERSION, ASSETS_DIR
from database.db import get_session, init_db
from services.auth_service import authenticate_user, create_user, has_any_user

st.set_page_config(
    page_title=f"{APP_NAME} – Intelligent Resume Screening",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure DB schema and default 50/30/10/10 scoring config exist (no fake data)
init_db()


def _load_css() -> None:
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _render_auth_gate() -> None:
    st.markdown(
        f"""
        <div class="hs-hero">
            <h1>🎯 {APP_NAME}</h1>
            <p>{APP_TAGLINE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with get_session() as db:
        users_exist = has_any_user(db)

    col_left, col_center, col_right = st.columns([0.6, 2.2, 0.6])
    with col_center:
        if not users_exist:
            st.markdown("### First-Time Setup — Create Admin Account")
            st.info(
                "No accounts exist yet. Create your Admin account below to initialize HireSense AI. "
                "Passwords are stored securely using **Argon2id** hashing."
            )
            with st.form("setup_admin_form"):
                full_name = st.text_input("Full Name", placeholder="e.g., Vijay Kumar")
                username = st.text_input("Username", placeholder="e.g., admin")
                email = st.text_input("Email", placeholder="e.g., admin@example.com")
                password = st.text_input("Password (min 8 chars)", type="password")
                confirm = st.text_input("Confirm Password", type="password")
                submitted = st.form_submit_button("Create Admin Account", type="primary", width='stretch')

            if submitted:
                if password != confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        with get_session() as db:
                            user = create_user(db, username, email, full_name, password, role="admin")
                            st.session_state["user"] = {
                                "id": user.id,
                                "username": user.username,
                                "full_name": user.full_name,
                                "email": user.email,
                                "role": user.role,
                            }
                        st.success("Admin account created! Launching HireSense AI...")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        else:
            st.markdown("### Sign In to HireSense AI")
            with st.form("login_form"):
                ident = st.text_input("Username or Email")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary", width='stretch')

            if submitted:
                with get_session() as db:
                    user = authenticate_user(db, ident, password)
                if user is None:
                    st.error("Invalid username/email or password.")
                else:
                    st.session_state["user"] = {
                        "id": user.id,
                        "username": user.username,
                        "full_name": user.full_name,
                        "email": user.email,
                        "role": user.role,
                    }
                    st.rerun()

        st.markdown(
            """
            <div class="hs-disclaimer">
                <strong>Responsible AI Notice:</strong> HireSense AI supports human recruiting decisions
                with explainable scores and evidence traceability. It never automatically hires or rejects candidates.
            </div>
            """,
            unsafe_allow_html=True,
        )


_load_css()

if "user" not in st.session_state:
    _render_auth_gate()
    st.stop()

current_user = st.session_state["user"]

# Sidebar brand & signed-in profile
with st.sidebar:
    st.markdown(f"## 🎯 {APP_NAME}")
    st.caption(f"v{APP_VERSION} • Human-in-the-Loop")
    st.divider()
    st.markdown(f"**{current_user['full_name']}**")
    st.caption(f"Role: `{current_user['role'].upper()}` • @{current_user['username']}")
    if st.button("Sign Out", width='stretch'):
        del st.session_state["user"]
        st.rerun()
    st.divider()

pages = [
    st.Page("views/dashboard.py", title="Dashboard", icon="📊", default=True),
    st.Page("views/upload_resumes.py", title="Upload Resumes", icon="📤"),
    st.Page("views/manage_jobs.py", title="Manage Jobs", icon="💼"),
    st.Page("views/candidate_analysis.py", title="Resume Analysis", icon="🔍"),
    st.Page("views/candidate_rankings.py", title="Candidate Rankings", icon="🏆"),
    st.Page("views/candidate_comparison.py", title="Candidate Comparison", icon="⚖️"),
    st.Page("views/skill_simulator.py", title="Skill Impact Simulator", icon="🎛️"),
    st.Page("views/skill_gap.py", title="Skill Gap Analysis", icon="🗺️"),
    st.Page("views/screening_history.py", title="Screening History", icon="🕒"),
    st.Page("views/reports.py", title="Reports", icon="📄"),
    st.Page("views/settings.py", title="Admin Settings", icon="⚙️"),
]

nav = st.navigation(pages)
nav.run()
