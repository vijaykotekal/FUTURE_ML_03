"""Authentication and role-based access service using Argon2 password hashing."""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from config.settings import USER_ROLES
from database.models import User
from database.repository import log_audit_event

_HASHER = PasswordHasher()


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if not plain_password or len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    return _HASHER.hash(plain_password)


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    if not plain_password or not stored_hash:
        return False
    try:
        return _HASHER.verify(stored_hash, plain_password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def has_any_user(session: Session) -> bool:
    """Return True if at least one account exists (supports safe first-run setup)."""
    count = session.scalar(select(func.count(User.id))) or 0
    return count > 0


def create_user(
    session: Session,
    username: str,
    email: str,
    full_name: str,
    password: str,
    role: str = "recruiter",
    actor_id: int | None = None,
) -> User:
    """Validate and create a new user with an Argon2-hashed password."""
    clean_username = (username or "").strip().lower()
    clean_email = (email or "").strip().lower()
    clean_name = (full_name or "").strip()

    if len(clean_username) < 3:
        raise ValueError("Username must be at least 3 characters.")
    if "@" not in clean_email:
        raise ValueError("Please enter a valid email address.")
    if not clean_name:
        raise ValueError("Full name is required.")
    if role not in USER_ROLES:
        raise ValueError(f"Invalid role '{role}'. Allowed: {USER_ROLES}")

    existing = session.execute(
        select(User).where((User.username == clean_username) | (User.email == clean_email))
    ).scalar_one_or_none()
    if existing is not None:
        raise ValueError("A user with that username or email already exists.")

    user = User(
        username=clean_username,
        email=clean_email,
        full_name=clean_name,
        password_hash=hash_password(password),
        role=role,
        is_active=True,
    )
    session.add(user)
    session.flush()
    log_audit_event(
        session,
        "user_created",
        "user",
        user.id,
        actor_id,
        {"username": clean_username, "role": role},
    )
    return user


def authenticate_user(session: Session, username_or_email: str, password: str) -> User | None:
    """Authenticate an active user by username or email and Argon2 password check."""
    ident = (username_or_email or "").strip().lower()
    if not ident or not password:
        return None
    user = session.execute(
        select(User).where(
            ((User.username == ident) | (User.email == ident)),
            User.is_active.is_(True),
        )
    ).scalar_one_or_none()
    if user is None:
        return None
    if not verify_password(password, user.password_hash):
        return None
    log_audit_event(session, "user_login", "user", user.id, user.id, {"username": user.username})
    return user


def list_users(session: Session) -> list[User]:
    """List all user accounts ordered by creation date."""
    return list(session.execute(select(User).order_by(User.created_at.asc())).scalars().all())
