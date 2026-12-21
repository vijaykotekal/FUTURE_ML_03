"""Database engine, session factory, initialization, and backup utilities."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from config.scoring_config import DEFAULT_SCORING_CONFIG_NAME, DEFAULT_SCORING_WEIGHTS
from config.settings import BACKUPS_DIR, DATABASE_PATH, DATABASE_URL
from database.models import Base, ScoringConfiguration


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    """SQLite disables FK enforcement by default; enable it on every connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine with SQLite foreign key enforcement."""
    url = database_url or DATABASE_URL
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    eng = create_engine(url, connect_args=connect_args, future=True)
    if url.startswith("sqlite"):
        event.listen(eng, "connect", _enable_sqlite_foreign_keys)
    return eng


engine: Engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def init_db(target_engine: Engine | None = None) -> None:
    """Create all tables and ensure the default scoring configuration exists.

    NOTE: Never seeds fake candidates, fake resumes, or fabricated analytics.
    """
    eng = target_engine or engine
    if str(eng.url).startswith("sqlite:///") and ":memory:" not in str(eng.url):
        db_file = Path(str(eng.url).replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)

    Base.metadata.create_all(bind=eng)

    with Session(eng) as session:
        existing_default = session.execute(
            select(ScoringConfiguration).where(ScoringConfiguration.is_default.is_(True))
        ).scalar_one_or_none()
        if existing_default is None:
            DEFAULT_SCORING_WEIGHTS.validate()
            session.add(
                ScoringConfiguration(
                    name=DEFAULT_SCORING_CONFIG_NAME,
                    skill_weight=DEFAULT_SCORING_WEIGHTS.skill_weight,
                    similarity_weight=DEFAULT_SCORING_WEIGHTS.similarity_weight,
                    experience_weight=DEFAULT_SCORING_WEIGHTS.experience_weight,
                    education_weight=DEFAULT_SCORING_WEIGHTS.education_weight,
                    mandatory_skill_share=DEFAULT_SCORING_WEIGHTS.mandatory_skill_share,
                    preferred_skill_share=DEFAULT_SCORING_WEIGHTS.preferred_skill_share,
                    is_default=True,
                )
            )
            session.commit()


@contextmanager
def get_session(session_factory: sessionmaker | None = None) -> Generator[Session, None, None]:
    """Context manager providing a transactional database session."""
    factory = session_factory or SessionLocal
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def backup_database(source_path: Path | None = None, backup_dir: Path | None = None) -> Path:
    """Copy the SQLite database file to a timestamped backup inside data/backups/."""
    src = source_path or DATABASE_PATH
    dst_dir = backup_dir or BACKUPS_DIR
    if not src.exists():
        raise FileNotFoundError(f"Database file not found: {src}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = dst_dir / f"hiresense_backup_{stamp}.db"
    shutil.copy2(src, backup_path)
    return backup_path
