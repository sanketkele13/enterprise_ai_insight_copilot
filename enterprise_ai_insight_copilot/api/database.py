from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Base class for SQLAlchemy ORM models."""


def _database_url() -> str:
    return os.getenv("DATABASE_URL", "sqlite:///./storage/enterprise_ai.db").strip()


def _build_engine(url: str):
    if url.startswith("sqlite:"):
        # Ensure the default local database directory exists.
        if url.startswith("sqlite:///./"):
            relative = url.removeprefix("sqlite:///./").split("?", 1)[0]
            if relative:
                Path(relative).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(
            url,
            connect_args={"check_same_thread": False},
            pool_pre_ping=True,
        )
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800)


DATABASE_URL = _database_url()
engine = _build_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    # Import models so SQLAlchemy registers the table metadata.
    from api import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
