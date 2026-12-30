"""FastAPI database session dependency configured from environment variables."""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from refineguard.db.session import make_engine, make_session_factory

_DEFAULT_DB_URL = "sqlite:///data/refineguard.db"


@lru_cache(maxsize=8)
def _cached_session_factory(url: str) -> sessionmaker[Session]:
    engine: Engine = make_engine(url)
    return make_session_factory(engine)


def get_db_url() -> str:
    """Return configured SQLAlchemy URL (defaults to SQLite local path)."""
    return os.environ.get("REFINEGUARD_DB_URL", _DEFAULT_DB_URL)


def get_session() -> Iterator[Session]:
    """Yield a SQLAlchemy session from the configured engine without import-time DB creation."""
    factory = _cached_session_factory(get_db_url())
    with factory() as session:
        yield session
