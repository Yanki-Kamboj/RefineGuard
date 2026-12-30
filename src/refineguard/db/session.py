"""Engine, session factory, and idempotent schema initialization (SQLite-only MVP)."""

from __future__ import annotations

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import ConnectionPoolEntry

from refineguard.db.models import Base


def make_engine(url: str = "sqlite:///data/refineguard.db") -> Engine:
    """Create a SQLAlchemy engine with SQLite foreign keys enabled per connection.

    A ``PRAGMA foreign_keys=ON`` statement is issued on every new DBAPI
    connection via an event listener. No database file is created at import
    time; SQLite creates it lazily on first connect.
    """
    engine = create_engine(url)

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(
        dbapi_connection: DBAPIConnection,
        _connection_record: ConnectionPoolEntry,
    ) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a ``sessionmaker`` bound to ``engine`` with ``expire_on_commit=False``."""
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all tables if they do not exist. Idempotent."""
    Base.metadata.create_all(engine)
