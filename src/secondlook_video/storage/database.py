"""
Opening <data_root>/secondlook.db: engine, foreign keys, schema creation and version check.

Use open_db() everywhere, so every connection has foreign keys switched on and every
file has the schema version this code expects.
"""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, event, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .models import Base

SCHEMA_VERSION = 2  # bump whenever models.py changes a table


def make_engine(db_path: str | Path) -> Engine:
    path = Path(db_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}")

    # SQLite ignores foreign keys unless each connection switches them on.
    @event.listens_for(engine, "connect")
    def _foreign_keys_on(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.close()

    return engine


def init_schema(engine: Engine) -> None:
    """Create the tables in an empty file, accept a file at SCHEMA_VERSION, refuse anything else."""
    with engine.begin() as conn:
        version = conn.exec_driver_sql("PRAGMA user_version").scalar_one()
        if version == SCHEMA_VERSION:
            return
        if version == 0 and not inspect(conn).get_table_names():
            Base.metadata.create_all(conn)
            conn.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
    raise RuntimeError(
        f"{engine.url.database} has schema version {version}, this code expects "
        f"{SCHEMA_VERSION}. Delete the file and re-ingest, or migrate it by hand."
    )


def open_db(db_path: str | Path) -> sessionmaker[Session]:
    """Engine plus schema check; returns a session factory.

    expire_on_commit=False keeps loaded attributes readable after the session closes,
    so functions can return Video and Frame objects the way the old dataclasses worked.
    """
    engine = make_engine(db_path)
    init_schema(engine)
    return sessionmaker(engine, expire_on_commit=False)