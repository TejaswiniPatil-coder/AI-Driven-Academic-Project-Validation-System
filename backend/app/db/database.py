"""PostgreSQL & pgvector SQLAlchemy connection manager with graceful fallback."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional

from app.config import settings

logger = logging.getLogger(__name__)

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False
    DeclarativeBase = object  # type: ignore[assignment,misc]
    Session = Any  # type: ignore[assignment,misc]

try:
    from pgvector.sqlalchemy import Vector

    PGVECTOR_AVAILABLE = True
except ImportError:
    PGVECTOR_AVAILABLE = False
    Vector = None  # type: ignore[assignment,misc]


if SQLALCHEMY_AVAILABLE:

    class Base(DeclarativeBase):
        """Declarative base for all ORM models."""

else:

    class Base:  # type: ignore[no-redef]
        pass


_engine = None
_SessionLocal = None
_db_state: Dict[str, Any] = {
    "postgres_connected": False,
    "pgvector_enabled": False,
    "initialized": False,
    "error": None,
}


def _sync_database_url() -> str:
    """Resolve synchronous SQLAlchemy URL from settings."""
    url = settings.DATABASE_URL_SYNC or settings.DATABASE_URL
    if url.startswith("postgresql+asyncpg://"):
        url = url.replace("postgresql+asyncpg://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


def get_engine():
    """Return lazily created SQLAlchemy engine if SQLAlchemy & USE_POSTGRES are enabled."""
    global _engine, _SessionLocal
    if not settings.USE_POSTGRES:
        _db_state["error"] = "USE_POSTGRES is disabled in configuration."
        return None
    if not SQLALCHEMY_AVAILABLE:
        _db_state["error"] = "SQLAlchemy is not installed in Python environment."
        return None
    if _engine is None:
        url = _sync_database_url()
        _engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
            connect_args={"connect_timeout": 3},
        )
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def init_db() -> Dict[str, Any]:
    """Initialize PostgreSQL connection, enable pgvector extension, and create tables."""
    global _db_state
    if not settings.USE_POSTGRES:
        _db_state = {
            "postgres_connected": False,
            "pgvector_enabled": False,
            "initialized": False,
            "error": "USE_POSTGRES=false (using JSON fallback)",
        }
        return dict(_db_state)

    if not SQLALCHEMY_AVAILABLE:
        _db_state = {
            "postgres_connected": False,
            "pgvector_enabled": False,
            "initialized": False,
            "error": "SQLAlchemy not installed (run pip install -r requirements.txt)",
        }
        return dict(_db_state)

    try:
        engine = get_engine()
        if engine is None:
            return dict(_db_state)

        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            _db_state["postgres_connected"] = True

            pgvec_ok = False
            if PGVECTOR_AVAILABLE:
                try:
                    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                    conn.commit()
                    pgvec_ok = True
                except Exception as ext_exc:
                    logger.warning("Could not enable pgvector extension: %s", ext_exc)
                    conn.rollback()
            _db_state["pgvector_enabled"] = pgvec_ok

        # Import models before create_all so metadata is populated
        import app.db.models  # noqa: F401

        Base.metadata.create_all(bind=engine)

        # Create HNSW cosine indexes for pgvector where supported
        if _db_state["pgvector_enabled"]:
            with engine.connect() as conn:
                for table in ("project_embeddings", "research_papers", "github_repositories"):
                    try:
                        conn.execute(
                            text(
                                f"CREATE INDEX IF NOT EXISTS ix_{table}_embedding_hnsw "
                                f"ON {table} USING hnsw (embedding vector_cosine_ops)"
                            )
                        )
                        conn.commit()
                    except Exception as idx_exc:
                        logger.debug("Skipping HNSW index on %s: %s", table, idx_exc)
                        conn.rollback()

        _db_state["initialized"] = True
        _db_state["error"] = None
        logger.info(
            "PostgreSQL initialized (pgvector=%s)", _db_state["pgvector_enabled"]
        )
    except Exception as exc:
        logger.warning("PostgreSQL unavailable, falling back to JSON store: %s", exc)
        _db_state = {
            "postgres_connected": False,
            "pgvector_enabled": False,
            "initialized": False,
            "error": str(exc),
        }

    return dict(_db_state)


@contextmanager
def get_session() -> Generator[Optional[Session], None, None]:
    """Yield a SQLAlchemy Session when DB is connected, else None."""
    if not _db_state.get("postgres_connected") or _SessionLocal is None:
        yield None
        return

    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db_status(refresh: bool = False) -> Dict[str, Any]:
    """Return live PostgreSQL and pgvector connectivity metadata."""
    if refresh or not _db_state.get("initialized"):
        if settings.USE_POSTGRES and SQLALCHEMY_AVAILABLE:
            try:
                engine = get_engine()
                if engine is not None:
                    with engine.connect() as conn:
                        conn.execute(text("SELECT 1"))
                        row = conn.execute(
                            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                        ).fetchone()
                        _db_state["postgres_connected"] = True
                        _db_state["pgvector_enabled"] = bool(row)
                        _db_state["pgvector_version"] = row[0] if row else None
                        _db_state["error"] = None
            except Exception as exc:
                _db_state["postgres_connected"] = False
                _db_state["pgvector_enabled"] = False
                _db_state["error"] = str(exc)

    return {
        "backend": "postgresql" if _db_state.get("postgres_connected") else "json_fallback",
        "sqlalchemy_available": SQLALCHEMY_AVAILABLE,
        "pgvector_package_available": PGVECTOR_AVAILABLE,
        "postgres_connected": bool(_db_state.get("postgres_connected")),
        "pgvector_enabled": bool(_db_state.get("pgvector_enabled")),
        "pgvector_version": _db_state.get("pgvector_version"),
        "initialized": bool(_db_state.get("initialized")),
        "error": _db_state.get("error"),
    }
