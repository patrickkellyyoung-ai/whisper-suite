"""Versioned SQLite WAL schema and idempotent migrations for Whisper ATLAS registry."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import contextmanager
from typing import Callable, Iterator, List, Tuple

SCHEMA_VERSION = 2


def connect_db(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode and foreign keys."""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def db_session(db_path: str) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a committed/rolled-back SQLite connection."""
    conn = connect_db(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migration_v1(conn: sqlite3.Connection) -> None:
    """Initial schema: models, profiles, model_profiles, fingerprints, compatibility_states."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS models (
            id TEXT PRIMARY KEY,
            canonical_path TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            format TEXT NOT NULL DEFAULT 'unknown',
            size_bytes INTEGER NOT NULL DEFAULT 0,
            source_status TEXT NOT NULL DEFAULT 'AVAILABLE',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
        );

        CREATE TABLE IF NOT EXISTS profiles (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL DEFAULT '',
            config_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
        );

        CREATE TABLE IF NOT EXISTS model_profiles (
            model_id TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            attached_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            PRIMARY KEY (model_id, profile_id),
            FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS fingerprints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT NOT NULL,
            algorithm TEXT NOT NULL DEFAULT 'sha256-head-tail',
            digest TEXT NOT NULL,
            sample_bytes INTEGER NOT NULL DEFAULT 0,
            computed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            UNIQUE (model_id, algorithm),
            FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS compatibility_states (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT NOT NULL UNIQUE,
            stage TEXT NOT NULL DEFAULT 'DISCOVERED',
            supported INTEGER NOT NULL DEFAULT 0,
            reason TEXT NOT NULL DEFAULT '',
            checked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
        );
        """
    )


def _migration_v2(conn: sqlite3.Connection) -> None:
    """Add indexes for fast lookup by source_status, compatibility stage, and digest."""
    conn.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_models_source_status ON models(source_status);
        CREATE INDEX IF NOT EXISTS idx_compat_stage ON compatibility_states(stage);
        CREATE INDEX IF NOT EXISTS idx_fingerprints_digest ON fingerprints(digest);
        """
    )


MIGRATIONS: List[Tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "initial_registry_schema", _migration_v1),
    (2, "registry_lookup_indexes", _migration_v2),
]


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
        );
        """
    )


def get_schema_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied schema version, or 0 if uninitialized."""
    _ensure_migrations_table(conn)
    row = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations").fetchone()
    return int(row["v"]) if row is not None else 0


def migrate(conn: sqlite3.Connection) -> int:
    """Apply all pending migrations idempotently and return the current schema version."""
    _ensure_migrations_table(conn)
    applied = {
        int(r["version"])
        for r in conn.execute("SELECT version FROM schema_migrations").fetchall()
    }
    for version, name, fn in MIGRATIONS:
        if version not in applied:
            fn(conn)
            conn.execute(
                "INSERT INTO schema_migrations (version, name) VALUES (?, ?)",
                (version, name),
            )
    conn.commit()
    return get_schema_version(conn)


def init_db(db_path: str) -> int:
    """Initialize the registry database at db_path and run all migrations."""
    with db_session(db_path) as conn:
        return migrate(conn)


def main() -> int:
    """Run self-tests for schema initialization and repeated idempotent migrations."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "atlas_registry.db")
        v1 = init_db(db_path)
        assert v1 == SCHEMA_VERSION, f"Expected version {SCHEMA_VERSION}, got {v1}"

        # Repeated migrations must be idempotent and preserve data
        with db_session(db_path) as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal", f"Expected WAL mode, got {mode}"
            conn.execute(
                "INSERT INTO models (id, canonical_path, name, format, size_bytes) VALUES (?, ?, ?, ?, ?)",
                ("m1", "/models/llama.gguf", "llama", "gguf", 1024),
            )
            conn.execute(
                "INSERT INTO profiles (id, name, description) VALUES (?, ?, ?)",
                ("p1", "default", "Default profile"),
            )
            conn.execute(
                "INSERT INTO model_profiles (model_id, profile_id) VALUES (?, ?)",
                ("m1", "p1"),
            )
            conn.execute(
                "INSERT INTO fingerprints (model_id, algorithm, digest, sample_bytes) VALUES (?, ?, ?, ?)",
                ("m1", "sha256-head-tail", "abc123", 512),
            )
            conn.execute(
                "INSERT INTO compatibility_states (model_id, stage, supported, reason) VALUES (?, ?, ?, ?)",
                ("m1", "DISCOVERED", 0, "not yet verified"),
            )

        v2 = init_db(db_path)
        assert v2 == SCHEMA_VERSION, f"Expected version {SCHEMA_VERSION} after re-migrate, got {v2}"

        with db_session(db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
            assert count == 1, f"Expected 1 model preserved, got {count}"
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for required in ("models", "profiles", "model_profiles", "fingerprints", "compatibility_states", "schema_migrations"):
                assert required in tables, f"Missing table {required}"

    print("ATLAS-019 PASS: registry_db schema initialized and survived repeated migrations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
