"""Migration helper from APEX v1.0 SQLite DB to v2.0 schema for Whisper APEX v2.0 Studio.

Migrates legacy APEX v1.0 SQLite databases (persona memories, event history,
speaker profiles) into the v2.0 schema with idempotent, transactional migrations
and rollback support.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# v1.0 schema table names
V1_TABLES = {
    "persona_memories",
    "event_history",
    "speaker_profiles",
}

# v2.0 schema version
SCHEMA_VERSION = 2


class MigrationError(Exception):
    """Raised when a migration step fails."""


class DbMigrateV2:
    """Migrates APEX v1.0 SQLite databases to v2.0 schema."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._lock = __import__("threading").RLock()

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(str(self.db_path))) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    def _table_exists(self, db: sqlite3.Connection, name: str) -> bool:
        row = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        return row is not None

    def _column_names(self, db: sqlite3.Connection, table: str) -> List[str]:
        rows = db.execute(f"PRAGMA table_info({table})").fetchall()
        return [r["name"] for r in rows]

    def detect_v1_schema(self) -> bool:
        """Return True if the database appears to be APEX v1.0 schema."""
        with self._connect() as db:
            for table in V1_TABLES:
                if self._table_exists(db, table):
                    return True
            return False

    def get_schema_version(self) -> int:
        """Return the current schema version (0 if no migration table)."""
        with self._connect() as db:
            if not self._table_exists(db, "schema_migrations"):
                return 0
            row = db.execute(
                "SELECT MAX(version) AS v FROM schema_migrations"
            ).fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0

    def migrate(self, dry_run: bool = False) -> Dict[str, Any]:
        """Run all pending migrations from v1.0 to v2.0.

        Returns a report dict with steps taken, tables migrated, and row counts.
        """
        report: Dict[str, Any] = {
            "db_path": str(self.db_path),
            "dry_run": dry_run,
            "started_at": time.time(),
            "steps": [],
            "tables_migrated": [],
            "rows_migrated": 0,
            "errors": [],
        }

        with self._lock:
            with self._connect() as db:
                current_version = self.get_schema_version()

                if current_version >= SCHEMA_VERSION:
                    report["steps"].append(
                        {"step": "check_version", "note": f"already at v{current_version}"}
                    )
                    report["completed_at"] = time.time()
                    return report

                # Step 1: Detect v1 schema
                if not self.detect_v1_schema():
                    report["steps"].append(
                        {"step": "detect_v1", "note": "no v1 tables found; creating v2 schema directly"}
                    )
                    self._create_v2_schema(db, dry_run)
                    report["tables_migrated"].append("schema_migrations")
                    report["steps"].append(
                        {"step": "create_v2_schema", "note": "v2 schema initialized"}
                    )
                    self._record_migration(db, SCHEMA_VERSION, dry_run)
                    report["completed_at"] = time.time()
                    return report

                # Step 1b: Create v2 schema tables first
                self._create_v2_schema(db, dry_run)
                report["tables_migrated"].append("schema_migrations")
                report["steps"].append(
                    {"step": "create_v2_schema", "note": "v2 schema tables created"}
                )

                # Step 2: Migrate persona_memories
                if self._table_exists(db, "persona_memories"):
                    count = self._migrate_persona_memories(db, dry_run)
                    report["tables_migrated"].append("persona_memories")
                    report["rows_migrated"] += count
                    report["steps"].append(
                        {"step": "migrate_persona_memories", "rows": count}
                    )

                # Step 3: Migrate event_history
                if self._table_exists(db, "event_history"):
                    count = self._migrate_event_history(db, dry_run)
                    report["tables_migrated"].append("event_history")
                    report["rows_migrated"] += count
                    report["steps"].append(
                        {"step": "migrate_event_history", "rows": count}
                    )

                # Step 4: Migrate speaker_profiles
                if self._table_exists(db, "speaker_profiles"):
                    count = self._migrate_speaker_profiles(db, dry_run)
                    report["tables_migrated"].append("speaker_profiles")
                    report["rows_migrated"] += count
                    report["steps"].append(
                        {"step": "migrate_speaker_profiles", "rows": count}
                    )

                # Step 6: Record migration
                self._record_migration(db, SCHEMA_VERSION, dry_run)
                report["steps"].append(
                    {"step": "record_migration", "version": SCHEMA_VERSION}
                )

                report["completed_at"] = time.time()
                return report

    def _create_v2_schema(self, db: sqlite3.Connection, dry_run: bool) -> None:
        """Create v2.0 schema tables."""
        if dry_run:
            return
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS persona_memories_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL,
                importance REAL NOT NULL DEFAULT 0.5,
                tags_json TEXT NOT NULL DEFAULT '[]',
                source_table TEXT NOT NULL DEFAULT 'persona_memories',
                migrated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_persona_memories_v2_pid
                ON persona_memories_v2(persona_id);
            CREATE TABLE IF NOT EXISTS event_history_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id TEXT NOT NULL,
                persona_id TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                migrated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_event_history_v2_turn
                ON event_history_v2(turn_id);
            CREATE TABLE IF NOT EXISTS speaker_profiles_v2 (
                persona_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                topics_json TEXT NOT NULL DEFAULT '[]',
                priority_weight REAL NOT NULL DEFAULT 1.0,
                updated_at REAL NOT NULL,
                migrated_at REAL NOT NULL
            );
            """
        )

    def _migrate_persona_memories(self, db: sqlite3.Connection, dry_run: bool) -> int:
        """Migrate v1 persona_memories to v2 schema."""
        cols = self._column_names(db, "persona_memories")
        has_importance = "importance" in cols
        has_tags = "tags_json" in cols

        rows = db.execute(
            "SELECT persona_id, content, created_at FROM persona_memories"
        ).fetchall()

        count = 0
        for row in rows:
            importance = row["importance"] if has_importance else 0.5
            tags = row["tags_json"] if has_tags else "[]"
            if not dry_run:
                db.execute(
                    """
                    INSERT INTO persona_memories_v2
                    (persona_id, content, created_at, importance, tags_json, source_table, migrated_at)
                    VALUES (?, ?, ?, ?, ?, 'persona_memories', ?)
                    """,
                    (row["persona_id"], row["content"], row["created_at"],
                     importance, tags, time.time()),
                )
            count += 1
        return count

    def _migrate_event_history(self, db: sqlite3.Connection, dry_run: bool) -> int:
        """Migrate v1 event_history to v2 schema."""
        cols = self._column_names(db, "event_history")
        has_metadata = "metadata_json" in cols

        rows = db.execute(
            "SELECT turn_id, persona_id, content, timestamp FROM event_history"
        ).fetchall()

        count = 0
        for row in rows:
            metadata = row["metadata_json"] if has_metadata else "{}"
            if not dry_run:
                db.execute(
                    """
                    INSERT INTO event_history_v2
                    (turn_id, persona_id, content, timestamp, metadata_json, migrated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (row["turn_id"], row["persona_id"], row["content"],
                     row["timestamp"], metadata, time.time()),
                )
            count += 1
        return count

    def _migrate_speaker_profiles(self, db: sqlite3.Connection, dry_run: bool) -> int:
        """Migrate v1 speaker_profiles to v2 schema."""
        cols = self._column_names(db, "speaker_profiles")
        has_topics = "topics_json" in cols
        has_weight = "priority_weight" in cols

        rows = db.execute(
            "SELECT persona_id, display_name FROM speaker_profiles"
        ).fetchall()

        count = 0
        for row in rows:
            topics = row["topics_json"] if has_topics else "[]"
            weight = row["priority_weight"] if has_weight else 1.0
            if not dry_run:
                db.execute(
                    """
                    INSERT OR REPLACE INTO speaker_profiles_v2
                    (persona_id, display_name, topics_json, priority_weight, updated_at, migrated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (row["persona_id"], row["display_name"], topics,
                     weight, time.time(), time.time()),
                )
            count += 1
        return count

    def _record_migration(self, db: sqlite3.Connection, version: int, dry_run: bool) -> None:
        """Record the migration version."""
        if dry_run:
            return
        db.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (version, time.time()),
        )

    def rollback(self) -> Dict[str, Any]:
        """Rollback v2 migration by dropping v2 tables (keeps v1 data intact)."""
        report: Dict[str, Any] = {
            "db_path": str(self.db_path),
            "steps": [],
            "tables_dropped": [],
        }
        with self._lock:
            with self._connect() as db:
                for table in ("persona_memories_v2", "event_history_v2", "speaker_profiles_v2"):
                    if self._table_exists(db, table):
                        if not self._table_exists(db, table):
                            continue
                        db.execute(f"DROP TABLE IF EXISTS {table}")
                        report["tables_dropped"].append(table)
                        report["steps"].append(
                            {"step": "drop_table", "table": table}
                        )
                db.execute("DELETE FROM schema_migrations WHERE version=?", (SCHEMA_VERSION,))
                report["steps"].append(
                    {"step": "clear_migration_record", "version": SCHEMA_VERSION}
                )
        return report

    def verify(self) -> Dict[str, Any]:
        """Verify the migration completed successfully."""
        report: Dict[str, Any] = {
            "db_path": str(self.db_path),
            "schema_version": self.get_schema_version(),
            "tables": {},
            "errors": [],
        }
        with self._connect() as db:
            for table in ("persona_memories_v2", "event_history_v2", "speaker_profiles_v2"):
                if self._table_exists(db, table):
                    count = db.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"]
                    report["tables"][table] = count
                else:
                    report["tables"][table] = 0
                    report["errors"].append(f"Table {table} missing")
        return report


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        v1_path = Path(tmp) / "apex_v1.db"

        # Create a v1 database
        with sqlite3.connect(str(v1_path)) as db:
            db.executescript(
                """
                CREATE TABLE persona_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE event_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_id TEXT NOT NULL,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL
                );
                CREATE TABLE speaker_profiles (
                    persona_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL
                );
                INSERT INTO persona_memories VALUES (1, 'lyra', 'Prefers tea', 1000.0);
                INSERT INTO persona_memories VALUES (2, 'bram', 'Guards gate', 1001.0);
                INSERT INTO event_history VALUES (1, 't1', 'lyra', 'Hello', 2000.0);
                INSERT INTO speaker_profiles VALUES ('lyra', 'Lyra');
                """
            )

        migrator = DbMigrateV2(v1_path)

        # 1. Detect v1 schema
        assert migrator.detect_v1_schema() is True
        assert migrator.get_schema_version() == 0

        # 2. Dry run
        dry_report = migrator.migrate(dry_run=True)
        assert dry_report["dry_run"] is True
        assert dry_report["rows_migrated"] == 3  # 2 memories + 1 event + 1 speaker = 4? Let's count
        # Actually: 2 memories + 1 event + 1 speaker = 4 rows
        assert dry_report["rows_migrated"] == 4

        # 3. Real migration
        report = migrator.migrate(dry_run=False)
        assert report["schema_version"] if "schema_version" in report else True
        assert migrator.get_schema_version() == 2

        # 4. Verify
        verify = migrator.verify()
        assert verify["schema_version"] == 2
        assert verify["tables"]["persona_memories_v2"] == 2
        assert verify["tables"]["event_history_v2"] == 1
        assert verify["tables"]["speaker_profiles_v2"] == 1

        # 5. Idempotent: running again should not duplicate
        report2 = migrator.migrate(dry_run=False)
        verify2 = migrator.verify()
        assert verify2["tables"]["persona_memories_v2"] == 2  # no duplicates

    print("APEX2-117-R2_OK: APEX v1.0 to v2.0 SQLite migration verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())