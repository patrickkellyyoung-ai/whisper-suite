"""APEX2-117-R2 acceptance: APEX v1.0 to v2.0 SQLite migration helper."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "multimodal"))

from db_migrate_v2 import DbMigrateV2, MigrationError


def test_detect_v1_schema():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "apex_v1.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
            db.executescript(
                """
                CREATE TABLE persona_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
        migrator = DbMigrateV2(v1_path)
        assert migrator.detect_v1_schema() is True
        assert migrator.get_schema_version() == 0


def test_no_v1_schema():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "empty.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
            db.executescript("CREATE TABLE other (id INTEGER);")
        migrator = DbMigrateV2(v1_path)
        assert migrator.detect_v1_schema() is False


def test_migrate_persona_memories():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "apex_v1.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
            db.executescript(
                """
                CREATE TABLE persona_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                INSERT INTO persona_memories VALUES (1, 'lyra', 'Prefers tea', 1000.0);
                INSERT INTO persona_memories VALUES (2, 'bram', 'Guards gate', 1001.0);
                """
            )
        migrator = DbMigrateV2(v1_path)
        report = migrator.migrate(dry_run=False)
        assert migrator.get_schema_version() == 2
        verify = migrator.verify()
        assert verify["tables"]["persona_memories_v2"] == 2


def test_migrate_event_history():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "apex_v1.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
            db.executescript(
                """
                CREATE TABLE event_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_id TEXT NOT NULL,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL
                );
                INSERT INTO event_history VALUES (1, 't1', 'lyra', 'Hello', 2000.0);
                """
            )
        migrator = DbMigrateV2(v1_path)
        report = migrator.migrate(dry_run=False)
        verify = migrator.verify()
        assert verify["tables"]["event_history_v2"] == 1


def test_migrate_speaker_profiles():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "apex_v1.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
            db.executescript(
                """
                CREATE TABLE speaker_profiles (
                    persona_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL
                );
                INSERT INTO speaker_profiles VALUES ('lyra', 'Lyra');
                """
            )
        migrator = DbMigrateV2(v1_path)
        report = migrator.migrate(dry_run=False)
        verify = migrator.verify()
        assert verify["tables"]["speaker_profiles_v2"] == 1


def test_full_migration():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "apex_v1.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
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
        report = migrator.migrate(dry_run=False)
        assert migrator.get_schema_version() == 2
        verify = migrator.verify()
        assert verify["tables"]["persona_memories_v2"] == 2
        assert verify["tables"]["event_history_v2"] == 1
        assert verify["tables"]["speaker_profiles_v2"] == 1


def test_idempotent_migration():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "apex_v1.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
            db.executescript(
                """
                CREATE TABLE persona_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                INSERT INTO persona_memories VALUES (1, 'lyra', 'Prefers tea', 1000.0);
                """
            )
        migrator = DbMigrateV2(v1_path)
        migrator.migrate(dry_run=False)
        verify1 = migrator.verify()
        migrator.migrate(dry_run=False)  # run again
        verify2 = migrator.verify()
        assert verify1["tables"]["persona_memories_v2"] == verify2["tables"]["persona_memories_v2"]


def test_rollback():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "apex_v1.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
            db.executescript(
                """
                CREATE TABLE persona_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                INSERT INTO persona_memories VALUES (1, 'lyra', 'Prefers tea', 1000.0);
                """
            )
        migrator = DbMigrateV2(v1_path)
        migrator.migrate(dry_run=False)
        assert migrator.get_schema_version() == 2
        rollback_report = migrator.rollback()
        assert "persona_memories_v2" in rollback_report["tables_dropped"]
        assert migrator.get_schema_version() == 0


def test_dry_run():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v1_path = Path(tmp) / "apex_v1.db"
        with __import__("sqlite3").connect(str(v1_path)) as db:
            db.executescript(
                """
                CREATE TABLE persona_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                INSERT INTO persona_memories VALUES (1, 'lyra', 'Prefers tea', 1000.0);
                """
            )
        migrator = DbMigrateV2(v1_path)
        report = migrator.migrate(dry_run=True)
        assert report["dry_run"] is True
        assert migrator.get_schema_version() == 0  # no actual migration


def main():
    test_detect_v1_schema()
    test_no_v1_schema()
    test_migrate_persona_memories()
    test_migrate_event_history()
    test_migrate_speaker_profiles()
    test_full_migration()
    test_idempotent_migration()
    test_rollback()
    test_dry_run()
    print("APEX2-117-R2_OK: APEX v1.0 to v2.0 SQLite migration verified")


if __name__ == "__main__":
    main()