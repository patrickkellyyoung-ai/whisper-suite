import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "personas_v2"))
from memory_store import PersonaMemoryStore


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = Path(tmp) / "memories.db"
        store = PersonaMemoryStore(db_path)

        assert store.get_schema_version() == 2

        store.add_memory("lyra", "Prefers herbal tea at dawn.", importance=0.8, tags=["habit"])
        store.add_memory("bram", "Guards the Thornhold north gate.", importance=0.9, tags=["duty"])

        # Strict isolation: lyra cannot see bram's memories
        lyra_mems = store.query_memories("lyra")
        assert len(lyra_mems) == 1
        assert "tea" in lyra_mems[0]["content"]

        bram_mems = store.query_memories("bram", search="Thornhold")
        assert len(bram_mems) == 1

        deleted = store.delete_persona_memories("lyra")
        assert deleted == 1
        assert len(store.query_memories("lyra")) == 0
        assert len(store.query_memories("bram")) == 1

    print("APEX2-001_OK")


if __name__ == "__main__":
    main()
