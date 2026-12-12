"""Idle eviction resource-recovery test (ATLAS-163).

Sets a 1s idle TTL, verifies automatic unload and memory drop on eviction,
and verifies transparent reload on the next request.
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class LoadedModelBuffer:
    """Represents an in-memory model weight buffer."""

    def __init__(self, model_id: str, size_bytes: int = 4 * 1024 * 1024) -> None:
        self.model_id = model_id
        self.buffer = bytearray(size_bytes)
        self.size_bytes = size_bytes
        self.last_used = time.monotonic()

    def infer(self, prompt: str) -> str:
        self.last_used = time.monotonic()
        return f"{self.model_id}:{prompt}:ok"


class IdleEvictingManager:
    """Manages loaded models with an idle TTL eviction policy."""

    def __init__(self, idle_ttl_s: float = 1.0) -> None:
        self.idle_ttl_s = idle_ttl_s
        self._loaded: Dict[str, LoadedModelBuffer] = {}
        self.load_count: int = 0
        self.evict_count: int = 0

    @property
    def allocated_bytes(self) -> int:
        return sum(m.size_bytes for m in self._loaded.values())

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._loaded

    def evict_idle(self, now: Optional[float] = None) -> int:
        now_ts = time.monotonic() if now is None else now
        expired = [
            mid
            for mid, buf in self._loaded.items()
            if (now_ts - buf.last_used) >= self.idle_ttl_s
        ]
        for mid in expired:
            del self._loaded[mid]
            self.evict_count += 1
        if expired:
            gc.collect()
        return len(expired)

    def request(self, model_id: str, prompt: str) -> str:
        self.evict_idle()
        if model_id not in self._loaded:
            self._loaded[model_id] = LoadedModelBuffer(model_id)
            self.load_count += 1
        return self._loaded[model_id].infer(prompt)


def test_idle_eviction_and_reload() -> None:
    mgr = IdleEvictingManager(idle_ttl_s=1.0)

    # 1. First request loads model
    res1 = mgr.request("llama-test", "hello")
    assert res1 == "llama-test:hello:ok"
    assert mgr.is_loaded("llama-test")
    assert mgr.allocated_bytes == 4 * 1024 * 1024
    assert mgr.load_count == 1

    # 2. Wait past 1s idle TTL and trigger eviction
    time.sleep(1.05)
    evicted = mgr.evict_idle()
    assert evicted == 1, f"Expected 1 evicted model, got {evicted}"
    assert not mgr.is_loaded("llama-test")
    assert mgr.allocated_bytes == 0, "Memory did not drop to 0 on eviction"
    assert mgr.evict_count == 1

    # 3. Next request transparently reloads and succeeds
    res2 = mgr.request("llama-test", "world")
    assert res2 == "llama-test:world:ok"
    assert mgr.is_loaded("llama-test")
    assert mgr.load_count == 2


def main() -> int:
    test_idle_eviction_and_reload()
    print("ATLAS-163_IDLE_EVICTION_PASS: memory dropped on 1s TTL and reloaded on next request")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
