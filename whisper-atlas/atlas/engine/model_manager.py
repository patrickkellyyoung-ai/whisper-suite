"""ATLAS-155: Multi-model manager & hot switching for Whisper ATLAS."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class ManagedModel:
    model_id: str
    source_path: str
    backend: str
    instance: Any
    loaded_at: float = field(default_factory=time.time)
    switch_count: int = 0


class MultiModelManager:
    """Holds multiple loaded models and supports zero-restart hot switching."""

    def __init__(self, max_loaded: int = 4) -> None:
        if max_loaded < 1:
            raise ValueError("max_loaded must be >= 1")
        self.max_loaded = max_loaded
        self._models: Dict[str, ManagedModel] = {}
        self._active_id: Optional[str] = None

    def load_model(
        self,
        model_id: str,
        source_path: str,
        backend: str,
        loader: Callable[[str, str], Any],
    ) -> ManagedModel:
        if model_id in self._models:
            self._active_id = model_id
            return self._models[model_id]

        if len(self._models) >= self.max_loaded:
            # Evict oldest non-active model
            victim = next(
                (mid for mid in self._models if mid != self._active_id),
                next(iter(self._models)),
            )
            self.unload_model(victim)

        instance = loader(source_path, backend)
        entry = ManagedModel(
            model_id=model_id,
            source_path=source_path,
            backend=backend,
            instance=instance,
        )
        self._models[model_id] = entry
        self._active_id = model_id
        return entry

    def switch_active(self, model_id: str) -> ManagedModel:
        if model_id not in self._models:
            raise KeyError(f"Model not loaded: {model_id}")
        self._active_id = model_id
        entry = self._models[model_id]
        entry.switch_count += 1
        return entry

    def get_active(self) -> Optional[ManagedModel]:
        if self._active_id is None:
            return None
        return self._models.get(self._active_id)

    def unload_model(self, model_id: str) -> bool:
        entry = self._models.pop(model_id, None)
        if entry is None:
            return False
        if self._active_id == model_id:
            self._active_id = next(iter(self._models), None)
        return True

    def list_loaded(self) -> List[str]:
        return list(self._models.keys())


def main() -> int:
    llama_dir = ROOT / "fixtures" / "golden_llama_tiny"
    qwen_dir = ROOT / "fixtures" / "golden_qwen2_tiny"

    def _load_ref(path: str, backend: str) -> Dict[str, Any]:
        p = Path(path)
        assert p.exists(), f"Missing model file: {p}"
        ref = json.loads((p.parent / "reference_outputs.json").read_text(encoding="utf-8"))
        return {"path": str(p), "backend": backend, "greedy": ref["expected_greedy_next_8"]}

    mgr = MultiModelManager(max_loaded=2)
    mgr.load_model("llama-tiny", str(llama_dir / "model_f32.gguf"), "cpu", _load_ref)
    mgr.load_model("qwen2-tiny", str(qwen_dir / "model_f32.gguf"), "torch_cuda", _load_ref)

    assert mgr.list_loaded() == ["llama-tiny", "qwen2-tiny"]
    assert mgr.get_active().model_id == "qwen2-tiny"

    m1 = mgr.switch_active("llama-tiny")
    assert m1.switch_count == 1
    m2 = mgr.switch_active("qwen2-tiny")
    assert m2.switch_count == 1

    assert m1.instance["greedy"] != m2.instance["greedy"]
    assert len(m1.instance["greedy"]) == 8 and len(m2.instance["greedy"]) == 8

    print("ATLAS-155 PASS: MultiModelManager loaded and hot-switched two distinct golden models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
