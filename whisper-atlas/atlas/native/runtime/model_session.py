"""Unified NativeModelSession Lifecycle (ATLAS3-069-R2).
Provides load, step, reset, fork (copy-on-write KV/token state), and unload
for Whisper ATLAS v3.0 native inference sessions.
"""
import copy
import uuid
from typing import Any, Callable, Dict, List, Optional


class NativeModelSession:
    def __init__(
        self,
        model_id: str,
        runner_factory: Optional[Callable[[str], Any]] = None,
        session_id: Optional[str] = None,
    ):
        self.model_id = model_id
        self.runner_factory = runner_factory
        self.session_id = session_id or f"sess-{uuid.uuid4().hex[:10]}"
        self.loaded = False
        self.runner: Any = None
        self.tokens: List[int] = []
        self.kv_state: Dict[str, Any] = {}

    def load(self) -> "NativeModelSession":
        if not self.loaded:
            if self.runner_factory is not None:
                self.runner = self.runner_factory(self.model_id)
            self.loaded = True
        return self

    def step(self, token_id: int) -> Dict[str, Any]:
        if not self.loaded:
            raise RuntimeError("Cannot step an unloaded NativeModelSession")
        pos = len(self.tokens)
        self.tokens.append(token_id)
        logits = None
        if self.runner is not None and hasattr(self.runner, "forward_token"):
            logits = self.runner.forward_token(token_id, pos)
        self.kv_state[f"pos_{pos}"] = token_id
        return {"pos": pos, "token_id": token_id, "logits": logits}

    def reset(self) -> None:
        self.tokens.clear()
        self.kv_state.clear()
        if self.runner is not None and hasattr(self.runner, "reset_cache"):
            self.runner.reset_cache()

    def fork(self) -> "NativeModelSession":
        if not self.loaded:
            raise RuntimeError("Cannot fork an unloaded NativeModelSession")
        child = NativeModelSession(
            model_id=self.model_id,
            runner_factory=self.runner_factory,
        )
        child.loaded = True
        child.runner = self.runner
        child.tokens = list(self.tokens)
        child.kv_state = copy.deepcopy(self.kv_state)
        return child

    def unload(self) -> None:
        self.tokens.clear()
        self.kv_state.clear()
        self.runner = None
        self.loaded = False
