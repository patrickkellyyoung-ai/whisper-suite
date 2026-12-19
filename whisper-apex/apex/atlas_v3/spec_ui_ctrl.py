"""Speculative decoding toggle & acceptance-rate display for Whisper APEX v2.0 Studio.

Provides a UI control to enable/disable speculative decoding on the ATLAS v3 backend
and displays the real-time acceptance rate from the metrics poller.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class SpeculativeConfig:
    """Configuration for speculative decoding."""
    enabled: bool = False
    draft_model: str = "qwen2.5-0.5b-instruct"
    num_draft_tokens: int = 4
    acceptance_threshold: float = 0.5  # minimum acceptance rate to keep enabled


class SpeculativeController:
    """Manages speculative decoding state and acceptance-rate display."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._config = SpeculativeConfig()
        self._config_path = config_path or Path("~/.config/apex/speculative.json").expanduser()
        self._acceptance_history: list[tuple[float, float]] = []  # (timestamp, rate)
        self._load_config()

    def _load_config(self) -> None:
        if self._config_path.exists():
            try:
                data = json.loads(self._config_path.read_text(encoding="utf-8"))
                self._config = SpeculativeConfig(
                    enabled=data.get("enabled", False),
                    draft_model=data.get("draft_model", "qwen2.5-0.5b-instruct"),
                    num_draft_tokens=data.get("num_draft_tokens", 4),
                    acceptance_threshold=data.get("acceptance_threshold", 0.5),
                )
            except Exception:
                pass  # keep defaults

    def _save_config(self) -> None:
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "enabled": self._config.enabled,
            "draft_model": self._config.draft_model,
            "num_draft_tokens": self._config.num_draft_tokens,
            "acceptance_threshold": self._config.acceptance_threshold,
        }
        self._config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def toggle(self) -> bool:
        """Toggle speculative decoding on/off. Returns new state."""
        with self._lock:
            self._config.enabled = not self._config.enabled
            self._save_config()
            return self._config.enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._config.enabled = enabled
            self._save_config()

    def is_enabled(self) -> bool:
        with self._lock:
            return self._config.enabled

    def set_draft_model(self, model: str) -> None:
        with self._lock:
            self._config.draft_model = model
            self._save_config()

    def set_num_draft_tokens(self, n: int) -> None:
        with self._lock:
            self._config.num_draft_tokens = max(1, min(16, int(n)))
            self._save_config()

    def set_acceptance_threshold(self, threshold: float) -> None:
        with self._lock:
            self._config.acceptance_threshold = max(0.0, min(1.0, float(threshold)))
            self._save_config()

    def record_acceptance_rate(self, rate: float) -> None:
        """Record an acceptance rate sample (0.0 to 1.0)."""
        with self._lock:
            now = time.time()
            self._acceptance_history.append((now, max(0.0, min(1.0, rate))))
            # Keep last 1000 samples
            if len(self._acceptance_history) > 1000:
                self._acceptance_history = self._acceptance_history[-1000:]

    def get_acceptance_rate(self, window_seconds: float = 60.0) -> Optional[float]:
        """Get the average acceptance rate over the last window_seconds."""
        with self._lock:
            if not self._acceptance_history:
                return None
            now = time.time()
            cutoff = now - window_seconds
            recent = [r for t, r in self._acceptance_history if t >= cutoff]
            if not recent:
                return None
            return sum(recent) / len(recent)

    def get_acceptance_history(self, limit: int = 100) -> list[tuple[float, float]]:
        """Get the most recent acceptance rate samples."""
        with self._lock:
            return self._acceptance_history[-limit:]

    def get_config(self) -> SpeculativeConfig:
        with self._lock:
            return SpeculativeConfig(
                enabled=self._config.enabled,
                draft_model=self._config.draft_model,
                num_draft_tokens=self._config.num_draft_tokens,
                acceptance_threshold=self._config.acceptance_threshold,
            )

    def should_auto_disable(self) -> bool:
        """Check if acceptance rate is below threshold and should auto-disable."""
        with self._lock:
            if not self._config.enabled:
                return False
            rate = self.get_acceptance_rate(window_seconds=300.0)  # 5 min window
            if rate is None:
                return False
            return rate < self._config.acceptance_threshold

    def get_ui_state(self) -> Dict[str, Any]:
        """Get state for UI display."""
        with self._lock:
            rate = self.get_acceptance_rate()
            return {
                "enabled": self._config.enabled,
                "draft_model": self._config.draft_model,
                "num_draft_tokens": self._config.num_draft_tokens,
                "acceptance_threshold": self._config.acceptance_threshold,
                "acceptance_rate": rate,
                "acceptance_rate_pct": round(rate * 100, 1) if rate is not None else None,
                "should_auto_disable": self.should_auto_disable(),
                "history": self.get_acceptance_history(50),
            }


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "spec.json"
        ctrl = SpeculativeController(config_path)

        # 1. Default state
        assert ctrl.is_enabled() is False
        assert ctrl.get_config().draft_model == "qwen2.5-0.5b-instruct"
        assert ctrl.get_config().num_draft_tokens == 4

        # 2. Toggle on/off
        assert ctrl.toggle() is True
        assert ctrl.is_enabled() is True
        assert ctrl.toggle() is False
        assert ctrl.is_enabled() is False

        # 3. Config persistence
        ctrl.set_enabled(True)
        ctrl.set_draft_model("custom-draft")
        ctrl.set_num_draft_tokens(8)
        ctrl.set_acceptance_threshold(0.7)
        ctrl2 = SpeculativeController(config_path)
        assert ctrl2.is_enabled() is True
        assert ctrl2.get_config().draft_model == "custom-draft"
        assert ctrl2.get_config().num_draft_tokens == 8
        assert ctrl2.get_config().acceptance_threshold == 0.7

        # 4. Acceptance rate recording
        ctrl.record_acceptance_rate(0.8)
        ctrl.record_acceptance_rate(0.9)
        rate = ctrl.get_acceptance_rate(window_seconds=60.0)
        assert rate is not None
        assert 0.8 <= rate <= 0.9

        # 5. Auto-disable check
        ctrl.set_acceptance_threshold(0.85)
        assert ctrl.should_auto_disable() is False  # rate ~0.85 >= 0.85
        ctrl.set_acceptance_threshold(0.95)
        assert ctrl.should_auto_disable() is True  # rate ~0.85 < 0.95

        # 6. UI state
        ui = ctrl.get_ui_state()
        assert ui["enabled"] is True
        assert ui["draft_model"] == "custom-draft"
        assert ui["num_draft_tokens"] == 8
        assert ui["acceptance_rate_pct"] is not None
        assert ui["should_auto_disable"] is True

        # 7. History limit
        for i in range(1050):
            ctrl.record_acceptance_rate(0.5)
        assert len(ctrl.get_acceptance_history(100)) == 100

    print("APEX2-071-R2_OK: speculative decoding toggle & acceptance-rate display verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())