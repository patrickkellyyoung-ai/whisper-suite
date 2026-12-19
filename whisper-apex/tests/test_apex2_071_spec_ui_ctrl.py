"""APEX2-071-R2 acceptance: speculative decoding toggle & acceptance-rate display."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "atlas_v3"))

from spec_ui_ctrl import SpeculativeController, SpeculativeConfig


def test_default_state():
    with tempfile.TemporaryDirectory() as tmp:
        ctrl = SpeculativeController(Path(tmp) / "spec.json")
        assert ctrl.is_enabled() is False
        cfg = ctrl.get_config()
        assert cfg.draft_model == "qwen2.5-0.5b-instruct"
        assert cfg.num_draft_tokens == 4
        assert cfg.acceptance_threshold == 0.5


def test_toggle():
    with tempfile.TemporaryDirectory() as tmp:
        ctrl = SpeculativeController(Path(tmp) / "spec.json")
        assert ctrl.toggle() is True
        assert ctrl.is_enabled() is True
        assert ctrl.toggle() is False
        assert ctrl.is_enabled() is False


def test_config_persistence():
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "spec.json"
        ctrl = SpeculativeController(config_path)
        ctrl.set_enabled(True)
        ctrl.set_draft_model("custom-draft")
        ctrl.set_num_draft_tokens(8)
        ctrl.set_acceptance_threshold(0.7)

        ctrl2 = SpeculativeController(config_path)
        assert ctrl2.is_enabled() is True
        assert ctrl2.get_config().draft_model == "custom-draft"
        assert ctrl2.get_config().num_draft_tokens == 8
        assert ctrl2.get_config().acceptance_threshold == 0.7


def test_acceptance_rate_recording():
    with tempfile.TemporaryDirectory() as tmp:
        ctrl = SpeculativeController(Path(tmp) / "spec.json")
        ctrl.record_acceptance_rate(0.8)
        ctrl.record_acceptance_rate(0.9)
        rate = ctrl.get_acceptance_rate(window_seconds=60.0)
        assert rate is not None
        assert 0.8 <= rate <= 0.9


def test_auto_disable():
    with tempfile.TemporaryDirectory() as tmp:
        ctrl = SpeculativeController(Path(tmp) / "spec.json")
        ctrl.set_enabled(True)
        ctrl.record_acceptance_rate(0.9)
        ctrl.set_acceptance_threshold(0.85)
        assert ctrl.should_auto_disable() is False  # rate >= threshold
        ctrl.set_acceptance_threshold(0.95)
        assert ctrl.should_auto_disable() is True  # rate < threshold


def test_ui_state():
    with tempfile.TemporaryDirectory() as tmp:
        ctrl = SpeculativeController(Path(tmp) / "spec.json")
        ctrl.set_enabled(True)
        ctrl.set_draft_model("custom-draft")
        ctrl.set_num_draft_tokens(8)
        ctrl.record_acceptance_rate(0.85)
        ui = ctrl.get_ui_state()
        assert ui["enabled"] is True
        assert ui["draft_model"] == "custom-draft"
        assert ui["num_draft_tokens"] == 8
        assert ui["acceptance_rate_pct"] == 85.0
        assert ui["should_auto_disable"] is False


def test_history_limit():
    with tempfile.TemporaryDirectory() as tmp:
        ctrl = SpeculativeController(Path(tmp) / "spec.json")
        for i in range(1050):
            ctrl.record_acceptance_rate(0.5)
        assert len(ctrl.get_acceptance_history(100)) == 100


def test_num_draft_tokens_clamped():
    with tempfile.TemporaryDirectory() as tmp:
        ctrl = SpeculativeController(Path(tmp) / "spec.json")
        ctrl.set_num_draft_tokens(0)
        assert ctrl.get_config().num_draft_tokens == 1
        ctrl.set_num_draft_tokens(100)
        assert ctrl.get_config().num_draft_tokens == 16


def main():
    test_default_state()
    test_toggle()
    test_config_persistence()
    test_acceptance_rate_recording()
    test_auto_disable()
    test_ui_state()
    test_history_limit()
    test_num_draft_tokens_clamped()
    print("APEX2-071-R2_OK: speculative decoding toggle & acceptance-rate display verified")


if __name__ == "__main__":
    main()