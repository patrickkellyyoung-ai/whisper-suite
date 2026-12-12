import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.config_reload import RuntimeConfig  # noqa: E402


def test_hot_fields_update_live():
    rc = RuntimeConfig({"log_level": "INFO", "max_queue": 64, "port": 8000, "backend": "cpu"})
    res = rc.reload({"log_level": "DEBUG", "max_queue": 128, "port": 8000, "backend": "cpu"})
    assert res.restart_required is False
    assert res.applied == {"log_level": "DEBUG", "max_queue": 128}
    assert rc.get("log_level") == "DEBUG"
    assert rc.get("max_queue") == 128


def test_restart_field_returns_restart_required_without_mutation():
    rc = RuntimeConfig({"log_level": "INFO", "max_queue": 64, "port": 8000, "backend": "cpu"})
    before = rc.active
    res = rc.reload({"log_level": "ERROR", "max_queue": 999, "port": 9090, "backend": "cuda"})
    assert res.restart_required is True
    assert res.pending_restart == {"port": 9090, "backend": "cuda"}
    assert res.applied == {}
    # Active state fully unchanged, including the hot fields edited in the same reload.
    assert rc.active == before


def test_backend_only_change_requires_restart():
    rc = RuntimeConfig()
    res = rc.reload({"backend": "cuda"})
    assert res.restart_required is True
    assert rc.get("backend") == "cpu"


def test_no_change_is_noop():
    rc = RuntimeConfig()
    res = rc.reload({"log_level": "INFO", "max_queue": 64})
    assert res.restart_required is False and res.applied == {}


@pytest.mark.parametrize("bad", [
    {"log_level": "TRACE"},
    {"max_queue": 0},
    {"max_queue": True},
    {"port": 70000},
])
def test_invalid_values_rejected_without_mutation(bad):
    rc = RuntimeConfig()
    before = rc.active
    res = rc.reload(bad)
    assert res.error is not None
    assert rc.active == before


def test_unknown_field_rejected_without_mutation():
    rc = RuntimeConfig()
    before = rc.active
    res = rc.reload({"nonsense": 1, "log_level": "DEBUG"})
    assert res.error is not None
    assert rc.active == before


if __name__ == "__main__":
    # Lets runner_cli.py `units` execute the real pytest suite when run as a script.
    raise SystemExit(pytest.main([__file__, "-v"]))
