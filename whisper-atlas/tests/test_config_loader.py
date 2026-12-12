import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.config_loader import resolve_config  # noqa: E402


def test_precedence_order_defaults_file_env_cli(tmp_path):
    cfg_file = tmp_path / "atlas.json"
    cfg_file.write_text(json.dumps({"thread_counts": 4, "gpu_limits": 2, "ports": [8000]}), encoding="utf-8")

    # File sets thread_counts=4; env overrides to 8; CLI overrides to 16.
    env = {"ATLAS_THREAD_COUNTS": "8", "ATLAS_GPU_LIMITS": "3", "ATLAS_MODEL_ROOTS": "/m1,/m2"}
    cli = {"thread_counts": 16}

    eff = resolve_config(config_file=cfg_file, cli_overrides=cli, environ=env)

    assert eff.config.thread_counts == 16
    assert eff.source_of("thread_counts") == "cli"
    assert eff.config.gpu_limits == 3          # env beats file (2)
    assert eff.source_of("gpu_limits") == "env"
    assert eff.config.ports == [8000]          # file only
    assert eff.source_of("ports") == "file"
    assert eff.config.model_roots == ["/m1", "/m2"]
    assert eff.source_of("model_roots") == "env"
    assert eff.source_of("default_sampling") == "default"


def test_defaults_when_no_layers(tmp_path):
    eff = resolve_config(config_file=tmp_path / "missing.json", cli_overrides={}, environ={})
    assert eff.config.thread_counts == 1
    assert eff.config.gpu_limits == 0
    assert all(src == "default" for src in eff.provenance.values())


def test_env_beats_file_but_cli_beats_env(tmp_path):
    cfg_file = tmp_path / "atlas.json"
    cfg_file.write_text(json.dumps({"gpu_limits": 2}), encoding="utf-8")
    eff = resolve_config(cfg_file, {}, {"ATLAS_GPU_LIMITS": "5"})
    assert eff.config.gpu_limits == 5 and eff.source_of("gpu_limits") == "env"
    eff2 = resolve_config(cfg_file, {"gpu_limits": 7}, {"ATLAS_GPU_LIMITS": "5"})
    assert eff2.config.gpu_limits == 7 and eff2.source_of("gpu_limits") == "cli"


def test_unknown_cli_key_rejected():
    with pytest.raises(ValueError) as exc:
        resolve_config(None, {"bogus": 1}, {})


    assert isinstance(exc.value, ValueError)
def test_unknown_file_key_rejected(tmp_path):
    cfg_file = tmp_path / "atlas.json"
    cfg_file.write_text(json.dumps({"nope": 1}), encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        resolve_config(cfg_file, {}, {})


    assert isinstance(exc.value, ValueError)
if __name__ == "__main__":
    # Lets runner_cli.py `units` execute the real pytest suite when run as a script.
    raise SystemExit(pytest.main([__file__, "-v"]))
