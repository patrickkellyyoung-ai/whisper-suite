"""ATLAS3-159 acceptance: concurrent cancels, hotswaps and numerical parity."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.perf.test_chaos_load import (  # noqa: E402
    ChaosConfig, ChaosLoadError, run_chaos,
)


def test_eight_client_random_cancel_and_hot_swap_load_is_numeric_and_leak_free():
    report = run_chaos(ChaosConfig(requests_per_client=4, swaps=3, tokens_per_request=12,
                                   step_delay_s=0.0002, seed=159))
    assert report["clients"] == 8 and report["requests"] == 32
    assert report["successful_swaps"] == 3
    assert len(report["model_snapshots"]) > 1
    assert report["cancelled"] > 0 and report["completed"] > 0
    assert report["numeric_matches"] == 32
    assert report["vram_after_shutdown"]["used_bytes"] == 0
    assert report["manager_stats"]["in_flight_requests"] == 0


@pytest.mark.parametrize("config", [
    ChaosConfig(clients=7),
    ChaosConfig(requests_per_client=0),
    ChaosConfig(cancel_rate=1.0),
    ChaosConfig(hidden_size=10),
])
def test_invalid_chaos_configuration_is_rejected(config):
    with pytest.raises(ChaosLoadError):
        run_chaos(config)
