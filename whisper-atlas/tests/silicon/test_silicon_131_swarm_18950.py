"""SILICON-131: live :18950 swarm profile and five-slot NVRTC verification.

This executable integration test checks the CLI configuration, starts the
actual ATLAS HTTP server on the swarm port, and drives five concurrent decode
slots through the real NVRTC CUDA bridge. No model download or external engine
is required.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api import app
from atlas.silicon.continuous_batch import BatchRequest, ContinuousBatchScheduler
from atlas.silicon.nvrtc_driver import get_driver

PORT = 18950
TOKEN_CU = r"""
extern "C" __global__ void swarm_next(const int* input, int* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = (input[2 * i] * 17 + 11 + input[2 * i + 1]) % 997;
}
"""


def _expected(prompt: tuple[int, ...], count: int) -> list[int]:
    context = list(prompt)
    result = []
    for _ in range(count):
        token = ((context[-1] if context else 0) * 17 + 11 + len(context)) % 997
        context.append(token)
        result.append(token)
    return result


class NvrtcTokenProducer:
    """Batched token step performed on the GPU using ATLAS's NVRTC bridge."""

    def __init__(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("SILICON-131 requires a live CUDA device")
        self.driver = get_driver()
        self.function = self.driver.get_function(TOKEN_CU, "swarm_next", device_idx=0)
        self.stream = torch.cuda.Stream(device=0)
        self.peak = 0

    def __call__(self, states) -> list[int]:
        self.peak = max(self.peak, len(states))
        pairs = [[state.tokens[-1] if state.tokens else 0, len(state.tokens)]
                 for state in states]
        with torch.cuda.device(0), torch.cuda.stream(self.stream):
            inputs = torch.tensor(pairs, dtype=torch.int32, device="cuda:0")
            output = torch.empty(len(states), dtype=torch.int32, device="cuda:0")
            self.driver.launch(self.function, (1, 1, 1), (64, 1, 1),
                               [inputs, output, len(states)],
                               stream_ptr=self.stream.cuda_stream)
            return output.cpu().tolist()


def _http_json(path: str) -> tuple[int, dict]:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=3) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def test_swarm_18950_profile_and_five_live_nvrtc_slots():
    # Confirm the public CLI forwards the exact requested port and profile.
    with patch.object(app, "run_server") as run_server:
        assert app.main(["--host", "127.0.0.1", "--port", str(PORT),
                         "--profile", "swarm"]) == 0
        run_server.assert_called_once()
        kwargs = run_server.call_args.kwargs
        assert kwargs["host"] == "127.0.0.1"
        assert kwargs["port"] == PORT
        assert kwargs["profile"] == "swarm"

    # Launch the same production handler/server classes bound to :18950.
    # If another process owns this port, fail with an actionable message.
    old_profile = os.environ.get("ATLAS_PROFILE")
    os.environ["ATLAS_PROFILE"] = "swarm"
    server = None
    thread = None
    try:
        db_path = ROOT.parent / ".silicon_131_registry.sqlite"
        runtime = app.AtlasRuntimeManager(db_path=db_path)
        try:
            server = app.UnifiedAtlasServer(("127.0.0.1", PORT), runtime,
                                            app.DEFAULT_ROOT)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    status, health = _http_json("/health")
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    time.sleep(0.05)
            else:
                pytest.fail("ATLAS server did not become healthy on 127.0.0.1:18950")
            assert status == 200
            assert health["status"] == "ok"
            assert health["service"] == "whisper-atlas"
            status, ready = _http_json("/ready")
            assert status == 200 and ready["ready"] is True
            assert os.environ["ATLAS_PROFILE"] == "swarm"
            print(f"HTTP swarm profile: :{PORT} health=ok ready={ready['ready']}")
        finally:
            for suffix in ("", "-wal", "-shm"):
                with suppress(FileNotFoundError, PermissionError):
                    Path(str(db_path) + suffix).unlink()
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=3)
        if old_profile is None:
            os.environ.pop("ATLAS_PROFILE", None)
        else:
            os.environ["ATLAS_PROFILE"] = old_profile

    cache_dir = ROOT.parent / ".silicon_131_ptx_cache"
    old_cache = os.environ.get("ATLAS_PTX_CACHE_DIR")
    os.environ["ATLAS_PTX_CACHE_DIR"] = str(cache_dir)
    try:
        producer = NvrtcTokenProducer()
        requests = [BatchRequest(f"swarm-{i}", tuple((i * 19 + j * 7) % 997
                                                      for j in range(2 + i % 4)),
                                 max_new_tokens=3 + i % 3)
                    for i in range(12)]
        scheduler = ContinuousBatchScheduler(max_seqs=5, max_batch_tokens=64,
                                             kv_blocks=128, block_size=4)
        results = scheduler.run(requests, producer)
        assert set(results) == {request.id for request in requests}
        for request in requests:
            assert results[request.id].output_tokens == _expected(
                request.prompt_tokens, request.max_new_tokens)
        assert scheduler.stats["peak_concurrent"] == 5
        assert producer.peak == 5
        assert scheduler.stats["admitted"] == scheduler.stats["finished"] == len(requests)
        assert scheduler.kv.stats()["free_blocks"] == 128
        assert scheduler.kv.stats()["live_sequences"] == 0
        print(f"NVRTC swarm slots=5 requests={len(requests)} steps={scheduler.stats['steps']} "
              f"generated={scheduler.stats['generated_tokens']} cuda:0")
    finally:
        if old_cache is None:
            os.environ.pop("ATLAS_PTX_CACHE_DIR", None)
        else:
            os.environ["ATLAS_PTX_CACHE_DIR"] = old_cache
        if cache_dir.exists():
            for cache_file in cache_dir.iterdir():
                if cache_file.is_file():
                    with suppress(PermissionError):
                        cache_file.unlink()
            with suppress(OSError):
                cache_dir.rmdir()


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON131_SWARM_18950_OK")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
