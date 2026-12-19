"""Actual key routing, topology movement, process determinism and VM binding."""
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from whisper_lang.stdlib import hash_ring
from whisper_lang.stdlib.hash_ring import HashRing, HashRingError


def test_insertion_order_utf8_bytes_and_snapshot_roundtrip():
    nodes = ["alpha", "beta", "\u03bb"]
    first = HashRing(nodes)
    second = HashRing(reversed(nodes))
    restored = HashRing.from_snapshot(json.loads(json.dumps(first.snapshot())))
    for number in range(1000):
        key = f"account-{number}"
        assert first.get_node(key) == second.get_node(key) == restored.get_node(key)
        assert first.get_node(key.encode()) == first.lookup(key)
    snapshot = first.snapshot()
    snapshot["nodes"]["alpha"] = 99
    assert first.snapshot()["nodes"]["alpha"] == 1


def test_add_and_remove_move_only_affected_node_intervals():
    ring = HashRing(["a", "b", "c"], replicas=256)
    keys = [f"item-{number}" for number in range(6000)]
    before = {key: ring.get_node(key) for key in keys}
    assert ring.add("d")
    after = {key: ring.get_node(key) for key in keys}
    moved = [key for key in keys if before[key] != after[key]]
    assert 0.12 < len(moved) / len(keys) < 0.38
    assert {after[key] for key in moved} == {"d"}
    ring.remove("b")
    final = {key: ring.get_node(key) for key in keys}
    assert all(final[key] == after[key] for key in keys if after[key] != "b")
    assert all(final[key] != "b" for key in keys)


def test_weights_and_distinct_clockwise_replica_routing():
    ring = HashRing(replicas=256)
    ring.add("small")
    ring.add("large", weight=2)
    counts = Counter(ring.get_node(f"key-{number}") for number in range(10000))
    assert 0.55 < counts["large"] / 10000 < 0.8
    assert counts["small"] + counts["large"] == 10000
    for number in range(100):
        key = str(number)
        selected = ring.get_nodes(key, count=2)
        assert len(selected) == 2 and set(selected) == {"small", "large"}
        assert selected[0] == ring.get_node(key)
    with pytest.raises(HashRingError) as caught:
        ring.get_nodes("key", count=3)
    assert caught.value.code == "INSUFFICIENT_NODES"


def test_actual_subprocess_hash_seed_independence():
    root = Path(__file__).resolve().parents[2]
    code = '''
import json
from whisper_lang.stdlib.hash_ring import HashRing
ring = HashRing(["a", "b", "c"])
print(json.dumps([ring.get_node(str(number)) for number in range(200)]))
'''
    results = []
    for seed in ("17", "999"):
        environment = dict(os.environ, PYTHONHASHSEED=seed)
        completed = subprocess.run([sys.executable, "-c", code], cwd=root, env=environment,
                                   capture_output=True, text=True, timeout=10)
        assert completed.returncode == 0, completed.stderr
        results.append(json.loads(completed.stdout))
    assert results[0] == results[1] and set(results[0]) == {"a", "b", "c"}


def test_capacity_and_invalid_inputs_do_not_mutate_topology():
    ring = HashRing(["a"], replicas=4, max_points=8)
    snapshot = ring.snapshot()
    assert ring.add("a") is False
    for operation, code in (
        (lambda: ring.add("a", weight=2), "NODE_EXISTS"),
        (lambda: ring.add("b", weight=2), "CAPACITY"),
        (lambda: ring.add(""), "INVALID_NODE"),
        (lambda: ring.add("b", weight=True), "INVALID_INPUT"),
        (lambda: ring.get_node(123), "INVALID_KEY"),
        (lambda: ring.get_nodes("x", count=0), "INVALID_INPUT"),
        (lambda: ring.remove("missing"), "UNKNOWN_NODE"),
    ):
        with pytest.raises(HashRingError) as caught:
            operation()
        assert caught.value.code == code
        assert ring.snapshot() == snapshot
    ring.add("b")
    ring.remove("a")
    assert all(ring.get_node(str(number)) == "b" for number in range(50))
    ring.remove("b")
    with pytest.raises(HashRingError) as caught:
        ring.get_node("empty")
    assert caught.value.code == "EMPTY_RING"
    with pytest.raises(HashRingError):
        HashRing("one")
    with pytest.raises(HashRingError):
        HashRing.from_snapshot({"nodes": []})


def test_threaded_reads_and_topology_updates_are_consistent():
    ring = HashRing(["permanent-a", "permanent-b"])

    def read():
        return [ring.get_nodes(str(number), count=2) for number in range(250)]

    def update():
        for _ in range(20):
            ring.add("changing")
            ring.remove("changing")

    with ThreadPoolExecutor(max_workers=4) as executor:
        readers = [executor.submit(read) for _ in range(3)]
        writer = executor.submit(update)
        writer.result()
        for reader in readers:
            for selected in reader.result():
                assert len(selected) == len(set(selected)) == 2
                assert set(selected) <= {"permanent-a", "permanent-b", "changing"}
    assert ring.nodes() == ["permanent-a", "permanent-b"]


def test_real_whisper_vm_routes_keys_via_public_module():
    from whisper_lang.frontend.parser import parse_program
    from whisper_lang.vm.interpreter import WhisperInterpreter

    source = '''
fn main(rings):
    let ring = rings.create(["a", "b", "c"])
    return ring.get_node("task-42")
'''
    interpreter = WhisperInterpreter(parse_program(source))
    assert interpreter.call("main", [hash_ring]) == HashRing(["a", "b", "c"]).get_node("task-42")


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_460_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
