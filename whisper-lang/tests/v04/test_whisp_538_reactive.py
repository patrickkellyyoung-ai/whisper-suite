"""WHISP-538 acceptance: ui.state reactive store.

Run: python tests/v04/test_whisp_538_reactive.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import h  # noqa: E402
from whisper_lang.ui.reactive import (  # noqa: E402
    batch, computed, effect, mount, state,
)


def test_basic_get_set_subscribe():
    count = state(0)
    seen = []
    count.subscribe(seen.append)
    assert count.get() == 0 and count.value == 0
    count.set(1)
    count.set(1)            # unchanged -> no notification
    count.set(2, force=True)
    assert seen == [1, 2], seen
    count.update(lambda v: v + 10)
    assert count.get() == 12 and seen == [1, 2, 12]


def test_unsubscribe():
    s = state("a")
    seen = []
    unsub = s.subscribe(seen.append)
    s.set("b")
    unsub()
    s.set("c")
    assert seen == ["b"]


def test_selector_slice_notifications():
    user = state({"name": "Ada", "age": 30})
    ages = []
    user.subscribe(ages.append, selector=lambda u: u["age"])
    user.set({"name": "Ada Lovelace", "age": 30})   # slice unchanged
    assert ages == []
    user.set({"name": "Ada Lovelace", "age": 31})
    assert ages == [31]


def test_computed_chain_and_change_only():
    a = state(2)
    b = state(3)
    total = computed(lambda: a.get() + b.get())
    doubled = computed(lambda: total.get() * 2)
    fired = []
    doubled.subscribe(fired.append)
    assert total.get() == 5 and doubled.get() == 10
    a.set(4)
    assert total.get() == 7 and doubled.get() == 14
    assert fired == [14]
    b.set(3)  # unchanged source: no cascade
    assert fired == [14]


def test_computed_conditional_dependencies():
    flag = state(True)
    x = state(1)
    y = state(100)
    picked = computed(lambda: x.get() if flag.get() else y.get())
    assert picked.get() == 1
    y.set(200)              # y not currently a dependency
    assert picked.get() == 1
    flag.set(False)         # now depends on y
    assert picked.get() == 200
    x.set(5)                # x no longer a dependency
    assert picked.get() == 200
    y.set(300)
    assert picked.get() == 300


def test_effect_reruns_and_disposes():
    s = state(0)
    seen = []
    eff = effect(lambda: seen.append(s.get()))
    s.set(1)
    s.set(1)
    s.set(2)
    assert seen == [0, 1, 2], seen
    eff.dispose()
    s.set(3)
    assert seen == [0, 1, 2]


def test_batch_coalesces_notifications():
    a = state(0)
    b = state(0)
    calls = []
    a.subscribe(lambda v: calls.append(("a", v)))
    b.subscribe(lambda v: calls.append(("b", v)))
    total = computed(lambda: a.get() + b.get())
    with batch():
        a.set(1)
        a.set(2)
        b.set(10)
        assert calls == []          # deferred
        assert total.get() == 12    # pull-based read sees fresh value
    assert calls == [("a", 2), ("b", 10)], calls
    assert total.get() == 12
    # nested batches flush only at outermost exit
    calls.clear()
    with batch():
        with batch():
            a.set(5)
        assert calls == []
    assert calls == [("a", 5)]


def test_mount_auto_rerenders():
    count = state(0)
    label = state("count")

    def render():
        return h("div", {"className": "counter"},
                 h("span", None, f"{label.get()}: {count.get()}"))

    app = mount(render)
    assert app.html() == '<div class="counter"><span>count: 0</span></div>'
    count.set(5)
    assert app.html() == '<div class="counter"><span>count: 5</span></div>'
    label.set("total")
    assert "total: 5" in app.html()
    assert app.patches_log, "expected recorded patches"
    app.dispose()
    count.set(99)
    assert "total: 5" in app.html()  # disposed: no further renders


def test_mount_computed_in_tree():
    first = state("Ada")
    last = state("Lovelace")
    full = computed(lambda: f"{first.get()} {last.get()}")
    app = mount(lambda: h("p", None, full.get()))
    assert app.html() == "<p>Ada Lovelace</p>"
    last.set("Hopper")
    assert app.html() == "<p>Ada Hopper</p>"
    app.dispose()


def test_state_value_property_and_equality_gate():
    s = state([1, 2])
    seen = []
    s.subscribe(seen.append)
    s.value = [1, 2]        # equal -> no fire
    assert seen == []
    s.value = [1, 2, 3]
    assert seen == [[1, 2, 3]]


def test_computed_dispose_detaches():
    s = state(1)
    evals = []
    c = computed(lambda: evals.append(s.get()) or s.get() * 10)
    assert evals == [1] and c.get() == 10
    c.dispose()
    s.set(2)
    assert evals == [1]  # disposed computed no longer re-evaluates


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-538 PASS: ui.state ({len(tests)} tests) - computed/effect/batch/mount")
    print("WHISP538_REACTIVE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
