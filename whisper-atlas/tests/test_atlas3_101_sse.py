"""ATLAS3-101-R2 tests: SSE chat streaming (real assertions)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.text.sse_chat_stream import collect_content, stream_chat_completion  # noqa: E402

PASS_TOKEN = "SSE CHAT STREAM PASS"


def run(tokens, **kw):
    return list(stream_chat_completion("atlas-test", tokens, completion_id="chatcmpl-t", created=1, **kw))


def test_wire_format_and_done_sentinel():
    events = run(["Hel", "lo"])
    assert all(e.startswith("data: ") and e.endswith("\n\n") for e in events)
    assert events[-1] == "data: [DONE]\n\n"
    first = json.loads(events[0][6:])
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}


def test_content_reassembles_and_finishes_stop():
    text, finish = collect_content(run(["Hel", "lo", " world"]))
    assert text == "Hello world"
    assert finish == "stop"


def test_stop_sequence_is_not_emitted_and_stops_generation():
    toks = ["The answer", " is 4", "\n\nUser:", " should not appear"]
    text, finish = collect_content(run(toks, stop=["\n\nUser:"]))
    assert text == "The answer is 4"
    assert finish == "stop"
    assert "should not" not in text


def test_stop_split_across_tokens_is_held_back():
    toks = ["abc<", "/", "end", ">xyz"]
    text, finish = collect_content(run(toks, stop=["</end>"]))
    assert text == "abc"
    assert finish == "stop"


def test_partial_prefix_that_is_not_a_stop_is_released():
    toks = ["x<", "/", "y", " done"]
    text, finish = collect_content(run(toks, stop=["</end>"]))
    assert text == "x</y done"
    assert finish == "stop"


def test_earliest_of_multiple_stops_wins():
    text, _ = collect_content(run(["one two three"], stop=["three", "two"]))
    assert text == "one "


def test_max_tokens_sets_length_and_caps_output():
    text, finish = collect_content(run(["a", "b", "c", "d"], max_tokens=2))
    assert text == "ab"
    assert finish == "length"


def test_max_tokens_zero_rejected():
    try:
        run(["a"], max_tokens=0)
    except ValueError:
        pass
    else:
        raise AssertionError("max_tokens=0 must raise ValueError")


def test_empty_tokens_are_skipped():
    text, finish = collect_content(run(["", "hi", "", "!"]))
    assert text == "hi!"
    assert finish == "stop"


def test_usage_chunk_counts_generated_tokens():
    events = run(["a", "b", "c"], include_usage=True, prompt_tokens=7)
    usage = json.loads(events[-2][6:])
    assert usage["choices"] == []
    assert usage["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def test_unicode_is_preserved_not_escaped():
    events = run(["héllo ", "世界"])
    assert "世界" in "".join(events)
    text, _ = collect_content(events)
    assert text == "héllo 世界"


def test_collect_rejects_non_sse_lines():
    try:
        collect_content(["not an event"])
    except ValueError:
        pass
    else:
        raise AssertionError("non-SSE line must raise ValueError")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERR  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    if failed:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
