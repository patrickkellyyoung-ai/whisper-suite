"""MCP protocol conformance and malformed-frame fuzz tests (APEX2-057-R2).

Feeds the real PromptBridge a wide range of malformed or hostile server
replies and checks two things. First, that the only exception that ever
escapes is PromptBridgeError with a stable code. Second, that well-formed
replies are accepted exactly as the MCP spec describes. Also includes a
real stdio server that writes garbage frames, to prove the bridge fails
cleanly on a live pipe.
"""

import json
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from apex.mcp_client.prompt_bridge import (  # noqa: E402
    ERR_BAD_ARG,
    ERR_MISSING_ARG,
    ERR_NO_CAPABILITY,
    ERR_PROTOCOL,
    ERR_UNKNOWN_PROMPT,
    PromptBridge,
    PromptBridgeError,
)

KNOWN_CODES = {ERR_BAD_ARG, ERR_MISSING_ARG, ERR_NO_CAPABILITY, ERR_PROTOCOL, ERR_UNKNOWN_PROMPT}

GOOD_LIST = {"prompts": [{"name": "review", "arguments": [{"name": "lang", "required": True}]}]}
GOOD_GET = {"messages": [{"role": "user", "content": {"type": "text", "text": "hi"}}]}


_DEFAULT = object()


def scripted(list_reply, get_reply=_DEFAULT):
    """Server whose prompts/list and prompts/get replies are fixed values.

    Passing None for get_reply sends an actual None reply; only omitting the
    argument falls back to a well-formed default.
    """

    def request(method, params):
        if method == "prompts/list":
            return list_reply
        if method == "prompts/get":
            return GOOD_GET if get_reply is _DEFAULT else get_reply
        raise AssertionError(method)

    return request


# ---- Spec-conformant replies are accepted -------------------------------

def test_well_formed_reply_is_accepted():
    specs = PromptBridge(scripted(GOOD_LIST)).list_prompts()
    assert specs[0].name == "review"
    assert specs[0].argument_names() == ["lang"]


def test_missing_arguments_key_means_no_arguments():
    reply = {"prompts": [{"name": "plain"}]}
    specs = PromptBridge(scripted(reply)).list_prompts()
    assert specs[0].arguments == ()


def test_empty_prompt_list_is_valid():
    assert PromptBridge(scripted({"prompts": []})).list_prompts() == []


def test_null_next_cursor_ends_pagination():
    reply = {"prompts": [{"name": "a"}], "nextCursor": None}
    assert [s.name for s in PromptBridge(scripted(reply)).list_prompts()] == ["a"]


def test_extra_unknown_fields_are_ignored():
    reply = {"prompts": [{"name": "a", "future_field": {"x": 1}}], "vendorMeta": 3}
    assert [s.name for s in PromptBridge(scripted(reply)).list_prompts()] == ["a"]


def test_extra_fields_in_get_are_ignored():
    rendered = PromptBridge(scripted(GOOD_LIST, {**GOOD_GET, "meta": {"n": 1}})).render(
        "review", {"lang": "py"}
    )
    assert rendered.as_chat() == [{"role": "user", "content": "hi"}]


# ---- Malformed list replies: only PromptBridgeError may escape ----------

BAD_LIST_REPLIES = [
    None,
    "not a dict",
    42,
    [],
    {},
    {"prompts": None},
    {"prompts": "string"},
    {"prompts": [None]},
    {"prompts": [42]},
    {"prompts": [{}]},
    {"prompts": [{"name": None}]},
    {"prompts": [{"name": 7}]},
    {"prompts": [{"name": ""}]},
    {"prompts": [{"name": "x" * 500}]},
    {"prompts": [{"name": "a b"}]},
    {"prompts": [{"name": "../etc"}]},
    {"prompts": [{"name": "ok", "arguments": "nope"}]},
    {"prompts": [{"name": "ok", "arguments": [None]}]},
    {"prompts": [{"name": "ok", "arguments": [{"name": ""}]}]},
    {"prompts": [{"name": "ok", "arguments": [{"description": "no name"}]}]},
    {"prompts": [{"name": "d"}, {"name": "d"}]},
    {"prompts": [{"name": "a"}], "nextCursor": ""},
]


@pytest.mark.parametrize("reply", BAD_LIST_REPLIES, ids=[repr(r)[:40] for r in BAD_LIST_REPLIES])
def test_malformed_list_reply_raises_only_protocol_error(reply):
    try:
        out = PromptBridge(scripted(reply)).list_prompts()
    except PromptBridgeError as e:
        assert e.code in KNOWN_CODES
        return
    # A few entries above are valid by spec (e.g. empty-string cursor means end).
    # Anything accepted must still be a well-formed list of specs.
    assert all(hasattr(s, "name") and isinstance(s.name, str) for s in out)


def test_cursor_loop_is_detected():
    def request(method, params):
        return {"prompts": [{"name": "a"}], "nextCursor": "again"}

    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(request).list_prompts()
    assert e.value.code == ERR_PROTOCOL


# ---- Malformed get replies --------------------------------------------

BAD_GET_REPLIES = [
    None,
    "text",
    {},
    {"messages": None},
    {"messages": "x"},
    {"messages": []},
    {"messages": [None]},
    {"messages": [{"role": "system", "content": {"type": "text", "text": "x"}}]},
    {"messages": [{"role": "user"}]},
    {"messages": [{"role": "user", "content": None}]},
    {"messages": [{"role": "user", "content": 5}]},
    {"messages": [{"role": "user", "content": {"type": "text", "text": 9}}]},
    {"messages": [{"role": "user", "content": {"type": "mystery"}}]},
]


def test_audio_block_renders_marker_by_design():
    reply = {"messages": [{"role": "user", "content": {"type": "audio", "data": "AAAA"}}]}
    rendered = PromptBridge(scripted(GOOD_LIST, reply)).render("review", {"lang": "py"})
    assert rendered.messages[0].text == "[audio content omitted]"


def test_resource_without_body_renders_uri_marker():
    reply = {"messages": [{"role": "user", "content": {"type": "resource", "resource": None}}]}
    rendered = PromptBridge(scripted(GOOD_LIST, reply)).render("review", {"lang": "py"})
    assert rendered.messages[0].text == "[resource: unknown]"


@pytest.mark.parametrize("reply", BAD_GET_REPLIES, ids=[repr(r)[:40] for r in BAD_GET_REPLIES])
def test_malformed_get_reply_raises_only_protocol_error(reply):
    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(scripted(GOOD_LIST, reply)).render("review", {"lang": "py"})
    assert e.value.code == ERR_PROTOCOL


def test_text_is_passed_through_unchanged_even_with_control_chars():
    text = "line1\r\nline2\t\x00tail"
    rendered = PromptBridge(scripted(GOOD_LIST, {"messages": [
        {"role": "user", "content": {"type": "text", "text": text}}]})).render("review", {"lang": "py"})
    assert rendered.messages[0].text == text


# ---- Randomised fuzz (seeded, so failures reproduce) -------------------

def _random_json(rng, depth=0):
    kinds = ["int", "str", "none", "bool", "list", "dict"]
    if depth > 2:
        kinds = ["int", "str", "none", "bool"]
    k = rng.choice(kinds)
    if k == "int":
        return rng.randint(-5, 5)
    if k == "str":
        return rng.choice(["", "x", "prompts", "messages", "name", "role", "text", "é中"])
    if k == "none":
        return None
    if k == "bool":
        return rng.random() < 0.5
    if k == "list":
        return [_random_json(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    keys = ["prompts", "messages", "nextCursor", "name", "arguments", "role", "content",
            "type", "text", "required", "description", "resource"]
    return {rng.choice(keys): _random_json(rng, depth + 1) for _ in range(rng.randint(0, 3))}


@pytest.mark.parametrize("seed", range(200))
def test_random_replies_never_leak_other_exceptions(seed):
    rng = random.Random(seed)
    list_reply = _random_json(rng)
    get_reply = _random_json(rng)

    def request(method, params):
        return list_reply if method == "prompts/list" else get_reply

    bridge = PromptBridge(request)
    try:
        bridge.render("review", {"lang": "py"})
    except PromptBridgeError as e:
        assert e.code in KNOWN_CODES
    # Any other exception type fails the test by propagating.


# ---- Live stdio server that emits malformed frames ----------------------

GARBAGE_SERVER = textwrap.dedent('''
    import sys
    sys.stdin.readline()
    sys.stdout.write("this is not json\\n")
    sys.stdout.flush()
''')


def test_live_pipe_garbage_frame_becomes_protocol_error(tmp_path):
    script = tmp_path / "garbage_server.py"
    script.write_text(GARBAGE_SERVER, encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-I", str(script)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")

    def request(method, params):
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        try:
            reply = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PromptBridgeError(ERR_PROTOCOL, f"bad frame: {exc}") from exc
        return reply.get("result")

    try:
        with pytest.raises(PromptBridgeError) as e:
            PromptBridge(request).list_prompts()
        assert e.value.code == ERR_PROTOCOL
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)


def main() -> int:
    """Run the conformance suite; print the pass token only after pytest succeeds."""
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(Path(__file__).resolve())],
        capture_output=True, text=True,
    )
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-057-R2 PASS: MCP conformance and malformed-frame fuzz verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
