"""Tests for the MCP initialize handshake (APEX2-034)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import handshake as hs  # noqa: E402


def _ok(**overrides):
    result = {
        "protocolVersion": "2025-06-18",
        "capabilities": {"tools": {"listChanged": True}, "resources": {"subscribe": False}},
        "serverInfo": {"name": "uefn-vibeue", "version": "1.2.3"},
        "instructions": "Use with care.",
    }
    result.update(overrides)
    return {"jsonrpc": "2.0", "id": 1, "result": result}


def test_request_has_jsonrpc_and_method():
    req = hs.build_initialize_request(1)
    assert req["jsonrpc"] == "2.0"
    assert req["method"] == "initialize"
    assert req["id"] == 1


def test_request_offers_latest_protocol_by_default():
    req = hs.build_initialize_request(7)
    assert req["params"]["protocolVersion"] == hs.LATEST_PROTOCOL_VERSION


def test_request_carries_client_info():
    req = hs.build_initialize_request("abc")
    assert req["params"]["clientInfo"] == hs.CLIENT_INFO
    assert req["id"] == "abc"


def test_request_rejects_unknown_protocol_version():
    with pytest.raises(hs.HandshakeError):
        hs.build_initialize_request(1, protocol_version="1999-01-01")


def test_request_only_sends_known_client_features():
    req = hs.build_initialize_request(
        1, client_capabilities={"roots": {"listChanged": True}, "bogus": {"x": 1}}
    )
    caps = req["params"]["capabilities"]
    assert caps == {"roots": {"listChanged": True}}


def test_request_drops_null_client_feature():
    req = hs.build_initialize_request(1, client_capabilities={"sampling": None})
    assert req["params"]["capabilities"] == {}


def test_initialized_notification_has_no_id():
    note = hs.build_initialized_notification()
    assert note == {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert "id" not in note


def test_negotiate_protocol_accepts_each_supported_version():
    for version in hs.SUPPORTED_PROTOCOL_VERSIONS:
        assert hs.negotiate_protocol(version) == version


def test_negotiate_protocol_rejects_unknown_version():
    with pytest.raises(hs.HandshakeError):
        hs.negotiate_protocol("2030-01-01")


def test_negotiate_protocol_rejects_non_string():
    with pytest.raises(hs.HandshakeError):
        hs.negotiate_protocol(None)


def test_capabilities_keep_only_server_listed_features():
    agreed = hs.negotiate_capabilities(None, {"tools": {}, "exotic": {"a": True}})
    assert "tools" in agreed
    assert "exotic" not in agreed


def test_capabilities_drop_false_sub_flags():
    agreed = hs.negotiate_capabilities(
        None, {"resources": {"subscribe": False, "listChanged": True}}
    )
    assert agreed["resources"] == {"listChanged": True}


def test_capabilities_ignore_non_boolean_flags():
    agreed = hs.negotiate_capabilities(None, {"tools": {"listChanged": "yes"}})
    assert agreed["tools"] == {}


def test_capabilities_echo_declared_client_feature():
    agreed = hs.negotiate_capabilities({"sampling": {}}, {"tools": {}})
    assert "client:sampling" in agreed


def test_capabilities_do_not_echo_undeclared_client_feature():
    agreed = hs.negotiate_capabilities({}, {"tools": {}})
    assert not any(key.startswith("client:") for key in agreed)


def test_capabilities_handle_missing_server_block():
    assert hs.negotiate_capabilities({}, None) == {}


def test_parse_success_builds_session():
    res = hs.parse_initialize_result(_ok(), 1)
    assert res.protocol_version == "2025-06-18"
    assert res.server_name == "uefn-vibeue"
    assert res.server_version == "1.2.3"
    assert res.instructions == "Use with care."
    assert res.supports("tools")
    assert not res.supports("prompts")


def test_parse_result_flags_are_true_only():
    res = hs.parse_initialize_result(_ok(), 1)
    assert res.capabilities["tools"] == {"listChanged": True}
    assert res.capabilities["resources"] == {}


def test_parse_accepts_older_supported_revision():
    res = hs.parse_initialize_result(_ok(protocolVersion="2024-11-05"), 1)
    assert res.protocol_version == "2024-11-05"


def test_parse_rejects_wrong_jsonrpc_version():
    bad = _ok()
    bad["jsonrpc"] = "1.0"
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(bad, 1)


def test_parse_rejects_mismatched_id():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(_ok(), 99)


def test_parse_surfaces_server_error_with_code():
    err = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "bad params"}}
    with pytest.raises(hs.HandshakeError) as info:
        hs.parse_initialize_result(err, 1)
    assert info.value.code == -32602
    assert "bad params" in str(info.value)


def test_parse_rejects_unsupported_negotiated_version():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(_ok(protocolVersion="2030-01-01"), 1)


def test_parse_rejects_missing_result():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result({"jsonrpc": "2.0", "id": 1}, 1)


def test_parse_rejects_missing_server_name():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(_ok(serverInfo={"version": "1"}), 1)


def test_parse_rejects_empty_server_name():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(_ok(serverInfo={"name": "", "version": "1"}), 1)


def test_parse_rejects_non_string_server_version():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(_ok(serverInfo={"name": "x", "version": 2}), 1)


def test_parse_rejects_non_object_capabilities():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(_ok(capabilities=["tools"]), 1)


def test_parse_rejects_non_string_instructions():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(_ok(instructions=42), 1)


def test_parse_allows_missing_instructions_and_capabilities():
    res = hs.parse_initialize_result(
        {"jsonrpc": "2.0", "id": 1, "result": {
            "protocolVersion": "2025-03-26",
            "serverInfo": {"name": "bare"},
        }},
        1,
    )
    assert res.instructions is None
    assert res.capabilities == {}


def test_parse_rejects_non_mapping_response():
    with pytest.raises(hs.HandshakeError):
        hs.parse_initialize_result(["not", "a", "dict"], 1)


def test_full_round_trip_request_to_session():
    req = hs.build_initialize_request(5, client_capabilities={"roots": {"listChanged": True}})
    reply = {
        "jsonrpc": "2.0",
        "id": req["id"],
        "result": {
            "protocolVersion": req["params"]["protocolVersion"],
            "capabilities": {"tools": {}, "prompts": {"listChanged": True}},
            "serverInfo": {"name": "blender-mcp", "version": "0.9"},
        },
    }
    session = hs.parse_initialize_result(reply, req["id"], req["params"]["capabilities"])
    assert session.supports("prompts")
    assert session.server_name == "blender-mcp"
    assert hs.build_initialized_notification()["method"] == "notifications/initialized"


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-034-R2 PASS")
    raise SystemExit(code)
