"""WHISP-668 acceptance: host-scoped network sandbox.

Run: python -m pytest tests/v10/test_whisp_668_net_sandbox.py -q
"""
from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.net_sandbox import (  # noqa: E402
    PASS_TOKEN, Decision, NetworkDenied, NetworkPolicy, SandboxedNetwork,
    is_public_address, parse_target,
)

MODULE = ROOT / "whisper_lang" / "runtime" / "net_sandbox.py"

PUBLIC = "93.184.216.34"
PRIVATE = "10.0.0.5"
METADATA = "169.254.169.254"


def resolver_for(ip: str):
    def _resolve(host, port):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 443))]
    return _resolve


def policy(*allow: str, deny: tuple[str, ...] = (), ip: str = PUBLIC,
           private: bool = False) -> NetworkPolicy:
    return NetworkPolicy(allow=tuple(allow), deny=deny, allow_private=private,
                         resolver=resolver_for(ip))


# --- target parsing -----------------------------------------------------------

@pytest.mark.parametrize("text,host,port", [
    ("example.com", "example.com", None),
    ("example.com:443", "example.com", 443),
    ("127.0.0.1:11435", "127.0.0.1", 11435),
    ("[::1]:8080", "::1", 8080),
    ("[::1]", "::1", None),
    ("::1", "::1", None),
    ("localhost", "127.0.0.1", None),
    ("localhost.", "127.0.0.1", None),
    ("LOCALHOST:80", "127.0.0.1", 80),
    ("*.example.com", "*.example.com", None),
    ("*.example.com:443", "*.example.com", 443),
    ("example.com:*", "example.com", None),
    ("*", "*", None),
])
def test_parse_target(text, host, port):
    target = parse_target(text)
    assert (target.host, target.port) == (host, port)


@pytest.mark.parametrize("text", ["", "example.com:notaport", "example.com:0",
                                  "example.com:70000", "[::1"])
def test_parse_target_rejects_garbage(text):
    with pytest.raises(ValueError):
        parse_target(text)


def test_target_str_roundtrip_ipv6():
    assert str(parse_target("[::1]:8080")) == "[::1]:8080"


# --- address classification ---------------------------------------------------

@pytest.mark.parametrize("ip,public", [
    (PUBLIC, True),
    ("8.8.8.8", True),
    ("127.0.0.1", False),
    (PRIVATE, False),
    ("192.168.1.10", False),
    ("172.16.0.1", False),
    ("169.254.1.1", False),
    ("0.0.0.0", False),
    ("::1", False),
    ("fc00::1", False),
])
def test_address_classification(ip, public):
    assert is_public_address(ip) is public


# --- flag parsing -------------------------------------------------------------

def test_from_flags_parses_allow_list():
    p = NetworkPolicy.from_flags(["--allow-net=127.0.0.1:11435,api.example.com"])
    assert p.allow == ("127.0.0.1:11435", "api.example.com")
    assert p.allow_anything is False


def test_from_flags_blanket_allow():
    p = NetworkPolicy.from_flags(["--allow-net"])
    assert p.allow_anything is True


def test_from_flags_merges_duplicates():
    p = NetworkPolicy.from_flags(["--allow-net=api.example.com",
                                  "--allow-net=api.example.com,other.example.com"])
    assert p.allow == ("api.example.com", "other.example.com")


def test_from_flags_deny():
    p = NetworkPolicy.from_flags(["--allow-net", "--deny-net=telemetry.example.com"])
    assert p.deny == ("telemetry.example.com",)


def test_from_flags_blanket_deny():
    assert NetworkPolicy.from_flags(["--deny-net"]).deny == ("*",)


def test_from_flags_private_and_metadata():
    p = NetworkPolicy.from_flags(["--allow-net=localhost:11435",
                                  "--allow-private", "--allow-metadata"])
    assert p.allow_private and p.allow_metadata


@pytest.mark.parametrize("flag", ["--allow-net=", "--deny-net=", "--allow-nett=x",
                                 "--allow-fs=/tmp"])
def test_from_flags_rejects_bad_flags(flag):
    with pytest.raises(ValueError):
        NetworkPolicy.from_flags([flag])


def test_flags_roundtrip():
    flags = ["--allow-net=api.example.com:443,127.0.0.1:11435",
             "--deny-net=bad.example.com", "--allow-private"]
    assert NetworkPolicy.from_flags(flags).to_flags() == flags


def test_flags_roundtrip_blanket():
    assert NetworkPolicy.from_flags(["--allow-net"]).to_flags() == ["--allow-net"]


def test_policy_validates_targets_eagerly():
    with pytest.raises(ValueError):
        NetworkPolicy(allow=("bad:port",))


# --- grant checks -------------------------------------------------------------

def test_deny_all_by_default():
    p = NetworkPolicy(resolver=resolver_for(PUBLIC))
    assert not p.is_allowed("api.example.com", 443)
    with pytest.raises(NetworkDenied) as exc:
        p.check("api.example.com", 443)
    assert "not granted" in exc.value.reason


def test_exact_host_port_granted():
    p = policy("127.0.0.1:11435", ip="127.0.0.1", private=True)
    decision = p.check("127.0.0.1", 11435)
    assert decision.allowed
    assert decision.port == 11435


def test_port_scoped_grant_refuses_other_port():
    p = policy("127.0.0.1:11435", ip="127.0.0.1", private=True)
    with pytest.raises(NetworkDenied):
        p.check("127.0.0.1", 11436)


def test_host_grant_allows_any_port():
    p = policy("api.example.com")
    assert p.is_allowed("api.example.com", 80)
    assert p.is_allowed("api.example.com", 8443)


def test_wildcard_subdomain_granted():
    p = policy("*.example.com")
    assert p.is_allowed("api.example.com", 443)
    assert p.is_allowed("deep.api.example.com", 443)


def test_wildcard_does_not_match_apex():
    p = policy("*.example.com")
    assert not p.is_allowed("example.com", 443)


def test_wildcard_suffix_trap_is_not_matched():
    p = policy("*.example.com")
    assert not p.is_allowed("evil-example.com", 443)


def test_deny_list_beats_allow_list():
    p = policy("api.example.com", deny=("api.example.com",))
    assert not p.is_allowed("api.example.com", 443)


def test_blanket_deny_beats_blanket_allow():
    p = NetworkPolicy(allow_anything=True, deny=("*",), resolver=resolver_for(PUBLIC))
    assert not p.is_allowed("api.example.com", 443)


def test_blanket_allow_permits_public_hosts():
    p = NetworkPolicy(allow_anything=True, resolver=resolver_for(PUBLIC))
    assert p.is_allowed("anything.example.com", 443)


def test_localhost_spellings_match_grant():
    p = policy("localhost:11435", ip="127.0.0.1", private=True)
    assert p.is_allowed("127.0.0.1", 11435)
    assert p.is_allowed("LOCALHOST", 11435)


def test_host_port_string_in_check():
    p = policy("127.0.0.1:11435", ip="127.0.0.1", private=True)
    assert p.check("127.0.0.1:11435").port == 11435


def test_conflicting_ports_rejected():
    p = policy("127.0.0.1:11435", ip="127.0.0.1", private=True)
    with pytest.raises(ValueError):
        p.check("127.0.0.1:11435", 9090)


# --- SSRF / rebinding ---------------------------------------------------------

def test_private_address_blocked_by_ssrf_guard():
    p = policy("internal.example.com", ip=PRIVATE)
    with pytest.raises(NetworkDenied) as exc:
        p.check("internal.example.com", 443)
    assert "SSRF" in exc.value.reason


def test_private_address_allowed_with_flag():
    p = policy("internal.example.com", ip=PRIVATE, private=True)
    assert p.is_allowed("internal.example.com", 443)


def test_literal_private_ip_grant_allowed():
    p = NetworkPolicy(allow=("10.0.0.5:8080",))
    assert p.is_allowed("10.0.0.5", 8080)


def test_metadata_address_blocked_even_when_private_allowed():
    p = policy("metadata.example.com", ip=METADATA, private=True)
    with pytest.raises(NetworkDenied) as exc:
        p.check("metadata.example.com", 80)
    assert "metadata" in exc.value.reason


def test_metadata_address_allowed_only_with_flag():
    p = NetworkPolicy(allow=("metadata.example.com",), allow_private=True,
                      allow_metadata=True, resolver=resolver_for(METADATA))
    assert p.is_allowed("metadata.example.com", 80)


def test_rebinding_host_refused_when_any_address_is_private():
    def rebind(host, port):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC, port or 443)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port or 443))]
    p = NetworkPolicy(allow=("api.example.com",), resolver=rebind)
    with pytest.raises(NetworkDenied) as exc:
        p.check("api.example.com", 443)
    assert "non-public" in exc.value.reason


def test_all_public_resolutions_accepted():
    def multi(host, port):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 443))
                for ip in ("93.184.216.34", "1.1.1.1")]
    p = NetworkPolicy(allow=("api.example.com",), resolver=multi)
    decision = p.check("api.example.com", 443)
    assert decision.addresses == ("93.184.216.34", "1.1.1.1")


def test_resolution_failure_denied():
    def boom(host, port):
        raise socket.gaierror("no such host")
    p = NetworkPolicy(allow=("nope.example.com",), resolver=boom)
    with pytest.raises(NetworkDenied) as exc:
        p.check("nope.example.com", 443)
    assert "resolve" in exc.value.reason


def test_resolve_false_skips_dns():
    p = NetworkPolicy(allow=("api.example.com",), resolver=lambda h, p: [])
    assert p.check("api.example.com", 443, resolve=False).allowed


# --- audit --------------------------------------------------------------------

def test_audit_records_allowed_and_denied():
    p = policy("api.example.com")
    p.check("api.example.com", 443)
    with pytest.raises(NetworkDenied):
        p.check("other.example.com", 443)
    log = p.audit_log()
    assert len(log) == 2
    assert [d.allowed for d in log] == [True, False]
    assert len(p.denied_attempts()) == 1


def test_audit_returns_a_copy():
    p = policy("api.example.com")
    p.check("api.example.com", 443)
    p.audit_log().clear()
    assert len(p.audit_log()) == 1


def test_decision_str_is_readable():
    decision = Decision("api.example.com", 443, True, "granted")
    assert "allow" in str(decision) and "api.example.com" in str(decision)


# --- real sockets -------------------------------------------------------------

@pytest.fixture()
def loopback_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    yield server, server.getsockname()[1]
    server.close()


def test_connect_to_granted_loopback(loopback_server):
    server, port = loopback_server
    net = SandboxedNetwork(NetworkPolicy.from_flags([f"--allow-net=127.0.0.1:{port}"]))
    client = net.connect("127.0.0.1", port, timeout=3)
    try:
        client.sendall(b"ping")
        conn, _ = server.accept()
        try:
            assert conn.recv(16) == b"ping"
        finally:
            conn.close()
    finally:
        client.close()


def test_connect_to_refused_port(loopback_server):
    _server, port = loopback_server
    net = SandboxedNetwork(NetworkPolicy.from_flags([f"--allow-net=127.0.0.1:{port}"]))
    with pytest.raises(NetworkDenied):
        net.connect("127.0.0.1", port + 1, timeout=1)


def test_connect_without_grant_refused():
    net = SandboxedNetwork(NetworkPolicy())
    with pytest.raises(NetworkDenied):
        net.connect("127.0.0.1", 9, timeout=1)
    assert net.policy.denied_attempts()


def test_connect_pins_validated_address(loopback_server):
    _server, port = loopback_server
    calls = []

    def resolver(host, p):
        calls.append((host, p))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p or 443))]

    policy = NetworkPolicy(allow=("rebind.example.com",), resolver=resolver,
                           allow_private=True)
    net = SandboxedNetwork(policy)
    net.connect("rebind.example.com", port, timeout=2).close()
    assert calls == [("rebind.example.com", port)]
    assert policy.audit_log()[0].addresses == ("127.0.0.1",)


# --- URL checks ---------------------------------------------------------------

def test_url_check_accepts_public_https():
    net = SandboxedNetwork(policy("api.example.com"))
    assert net.check_url("https://api.example.com/v1/health").port == 443


def test_url_check_uses_http_default_port():
    net = SandboxedNetwork(policy("api.example.com"))
    assert net.check_url("http://api.example.com/").port == 80


def test_url_check_respects_explicit_port():
    net = SandboxedNetwork(policy("127.0.0.1:11435", ip="127.0.0.1", private=True))
    assert net.check_url("http://127.0.0.1:11435/health").allowed


def test_url_check_refuses_credentials():
    net = SandboxedNetwork(policy("api.example.com"))
    with pytest.raises(NetworkDenied) as exc:
        net.check_url("https://user:pass@api.example.com/")
    assert "credentials" in exc.value.reason


def test_url_check_refuses_non_http_scheme():
    net = SandboxedNetwork(policy("api.example.com"))
    with pytest.raises(NetworkDenied):
        net.check_url("file:///etc/passwd")
    with pytest.raises(NetworkDenied):
        net.check_url("ftp://api.example.com/x")


def test_url_check_refuses_ungranted_host():
    net = SandboxedNetwork(policy("api.example.com"))
    with pytest.raises(NetworkDenied):
        net.check_url("https://evil.example.net/")


def test_url_check_refuses_missing_host():
    net = SandboxedNetwork(policy("api.example.com"))
    with pytest.raises(NetworkDenied):
        net.check_url("http:///path")


# --- CLI ----------------------------------------------------------------------

def test_pass_token():
    assert PASS_TOKEN == "WHISP-668 PASS"


def test_cli_self_check_passes():
    proc = subprocess.run([sys.executable, str(MODULE)], capture_output=True,
                          text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "FAIL" not in proc.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
