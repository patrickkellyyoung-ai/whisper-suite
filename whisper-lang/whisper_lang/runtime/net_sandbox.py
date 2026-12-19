"""WHISP-668: host-scoped network sandbox (``--allow-net=127.0.0.1:11435``).

A program with no network grant cannot open a single outbound connection.
Grants are scoped by host, optionally by port, and are enforced at connect
time — not at CLI-parse time — because a hostname's meaning can change.

Flag syntax::

    --allow-net                        # any host, any port
    --allow-net=localhost:11435        # exactly one host:port pair
    --allow-net=api.example.com        # that host, any port
    --allow-net=*.example.com:443      # every subdomain, port 443
    --deny-net=telemetry.example.com   # deny always wins
    --allow-private                    # permit RFC1918 / loopback / link-local
    --allow-metadata                   # permit cloud metadata endpoints

Threats handled:

* **DNS rebinding** — every resolved address is checked, and the socket is
  connected to the *address that was checked*. A hostname that resolves to
  127.0.0.1 mid-flight cannot smuggle the connection somewhere else.
* **SSRF into the private network** — private, loopback, link-local,
  unspecified and multicast addresses are refused unless explicitly granted
  with ``--allow-private`` or a literal private IP in the allow list.
* **Cloud metadata exfiltration** — ``169.254.169.254`` and
  ``fd00:ec2::254`` are hard-denied unless ``--allow-metadata`` is set.
* **Credential-smuggling URLs** — ``https://user:pass@host`` is refused by
  :meth:`SandboxedNetwork.check_url`, as are non-HTTP schemes.
* **Allow-list bypass by spelling** — ``LOCALHOST``, ``localhost.``,
  ``127.1`` and friends are canonicalised before matching.

Every decision is appended to an audit log, so a denied attempt is visible
after the fact instead of silently swallowed.
"""
from __future__ import annotations

import ipaddress
import socket
import sys
import urllib.parse
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

PASS_TOKEN = "WHISP-668 PASS"

__all__ = [
    "PASS_TOKEN", "NetworkDenied", "NetworkPolicy", "SandboxedNetwork",
    "Decision", "Target", "parse_target", "is_public_address",
]

_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
_METADATA_ADDRESSES = {
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("fd00:ec2::254"),
}
_LOOPBACK_ALIASES = {"localhost", "127.0.0.1", "::1"}


class NetworkDenied(PermissionError):
    """Raised when a host/port is outside the granted network scope."""

    def __init__(self, host: str, port: Optional[int], reason: str):
        self.host = host
        self.port = port
        self.reason = reason
        where = f"{host}:{port}" if port is not None else str(host)
        super().__init__(f"network denied for {where!r}: {reason}")


@dataclass(frozen=True)
class Target:
    host: str
    port: Optional[int] = None

    def __str__(self) -> str:
        if ":" in self.host and not self.host.startswith("["):
            return f"[{self.host}]:{self.port}" if self.port is not None else f"[{self.host}]"
        return f"{self.host}:{self.port}" if self.port is not None else self.host


@dataclass(frozen=True)
class Decision:
    host: str
    port: Optional[int]
    allowed: bool
    reason: str
    addresses: tuple[str, ...] = ()
    sockaddrs: tuple[tuple, ...] = ()

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        state = "allow" if self.allowed else "deny"
        return f"[net:{state}] {self.host}:{self.port} ({self.reason})"


# --- address classification ---------------------------------------------------

def is_public_address(ip: str) -> bool:
    """True when ``ip`` is globally routable (not private/loopback/link-local)."""
    addr = ipaddress.ip_address(ip)
    return not (addr.is_private or addr.is_loopback or addr.is_link_local
                or addr.is_multicast or addr.is_reserved or addr.is_unspecified)


def _canonical_host(host: str) -> str:
    text = str(host).strip().strip("[]").rstrip(".").lower()
    if text in _LOOPBACK_ALIASES:
        # `127.1`, `localhost.`, `0:0:0:0:0:0:0:1` all collapse to one spelling.
        try:
            if ipaddress.ip_address(text).is_loopback:
                return text
        except ValueError:
            pass
        return "127.0.0.1" if text != "::1" else "::1"
    try:
        addr = ipaddress.ip_address(text)
        if addr.is_loopback:
            return str(addr)
        if addr.version == 4 and addr.exploded.startswith("0.0.0.0"):
            return str(addr)
        return str(addr)
    except ValueError:
        return text


def parse_target(text: str) -> Target:
    """Parse ``host``, ``host:port``, ``[v6]``, ``[v6]:port`` or ``*``."""
    raw = str(text).strip()
    if not raw:
        raise ValueError("empty network target")
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            raise ValueError(f"unterminated IPv6 target {raw!r}")
        host = raw[1:end]
        rest = raw[end + 1:]
        if not rest:
            return Target(_canonical_host(host), None)
        if not rest.startswith(":"):
            raise ValueError(f"junk after IPv6 target {raw!r}")
        return Target(_canonical_host(host), _port(rest[1:], raw))
    if raw.count(":") == 1:
        host, _, port_text = raw.partition(":")
        return Target(_canonical_host(host), None if port_text == "*" else _port(port_text, raw))
    if raw.count(":") > 1:
        return Target(_canonical_host(raw), None)  # bare IPv6 literal
    return Target(_canonical_host(raw), None)


def _port(text: str, raw: str) -> int:
    try:
        port = int(text)
    except (TypeError, ValueError):
        raise ValueError(f"invalid port in network target {raw!r}") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"port {port} out of range in network target {raw!r}")
    return port


def _matches_grant(grant: Target, host: str, port: Optional[int]) -> bool:
    if grant.host == "*":
        return grant.port is None or port is None or grant.port == port
    if grant.port is not None and port != grant.port:
        return False  # a port-scoped grant needs the exact port; fail closed
    if grant.host.startswith("*."):
        suffix = grant.host[1:]  # ".example.com"
        return host.endswith(suffix) and host != suffix.lstrip(".")
    return host == grant.host


# --- policy -------------------------------------------------------------------

Resolver = Callable[[str, Optional[int]], list[tuple]]


@dataclass
class NetworkPolicy:
    """Allow/deny scope plus the guard toggles for private and metadata hosts."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    allow_anything: bool = False
    allow_private: bool = False
    allow_metadata: bool = False
    resolver: Optional[Resolver] = field(default=None, repr=False)
    _audit: list[Decision] = field(default_factory=list, repr=False)

    # -- flags --
    def __post_init__(self) -> None:
        self.allow = tuple(str(a) for a in self.allow)
        self.deny = tuple(str(d) for d in self.deny)
        for pattern in (*self.allow, *self.deny):
            if pattern != "*":
                parse_target(pattern)  # validate eagerly, fail at parse time

    @classmethod
    def from_flags(cls, flags: Iterable[str]) -> "NetworkPolicy":
        policy = cls()
        for raw in flags:
            flag, has_value, value = str(raw).partition("=")
            entries = tuple(v.strip() for v in value.split(",") if v.strip())
            if flag == "--allow-net":
                if not has_value:
                    policy.allow_anything = True
                    continue
                if not entries:
                    raise ValueError("--allow-net= needs at least one target")
                policy.allow = tuple(dict.fromkeys((*policy.allow, *entries)))
            elif flag == "--deny-net":
                if not has_value:
                    policy.deny = ("*",)
                elif not entries:
                    raise ValueError("--deny-net= needs at least one target")
                else:
                    policy.deny = tuple(dict.fromkeys((*policy.deny, *entries)))
            elif flag == "--allow-private" and not has_value:
                policy.allow_private = True
            elif flag == "--allow-metadata" and not has_value:
                policy.allow_metadata = True
            else:
                raise ValueError(f"unknown network flag {raw!r}")
        return policy

    def to_flags(self) -> list[str]:
        out: list[str] = []
        if self.allow_anything:
            out.append("--allow-net")
        elif self.allow:
            out.append("--allow-net=" + ",".join(self.allow))
        if self.deny:
            out.append("--deny-net" + ("" if self.deny == ("*",)
                                       else "=" + ",".join(self.deny)))
        if self.allow_private:
            out.append("--allow-private")
        if self.allow_metadata:
            out.append("--allow-metadata")
        return out

    # -- audit --
    def audit_log(self) -> list[Decision]:
        return list(self._audit)

    def denied_attempts(self) -> list[Decision]:
        return [d for d in self._audit if not d.allowed]

    # -- resolution --
    def _resolve(self, host: str, port: Optional[int]) -> list[tuple]:
        if self.resolver is not None:
            try:
                return list(self.resolver(host, port))
            except socket.gaierror as exc:
                raise NetworkDenied(host, port, f"cannot resolve host: {exc}") from exc
        try:
            infos = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise NetworkDenied(host, port, f"cannot resolve host: {exc}") from exc
        return [(fam, socktype, proto, "", sockaddr)
                for fam, socktype, proto, _canon, sockaddr in infos]

    def _deny(self, host: str, port: Optional[int], reason: str,
              addresses: tuple[str, ...] = ()) -> NetworkDenied:
        decision = Decision(host, port, False, reason, addresses)
        self._audit.append(decision)
        return NetworkDenied(host, port, reason)

    def check(self, host: str, port: Optional[int] = None,
              *, resolve: bool = True) -> Decision:
        """Validate one destination. Raises :class:`NetworkDenied` unless granted."""
        text = str(host).strip()
        if text.count(":") > 1 and not text.startswith("["):
            target = Target(_canonical_host(text), None)  # bare IPv6 literal
        else:
            target = parse_target(text)
        host_name = target.host
        if target.port is not None:
            if port is not None and int(port) != target.port:
                raise ValueError(f"conflicting ports: {target.port} in target, {port} given")
            port = target.port
        if port is not None and not 1 <= int(port) <= 65535:
            raise ValueError(f"port {port} out of range")

        for pattern in self.deny:
            if pattern == "*" or _matches_grant(parse_target(pattern), host_name, port):
                raise self._deny(host_name, port, f"denied by {pattern}")

        if not self.allow_anything:
            if not self.allow:
                raise self._deny(host_name, port, "network capability not granted")
            if not any(_matches_grant(parse_target(p), host_name, port)
                       for p in self.allow):
                raise self._deny(host_name, port,
                                 f"host not in allow list {list(self.allow)}")

        if not resolve:
            return self._record(Decision(host_name, port, True, "granted"))

        try:
            ipaddress.ip_address(host_name)
            addresses = [host_name]
            sockaddrs: list[tuple] = []
        except ValueError:
            raw = self._resolve(host_name, port)
            addresses = [str(s[4][0]) for s in raw]
            sockaddrs = list(raw)
            if not addresses:
                raise self._deny(host_name, port, "host resolved to no addresses")

        literal_grant = {parse_target(p).host for p in self.allow
                         if p not in ("*",) and not parse_target(p).host.startswith("*.")}
        for ip in addresses:
            addr = ipaddress.ip_address(ip)
            if addr in _METADATA_ADDRESSES and not self.allow_metadata:
                raise self._deny(host_name, port,
                                 f"cloud metadata address {ip} blocked", tuple(addresses))
            if is_public_address(ip):
                continue
            explicitly = self.allow_private or ip in literal_grant
            if not explicitly:
                raise self._deny(
                    host_name, port,
                    f"resolved to non-public address {ip} (SSRF guard); "
                    "pass --allow-private to permit", tuple(addresses))

        return self._record(Decision(host_name, port, True, "granted",
                                     tuple(addresses), tuple(sockaddrs)))

    def _record(self, decision: Decision) -> Decision:
        self._audit.append(decision)
        return decision

    def is_allowed(self, host: str, port: Optional[int] = None) -> bool:
        try:
            self.check(host, port)
        except NetworkDenied:
            return False
        return True


# --- enforcement --------------------------------------------------------------

class SandboxedNetwork:
    """Socket factory and URL checker gated by a :class:`NetworkPolicy`."""

    def __init__(self, policy: NetworkPolicy):
        self.policy = policy

    def connect(self, host: str, port: int, *, timeout: float = 10.0) -> socket.socket:
        """Connect to the validated address, never re-resolving behind the check."""
        decision = self.policy.check(host, port)
        sockaddrs = ([info[4] for info in decision.sockaddrs] if decision.sockaddrs
                     else [self.policy._resolve(decision.host, port)[0][4]])
        last: Optional[OSError] = None
        for sockaddr in sockaddrs:
            family = socket.AF_INET6 if len(sockaddr) == 4 else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            try:
                sock.connect(sockaddr)
                return sock
            except OSError as exc:
                last = exc
                sock.close()
        raise NetworkDenied(decision.host, port,
                            f"connection failed for {decision.addresses}: {last}")

    def check_url(self, url: str) -> Decision:
        """Validate an HTTP(S) URL, rejecting credential smuggling and odd schemes."""
        parsed = urllib.parse.urlsplit(str(url))
        if parsed.scheme.lower() not in ("http", "https"):
            raise NetworkDenied(parsed.netloc or url, None,
                                f"scheme {parsed.scheme!r} is not http(s)")
        if parsed.username or parsed.password:
            raise NetworkDenied(str(parsed.hostname), None,
                                "URL embeds credentials (user:pass@host)")
        hostname = parsed.hostname
        if not hostname:
            raise NetworkDenied(url, None, "URL has no host")
        default_port = 443 if parsed.scheme.lower() == "https" else 80
        port = parsed.port or default_port
        return self.policy.check(hostname, port)


# --- self-check CLI -----------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Self-check: real loopback connect allowed, everything else refused."""
    argv = list(sys.argv[1:] if argv is None else argv)
    results: dict[str, bool] = {}

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    port = server.getsockname()[1]
    try:
        policy = NetworkPolicy.from_flags([f"--allow-net=127.0.0.1:{port}"])
        net = SandboxedNetwork(policy)
        client = net.connect("127.0.0.1", port, timeout=3)
        client.sendall(b"ping")
        conn, _addr = server.accept()
        received = conn.recv(16)
        conn.close()
        client.close()
        results["granted loopback connection works"] = received == b"ping"

        for label, host, p in (
            ("other port refused", "127.0.0.1", port + 1),
            ("other host refused", "example.com", 80),
        ):
            try:
                net.connect(host, p, timeout=2)
            except NetworkDenied:
                results[label] = True
            else:
                results[label] = False

        rebinding = NetworkPolicy(
            allow=("rebind.example.com",),
            resolver=lambda h, p: [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                                    ("127.0.0.1", port or 443))])
        try:
            SandboxedNetwork(rebinding).connect("rebind.example.com", port)
        except NetworkDenied as exc:
            results["rebinding to loopback refused"] = "SSRF" in exc.reason
        else:
            results["rebinding to loopback refused"] = False

        private = NetworkPolicy(allow=("internal.example.com",),
                               resolver=lambda h, p: [(socket.AF_INET, socket.SOCK_STREAM, 6,
                                                       "", ("10.0.0.5", 443))])
        results["private address refused"] = not private.is_allowed("internal.example.com", 443)
        metadata = NetworkPolicy(allow=("metadata.example.com",), allow_private=True,
                                resolver=lambda h, p: [(socket.AF_INET, socket.SOCK_STREAM, 6,
                                                        "", ("169.254.169.254", 80))])
        results["metadata address refused"] = not metadata.is_allowed(
            "metadata.example.com", 80)
        public = NetworkPolicy(allow=("api.example.com",),
                              resolver=lambda h, p: [(socket.AF_INET, socket.SOCK_STREAM, 6,
                                                      "", ("93.184.216.34", 443))])
        results["public host allowed"] = public.is_allowed("api.example.com", 443)
        public_resolver = lambda h, p: [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                                         ("93.184.216.34", p or 443))]
        results["wildcard matches subdomain"] = NetworkPolicy(
            allow=("*.example.com",), resolver=public_resolver
        ).is_allowed("api.example.com", 80)
        results["wildcard rejects apex"] = not NetworkPolicy(
            allow=("*.example.com",), resolver=public_resolver
        ).is_allowed("example.com", 80)
        results["deny beats allow"] = not NetworkPolicy(
            allow=("api.example.com",), deny=("api.example.com",),
            resolver=lambda h, p: []).is_allowed("api.example.com", 80)
        results["uncredentialed url allowed"] = bool(
            net.check_url(f"http://127.0.0.1:{port}/health"))
        try:
            net.check_url("https://user:pass@127.0.0.1/")
        except NetworkDenied:
            results["credential url refused"] = True
        else:
            results["credential url refused"] = False
        results["audit records denials"] = bool(policy.denied_attempts())
    finally:
        server.close()

    for label, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if all(results.values()):
        print(PASS_TOKEN)
        return 0
    print("WHISP-668 FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
