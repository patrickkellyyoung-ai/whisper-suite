"""ATLAS-296 acceptance tests for docs/SECURITY.md.

The document is only accepted if the code still matches it: server defaults,
LAN fail-closed auth, the rate limiter, no outbound HTTP client, and
read-only weight mappings are all exercised here.
"""
from __future__ import annotations

import ast
import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOC = ROOT / "docs" / "SECURITY.md"
ATLAS = ROOT / "atlas"
GGUF = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"


class DocumentMatchesCodeTests(unittest.TestCase):
    def setUp(self):
        self.text = DOC.read_text(encoding="utf-8")

    def test_document_exists_with_required_sections(self):
        self.assertEqual(DOC.name, "SECURITY.md")
        self.assertGreater(len(self.text.splitlines()), 100)
        for heading in (
            "# Whisper ATLAS Security & Local-First Privacy Model",
            "## 1. Local-first by construction",
            "## 2. Localhost-only default",
            "## 3. Weight files are read-only mappings",
            "## 5. Explicit non-goals and honest limits",
        ):
            self.assertIn(heading, self.text)

    def test_server_defaults_quoted_in_doc_match_code(self):
        from atlas.api import server

        self.assertEqual(server.DEFAULT_HOST, "127.0.0.1")
        self.assertEqual(server.DEFAULT_PORT, 8080)
        self.assertEqual(server.DEFAULT_MAX_BODY_BYTES, 1024 * 1024)
        for literal in ('DEFAULT_HOST = "127.0.0.1"', "DEFAULT_PORT = 8080",
                        "DEFAULT_MAX_BODY_BYTES = 1024 * 1024"):
            self.assertIn(literal, self.text)
        # 413 before routing: the check runs before dispatch in this module.
        source = (ATLAS / "api" / "server.py").read_text(encoding="utf-8")
        self.assertIn("max_body_bytes", source)
        self.assertIn("413", source)

    def test_auth_defaults_and_lan_fail_closed(self):
        from atlas.api.auth import AuthConfig, AuthGuard, LOCALHOST_ADDRS

        cfg = AuthConfig()
        self.assertEqual(cfg.bind_host, "127.0.0.1")
        self.assertFalse(cfg.is_lan_mode)
        self.assertEqual(cfg.rate_limit_rpm, 120)
        self.assertTrue(cfg.allow_localhost_unauthenticated)
        self.assertIn("127.0.0.1", LOCALHOST_ADDRS)

        # Loopback without a key is allowed by default.
        self.assertEqual(AuthGuard(cfg).check_request("127.0.0.1")[0], 200)

        # LAN mode with no key fails closed.
        lan = AuthGuard(AuthConfig(bind_host="0.0.0.0"))
        self.assertEqual(lan.check_request("192.168.1.50")[0], 401)

        # LAN mode with a key: wrong token rejected, right token accepted.
        keyed = AuthGuard(AuthConfig(bind_host="0.0.0.0", api_key="k-123"))
        self.assertEqual(keyed.check_request("192.168.1.50", "Bearer nope")[0], 401)
        self.assertEqual(keyed.check_request("192.168.1.50", "Bearer k-123", now=1.0)[0], 200)

    def test_rate_limit_triggers_429(self):
        from atlas.api.auth import AuthConfig, AuthGuard

        guard = AuthGuard(AuthConfig(bind_host="0.0.0.0", api_key="k", rate_limit_rpm=3))
        for i in range(3):
            self.assertEqual(
                guard.check_request("10.0.0.9", "Bearer k", now=100.0 + i)[0], 200)
        status, reason = guard.check_request("10.0.0.9", "Bearer k", now=103.0)
        self.assertEqual(status, 429)
        self.assertIn("rate limit", reason)

    def test_auth_uses_constant_time_compare(self):
        source = (ATLAS / "api" / "auth.py").read_text(encoding="utf-8")
        self.assertIn("hmac.compare_digest", source)


class NoOutboundTelemetryTests(unittest.TestCase):
    def test_no_third_party_http_client_imported(self):
        offenders = []
        for path in ATLAS.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in {"requests", "httpx", "aiohttp"}:
                            offenders.append((path, alias.name))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in {"requests", "httpx", "aiohttp"}:
                        offenders.append((path, node.module))
        self.assertEqual(offenders, [])

    def test_urllib_request_only_in_local_cli_probe(self):
        users = []
        for path in ATLAS.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "urllib.request":
                            users.append(path)
                elif isinstance(node, ast.ImportFrom) and node.module == "urllib.request":
                    users.append(path)
        # Both local-only users are named in the guide: the CLI probe and the
        # static-server self-test, which requests its own loopback server.
        allowed = {ATLAS / "cli" / "main.py", ATLAS / "api" / "static.py"}
        self.assertEqual(set(users) - allowed, set())

    def test_doc_states_no_remote_telemetry(self):
        text = DOC.read_text(encoding="utf-8")
        self.assertIn("no cloud component", text)
        self.assertIn("outbound request code", text)
        self.assertIn("Neither contacts a remote host", text)


class ReadOnlyWeightsTests(unittest.TestCase):
    def test_sources_map_weights_read_only(self):
        for name in ("gguf_source.py", "safetensors_source.py",
                     "sharded_safetensors.py", "lifetime.py"):
            source = (ATLAS / "sources" / name).read_text(encoding="utf-8")
            self.assertIn("ACCESS_READ", source, f"{name} does not use a read-only mapping")

    def test_reading_a_golden_gguf_does_not_modify_it(self):
        from atlas.sources.factory import open_tensor_source

        self.assertTrue(GGUF.is_file(), f"missing fixture {GGUF}")
        before_hash = hashlib.sha256(GGUF.read_bytes()).hexdigest()
        before_mtime = GGUF.stat().st_mtime_ns
        before_size = GGUF.stat().st_size

        with open_tensor_source(GGUF) as source:
            tensors = source.list_tensors()
            self.assertGreater(len(tensors), 0)
            view = source.read_tensor_view(tensors[0].name)
            self.assertGreater(len(view), 0)
            del view

        self.assertEqual(hashlib.sha256(GGUF.read_bytes()).hexdigest(), before_hash)
        self.assertEqual(GGUF.stat().st_mtime_ns, before_mtime)
        self.assertEqual(GGUF.stat().st_size, before_size)


if __name__ == "__main__":
    import unittest as _unittest

    result = _unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful():
        print("ATLAS-296 PASS")
        raise SystemExit(0)
    raise SystemExit(1)
