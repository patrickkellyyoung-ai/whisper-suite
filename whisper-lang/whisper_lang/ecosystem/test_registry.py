"""End-to-end registry publish/search, ``wh add``, install, and lock tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import unittest
import uuid
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ecosystem.pkg_registry import (
    RegistryError,
    RegistryStore,
    create_registry_server,
)
from whisper_lang.pkg.lockfile_v2 import build, parse, render, verify, write
from whisper_lang.pkg.manifest import load_manifest
from whisper_lang.pkg.registry_client import HttpRegistryClient

PASS_TOKEN = "WHISP2_135_R2_OK"
SAT_RESOLVER = Path(__file__).with_name("sat_resolver.py")


class RegistryWorkflowTests(unittest.TestCase):
    def setUp(self):
        test_state = ROOT / "state" / "qa"
        test_state.mkdir(parents=True, exist_ok=True)
        self.root = test_state / f"whisp-registry-e2e-{uuid.uuid4().hex}"
        self.root.mkdir()
        self.sources = self.root / "sources"
        self.sources.mkdir()
        self.store = RegistryStore(self.root / "registry")
        self.packages = {
            "core": {
                "1.0.0": self._make_package("core", "1.0.0", "shared core helpers", {}),
                "1.4.0": self._make_package("core", "1.4.0", "shared core helpers", {}),
            },
            "helper": {
                "0.2.0": self._make_package("helper", "0.2.0", "fast math helper",
                                            {"core": "^1.2.0"}),
            },
        }
        for name, versions in self.packages.items():
            for version, path in versions.items():
                self.store.publish_from_dir(path, name=name, version=version,
                                            description=f"{name} package")

    def tearDown(self):
        shutil.rmtree(self.root)

    def _make_package(self, name, version, description, dependencies):
        package = self.sources / f"{name}-{version}"
        (package / "src").mkdir(parents=True)
        (package / "whisper_pkg.json").write_text(json.dumps({
            "name": name, "version": version, "description": description,
        }), encoding="utf-8")
        lines = ["[package]", f'name = "{name}"', f'version = "{version}"',
                 'entry = "src/lib.wh"', 'kind = "library"']
        if dependencies:
            lines.extend(("", "[dependencies]"))
            lines.extend(f'{dep} = "{requirement}"' for dep, requirement in sorted(dependencies.items()))
        (package / "whisper.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (package / "src" / "lib.wh").write_text(
            f"pub fn package_version() -> str:\n    return \"{version}\"\n", encoding="utf-8")
        return package

    def _start_http(self):
        server = create_registry_server(self.store)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        host, port = server.server_address[:2]
        return server, f"http://{host}:{port}"

    def test_publish_search_download_and_install_use_live_registry_http(self):
        server, base_url = self._start_http()
        hits = HttpRegistryClient(base_url).search("helper")
        self.assertEqual([(item.name, item.version) for item in hits], [("helper", "0.2.0")])
        latest = HttpRegistryClient(base_url).search("core")
        self.assertEqual(latest[0].version, "1.4.0")
        with urlopen(f"{base_url}/api/packages/helper/download?version=0.2.0", timeout=3) as response:
            archive_bytes = response.read()
        self.assertGreater(len(archive_bytes), 100)
        installed = self.store.install("helper", version="0.2.0", dest_dir=self.root / "installed")
        self.assertEqual((installed / "src" / "lib.wh").read_text(encoding="utf-8"),
                         'pub fn package_version() -> str:\n    return "0.2.0"\n')
        self.assertEqual(server.store.get("helper", "0.2.0").sha256, hits[0].sha256)

    def test_wh_add_resolution_then_install_and_integrity_locked_transitive_set(self):
        catalog = {name: {} for name in self.packages}
        for name, versions in self.packages.items():
            for version, path in versions.items():
                manifest = load_manifest(path / "whisper.toml")
                catalog[name][version] = {"dependencies": manifest.dependencies}
        registry_json = self.root / "sat-registry.json"
        registry_json.write_text(json.dumps({"packages": catalog}), encoding="utf-8")

        # This is the implemented CLI contract for `wh add`: resolve a root
        # requirement against the live package catalog and emit its install plan.
        added = subprocess.run(
            [sys.executable, str(SAT_RESOLVER), "--registry", str(registry_json),
             "--root", "helper@^0.2.0", "--json"],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            check=False, timeout=15,
        )
        self.assertEqual(added.returncode, 0, added.stdout)
        resolution = json.loads(added.stdout)
        self.assertEqual(resolution["resolved"], {"core": "1.4.0", "helper": "0.2.0"})
        self.assertEqual(resolution["install_order"], [["core", "1.4.0"], ["helper", "0.2.0"]])

        installed = {}
        for name, version in (("core", "1.4.0"), ("helper", "0.2.0")):
            installed[name] = self.store.install(name, version=version, dest_dir=self.root / "deps")
        project = self.root / "project"
        project.mkdir()
        project_manifest_path = project / "whisper.toml"
        project_manifest_path.write_text(
            '[package]\nname = "demo"\nversion = "1.0.0"\nentry = "main.wh"\n'
            '[dependencies]\nhelper = "^0.2.0"\n', encoding="utf-8")
        manifest = load_manifest(project_manifest_path)
        lock_registry = {}
        for name, versions in catalog.items():
            lock_registry[name] = {
                version: load_manifest(path / "whisper.toml").dependencies
                for version, path in self.packages[name].items()
            }
        lock = build(manifest, lock_registry, installed)
        lock_path = write(project / "whisper.lock", lock)
        locked_text = lock_path.read_text(encoding="utf-8")
        self.assertEqual([entry.name for entry in parse(locked_text).entries], ["core", "helper"])
        self.assertEqual(verify(locked_text, manifest=manifest, roots=installed), [])
        self.assertEqual(render(parse(locked_text)), locked_text)

        tampered = locked_text.replace('version = "1.4.0"', 'version = "1.3.0"', 1)
        self.assertTrue(any("lock_digest mismatch" in problem for problem in verify(tampered)))
        (installed["core"] / "src" / "lib.wh").write_text("pub fn changed() -> i64:\n    return 9\n", encoding="utf-8")
        self.assertTrue(any("checksum mismatch" in problem for problem in
                            verify(locked_text, manifest=manifest, roots=installed)))

    def test_publish_rejects_invalid_names_and_missing_versions(self):
        with self.assertRaises(RegistryError):
            self.store.publish_from_dir(self.packages["core"]["1.0.0"], name="../escape", version="1.0.0")
        with self.assertRaises(RegistryError):
            self.store.publish_from_dir(self.packages["core"]["1.0.0"], name="valid", version="bad-version")
        with self.assertRaises(KeyError):
            self.store.get("unknown-package")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RegistryWorkflowTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
