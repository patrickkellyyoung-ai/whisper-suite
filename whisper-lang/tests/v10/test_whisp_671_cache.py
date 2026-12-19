"""Real archive persistence, integrity, offline gating and concurrent publication."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.pkg.cache import CacheIntegrityError, CacheMiss, PackageCache


def archive(tmp_path):
    path = tmp_path / "package.zip"
    with zipfile.ZipFile(path, "w") as output:
        output.writestr("src/lib.wh", "fn answer():\n    return 42\n")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_archive_reopen_and_offline_cli(tmp_path):
    source, digest = archive(tmp_path)
    root = tmp_path / "cache"
    cached = PackageCache(root).store(source, "sha256:" + digest)
    source.unlink()
    assert PackageCache(root).resolve(digest, offline=True) == cached
    with zipfile.ZipFile(cached) as package:
        assert b"return 42" in package.read("src/lib.wh")
    run = subprocess.run([sys.executable, "-m", "whisper_lang.pkg.cache", str(root), digest, "--offline"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    assert Path(run.stdout.strip()) == cached


def test_offline_never_downloads_and_online_verifies_bytes(tmp_path):
    source, digest = archive(tmp_path)
    cache = PackageCache(tmp_path / "cache")
    calls = []
    def download():
        calls.append(1)
        return source
    with pytest.raises(CacheMiss, match="offline"):
        cache.resolve(digest, offline=True, download=download)
    assert calls == []
    path = cache.resolve(digest, download=download)
    assert path.read_bytes() == source.read_bytes() and calls == [1]
    cache.resolve(digest, download=download)
    assert calls == [1]
    path.write_bytes(b"corrupt existing cache")
    with pytest.raises(CacheIntegrityError):
        cache.resolve(digest, download=download)
    assert calls == [1]


def test_atomic_concurrent_stores_and_failed_publication_cleanup(tmp_path):
    source, digest = archive(tmp_path)
    root = tmp_path / "cache"
    def publish(_):
        return PackageCache(root).store(source, digest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(publish, range(8)))) == 1
    cache = PackageCache(root)
    with pytest.raises(CacheIntegrityError):
        cache.store(source, "0" * 64)
    assert not (root / ("0" * 64 + ".archive")).exists()
    assert not list(root.glob(".cache-*"))
    with pytest.raises(CacheIntegrityError, match="limit"):
        PackageCache(root, max_bytes=2).get(digest)
    with pytest.raises(ValueError):
        cache.resolve("../../escape", offline=True)


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-671 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
