"""Real kernel contention, cross-process ownership and automatic release."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.stdlib.lockfile_lib import FileLock, LockUnavailable


def test_contenders_timeout_and_persistent_path(tmp_path):
    path = tmp_path / "instance.lock"
    with FileLock(path) as held:
        with pytest.raises(RuntimeError):
            held.acquire()
        with pytest.raises(LockUnavailable):
            FileLock(path, timeout=0.03).acquire()
    assert path.exists()
    with FileLock(path):
        with pytest.raises(LockUnavailable):
            FileLock(path).acquire()
    held.release()


def test_real_child_holds_lock_then_normal_exit_releases(tmp_path):
    path, ready, release = (tmp_path / name for name in ("process.lock", "ready", "release"))
    code = (
        "import sys,time\nfrom pathlib import Path\n"
        "from whisper_lang.stdlib.lockfile_lib import FileLock\n"
        "with FileLock(sys.argv[1]):\n"
        " Path(sys.argv[2]).write_text('owned')\n"
        " deadline=time.monotonic()+5\n"
        " while not Path(sys.argv[3]).exists() and time.monotonic()<deadline: time.sleep(0.01)\n"
        " print('released normally')\n"
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(subprocess.run, [sys.executable, "-c", code, str(path), str(ready), str(release)],
                             cwd=ROOT, capture_output=True, text=True, timeout=7, check=True)
        try:
            deadline = time.monotonic() + 3
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready.read_text() == "owned"
            with pytest.raises(LockUnavailable):
                FileLock(path).acquire()
        finally:
            release.write_text("release")
        assert future.result(timeout=3).stdout.strip() == "released normally"
    with FileLock(path):
        assert path.exists()


def test_exception_release_and_real_module_cli(tmp_path):
    path = tmp_path / "exception.lock"
    with pytest.raises(ValueError, match="application"):
        with FileLock(path):
            raise ValueError("application")
    run = subprocess.run([sys.executable, "-m", "whisper_lang.stdlib.lockfile_lib", str(path)],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "lock acquired"
    for kwargs in ({"timeout": -1}, {"timeout": float("nan")}, {"poll_interval": 0}):
        with pytest.raises(ValueError):
            FileLock(path, **kwargs)


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-578 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
