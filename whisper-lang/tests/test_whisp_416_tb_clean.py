"""WHISP-416 acceptance: bridge frames hidden, user frames & chains kept."""
import io
import sys
import traceback as tb_mod
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_tb_clean import (  # noqa: E402
    clean_traceback, install_hook, is_internal_filename,
    rebuild_clean_exception, uninstall_hook,
)

FAKE_BRIDGE_SRC = '''
def bridge_call(fn):
    return fn()

def deep_raise():
    raise ValueError("deep user problem")
'''


@pytest.fixture()
def fake_bridge(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "whisper_lang" / "runtime"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "__init__.py").write_text("", encoding="utf-8")
    (runtime_dir / "py_fakebridge416.py").write_text(FAKE_BRIDGE_SRC, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in list(sys.modules):
        if "py_fakebridge416" in name:
            sys.modules.pop(name)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "whisper_lang.runtime.py_fakebridge416",
        runtime_dir / "py_fakebridge416.py")
    fake = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fake
    spec.loader.exec_module(fake)
    return fake, runtime_dir


def _raise_through_bridge(fake):
    return fake.bridge_call(fake.deep_raise)


def test_clean_format_hides_bridge_keeps_user(fake_bridge):
    fake, runtime_dir = fake_bridge
    assert is_internal_filename(str(runtime_dir / "py_fakebridge416.py")) is True
    assert is_internal_filename(str(Path(__file__))) is False
    try:
        _raise_through_bridge(fake)
    except ValueError as exc:
        text = clean_traceback(exc)
    else:  # pragma: no cover
        pytest.fail("expected ValueError")
    assert "py_fakebridge416" not in text
    assert "deep user problem" in text
    assert "test_clean_format_hides_bridge_keeps_user" in text  # user frame kept
    assert "ValueError:" in text


def test_rebuild_exception_has_only_user_frames(fake_bridge):
    fake, _runtime = fake_bridge
    try:
        _raise_through_bridge(fake)
    except ValueError as exc:
        original = exc
    cleaned = rebuild_clean_exception(original)
    assert isinstance(cleaned, ValueError) and str(cleaned) == "deep user problem"
    rendered = "".join(tb_mod.format_exception(type(cleaned), cleaned,
                                               cleaned.__traceback__))
    assert "py_fakebridge416" not in rendered
    assert "test_rebuild_exception_has_only_user_frames" in rendered
    # Original untouched.
    assert "py_fakebridge416" in "".join(
        tb_mod.format_exception(type(original), original, original.__traceback__))


def test_chained_exceptions_preserved(fake_bridge):
    fake, _runtime = fake_bridge
    try:
        try:
            fake.deep_raise()
        except ValueError as inner:
            raise RuntimeError("wrapper failed") from inner
    except RuntimeError as exc:
        text = clean_traceback(exc)
    assert "direct cause" in text
    assert "deep user problem" in text and "wrapper failed" in text
    assert "py_fakebridge416" not in text


def test_install_hook_round_trip(fake_bridge, monkeypatch):
    fake, _runtime = fake_bridge
    previous = sys.excepthook
    install_hook()
    try:
        assert sys.excepthook is not previous
        buffer = io.StringIO()
        monkeypatch.setattr(sys, "stderr", buffer)
        try:
            _raise_through_bridge(fake)
        except ValueError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)
        out = buffer.getvalue()
        assert "py_fakebridge416" not in out
        assert "deep user problem" in out
    finally:
        uninstall_hook()
    assert sys.excepthook is previous


def test_all_internal_traceback_still_renders(fake_bridge):
    fake, _runtime = fake_bridge
    # Raise entirely inside bridge-named frames: keep the last frame.
    try:
        fake.deep_raise()
    except ValueError as exc:
        text = clean_traceback(exc)
    assert "deep user problem" in text  # never renders empty


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: bridge frames hidden; user frames, chains and excepthook preserved")
        print("WHISP-416 PASS: Python traceback cleaner hiding bridge internals")
    raise SystemExit(rc)
