import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.stdlib.mock_lib import TempDir, patch, spy, stub


def test_spy_records_real_file_writes_arguments_and_original_results(tmp_path):
    observed = spy(Path.write_text)
    observed.assert_not_called()
    filename = tmp_path / "written.txt"
    written = observed(filename, "real content", encoding="utf-8")
    assert written == len("real content")
    assert filename.read_text(encoding="utf-8") == "real content"
    assert observed.call_count == 1
    assert observed.calls[0].args == (filename, "real content")
    assert observed.calls[0].kwargs == {"encoding": "utf-8"}
    observed.assert_called_once_with(filename, "real content", encoding="utf-8")
    with pytest.raises(TypeError):
        observed.calls[0].kwargs["encoding"] = "changed"
    with pytest.raises(AssertionError):
        observed.assert_called_once_with("different arguments")
    observed.reset()
    assert observed.calls == () and observed.call_count == 0
    print("spy executed and verified actual file write, not a success-shaped placeholder")


def test_spy_records_original_errors_and_stub_sequence_failures():
    observed = spy(int)
    with pytest.raises(ValueError):
        observed("invalid integer")
    assert observed.call_count == 1 and observed.calls[0].args == ("invalid integer",)
    fake = stub(effect=[42, ValueError("expected test failure")])
    assert fake() == 42
    with pytest.raises(ValueError, match="expected test failure"):
        fake()
    assert fake.call_count == 2
    assert stub("fixed")("arguments", key=True) == "fixed"


def test_patch_restores_attributes_on_normal_exit_and_real_failure():
    target = SimpleNamespace(calculate=lambda value: value * 2)
    original = target.calculate
    replacement = spy(lambda value: value + 1)
    with patch(target, "calculate", replacement):
        assert target.calculate(4) == 5
    assert target.calculate is original and target.calculate(4) == 8
    with pytest.raises(RuntimeError, match="deliberate"):
        with patch(target, "calculate", replacement):
            assert target.calculate(6) == 7
            raise RuntimeError("deliberate")
    assert target.calculate is original
    assert replacement.call_count == 2
    with pytest.raises(AttributeError):
        with patch(target, "nonexistent", replacement):
            raise AssertionError("must not create nonexistent attributes")


def test_temporary_fixtures_create_files_and_clean_up_on_every_exit(tmp_path):
    with TempDir(tmp_path) as fixture:
        root = fixture.path
        text = fixture.file("nested\\text.txt", "caf\u00e9")
        binary = fixture.file("binary.dat", b"\0\xff")
        assert text.read_text(encoding="utf-8") == "caf\u00e9"
        assert binary.read_bytes() == b"\0\xff"
        assert root.is_relative_to(tmp_path)
    assert not root.exists()
    fixture.close()
    with pytest.raises(RuntimeError, match="closed"):
        fixture.file("after.txt")
    with pytest.raises(ValueError, match="real exception"):
        with TempDir(tmp_path) as failure:
            failure_root = failure.path
            failure.file("some.txt", "actual data")
            raise ValueError("real exception")
    assert not failure_root.exists()


def test_fixture_paths_cannot_write_outside_owned_directory(tmp_path):
    with TempDir(tmp_path) as fixture:
        for path in ("..\\escape.txt", str(tmp_path / "absolute.txt"), "C:drive.txt"):
            with pytest.raises(ValueError):
                fixture.file(path, "must not write")
        assert list(fixture.path.iterdir()) == []
    assert list(tmp_path.iterdir()) == []


def test_real_whisper_program_can_spy_on_real_python_function():
    from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

    source = """
pyimport math
pyimport whisper_lang.stdlib.mock_lib as mocks
fn main():
    let observed = mocks.spy(math.sqrt)
    let value = observed(81)
    return value + observed.call_count
"""
    assert execute_wh_with_pyimport(source) == 10
