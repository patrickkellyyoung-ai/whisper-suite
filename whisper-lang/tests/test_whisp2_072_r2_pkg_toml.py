"""WHISP2-072-R2: Self-hosted `whisper.toml` parser & lockfile resolver in `.wh` — pytest tests."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.selfhost.pkg_toml import (
    TomlParser,
    LockfileResolver,
    TomlValue,
    TomlTable,
    LockfileEntry,
    Lockfile,
    main,
)


def test_imports():
    """Test that all imports work."""
    assert TomlParser is not None
    assert LockfileResolver is not None
    assert TomlValue is not None
    assert TomlTable is not None
    assert LockfileEntry is not None
    assert Lockfile is not None


def test_toml_parser_init():
    """Test TomlParser initialization."""
    parser = TomlParser()
    assert parser.root.name == "root"
    assert parser.current_table == parser.root


def test_toml_parser_basic():
    """Test basic TOML parsing."""
    source = """
    [package]
    name = "my-package"
    version = "1.0.0"
    """
    parser = TomlParser()
    table = parser.parse(source)
    assert table.subtables["package"].keys["name"].value == "my-package"
    assert table.subtables["package"].keys["version"].value == "1.0.0"


def test_toml_parser_tables():
    """Test TOML table parsing."""
    source = """
    [server]
    host = "localhost"
    port = 8080
    """
    parser = TomlParser()
    table = parser.parse(source)
    assert "server" in parser.root.subtables
    assert parser.root.subtables["server"].keys["host"].value == "localhost"
    assert parser.root.subtables["server"].keys["port"].value == 8080


def test_toml_parser_arrays():
    """Test TOML array parsing."""
    source = """
    [extras]
    packages = ["pytest", "check"]
    """
    parser = TomlParser()
    table = parser.parse(source)
    assert "extras" in parser.root.subtables
    packages_val = parser.root.subtables["extras"].keys["packages"]
    assert packages_val.type == "array"
    assert packages_val.value[0].value == "pytest"
    assert packages_val.value[1].value == "check"


def test_toml_parser_inline_table():
    """Test TOML inline table parsing."""
    source = """
    [server]
    host = {host = "localhost", port = 8080}
    """
    parser = TomlParser()
    table = parser.parse(source)
    assert "server" in parser.root.subtables
    host_val = parser.root.subtables["server"].keys["host"]
    assert host_val.type == "table"
    assert host_val.value["host"].value == "localhost"
    assert host_val.value["port"].value == 8080


def test_lockfile_resolver():
    """Test lockfile resolution."""
    source = """
    [package]
    name = "test-package"
    version = "1.2.3"
    """
    parser = TomlParser()
    table = parser.parse(source)
    resolver = LockfileResolver()
    lockfile = resolver.resolve(table)
    assert len(lockfile.entries) == 1
    assert lockfile.entries["test-package"].version == "1.2.3"


def test_lockfile_checksum():
    """Test lockfile checksum computation."""
    source = """
    [package]
    name = "test-package"
    version = "1.2.3"
    """
    parser = TomlParser()
    table = parser.parse(source)
    resolver = LockfileResolver()
    lockfile = resolver.resolve(table)
    entry = lockfile.entries["test-package"]
    assert len(entry.checksum) == 16
    # Verify it's a valid hex string
    int(entry.checksum, 16)  # Should not raise


def test_lockfile_dependencies():
    """Test lockfile dependency resolution."""
    source = """
    [package]
    name = "main-app"
    version = "2.0.0"

    [dependencies]
    requests = "2.28.0"
    numpy = "1.24.0"
    """
    parser = TomlParser()
    table = parser.parse(source)
    resolver = LockfileResolver()
    lockfile = resolver.resolve(table)
    assert len(lockfile.entries) == 3
    assert lockfile.entries["main-app"].version == "2.0.0"
    assert lockfile.entries["requests"].version == "2.28.0"
    assert lockfile.entries["numpy"].version == "1.24.0"


def test_main():
    """Test main() function."""
    import io
    import sys
    from unittest.mock import patch

    # Test with a temporary TOML file
    with tempfile.NamedTemporaryFile(suffix=".toml", mode="w", delete=False) as f:
        f.write("[package]\nname = \"test\"\nversion = \"1.0.0\"\n")
        tmp_path = f.name

    try:
        with patch.object(sys, "argv", ["pkg_toml", tmp_path, "--lockfile", "/tmp/lock.json"]):
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            try:
                main()
                output = sys.stdout.getvalue()
                assert "Lockfile entries" in output
            finally:
                sys.stdout = old_stdout
    finally:
        import os
        os.unlink(tmp_path)


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_toml_parser_init,
        test_toml_parser_basic,
        test_toml_parser_tables,
        test_toml_parser_arrays,
        test_toml_parser_inline_table,
        test_lockfile_resolver,
        test_lockfile_checksum,
        test_lockfile_dependencies,
        test_main,
    ]
    failed = []
    for t in tests:
        try:
            t()
            print(f"ok - {t.__name__}")
        except Exception as e:
            failed.append((t.__name__, str(e)))
            print(f"FAIL - {t.__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        sys.exit(1)
    print("\nWHISP2-072-R2_OK: all pkg_toml tests passed")
    sys.exit(0)

