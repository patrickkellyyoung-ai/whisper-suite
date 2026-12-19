"""WHISP-642: Native .exe Windows icon & version-metadata resource embedder acceptance test."""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.codegen.win_meta import (  # noqa: E402
    VersionInfo,
    IconResource,
    WinMetaError,
    generate_version_rc,
    generate_icon_rc,
    generate_manifest_rc,
    embed_resources,
    write_resource_header,
    _sanitize_version,
    _escape_rc_string,
)


def test_sanitize_version_valid():
    """Test version validation accepts valid versions."""
    assert _sanitize_version("1.0.0.0") == "1.0.0.0"
    assert _sanitize_version("10.5.3.2") == "10.5.3.2"
    assert _sanitize_version("65535.65535.65535.65535") == "65535.65535.65535.65535"


def test_sanitize_version_invalid():
    """Test version validation rejects invalid versions."""
    with pytest.raises(WinMetaError):
        _sanitize_version("1.0.0")
    with pytest.raises(WinMetaError):
        _sanitize_version("1.0.0.0.0")
    with pytest.raises(WinMetaError):
        _sanitize_version("1.0.a.0")
    with pytest.raises(WinMetaError):
        _sanitize_version("1.0.-1.0")
    with pytest.raises(WinMetaError):
        _sanitize_version("1.0.65536.0")


def test_escape_rc_string():
    """Test RC string escaping."""
    assert _escape_rc_string('hello') == 'hello'
    assert _escape_rc_string('hello "world"') == 'hello \\"world\\"'
    assert _escape_rc_string("path\\to\\file") == "path\\\\to\\\\file"
    assert _escape_rc_string("line1\nline2") == "line1\\nline2"


def test_version_info_creation():
    """Test VersionInfo creation and validation."""
    version = VersionInfo(
        file_version="1.0.0.0",
        product_version="1.0.0.0",
        company_name="Test Corp",
        file_description="Test App",
    )
    assert version.file_version == "1.0.0.0"
    assert version.company_name == "Test Corp"


def test_generate_version_rc():
    """Test generating version .rc file."""
    version = VersionInfo(
        file_version="1.2.3.4",
        product_version="5.6.7.8",
        company_name="Test Corp",
        file_description="Test App",
    )

    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "version.rc"
        generate_version_rc(version, output)

        content = output.read_text(encoding="utf-8")
        assert "FILEVERSION 1.2.3.4" in content
        assert "PRODUCTVERSION 5.6.7.8" in content
        assert "Test Corp" in content
        assert "Test App" in content
        assert "VS_VERSION_INFO" in content


def test_generate_manifest_rc():
    """Test generating manifest .rc file."""
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "manifest.rc"
        generate_manifest_rc(output)

        content = output.read_text(encoding="utf-8")
        assert "whisper_app.manifest" in content

        # Check manifest file was created
        manifest_path = Path(tmp) / "whisper_app.manifest"
        assert manifest_path.is_file()
        manifest_content = manifest_path.read_text(encoding="utf-8")
        assert "assemblyIdentity" in manifest_content
        assert "WhisperLang.App" in manifest_content


def test_write_resource_header():
    """Test generating resource header file."""
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "resource_ids.h"
        write_resource_header(output, icon_id=101, version_major=1, version_minor=2, version_patch=3, version_build=4)

        content = output.read_text(encoding="utf-8")
        assert "IDI_ICON1 101" in content
        assert "FILE_VERSION_MAJOR 1" in content
        assert "FILE_VERSION_MINOR 2" in content
        assert "FILE_VERSION_PATCH 3" in content
        assert "FILE_VERSION_BUILD 4" in content


def test_embed_resources():
    """Test embedding resources into a combined .rc file."""
    version = VersionInfo(
        file_version="1.0.0.0",
        product_version="1.0.0.0",
    )

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        exe_path = Path(tmp) / "test.exe"

        combined = embed_resources(
            exe_path=exe_path,
            version=VersionInfo(file_version="1.0.0.0", product_version="1.0.0.0"),
            manifest=True,
            output_dir=out_dir,
        )

        assert combined.exists()
        content = combined.read_text(encoding="utf-8")
        assert "VS_VERSION_INFO" in content
        assert "whisper_app.manifest" in content


def test_embed_resources_with_icon():
    """Test embedding resources with an icon."""
    with tempfile.TemporaryDirectory() as tmp:
        # Create a dummy .ico file
        icon_path = Path(tmp) / "app.ico"
        icon_path.write_bytes(b"\x00\x00\x01\x00")  # minimal ICO header

        icon = IconResource(icon_id=101, icon_path=icon_path)

        out_dir = Path(tmp) / "out"
        exe_path = Path(tmp) / "test.exe"

        combined = embed_resources(
            exe_path=exe_path,
            icon=icon,
            manifest=True,
            output_dir=out_dir,
        )

        assert combined.exists()
        content = combined.read_text(encoding="utf-8")
        assert "101 ICON" in content


def test_embed_resources_no_resources():
    """Test that embed_resources fails when no resources provided."""
    with tempfile.TemporaryDirectory() as tmp:
        exe_path = Path(tmp) / "test.exe"
        # manifest=False, version=None, icon=None should raise
        with pytest.raises(WinMetaError):
            embed_resources(exe_path=exe_path, manifest=False, version=None, icon=None)


def test_icon_resource_creation():
    """Test IconResource creation."""
    with tempfile.TemporaryDirectory() as tmp:
        icon_path = Path(tmp) / "test.ico"
        icon_path.write_bytes(b"\x00\x00\x01\x00")

        icon = IconResource(icon_id=101, icon_path=icon_path)
        assert icon.icon_id == 101
        assert icon.icon_path == icon_path


def test_embed_resources_invalid_icon():
    """Test embedding with non-existent icon file fails."""
    with tempfile.TemporaryDirectory() as tmp:
        icon = IconResource(icon_id=101, icon_path=Path(tmp) / "nonexistent.ico")
        with pytest.raises(WinMetaError):
            embed_resources(
                exe_path=Path(tmp) / "test.exe",
                icon=icon,
                output_dir=tmp,
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
