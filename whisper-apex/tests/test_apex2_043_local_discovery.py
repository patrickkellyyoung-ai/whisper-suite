"""APEX2-043-R2 acceptance: local MCP port auto-discovery."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "mcp_client"))

from local_discovery import (
    discover_local_services,
    write_discovery_config,
    _probe_port,
    _check_health,
    _classify_service,
    WELL_KNOWN_PORTS,
)


def test_probe_port_returns_none_on_closed():
    """Closed port returns None (no banner)."""
    result = _probe_port(port=54321, timeout=0.1)
    assert result is None


def test_classify_service_from_banner():
    """Service classification works from known banners."""
    assert _classify_service(b"Welcome to UEFN vibeue server", None) == "uefn"
    assert _classify_service(b"Blender 3.6 render server", None) == "blender"
    assert _classify_service(b"Ollama is running", None) == "ollama"
    assert _classify_service(b"Flask app running", None) == "flask"
    assert _classify_service(b"Next.js dev server", None) == "nextjs"
    assert _classify_service(b"Vite ready", None) == "vite"
    assert _classify_service(b"Streamlit server", None) == "streamlit"
    assert _classify_service(b"Jupyter Notebook", None) == "jupyter"
    assert _classify_service(b"Unknown service", None) is None


def test_classify_service_from_health():
    """Service classification falls back to health endpoint."""
    health = {"service": "ollama", "status": "ok"}
    assert _classify_service(b"", health) == "ollama"
    health2 = {"type": "uefn", "version": "1.0"}
    assert _classify_service(b"", health2) == "uefn"


def test_discover_local_services_returns_list():
    """discover_local_services returns a list (may be empty if nothing running)."""
    services = discover_local_services(timeout=0.5, max_ports=5)
    assert isinstance(services, list)
    for svc in services:
        assert "port" in svc
        assert "host" in svc
        assert "service" in svc
        assert "banner" in svc
        assert "health" in svc
        assert "url" in svc


def test_write_discovery_config_creates_file():
    """write_discovery_config creates valid JSON config file."""
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "mcp_servers.json"
        services = [
            {"port": 8000, "host": "127.0.0.1", "service": "uefn",
             "banner": "UEFN", "health": {"status": "ok"}, "url": "http://127.0.0.1:8000/api/mcp/*"},
            {"port": 11434, "host": "127.0.0.1", "service": "ollama",
             "banner": "Ollama", "health": {"status": "ok"}, "url": "http://127.0.0.1:11434/api/mcp/*"},
        ]
        written = write_discovery_config(services, config_path)
        assert written == config_path
        assert config_path.exists()
        data = json.loads(config_path.read_text(encoding="utf-8"))
        assert "uefn" in data
        assert "ollama" in data
        assert len(data["uefn"]) == 1
        assert data["uefn"][0]["port"] == 8000


def test_write_discovery_config_merges_with_existing():
    """write_discovery_config merges with existing config instead of overwriting."""
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "mcp_servers.json"
        # Pre-existing config
        config_path.write_text(json.dumps({"blender": [{"host": "127.0.0.1", "port": 8080, "url": "http://127.0.0.1:8080/api/mcp/*"}]}), encoding="utf-8")
        services = [
            {"port": 8000, "host": "127.0.0.1", "service": "uefn",
             "banner": "UEFN", "health": {"status": "ok"}, "url": "http://127.0.0.1:8000/api/mcp/*"},
        ]
        write_discovery_config(services, config_path)
        data = json.loads(config_path.read_text(encoding="utf-8"))
        assert "blender" in data
        assert "uefn" in data


def test_well_known_ports_mapping():
    """WELL_KNOWN_PORTS contains expected mappings."""
    assert 8000 in WELL_KNOWN_PORTS
    assert WELL_KNOWN_PORTS[8000] == "uefn"
    assert 11434 in WELL_KNOWN_PORTS
    assert WELL_KNOWN_PORTS[11434] == "ollama"
    assert 8080 in WELL_KNOWN_PORTS
    assert WELL_KNOWN_PORTS[8080] == "blender"


def main():
    test_probe_port_returns_none_on_closed()
    test_classify_service_from_banner()
    test_classify_service_from_health()
    test_discover_local_services_returns_list()
    test_write_discovery_config_creates_file()
    test_write_discovery_config_merges_with_existing()
    test_well_known_ports_mapping()
    print("APEX2-043-R2_OK: local MCP port auto-discovery verified")


if __name__ == "__main__":
    main()
