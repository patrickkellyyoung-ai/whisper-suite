"""Auto-discovery for local MCP ports (UEFN vibeue :8000, Blender, etc.) for Whisper APEX v2.0 Studio.

Discovers MCP servers listening on local TCP ports, validates their /api/mcp/health
endpoint, and registers them into the APEX Studio UI config. Supports cross-platform
port scanning with configurable timeouts and service-type heuristics.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Well-known MCP service ports and their heuristics
WELL_KNOWN_PORTS = {
    8000: "uefn",      # UEFN vibeue dev server
    8080: "blender",   # Blender render/preview
    9000: "ollama",    # Ollama LLM server
    11434: "ollama",   # Ollama HTTP API
    5000: "flask",     # Flask app
    5001: "flask_debug",  # Flask debug
    3000: "nextjs",    # Next.js dev server
    3001: "nextjs",    # Next.js dev server alt
    5173: "vite",      # Vite build dev server
    5174: "vite",      # Vite build dev server alt
    8081: "streamlit", # Streamlit app
    8888: "jupyter",   # Jupyter Notebook
    9999: "custom",    # Generic custom MCP
}

SERVICE_BANNERS = {
    "uefn": [b"UEFN", b"vibeue"],
    "blender": [b"Blender"],
    "ollama": [b"Ollama"],
    "flask": [b"Flask"],
    "nextjs": [b"Next.js"],
    "vite": [b"Vite"],
    "streamlit": [b"Streamlit"],
    "jupyter": [b"Jupyter"],
}


def _probe_port(host: str = "127.0.0.1", port: int = 8000, timeout: float = 1.0) -> Optional[bytes]:
    """Try to connect to *host:port* and return the banner bytes if a service responds."""
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            # Try reading a banner immediately
            sock.settimeout(timeout)
            try:
                data = sock.recv(4096)
                return data
            except (TimeoutError, OSError):
                return None
    except (ConnectionRefusedError, OSError, socket.gaierror):
        return None


def _check_health(port: int, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
    """Hit /api/mcp/health on the port and parse JSON if available."""
    try:
        url = f"http://127.0.0.1:{port}/api/mcp/health"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return json.loads(body)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, TimeoutError):
        return None


def _classify_service(banner: bytes, health: Optional[Dict[str, Any]]) -> Optional[str]:
    """Classify the service type from banner and/or health endpoint."""
    if banner is None:
        return None

    banner_lower = banner.lower()
    for svc, patterns in SERVICE_BANNERS.items():
        for pat in patterns:
            if pat.lower() in banner_lower:
                return svc

    # Fallback: health endpoint hints
    if health is not None:
        # Some services include their type in the health payload
        for key in ("service", "type", "name"):
            if key in health:
                val = str(health[key]).lower()
                for svc in SERVICE_BANNERS:
                    if svc in val:
                        return svc

    return None


def discover_local_services(
    timeout: float = 1.0,
    max_ports: Optional[int] = None,
    scan_ports: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Scan localhost ports and return discovered MCP services.

    Returns a list of dicts with keys: port, host, service, banner, health, url.
    """
    ports_to_scan = scan_ports or list(WELL_KNOWN_PORTS.keys())
    if max_ports is not None:
        ports_to_scan = ports_to_scan[:max_ports]

    results: List[Dict[str, Any]] = []
    seen_ports: set = set()

    def _scan_port(port: int) -> None:
        if port in seen_ports:
            return
        seen_ports.add(port)

        banner = _probe_port(timeout=timeout)
        health = _check_health(port, timeout=timeout)
        service = _classify_service(banner, health)

        if service is None:
            # Try heuristic from well-known mapping
            service = WELL_KNOWN_PORTS.get(port)

        if service is None:
            return  # Nothing identifiable on this port

        url = f"http://127.0.0.1:{port}/api/mcp/*"
        results.append(
            {
                "port": port,
                "host": "127.0.0.1",
                "service": service,
                "banner": banner.decode("utf-8", errors="replace") if banner else "",
                "health": health,
                "url": url,
            }
        )

    threads: List[threading.Thread] = []
    for port in ports_to_scan:
        t = threading.Thread(target=_scan_port, args=(port,), daemon=True)
        t.start()
        threads.append(t)

    for t in threads:
        t.join(timeout=timeout * 3 + 2)

    # Deduplicate by service+port
    deduped: List[Dict[str, Any]] = []
    seen_keys: set = set()
    for r in results:
        key = (r["service"], r["port"])
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(r)

    return deduped


def write_discovery_config(
    services: List[Dict[str, Any]],
    config_path: Path = Path("~/.config/apex/mcp_servers.json"),
) -> Path:
    """Write the discovered services into the APEX Studio MCP config file.

    The config is a JSON object mapping service names to lists of {host, port, url}.
    """
    config_path = Path(config_path).expanduser()
    config_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing config if present
    existing: Dict[str, Any] = {}
    if config_path.exists():
        try:
            existing = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    # Merge new services
    for svc in services:
        name = svc["service"]
        entry = {"host": svc["host"], "port": svc["port"], "url": svc["url"]}
        existing.setdefault(name, []).append(entry)

    # Write back
    config_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return config_path


def main() -> int:
    """CLI entry-point: scan local ports, print discovered services, write config."""
    services = discover_local_services(timeout=1.0)
    if not services:
        print("No local MCP services discovered.")
        return 0

    print(f"Discovered {len(services)} local MCP service(s):")
    for svc in services:
        banner_preview = svc["banner"][:60] if svc["banner"] else "(no banner)"
        health_preview = json.dumps(svc["health"])[:40] if svc["health"] else "no health"
        print(
            f"  port {svc['port']:5d}  service={svc['service']:12s}  "
            f"banner='{banner_preview}'  health={health_preview}"
        )

    config_path = write_discovery_config(services)
    print(f"\nConfig written to: {config_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())