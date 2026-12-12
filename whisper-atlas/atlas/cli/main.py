"""ATLAS terminal CLI - `atlas` model-reference management commands.

Commands manage model *references* without ever loading weights:

* ``discover <paths...>`` - scan roots for GGUF files / safetensors dirs
* ``inspect <path|alias>`` - header-only inspection (arch, layers,
  tensor count, dtypes, byte size) via `atlas.inspector`
* ``register <path> [--alias NAME]`` - add a reference to the registry
* ``unregister <alias-or-id>`` - remove the registry row (SQLite only;
  source files are never touched)
* ``list`` - registered models

Exit codes: 0 success, 1 not-found / inspection failure, 2 usage or
registry errors. ``--json`` (per command) emits machine-readable JSON;
``--db PATH`` (global, before the subcommand) selects the registry
database - tests point it at a throwaway file so the real registry and
all model files stay untouched.

Run as ``python -m atlas.cli.main`` or via the `atlas` launcher.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

from atlas.discovery import DiscoveredModel, scan_roots
from atlas.inspector import InspectError, inspect_model
from atlas.lifecycle import RuntimeState as LifecycleState
from atlas.registry import ModelRegistry


def _registry(db_path: str | None) -> ModelRegistry:
    return ModelRegistry(db_path=db_path)


def _emit(payload, *, as_json: bool, human_lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        for line in human_lines:
            print(line)


def _err(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
def cmd_discover(args) -> int:
    roots = [Path(p) for p in args.paths]
    for root in roots:
        if not root.exists():
            return _err(f"discover path does not exist: {root}")
    try:
        found: list[DiscoveredModel] = []
        for root in roots:
            if root.is_file():
                fmt = "gguf" if root.suffix.lower() == ".gguf" else \
                      "safetensors" if root.suffix.lower() == ".safetensors" else None
                if fmt:
                    found.append(DiscoveredModel(path=root, format=fmt,
                                                 size_bytes=root.stat().st_size, files=[root]))
            else:
                found.extend(scan_roots([root]))
    except (OSError, ValueError) as exc:
        return _err(f"discovery failed: {exc}")
    payload = [{"path": str(m.path), "format": m.format,
                "size_bytes": m.size_bytes,
                "files": [str(f) for f in m.files]} for m in found]
    lines = [f"{m.format}\t{m.size_bytes}\t{m.path}" for m in found] or ["no models discovered"]
    _emit(payload, as_json=args.json, human_lines=lines)
    return 0


def _model_file_inside(path: Path) -> Path:
    """Resolve a model file for inspection (directories -> main payload)."""
    if path.is_file():
        return path
    if path.is_dir():
        preferred = path / "model.safetensors"
        if preferred.is_file():
            return preferred
        for pattern in ("*.safetensors", "*.gguf"):
            hits = sorted(p for p in path.glob(pattern) if p.is_file())
            if hits:
                return hits[0]
    return path


def cmd_inspect(args) -> int:
    target = Path(args.target)
    registry = None
    try:
        if target.exists():
            info = inspect_model(_model_file_inside(target))
            info["path"] = str(target)
        else:
            registry = _registry(args.db)
            model = registry.get_model(args.target)
            if model is None:
                return _err(f"no such model path or registered alias/id: {args.target}")
            info = inspect_model(_model_file_inside(Path(model.canonical_path)))
            info.update({
                "path": model.canonical_path,
                "alias": model.alias,
                "model_id": model.model_id,
                "registered": True,
            })
    except InspectError as exc:
        return _err(f"inspection failed ({exc.code}): {exc}")
    except (OSError, ValueError) as exc:
        return _err(f"inspection failed: {exc}")
    _emit(info, as_json=True, human_lines=[json.dumps(info, indent=2, default=str)])
    return 0


def cmd_register(args) -> int:
    path = Path(args.path)
    if not path.exists():
        return _err(f"cannot register missing path: {path}")
    try:
        model = _registry(args.db).register_model(str(path), alias=args.alias)
    except (OSError, ValueError, sqlite3.Error) as exc:
        return _err(f"registration failed: {exc}")
    payload = asdict(model)
    lines = [f"registered alias={model.alias} id={model.model_id} "
             f"format={model.model_format} path={model.canonical_path}"]
    _emit(payload, as_json=args.json, human_lines=lines)
    return 0


def cmd_unregister(args) -> int:
    try:
        removed = _registry(args.db).unregister_model(args.target)
    except (OSError, ValueError) as exc:
        return _err(f"unregister failed: {exc}")
    if not removed:
        print(f"not found: {args.target}", file=sys.stderr)
        return 1
    _emit({"unregistered": args.target}, as_json=args.json,
          human_lines=[f"unregistered {args.target} (source files untouched)"])
    return 0


def _ram_bytes_total() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))  # type: ignore[attr-defined]
    except (AttributeError, OSError, ValueError):
        pass
    # Windows fallback: MEMORYSTATUSEX via kernel32.
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return int(status.ullTotalPhys)
    except Exception:
        pass
    return 0


def _vram_bytes_total() -> int:
    try:
        import torch  # noqa: PLC0415 - optional probe, cached by caller
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        pass
    return 0


def build_server(host: str, port: int, db_path: str | None = None,
                 max_body_bytes: int = 1024 * 1024):
    """Build the CLI-managed ATLAS server (READY lifecycle + rich metrics).

    The metrics provider reports registered-model count (live from the
    registry), CPU count, total RAM, total VRAM (0 without CUDA), and
    the server's in-flight request count - everything `atlas status`
    displays straight from `/metrics`.
    """
    from atlas.api.server import create_server  # noqa: PLC0415 - avoids import cycles at CLI load

    lifecycle = LifecycleState()
    lifecycle.initialize()
    lifecycle.ready()
    registry = _registry(db_path)
    holder: dict = {}
    vram_cache: dict = {}

    def provider() -> dict[str, float]:
        server = holder.get("server")
        try:
            registered = len(registry.list_models())
        except Exception:
            registered = -1
        if "vram" not in vram_cache:
            vram_cache["vram"] = _vram_bytes_total()
        return {
            "atlas_registered_models": float(registered),
            "atlas_cpu_count": float(os.cpu_count() or 0),
            "atlas_ram_bytes_total": float(_ram_bytes_total()),
            "atlas_vram_bytes_total": float(vram_cache["vram"]),
            "atlas_active_requests": float(server.active_requests) if server is not None else 0.0,
        }

    server = create_server(host, port, runtime_state=lifecycle,
                           max_body_bytes=max_body_bytes, metrics_provider=provider)
    holder["server"] = server
    return server, lifecycle


def cmd_serve(args) -> int:
    server, _lifecycle = build_server(args.host, args.port, db_path=args.db,
                                      max_body_bytes=args.max_body_bytes)
    bound_host, bound_port = server.server_address[:2]
    print(f"atlas serve listening on http://{bound_host}:{bound_port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _parse_metrics_text(text: str) -> dict[str, float]:
    """Parse Prometheus exposition into {gauge: value}; labelled counter
    series (atlas_requests_total{...}) are summed under their bare name."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        labelled = "{" in line
        if labelled:
            name, _, tail = line.partition("}")
            value_text = tail.strip()
        else:
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            name, value_text = parts[0], parts[1].strip()
        try:
            value = float(value_text.split()[0])
        except (ValueError, IndexError):
            continue
        name = name.strip()
        if labelled and name in out:
            out[name] += value  # sum labelled series
        else:
            out[name] = value
    return out


def _fetch_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _fetch_text(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8")


def collect_status(host: str, port: int, timeout: float = 5.0) -> dict:
    """Query a running server's /health, /ready, and /metrics."""
    base = f"http://{host}:{port}"
    _, health = _fetch_json(f"{base}/health", timeout)
    try:
        _, ready_body = _fetch_json(f"{base}/ready", timeout)
    except urllib.error.HTTPError as exc:  # 503 when not READY is data, not failure
        ready_body = json.loads(exc.read().decode("utf-8"))
    _, metrics_text = _fetch_text(f"{base}/metrics", timeout)
    metrics = _parse_metrics_text(metrics_text)
    return {
        "url": base,
        "health": health,
        "ready": ready_body,
        "metrics": metrics,
        "loaded_models": int(metrics.get("atlas_registered_models", -1)),
        "devices": {
            "cpu_count": int(metrics.get("atlas_cpu_count", 0)),
            "ram_bytes_total": int(metrics.get("atlas_ram_bytes_total", 0)),
            "vram_bytes_total": int(metrics.get("atlas_vram_bytes_total", 0)),
        },
        "active_requests": int(metrics.get("atlas_active_requests", 0)),
    }


def cmd_status(args) -> int:
    try:
        payload = collect_status(args.host, args.port, timeout=args.timeout)
    except (OSError, ValueError) as exc:
        return _err(f"status: server unreachable at http://{args.host}:{args.port}: {exc}")
    m = payload["metrics"]
    lines = [
        f"server url={payload['url']} state={payload['health'].get('state')} ready={payload['ready'].get('ready')}",
        f"models registered={payload['loaded_models']}",
        f"devices cpu={payload['devices']['cpu_count']} ram_bytes={payload['devices']['ram_bytes_total']} "
        f"vram_bytes={payload['devices']['vram_bytes_total']}",
        f"requests active={payload['active_requests']} total={int(m.get('atlas_requests_total', 0))} "
        f"uptime_s={m.get('atlas_uptime_seconds', 0)}",
    ]
    _emit(payload, as_json=args.json, human_lines=lines)
    return 0


def cmd_list(args) -> int:
    try:
        models = _registry(args.db).list_models()
    except (OSError, ValueError) as exc:
        return _err(f"list failed: {exc}")
    payload = [asdict(m) for m in models]
    lines = [f"{m.alias}\t{m.model_id}\t{m.model_format}\t{m.canonical_path}" for m in models] \
        or ["no registered models"]
    _emit(payload, as_json=args.json, human_lines=lines)
    return 0


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="atlas",
        description="ATLAS CLI: manage model references without loading weights")
    ap.add_argument("--db", default=None,
                    help="registry SQLite path (default: atlas package registry DB)")
    sub = ap.add_subparsers(dest="command", required=True)

    json_parent = argparse.ArgumentParser(add_help=False)
    json_parent.add_argument("--json", action="store_true", help="emit JSON")

    p = sub.add_parser("discover", parents=[json_parent], help="scan roots for models")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("inspect", parents=[json_parent],
                       help="inspect a model path or registered alias/id (header only)")
    p.add_argument("target")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("register", parents=[json_parent], help="register a model reference")
    p.add_argument("path")
    p.add_argument("--alias", default=None)
    p.set_defaults(func=cmd_register)

    p = sub.add_parser("unregister", parents=[json_parent],
                       help="remove a registry entry by alias or id (files untouched)")
    p.add_argument("target")
    p.set_defaults(func=cmd_unregister)

    p = sub.add_parser("list", parents=[json_parent], help="list registered models")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("serve", parents=[json_parent],
                       help="launch the local ATLAS HTTP server (loopback by default)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-body-bytes", type=int, default=1024 * 1024)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("status", parents=[json_parent],
                       help="show live server status (matches /metrics)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--timeout", type=float, default=5.0)
    p.set_defaults(func=cmd_status)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
