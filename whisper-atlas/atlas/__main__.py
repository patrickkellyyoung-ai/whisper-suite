"""``python -m atlas`` / the ``atlas`` command.

Subcommands:
    atlas --help | --version
    atlas serve [--host 127.0.0.1] [--port 11435] [--db PATH]
    atlas detect  PATH            identify GGUF / safetensors / sharded safetensors
    atlas inspect PATH [--json]   tensor count, dtypes, bytes, per-tensor fingerprint
    atlas discover PATHS...       scan directories for models without loading weights
    atlas register PATH [--alias] register an existing model by reference (zero-copy)
    atlas unregister ALIAS        remove registry entry (original files untouched)
    atlas list                    list registered models
    atlas status                  show live runtime/hardware status
    atlas chat [ARGS...]          interactive terminal chat
    atlas compress PATH --output PATH  lossless BF16 Safetensors archive
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from typing import Optional, Sequence

import atlas

_CLI_MAIN_CMDS = {"discover", "register", "unregister", "list", "status"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="atlas", description="Whisper ATLAS - local model inference engine")
    p.add_argument("--version", action="version", version=f"atlas {atlas.__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND")

    sv = sub.add_parser("serve", help="start the unified Whisper ATLAS HTTP server & Web Dashboard")
    sv.add_argument("args", nargs=argparse.REMAINDER)

    d = sub.add_parser("detect", help="identify a model path (GGUF / safetensors / sharded)")
    d.add_argument("path")

    i = sub.add_parser("inspect", help="list tensors, dtypes and sizes of a model path")
    i.add_argument("path")
    i.add_argument("--json", action="store_true", help="emit the full report as JSON")

    c = sub.add_parser("chat", help="interactive terminal chat (needs the chat client module)")
    c.add_argument("args", nargs=argparse.REMAINDER)

    compression = sub.add_parser("compress", help="lossless BF16 Safetensors compression/decompression")
    compression.add_argument("args", nargs=argparse.REMAINDER)

    silicon = sub.add_parser("silicon", help="select and verify a live compute backend")
    # Backend-specific options are parsed by cli_backends.main only when the
    # silicon command is invoked. Building generic help/version must not import
    # optional PyTorch/CUDA modules.
    silicon.add_argument("args", nargs=argparse.REMAINDER)

    v3s = sub.add_parser("v3-status", help="show Whisper ATLAS v3.0 Zero-Wrapper native engine status")
    v3s.add_argument("args", nargs=argparse.REMAINDER)

    v3 = sub.add_parser("v3", help="run Whisper ATLAS v3.0 native CLI commands")
    v3.add_argument("args", nargs=argparse.REMAINDER)

    for name, help_text in (
        ("discover", "scan directories for GGUF / Safetensors models"),
        ("register", "register an existing model without copying weights"),
        ("unregister", "remove a model reference from the registry"),
        ("list", "list registered models"),
        ("status", "show runtime and hardware status"),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("args", nargs=argparse.REMAINDER)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv:
        cmd0 = raw_argv[0]
        if cmd0 == "compress":
            from atlas.silicon.cli_compress import main as compress_main
            return compress_main(raw_argv[1:])
        if cmd0 == "silicon":
            if len(raw_argv) > 1 and raw_argv[1] == "perf":
                from atlas.silicon.api_perf_toggles import main as perf_main
                return perf_main(raw_argv[2:])
            from atlas.silicon.cli_backends import main as silicon_main
            return silicon_main(raw_argv[1:])
        if cmd0 == "v3-status":
            from atlas.native import AtlasV3Engine
            from atlas.backends.registry import default_registry
            payload = AtlasV3Engine().status()
            payload["registered_backends"] = default_registry().names()
            print(json.dumps(payload, indent=2))
            return 0
        if cmd0 == "v3":
            from atlas.native.cutover.atlas_v3_cli import main as v3_cli_main
            return int(v3_cli_main(raw_argv[1:]) or 0)
        if cmd0 == "serve":
            from atlas.api.app import main as serve_main
            return int(serve_main(raw_argv[1:]) or 0)
        if cmd0 == "chat":
            if importlib.util.find_spec("atlas.cli.chat") is None:
                print("atlas chat: the chat client is not installed in this build", file=sys.stderr)
                return 2
            return int(importlib.import_module("atlas.cli.chat").main(raw_argv[1:]) or 0)
        if cmd0 in _CLI_MAIN_CMDS:
            from atlas.cli.main import main as cli_main
            return int(cli_main(raw_argv) or 0)
    parser = build_parser()
    ns = parser.parse_args(raw_argv)
    if ns.cmd is None:
        parser.print_help()
        return 0

    from atlas.errors import AtlasError
    from atlas.sources.factory import detect_source_kind, inspect_source, open_tensor_source
    try:
        if ns.cmd == "detect":
            print(detect_source_kind(ns.path).value)
            return 0
        with open_tensor_source(ns.path) as src:
            rep = inspect_source(src)
    except AtlasError as exc:
        print(f"atlas: {exc.code}: {exc.cause or exc.message}", file=sys.stderr)
        return 1
    if ns.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"format      : {rep['format']}")
        print(f"tensors     : {rep['tensor_count']}")
        print(f"total bytes : {rep['total_bytes']}")
        print(f"dtypes      : {', '.join(f'{k} x{v}' for k, v in rep['dtypes'].items())}")
        print(f"fingerprint : {rep['fingerprint']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
