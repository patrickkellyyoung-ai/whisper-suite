"""WHISP-496: CLI subcommand `whisper serve` wiring in `whisper_lang/cli/main.py`.

Wires the `serve` subcommand into the Whisper CLI so users can run
`whisper serve <file.wh>` to start a local web server hosting their
Whisper web app. Integrates with the existing web serve engine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_serve(args: argparse.Namespace) -> int:
    """Handle the `whisper serve` subcommand.

    Starts a local web server for a Whisper web app file.
    """
    source = Path(args.file)
    if not source.exists():
        print(f"whisper serve: file not found: {source}", file=sys.stderr)
        return 1

    port = args.port
    host = args.host

    try:
        from whisper_lang.web.serve_engine import serve_file
    except ImportError as exc:
        print(f"whisper serve: web engine unavailable: {exc}", file=sys.stderr)
        return 1

    print(f"whisper serve: serving {source} at http://{host}:{port}")
    try:
        serve_file(source, host=host, port=port)
    except KeyboardInterrupt:
        print("\nwhisper serve: stopped")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"whisper serve: error: {exc}", file=sys.stderr)
        return 1
    return 0


def add_serve_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Add the `serve` subcommand to the CLI argument parser."""
    p = subparsers.add_parser(
        "serve",
        help="start a local web server for a Whisper web app",
    )
    p.add_argument("file", help="Whisper web app file (.wh) to serve")
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="host to bind (default: 127.0.0.1)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=8080,
        help="port to listen on (default: 8080)",
    )
    p.set_defaults(func=cmd_serve)


__all__ = ["cmd_serve", "add_serve_subparser"]
