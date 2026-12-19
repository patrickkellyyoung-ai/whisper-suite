"""CLI entrypoint for Whisper APEX (`python -m apex` / `apex`)."""
from __future__ import annotations

import shutil
import subprocess
import sys

from apex import __version__


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("Whisper APEX — Universal Autonomous AI Agent")
        print("Commands:")
        print("  apex serve [--host 127.0.0.1] [--port 11436]   Start APEX Studio server")
        print("  apex window [URL]                              Open APEX Studio in its own app window")
        print("  apex v2-status                                 Show APEX v2.0 Studio pillar status")
        print("  apex cli-v2 [ARGS...]                          Run APEX v2.0 Studio CLI")
        print("  apex --version                                 Print version")
        return 0
    if args[0] == "--version":
        print(f"apex {__version__}")
        return 0
    if args[0] == "v2-status":
        import json
        from apex.studio_v2 import ApexStudioV2
        print(json.dumps(ApexStudioV2().status(), indent=2))
        return 0
    if args[0] == "cli-v2":
        from apex.multimodal.cli_v2 import main as cli_v2_main
        return int(cli_v2_main(args[1:]) or 0)
    if args[0] == "serve":
        from apex.server.app import main as serve_main
        return serve_main(args[1:])
    if args[0] == "window":
        url = args[1] if len(args) > 1 else "http://127.0.0.1:11436/"
        browser = shutil.which("msedge") or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        subprocess.Popen([browser, f"--app={url}", "--window-size=1360,860"])
        return 0
    print(f"Unknown command: {args[0]}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
