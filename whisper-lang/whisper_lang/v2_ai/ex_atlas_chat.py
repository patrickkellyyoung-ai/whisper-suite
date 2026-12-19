"""Run the Whisper streaming chat example against a local ATLAS server."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Callable

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program

_PROGRAM = Path(__file__).with_name("streaming_chat.wh")
DEFAULT_ENDPOINT = "http://127.0.0.1:18950"


def stream_chat(
    model: str, prompt: str, emit: Callable[[str], None], *,
    endpoint: str = DEFAULT_ENDPOINT, timeout: float = 30,
) -> int:
    """Execute the Whisper chat loop; emit each fragment before reading the next."""
    if not model.strip() or not prompt.strip():
        raise ValueError("Both model and prompt are required")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be a positive finite duration")
    count, _, _ = run_whisper_program(_PROGRAM.read_text(encoding="utf-8"), source_path=_PROGRAM, extra_env={
        "endpoint": endpoint, "request_timeout": timeout, "model": model,
        "user_prompt": prompt, "emit_token": emit,
    })
    if type(count) is not int:
        raise RuntimeError("Whisper chat did not return a fragment count")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("prompt", nargs="?")
    if argv is None and len(sys.argv) == 1:
        import pytest

        tests = Path(__file__).with_name("test_whisp2_025_ex_atlas_chat.py")
        result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
        if result == pytest.ExitCode.OK:
            print("WHISP2-025-R2 ATLAS STREAMING CHAT PASSED")
        return int(result)
    args = parser.parse_args(argv)
    if not args.model or args.prompt is None:
        parser.error("--model and prompt are required")
    try:
        stream_chat(args.model, args.prompt, lambda text: print(text, end="", flush=True),
                    endpoint=args.endpoint, timeout=args.timeout)
    except (OSError, ValueError, WhisperRuntimeError) as exc:
        parser.exit(1, f"\nATLAS chat failed: {exc}\n")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
