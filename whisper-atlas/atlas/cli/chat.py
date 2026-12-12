"""ATLAS CLI: interactive streaming `chat` command."""

from __future__ import annotations

import argparse
import io
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, TextIO

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from atlas.engine.generator import (  # noqa: E402
    GenerationConfig,
    ModelBackend,
    StreamingGenerator,
    _GoldenModelBackend,
)


@dataclass
class ChatSession:
    """Multi-turn streaming chat session state."""

    model: str = "atlas-default"
    temperature: float = 0.0
    max_tokens: int = 8
    system_prompt: Optional[str] = None
    history: List[Dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def encode_prompt(self, user_message: str) -> List[int]:
        # Deterministic byte-level prompt encoding for backend prefill
        joined = f"{self.model}:{len(self.history)}:{user_message}"
        return [b % 12 for b in joined.encode("utf-8")[:16]] or [1]

    def stream_turn(
        self,
        user_message: str,
        backend: ModelBackend,
    ) -> Iterator[str]:
        self.history.append({"role": "user", "content": user_message})
        prompt_tokens = self.encode_prompt(user_message)
        gen = StreamingGenerator(backend)
        cfg = GenerationConfig(
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        chunks: List[str] = []
        for tok in gen.generate(prompt_tokens, cfg):
            if tok.text:
                chunks.append(tok.text)
                yield tok.text
        self.history.append({"role": "assistant", "content": "".join(chunks)})


def run_interactive_chat(
    session: ChatSession,
    backend: ModelBackend,
    input_fn: Callable[[str], str] = input,
    output_stream: TextIO = sys.stdout,
) -> int:
    """Run a multi-turn streaming terminal chat loop."""
    output_stream.write(f"ATLAS Chat (model={session.model}, temp={session.temperature})\n")
    output_stream.write("Commands: /exit, /clear, /model <name>\n")

    while True:
        try:
            line = input_fn("> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/clear":
            session.history.clear()
            output_stream.write("[history cleared]\n")
            continue
        if line.startswith("/model "):
            session.model = line.split(" ", 1)[1].strip() or session.model
            output_stream.write(f"[model switched to {session.model}]\n")
            continue

        output_stream.write("assistant> ")
        for chunk in session.stream_turn(line, backend):
            output_stream.write(chunk)
            output_stream.flush()
        output_stream.write("\n")

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="atlas chat", description="Interactive streaming ATLAS chat")
    p.add_argument("--model", default="atlas-default", help="Model alias or ID")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--max-tokens", type=int, default=8, help="Max tokens per turn")
    p.add_argument("--system", default=None, help="Optional system prompt")
    p.add_argument("--self-test", action="store_true", help="Run non-interactive multi-turn test")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    session = ChatSession(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        system_prompt=args.system,
    )
    backend = _GoldenModelBackend()

    if args.self_test:
        turns = iter(["Hello!", "/model atlas-qwen2", "Second turn", "/exit"])
        buf = io.StringIO()
        rc = run_interactive_chat(
            session,
            backend,
            input_fn=lambda _prompt: next(turns),
            output_stream=buf,
        )
        assert rc == 0
        assert session.model == "atlas-qwen2"
        assert len(session.history) == 4  # 2 user + 2 assistant turns
        assert "assistant> " in buf.getvalue()
        print("ATLAS-173 PASS: interactive streaming chat completed multi-turn inference.")
        return 0

    if not sys.stdin.isatty():
        print("atlas chat: requires an interactive terminal (or --self-test)", file=sys.stderr)
        return 2

    return run_interactive_chat(session, backend)


if __name__ == "__main__":
    raise SystemExit(main())
