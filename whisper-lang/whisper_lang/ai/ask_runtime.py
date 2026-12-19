"""WHISP-341: First-class `ask "prompt"` expression in Whisper runtime."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass(frozen=True)
class AskResponse:
    ok: bool
    text: str
    model: str
    error: Optional[str] = None


class AskRuntime:
    """Evaluates `ask "prompt"` expressions via configured provider or local offline handler."""

    def __init__(
        self,
        handler: Optional[Callable[[str, Dict[str, Any]], str]] = None,
        endpoint: Optional[str] = None,
        model: str = "whisper-default",
    ) -> None:
        self.handler = handler
        self.endpoint = endpoint
        self.model = model

    def ask(self, prompt: str, **options: Any) -> AskResponse:
        if not isinstance(prompt, str) or not prompt.strip():
            return AskResponse(ok=False, text="", model=self.model, error="Empty prompt")
        if self.handler is not None:
            try:
                reply = self.handler(prompt, options)
                return AskResponse(ok=True, text=str(reply), model=self.model)
            except Exception as exc:
                return AskResponse(ok=False, text="", model=self.model, error=str(exc))
        if self.endpoint:
            payload = json.dumps({"prompt": prompt, "model": self.model, **options}).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    return AskResponse(ok=True, text=str(body.get("text", "")), model=self.model)
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                return AskResponse(ok=False, text="", model=self.model, error=str(exc))
        return AskResponse(ok=False, text="", model=self.model, error="No AI provider configured")
