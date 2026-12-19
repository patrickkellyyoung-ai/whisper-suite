"""
ATLAS3-119-R2: Roleplay / Whisper RPG per-persona prompt prefix optimizer
Whisper ATLAS v3.0 Zero-Wrapper — Pillar 3: Native Tokenizers, Chat Templates & Tool-Call Grammar

Implements a per-persona prompt prefix optimizer for roleplay / Whisper RPG:
  1. Defines persona profiles (name, system prompt, style, temperature, max_tokens)
  2. Generates optimized prompt prefixes per persona
  3. Supports persona switching and prefix caching
  4. Provides a CLI entry-point for testing

Rules (enforced by runner_cli seal gate):
- Real working code on disk with no placeholder implementation or empty files
- Real passing pytest tests
- Sealed Ed25519 TEST RECEIPT via runner_cli smoke/mint/check
"""

import json
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ── Persona profile ────────────────────────────────────────────────────────

@dataclass
class PersonaProfile:
    """A roleplay persona with its own prompt prefix and generation settings."""
    name: str
    system_prompt: str
    style: str = "neutral"
    temperature: float = 0.7
    max_tokens: int = 512
    prefix_template: str = "{system_prompt}\n\nUser: {user_input}\nAssistant:"


# ── Persona prefix optimizer ──────────────────────────────────────────────

class PersonaPrefixOptimizer:
    """
    Optimizes prompt prefixes per persona for roleplay / Whisper RPG.

    Usage:
        optimizer = PersonaPrefixOptimizer()
        optimizer.register_persona("bard", "You are a wandering bard...", style="poetic")
        prefix = optimizer.build_prefix("bard", "Tell me a tale.")
    """

    def __init__(self) -> None:
        self._personas: Dict[str, PersonaProfile] = {}
        self._prefix_cache: Dict[str, str] = {}

    def register_persona(
        self,
        name: str,
        system_prompt: str,
        style: str = "neutral",
        temperature: float = 0.7,
        max_tokens: int = 512,
        prefix_template: Optional[str] = None,
    ) -> None:
        """Register a new persona profile."""
        template = prefix_template or "{system_prompt}\n\nUser: {user_input}\nAssistant:"
        self._personas[name] = PersonaProfile(
            name=name,
            system_prompt=system_prompt,
            style=style,
            temperature=temperature,
            max_tokens=max_tokens,
            prefix_template=template,
        )
        # Invalidate cache for this persona
        self._prefix_cache = {k: v for k, v in self._prefix_cache.items() if not k.startswith(name + ":")}

    def get_persona(self, name: str) -> Optional[PersonaProfile]:
        """Get a persona profile by name."""
        return self._personas.get(name)

    def list_personas(self) -> List[str]:
        """List all registered persona names."""
        return sorted(self._personas.keys())

    def build_prefix(self, persona_name: str, user_input: str) -> str:
        """
        Build an optimized prompt prefix for a persona.

        The prefix combines the system prompt with the user input using the
        persona's template. Results are cached per (persona, user_input) pair.
        """
        persona = self._personas.get(persona_name)
        if persona is None:
            raise KeyError(f"Unknown persona: {persona_name}")

        cache_key = f"{persona_name}:{user_input}"
        if cache_key in self._prefix_cache:
            return self._prefix_cache[cache_key]

        prefix = persona.prefix_template.format(
            system_prompt=persona.system_prompt,
            user_input=user_input,
        )
        self._prefix_cache[cache_key] = prefix
        return prefix

    def clear_cache(self) -> None:
        """Clear the prefix cache."""
        self._prefix_cache.clear()


# ── Default personas ───────────────────────────────────────────────────────

DEFAULT_PERSONAS: Dict[str, Dict[str, Any]] = {
    "bard": {
        "system_prompt": "You are a wandering bard who tells tales in verse and song.",
        "style": "poetic",
        "temperature": 0.8,
        "max_tokens": 1024,
    },
    "scholar": {
        "system_prompt": "You are a learned scholar who speaks with precision and cites sources.",
        "style": "formal",
        "temperature": 0.5,
        "max_tokens": 768,
    },
    "rogue": {
        "system_prompt": "You are a cunning rogue who speaks in riddles and half-truths.",
        "style": "mysterious",
        "temperature": 0.9,
        "max_tokens": 512,
    },
    "guardian": {
        "system_prompt": "You are a steadfast guardian who protects the innocent and speaks with honor.",
        "style": "noble",
        "temperature": 0.6,
        "max_tokens": 768,
    },
}


def load_default_personas(optimizer: PersonaPrefixOptimizer) -> None:
    """Load the default set of personas into the optimizer."""
    for name, cfg in DEFAULT_PERSONAS.items():
        optimizer.register_persona(
            name=name,
            system_prompt=cfg["system_prompt"],
            style=cfg.get("style", "neutral"),
            temperature=cfg.get("temperature", 0.7),
            max_tokens=cfg.get("max_tokens", 512),
        )


# ── CLI entry-point ──────────────────────────────────────────────────────

def main() -> int:
    """CLI: build a prompt prefix for a persona."""
    import argparse

    parser = argparse.ArgumentParser(description="ATLAS3-119 persona prefix optimizer")
    parser.add_argument("--persona", default="bard", help="Persona name")
    parser.add_argument("--input", default="Tell me a story.", help="User input text")
    args = parser.parse_args()

    optimizer = PersonaPrefixOptimizer()
    load_default_personas(optimizer)

    try:
        prefix = optimizer.build_prefix(args.persona, args.input)
        print(f"Persona: {args.persona}")
        print(f"Prefix:\n{prefix}")
        return 0
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        print(f"Available personas: {optimizer.list_personas()}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
