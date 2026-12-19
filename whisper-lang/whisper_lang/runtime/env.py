"""Owned argv/environment snapshots and portable, explicit process exit status."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import os
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class RuntimeEnvironmentError(ValueError):
    pass


def validate_exit_code(code: int) -> int:
    if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 255:
        raise RuntimeEnvironmentError("exit code must be an integer from 0 through 255")
    return code


class RuntimeExit(SystemExit):
    def __init__(self, code: int = 0):
        super().__init__(validate_exit_code(code))
        self.output: tuple[str, ...] = ()


def exit_program(code: int = 0) -> None:
    raise RuntimeExit(code)


@dataclass(frozen=True)
class RuntimeEnvironment:
    argv: tuple[str, ...]
    environ: Mapping[str, str] = field(repr=False)
    program_name: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.argv, (str, bytes)) or any(not isinstance(arg, str) or "\0" in arg for arg in self.argv):
            raise RuntimeEnvironmentError("argv must contain strings without NUL bytes")
        if not isinstance(self.environ, Mapping):
            raise RuntimeEnvironmentError("environment must be a string mapping")
        for name, value in self.environ.items():
            if not isinstance(name, str) or not name or "=" in name or "\0" in name:
                raise RuntimeEnvironmentError("environment names must be non-empty strings without '=' or NUL")
            if not isinstance(value, str) or "\0" in value:
                raise RuntimeEnvironmentError("environment values must be strings without NUL")
        if not isinstance(self.program_name, str) or "\0" in self.program_name:
            raise RuntimeEnvironmentError("program_name must be a string without NUL")
        object.__setattr__(self, "argv", tuple(self.argv))
        object.__setattr__(self, "environ", MappingProxyType(dict(self.environ)))

    @classmethod
    def from_process(
        cls, argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None,
        program_name: str | None = None,
    ) -> RuntimeEnvironment:
        args = sys.argv[1:] if argv is None else argv
        if isinstance(args, (str, bytes)):
            raise RuntimeEnvironmentError("argv must be a sequence of argument strings")
        return cls(tuple(args), os.environ if environ is None else environ,
                   sys.argv[0] if program_name is None else program_name)

    @property
    def argc(self) -> int:
        return len(self.argv)

    def getenv(self, name: str) -> str | None:
        if not isinstance(name, str) or not name or "=" in name or "\0" in name:
            raise RuntimeEnvironmentError("invalid environment variable name")
        if os.name == "nt":
            folded = name.upper()
            for key, value in self.environ.items():
                if key.upper() == folded:
                    return value
            return None
        return self.environ.get(name)

    def bindings(self) -> dict:
        return {"argv": list(self.argv), "argc": self.argc,
                "env": dict(self.environ), "program_name": self.program_name}


def main() -> int:
    import pytest

    code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" /
                           "test_whisp_078_env.py"), "-q", "-s"])
    if code == 0:
        print("WHISP-078 PASS: real .wh argv forwarding, environment snapshots and clean exit codes")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
