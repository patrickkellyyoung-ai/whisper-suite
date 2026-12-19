"""Ownership & move-checker v2 (use-after-move & double-free) for Whisper (.wh)."""
from __future__ import annotations


class OwnershipError(Exception):
    """Raised on use-after-move or double-free of an owned resource."""


class OwnershipChecker:
    """Enforce move semantics on owned resource handles."""

    def __init__(self) -> None:
        self._states: dict[str, str] = {}  # var -> 'LIVE' | 'MOVED' | 'FREED'

    def declare_owned(self, name: str) -> None:
        self._states[name] = "LIVE"

    def use(self, name: str) -> None:
        state = self._states.get(name)
        if state is None:
            raise OwnershipError(f"Undeclared variable: {name}")
        if state == "MOVED":
            raise OwnershipError(f"Use after move: {name}")
        if state == "FREED":
            raise OwnershipError(f"Use after free: {name}")

    def move(self, src: str, dst: str) -> None:
        self.use(src)
        self._states[src] = "MOVED"
        self._states[dst] = "LIVE"

    def clone(self, src: str, dst: str) -> None:
        self.use(src)
        self._states[dst] = "LIVE"

    def free(self, name: str) -> None:
        state = self._states.get(name)
        if state == "FREED":
            raise OwnershipError(f"Double free: {name}")
        self.use(name)
        self._states[name] = "FREED"


def main() -> int:
    chk = OwnershipChecker()
    chk.declare_owned("buf")
    chk.clone("buf", "buf_copy")
    chk.use("buf")
    chk.move("buf", "buf2")
    try:
        chk.use("buf")
        raise AssertionError("Expected OwnershipError on use-after-move")
    except OwnershipError:
        pass
    chk.free("buf2")
    try:
        chk.free("buf2")
        raise AssertionError("Expected OwnershipError on double-free")
    except OwnershipError:
        pass
    print("WHISP_226_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
