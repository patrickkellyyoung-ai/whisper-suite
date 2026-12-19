"""GPU buffer ownership connected to Whisper's borrow and lexical drop planners."""
from __future__ import annotations

import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Generic, Iterator, Protocol, TypeVar

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.sema.borrows import BorrowChecker
from whisper_lang.sema.drop_scopes import DropScopePlanner


class DestroyableBuffer(Protocol):
    def destroy(self) -> None: ...


Buffer = TypeVar("Buffer", bound=DestroyableBuffer)


class GPUBufferScope(Generic[Buffer]):
    """Track named buffers, local loans, moves, and deterministic destruction."""

    def __init__(self) -> None:
        self._borrows = BorrowChecker()
        self._drops = DropScopePlanner()
        self._active: dict[str, Buffer] = {}
        self._depth = 0

    @contextmanager
    def scope(self) -> Iterator[GPUBufferScope[Buffer]]:
        self._depth += 1
        self._borrows.enter_scope()
        self._drops.enter_scope()
        reason = "error_unwind"
        try:
            yield self
            reason = "scope_exit"
        finally:
            drops = self._drops.exit_scope(reason)
            self._borrows.leave_scope()
            self._depth -= 1
            with ExitStack() as cleanup:
                # The planner is already LIFO; reverse when registering callbacks.
                for drop in reversed(drops):
                    cleanup.callback(self._active.pop(drop.var_name).destroy)

    def own(self, name: str, buffer: Buffer) -> None:
        if not self._depth:
            raise ValueError("GPU ownership requires an active lexical scope")
        if name in self._active or any(bound is buffer for bound in self._active.values()):
            raise ValueError(f"GPU buffer {name!r} already has an owner or aliases a live binding")
        self._borrows.declare(name, mutable=True)
        self._drops.register_owned(name)
        self._active[name] = buffer

    def _live(self, name: str) -> Buffer:
        if name not in self._active:
            raise ValueError(f"GPU buffer {name!r} is not live in this scope")
        return self._active[name]

    @contextmanager
    def borrow(self, name: str, *, mutable: bool = False) -> Iterator[Buffer]:
        """Lend a buffer to a dispatch; host code must not retain it afterward."""
        buffer = self._live(name)
        loan = self._borrows.borrow(name, mutable=mutable)
        try:
            yield buffer
        finally:
            self._borrows.release(loan)

    def move(self, name: str) -> Buffer:
        """Transfer ownership out to the caller; a moved buffer is not dropped."""
        buffer = self._live(name)
        self._borrows.assign(name)
        self._drops.mark_moved(name)
        del self._active[name]
        return buffer


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_017_gpu_raii.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-017-R2 GPU RAII PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
