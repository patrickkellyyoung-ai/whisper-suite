"""WHISP-207: Arrow lambdas, lexical closures & partial pipes."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Sequence


class Closure:
    """Lexical closure capturing an environment snapshot."""

    def __init__(
        self,
        params: Sequence[str],
        body_fn: Callable[[Dict[str, Any]], Any],
        captured_env: Dict[str, Any] | None = None,
    ) -> None:
        self.params = list(params)
        self.body_fn = body_fn
        self.captured_env = dict(captured_env or {})

    def __call__(self, *args: Any) -> Any:
        if len(args) != len(self.params):
            raise TypeError(f"Expected {len(self.params)} arguments, got {len(args)}")
        local_env = dict(self.captured_env)
        for name, val in zip(self.params, args):
            local_env[name] = val
        return self.body_fn(local_env)


def pipe(value: Any, *stages: Callable[[Any], Any]) -> Any:
    """Evaluate chained `|>` pipeline stages left-to-right."""
    cur = value
    for stage in stages:
        cur = stage(cur)
    return cur


def partial_pipe(fn: Callable[..., Any], *bound_args: Any) -> Callable[[Any], Any]:
    """Create a unary pipeline stage with trailing/bound arguments."""
    return lambda x: fn(x, *bound_args)
