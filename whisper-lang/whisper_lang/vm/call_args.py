"""WHISP-212: Default arguments, named arguments & variadic `*args` binding."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParamSpec:
    name: str
    has_default: bool = False
    default: Any = None
    is_variadic: bool = False


def parse_param_list(param_str: str) -> list[ParamSpec]:
    """Parse a parameter signature like 'a, b=10, *rest' into ParamSpec objects."""
    specs: list[ParamSpec] = []
    seen_default = False
    seen_variadic = False
    for raw in (p.strip() for p in param_str.split(",") if p.strip()):
        if raw.startswith("*"):
            if seen_variadic:
                raise SyntaxError("multiple variadic parameters are not allowed")
            name = raw[1:].strip()
            if not name:
                raise SyntaxError("variadic parameter requires a name")
            specs.append(ParamSpec(name=name, is_variadic=True))
            seen_variadic = True
        elif "=" in raw:
            name, default_expr = (part.strip() for part in raw.split("=", 1))
            default_val = ast.literal_eval(default_expr)
            specs.append(ParamSpec(name=name, has_default=True, default=default_val))
            seen_default = True
        else:
            if seen_default and not seen_variadic:
                raise SyntaxError(f"non-default argument '{raw}' follows default argument")
            specs.append(ParamSpec(name=raw))
    return specs


def bind_call_args(
    params: list[ParamSpec],
    pos_args: list[Any],
    kw_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind positional, keyword, default, and variadic `*args` to parameter names."""
    kw = dict(kw_args or {})
    bound: dict[str, Any] = {}

    regular = [p for p in params if not p.is_variadic]
    variadic = next((p for p in params if p.is_variadic), None)

    # 1. Bind positional arguments
    for idx, val in enumerate(pos_args):
        if idx < len(regular):
            bound[regular[idx].name] = val
        elif variadic is not None:
            bound.setdefault(variadic.name, []).append(val)
        else:
            raise TypeError(f"expected at most {len(regular)} positional arguments, got {len(pos_args)}")

    if variadic is not None:
        bound[variadic.name] = tuple(bound.get(variadic.name, ()))

    # 2. Bind keyword arguments
    param_map = {p.name: p for p in regular}
    for k, v in kw.items():
        if k not in param_map:
            raise TypeError(f"unexpected keyword argument '{k}'")
        if k in bound:
            raise TypeError(f"multiple values for argument '{k}'")
        bound[k] = v

    # 3. Fill defaults or raise on missing required
    for p in regular:
        if p.name not in bound:
            if p.has_default:
                bound[p.name] = p.default
            else:
                raise TypeError(f"missing required argument '{p.name}'")

    return bound
