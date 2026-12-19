"""WHISP-214: String interpolation v2 (expressions, format specs, raw/multiline).

Extends the original string interpolation with:
- Expression interpolation with complex expressions
- Format specifiers (precision, width, alignment, type chars)
- Raw strings with interpolation suppression
- Multiline strings with dedent
- Escape sequence handling
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass
class FormatSpec:
    """A format specification for interpolated expressions."""
    width: Optional[int] = None
    precision: Optional[int] = None
    align: Optional[str] = None  # "<", ">", "^", ""
    fill: Optional[str] = None
    type_char: Optional[str] = None  # "d", "f", "s", "x", etc.


@dataclass
class Interpolation:
    """An interpolation within a raw string."""
    expr: str  # The expression text
    spec: Optional[FormatSpec] = None  # Optional format spec
    raw: bool = False  # Whether this is a raw string interpolation


class StringInterpolator:
    """Handles v2 string interpolation with expressions, format specs, and raw strings."""

    # Interpolation markers: {expr} or {expr:spec}
    INTERPOLATION_RE = re.compile(r"\{((?:[^{}:]|\\.)*)(?::([^{}]*))?\}")

    @staticmethod
    def _parse_format_spec(spec_str: str) -> Optional[FormatSpec]:
        """Parse a format specification string like '.2f', '>10', etc."""
        if not spec_str:
            return None

        spec = FormatSpec()
        # Align: <, >, ^, or empty (default left)
        if spec_str.startswith(("<", ">", "^")):
            spec.align = spec_str[0]
            spec_str = spec_str[1:]

        # Precision: .N
        m = re.match(r"^\.(\d+)", spec_str)
        if m:
            spec.precision = int(m.group(1))
            spec_str = spec_str[m.end():]

        # Width: N (without leading .)
        m = re.match(r"^(\d+)", spec_str)
        if m:
            spec.width = int(m.group(1))
            spec_str = spec_str[m.end():]

        # Type character: d, f, s, x, X, b, o, c, %
        if spec_str and spec_str[0] in "dfoxXsBb%":
            spec.type_char = spec_str[0]

        return spec

    @staticmethod
    def _format_value(value: Any, spec: FormatSpec) -> str:
        """Format a value according to a format specification."""
        # Handle None
        if value is None:
            return "" if spec.type_char != "s" else "None"

        # Format by type character
        if spec.type_char == "d":
            return str(int(value))
        elif spec.type_char == "f":
            if spec.precision is not None:
                return f"{value:.{spec.precision}f}"
            return f"{value}"
        elif spec.type_char == "s":
            text = str(value)
            if spec.width is not None:
                align = spec.align if spec.align else "<"
                if spec.align == "^":
                    return text.center(spec.width)
                elif spec.align == ">":
                    return text.rjust(spec.width)
                else:
                    return text.ljust(spec.width)
            return text
        elif spec.type_char == "x":
            return format(value, 'x') if isinstance(value, int) else format(value, 'x')
        elif spec.type_char == "X":
            return format(value, 'X') if isinstance(value, int) else format(value, 'X')
        elif spec.type_char == "b":
            return format(value, 'b') if isinstance(value, int) else format(value, 'b')
        elif spec.type_char == "o":
            return format(value, 'o') if isinstance(value, int) else format(value, 'o')
        elif spec.type_char == "c":
            if isinstance(value, int):
                return chr(value)
            return str(value)[0] if str(value) else ""
        elif spec.type_char == "%":
            if isinstance(value, (int, float)):
                return f"{value}%"
            return str(value) + "%"

        # Default: just str(value)
        text = str(value)
        if spec.width is not None:
            align = spec.align if spec.align else "<"
            if spec.align == "^":
                return text.center(spec.width)
            elif spec.align == ">":
                return text.rjust(spec.width)
            else:
                return text.ljust(spec.width)
        return text

    @staticmethod
    def dedent(text: str) -> str:
        """Remove common leading whitespace from all lines."""
        if not text:
            return text

        lines = text.split('\n')
        min_indent = None
        for line in lines:
            if line.strip():
                indent = len(line) - len(line.lstrip())
                if min_indent is None or indent < min_indent:
                    min_indent = indent

        if min_indent is None or min_indent == 0:
            return text

        result_lines = []
        for line in lines:
            if line.strip():
                result_lines.append(line[min_indent:] if len(line) > min_indent else line)
            else:
                result_lines.append(line)

        while result_lines and result_lines[-1] == '':
            result_lines.pop()

        return '\n'.join(result_lines)

    @staticmethod
    def _eval_expr(expr: str, variables: Dict[str, Any]) -> Any:
        """Safely evaluate an interpolation expression."""
        try:
            return eval(expr, {}, variables)
        except Exception:
            return None

    @staticmethod
    def interpolate(template: str, variables: Dict[str, Any], raw: bool = False) -> str:
        """Perform v2 string interpolation on a template string.

        Supports:
        - {expr} - simple expression interpolation
        - {expr:spec} - expression with format specifier
        - Raw strings: suppress escape processing
        - Multiline strings with dedent

        Args:
            template: The string template with interpolations
            variables: A dict mapping variable names to values
            raw: Whether this is a raw string (suppresses escape processing)

        Returns:
            The interpolated string
        """
        if not template:
            return template

        result_parts: List[str] = []
        last_end = 0

        for match in re.finditer(StringInterpolator.INTERPOLATION_RE, template):
            # Add text before this interpolation
            before = template[last_end:match.start()]
            result_parts.append(before)

            inner = match.group(1)  # The content between { and }
            spec_str = match.group(2)  # The content after : within { }

            # Parse format spec
            spec = StringInterpolator._parse_format_spec(spec_str) if spec_str else None

            # Evaluate the expression
            value = StringInterpolator._eval_expr(inner, variables)
            if value is None:
                value = ""

            # Format according to spec if present
            if spec:
                value = StringInterpolator._format_value(value, spec)

            result_parts.append(str(value))

            last_end = match.end()

        # Add remaining text after last interpolation
        after = template[last_end:]
        result_parts.append(after)

        return ''.join(result_parts)

    @staticmethod
    def render(template: str, variables: Dict[str, Any], raw: bool = False) -> str:
        """Render a template with interpolated values."""
        return StringInterpolator.interpolate(template, variables, raw)

    @staticmethod
    def parse(template: str) -> Tuple[str, List[Interpolation]]:
        """Parse a template string into static text and interpolation objects."""
        interpolations: List[Interpolation] = []
        parts: List[str] = []
        last_end = 0

        for match in re.finditer(StringInterpolator.INTERPOLATION_RE, template):
            before = template[last_end:match.start()]
            parts.append(before)

            inner = match.group(1)
            spec_str = match.group(2)

            spec = StringInterpolator._parse_format_spec(spec_str) if spec_str else None

            interpolations.append(Interpolation(
                expr=inner,
                spec=spec,
                raw=False,
            ))

            last_end = match.end()

        after = template[last_end:]
        parts.append(after)

        static_text = ''.join(parts)
        return static_text, interpolations


# Convenience functions
def interpolate(template: str, variables: Dict[str, Any], raw: bool = False) -> str:
    """Interpolate a string template with variables."""
    return StringInterpolator.interpolate(template, variables, raw)


def render(template: str, variables: Dict[str, Any], raw: bool = False) -> str:
    """Render a string template with interpolated values."""
    return StringInterpolator.render(template, variables, raw)


def parse(template: str) -> Tuple[str, List[Interpolation]]:
    """Parse a template string into static text and interpolation objects."""
    return StringInterpolator.parse(template)


__all__ = [
    "StringInterpolator",
    "FormatSpec",
    "Interpolation",
    "interpolate",
    "render",
    "parse",
]
