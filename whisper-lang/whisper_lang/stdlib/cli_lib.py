"""WHISP-303: std.cli — declarative flag & subcommand parser.

Whisper scripts declare their CLI in a few lines::

    cli = Parser("tool", flags=[Flag("verbose", short="v", type="bool",
                                     help="verbose output"),
                                Flag("count", short="n", type="int", default=1)])
    parsed = cli.parse(sys.argv[1:])   # parsed.values["count"]

Features: ``--flag value``, ``--flag=value``, short flags (including
combined bools like ``-abc`` and ``-n5``), bool flags with ``--no-flag``
negation, typed coercion (str/int/float/bool, ``choice=`` allow-lists),
required-flag and required-positional validation with actionable
messages, strict unknown-flag rejection, ``--`` end-of-options, nested
subcommands with inherited global flags, and auto-generated ``--help``
(``-h``/``--help`` anywhere raises :class:`HelpRequested` carrying the
help text, so scripts can print it and exit 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field


class CliError(ValueError):
    """Malformed command line (unknown flag, bad type, missing required)."""


class HelpRequested(Exception):
    def __init__(self, text: str):
        super().__init__(text)
        self.text = text


_TYPES = ("str", "int", "float", "bool")


@dataclass(frozen=True)
class Flag:
    name: str
    short: str | None = None
    type: str = "str"
    default: object = None
    required: bool = False
    help: str = ""
    choice: tuple | None = None

    def __post_init__(self):
        if self.type not in _TYPES:
            raise CliError(f"flag --{self.name}: unknown type {self.type!r}")
        if self.short is not None and (len(self.short) != 1 or self.short == "-"):
            raise CliError(f"flag --{self.name}: short must be one character")
        if self.required and self.default is not None:
            raise CliError(f"flag --{self.name}: required flags cannot have a default")


@dataclass(frozen=True)
class Positional:
    name: str
    type: str = "str"
    required: bool = True
    help: str = ""

    def __post_init__(self):
        if self.type not in _TYPES or self.type == "bool":
            raise CliError(f"positional {self.name}: unsupported type {self.type!r}")


@dataclass
class Parsed:
    command: str | None
    values: dict
    positionals: dict
    extra: list
    seen: set = field(default_factory=set)


@dataclass
class Parser:
    prog: str
    flags: list = field(default_factory=list)
    positionals: list = field(default_factory=list)
    commands: dict | None = None
    require_command: bool = False

    # -- declaration checks -------------------------------------------------
    def _check(self, flags, where=""):
        seen = {}
        for f in flags:
            if f.name in seen or f.name == "help":
                raise CliError(f"duplicate or reserved flag name --{f.name} {where}")
            seen[f.name] = f
            if f.short == "h":
                raise CliError(f"flag --{f.name}: short -h is reserved for help")
        shorts = [f.short for f in flags if f.short]
        if len(shorts) != len(set(shorts)):
            raise CliError(f"duplicate short flag {where}")

    # -- help rendering ------------------------------------------------------
    def _flag_line(self, f) -> str:
        short = f"-{f.short}, " if f.short else "    "
        type_note = "" if f.type == "str" else f" <{f.type.upper()}>"
        req = " (required)" if f.required else ""
        default = f" [default: {f.default!r}]" if f.default is not None else ""
        return f"  {short}--{f.name}{type_note}{req}{default}  {f.help}".rstrip()

    def format_help(self, command_path: str = "") -> str:
        prog = f"{self.prog} {command_path}".strip()
        lines = [f"usage: {prog} [options]"]
        if self.commands:
            lines[0] += " <command> [options]"
            lines += ["", "commands:"]
            for name, sub in self.commands.items():
                lines.append(f"  {name:<14} {sub.prog.split()[-1] if False else ''}".rstrip())
        lines += ["", "options:"]
        lines.append(self._flag_line(Flag("help", short="h", type="bool",
                                          help="show this help and exit")))
        for f in self.flags:
            lines.append(self._flag_line(f))
        if self.positionals:
            lines += ["", "arguments:"]
            for p in self.positionals:
                lines.append(f"  {p.name:<14} {p.help}".rstrip())
        return "\n".join(lines)

    # -- coercion -------------------------------------------------------------
    @staticmethod
    def _coerce(flag_name: str, type_name: str, raw: str, choice=None):
        try:
            if type_name == "int":
                value = int(raw, 0)
            elif type_name == "float":
                value = float(raw)
            else:
                value = raw
        except ValueError:
            raise CliError(f"--{flag_name}: expected {type_name}, got {raw!r}") from None
        if choice is not None and value not in choice:
            raise CliError(f"--{flag_name}: {value!r} not in choices {list(choice)}")
        return value

    # -- parsing ---------------------------------------------------------------
    def parse(self, argv: list) -> Parsed:
        argv = list(argv)
        self._check(self.flags)
        by_long = {f.name: f for f in self.flags}
        by_short = {f.short: f for f in self.flags if f.short}
        values = {f.name: (False if f.type == "bool" and f.default is None
                           else f.default) for f in self.flags}
        seen = set()
        positionals_raw: list[str] = []
        command_name, command = None, None
        i, end_of_options = 0, False
        while i < len(argv):
            tok = argv[i]
            if not end_of_options and tok == "--":
                end_of_options = True
                i += 1
                continue
            if not end_of_options and tok in ("-h", "--help"):
                raise HelpRequested(self.format_help(command_name or ""))
            if not end_of_options and self.commands and command is None \
                    and not tok.startswith("-"):
                if tok not in self.commands:
                    raise CliError(
                        f"unknown command {tok!r} for {self.prog}; "
                        f"choices: {', '.join(sorted(self.commands))}")
                command_name, command = tok, self.commands[tok]
                break  # remainder handled by sub-parser
            if not end_of_options and tok.startswith("--"):
                body = tok[2:]
                negated = body.startswith("no-") and body[3:] in by_long \
                    and by_long[body[3:]].type == "bool"
                name, eq, inline = body.partition("=")
                flag = by_long.get(body[3:]) if negated else by_long.get(name)
                if flag is None:
                    raise CliError(f"unknown flag --{name} (try --help)")
                if flag.type == "bool":
                    if eq:
                        raise CliError(f"--{flag.name} is a boolean flag; "
                                       f"use --{flag.name} or --no-{flag.name}")
                    values[flag.name] = not negated
                elif eq:
                    values[flag.name] = self._coerce(flag.name, flag.type, inline, flag.choice)
                else:
                    i += 1
                    if i >= len(argv):
                        raise CliError(f"--{flag.name} requires a value ({flag.type})")
                    values[flag.name] = self._coerce(flag.name, flag.type, argv[i], flag.choice)
                seen.add(flag.name)
                i += 1
                continue
            if not end_of_options and tok.startswith("-") and tok != "-":
                cluster = tok[1:]
                j = 0
                while j < len(cluster):
                    flag = by_short.get(cluster[j])
                    if flag is None:
                        raise CliError(f"unknown flag -{cluster[j]} (try --help)")
                    if flag.type == "bool":
                        values[flag.name] = True
                        seen.add(flag.name)
                        j += 1
                        continue
                    rest = cluster[j + 1:]
                    if rest.startswith("="):
                        rest = rest[1:]
                    if rest:
                        values[flag.name] = self._coerce(flag.name, flag.type, rest, flag.choice)
                    else:
                        i += 1
                        if i >= len(argv):
                            raise CliError(f"-{flag.short} (--{flag.name}) requires a value ({flag.type})")
                        values[flag.name] = self._coerce(flag.name, flag.type, argv[i], flag.choice)
                    seen.add(flag.name)
                    j = len(cluster)
                i += 1
                continue
            positionals_raw.append(tok)
            i += 1

        if command is not None:
            sub = command.parse(argv[i + 1:])
            merged = dict(values)
            # Command-local values win only when actually supplied at the
            # command level; otherwise globals/defaults stand.
            for f in command.flags:
                if f.name in sub.seen or f.name not in merged:
                    merged[f.name] = sub.values[f.name]
            return Parsed(command_name, merged, sub.positionals,
                          positionals_raw + sub.extra, seen | sub.seen)

        if self.commands and self.require_command and command_name is None:
            raise CliError(f"{self.prog}: a command is required "
                           f"(choices: {', '.join(sorted(self.commands))})")

        missing = [f"--{f.name}" for f in self.flags if f.required and f.name not in seen]
        if missing:
            raise CliError(f"missing required flag(s): {', '.join(missing)}")

        pos_values, extra = {}, []
        for idx, spec in enumerate(self.positionals):
            if idx < len(positionals_raw):
                pos_values[spec.name] = self._coerce(spec.name, spec.type,
                                                     positionals_raw[idx])
            elif spec.required:
                raise CliError(f"missing required argument: {spec.name}")
            else:
                pos_values[spec.name] = None
        extra = positionals_raw[len(self.positionals):]
        return Parsed(command_name, values, pos_values, extra, seen)
