"""Shell completion scripts for the whisper CLI (WHISP-624).

``suggest`` returns the next words for a partial argv. ``render`` turns the
same command tree into a Bash, Zsh, or PowerShell completer.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

SHELLS = ("bash", "zsh", "powershell")

DEFAULT_TREE = {
    "whisper": {
        "run": ["--watch"],
        "build": ["--release", "--target"],
        "fmt": ["--check"],
        "test": ["--filter"],
        "pkg": {
            "add": [],
            "remove": [],
        },
        "repl": [],
    }
}


class CompletionError(ValueError):
    pass


def _words(node) -> list[str]:
    if isinstance(node, dict):
        return sorted(node)
    if isinstance(node, (list, tuple)):
        return sorted(str(item) for item in node)
    raise CompletionError("command tree nodes must be dicts or flag lists")


def suggest(argv: Sequence[str], tree: dict = None) -> list[str]:
    """Return completions for the last token. Earlier tokens select the node."""
    tree = DEFAULT_TREE if tree is None else tree
    if not argv:
        raise CompletionError("argv is empty")
    if not isinstance(tree, dict) or not tree:
        raise CompletionError("command tree is empty")
    root = argv[0]
    if root not in tree:
        return []
    node = tree[root]
    tokens = list(argv[1:])
    if not tokens:
        return _words(node)
    partial = tokens[-1]
    for token in tokens[:-1]:
        if not isinstance(node, dict) or token not in node:
            return []
        node = node[token]
    return [word for word in _words(node) if word.startswith(partial)]


def render(shell: str, tree: dict = None, program: str = "whisper") -> str:
    tree = DEFAULT_TREE if tree is None else tree
    shell = (shell or "").strip().lower()
    if shell not in SHELLS:
        raise CompletionError(f"shell must be one of {SHELLS}")
    if program not in tree or not isinstance(tree[program], dict):
        raise CompletionError(f"{program} is missing from the command tree")
    commands = tree[program]
    subcommands = " ".join(sorted(commands))
    if shell == "bash":
        lines = [
            f"_{program}_complete() {{",
            "  local cur prev",
            "  cur=\"${COMP_WORDS[COMP_CWORD]}\"",
            "  prev=\"${COMP_WORDS[COMP_CWORD-1]}\"",
            f"  local subs=\"{subcommands}\"",
            "  case \"$prev\" in",
        ]
        for name in sorted(commands):
            flags = _words(commands[name])
            choice = " ".join(flags) if flags else ""
            lines.append(f"    {name}) COMPREPLY=( $(compgen -W \"{choice}\" -- \"$cur\") ) ;;")
        lines.append(f"    *) COMPREPLY=( $(compgen -W \"$subs\" -- \"$cur\") ) ;;")
        lines.append("  esac")
        lines.append("}")
        lines.append(f"complete -F _{program}_complete {program}")
        return "\n".join(lines) + "\n"
    if shell == "zsh":
        lines = [f"#compdef {program}", f"_{program}() {{", "  local context state line", "  _arguments -C \\"]
        lines.append(f"    '1:command:({subcommands})' \\")
        for name in sorted(commands):
            flags = _words(commands[name])
            if flags:
                joined = " ".join(flags)
                lines.append(f"    '*::{name} flags:({joined})' \\")
        lines.append("    && return 0")
        lines.append("}")
        return "\n".join(lines) + "\n"
    lines = [
        f"Register-ArgumentCompleter -CommandName {program} -ScriptBlock {{",
        "  param($wordToComplete, $commandAst, $cursorPosition)",
        f"  $subs = @({', '.join(repr(name) for name in sorted(commands))})",
        "  $prev = if ($commandAst.CommandElements.Count -gt 1) { $commandAst.CommandElements[-2].ToString() } else { '' }",
        "  switch ($prev) {",
    ]
    for name in sorted(commands):
        flags = _words(commands[name])
        rendered = ", ".join(repr(flag) for flag in flags) or ""
        lines.append(f"    '{name}' {{ @({rendered}) | Where-Object {{ $_ -like \"$wordToComplete*\" }} }}")
    lines.append("    default { $subs | Where-Object { $_ -like \"$wordToComplete*\" } }")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _self_test() -> None:
    assert suggest(["whisper"]) == ["build", "fmt", "pkg", "repl", "run", "test"]
    assert suggest(["whisper", "b"]) == ["build"]
    assert suggest(["whisper", "build", "--"]) == ["--release", "--target"]
    assert suggest(["whisper", "pkg", ""]) == ["add", "remove"]
    bash = render("bash")
    zsh = render("zsh")
    ps = render("powershell")
    for script in (bash, zsh, ps):
        assert "build" in script and "fmt" in script and "--release" in script
    assert "complete -F _whisper_complete whisper" in bash
    assert script_has_zsh(zsh)
    assert "Register-ArgumentCompleter -CommandName whisper" in ps
    try:
        render("fish")
        raise AssertionError("an unknown shell must fail")
    except CompletionError:
        pass
    try:
        suggest([])
        raise AssertionError("an empty argv must fail")
    except CompletionError:
        pass
    print("WHISP_624_OK")


def script_has_zsh(text: str) -> bool:
    return text.startswith("#compdef whisper")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("completions.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
