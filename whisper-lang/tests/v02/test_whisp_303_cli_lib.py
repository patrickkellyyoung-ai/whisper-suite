"""WHISP-303 acceptance: flags, subcommands & missing-arg reporting."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.cli_lib import (  # noqa: E402
    CliError, Flag, HelpRequested, Parser, Positional,
)


def _tool():
    return Parser(
        "tool",
        flags=[Flag("verbose", short="v", type="bool", help="verbose output"),
               Flag("count", short="n", type="int", default=1),
               Flag("ratio", type="float", default=0.5),
               Flag("mode", default="fast", choice=("fast", "slow")),
               Flag("output", short="o", required=True, help="output file")],
        positionals=[Positional("input", required=False)],
    )


def test_flag_forms_and_types():
    p = _tool()
    r = p.parse(["-o", "out.txt", "--count=3", "-v", "--ratio", "2.5", "in.wh"])
    assert r.values == {"verbose": True, "count": 3, "ratio": 2.5,
                        "mode": "fast", "output": "out.txt"}
    assert r.positionals == {"input": "in.wh"} and r.extra == []
    r2 = p.parse(["--output=out.txt", "-n5", "--no-verbose"])
    assert r2.values["count"] == 5 and r2.values["verbose"] is False  # -n5 attached form
    r3 = p.parse(["-vo", "out.txt"])  # combined bools then value flag
    assert r3.values["verbose"] is True and r3.values["output"] == "out.txt"
    r4 = p.parse(["--output", "o", "--", "--not-a-flag"])
    assert r4.positionals["input"] == "--not-a-flag"  # -- terminator


def test_missing_and_bad_args_reported():
    p = _tool()
    with pytest.raises(CliError, match="missing required flag"):
        p.parse([])  # --output required
    with pytest.raises(CliError, match="expected int"):
        p.parse(["--output", "o", "--count", "three"])
    with pytest.raises(CliError, match="not in choices"):
        p.parse(["--output", "o", "--mode", "medium"])
    with pytest.raises(CliError, match="unknown flag"):
        p.parse(["--output", "o", "--bogus"])
    with pytest.raises(CliError, match="unknown flag"):
        p.parse(["--output", "o", "-z"])
    with pytest.raises(CliError, match="requires a value"):
        p.parse(["--output"])
    with pytest.raises(CliError, match="boolean flag"):
        p.parse(["--output", "o", "--verbose=yes"])
    strict = Parser("t", positionals=[Positional("src")])
    with pytest.raises(CliError, match="missing required argument"):
        strict.parse([])


def test_subcommands_with_global_flags():
    build = Parser("build", flags=[Flag("release", type="bool"),
                                   Flag("jobs", short="j", type="int", default=4)],
                   positionals=[Positional("target", required=False)])
    test = Parser("test", flags=[Flag("filter", default="")])
    root = Parser("tool", flags=[Flag("verbose", short="v", type="bool")],
                  commands={"build": build, "test": test}, require_command=True)
    r = root.parse(["-v", "build", "--release", "-j", "8", "app"])
    assert r.command == "build" and r.values["verbose"] is True
    assert r.values["release"] is True and r.values["jobs"] == 8
    assert r.positionals == {"target": "app"}
    r2 = root.parse(["build"])  # command defaults, global default stands
    assert r2.values["jobs"] == 4 and r2.values["verbose"] is False
    r3 = root.parse(["test", "--filter", "unit"])
    assert r3.command == "test" and r3.values["filter"] == "unit"
    with pytest.raises(CliError, match="unknown command"):
        root.parse(["frobnicate"])
    with pytest.raises(CliError, match="a command is required"):
        root.parse([])


def test_auto_help_text():
    p = _tool()
    with pytest.raises(HelpRequested) as caught:
        p.parse(["--help"])
    text = caught.value.text
    assert "usage: tool" in text and "--output" in text and "-h" in text
    assert "required" in text and "input" in text
    with pytest.raises(HelpRequested):
        p.parse(["-h"])
    root = Parser("tool", commands={"build": Parser("build")})
    with pytest.raises(HelpRequested) as caught2:
        root.parse(["--help"])
    assert "build" in caught2.value.text  # commands listed


def test_declaration_validation():
    with pytest.raises(CliError):
        Flag("bad", type="date")
    with pytest.raises(CliError):
        Flag("req", required=True, default="x")
    with pytest.raises(CliError):
        Parser("t", flags=[Flag("a"), Flag("a")]).parse([])


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: flags/subcommands parse; missing, bad-type, unknown & choice errors reported")
        print("WHISP-303 PASS: std.cli declarative flag & subcommand parser")
    raise SystemExit(rc)
