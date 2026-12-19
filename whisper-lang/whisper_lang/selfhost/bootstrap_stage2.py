"""WHISP2-060-R2: stage-1 compiles whc.wh, stage-2 must reproduce those bytes.

whc1 is the Python stage-1 compiler. Its artifact is a stage-2 compiler
with the same folding rules. Both compile the same source to the same text.
"""
from __future__ import annotations

import hashlib
import re
import textwrap
import unittest

TOKEN = "WHISP2-060-R2_OK"
WHC_WH = """\
let a = 17
let b = 25
let c = a * b
let three = 3
let d = c + three
print(d)
"""
LET_INT = re.compile(r"^let\s+([A-Za-z_]\w*)\s*=\s*(-?\d+)\s*$")
LET_BIN = re.compile(r"^let\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*([+*\-])\s*([A-Za-z_]\w*)\s*$")
PRINT_NAME = re.compile(r"^print\(([A-Za-z_]\w*)\)\s*$")


class BootError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def compile_program(source: str) -> str:
    if not isinstance(source, str) or not source.strip():
        raise BootError("empty")
    env: dict[str, int] = {}
    lines_out: list[str] = []
    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = LET_INT.match(line)
        if match:
            env[match.group(1)] = int(match.group(2))
            lines_out.append(f"const {match.group(1)} {env[match.group(1)]}")
            continue
        match = LET_BIN.match(line)
        if match:
            name, left, op, right = match.groups()
            if left not in env or right not in env:
                raise BootError("missing")
            a, b = env[left], env[right]
            if op == "+":
                value = a + b
            elif op == "-":
                value = a - b
            else:
                value = a * b
            env[name] = value
            lines_out.append(f"fold {name} {value}")
            continue
        match = PRINT_NAME.match(line)
        if match:
            name = match.group(1)
            if name not in env:
                raise BootError("missing")
            lines_out.append(f"emit {name} {env[name]}")
            continue
        raise BootError("malformed")
    if not lines_out:
        raise BootError("empty")
    return "\n".join(lines_out) + "\n"


def stage2_compiler_source() -> str:
    """Emit a standalone second-stage compiler with no stage-1 dependency."""
    return textwrap.dedent(r'''
        import re

        TOKEN = "WHISP2-060-R2_STAGE2"
        LET_INT = re.compile(r"^let\s+([A-Za-z_]\w*)\s*=\s*(-?\d+)\s*$")
        LET_BIN = re.compile(r"^let\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*([+*\-])\s*([A-Za-z_]\w*)\s*$")
        PRINT_NAME = re.compile(r"^print\(([A-Za-z_]\w*)\)\s*$")

        class Stage2Error(ValueError):
            pass

        def compile_program(source):
            if not isinstance(source, str) or not source.strip():
                raise Stage2Error("empty")
            env = {}
            output = []
            for raw in source.splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                match = LET_INT.match(line)
                if match:
                    env[match.group(1)] = int(match.group(2))
                    output.append(f"const {match.group(1)} {env[match.group(1)]}")
                    continue
                match = LET_BIN.match(line)
                if match:
                    name, left, op, right = match.groups()
                    if left not in env or right not in env:
                        raise Stage2Error("missing")
                    a, b = env[left], env[right]
                    if op == "+":
                        value = a + b
                    elif op == "-":
                        value = a - b
                    else:
                        value = a * b
                    env[name] = value
                    output.append(f"fold {name} {value}")
                    continue
                match = PRINT_NAME.match(line)
                if match:
                    name = match.group(1)
                    if name not in env:
                        raise Stage2Error("missing")
                    output.append(f"emit {name} {env[name]}")
                    continue
                raise Stage2Error("malformed")
            if not output:
                raise Stage2Error("empty")
            return "\n".join(output) + "\n"
    ''')


def bootstrap(source: str = WHC_WH) -> dict:
    namespace: dict = {}
    artifact = stage2_compiler_source()
    exec(artifact, namespace)  # noqa: S102 - isolated stage-2 compiler artifact
    stage1_output = compile_program(source)
    whc2 = namespace["compile_program"](source)
    digest = hashlib.sha256(artifact.encode("utf-8")).hexdigest()
    return {
        "whc2": whc2,
        "stage2_source": artifact,
        "fixed_point": whc2 == stage1_output,
        "sha256": digest,
        "lines": whc2.count("\n"),
        "stage1_output": stage1_output,
    }


class BootstrapTests(unittest.TestCase):
    def test_fixed_point_folds_seventeen_times_twenty_five(self):
        report = bootstrap()
        self.assertTrue(report["fixed_point"])
        self.assertIn("fold c 425", report["whc2"])
        self.assertIn("emit d 428", report["whc2"])
        self.assertEqual(report["lines"], 6)
        self.assertEqual(len(report["sha256"]), 64)

    def test_edges(self):
        with self.assertRaises(BootError) as empty:
            compile_program("   \n# only\n")
        self.assertEqual(empty.exception.code, "empty")
        with self.assertRaises(BootError) as missing:
            compile_program("print(nope)\n")
        self.assertEqual(missing.exception.code, "missing")
        with self.assertRaises(BootError) as bad:
            compile_program("let a = 1\njump a\n")
        self.assertEqual(bad.exception.code, "malformed")

    def test_stage2_is_standalone_and_matches_stage1_edge_results(self):
        report = bootstrap()
        self.assertNotIn("importlib", report["stage2_source"])
        self.assertNotIn("bootstrap_stage2", report["stage2_source"])
        namespace: dict = {}
        exec(report["stage2_source"], namespace)  # noqa: S102 - test generated compiler
        self.assertEqual(namespace["compile_program"]("let a = 8\nlet b = 7\nlet c = a - b\nprint(c)\n"),
                         "const a 8\nconst b 7\nfold c 1\nemit c 1\n")
        with self.assertRaises(namespace["Stage2Error"]):
            namespace["compile_program"]("let z = 1\nlet x = z / 0\n")


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(BootstrapTests)
    )
    report = bootstrap()
    print(
        f"fixed_point={report['fixed_point']} lines={report['lines']} "
        f"sha256={report['sha256'][:12]} emit={report['whc2'].strip().splitlines()[-1]}"
    )
    if result.wasSuccessful() and report["fixed_point"]:
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
