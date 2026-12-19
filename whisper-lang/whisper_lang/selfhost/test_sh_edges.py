"""WHISP2-079: generic and closure compiler edge-case regression suite."""
from __future__ import annotations

import shutil
import uuid
import unittest
from pathlib import Path

from whisper_lang.codegen.native_closures import compile_and_run_rust, emit_closure, emit_pipe_chain, PipeStage
from whisper_lang.codegen.native_generics import emit_generic_fn, emit_generic_struct
from whisper_lang.frontend.fn_parser import parse_fn_decl, parse_lambda
from whisper_lang.frontend.trait_parser import GenericType, parse_generic_type, parse_trait
from whisper_lang.sema.generics_v2 import GenericRegistry, GenericStructDef, TraitBoundError

TOKEN = "WHISP2_079_R2_OK"


class GenericAndClosureRegressionTests(unittest.TestCase):
    def test_nested_generic_type_arguments_and_function_signature_round_trip(self):
        nested = parse_generic_type("Result<Map<String, Vec<Option<T>>>, Error>")
        self.assertIsInstance(nested, GenericType)
        self.assertEqual(nested.base, "Result")
        self.assertEqual(nested.args, ["Map<String, Vec<Option<T>>>", "Error"])
        decl = parse_fn_decl("fn convert(value: T) -> T { value }")
        self.assertEqual(decl.name, "convert")
        self.assertEqual(decl.params[0].name, "value")
        self.assertEqual(decl.params[0].type_name, "T")
        self.assertEqual(decl.return_type, "T")

    def test_generic_trait_bounds_accept_supported_types_and_reject_bad_bounds(self):
        trait = parse_trait("trait Fold<T: Comparable + Clone>:\n    fn fold(self, item: T) -> T")
        self.assertEqual(trait.type_params[0].name, "T")
        self.assertEqual(trait.type_params[0].bounds, ["Comparable", "Clone"])
        registry = GenericRegistry()
        registry.register_struct(GenericStructDef(
            name="Box", type_params=("T",), bounds={"T": ("Comparable",)},
            fields={"value": "T"}))
        int_box = registry.instantiate_struct("Box", ("Int",))
        self.assertEqual(int_box.fields, {"value": "Int"})
        with self.assertRaises(TraitBoundError):
            registry.instantiate_struct("Box", ("Bool",))
        with self.assertRaises(TypeError):
            registry.instantiate_struct("Box", ("Int", "Str"))

    def test_arrow_closure_parameters_and_nested_capture_syntax(self):
        closure = parse_lambda("left, right => left + right")
        self.assertEqual(closure.params, ["left", "right"])
        self.assertEqual(closure.body, "left + right")
        self.assertEqual(emit_closure(["x: i64"], "x + bias", move=True),
                         "move |x: i64| x + bias")
        expression = emit_pipe_chain("vec![1i64, -2, 3]", [
            PipeStage("filter", ["x"], "*x > 0"),
            PipeStage("map", ["x"], "x * 2"),
            PipeStage("sum"),
        ])
        self.assertIn("filter(|x| *x > 0)", expression)
        self.assertIn("map(|x| x * 2)", expression)
        self.assertTrue(expression.endswith("sum::<i64>()"))

    def test_generated_generic_function_and_capturing_closure_compile_and_run(self):
        rustc = shutil.which("rustc")
        if not rustc:
            self.fail("rustc is required for native generic/closure regression coverage")
        identity = emit_generic_fn("identity", ["T"], [("value", "T")], "T", "value")
        pair = emit_generic_struct("Pair", ["T"], [("left", "T"), ("right", "T")])
        closure = emit_closure(["x: i64"], "x + bias", move=True)
        rust_source = (
            f"{identity}\n{pair}\n"
            "fn main() {\n"
            "    let bias: i64 = 29;\n"
            f"    let add_bias = {closure};\n"
            "    let answer = identity(identity(add_bias(13)));\n"
            "    let pair = Pair { left: answer, right: 0i64 };\n"
            "    println!(\"{},{}\", pair.left, pair.right);\n"
            "}\n"
        )
        workspace = Path(__file__).resolve().parents[3] / "state" / "qa"
        workspace.mkdir(parents=True, exist_ok=True)
        directory = workspace / f"whisp079-native-{uuid.uuid4().hex}"
        directory.mkdir()
        try:
            rc, stdout = compile_and_run_rust(rust_source, directory)
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        self.assertEqual(rc, 0)
        self.assertEqual(stdout.strip(), "42,0")

    def test_malformed_generic_and_closure_syntax_fail_loudly(self):
        with self.assertRaises(SyntaxError):
            parse_generic_type("Map<String,>")
        with self.assertRaises(SyntaxError):
            parse_fn_decl("fn broken<T>(value: T -> T { value }")
        with self.assertRaises(SyntaxError):
            parse_lambda("x =>")
        with self.assertRaises(SyntaxError):
            parse_generic_type("Map<String")


def main() -> int:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(GenericAndClosureRegressionTests))
    if not result.wasSuccessful():
        return 1
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
