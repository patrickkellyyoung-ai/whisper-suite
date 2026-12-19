import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.traits import TraitChecker, MethodSig, TraitError


def test_type_inference_generics_traits_union_conformance():
    checker = TraitChecker()
    checker.define_trait("Printable", [MethodSig("to_str", ("self",), "str")])
    checker.check_impl("Printable", "Point", [MethodSig("to_str", ("self",), "str")])

    try:
        checker.check_impl("Printable", "BadPoint", [])
        assert False, "Expected TraitError for missing method"
    except TraitError:
        pass


if __name__ == "__main__":
    test_type_inference_generics_traits_union_conformance()
    print("WHISP-147_PASS")
