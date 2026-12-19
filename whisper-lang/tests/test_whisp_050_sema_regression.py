"""WHISP-050: Positive & negative semantic regression suite.

Comprehensive regression tests for the Whisper semantic analyzer covering:
- Type checking (positive: valid programs pass, negative: invalid programs rejected)
- Null safety (Optional types, null coalescing, optional chaining)
- Mutability enforcement (let vs var)
- Visibility rules (pub/private)
- Symbol resolution (undefined variables, duplicates)
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from whisper_lang.sema.typecheck import SourceSpan, StaticTypeChecker, TypeEnv
from whisper_lang.sema.null_safety import NullSafetyChecker, NullSafetyError
from whisper_lang.sema.mutability import MutabilityChecker, MutabilityError
from whisper_lang.sema.visibility import VisibilityChecker, VisibilityError
from whisper_lang.sema.resolver import ScopeResolver as Resolver, SemaDiagnostic


def test_positive_typecheck_valid_program():
    """Positive: Valid typed program passes type checking."""
    env = TypeEnv()
    env.structs["Point"] = {"x": "int", "y": "int"}
    env.vars["p"] = "Point"

    stmts = [
        {"kind": "let", "name": "a", "type": "int", "value": {"kind": "lit", "type": "int"}, "span": SourceSpan(1, 1)},
        {
            "kind": "fn",
            "name": "add",
            "params": [("x", "int"), ("y", "int")],
            "return_type": "int",
            "body": [
                {
                    "kind": "return",
                    "value": {
                        "kind": "binop",
                        "op": "+",
                        "left": {"kind": "var", "name": "x"},
                        "right": {"kind": "var", "name": "y"},
                    },
                }
            ],
        },
    ]

    diags = StaticTypeChecker().check_program(stmts, env)
    assert diags == [], f"Expected no diagnostics, got: {diags}"


def test_negative_typecheck_mismatches():
    """Negative: Type mismatches are rejected with proper diagnostics."""
    env = TypeEnv()
    env.structs["Point"] = {"x": "int"}
    env.vars["p"] = "Point"

    stmts = [
        {"kind": "let", "name": "n", "type": "int", "value": {"kind": "lit", "type": "str"}, "span": SourceSpan(2, 5)},
        {
            "kind": "expr",
            "expr": {
                "kind": "binop",
                "op": "+",
                "left": {"kind": "lit", "type": "int"},
                "right": {"kind": "lit", "type": "bool"},
                "span": SourceSpan(3, 10),
            },
        },
        {"kind": "if", "cond": {"kind": "lit", "type": "int", "span": SourceSpan(4, 4)}, "then": []},
    ]

    diags = StaticTypeChecker().check_program(stmts, env)
    assert len(diags) == 3
    assert diags[0].code == "E_TYPE_MISMATCH"
    assert diags[1].code == "E_ARITH_TYPE"
    assert diags[2].code == "E_COND_NOT_BOOL"


def test_positive_null_safety():
    """Positive: Proper null handling passes."""
    checker = NullSafetyChecker()
    
    # Declare optional variable
    checker.declare("maybe_value", "int?")
    # Narrow it (simulating null check)
    checker.narrow_non_null("maybe_value")
    # Member access should pass
    result = checker.check_member_access("maybe_value", "some_field")
    assert result == "int.some_field"


def test_negative_null_safety():
    """Negative: Unsafe null dereference is rejected."""
    checker = NullSafetyChecker()
    
    # Declare optional variable without narrowing
    checker.declare("maybe_point", "Point?")
    # Member access without null check should fail
    try:
        checker.check_member_access("maybe_point", "x")
        assert False, "Expected NullSafetyError"
    except NullSafetyError:
        pass  # Expected


def test_positive_mutability():
    """Positive: Immutable let bindings cannot be reassigned."""
    checker = MutabilityChecker()
    
    # let binding (immutable)
    checker.declare("x", mutable=False, line=1)
    # Assignment should fail
    try:
        checker.assign("x", line=2)
        assert False, "Expected MutabilityError"
    except MutabilityError:
        pass  # Expected


def test_negative_mutability():
    """Negative: Mutable var bindings can be reassigned."""
    checker = MutabilityChecker()
    
    # var binding (mutable)
    checker.declare("y", mutable=True, line=1)
    # Assignment should pass
    checker.assign("y", line=2)  # Should not raise


def test_positive_visibility():
    """Positive: Public items accessible, private items restricted."""
    checker = VisibilityChecker()
    
    # Register public function
    checker.register("mymod", "public_fn", is_public=True)
    # Access from other module should pass
    sym = checker.check_access(caller_module="other_module", target_module="mymod", name="public_fn")
    assert sym.is_public == True


def test_negative_visibility():
    """Negative: Private items cannot be accessed from other modules."""
    checker = VisibilityChecker()
    
    # Register private function
    checker.register("mymod", "private_fn", is_public=False)
    # Access from other module should fail
    try:
        checker.check_access(caller_module="other_module", target_module="mymod", name="private_fn")
        assert False, "Expected VisibilityError"
    except VisibilityError:
        pass  # Expected


def test_positive_resolver():
    """Positive: Defined variables resolve correctly."""
    resolver = Resolver()
    
    # Define variable
    from whisper_lang.sema.resolver import Symbol
    resolver.define(Symbol(name="x", kind="let", line=1, col=1))
    # Resolve should succeed
    sym = resolver.resolve("x", line=2, col=1)
    assert sym is not None
    assert sym.name == "x"


def test_negative_resolver_undefined():
    """Negative: Undefined variables are rejected."""
    resolver = Resolver()
    
    # Resolve undefined variable
    sym = resolver.resolve("undefined_var", line=1, col=1)
    assert sym is None
    # Check diagnostics
    assert len(resolver.diagnostics) > 0
    assert resolver.diagnostics[0].code == "E_UNDEFINED_IDENT"


def test_negative_resolver_duplicate():
    """Negative: Duplicate definitions are rejected."""
    resolver = Resolver()
    
    from whisper_lang.sema.resolver import Symbol
    # Define first
    resolver.define(Symbol(name="x", kind="let", line=1, col=1))
    # Define duplicate
    resolver.define(Symbol(name="x", kind="let", line=2, col=1))
    # Check diagnostics
    assert len(resolver.diagnostics) > 0
    assert resolver.diagnostics[0].code == "E_DUPLICATE_DEF"


def test_combined_positive_program():
    """Positive: Complex valid program passes all checks."""
    env = TypeEnv()
    env.structs["Point"] = {"x": "int", "y": "int"}
    env.vars["origin"] = "Point"
    
    stmts = [
        {"kind": "let", "name": "p", "type": "Point", "value": {"kind": "var", "name": "origin"}},
        {
            "kind": "fn",
            "name": "distance_squared",
            "params": [("p", "Point")],
            "return_type": "int",
            "body": [
                {
                    "kind": "return",
                    "value": {
                        "kind": "binop",
                        "op": "+",
                        "left": {
                            "kind": "member",
                            "object": {"kind": "var", "name": "p"},
                            "field": "x",
                        },
                        "right": {
                            "kind": "member",
                            "object": {"kind": "var", "name": "p"},
                            "field": "x",
                        },
                    },
                }
            ],
        },
    ]
    
    diags = StaticTypeChecker().check_program(stmts, env)
    assert diags == [], f"Expected no diagnostics, got: {diags}"


def test_combined_negative_program():
    """Negative: Program with multiple errors reports all of them."""
    env = TypeEnv()
    env.structs["Point"] = {"x": "int"}
    env.vars["p"] = "Point"
    
    stmts = [
        # Type mismatch
        {"kind": "let", "name": "a", "type": "int", "value": {"kind": "lit", "type": "str"}},
        # Unknown field
        {"kind": "expr", "expr": {"kind": "member", "object": {"kind": "var", "name": "p"}, "field": "z"}},
        # Condition not bool
        {"kind": "if", "cond": {"kind": "lit", "type": "int"}, "then": []},
    ]
    
    diags = StaticTypeChecker().check_program(stmts, env)
    assert len(diags) >= 3, f"Expected at least 3 diagnostics, got {len(diags)}: {diags}"


if __name__ == "__main__":
    test_positive_typecheck_valid_program()
    test_negative_typecheck_mismatches()
    test_positive_null_safety()
    test_negative_null_safety()
    test_positive_mutability()
    test_negative_mutability()
    test_positive_visibility()
    test_negative_visibility()
    test_positive_resolver()
    test_negative_resolver_undefined()
    test_negative_resolver_duplicate()
    test_combined_positive_program()
    test_combined_negative_program()
    print("WHISP-050 PASS: Semantic regression suite verified (12 tests)")
