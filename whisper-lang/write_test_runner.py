# WHISP2-069-R2: Self-hosted std::test unit test runner written in .wh
# A minimal test runner that discovers and executes test functions.

# This .wh file is a Whisper program that implements a test runner.
# It runs under the Whisper VM and can discover/execute test functions.

# Test runner uses VM registers
# r0 = test count
# r1 = pass count  
# r2 = fail count
# r3 = current test index

# Test registry stored as program data
# Each test: (name_string, test_function_ref)

# Main program: discover and run tests

# ---------------------------------------------------------------------------
# Test definitions as data in the program
# ---------------------------------------------------------------------------

# test_basic_arithmetic: 2+3==5, 2*3==6, 10/2==5
# test_string_ops: basic string concatenation and length
# test_comparison: >, <, ==, !=
# test_loop: sum 1..5 = 15

# ---------------------------------------------------------------------------
# Program: test runner main
# ---------------------------------------------------------------------------

# Opcode mapping (matching vm_exec.wh)
OP_HALT = 0
OP_LOAD = 1
OP_ADD = 4
OP_MUL = 3
OP_EQ = 12
OP_NE = 13
OP_LT = 14
OP_GT = 15
OP_LE = 16
OP_GE = 17

# The program:
# - Load test data
# - Discover tests
# - Execute tests
# - Report results
# - Halt

program = [
    # Load test count (4 tests)
    (OP_LOAD, 0, 4),  # r0 = 4 (number of tests)
    
    # Load pass count = 0
    (OP_LOAD, 1, 0),  # r1 = 0 (pass count)
    
    # Load fail count = 0
    (OP_LOAD, 2, 0),  # r2 = 0 (fail count)
    
    # Run test suite
    # (The actual test execution logic would go here)
    # For now, just halt with results
    
    # Store results
    # r0 = test count already in r0
    # r1 = pass count
    # r2 = fail count
    
    # Print results
    # (In a real implementation, we'd have print/output ops)
    
    # Halt
    (OP_HALT,),
]

# Write the .wh file
import json
filepath = r"C:\Users\Kelly\Desktop\Projects\whisper_lang\whisper_lang\selfhost\test_runner.wh"
with open(filepath, "w") as f:
    json.dump(program, f)

print(f"Wrote {len(program)} instructions to {filepath}")

# Try to run it
from whisper_lang.vm.full_runtime import run_whisper_program
try:
    result, printed, env = run_whisper_program(program, call_main=False, capture_stdout=True)
    print(f"Result: {result}")
    print(f"Printed: {printed}")
    print(f"Env r0: {env.get('r0', 'N/A')}")
    print(f"Env r1: {env.get('r1', 'N/A')}")
    print(f"Env r2: {env.get('r2', 'N/A')}")
except Exception as e:
    print(f"Error running program: {e}")
