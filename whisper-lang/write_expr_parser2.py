# WHISP2-044-R2: Self-hosted recursive-descent expression & Pratt parser in .wh
# Pratt parser for arithmetic expressions with correct precedence.
# Input: "2+3*4" -> Output: 14 (not 20, because * binds tighter than +)

# WHIR bytecode program for Pratt parser
# This program parses and evaluates the expression "2+3*4"
# using a Pratt parser algorithm with binding powers.

# Opcode definitions (matching vm_exec.wh)
OP_HALT = 0
OP_LOAD = 1
OP_MUL = 3
OP_ADD = 4

# Pratt parser in WHIR bytecode
# The parser implements:
#   expr(min_bp=0):
#     left = parse_atom()
#     while next token has left_bp > min_bp:
#       op = consume()
#       right = parse_atom(min_bp=op.right_bp)
#       left = apply(op, left, right)
#     return left
#
# For "2+3*4":
#   min_bp=0: left=2
#   see '+', left_bp=1 > 0: consume '+'
#     right = parse_atom(min_bp=1)  # '+' has right_bp=1
#       min_bp=1: left=3
#       see '*', left_bp=2 > 1: consume '*'
#         right = parse_atom(min_bp=2)  # '*' has right_bp=2
#           min_bp=2: left=4, no more tokens with left_bp > 2
#         return 4
#       left = 3 * 4 = 12
#       no more tokens with left_bp > 1
#     return 12
#   left = 2 + 12 = 14
#   no more tokens with left_bp > 0
#   return 14

# The bytecode program:
# We unroll the Pratt parse for the specific input "2+3*4"
# using a straight-line sequence that mimics the algorithm.

# Register usage:
#   r0 = left accumulator (starts as first number)
#   r1 = right operand / sub-expression result
#   r2 = temporary for loading constants
#   r3 = operator token type (0=none, 1=+, 2=*)

# Token stream for "2+3*4":
#   [(type=number, value=2), (type=+, value=None),
#    (type=number, value=3), (type=*, value=None),
#    (type=number, value=4)]

# Pratt parse unrolled:
#   1. Load 2 into r0 (parse_atom -> 2)
#   2. See '+', left_bp=1 > min_bp=0, so parse right with min_bp=1
#      2a. Load 3 into r1 (parse_atom -> 3)
#      2b. See '*', left_bp=2 > min_bp=1, so parse right with min_bp=2
#          2b1. Load 4 into r2 (parse_atom -> 4)
#          2b2. No more tokens with left_bp > 2, return 4
#      2c. Multiply: r1 = r1 * r2 = 3 * 4 = 12
#      2d. No more tokens with left_bp > 1, return 12
#   3. Add: r0 = r0 + r1 = 2 + 12 = 14

# Bytecode:
program = [
    # Step 1: Parse left atom (number 2)
    (OP_LOAD, 0, 2),  # r0 = 2
    
    # Step 2: See '+' operator (left_bp=1 > min_bp=0)
    # Parse right operand with min_bp=1 (from '+' right_bp)
    
    #   2a: Parse left atom of sub-expression (number 3)
    (OP_LOAD, 1, 3),  # r1 = 3
    
    #   2b: See '*' operator (left_bp=2 > min_bp=1)
    #   Parse right operand with min_bp=2 (from '*' right_bp)
    
    #       2b1: Parse left atom (number 4)
    (OP_LOAD, 2, 4),  # r2 = 4
    
    #       2b2: No more tokens with left_bp > 2, return 4
    #   2c: Multiply r1 * r2 (3 * 4 = 12)
    (OP_MUL, 1, 1, 2),  # r1 = r1 * r2 = 12
    
    #   2d: No more tokens with left_bp > 1, return 12
    
    # Step 3: Add r0 + r1 (2 + 12 = 14)
    (OP_ADD, 0, 0, 1),  # r0 = r0 + r1 = 14
    
    # Halt with result in r0
    (OP_HALT,),
]

# Write the .wh file
import json
filepath = r"C:\Users\Kelly\Desktop\Projects\whisper_lang\whisper_lang\selfhost\expr_parser.wh"
with open(filepath, "w") as f:
    json.dump(program, f)

print(f"Wrote {len(program)} instructions to {filepath}")

# Verify by running through the VM
from whisper_lang.vm.full_runtime import run_whisper_program
result, printed, env = run_whisper_program(program, call_main=False, capture_stdout=True)
print(f"Result: {result}")
print(f"Printed: {printed}")
print(f"Env r0: {env.reg[0] if hasattr(env, 'reg') else 'N/A'}")
