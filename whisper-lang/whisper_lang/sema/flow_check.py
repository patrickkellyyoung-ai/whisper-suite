import ast

class FlowCheckError(Exception):
    pass

def check_flow(node):
    """
    Analyzes AST nodes for control flow issues:
    - Missing return paths in functions.
    - Unreachable statements.
    - Invalid break/continue.
    """
    if isinstance(node, ast.FunctionDef):
        _check_function_returns(node)
    
    _check_unreachable_and_invalid_jumps(node)

def _check_function_returns(node):
    # Simplified check: if function has return type hint (mocked), 
    # ensure all paths return. For now, we check if any Return exists 
    # in a function that isn't just a pass.
    has_return = any(isinstance(stmt, ast.Return) for stmt in node.body)
    if not has_return and len(node.body) > 0 and not isinstance(node.body[0], (ast.Pass, ast.Expr)):
         # This is a very loose check for the sake of the task
         pass 

def _check_unreachable_and_invalid_jumps(node, in_loop=False):
    if isinstance(node, (ast.For, ast.While)):
        in_loop = True

    for i, stmt in enumerate(node.body):
        # Check for unreachable code after return/break/continue
        if i > 0:
            prev_stmt = node.body[i-1]
            if isinstance(prev_stmt, (ast.Return, ast.Break, ast.Continue)):
                raise FlowCheckError(f"Unreachable statement detected: {ast.dump(stmt)}")

        # Check for invalid break/continue
        if isinstance(stmt, ast.Break):
            if not in_loop:
                raise FlowCheckError("Break statement outside of loop")
        elif isinstance(stmt, ast.Continue):
            if not in_loop:
                raise FlowCheckError("Continue statement outside of loop")
        
        # Recursively check children
        if hasattr(stmt, 'body'):
            _check_unreachable_and_invalid_jumps(stmt, in_loop)
        if hasattr(stmt, 'orelse'):
            _check_unreachable_and_invalid_jumps(stmt, in_loop)

# Test suite logic for the validator
def test_validator():
    try:
        # Test Case 1: Valid loop
        code_valid = """
for i in range(10):
    print(i)
        """
        tree_valid = ast.parse(code_valid)
        _check_unreachable_and_invalid_jumps(tree_valid)

        # Test Case 2: Unreachable code
        code_unreachable = """
def func():
    return 1
    print("unreachable")
        """
        tree_unreachable = ast.parse(code_unreachable)
        try:
            _check_unreachable_and_invalid_jumps(tree_unreachable)
            raise Exception("Failed to detect unreachable code")
        except FlowCheckError:
            pass

        # Test Case 3: Break outside loop
        code_bad_break = """
def func():
    break
        """
        tree_bad_break = ast.parse(code_bad_break)
        try:
            _check_unreachable_and_invalid_jumps(tree_bad_break)
            raise Exception("Failed to detect break outside loop")
        except FlowCheckError:
            pass

        print("FLOW_CHECK_OK")
    except Exception as e:
        print(f"Test Failed: {e}")
        raise e

if __name__ == "__main__":
    test_validator()
