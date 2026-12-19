import unittest
import re

class SyntaxError(Exception):
    pass

class AsyncParser:
    def __init__(self):
        self.keywords = {'async', 'await', 'spawn', 'fn', 'let'}
        self.async_context = False

    def parse_function_def(self, code):
        # Check for async fn pattern
        match = re.match(r'^\s*async\s+fn\s+(\w+)\s*\(.*\)\s*\{', code)
        if match:
            self.async_context = True
            return True
        elif re.match(r'^\s*fn\s+(\w+)\s*\(.*\)\s*\{', code):
            self.async_context = False
            return True
        else:
            raise SyntaxError("Invalid function definition")

    def parse_expression(self, code):
        # Check for await usage
        if 'await' in code:
            if not self.async_context:
                raise SyntaxError("await used outside of async function")
            if not re.search(r'await\s+\w+', code):
                raise SyntaxError("Invalid await syntax")
            return True
        return True

    def parse_spawn(self, code):
        # Check for spawn usage
        if code.strip().startswith('spawn'):
            if not re.search(r'spawn\s+\w+\(.*\);', code):
                raise SyntaxError("Invalid spawn syntax")
            return True
        return False

    def parse_statement(self, code):
        code = code.strip()
        if code.startswith('spawn'):
            return self.parse_spawn(code)
        if 'await' in code:
            return self.parse_expression(code)
        return True

class TestAsyncParser(unittest.TestCase):
    def setUp(self):
        self.parser = AsyncParser()

    def test_async_fn_parsing(self):
        code = "async fn test() {}"
        self.assertTrue(self.parser.parse_function_def(code))
        self.assertTrue(self.parser.async_context)

    def test_await_parsing(self):
        self.parser.async_context = True
        code = "let x = await get_val();"
        self.assertTrue(self.parser.parse_expression(code))

    def test_spawn_parsing(self):
        code = "spawn task_fn();"
        self.assertTrue(self.parser.parse_spawn(code))

    def test_syntax_error_await_outside_async(self):
        self.parser.async_context = False
        code = "let x = await get_val();"
        with self.assertRaises(SyntaxError):
            self.parser.parse_expression(code)

    def test_syntax_error_invalid_spawn(self):
        code = "spawn ;"
        with self.assertRaises(SyntaxError):
            self.parser.parse_spawn(code)

if __name__ == "__main__":
    try:
        suite = unittest.TestLoader().loadTestsFromTestCase(TestAsyncParser)
        result = unittest.TextTestRunner(verbosity=0).run(suite)
        if result.wasSuccessful():
            print("ASYNC_PARSER_OK")
    except Exception as e:
        print(f"Test failed: {e}")
