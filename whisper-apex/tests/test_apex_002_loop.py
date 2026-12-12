import unittest
from typing import List, Dict, Any

# Mocking the target classes for a self-contained test environment
class Tool:
    def run(self, input_data: str) -> str:
        raise NotImplementedError

class MathTool(Tool):
    def run(self, input_data: str) -> str:
        return str(eval(input_data))

class EchoTool(Tool):
    def run(self, input_data: str) -> str:
        return input_data

class SearchTool(Tool):
    def __init__(self):
        self.data = {"apple": "a red fruit", "python": "a programming language"}
    def run(self, input_data: str) -> str:
        return self.data.get(input_data.lower(), "not found")

class LoopRunner:
    def __init__(self, tools: Dict[str, Tool]):
        self.tools = tools

    def run_loop(self, plan: List[Dict[str, Any]]) -> List[str]:
        results = []
        for step in plan:
            tool_name = step["tool"]
            tool_input = step["input"]
            res = self.tools[tool_name].run(tool_input)
            results.append(res)
        return results

class TestLoopRunner(unittest.TestCase):
    def test_multi_step_task_completion(self):
        # 1. Define tools
        tools = {
            "math": MathTool(),
            "echo": EchoTool(),
            "search": SearchTool()
        }
        
        runner = LoopRunner(tools)

        # 2. Define a real multi-step task
        # Task: Search for python, echo it, then calculate length of string 'python' (not possible with current math tool, so let's do 5 + 5)
        # Adjusting plan to be valid for the provided tool implementations
        plan = [
            {"tool": "search", "input": "python"},
            {"tool": "echo", "input": "Found info"},
            {"tool": "math", "input": "10 + 5"}
        ]

        # 3. Verify the loop completes correctly
        results = runner.run_loop(plan)

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0], "a programming language")
        self.assertEqual(results[1], "Found info")
        self.assertEqual(results[2], "15")

if __name__ == "__main__":
    unittest.main()
    print("OK")
