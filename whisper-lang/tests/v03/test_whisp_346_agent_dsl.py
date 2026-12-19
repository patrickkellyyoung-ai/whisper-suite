import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.agent_dsl import WhisperAgent


def test_agent_dsl_tool_loop():
    def fake_model(history):
        if not any(t.role == "tool" for t in history):
            return {"tool": "add", "args": {"a": 20, "b": 22}}
        tool_val = [t.content for t in history if t.role == "tool"][-1]
        return {"final": f"answer={tool_val}"}

    agent = WhisperAgent("MathBot", "You are a math assistant.", fake_model)
    agent.register_tool("add", lambda a, b: a + b)
    out = agent.run("what is 20+22?")
    assert out == "answer=42"


if __name__ == "__main__":
    test_agent_dsl_tool_loop()
    print("WHISP-346_PASS")
