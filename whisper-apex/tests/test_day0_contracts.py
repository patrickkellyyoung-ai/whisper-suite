"""Day 0 smoke test verifying whisper_apex package & shared contracts."""
from apex import __version__
from apex.contracts import AgentState, ApexError, ChatMessage, ProviderCapabilities, RiskLevel, ToolResult


def test_day0_contracts():
    assert __version__ == "0.1.0"
    assert len(AgentState) == 9
    assert RiskLevel.CRITICAL.value == "CRITICAL"
    cap = ProviderCapabilities()
    assert cap.is_local and cap.supports_streaming
    res = ToolResult(tool_call_id="c1", name="read_file", ok=True, output="hello")
    assert res.ok and res.output == "hello"
    err = ApexError("TEST_ERR", "boom", recoverable=True)
    assert err.recoverable
    msg = ChatMessage(role="user", content="hi")
    assert msg.role == "user"
