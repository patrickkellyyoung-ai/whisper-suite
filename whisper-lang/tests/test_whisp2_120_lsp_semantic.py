"""Protocol and source-position tests for AI/shader semantic highlighting."""
from __future__ import annotations

import pytest

from whisper_lang.ecosystem.lsp_semantic import (
    LEGEND,
    SemanticToken,
    decode_semantic_tokens,
    encode_semantic_tokens,
    semantic_tokens,
    semantic_tokens_full,
)
from whisper_lang.frontend.lexer import LexerError
from whisper_lang.lsp.server import LanguageServer


SOURCE = '''agent Helper:
    persona: "Answer about {topic:str}"
    tools: [fs.read, search]

let marker = "🐝"
let request = prompt "Summarize {text:str}"
shader wgsl {
  @compute fn main() {
    let value = 3;
  }
}
'''


def labels(source: str):
    lines = source.splitlines()
    return {
        (token.token_type, lines[token.line][token.character:token.character + token.length]): token
        for token in semantic_tokens(source)
    }


def test_ai_prompts_agents_and_shader_code_receive_distinct_token_types():
    found = labels(SOURCE)
    for kind, text in (
        ("agent", "agent"), ("agentName", "Helper"), ("agentProperty", "persona"),
        ("promptTemplate", '"Answer about {topic:str}"'), ("agentTool", "fs"),
        ("agentTool", "read"), ("agentTool", "search"), ("prompt", "prompt"),
        ("promptTemplate", '"Summarize {text:str}"'), ("shader", "shader"),
        ("shaderLanguage", "wgsl"), ("shaderCode", "@compute fn main() {"),
        ("shaderCode", "let value = 3;"),
    ):
        assert (kind, text) in found
    assert ("keyword", "let") in found


def test_semantic_positions_use_utf16_and_keep_tokens_single_line():
    source = 'let bee = "🐝"\nlet prompt_value = prompt "ok"\n'
    found = labels(source)
    # The astral bee occupies two UTF-16 code units, matching LSP's encoding.
    prompt = found[("prompt", "prompt")]
    assert prompt.line == 1
    assert prompt.character == len("let prompt_value = ".encode("utf-16-le")) // 2
    assert all(token.length > 0 for token in semantic_tokens(source))


def test_delta_encoder_round_trips_and_rejects_malformed_arrays():
    tokens = semantic_tokens(SOURCE)
    encoded = encode_semantic_tokens(tokens)
    assert len(encoded) % 5 == 0
    assert decode_semantic_tokens(encoded) == tokens
    with pytest.raises(ValueError, match="multiple of five"):
        decode_semantic_tokens([0, 0, 1])
    with pytest.raises(ValueError, match="invalid fields"):
        decode_semantic_tokens([0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="invalid type"):
        encode_semantic_tokens([SemanticToken(0, 0, 1, "notAType")])


def test_full_payload_and_language_server_capability_and_request_are_wired():
    payload = semantic_tokens_full(SOURCE)
    assert payload["data"] == encode_semantic_tokens(semantic_tokens(SOURCE))
    server = LanguageServer()
    initialized = server.handle_message({"jsonrpc": "2.0", "id": 1,
                                         "method": "initialize", "params": {}})[0]["result"]
    provider = initialized["capabilities"]["semanticTokensProvider"]
    assert provider == {"legend": LEGEND, "full": True, "range": False}
    opened = server.handle_message({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                                    "params": {"textDocument": {"uri": "file:///demo.wh",
                                                "languageId": "whisper", "version": 1, "text": SOURCE}}})
    assert opened and opened[0]["method"] == "textDocument/publishDiagnostics"
    response = server.handle_message({"jsonrpc": "2.0", "id": 2,
                                      "method": "textDocument/semanticTokens/full",
                                      "params": {"textDocument": {"uri": "file:///demo.wh"}}})[0]
    decoded = decode_semantic_tokens(response["result"]["data"])
    assert decoded == semantic_tokens(SOURCE)


def test_missing_shader_terminator_surfaces_frontend_lexer_error():
    with pytest.raises(LexerError, match="Unterminated WGSL shader block"):
        semantic_tokens("shader wgsl {\n  let x = 1;\n")
