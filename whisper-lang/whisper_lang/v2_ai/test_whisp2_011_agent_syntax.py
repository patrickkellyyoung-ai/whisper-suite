import pytest

from whisper_lang.frontend.unified_parser import AgentDecl, ParseError, dump, parse_module


def test_braced_and_indented_declarations_match_and_preserve_next_item():
    braced = 'agent Clerk { tools: [catalog.read, search]; memory: Session; persona: "Answer from the catalog." }'
    indented = (
        "agent Clerk:\n"
        "    tools: [catalog.read, search]\n"
        "    memory: Session\n"
        '    persona: "Answer from the catalog."\n'
    )
    a = parse_module(braced).items[0]
    b, following = parse_module(indented + "fn later() { return 7 }").items
    assert isinstance(a, AgentDecl) and isinstance(b, AgentDecl)
    assert a.spec == b.spec and dump(a) == dump(b)
    assert a.spec.tools == ("catalog.read", "search") and a.spec.memory == "Session"
    assert b.spec.persona == "Answer from the catalog."
    assert braced[a.span.start:a.span.end] == braced
    assert following.name == "later" and following.span.line == 5


def test_persona_only_has_no_implicit_tools_or_memory():
    (agent,) = parse_module('agent Clerk { persona: "Read only." }').items
    assert agent.spec.tools == () and agent.spec.memory is None


@pytest.mark.parametrize(("body", "message"), [
    ('tools: [index, index]; persona: "Read."', "Duplicate agent tool"),
    ('persona: "Read."; persona: "Write."', "Duplicate agent section"),
    ('role: "Read."', "Unknown agent section"),
    ("memory: none", "requires a persona"),
    ('persona: "  "', "persona must be nonempty"),
])
def test_invalid_agent_sections_report_source_errors(body, message):
    source = f"fn first() {{ return 1 }}\nagent Clerk {{ {body} }}"
    with pytest.raises(ParseError, match=message) as error:
        parse_module(source)
    assert error.value.span.line == 2
