"""APEX2-017 acceptance: user-introduced persona name detection in chat."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.name_extractor import (
    NameExtractionError, extract_names, primary_name, to_persona_id,
)


def _raises(fn):
    try:
        fn()
        raise AssertionError("expected NameExtractionError")
    except NameExtractionError:
        pass


def test_explicit_introductions():
    cases = [
        ("Hey, call me Kai.", "Kai", 0.95),
        ("My name is Mira Solace and I write poetry.", "Mira Solace", 0.95),
        ("I am Bram the Bold.", "Bram the Bold", 0.8),
        ("I'm Nova.", "Nova", 0.75),
        ("Let's call her Velvet.", "Velvet", 0.9),
        ("Please call him Ash.", "Ash", 0.9),
        ("Introducing Lyra, our designer.", "Lyra", 0.85),
        ("Meet Omar.", "Omar", 0.8),
        ("Your name is Rex now.", "Rex", 0.9),
        ("The new persona is called Sela.", "Sela", 0.9),
        ("Call me \"Captain Reed\".", "Captain Reed", 0.95),
    ]
    for message, expected, conf in cases:
        found = extract_names(message)
        assert found, message
        top = found[0]
        assert top.name == expected, (message, found)
        assert top.confidence == conf, (message, top)
        assert message[top.span[0]:top.span[1]] == expected


def test_primary_name_and_persona_id():
    assert primary_name("call me Kai") == "Kai"
    assert primary_name("just chatting about the weather") is None
    assert to_persona_id("Mira Solace") == "mira_solace"
    assert to_persona_id("Bram the Bold!") == "bram_the_bold"
    _raises(lambda: to_persona_id("!!!"))


def test_negation_and_stopwords_filtered():
    # negated introduction must not extract Greg; Kai still detected
    found = extract_names("Don't call me Greg, call me Kai.")
    assert all(e.name != "Greg" for e in found)
    assert any(e.name == "Kai" for e in found)
    assert primary_name("Thanks so much for that!") is None
    assert primary_name("See you on Monday.") is None
    assert extract_names("Hello there, how are you?") == []


def test_known_names_excluded_and_confidence_gate():
    msg = "call me Kai, and meet Kai as well"
    found = extract_names(msg, known_names=["Kai"])
    assert all(e.name.lower() != "kai" for e in found)
    # bare capitalized names are low confidence (0.35) and gated out by default
    assert primary_name("Kai waved from the doorway.") is None
    low = extract_names("Kai waved from the doorway.", min_confidence=0.3)
    assert any(e.name == "Kai" and e.pattern == "capitalized" for e in low)
    _raises(lambda: extract_names("hi", min_confidence=1.5))
    _raises(lambda: extract_names(123))  # type: ignore[arg-type]


def test_multiple_introductions_ranked():
    msg = "I'm Nova; my name is not used here, call me Nova Prime."
    found = extract_names(msg)
    names = {e.name for e in found}
    assert "Nova" in names and "Nova Prime" in names
    assert found[0].confidence >= found[-1].confidence  # sorted best-first


def main():
    test_explicit_introductions()
    test_primary_name_and_persona_id()
    test_negation_and_stopwords_filtered()
    test_known_names_excluded_and_confidence_gate()
    test_multiple_introductions_ranked()
    print("APEX2-017_OK: introduced persona names detected with confidence and spans")


if __name__ == "__main__":
    main()
