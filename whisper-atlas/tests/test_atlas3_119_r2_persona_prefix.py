"""ATLAS3-119-R2: Roleplay / Whisper RPG per-persona prompt prefix optimizer — pytest tests."""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

from atlas.native.text.persona_prefix import (
    PersonaProfile,
    PersonaPrefixOptimizer,
    DEFAULT_PERSONAS,
    load_default_personas,
)


def test_imports():
    """Test that all imports work."""
    assert PersonaProfile is not None
    assert PersonaPrefixOptimizer is not None
    assert DEFAULT_PERSONAS is not None
    assert load_default_personas is not None


def test_persona_profile():
    """Test PersonaProfile dataclass."""
    profile = PersonaProfile(
        name="test",
        system_prompt="Test prompt",
        style="neutral",
        temperature=0.7,
        max_tokens=512,
    )
    assert profile.name == "test"
    assert profile.system_prompt == "Test prompt"
    assert profile.style == "neutral"
    assert profile.temperature == 0.7
    assert profile.max_tokens == 512


def test_optimizer_init():
    """Test PersonaPrefixOptimizer initialization."""
    optimizer = PersonaPrefixOptimizer()
    assert optimizer.list_personas() == []


def test_register_persona():
    """Test registering a persona."""
    optimizer = PersonaPrefixOptimizer()
    optimizer.register_persona(
        name="test",
        system_prompt="Test prompt",
        style="neutral",
        temperature=0.7,
        max_tokens=512,
    )
    assert "test" in optimizer.list_personas()
    persona = optimizer.get_persona("test")
    assert persona is not None
    assert persona.name == "test"
    assert persona.system_prompt == "Test prompt"


def test_build_prefix():
    """Test building a prompt prefix."""
    optimizer = PersonaPrefixOptimizer()
    optimizer.register_persona(
        name="bard",
        system_prompt="You are a bard.",
        style="poetic",
        temperature=0.8,
        max_tokens=1024,
    )
    prefix = optimizer.build_prefix("bard", "Tell me a tale.")
    assert "You are a bard." in prefix
    assert "Tell me a tale." in prefix
    assert "User:" in prefix
    assert "Assistant:" in prefix


def test_prefix_caching():
    """Test that prefixes are cached."""
    optimizer = PersonaPrefixOptimizer()
    optimizer.register_persona(
        name="bard",
        system_prompt="You are a bard.",
    )
    # First call
    prefix1 = optimizer.build_prefix("bard", "Hello")
    # Second call with same input should use cache
    prefix2 = optimizer.build_prefix("bard", "Hello")
    assert prefix1 == prefix2


def test_clear_cache():
    """Test clearing the prefix cache."""
    optimizer = PersonaPrefixOptimizer()
    optimizer.register_persona(name="test", system_prompt="Test")
    optimizer.build_prefix("test", "Hello")
    optimizer.clear_cache()
    # Cache should be empty, but rebuild should work
    prefix = optimizer.build_prefix("test", "Hello")
    assert "Test" in prefix


def test_load_default_personas():
    """Test loading default personas."""
    optimizer = PersonaPrefixOptimizer()
    load_default_personas(optimizer)
    personas = optimizer.list_personas()
    assert "bard" in personas
    assert "scholar" in personas
    assert "rogue" in personas
    assert "guardian" in personas
    assert len(personas) == 4


def test_unknown_persona():
    """Test that unknown persona raises KeyError."""
    optimizer = PersonaPrefixOptimizer()
    try:
        optimizer.build_prefix("unknown", "Hello")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_persona_profile,
        test_optimizer_init,
        test_register_persona,
        test_build_prefix,
        test_prefix_caching,
        test_clear_cache,
        test_load_default_personas,
        test_unknown_persona,
    ]
    failed = []
    for t in tests:
        try:
            t()
            print(f"ok - {t.__name__}")
        except Exception as e:
            failed.append((t.__name__, str(e)))
            print(f"FAIL - {t.__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        sys.exit(1)
    print("\nATLAS3-119-R2_OK: all persona_prefix tests passed")
    sys.exit(0)
