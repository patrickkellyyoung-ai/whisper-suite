import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.prompt_dsl import PromptTemplate


def test_prompt_dsl():
    tpl = PromptTemplate("Translate {{ text }} to {{ lang }}", var_types={"text": str, "lang": str})
    tpl.add_example("hello", "hola")
    out = tpl.render(text="goodbye", lang="Spanish")
    assert "Input: hello\nOutput: hola" in out
    assert "Translate goodbye to Spanish" in out

    try:
        tpl.render(text=123, lang="Spanish")
        assert False, "Expected TypeError"
    except TypeError:
        pass


if __name__ == "__main__":
    test_prompt_dsl()
    print("WHISP-352_PASS")
