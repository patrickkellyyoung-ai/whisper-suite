from pathlib import Path


def test_morning_briefing_demo():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "morning_briefing.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "ai.summarize" in content
    assert "notify.send" in content
    assert "fn main()" in content


if __name__ == "__main__":
    test_morning_briefing_demo()
    print("WHISP-594_PASS")
