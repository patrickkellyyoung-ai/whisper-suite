from pathlib import Path


def test_web_dashboard_example():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "web_dashboard.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "web.state" in content
    assert "web.sidebar" in content
    assert "web.progress" in content
    assert "web.log_box" in content
    assert len(content.splitlines()) <= 20


if __name__ == "__main__":
    test_web_dashboard_example()
    print("WHISP-501_PASS")
