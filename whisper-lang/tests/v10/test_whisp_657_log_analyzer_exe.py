from pathlib import Path


def test_log_analyzer_exe_demo():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "log_analyzer_exe.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "count_errors" in content
    assert "fn main()" in content
    assert "ERROR" in content


if __name__ == "__main__":
    test_log_analyzer_exe_demo()
    print("WHISP-657_PASS")
