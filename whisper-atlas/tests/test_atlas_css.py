"""Executable test for ATLAS-268 (dashboard/css/atlas.css)."""

import os

CSS_PATH = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\dashboard\css\atlas.css"


def main() -> int:
    assert os.path.isfile(CSS_PATH), f"Missing {CSS_PATH}"
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        css = f.read()

    for token in ("#050308", "#9333ea", "#ec4899", "overflow-x: hidden", "quick-switcher-modal", "@media (max-width: 1280px)"):
        assert token in css, f"Missing expected CSS token: {token}"

    print("ATLAS-268 PASS: atlas.css verified with #050308/#9333ea/#ec4899 and zero-overflow rules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
