"""WHISP-314 acceptance: headings, lists, code fences & tables render."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.markdown_lib import (  # noqa: E402
    MarkdownError, extract_code_blocks, extract_headings, extract_links,
    markdown_to_html, slugify,
)

DOC = """# Getting Started

Welcome to **Whisper** — read the [guide](https://example.com/guide "Guide") first.
Use `whisper run` to start.

## Install Steps

1. download the binary
2. run `whisper --version`

- fast
- safe <script>alert(1)</script>

```whisper
let x = 1 < 2
print(x)
```

> quoted wisdom
> second line

| Name | Qty |
|------|-----|
| apples | 3 |
| pears  | 5 |

## Install Steps

Done.
"""


def test_blocks_render():
    html = markdown_to_html(DOC)
    assert '<h1 id="getting-started">Getting Started</h1>' in html
    assert '<h2 id="install-steps">Install Steps</h2>' in html
    assert '<h2 id="install-steps-1">Install Steps</h2>' in html  # deduped slug
    assert "<strong>Whisper</strong>" in html
    assert '<a href="https://example.com/guide" title="Guide">guide</a>' in html
    assert "<code>whisper run</code>" in html
    assert "<ol><li>download the binary</li><li>run <code>whisper --version</code></li></ol>" in html
    assert "<ul><li>fast</li><li>safe &lt;script&gt;alert(1)&lt;/script&gt;</li></ul>" in html
    assert '<pre><code class="language-whisper">let x = 1 &lt; 2\nprint(x)</code></pre>' in html
    assert "<blockquote><p>quoted wisdom second line</p></blockquote>" in html
    assert "<table><thead><tr><th>Name</th><th>Qty</th></tr></thead>" in html
    assert "<tr><td>apples</td><td>3</td></tr>" in html
    assert "<script>" not in html  # raw HTML escaped, never passed through


def test_inline_emphasis_and_images():
    html = markdown_to_html("A *bit* of _emphasis_ and ![alt text](img.png) here.\n")
    assert "<em>bit</em>" in html and "<em>emphasis</em>" in html
    assert '<img src="img.png" alt="alt text">' in html
    assert markdown_to_html("---\n") == "<hr>"


def test_extractors():
    headings = extract_headings(DOC)
    assert [(h["level"], h["text"], h["slug"]) for h in headings] == [
        (1, "Getting Started", "getting-started"),
        (2, "Install Steps", "install-steps"),
        (2, "Install Steps", "install-steps-1"),
    ]
    assert headings[0]["line"] == 1
    blocks = extract_code_blocks(DOC)
    assert blocks == [{"language": "whisper",
                       "code": "let x = 1 < 2\nprint(x)", "line": 14}]
    links = extract_links(DOC)
    assert links == [{"text": "guide", "url": "https://example.com/guide",
                      "title": "Guide"}]


def test_headings_inside_fences_ignored():
    md = "# Real\n\n```\n# not a heading\n```\n\n## Also Real ##\n"
    headings = extract_headings(md)
    assert [h["text"] for h in headings] == ["Real", "Also Real"]
    assert "not a heading" not in markdown_to_html(md).split("<pre>")[0]


def test_slugify_rules():
    assert slugify("Hello, World!") == "hello-world"
    assert slugify("C++ & Rust") == "c-rust"
    seen = {}
    assert slugify("Dup", seen) == "dup" and slugify("Dup", seen) == "dup-1"


def test_invalid_inputs():
    with pytest.raises(MarkdownError):
        markdown_to_html(b"# bytes")  # type: ignore[arg-type]
    with pytest.raises(MarkdownError):
        extract_headings(None)  # type: ignore[arg-type]
    assert markdown_to_html("") == ""


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: headings/lists/fences/tables/quotes render; raw HTML escaped; extractors exact")
        print("WHISP-314 PASS: std.markdown Markdown-to-HTML & heading extractor")
    raise SystemExit(rc)
