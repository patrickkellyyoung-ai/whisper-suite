import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "mcp_client"))
from ui_mcp_panel import MCPInspectorPanel


def main():
    panel = MCPInspectorPanel(max_logs=50)
    panel.register_server("filesystem", transport="stdio", tools=["read_file", "write_file"])
    panel.register_server("sqlite", transport="sse", status="connected", tools=["query"])

    panel.record_call("filesystem", "read_file", 12.4, ok=True, summary="Read config.json")
    panel.record_call("sqlite", "query", 45.1, ok=False, summary="<script>alert(1)</script>")

    snap = panel.get_snapshot()
    assert len(snap["servers"]) == 2
    assert len(snap["logs"]) == 2

    panel.set_filter(server="sqlite")
    snap_filtered = panel.get_snapshot()
    assert len(snap_filtered["logs"]) == 1
    assert snap_filtered["logs"][0]["tool"] == "query"

    rendered = panel.render_html()
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered

    print("APEX2-048-R2_OK")


if __name__ == "__main__":
    main()
