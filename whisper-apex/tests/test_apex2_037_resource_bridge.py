import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "mcp_client"))
from resource_bridge import MCPResourceBridge, ResourceNotFoundError


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        sample = root / "config.json"
        sample.write_text('{"studio": "apex_v2"}', encoding="utf-8")

        bridge = MCPResourceBridge(allowed_roots=[root])
        bridge.register_resource(
            "memory://personas/lyra",
            "Lyra Memory",
            lambda _u: "Likes dawn tea",
            mime_type="text/plain",
            server="personas",
        )
        bridge.register_resource(
            "memory://personas/bram",
            "Bram Memory",
            lambda _u: b"\x01\x02\x03",
            mime_type="application/octet-stream",
            server="personas",
        )

        # 1. Paginated list_resources
        page1 = bridge.list_resources(server="personas", cursor=0, limit=1)
        assert len(page1["resources"]) == 1
        assert page1["nextCursor"] == 1
        page2 = bridge.list_resources(server="personas", cursor=1, limit=1)
        assert len(page2["resources"]) == 1
        assert page2["nextCursor"] is None

        # 2. Read text & binary resources
        r_text = bridge.read_resource("memory://personas/lyra")
        assert r_text["contents"][0]["text"] == "Likes dawn tea"
        r_bin = bridge.read_resource("memory://personas/bram")
        assert r_bin["contents"][0]["blob"] == "AQID"

        # 3. Read file:// resource within allowed_roots
        r_file = bridge.read_resource(sample.as_uri())
        assert '"apex_v2"' in r_file["contents"][0]["text"]

        # 4. Missing resource raises ResourceNotFoundError
        try:
            bridge.read_resource("unknown://missing")
            assert False, "Expected ResourceNotFoundError"
        except ResourceNotFoundError:
            pass

    print("APEX2-037-R2_OK")


if __name__ == "__main__":
    main()
