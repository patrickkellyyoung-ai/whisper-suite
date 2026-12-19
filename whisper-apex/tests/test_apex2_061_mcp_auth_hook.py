import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "mcp_client"))
from mcp_auth_hook import MCPAuthHook, TokenBundle


def main():
    hook = MCPAuthHook(refresh_skew_s=30.0)
    refresh_calls = 0

    def refresher(_srv, _old):
        nonlocal refresh_calls
        refresh_calls += 1
        return TokenBundle(access_token=f"tok_{refresh_calls}", expires_at=2000.0)

    hook.configure_server("github_mcp", TokenBundle("tok_0", expires_at=1000.0), refresh_fn=refresher)

    # 1. Valid token (now=900 < 970)
    h1 = hook.get_headers("github_mcp", now=900.0)
    assert h1 == {"Authorization": "Bearer tok_0"}
    assert refresh_calls == 0

    # 2. Within skew window (now=975 >= 970) -> auto-refresh
    h2 = hook.get_headers("github_mcp", now=975.0)
    assert h2 == {"Authorization": "Bearer tok_1"}
    assert refresh_calls == 1

    # 3. 401 forced refresh
    h3 = hook.handle_unauthorized("github_mcp")
    assert h3 == {"Authorization": "Bearer tok_2"}
    assert refresh_calls == 2

    print("APEX2-061-R2_OK")


if __name__ == "__main__":
    main()
