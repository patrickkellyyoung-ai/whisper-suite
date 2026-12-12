/**
 * Whisper APEX MCP Server Configuration UI.
 */

export function validateMcpConfig(cfg = {}) {
  const name = String(cfg.name || "").trim();
  const transport = String(cfg.transport || "stdio").toLowerCase();
  if (!name) {
    return { valid: false, error: "Server name is required" };
  }
  if (transport !== "stdio" && transport !== "http") {
    return { valid: false, error: `Unsupported transport: ${transport}` };
  }
  if (transport === "stdio" && !String(cfg.command || "").trim()) {
    return { valid: false, error: "stdio transport requires a command" };
  }
  if (transport === "http" && !String(cfg.url || "").trim()) {
    return { valid: false, error: "http transport requires a url" };
  }
  return { valid: true, error: null };
}

export function renderMcpSetupHTML(servers = []) {
  const rows = (Array.isArray(servers) ? servers : [])
    .map(
      (s) => `
      <div class="mcp-server-row" data-name="${String(s.name || "")}">
        <strong>${String(s.name || "")}</strong>
        <span class="mcp-transport">${String(s.transport || "stdio")}</span>
        <span class="mcp-status">${s.enabled !== false ? "enabled" : "disabled"}</span>
      </div>`
    )
    .join("\n");

  return `
    <section class="mcp-setup-panel">
      <h3>MCP Servers (${Array.isArray(servers) ? servers.length : 0})</h3>
      <div class="mcp-server-list">${rows}</div>
    </section>
  `.trim();
}
