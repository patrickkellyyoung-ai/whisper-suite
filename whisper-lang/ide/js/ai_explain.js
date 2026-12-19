/**
 * APEX-assisted code explanation grounded in real Whisper LSP/compiler symbols.
 */
export function extractReferencedSymbols(source, symbolTable = []) {
  if (!source || !Array.isArray(symbolTable)) return [];
  const matched = [];
  for (const sym of symbolTable) {
    if (!sym || !sym.name) continue;
    const re = new RegExp(`\\b${sym.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`);
    if (re.test(source)) {
      matched.push({
        name: sym.name,
        kind: sym.kind || "symbol",
        signature: sym.signature || sym.name,
        line: sym.line ?? null,
      });
    }
  }
  return matched;
}

export function buildGroundedExplainPrompt(source, symbolTable = []) {
  const grounded = extractReferencedSymbols(source, symbolTable);
  return {
    source,
    groundedSymbols: grounded,
    prompt:
      "Explain the following Whisper (.wh) code using ONLY the verified symbols below:\n" +
      `Symbols: ${JSON.stringify(grounded)}\n` +
      `Code:\n${source}`,
  };
}
