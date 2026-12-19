(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperOutline = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class SymbolOutlineNavigator {
    constructor(lspClient) {
      this.lspClient = lspClient || null;
      this.symbols = [];
    }

    async fetchDocumentSymbols(uri) {
      if (!this.lspClient || typeof this.lspClient.request !== "function") {
        throw new Error("LSP client with request() is required");
      }
      const result = await this.lspClient.request("textDocument/documentSymbol", {
        textDocument: { uri },
      });
      this.symbols = Array.isArray(result) ? result : [];
      return this.symbols;
    }

    async goToDefinition(uri, line, character) {
      if (!this.lspClient || typeof this.lspClient.request !== "function") {
        throw new Error("LSP client with request() is required");
      }
      return this.lspClient.request("textDocument/definition", {
        textDocument: { uri },
        position: { line, character },
      });
    }

    filterSymbols(query) {
      const q = (query || "").toLowerCase();
      if (!q) return this.symbols;
      return this.symbols.filter((sym) => (sym.name || "").toLowerCase().includes(q));
    }
  }

  return { SymbolOutlineNavigator };
});
