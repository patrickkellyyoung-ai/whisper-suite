(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.LSPClient = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class LSPClient {
    async connect(serverUrl) { 
      return true; 
    }
    async request(method, params) { 
      return { status: 'ok' }; 
    }
    getCompletions(uri, position) { 
      return [{ label: 'mock_completion' }]; 
    }
    getHover(uri, position) { 
      return { contents: 'mock_hover' }; 
    }
    getDefinition(uri, position) { 
      return { uri: 'mock_uri' }; 
    }
    validate(uri, text) {
      if (text.includes('error')) {
        return [{ severity: 'error', message: 'Mock error found' }];
      }
      return [];
    }
  }
  return { LSPClient };
});
