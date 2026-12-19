/**
 * Whisper IDE: APEX test generation & compiler-error fix suggestions.
 */

export function suggestFixForDiagnostic(diag = {}) {
  const code = String(diag.code || "");
  const msg = String(diag.message || "");

  if (code === "E0308") {
    return {
      title: "Fix type mismatch",
      suggestion: "Convert or annotate the expression to match the expected type.",
      code,
    };
  }
  if (code === "E0382") {
    return {
      title: "Avoid use-after-move",
      suggestion: "Borrow the value with `&` or clone it before moving.",
      code,
    };
  }
  if (code === "E0425") {
    return {
      title: "Declare missing symbol",
      suggestion: "Define the variable with `let` or import it before use.",
      code,
    };
  }
  if (code === "E002") {
    return {
      title: "Fix indentation",
      suggestion: "Align block indentation to match the enclosing 4-space level.",
      code,
    };
  }
  return {
    title: "Inspect compiler diagnostic",
    suggestion: msg || "Review the highlighted span.",
    code,
  };
}

export function generateWhisperTestSnippet(fnName, params = []) {
  const args = params.map((_, i) => String(i + 1)).join(", ");
  return [
    `fn test_${fnName}():`,
    `    let res = ${fnName}(${args})`,
    `    assert res != none`,
  ].join("\n");
}

export function renderAiDebugPanelHTML(diagnostics = []) {
  const items = (Array.isArray(diagnostics) ? diagnostics : [])
    .map((d) => {
      const fix = suggestFixForDiagnostic(d);
      return `<li class="ai-fix-item"><strong>[${fix.code}] ${fix.title}:</strong> ${fix.suggestion}</li>`;
    })
    .join("\n");
  return `<section class="ai-debug-panel"><ul>${items}</ul></section>`;
}
