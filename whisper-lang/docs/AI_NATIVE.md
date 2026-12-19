# AI-native Whisper applications

Whisper's AI package provides small Python runtime components for applications that use model calls. Keep provider access behind these components so an application can apply budgets, validate data, enforce privacy choices, and test offline. The examples below use the Python package API; they do not imply that every helper is available as a Whisper-language builtin.

## A local call first

`AskRuntime` accepts a handler with `(prompt, options)` and returns an `AskResponse`. This makes the same application path testable without credentials or network access:

```python
from whisper_lang.ai.ask_runtime import AskRuntime

def answer(prompt, options):
    return f"You asked: {prompt}"

runtime = AskRuntime(handler=answer, model="local-demo")
response = runtime.ask("Summarize the report", temperature=0)
if not response.ok:
    raise RuntimeError(response.error)
print(response.text)
```

Use `response.ok` and `response.error` to handle failures. An empty prompt returns a failed response. With neither a handler nor an endpoint configured, the runtime reports that no provider is configured. An endpoint makes a JSON POST with a 10-second timeout; configure provider-specific timeouts separately when using other adapters.

## Validate structured output

Do not trust model text as typed data. `structured_ask` parses JSON (including a JSON markdown fence), checks required fields and Python types, and retries invalid output. Boolean values do not satisfy integer fields.

```python
from whisper_lang.ai.structured_ask import StructuredSchema, structured_ask

schema = StructuredSchema("Task", {"title": str, "priority": int})
result = structured_ask(
    "Extract a task from: fix login", schema,
    lambda prompt: '{"title":"Fix login","priority":1}',
)
assert result.value["priority"] == 1
```

The provider callback above is deliberately local. A production callback should enforce its own transport timeout and avoid logging secrets.

## Bound usage

`Budget` requires at least one limit. For metered operations, `run` reserves an explicit upper bound before calling the provider and settles the actual `Usage` returned by a meter. If a meter fails, the reservation is conservatively charged. Deadlines use a monotonic clock and are cooperative: they cannot interrupt a provider that blocks, so the provider still needs its own timeout.

```python
from whisper_lang.ai.budget import Budget, Usage

guard = Budget(max_tokens=100)
result = guard.run(
    lambda prompt: "ok", "hello",
    reservation=Usage(tokens=20),
    meter=lambda response: Usage(tokens=3),
)
assert result == "ok"
assert guard.usage.tokens == 3
```

The counts are supplied by the caller's real tokenizer/provider meter; the library does not guess tokens from character length. A `budget(max_tokens=...)` context installs a context-local guard for helpers that call `record_usage`.

## Route with privacy in mind

`ProviderRouter.route` resolves a provider/model spec such as `ollama:llama3.2`. `execute_with_fallback` can restrict candidate names to local providers when `privacy="local"`:

```python
from whisper_lang.ai.privacy_policy import execute_with_fallback

model, text = execute_with_fallback(
    ["openai:gpt-4o-mini", "ollama:llama3.2"],
    lambda spec: "local answer",
    privacy="local",
)
assert model == "ollama:llama3.2"
```

The policy filters remote candidates; it does not itself create provider clients. If no local candidate is available it raises `PrivacyViolationError`. Choose privacy policy before sending prompts, and do not include secrets or personal data unless your application's policy permits that destination.

## Gate tools and ground answers

Treat model-proposed tool calls as untrusted input. `ToolApprovalGuard` only authorizes names in `auto_allow` or calls approved by the callback; authorization is separate from executing the tool. Validate arguments and apply ordinary application permissions before running any side effect.

For retrieval, `rag_answer(query, documents, top_k=...)` ranks supplied text and returns an answer with source indices and snippets. It is a lightweight helper, not a document store or a guarantee of factuality. Preserve the mapping from returned indices to your original source metadata and show citations with generated answers.

## Test without a provider

Use deterministic handlers and small inputs to cover successful responses, invalid structured data, budget exhaustion, local-only fallback, and denied tool calls. Avoid live provider calls in unit tests. Check response errors and exceptions as well as successful output. The regression test `tests/v10/test_whisp_705_ai_native_guide.py` exercises these paths without network access.
