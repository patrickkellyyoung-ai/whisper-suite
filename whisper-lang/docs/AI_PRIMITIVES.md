# Whisper Lang v2 AI primitives

These features span the canonical parser, specialized execution paths, and the full Whisper VM. Parsing a construct does not automatically make it executable in every backend.

## Tensor source to CPU

Tensor annotations use `tensor<Element, [dimension, ...]>`. Static checking follows right-aligned broadcasting. `@` lowers to matrix multiplication; for a dense layer, compute the product before broadcasting a one-dimensional bias. The CPU runner currently uses float64 tensors and supports straight-line functions, immutable bindings, and return values.

```pycon
>>> from whisper_lang.frontend.unified_parser import parse_module
>>> from whisper_lang.stdlib.tensor import Tensor
>>> from whisper_lang.v2_ai.tensor_ir import lower_tensor_function
>>> source = "fn dense(x: tensor<f64, [2, 2]>, w: tensor<f64, [2, 1]>, b: tensor<f64, [1]>) { return x @ w + b }"
>>> plan = lower_tensor_function(parse_module(source).items[0])
>>> plan.run_cpu({"x": Tensor([[1, 2], [3, 4]]), "w": Tensor([[5], [6]]), "b": Tensor([2])}).tolist()
[[19.0], [41.0]]
```

In typed parameters, a symbolic dimension must agree across parameters when used with the same symbol; `?` accepts any extent. `shape_diagnostics.diagnose_tensor_source` reports incompatible expressions with original source spans.

## Typed prompts and structured output

Write `prompt "Summarize {title:str} in {words:int} words"`. Slots accept `str`, `int`, `float`, `bool`, or `json`; double braces insert literal braces. A string slot produces text, not a second template evaluation. Templates are not security boundaries: send only data appropriate for the configured provider and validate generated output.

```pycon
>>> prompt = parse_module('fn write() { return prompt "Summarize {title:str} in {words:int} words." }').items[0].body.body[0].value
>>> prompt.template.render({"title": "{words:int}", "words": 80})
'Summarize {words:int} in 80 words.'
>>> prompt.template.check_types({"title": "str", "words": "bool"})
Traceback (most recent call last):
...
whisper_lang.v2_ai.prompt_literals.PromptLiteralError: Slot 'words' expects int, got bool
```

Compile `schema` declarations with `compile_schema`. Fields marked `?` are nullable but still required, and objects reject unknown fields. Embedded definitions are emitted as local JSON Schema references. Use a JSON Schema validator on model output.

```pycon
>>> from whisper_lang.v2_ai.schema_type import compile_schema
>>> schema = compile_schema("schema Report { title: str, pages: int? }", "Report")
>>> schema["required"], schema["additionalProperties"]
(['title', 'pages'], False)
>>> schema["properties"]["pages"]
{'anyOf': [{'type': 'integer'}, {'type': 'null'}]}
```

## Local ATLAS and streams

`import atlas` in the full VM exposes `atlas.infer(model, prompt)` and `atlas.embed(model, text)`. They use the OpenAI-compatible endpoints `/v1/chat/completions` and `/v1/embeddings`. Set `WHISPER_ATLAS_URL` for your local server, then supply model names the server supports. The stdlib defaults to `http://127.0.0.1:11435`; the streaming example defaults to `http://127.0.0.1:18950`.

`stream<T>` and `for await` are recognized by the canonical frontend. Use `AsyncStream` and `run_for_await` with a host body evaluator: the runtime pulls one item at a time and closes the producer on break or cancellation. The `.wh` CLI chat example instead consumes the ATLAS SSE iterator in the full VM.

```powershell
python .\whisper_lang\v2_ai\ex_atlas_chat.py --model local-chat "Summarize this release"
python .\whisper_lang\v2_ai\ex_wh_rag.py .\documents.json "GPU shader examples" --model local-embed --top 3
```

For semantic search, the corpus is a JSON array of objects with unique `id` and `text` strings. `--answer-model` asks a second local model for a cited answer using only the selected excerpts.

## WebGPU shaders

Place `shader wgsl { ... }` at module level. Whisper preserves the WGSL body verbatim. `compile_shader(device, block, entry_point=...)` validates and returns a dispatch object. Pass explicit host bindings when binding slots must follow a fixed ABI. Workgroup sizes must be integer literals for the current validator; the backend may not enforce device limits for override-dependent workgroup sizes.

```pycon
>>> from whisper_lang.v2_ai.wgsl_codegen import extract_shader
>>> block = extract_shader("shader wgsl { @compute @workgroup_size(1) fn main() {} }")
>>> block.code.strip()
'@compute @workgroup_size(1) fn main() {}'
```

Use `uniform_layout` to compute member offsets and array or matrix strides. The verifier rejects incompatible layouts rather than padding shader declarations implicitly. Enable standard uniform layout or `shader-f16` only when the device supports the corresponding feature.

```powershell
python .\whisper_lang\v2_ai\ex_gpu_shader.py --demo
python .\whisper_lang\v2_ai\pillar1_smoke.py --model local-chat 7 -3 10 4
python .\whisper_lang\v2_ai\docs_ai_prims.py
```

The commands assume you are in the Whisper Lang project root. The GPU examples require `wgpu` and a compatible adapter; the last command runs the guide's offline examples.
