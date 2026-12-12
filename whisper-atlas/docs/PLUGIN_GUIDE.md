# Whisper ATLAS Plugin Developer Guide

How to add a new **model architecture** or a new **hardware backend** to
Whisper ATLAS without editing the runtime core.

Both extension points are abstract base classes in `atlas/interfaces.py` and
are reached through registries, so a plugin is a new file plus one
`register()` call. This guide is verified against the two reference plugins
that already ship:

- `atlas/arch/qwen2.py` — `Qwen2Architecture`, the architecture plugin.
- `atlas/backends/native_cuda.py` — `NativeCudaBackend`, the backend plugin.

> **Honesty rule, applies to every plugin:** report what you measured. A
> plugin that cannot run yet must return `is_available() is False` and raise
> on `forward()`; it must never return fabricated logits or a hardcoded
> "supported" report. The reference plugins follow this rule and so must
> yours — the authenticity audit (`tests/test_frenzy1_audit.py`) and the
> adversarial QA suite fail submissions that do not.

---

## 1. The two contracts

### 1.1 `ModelArchitecture` (`atlas/interfaces.py`)

```python
class ModelArchitecture(ABC):
    @abstractmethod
    def arch_name(self) -> str: ...

    @abstractmethod
    def required_tensors(self, config: dict[str, Any]) -> list[str]: ...

    @abstractmethod
    def validate(self, source: TensorSource) -> CompatibilityReport: ...
```

A plugin answers three questions:

1. **What is my canonical id?** `arch_name()` returns a string that is
   canonicalised by `canonical_arch_id()` in `atlas/arch/registry.py`:
   strip + lowercase, matching `[a-z0-9][a-z0-9._-]*`. `"Qwen2"`,
   `"  LLaMA "` and `"llama"` are therefore valid ids.
2. **What tensors must exist?** `required_tensors(config)` returns
   HuggingFace-style tensor names for a raw config mapping. The registry
   checks at registration time (when you pass `sample_config=`) that the
   result is a list of unique, non-empty strings.
3. **Does this source satisfy the contract?** `validate(source)` reads the
   source's metadata and tensor table via the `TensorSource` interface
   (`format_name`, `metadata`, `list_tensors`, `read_tensor_view`, `close`)
   and returns a `CompatibilityReport`.

`CompatibilityReport` carries `format_name`, the detected `architecture`,
a `CompatibilityLevel`, a `supported` bool and a list of human-readable
`reasons`. Levels in `atlas/interfaces.py`:

```
DISCOVERED -> PARSED -> ARCHITECTURE_RECOGNIZED -> TENSORS_SUPPORTED
           -> BACKEND_SUPPORTED -> INFERENCE_VERIFIED
```

Climb only as far as the evidence allows. Qwen2 stops at
`TENSORS_SUPPORTED` after checking every required tensor's shape and dtype,
and returns `ARCHITECTURE_RECOGNIZED` with reasons when the config is wrong.

### 1.2 `ExecutionBackend` (`atlas/interfaces.py`)

```python
class ExecutionBackend(ABC):
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def device_info(self) -> dict[str, Any]: ...

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def load_model(self, source: TensorSource, profile: dict[str, Any]) -> Any: ...

    @abstractmethod
    def unload_model(self, handle: Any) -> None: ...

    @abstractmethod
    def forward(self, handle: Any, token_ids: list[int],
                kv_cache: Any | None = None) -> Any: ...
```

`name()` is the registry key (`"cpu-native"`, `"native-cuda"`,
`"torch-cuda"`). `device_info()` is diagnostic JSON surfaced by the API and
dashboard. `is_available()` must probe reality (library present, ABI
version, required symbols, `torch.cuda.is_available()`), not assume.
`load_model()` returns an opaque handle; `forward()` returns logits for the
last token; `unload_model()` must be idempotent and safe on all failure
paths.

---

## 2. Adding a model architecture

Use `atlas/arch/qwen2.py` as the template. The parts that matter:

### 2.1 Config parsing

`Qwen2Architecture` normalises both GGUF key/value metadata and HuggingFace
`config.json` into one canonical mapping, then `parse_config()` validates it
into an immutable `Qwen2Config` dataclass, raising `Qwen2ConfigError` with
**every** problem listed rather than failing on the first one. Validation
covers positive integers, GQA divisibility (`num_attention_heads %
num_key_value_heads == 0`), even `head_dim` for RoPE, `0 < rms_norm_eps < 1`,
positive `rope_theta`, and sliding-window bounds.

Two GGUF-specific details from `atlas/arch/qwen2.py::_config_mapping`:

- Metadata keys are prefixed with the architecture id, e.g.
  `qwen2.embedding_length`, `qwen2.block_count`,
  `qwen2.attention.head_count_kv`, `qwen2.rope.freq_base`.
- gguf stores dims innermost-first, so shape comparison also accepts the
  reversed tuple when `format_name() == "gguf"`.
- llama.cpp omits `output.weight` for tied embeddings; Qwen2 treats its
  absence as `tie_word_embeddings=True`.

Tensor names go through `atlas/sources/name_map.py`
(`to_logical(name, strict=False)` / `from_logical(name, HF)`) so GGUF and
Safetensors spellings collapse to one logical name such as
`layers.0.attn.q.weight`.

### 2.2 Required tensors

`expected_tensors(cfg)` returns a `logical name -> exact HF shape` dict for
every required tensor, including Qwen2's Q/K/V projection biases. The plugin
then maps those logical names to the public HF spelling in
`required_tensors()`:

```python
cfg = parse_config(config, vocab_hint=config.get("vocab_size") or 1)
return [from_logical(name, HF) for name in expected_tensors(cfg)]
```

Test-time hints (`vocab_hint`, `tie_hint`) let `validate()` infer
`vocab_size` from the embedding shape and tie-ness from tensor presence
without inventing metadata.

### 2.3 `validate()` — the compatibility climb

1. Read `format_name()`, `list_tensors()`, then metadata. Any exception
   becomes a clean unsupported report (`DISCOVERED`), never a crash.
2. `identify(raw)` must return your arch id; if not, stop at `PARSED` and
   say which architecture was seen instead.
3. Parse config; failure stops at `ARCHITECTURE_RECOGNIZED` with reasons.
4. Check every required tensor: presence, exact shape (reversed allowed for
   GGUF), dtype membership (`FLOAT_DTYPES` for norms/biases, `WEIGHT_DTYPES`
   for weights). Missing QKV biases are named individually.
5. Only with zero reasons return `CompatibilityLevel.TENSORS_SUPPORTED` and
   `supported=True`.

### 2.4 Registering

`ArchitectureRegistry` in `atlas/arch/registry.py` is thread-safe and
registration is atomic: every check runs before anything is mutated, so a
rejected registration changes nothing.

```python
from atlas.arch.registry import default_registry
from atlas.arch.qwen2 import Qwen2Architecture

registry = default_registry()          # empty until something registers
arch_id = registry.register(
    Qwen2Architecture(),
    aliases=("qwen2forcausallm",),     # optional extra ids
    sample_config=golden_config,       # optional: validates required_tensors()
)
```

Rules enforced by `register()`:

- Pass an **instance**, not a class (`register(Qwen2Architecture)` raises).
- Re-registering a live id requires `replace=True`; otherwise
  `DuplicateArchitectureError`.
- An alias may not collide with another plugin's id or alias.
- `@registry.plugin(aliases=(...))` is the decorator form if you prefer it.
- `find()` returns `None`; `get()` raises `UnsupportedArchError` listing
  what is registered.
- `validate_source(source)` detects the arch from metadata (looks at
  `general.architecture`, then `model_type`, then `architecture`) and
  delegates to the plugin.

Nothing imports every architecture eagerly: importing
`atlas.arch.registry` pulls in only `atlas.errors` and `atlas.interfaces`.
A deployment registers the plugins it ships.

### 2.5 Checklist for an architecture plugin

- [ ] New module under `atlas/arch/<name>.py` with `ARCH = "<id>"`.
- [ ] Canonical config dataclass + parser that lists all problems.
- [ ] `expected_tensors()` with exact shapes; biases and norms included.
- [ ] `validate()` that climbs only as far as the evidence allows.
- [ ] `required_tensors()` returning HF spellings via `from_logical`.
- [ ] Golden GGUF **and** Safetensors fixtures validating to
      `TENSORS_SUPPORTED`, plus negative cases (missing bias, wrong shape,
      bad dtype, wrong arch).
- [ ] Registered through `ArchitectureRegistry.register(..., sample_config=)`.

---

## 3. Adding a hardware backend

Use `atlas/backends/native_cuda.py` as the template.

### 3.1 Library loading and honest availability

`NativeCudaBackend` resolves the native library from, in order: an explicit
`library_path` argument, the `ATLAS_CORE_DLL` environment variable, the
usual `target/debug` and `target/release` build outputs, and
`atlas/_native/atlas_core.dll`. The search list comes from
`_candidate_libraries()` in `atlas/backends/cpu_native.py`.

Availability is a three-part probe, not a guess:

```python
ABI_SUPPORTED = 1
FFI_SYMBOLS = ("atlas_cuda_load", "atlas_cuda_forward", "atlas_cuda_unload")

def is_available(self) -> bool:
    if self._abi_version() != ABI_SUPPORTED:
        return False
    return all(self._ffi_present().values())
```

Until the real CUDA FFI ships, `is_available()` is `False`, `load_model()`
still registers a validated handle, and `forward()` raises
`BackendFailureError` with the probe reason instead of fabricating logits.
`device_info()` reports `library_path`, `abi_version`, per-symbol
`ffi_symbols`, `ffi_available`, `load_error` and `pytorch_required: False`.

### 3.2 Testability without hardware

The constructor accepts an injected library object:

```python
NativeCudaBackend(library_path=None, library=fake_lib, device_index=0)
```

When `library` is injected it is used as-is. Two call conventions exist:

- **Real `ctypes.CDLL`:** the per-token ABI
  `atlas_cuda_forward(handle, token_id u32, pos, out f32*, out_len) -> i32`,
  returning the last token's logits; `atlas_cuda_vocab_size(handle)` sizes
  the output buffer.
- **Injected Python test double:** `load(path, profile_json) -> handle`,
  `forward(handle, tokens) -> token list`, `unload(handle)`.

That is how the backend is unit-tested on machines with no GPU.

### 3.3 Lifecycle rules

- `load_model()` type-checks the `TensorSource` and profile, rejects a
  non-CUDA `profile["device"]`, rejects an empty tensor set, and allocates a
  monotonically increasing handle id.
- `forward()` rejects unknown, foreign or already-unloaded handles and
  non-integer token ids; it never silently no-ops.
- `unload_model()` releases the native handle exactly once and marks the
  handle unloaded. A second unload is an error.
- `device_info()["live_handles"]` counts non-unloaded handles.

### 3.4 Registering

`BackendRegistry` in `atlas/backends/registry.py` keys backends by
`name()`, rejects duplicates unless `replace=True`, and probes every
backend in `probe_all()` (a probe exception is reported, not hidden).

```python
from atlas.backends.registry import default_registry

registry = default_registry()   # cpu-native + native-cuda + torch-cuda
registry.register(MyBackend())  # or replace=True to override an id
backend = registry.select(profile, prefer="cuda", strict=False)
```

`select()` precedence: `prefer="cpu"` → `cpu-native`; otherwise an
available `torch-cuda`, then `native-cuda`, then a clean fallback to
`cpu-native`. `strict=True` raises `NoAvailableBackendError` instead of
returning an unavailable backend. `select_best` is an alias of `select`.

### 3.5 Checklist for a backend plugin

- [ ] New module under `atlas/backends/<name>.py` implementing all six ABC
      methods.
- [ ] `name()` unique in the registry.
- [ ] `is_available()` probes ABI version and every required symbol (or the
      real runtime API) and returns `False` when anything is missing.
- [ ] `forward()` raises a typed error with the probe reason when
      unavailable; no hardcoded tensors, no zero logits.
- [ ] Handle validation on forward/unload; unload is one-shot.
- [ ] Injectable library/path so tests run without hardware.
- [ ] Registered via `BackendRegistry.register()`.

---

## 4. Test your plugin

Run the plugin's own self-test first — both reference plugins ship one:

```bash
python atlas/arch/qwen2.py          # prints ATLAS-082 PASS
python -m tests.mutation_anticheat  # prints FRENZY1_AUDIT_PASS
```

Then the repository suites:

```bash
python -m pytest tests -q
cargo test --manifest-path atlas_core/Cargo.toml
```

A plugin submission is only valid when the guide's contracts still hold and
the real tests pass. Include the test output in the ticket receipt —
`runner_cli.py smoke` → `mint` → `check` — and finish through the shared
`finish_ticket`, never by editing the database directly.
