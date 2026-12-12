# ATLAS Compatibility Matrix

Generated: 2026-12-12T05:54:05.673509+00:00

**Only VERIFIED cells are supported by this run.** UNAVAILABLE, ERROR,
FAILED and UNTESTED never imply inference support. A passing refusal
test, a parsed header, and precomputed golden logits are not inference.
Cells not listed here are unverified, not implicitly supported.

Verified: 2 / 108.
Scope: bundled tiny Llama/Qwen2 golden models, three storage layouts,
and the cpu-native, torch-cuda and native-cuda backends on this host.
This is fixture-level evidence, not a claim about all external models.
F32+I8 means the mixed sidecar-scale fixture, NOT packed GGML Q8_0.

Each available fixture/backend pair runs in an isolated subprocess.
Float logits must match the independent golden reference at absolute
and relative tolerance 1e-4, with exact top-1 and top-5 agreement.
Native per-token ABIs verify the final position only; Torch verifies
all prompt positions. No CPU fallback can verify a CUDA cell.

Reproduce with the recorded Python executable:
`python scripts\build_compat_matrix.py`.
See COMPATIBILITY.json for commands, exit codes, stdout/stderr,
numerical metrics, device info, and input/runtime SHA-256 hashes.

| Format | Architecture | Dtype | Backend | Result | Evidence |
| --- | --- | --- | --- | --- | --- |
| gguf | llama | f32 | cpu-native | FAILED | last-position logits: max_abs 1.72903 exceeds atol 0.0001; relative_err 1 exceeds rtol 0.0001; top5_agreement 0.000 below 1.000 |
| gguf | llama | f32 | torch-cuda | ERROR | er\_work\pytorch\pytorch\pytorch\torch\csrc\utils\tensor_new.cpp:1567.) view = torch.frombuffer(mm, dtype=dtype, count=count, offset=offset) Traceback (most recent call last): File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 297, in <module> raise SystemExit(main()) ^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 281, in main print(json.dumps(verify_cell(args.worker, args.backend), allow_nan=False)) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 133, in verify_cell handle = backend.load_model( ^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_backend.py", line 111, in load_model model = self._factory(source, device=device) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 226, in from_source return cls(source, config=config, device=device) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 133, in __init__ self._copy_weights(weights) File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 190, in _copy_weights put(m.embed_tokens.weight, w["model.embed_tokens.weight"]) File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 187, in put raise ValueError(f"shape mismatch: model {tuple(param.shape)} vs source {tuple(tensor.shape)}") ValueError: shape mismatch: model (256, 64) vs source (64, 256) |
| gguf | llama | f32 | native-cuda | UNAVAILABLE | {"abi_supported": 1, "abi_version": 1, "cuda_device_count": null, "device": "cuda:0", "device_index": 0, "ffi_available": false, "ffi_symbols": {"atlas_cuda_forward": false, "atlas_cuda_load": false, "atlas_cuda_unload": false}, "library_path": "C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas\\target\\debug\\atlas_core.dll", "live_handles": 0, "load_error": null, "name": "native-cuda", "pytorch_required": false} |
| gguf | llama | f16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | f16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | f16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | bf16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | bf16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | bf16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | q8_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | q8_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | q8_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | q4_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | q4_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | q4_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | llama | f32+i8 | cpu-native | FAILED | last-position logits: max_abs 1.72903 exceeds atol 0.0001; relative_err 1 exceeds rtol 0.0001; top5_agreement 0.000 below 1.000 |
| gguf | llama | f32+i8 | torch-cuda | ERROR | er\_work\pytorch\pytorch\pytorch\torch\csrc\utils\tensor_new.cpp:1567.) view = torch.frombuffer(mm, dtype=dtype, count=count, offset=offset) Traceback (most recent call last): File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 297, in <module> raise SystemExit(main()) ^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 281, in main print(json.dumps(verify_cell(args.worker, args.backend), allow_nan=False)) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 133, in verify_cell handle = backend.load_model( ^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_backend.py", line 111, in load_model model = self._factory(source, device=device) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 226, in from_source return cls(source, config=config, device=device) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 133, in __init__ self._copy_weights(weights) File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 190, in _copy_weights put(m.embed_tokens.weight, w["model.embed_tokens.weight"]) File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 187, in put raise ValueError(f"shape mismatch: model {tuple(param.shape)} vs source {tuple(tensor.shape)}") ValueError: shape mismatch: model (256, 64) vs source (64, 256) |
| gguf | llama | f32+i8 | native-cuda | UNAVAILABLE | {"abi_supported": 1, "abi_version": 1, "cuda_device_count": null, "device": "cuda:0", "device_index": 0, "ffi_available": false, "ffi_symbols": {"atlas_cuda_forward": false, "atlas_cuda_load": false, "atlas_cuda_unload": false}, "library_path": "C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas\\target\\debug\\atlas_core.dll", "live_handles": 0, "load_error": null, "name": "native-cuda", "pytorch_required": false} |
| gguf | qwen2 | f32 | cpu-native | FAILED | last-position logits: max_abs 1.70093 exceeds atol 0.0001; relative_err 1 exceeds rtol 0.0001; top5_agreement 0.000 below 1.000 |
| gguf | qwen2 | f32 | torch-cuda | ERROR | er\_work\pytorch\pytorch\pytorch\torch\csrc\utils\tensor_new.cpp:1567.) view = torch.frombuffer(mm, dtype=dtype, count=count, offset=offset) Traceback (most recent call last): File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 297, in <module> raise SystemExit(main()) ^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 281, in main print(json.dumps(verify_cell(args.worker, args.backend), allow_nan=False)) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 133, in verify_cell handle = backend.load_model( ^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_backend.py", line 111, in load_model model = self._factory(source, device=device) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 226, in from_source return cls(source, config=config, device=device) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 133, in __init__ self._copy_weights(weights) File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 190, in _copy_weights put(m.embed_tokens.weight, w["model.embed_tokens.weight"]) File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\torch_cuda_model.py", line 187, in put raise ValueError(f"shape mismatch: model {tuple(param.shape)} vs source {tuple(tensor.shape)}") ValueError: shape mismatch: model (256, 64) vs source (64, 256) |
| gguf | qwen2 | f32 | native-cuda | UNAVAILABLE | {"abi_supported": 1, "abi_version": 1, "cuda_device_count": null, "device": "cuda:0", "device_index": 0, "ffi_available": false, "ffi_symbols": {"atlas_cuda_forward": false, "atlas_cuda_load": false, "atlas_cuda_unload": false}, "library_path": "C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas\\target\\debug\\atlas_core.dll", "live_handles": 0, "load_error": null, "name": "native-cuda", "pytorch_required": false} |
| gguf | qwen2 | f16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | f16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | f16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | bf16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | bf16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | bf16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | q8_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | q8_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | q8_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | q4_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | q4_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | q4_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | f32+i8 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | f32+i8 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| gguf | qwen2 | f32+i8 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | f32 | cpu-native | ERROR | Traceback (most recent call last): File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 297, in <module> raise SystemExit(main()) ^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 281, in main print(json.dumps(verify_cell(args.worker, args.backend), allow_nan=False)) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 133, in verify_cell handle = backend.load_model( ^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\cpu_native.py", line 225, in load_model raise BackendFailureError(cause="atlas_cpu_load returned a null handle") atlas.errors.BackendFailureError: Backend failure. |
| safetensors | llama | f32 | torch-cuda | VERIFIED | all-position logits: golden numerical parity |
| safetensors | llama | f32 | native-cuda | UNAVAILABLE | {"abi_supported": 1, "abi_version": 1, "cuda_device_count": null, "device": "cuda:0", "device_index": 0, "ffi_available": false, "ffi_symbols": {"atlas_cuda_forward": false, "atlas_cuda_load": false, "atlas_cuda_unload": false}, "library_path": "C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas\\target\\debug\\atlas_core.dll", "live_handles": 0, "load_error": null, "name": "native-cuda", "pytorch_required": false} |
| safetensors | llama | f16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | f16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | f16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | bf16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | bf16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | bf16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | q8_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | q8_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | q8_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | q4_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | q4_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | q4_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | f32+i8 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | f32+i8 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | llama | f32+i8 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | f32 | cpu-native | ERROR | Traceback (most recent call last): File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 297, in <module> raise SystemExit(main()) ^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 281, in main print(json.dumps(verify_cell(args.worker, args.backend), allow_nan=False)) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 133, in verify_cell handle = backend.load_model( ^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\cpu_native.py", line 225, in load_model raise BackendFailureError(cause="atlas_cpu_load returned a null handle") atlas.errors.BackendFailureError: Backend failure. |
| safetensors | qwen2 | f32 | torch-cuda | FAILED | all-position logits: max_abs 0.61045 exceeds atol 0.0001; relative_err 0.319659 exceeds rtol 0.0001; top5_agreement 0.000 below 1.000 |
| safetensors | qwen2 | f32 | native-cuda | UNAVAILABLE | {"abi_supported": 1, "abi_version": 1, "cuda_device_count": null, "device": "cuda:0", "device_index": 0, "ffi_available": false, "ffi_symbols": {"atlas_cuda_forward": false, "atlas_cuda_load": false, "atlas_cuda_unload": false}, "library_path": "C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas\\target\\debug\\atlas_core.dll", "live_handles": 0, "load_error": null, "name": "native-cuda", "pytorch_required": false} |
| safetensors | qwen2 | f16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | f16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | f16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | bf16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | bf16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | bf16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | q8_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | q8_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | q8_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | q4_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | q4_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | q4_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | f32+i8 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | f32+i8 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors | qwen2 | f32+i8 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | f32 | cpu-native | ERROR | Traceback (most recent call last): File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 297, in <module> raise SystemExit(main()) ^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 281, in main print(json.dumps(verify_cell(args.worker, args.backend), allow_nan=False)) ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\scripts\build_compat_matrix.py", line 133, in verify_cell handle = backend.load_model( ^^^^^^^^^^^^^^^^^^^ File "C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\backends\cpu_native.py", line 225, in load_model raise BackendFailureError(cause="atlas_cpu_load returned a null handle") atlas.errors.BackendFailureError: Backend failure. |
| safetensors_sharded | llama | f32 | torch-cuda | VERIFIED | all-position logits: golden numerical parity |
| safetensors_sharded | llama | f32 | native-cuda | UNAVAILABLE | {"abi_supported": 1, "abi_version": 1, "cuda_device_count": null, "device": "cuda:0", "device_index": 0, "ffi_available": false, "ffi_symbols": {"atlas_cuda_forward": false, "atlas_cuda_load": false, "atlas_cuda_unload": false}, "library_path": "C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas\\target\\debug\\atlas_core.dll", "live_handles": 0, "load_error": null, "name": "native-cuda", "pytorch_required": false} |
| safetensors_sharded | llama | f16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | f16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | f16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | bf16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | bf16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | bf16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | q8_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | q8_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | q8_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | q4_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | q4_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | q4_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | f32+i8 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | f32+i8 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | llama | f32+i8 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f32 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f32 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f32 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | bf16 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | bf16 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | bf16 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | q8_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | q8_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | q8_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | q4_0 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | q4_0 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | q4_0 | native-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f32+i8 | cpu-native | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f32+i8 | torch-cuda | UNTESTED | No golden fixture; no support claim. |
| safetensors_sharded | qwen2 | f32+i8 | native-cuda | UNTESTED | No golden fixture; no support claim. |

<!-- ATLAS PHASE 2 TEST MATRIX -->
## Phase 2 component test evidence

Component tests only; not full-model inference, backend parity or cross-product compatibility.

| Kind | Component | Status | Evidence |
| --- | --- | --- | --- |
| quantization | Q4_0 | TESTED | 1 passing component tests |
| quantization | Q5_0 | TESTED | 2 passing component tests |
| quantization | Q8_0 | TESTED | 1 passing component tests |
| quantization | Q2_K | TESTED | 1 passing component tests |
| quantization | Q3_K | TESTED | 1 passing component tests |
| quantization | Q4_K | TESTED | 1 passing component tests |
| quantization | Q5_K | TESTED | 10 passing component tests |
| quantization | Q6_K | TESTED | 1 passing component tests |
| quantization | IQ4_XS | TESTED | 2 passing component tests |
| quantization | IQ4_NL | TESTED | 6 passing component tests |
| quantization | IQ3_S | TESTED | 1 passing component tests |
| quantization | IQ3_XXS | TESTED | 1 passing component tests |
| quantization | IQ2_S | TESTED | 3 passing component tests |
| quantization | IQ2_XS | TESTED | 12 passing component tests |
| architecture | llama | FAILED | exit=5, passed=0, failed=0, skipped=0 |
| architecture | llama-moe | TESTED | 1 passing component tests |
| architecture | qwen2 | TESTED | 1 passing component tests |
| architecture | qwen2-moe | UNVERIFIED | component test source is missing |
| architecture | qwen3 | TESTED | 4 passing component tests |
| architecture | qwen35 | TESTED | 4 passing component tests |
| architecture | qwen35-moe | FAILED | exit=5, passed=0, failed=0, skipped=0 |
| architecture | qwen4exp | FAILED | exit=5, passed=0, failed=0, skipped=0 |
| architecture | deepseek2 | FAILED | exit=5, passed=0, failed=0, skipped=0 |
| architecture | gemma4 | TESTED | 1 passing component tests |
| architecture | mistral3 | FAILED | exit=5, passed=0, failed=0, skipped=0 |
| architecture | gpt-oss | TESTED | 1 passing component tests |
| architecture | mellum2 | TESTED | 1 passing component tests |
| architecture | muse-glimmer | FAILED | exit=5, passed=0, failed=0, skipped=0 |
