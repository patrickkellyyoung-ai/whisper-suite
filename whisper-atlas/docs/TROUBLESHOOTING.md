r"""# Troubleshooting Whisper ATLAS

This guide uses PowerShell from the repository root. Commands marked as probes
are read-only; they do not download weights or change model files.

## GPU driver or CUDA is unavailable

Start by checking whether Windows can see the NVIDIA driver:

```powershell
nvidia-smi
```

If PowerShell reports that the command is not found, install or repair the
NVIDIA display driver, open a new terminal, and retry. If `nvidia-smi` works
but ATLAS reports no CUDA device, check the selected backend and its runtime
requirements. The Python `torch-cuda` backend additionally needs a compatible
CUDA-enabled PyTorch installation; the native backend loads the driver/runtime
libraries dynamically and does not require `nvcc` at compile time. Do not
assume that installing the CUDA toolkit fixes a missing or incompatible driver.

Inspect the ATLAS hardware probe without initializing model weights:

```powershell
python -m atlas.backends.torch_cuda_device
```

Run it from the project root with the project's Python environment active. A
CPU-only machine may correctly report that CUDA is unavailable; select the CPU
backend in that case. Check the selected device index if multiple GPUs are
installed.

## Out-of-memory errors

Check current device usage before loading a model:

```powershell
nvidia-smi
```

Close other GPU workloads, select a GPU with enough free memory, or choose a
smaller model or lower-memory supported quantization. Leave room for the
context/KV cache and temporary activations; parameter-file size alone is not a
VRAM estimate. ATLAS placement reports distinguish file-backed mmap size from
physical resident VRAM. A mapped model can therefore appear large without the
whole file being resident in GPU memory. If the requested allocation still
does not fit, use a CPU or supported partial-offload profile rather than
repeatedly retrying the same allocation.

## Quantization or tensor format is rejected

Confirm the detected file format and tensor metadata before changing the model:

```powershell
python -m atlas.cli.main inspect .\path\to\model.gguf
```

Use the actual model path in place of the example. An unsupported dtype or
missing scale is a compatibility error, not evidence that the file should be
rewritten. Check the backend's supported dtype list and the source metadata for
the named tensor. GGUF quantization variants are not interchangeable: a
backend may support Q8_0 while rejecting another quantization family. Preserve
the source file and use a supported model/quantization or backend.

## Local API connection or firewall trouble

The HTTP server defaults to `127.0.0.1`, so it accepts connections from the
same machine only. Start it with the desired port, then probe its readiness
route locally:

```powershell
python -m atlas.api.server --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
Invoke-WebRequest http://127.0.0.1:8000/health
```

`/health` reports liveness; `/ready` reports whether the runtime is ready to
serve inference and can return HTTP 503 before a model is ready:

```powershell
Invoke-WebRequest http://127.0.0.1:8000/ready
```

If the connection fails, verify the server process and port, then check whether
another local process owns port 8000. The server can select an ephemeral port
when its API is started programmatically; use the address printed at startup.
Do not expose the API to a LAN or the public internet by changing the bind host
unless you have deliberately configured network access controls and
authentication appropriate to that deployment. A local firewall rule cannot
make a loopback-only listener reachable from another computer.

## Commands checked against this checkout

The server default bind address and CLI flags are defined in
`atlas/api/server.py`; the hardware probe is in
`atlas/backends/torch_cuda_device.py`; tensor inspection is exposed by
`atlas/cli/main.py`. Verify commands from the repository root and substitute
real model paths. Hardware-dependent commands require the corresponding GPU,
driver, and model fixtures.
"""
