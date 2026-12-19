# Whisper ATLAS v3 native cutover

## What changed

- The native v3 entry point provides serving, device diagnosis, a numerical
  benchmark, and GGUF or safetensors inspection. You no longer need to start a
  separate llama-server to invoke that entry point. This does not certify every
  model or backend combination or imply that legacy compatibility code was
  removed from the repository.
- Native backend choices are `auto`, `cpu`, `cuda`, and `wgpu`. Start with
  `auto`; use `--backend cpu` to isolate device or driver issues. Run the doctor
  on each deployment host rather than assuming that a backend is available.
- The unified HTTP service retains the OpenAI-compatible routes clients use.
  Point the SDK base URL at the new server's `/v1`, not at a completion route.

## Cut over

From the ATLAS checkout, using the Python environment that runs ATLAS:

```powershell
python -m atlas.native.cutover.atlas_v3_cli --doctor --backend auto --json
python -m atlas.native.cutover.atlas_v3_cli --inspect "C:\models\your-model.gguf" --json
python -m atlas.native.cutover.atlas_v3_cli --bench --backend cpu --size 257 --repeats 2 --json
```

Replace the example model path with a real local file. Inspection reads the
header and does not prove that inference works. The CPU benchmark should
report `verified: true` and a near-zero `max_abs_error`; it measures vector
addition, not model generation speed.

Start the new instance on an unused loopback port, with a separate SQLite
registry so the old instance can stay untouched during verification:

```powershell
python -m atlas.native.cutover.atlas_v3_cli --serve --host 127.0.0.1 --port 18951 --db atlas-v3-stage.sqlite3 --backend auto --preload "C:\models\your-model.gguf"
```

From a second terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:18951/health
Invoke-RestMethod http://127.0.0.1:18951/ready
Invoke-RestMethod http://127.0.0.1:18951/v1/models
```

Confirm readiness and select the intended model ID from `/v1/models`. Verify
both JSON completion and streamed completion on `/v1/chat/completions` using
that model and a representative prompt. Check the content and the stream's
`[DONE]` marker. Do not switch clients on the strength of `/health` alone.

Once the checks pass, update clients to `http://127.0.0.1:18951/v1` (or repeat
the verified configuration on the intended production port). Keep the old
instance and registry intact until the client smoke checks pass.

## Roll back

Restore the previous client base URL and model ID first, then confirm a
completion against the previous instance. Stop only the new instance. Keep
the staged registry and logs for diagnosis; do not overwrite the old registry
with the staged one.

## Verify this guide

Run `python -m atlas.native.cutover.migration_docs --check` from the checkout.
It checks that the documented Python CLI invocations still parse. Running the
module without flags also executes the documented CPU benchmark.
