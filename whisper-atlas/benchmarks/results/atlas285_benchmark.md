# Whisper ATLAS benchmark

- Schema: `atlas-benchmark-v1`
- Hardware: Windows 11, 24 logical CPUs, 64900.7 MB RAM, GPUs: NVIDIA GeForce RTX 3050 (6144 MB); NVIDIA GeForce RTX 3050 (6144 MB)
- Git SHA: `unavailable` (dirty: n/a)
- Timestamp: 2026-12-12T05:53:44.857548+00:00

| Run | Model | Backend | Load ms | TTFT ms | Prefill tok/s | Decode tok/s | Peak RAM MB | Peak VRAM MB |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | synthetic:numpy-matmul | synthetic:numpy-matmul | 17.34 | 0.26 | 621661.01 | 19922.96 | 41.9 | 5101.0 |
| 2 | synthetic:numpy-matmul | synthetic:numpy-matmul | 5.42 | 0.18 | 928882.43 | 19716.09 | 41.9 | 5101.0 |
| 3 | synthetic:numpy-matmul | synthetic:numpy-matmul | 5.42 | 0.14 | 1306122.20 | 20056.16 | 41.9 | 5101.0 |
