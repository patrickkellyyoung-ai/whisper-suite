# Whisper ATLAS v1.0.0 — Release Notes

Generated: 2026-12-14T10:02:56+00:00

## Release summary

This release packages the Whisper ATLAS local inference runtime, its Python and Rust components, model readers, backend interfaces, API surface, and tooling as represented by the files in this repository. The generated SHA-256 manifest records file paths, byte lengths, and content hashes for integrity checks.

## Runtime and compatibility

- Consult `COMPATIBILITY.md` for the latest recorded compatibility evidence. Only cells marked verified in that report are supported by that run; unavailable or untested configurations are not promoted here.
- Hardware-dependent CUDA/NVRTC capabilities require a compatible NVIDIA driver, runtime libraries, and device. CPU availability and backend support remain dependent on the installed native components and model format.
- Consult `reports/KNOWN_LIMITATIONS.md` for documented boundaries before choosing a model or backend.

## Verification and integrity

- SHA-256 manifest: `reports/SHA256SUMS_V2.json` (885 files; manifest does not hash itself or this generated release note).
- Regenerate from the project root with `python scripts/generate_v2_release_notes.py`.
- The manifest is an integrity aid, not a digital signature or a claim that every file was built or tested on every platform.

## Distribution checklist

Before publishing an artifact, run the project’s supported test suite on the target platform, review compatibility evidence and known limitations, and retain the resulting logs with the artifact. This document deliberately makes no unverified speed, model-coverage, or universal-hardware claim.
