# Whisper Programming Language — Shipping & Deployment Guide

This guide covers building, packaging, and deploying Whisper programs as standalone executables, WebAssembly modules, and cross-platform binaries.

## Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Building Native Executables](#building-native-executables)
4. [WebAssembly Deployment](#webassembly-deployment)
5. [Cross-Compilation](#cross-compilation)
6. [Packaging & Distribution](#packaging--distribution)
7. [CI/CD Integration](#cicd-integration)
8. [Troubleshooting](#troubleshooting)

---

## Overview

Whisper programs (`.wh` files) can be deployed in three forms:

| Target | Format | Use Case |
|--------|--------|----------|
| Native | `.exe` (Windows), binary (Linux/macOS) | Maximum performance, standalone CLI tools |
| WebAssembly | `.wasm` + `.js` glue | Browser apps, serverless functions, plugins |
| Python Script | `.py` | Development, scripting, pyimport integration |

The `whisper build` command handles all three targets.

---

## Prerequisites

### Native Builds
- **Rust toolchain** (1.75+): `rustup default stable`
- **C compiler** (for linking):
  - Windows: MSVC (Visual Studio Build Tools) or `gnu` toolchain
  - Linux: `gcc` or `clang` + `glibc-devel`
  - macOS: Xcode Command Line Tools
- **Python 3.11+** (for the Whisper compiler frontend)

### WebAssembly
- `wasm32-unknown-unknown` target: `rustup target add wasm32-unknown-unknown`
- `wasm-bindgen-cli`: `cargo install wasm-bindgen-cli`
- Node.js 18+ (for `.js` glue generation)

### Cross-Compilation
- Target-specific toolchains (see [Cross-Compilation](#cross-compilation))

---

## Building Native Executables

### Basic Build

```bash
# Build a single .wh file to native executable
whisper build my_program.wh --target native

# Output: ./my_program.exe (Windows) or ./my_program (Linux/macOS)
```

### Release Build (Optimized)

```bash
whisper build my_program.wh --target native --release
```

### Multi-File Projects

```bash
# Build a project with multiple .wh files
whisper build src/main.wh --target native --release

# Or specify a package root
whisper build --package-root ./my_project --target native --release
```

### Build Output

```
target/
├── native/
│   ├── release/
│   │   ├── my_program.exe          # Windows
│   │   └── my_program              # Linux/macOS
│   └── debug/
│       └── my_program.exe
└── wasm/
    └── release/
        ├── my_program.wasm
        └── my_program.js
```

### Runtime Requirements

Native executables are **fully self-contained**:
- No Python runtime required
- No Whisper source files needed
- Statically linked (except system libc on Linux/macOS)
- ~2-5 MB typical binary size

---

## WebAssembly Deployment

### Build for Web

```bash
# Build to .wasm + .js glue
whisper build my_program.wh --target wasm

# Output: target/wasm/release/my_program.wasm + my_program.js
```

### Release Build

```bash
whisper build my_program.wh --target wasm --release
```

### Using in Browser

```html
<script type="module">
import init, { run } from './my_program.js';

await init();
const result = await run('input data');
console.log(result);
</script>
```

### Using in Node.js

```javascript
const { run } = require('./my_program.js');

const result = await run('input data');
console.log(result);
```

### WASM Runtime Requirements

- Modern browser (Chrome 80+, Firefox 75+, Safari 14+, Edge 80+)
- Node.js 14+ with `--experimental-wasm-modules`
- 4 KB stack size minimum
- No filesystem access (use `fetch`/`XMLHttpRequest` for I/O)

---

## Cross-Compilation

### Windows → Linux

```bash
# Install cross toolchain
rustup target add x86_64-unknown-linux-gnu
# Ubuntu: sudo apt install gcc-x86-64-linux-gnu

whisper build my_program.wh --target native --release \
  --cross-compile x86_64-unknown-linux-gnu
```

### Windows → macOS

```bash
rustup target add x86_64-apple-darwin
# Requires osxcross or macOS SDK

whisper build my_program.wh --target native --release \
  --cross-compile x86_64-apple-darwin
```

### Linux → Windows

```bash
rustup target add x86_64-pc-windows-gnu
# Ubuntu: sudo apt install mingw-w64

whisper build my_program.wh --target native --release \
  --cross-compile x86_64-pc-windows-gnu
```

### Linux → macOS

```bash
rustup target add x86_64-apple-darwin
# Requires osxcross

whisper build my_program.wh --target native --release \
  --cross-compile x86_64-apple-darwin
```

### macOS → Windows/Linux

```bash
rustup target add x86_64-pc-windows-gnu x86_64-unknown-linux-gnu
# Install mingw-w64 via Homebrew: brew install mingw-w64

whisper build my_program.wh --target native --release \
  --cross-compile x86_64-pc-windows-gnu
```

### WASM from Any Platform

```bash
# WASM target is platform-independent
rustup target add wasm32-unknown-unknown
whisper build my_program.wh --target wasm --release
```

---

## Packaging & Distribution

### Windows Installer (MSI)

```bash
# Requires WiX Toolset
whisper package my_program.wh --format msi --output my_program.msi
```

### Linux Packages

```bash
# DEB (Debian/Ubuntu)
whisper package my_program.wh --format deb --output my_program.deb

# RPM (Fedora/RHEL)
whisper package my_program.wh --format rpm --output my_program.rpm

# AppImage (universal Linux)
whisper package my_program.wh --format appimage --output my_program.AppImage
```

### macOS Packages

```bash
# DMG
whisper package my_program.wh --format dmg --output my_program.dmg

# PKG
whisper package my_program.wh --format pkg --output my_program.pkg
```

### Universal Archives

```bash
# ZIP (all platforms)
whisper package my_program.wh --format zip --output my_program.zip

# Tarball (Linux/macOS)
whisper package my_program.wh --format tar.gz --output my_program.tar.gz
```

### Package Metadata

Create a `whisper.toml` in your project root:

```toml
[package]
name = "my_program"
version = "1.0.0"
description = "A Whisper program"
authors = ["Your Name <you@example.com>"]
license = "MIT"
repository = "https://github.com/you/my_program"
homepage = "https://example.com/my_program"
keywords = ["cli", "tool", "whisper"]
categories = ["command-line-utilities"]

[build]
targets = ["native", "wasm"]
release = true

[package.metadata.windows]
installer = "msi"
icon = "assets/icon.ico"

[package.metadata.linux]
deb = { maintainer = "Your Name <you@example.com>" }
rpm = { license = "MIT" }
appimage = true

[package.metadata.macos]
dmg = { background = "assets/dmg_bg.png" }
```

### Checksums & Signing

```bash
# Generate SHA256 checksums
whisper package my_program.wh --format zip --checksums

# Output: my_program.zip.sha256

# Sign with GPG
gpg --detach-sign --armor my_program.zip
```

---

## CI/CD Integration

### GitHub Actions

```yaml
# .github/workflows/build.yml
name: Build & Release

on:
  push:
    tags: ['v*']

jobs:
  build:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [ubuntu-latest, windows-latest, macos-latest]
        include:
          - os: ubuntu-latest
            target: native
            artifact: my_program
          - os: windows-latest
            target: native
            artifact: my_program.exe
          - os: macos-latest
            target: native
            artifact: my_program
          - os: ubuntu-latest
            target: wasm
            artifact: my_program.wasm

    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable
        with:
          targets: wasm32-unknown-unknown
      - name: Install Whisper
        run: pip install -e .
      - name: Build
        run: whisper build src/main.wh --target ${{ matrix.target }} --release
      - name: Upload Artifact
        uses: actions/upload-artifact@v4
        with:
          name: ${{ matrix.artifact }}
          path: target/${{ matrix.target }}/release/${{ matrix.artifact }}

  release:
    needs: build
    runs-on: ubuntu-latest
    steps:
      - uses: actions/download-artifact@v4
      - name: Create Release
        uses: softprops/action-gh-release@v1
        with:
          files: |
            my_program
            my_program.exe
            my_program.wasm
            my_program.js
```

### GitLab CI

```yaml
# .gitlab-ci.yml
stages: [build, test, package, release]

variables:
  RUST_VERSION: "1.75"

build_native:
  stage: build
  image: rust:1.75
  script:
    - rustup target add wasm32-unknown-unknown
    - pip install -e .
    - whisper build src/main.wh --target native --release
    - whisper build src/main.wh --target wasm --release
  artifacts:
    paths:
      - target/native/release/*
      - target/wasm/release/*
    expire_in: 1 week

test:
  stage: test
  script:
    - whisper test

package:
  stage: package
  script:
    - whisper package src/main.wh --format zip --checksums
  artifacts:
    paths:
      - *.zip
      - *.sha256
    expire_in: 1 month

release:
  stage: release
  rules:
    - if: $CI_COMMIT_TAG
  script:
    - echo "Release $CI_COMMIT_TAG ready"
```

---

## Troubleshooting

### Build Failures

| Error | Cause | Fix |
|-------|-------|-----|
| `linker 'cc' not found` | Missing C compiler | Install build tools (see Prerequisites) |
| `rustc: command not found` | Rust not installed | `rustup default stable` |
| `wasm32-unknown-unknown` not found | Missing WASM target | `rustup target add wasm32-unknown-unknown` |
| `linker 'link.exe' not found` (Windows) | MSVC not in PATH | Run from Developer Command Prompt |
| `ld: library not found` (macOS) | Missing SDK | `xcode-select --install` |

### Runtime Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `error while loading shared libraries` | Missing libc | Install `glibc` (Linux) |
| `dyld: Library not loaded` | Missing dylib | Use static linking or bundle dylibs |
| `The application was unable to start correctly (0xc000007b)` | Architecture mismatch | Ensure 64-bit build on 64-bit Windows |
| `Exec format error` (Linux) | Architecture mismatch | Build for correct target arch |

### WASM Issues

| Error | Cause | Fix |
|-------|-------|-----|
| `WebAssembly.instantiate(): Import #0 module="env" function="memory" error` | Missing memory import | Ensure `wasm-bindgen` generated glue is loaded |
| `TypeError: WebAssembly.Module doesn't parse` | Corrupt .wasm | Rebuild with `--release` |
| `ReferenceError: run is not defined` | Wrong import | Use `import { run } from './module.js'` |

### Cross-Compilation Issues

| Error | Cause | Fix |
|-------|-------|-----|
| `linker 'x86_64-linux-gnu-gcc' not found` | Missing cross-compiler | Install `gcc-x86-64-linux-gnu` |
| `ld: cannot find -lc` | Missing target libc | Install target libc (e.g., `glibc-devel.i686`) |
| `wasm32-unknown-unknown` link fails | Missing wasm-ld | `rustup component add llvm-tools-preview` |

---

## Quick Reference

```bash
# Native build (current platform)
whisper build main.wh --target native --release

# WebAssembly
whisper build main.wh --target wasm --release

# Cross-compile to Linux from Windows/macOS
whisper build main.wh --target native --release --cross-compile x86_64-unknown-linux-gnu

# Package as ZIP with checksums
whisper package main.wh --format zip --checksums

# Full release pipeline
whisper build main.wh --target native --release
whisper build main.wh --target wasm --release
whisper package main.wh --format zip --checksums
```

---

## Support

- **Documentation**: `whisper build --help`, `whisper package --help`
- **Issues**: GitHub Issues (whisper-lang/whisper)
- **Discord**: #whisper-lang
- **Email**: shipping@whisper-lang.org

---

*Last updated: 2024. Whisper 0.1 alpha.*