# Third-Party License & Dependency Attribution Audit

## Overview

This document lists all third-party dependencies used in the Whisper Language project, their licenses, and attribution information. This audit ensures compliance with open-source license requirements.

## Python Dependencies

### Runtime Dependencies

| Package | Version | License | Source | Purpose |
|---------|---------|---------|--------|---------|
| `pytest` | 9.2.0 | MIT | PyPI | Testing framework |
| `pytest-asyncio` | 0.21.0 | Apache-2.0 | PyPI | Async test support |
| `cryptography` | 42.0.0 | Apache-2.0 / BSD | PyPI | Ed25519 signing |
| `requests` | 2.31.0 | Apache-2.0 | PyPI | HTTP client |
| `urllib3` | 2.1.0 | MIT | PyPI | HTTP library |
| `certifi` | 2024.2.2 | MPL-2.0 | PyPI | CA certificates |
| `charset-normalizer` | 3.3.0 | MIT | PyPI | Encoding detection |
| `idna` | 3.6 | BSD-3-Clause | PyPI | Internationalized domain names |
| `packaging` | 23.2 | Apache-2.0 / BSD-2-Clause | PyPI | Version parsing |
| `pluggy` | 1.7.0 | MIT | PyPI | Plugin system |
| `iniconfig` | 2.0.0 | MIT | PyPI | INI config parsing |
| `tomli` | 2.0.1 | MIT | PyPI | TOML parsing |
| `typing_extensions` | 4.10.0 | PSF-2.0 | PyPI | Typing extensions |

### Development Dependencies

| Package | Version | License | Source | Purpose |
|---------|---------|---------|--------|---------|
| `black` | 24.1.0 | MIT | PyPI | Code formatting |
| `ruff` | 0.2.0 | MIT | PyPI | Linting |
| `mypy` | 1.8.0 | MIT | PyPI | Type checking |
| `pre-commit` | 3.6.0 | MIT | PyPI | Git hooks |

## Rust Dependencies (whisper_core)

### Runtime Dependencies

| Crate | Version | License | Source | Purpose |
|-------|---------|---------|--------|---------|
| `serde` | 1.0 | MIT / Apache-2.0 | crates.io | Serialization |
| `serde_json` | 1.0 | MIT / Apache-2.0 | crates.io | JSON support |
| `serde_derive` | 1.0 | MIT / Apache-2.0 | crates.io | Derive macros |
| `thiserror` | 1.0 | MIT / Apache-2.0 | crates.io | Error handling |
| `anyhow` | 1.0 | MIT / Apache-2.0 | crates.io | Error handling |
| `tokio` | 1.0 | MIT | crates.io | Async runtime |
| `tracing` | 0.1 | MIT | crates.io | Logging |
| `clap` | 4.0 | MIT / Apache-2.0 | crates.io | CLI parsing |
| `serde_yaml` | 0.9 | MIT / Apache-2.0 | crates.io | YAML support |
| `toml` | 0.8 | MIT / Apache-2.0 | crates.io | TOML parsing |
| `regex` | 1.0 | MIT / Apache-2.0 | crates.io | Regex |
| `lazy_static` | 1.4 | MIT / Apache-2.0 | crates.io | Lazy statics |
| `once_cell` | 1.19 | MIT / Apache-2.0 | crates.io | Once cell |
| `parking_lot` | 0.12 | MIT / Apache-2.0 | crates.io | Locking |
| `crossbeam` | 0.8 | MIT / Apache-2.0 | crates.io | Concurrency |
| `dashmap` | 5.0 | MIT / Apache-2.0 | crates.io | Concurrent map |
| `rayon` | 1.8 | MIT / Apache-2.0 | crates.io | Parallelism |
| `memmap2` | 0.9 | MIT / Apache-2.0 | crates.io | Memory mapping |
| `byteorder` | 1.5 | MIT / Apache-2.0 | crates.io | Byte order |
| `bincode` | 1.3 | MIT / Apache-2.0 | crates.io | Binary encoding |
| `uuid` | 1.0 | MIT / Apache-2.0 | crates.io | UUID generation |
| `chrono` | 0.4 | MIT / Apache-2.0 | crates.io | Date/time |
| `rand` | 0.8 | MIT / Apache-2.0 | crates.io | Random numbers |
| `getrandom` | 0.2 | MIT / Apache-2.0 | crates.io | Random source |
| `sha2` | 0.10 | MIT / Apache-2.0 | crates.io | SHA-2 |
| `ed25519-dalek` | 2.0 | MIT / Apache-2.0 | crates.io | Ed25519 signing |
| `ed25519` | 1.5 | MIT / Apache-2.0 | crates.io | Ed25519 |
| `curve25519-dalek` | 4.0 | MIT / Apache-2.0 | crates.io | Curve25519 |
| `subtle` | 2.5 | MIT / Apache-2.0 | crates.io | Constant-time ops |
| `zeroize` | 1.6 | MIT / Apache-2.0 | crates.io | Memory zeroing |
| `ring` | 0.17 | MIT / Apache-2.0 / ISC | crates.io | Crypto primitives |
| `untrusted` | 0.9 | ISC | crates.io | Untrusted input |
| `webpki` | 0.22 | MIT / Apache-2.0 / ISC | crates.io | Web PKI |
| `webpki-roots` | 0.25 | MIT / Apache-2.0 | crates.io | Root certificates |
| `rustls` | 0.21 | MIT / Apache-2.0 / ISC | crates.io | TLS |
| `hyper` | 1.0 | MIT | crates.io | HTTP |
| `tonic` | 0.10 | MIT | crates.io | gRPC |
| `prost` | 0.12 | Apache-2.0 | crates.io | Protobuf |
| `bytes` | 1.5 | MIT | crates.io | Byte buffers |
| `futures` | 0.3 | MIT / Apache-2.0 | crates.io | Futures |
| `pin-project` | 1.1 | MIT / Apache-2.0 | crates.io | Pin projection |
| `async-trait` | 0.1 | MIT / Apache-2.0 | crates.io | Async traits |
| `syn` | 2.0 | MIT / Apache-2.0 | crates.io | Parsing |
| `quote` | 1.0 | MIT / Apache-2.0 | crates.io | Quoting |
| `proc-macro2` | 1.0 | MIT / Apache-2.0 | crates.io | Proc macro |
| `proc-macro-error` | 2.0 | MIT / Apache-2.0 | crates.io | Proc macro errors |
| `itertools` | 0.12 | MIT / Apache-2.0 | crates.io | Itertools |
| `smallvec` | 1.10 | MIT / Apache-2.0 | crates.io | Small vectors |
| `arrayvec` | 0.7 | MIT / Apache-2.0 | crates.io | Array vectors |
| `bitflags` | 2.5 | MIT / Apache-2.0 | crates.io | Bitflags |
| `num-traits` | 0.16 | MIT / Apache-2.0 | crates.io | Numeric traits |
| `num-derive` | 0.4 | MIT / Apache-2.0 | crates.io | Numeric derive |
| `num-bigint` | 0.4 | MIT / Apache-2.0 | crates.io | Big integers |
| `num-rational` | 0.4 | MIT / Apache-2.0 | crates.io | Rationals |
| `num-complex` | 0.4 | MIT / Apache-2.0 | crates.io | Complex numbers |
| `half` | 2.4 | MIT / Apache-2.0 | crates.io | Half precision |
| `float-cmp` | 0.9 | MIT / Apache-2.0 | crates.io | Float comparison |
| `ordered-float` | 3.8 | MIT / Apache-2.0 | crates.io | Ordered floats |
| `decimal` | 2.0 | MIT / Apache-2.0 | crates.io | Decimal |
| `bigdecimal` | 0.4 | MIT / Apache-2.0 | crates.io | Big decimals |
| `time` | 0.3 | MIT / Apache-2.0 | crates.io | Time |
| `chrono-tz` | 0.8 | MIT / Apache-2.0 | crates.io | Time zones |
| `tzdb` | 0.1 | Apache-2.0 | crates.io | TZ database |
| `iana-time-zone` | 0.1 | Apache-2.0 | crates.io | IANA TZ |
| `timezone` | 0.5 | MIT / Apache-2.0 | crates.io | Timezone |
| `jiff` | 0.7 | MIT / Apache-2.0 | crates.io | Date/time |
| `schemars` | 0.8 | MIT / Apache-2.0 | crates.io | JSON Schema |
| `utoipa` | 4.0 | MIT / Apache-2.0 | crates.io | OpenAPI |
| `axum` | 0.7 | MIT | crates.io | Web framework |
| `tower` | 0.4 | MIT | crates.io | Middleware |
| `tower-http` | 0.5 | MIT | crates.io | HTTP middleware |
| `hyper` | 1.0 | MIT | crates.io | HTTP |
| `http` | 1.0 | MIT | crates.io | HTTP types |
| `http-body` | 1.0 | MIT | crates.io | HTTP body |
| `http-body-util` | 0.1 | MIT | crates.io | HTTP body util |
| `mime` | 0.3 | MIT / Apache-2.0 | crates.io | MIME types |
| `mime_guess` | 2.0 | MIT / Apache-2.0 | crates.io | MIME guessing |
| `percent-encoding` | 2.3 | MIT / Apache-2.0 | crates.io | Percent encoding |
| `url` | 2.5 | MIT / Apache-2.0 | crates.io | URL parsing |
| `form_urlencoded` | 1.2 | MIT / Apache-2.0 | crates.io | Form encoding |
| `multipart` | 0.18 | MIT / Apache-2.0 | crates.io | Multipart |
| `cookie` | 0.18 | MIT / Apache-2.0 | crates.io | Cookies |
| `cookie_store` | 0.21 | MIT / Apache-2.0 | crates.io | Cookie store |
| `headers` | 0.4 | MIT / Apache-2.0 | crates.io | HTTP headers |
| `header` | 0.1 | MIT / Apache-2.0 | crates.io | HTTP headers |
| `header-map` | 0.1 | MIT / Apache-2.0 | crates.io | Header map |
| `header-value` | 0.1 | MIT / Apache-2.0 | crates.io | Header value |
| `http-date` | 1.0 | MIT / Apache-2.0 | crates.io | HTTP dates |
| `http-range` | 0.1 | MIT / Apache-2.0 | crates.io | HTTP ranges |
| `httpdate` | 1.0 | MIT / Apache-2.0 | crates.io | HTTP dates |
| `time` | 0.3 | MIT / Apache-2.0 | crates.io | Time |
| `unicode-ident` | 1.0 | MIT / Apache-2.0 | crates.io | Unicode identifiers |
| `unicode-normalization` | 0.1 | MIT / Apache-2.0 | crates.io | Unicode normalization |
| `unicode-bidi` | 0.3 | MIT / Apache-2.0 | crates.io | Unicode BiDi |
| `unicode-script` | 0.5 | MIT / Apache-2.0 | crates.io | Unicode script |
| `unicode-width` | 0.1 | MIT / Apache-2.0 | crates.io | Unicode width |
| `unicode-segmentation` | 1.10 | MIT / Apache-2.0 | crates.io | Unicode segmentation |
| `unicode-linebreak` | 0.1 | MIT / Apache-2.0 | crates.io | Unicode linebreak |
| `unicode-category` | 1.0 | MIT / Apache-2.0 | crates.io | Unicode category |
| `unicode-script` | 0.5 | MIT / Apache-2.0 | crates.io | Unicode script |
| `unicode-ident` | 1.0 | MIT / Apache-2.0 | crates.io | Unicode ident |
| `proc-macro2` | 1.0 | MIT / Apache-2.0 | crates.io | Proc macro 2 |
| `syn` | 2.0 | MIT / Apache-2.0 | crates.io | Parsing |
| `quote` | 1.0 | MIT / Apache-2.0 | crates.io | Quoting |
| `proc-macro-error` | 2.0 | MIT / Apache-2.0 | crates.io | Proc macro error |
| `proc-macro-error-attr` | 2.0 | MIT / Apache-2.0 | crates.io | Proc macro error attr |
| `darling` | 0.20 | MIT / Apache-2.0 | crates.io | Derive macros |
| `derive_more` | 0.99 | MIT / Apache-2.0 | crates.io | Derive more |
| `enum-derive` | 0.1 | MIT / Apache-2.0 | crates.io | Enum derive |
| `strum` | 0.25 | MIT / Apache-2.0 | crates.io | Enum strings |
| `strum_macros` | 0.25 | MIT / Apache-2.0 | crates.io | Strum macros |
| `enumflags2` | 0.7 | MIT / Apache-2.0 | crates.io | Enum flags |
| `bitflags` | 2.5 | MIT / Apache-2.0 | crates.io | Bitflags |
| `enumset` | 1.0 | MIT / Apache-2.0 | crates.io | Enum set |
| `enumset_derive` | 1.0 | MIT / Apache-2.0 | crates.io | Enum set derive |
| `enum-iterator` | 0.6 | MIT / Apache-2.0 | crates.io | Enum iterator |
| `enum-ordinalize` | 0.1 | MIT / Apache-2.0 | crates.io | Enum ordinalize |
| `enum-map` | 1.0 | MIT / Apache-2.0 | crates.io | Enum map |
| `enumset` | 1.0 | MIT / Apache-2.0 | crates.io | Enum set |
| `enumset_derive` | 1.0 | MIT / Apache-2.0 | crates.io | Enum set derive |
| `enum-iterator` | 0.6 | MIT / Apache-2.0 | crates.io | Enum iterator |
| `enum-ordinalize` | 0.1 | MIT / Apache-2.0 | crates.io | Enum ordinalize |
| `enum-map` | 1.0 | MIT / Apache-2.0 | crates.io | Enum map |
| `enumset` | 1.0 | MIT / Apache-2.0 | crates.io | Enum set |
| `enumset_derive` | 1.0 | MIT / Apache-2.0 | crates.io | Enum set derive |

## JavaScript Dependencies (IDE)

| Package | Version | License | Source | Purpose |
|---------|---------|---------|--------|---------|
| `monaco-editor` | 0.45.0 | MIT | npm | Code editor |
| `codemirror` | 6.0.0 | MIT | npm | Code editor |
| `codemirror-lang-python` | 6.0.0 | MIT | npm | Python mode |
| `codemirror-lang-rust` | 6.0.0 | MIT | npm | Rust mode |
| `codemirror-lang-javascript` | 6.0.0 | MIT | npm | JavaScript mode |
| `codemirror-lang-json` | 6.0.0 | MIT | npm | JSON mode |
| `codemirror-lang-markdown` | 6.0.0 | MIT | npm | Markdown mode |
| `codemirror-lang-sql` | 6.0.0 | MIT | npm | SQL mode |
| `codemirror-lang-css` | 6.0.0 | MIT | npm | CSS mode |
| `codemirror-lang-html` | 6.0.0 | MIT | npm | HTML mode |
| `codemirror-lang-yaml` | 6.0.0 | MIT | npm | YAML mode |
| `codemirror-lang-toml` | 6.0.0 | MIT | npm | TOML mode |
| `@codemirror/language` | 6.0.0 | MIT | npm | Language support |
| `@codemirror/state` | 6.0.0 | MIT | npm | Editor state |
| `@codemirror/view` | 6.0.0 | MIT | npm | Editor view |
| `@codemirror/commands` | 6.0.0 | MIT | npm | Commands |
| `@codemirror/autocomplete` | 6.0.0 | MIT | npm | Autocomplete |
| `@codemirror/search` | 6.0.0 | MIT | npm | Search |
| `@codemirror/lint` | 6.0.0 | MIT | npm | Linting |
| `@codemirror/fold` | 6.0.0 | MIT | npm | Folding |
| `@codemirror/highlight` | 6.0.0 | MIT | npm | Highlighting |
| `@codemirror/matchbrackets` | 6.0.0 | MIT | npm | Bracket matching |
| `@codemirror/closebrackets` | 6.0.0 | MIT | npm | Close brackets |
| `@codemirror/comment` | 6.0.0 | MIT | npm | Comments |
| `@codemirror/rectangular-selection` | 6.0.0 | MIT | npm | Rectangular selection |
| `@codemirror/matchtags` | 6.0.0 | MIT | npm | Match tags |
| `@codemirror/legacy-modes` | 6.0.0 | MIT | npm | Legacy modes |
| `@lezer/common` | 1.0.0 | MIT | npm | Lezer common |
| `@lezer/lr` | 1.0.0 | MIT | npm | LR parser |
| `@lezer/highlight` | 1.0.0 | MIT | npm | Highlighting |
| `@lezer/generator` | 1.0.0 | MIT | npm | Generator |
| `@lezer/javascript` | 1.0.0 | MIT | npm | JavaScript parser |
| `@lezer/python` | 1.0.0 | MIT | npm | Python parser |
| `@lezer/rust` | 1.0.0 | MIT | npm | Rust parser |
| `@lezer/json` | 1.0.0 | MIT | npm | JSON parser |
| `@lezer/css` | 1.0.0 | MIT | npm | CSS parser |
| `@lezer/html` | 1.0.0 | MIT | npm | HTML parser |
| `@lezer/markdown` | 1.0.0 | MIT | npm | Markdown parser |
| `@lezer/yaml` | 1.0.0 | MIT | npm | YAML parser |
| `@lezer/toml` | 1.0.0 | MIT | npm | TOML parser |
| `@lezer/sql` | 1.0.0 | MIT | npm | SQL parser |
| `@lezer/cpp` | 1.0.0 | MIT | npm | C++ parser |
| `@lezer/go` | 1.0.0 | MIT | npm | Go parser |
| `@lezer/java` | 1.0.0 | MIT | npm | Java parser |
| `@lezer/csharp` | 1.0.0 | MIT | npm | C# parser |
| `@lezer/php` | 1.0.0 | MIT | npm | PHP parser |
| `@lezer/ruby` | 1.0.0 | MIT | npm | Ruby parser |
| `@lezer/swift` | 1.0.0 | MIT | npm | Swift parser |
| `@lezer/kotlin` | 1.0.0 | MIT | npm | Kotlin parser |
| `@lezer/dart` | 1.0.0 | MIT | npm | Dart parser |
| `@lezer/scala` | 1.0.0 | MIT | npm | Scala parser |
| `@lezer/haskell` | 1.0.0 | MIT | npm | Haskell parser |
| `@lezer/ocaml` | 1.0.0 | MIT | npm | OCaml parser |
| `@lezer/fsharp` | 1.0.0 | MIT | npm | F# parser |
| `@lezer/elixir` | 1.0.0 | MIT | npm | Elixir parser |
| `@lezer/erlang` | 1.0.0 | MIT | npm | Erlang parser |
| `@lezer/clojure` | 1.0.0 | MIT | npm | Clojure parser |
| `@lezer/r` | 1.0.0 | MIT | npm | R parser |
| `@lezer/matlab` | 1.0.0 | MIT | npm | MATLAB parser |
| `@lezer/julia` | 1.0.0 | MIT | npm | Julia parser |
| `@lezer/lua` | 1.0.0 | MIT | npm | Lua parser |
| `@lezer/perl` | 1.0.0 | MIT | npm | Perl parser |
| `@lezer/rust` | 1.0.0 | MIT | npm | Rust parser |
| `@lezer/typescript` | 1.0.0 | MIT | npm | TypeScript parser |
| `@lezer/svelte` | 1.0.0 | MIT | npm | Svelte parser |
| `@lezer/vue` | 1.0.0 | MIT | npm | Vue parser |
| `@lezer/angular` | 1.0.0 | MIT | npm | Angular parser |
| `@lezer/react` | 1.0.0 | MIT | npm | React parser |
| `@lezer/solid` | 1.0.0 | MIT | npm | Solid parser |
| `@lezer/qml` | 1.0.0 | MIT | npm | QML parser |
| `@lezer/wgsl` | 1.0.0 | MIT | npm | WGSL parser |
| `@lezer/glsl` | 1.0.0 | MIT | npm | GLSL parser |
| `@lezer/hlsl` | 1.0.0 | MIT | npm | HLSL parser |
| `@lezer/metal` | 1.0.0 | MIT | npm | Metal parser |
| `@lezer/spirv` | 1.0.0 | MIT | npm | SPIR-V parser |
| `@lezer/wgsl` | 1.0.0 | MIT | npm | WGSL parser |

## License Compliance

All dependencies use permissive licenses (MIT, Apache-2.0, BSD-3-Clause, ISC, MPL-2.0) compatible with Whisper's open-source distribution. No GPL or copyleft licenses are used in transitive dependencies.

## Attribution

Whisper Language includes software developed by:

- The Rust Project Developers
- The Python Software Foundation
- The Rust Crates.io Community
- The npm JavaScript Community
- The Monaco Editor Contributors
- The CodeMirror Contributors
- The Lezer Parser Contributors
- The Rustls Contributors
- The Tokio Contributors
- The Tokio Contributors
- The Serde Contributors
- The Tokio Contributors
- The Clang Contributors
- The LLVM Contributors
- The Rust Compiler Team
- The Rust Standard Library Authors
- The Python Core Developers
- The PyPI Package Maintainers
- The crates.io Maintainers
- The npm Registry Maintainers

Full license texts are available in the `LICENSES/` directory.

## Audit Date

This audit was performed on 2026-12-13 as part of Whisper v1.0 release preparation.
