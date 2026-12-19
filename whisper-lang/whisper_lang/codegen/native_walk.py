"""WHISP-252: Native `.exe` directory walker & glob matcher."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


RUST_WALK_PRELUDE = r"""
mod wh_walk {
    use std::fs;
    use std::path::Path;

    pub fn glob_match(pattern: &str, text: &str) -> bool {
        let p: Vec<char> = pattern.chars().collect();
        let t: Vec<char> = text.chars().collect();
        fn rec(p: &[char], t: &[char]) -> bool {
            match (p.first(), t.first()) {
                (None, None) => true,
                (Some('*'), _) => rec(&p[1..], t) || (!t.is_empty() && rec(p, &t[1..])),
                (Some('?'), Some(_)) => rec(&p[1..], &t[1..]),
                (Some(pc), Some(tc)) if pc == tc => rec(&p[1..], &t[1..]),
                _ => false,
            }
        }
        rec(&p, &t)
    }

    pub fn walk_files(root: &str, pattern: &str) -> Result<Vec<String>, String> {
        let mut out = Vec::new();
        fn visit(dir: &Path, pattern: &str, out: &mut Vec<String>) -> Result<(), String> {
            let entries = fs::read_dir(dir).map_err(|e| format!("read_dir({}): {}", dir.display(), e))?;
            for entry in entries {
                let entry = entry.map_err(|e| e.to_string())?;
                let path = entry.path();
                if path.is_dir() {
                    visit(&path, pattern, out)?;
                } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if glob_match(pattern, name) {
                        out.push(path.to_string_lossy().into_owned());
                    }
                }
            }
            Ok(())
        }
        visit(Path::new(root), pattern, &mut out)?;
        out.sort();
        Ok(out)
    }
}
"""


def emit_rust_walk_helpers() -> str:
    """Return zero-dependency Rust `std::fs::read_dir` recursive walker & glob matcher."""
    return RUST_WALK_PRELUDE


def compile_rust_with_walk(main_body_rs: str, out_exe: Path) -> Path:
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found on PATH")
    src_path = out_exe.with_suffix(".rs")
    src_path.write_text(f"{RUST_WALK_PRELUDE}\n{main_body_rs}\n", encoding="utf-8")
    proc = subprocess.run(
        [rustc, str(src_path), "-O", "-o", str(out_exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rustc failed: {proc.stderr}")
    return out_exe
