//! WHISP-286: Rust `whisper_core` file I/O & path builtins.

use std::fs;
use std::path::Path;

pub fn wh_read_text(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("read_text({path}): {e}"))
}

pub fn wh_write_text(path: &str, content: &str) -> Result<(), String> {
    fs::write(path, content).map_err(|e| format!("write_text({path}): {e}"))
}

pub fn wh_exists(path: &str) -> bool {
    Path::new(path).exists()
}

pub fn wh_list_dir(path: &str) -> Result<Vec<String>, String> {
    let entries = fs::read_dir(path).map_err(|e| format!("list_dir({path}): {e}"))?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        if let Some(name) = entry.file_name().to_str() {
            names.push(name.to_string());
        }
    }
    names.sort();
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fs_ops_read_write_list_exists() {
        let mut tmp = std::env::temp_dir();
        tmp.push("whisp_286_test.txt");
        let p = tmp.to_string_lossy().to_string();

        wh_write_text(&p, "hello whisper").expect("write failed");
        assert!(wh_exists(&p));
        assert_eq!(wh_read_text(&p).expect("read failed"), "hello whisper");
        let _ = fs::remove_file(&p);
    }
}
