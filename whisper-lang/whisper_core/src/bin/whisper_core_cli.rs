//! WHISP-283: Rust `whisper_core` standalone native CLI binary (`whisper-core`).

use std::env;
use std::fs;
use std::process;

fn eval_simple_wh(source: &str) -> Result<i64, String> {
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("return ") {
            let expr = rest.trim().trim_end_matches(';');
            if let Ok(v) = expr.parse::<i64>() {
                return Ok(v);
            }
            if let Some((a, b)) = expr.split_once('+') {
                let lhs = a.trim().parse::<i64>().map_err(|e| e.to_string())?;
                let rhs = b.trim().parse::<i64>().map_err(|e| e.to_string())?;
                return Ok(lhs + rhs);
            }
        }
    }
    Ok(0)
}

/// Evaluate a Whisper program and return its printed lines (one per `print`).
/// Supports the flat subset shared by the VM/JS/native targets: `print(expr)`,
/// `let`/`var` assignments, and integer arithmetic. Returns the printed lines.
fn eval_print_wh(source: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    let mut env: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("print(") {
            let inner = rest.trim_end_matches(')').trim();
            let val = eval_int_expr(inner, &env)?;
            out.push(val.to_string());
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("let ") {
            let (name, expr) = rest.split_once('=').ok_or_else(|| "bad let".to_string())?;
            let name = name.trim().trim_start_matches("mut ").trim();
            let val = eval_int_expr(expr.trim(), &env)?;
            env.insert(name.to_string(), val);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("var ") {
            let (name, expr) = rest.split_once('=').ok_or_else(|| "bad var".to_string())?;
            let name = name.trim().trim_start_matches("mut ").trim();
            let val = eval_int_expr(expr.trim(), &env)?;
            env.insert(name.to_string(), val);
            continue;
        }
        // bare assignment: name = expr
        if let Some((name, expr)) = trimmed.split_once('=') {
            let name = name.trim();
            if name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                let val = eval_int_expr(expr.trim(), &env)?;
                env.insert(name.to_string(), val);
                continue;
            }
        }
        return Err(format!("unsupported line: {trimmed}"));
    }
    Ok(out)
}

fn eval_int_expr(expr: &str, env: &std::collections::HashMap<String, i64>) -> Result<i64, String> {
    let e = expr.trim();
    if let Ok(v) = e.parse::<i64>() {
        return Ok(v);
    }
    if let Some(v) = env.get(e) {
        return Ok(*v);
    }
    // binary + - * with two operands
    for op in ["+", "-", "*"] {
        if let Some((a, b)) = e.split_once(op) {
            let lhs = eval_int_expr(a, env)?;
            let rhs = eval_int_expr(b, env)?;
            return Ok(match op {
                "+" => lhs + rhs,
                "-" => lhs - rhs,
                _ => lhs * rhs,
            });
        }
    }
    Err(format!("cannot evaluate expression: {e}"))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: whisper_core_cli [--version | run <file.wh>]");
        process::exit(2);
    }
    match args[1].as_str() {
        "--version" => println!("whisper-core 0.2.0"),
        "run" => {
            if args.len() < 3 {
                eprintln!("Missing .wh file path");
                process::exit(2);
            }
            let src = fs::read_to_string(&args[2]).unwrap_or_else(|e| {
                eprintln!("Failed to read {}: {e}", args[2]);
                process::exit(1);
            });
            match eval_print_wh(&src) {
                Ok(lines) => {
                    for line in lines {
                        println!("{line}");
                    }
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
        }
        other => {
            eprintln!("Unknown command: {other}");
            process::exit(2);
        }
    }
}
