//! WHISP-279: Rust `whisper_core` bytecode disassembler & debugger hooks.

#[derive(Debug, Clone, PartialEq)]
pub enum DisasmOp {
    LoadConst(usize),
    LoadLocal(usize),
    StoreLocal(usize),
    Add,
    Jump(usize),
    Return,
}

pub fn disassemble(ops: &[DisasmOp], lines: &[u32]) -> String {
    let mut out = String::new();
    for (pc, op) in ops.iter().enumerate() {
        let line = lines.get(pc).copied().unwrap_or(0);
        let mnem = match op {
            DisasmOp::LoadConst(idx) => format!("LOAD_CONST #{idx}"),
            DisasmOp::LoadLocal(slot) => format!("LOAD_LOCAL ${slot}"),
            DisasmOp::StoreLocal(slot) => format!("STORE_LOCAL ${slot}"),
            DisasmOp::Add => "ADD".to_string(),
            DisasmOp::Jump(target) => format!("JUMP -> {target:04}"),
            DisasmOp::Return => "RETURN".to_string(),
        };
        out.push_str(&format!("{pc:04}  L{line:<4}  {mnem}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disassembles_chunk_with_lines() {
        let ops = [
            DisasmOp::LoadConst(0),
            DisasmOp::StoreLocal(0),
            DisasmOp::LoadLocal(0),
            DisasmOp::Return,
        ];
        let lines = [1, 1, 2, 2];
        let text = disassemble(&ops, &lines);
        assert!(text.contains("0000  L1     LOAD_CONST #0"));
        assert!(text.contains("0003  L2     RETURN"));
    }
}
