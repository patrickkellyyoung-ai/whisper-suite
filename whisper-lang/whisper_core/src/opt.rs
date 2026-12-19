//! WHISP-280: Rust `whisper_core` constant-folding & peephole optimizer.

#[derive(Debug, Clone, PartialEq)]
pub enum OptOp {
    PushInt(i64),
    Add,
    Sub,
    Mul,
    StoreLocal(usize),
    LoadLocal(usize),
    Return,
}

pub fn optimize_peephole(ops: &[OptOp]) -> Vec<OptOp> {
    let mut out: Vec<OptOp> = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        // Constant folding: PushInt(a), PushInt(b), Add/Sub/Mul -> PushInt(result)
        if i + 2 < ops.len() {
            if let (OptOp::PushInt(a), OptOp::PushInt(b)) = (&ops[i], &ops[i + 1]) {
                let folded = match &ops[i + 2] {
                    OptOp::Add => Some(a + b),
                    OptOp::Sub => Some(a - b),
                    OptOp::Mul => Some(a * b),
                    _ => None,
                };
                if let Some(res) = folded {
                    out.push(OptOp::PushInt(res));
                    i += 3;
                    continue;
                }
            }
        }
        // Eliminate PushInt(0), Add
        if i + 1 < ops.len() && ops[i] == OptOp::PushInt(0) && ops[i + 1] == OptOp::Add {
            i += 2;
            continue;
        }
        out.push(ops[i].clone());
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_constants_and_reduces_size() {
        let input = vec![
            OptOp::PushInt(20),
            OptOp::PushInt(22),
            OptOp::Add,
            OptOp::PushInt(0),
            OptOp::Add,
            OptOp::Return,
        ];
        let optimized = optimize_peephole(&input);
        assert_eq!(optimized, vec![OptOp::PushInt(42), OptOp::Return]);
        assert!(optimized.len() < input.len());
    }
}
