//! WHISP-278: Rust `whisper_core` Result/Option & pattern-match opcodes.

#[derive(Debug, Clone, PartialEq)]
pub enum TaggedResult {
    Ok(i64),
    Err(String),
    Some(i64),
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultOp {
    MakeOk,
    MakeErr,
    MakeSome,
    MakeNone,
    UnwrapOr(i64),
    MatchTag { ok_or_some_pc: usize, err_or_none_pc: usize },
}

pub fn eval_unwrap_or(val: &TaggedResult, default: i64) -> i64 {
    match val {
        TaggedResult::Ok(v) | TaggedResult::Some(v) => *v,
        TaggedResult::Err(_) | TaggedResult::None => default,
    }
}

pub fn eval_match_jump(val: &TaggedResult, ok_or_some_pc: usize, err_or_none_pc: usize) -> usize {
    match val {
        TaggedResult::Ok(_) | TaggedResult::Some(_) => ok_or_some_pc,
        TaggedResult::Err(_) | TaggedResult::None => err_or_none_pc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn result_and_option_ops() {
        let ok = TaggedResult::Ok(42);
        let err = TaggedResult::Err("bad".into());
        let some = TaggedResult::Some(7);
        let none = TaggedResult::None;

        assert_eq!(eval_unwrap_or(&ok, 0), 42);
        assert_eq!(eval_unwrap_or(&err, 99), 99);
        assert_eq!(eval_unwrap_or(&some, 0), 7);
        assert_eq!(eval_unwrap_or(&none, -1), -1);

        assert_eq!(eval_match_jump(&ok, 10, 20), 10);
        assert_eq!(eval_match_jump(&err, 10, 20), 20);
        assert_eq!(eval_match_jump(&some, 10, 20), 10);
        assert_eq!(eval_match_jump(&none, 10, 20), 20);
    }
}
