//! WHISP-274: Rust `whisper_core` tagged Value representation.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Null,
    Str(String),
    List(Vec<Value>),
    Map(HashMap<String, Value>),
    Ok(Box<Value>),
    Err(Box<Value>),
}

impl Value {
    pub fn add(&self, other: &Value) -> Result<Value, String> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a + b)),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a + b)),
            (Value::Int(a), Value::Float(b)) => Ok(Value::Float(*a as f64 + b)),
            (Value::Float(a), Value::Int(b)) => Ok(Value::Float(a + *b as f64)),
            (Value::Str(a), Value::Str(b)) => Ok(Value::Str(format!("{a}{b}"))),
            _ => Err("Unsupported operands for +".to_string()),
        }
    }

    pub fn is_truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.is_empty(),
            Value::Map(m) => !m.is_empty(),
            Value::Ok(_) => true,
            Value::Err(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_equality_and_arithmetic() {
        let a = Value::Int(10);
        let b = Value::Int(32);
        assert_eq!(a.add(&b).unwrap(), Value::Int(42));
        assert_eq!(
            Value::Str("wh".into()).add(&Value::Str("isper".into())).unwrap(),
            Value::Str("whisper".into())
        );
        assert!(!Value::Null.is_truthy());
        assert!(Value::Ok(Box::new(Value::Int(1))).is_truthy());
        assert!(!Value::Err(Box::new(Value::Str("e".into()))).is_truthy());
    }
}
