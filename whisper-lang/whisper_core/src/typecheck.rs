//! Core primitive type checking and span diagnostics in `whisper_core`.

use std::collections::HashMap;

use crate::{Diagnostic, Span};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhType {
    I64,
    F64,
    Bool,
    Str,
    Unit,
}

#[derive(Debug, Clone)]
pub enum Expr {
    IntLit(i64, Span),
    FloatLit(f64, Span),
    BoolLit(bool, Span),
    StrLit(String, Span),
    Var(String, Span),
    BinAdd(Box<Expr>, Box<Expr>, Span),
}

#[derive(Debug, Default)]
pub struct TypeChecker {
    env: HashMap<String, WhType>,
}

impl TypeChecker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn declare(&mut self, name: impl Into<String>, ty: WhType) {
        self.env.insert(name.into(), ty);
    }

    pub fn check_expr(&self, expr: &Expr) -> Result<WhType, Diagnostic> {
        match expr {
            Expr::IntLit(_, _) => Ok(WhType::I64),
            Expr::FloatLit(_, _) => Ok(WhType::F64),
            Expr::BoolLit(_, _) => Ok(WhType::Bool),
            Expr::StrLit(_, _) => Ok(WhType::Str),
            Expr::Var(name, span) => self.env.get(name).copied().ok_or_else(|| {
                Diagnostic::error("E0425", format!("Cannot find variable `{name}`"), *span)
            }),
            Expr::BinAdd(lhs, rhs, span) => {
                let lt = self.check_expr(lhs)?;
                let rt = self.check_expr(rhs)?;
                if lt != rt {
                    return Err(Diagnostic::error(
                        "E0308",
                        format!("Mismatched types in `+`: `{lt:?}` vs `{rt:?}`"),
                        *span,
                    ));
                }
                match lt {
                    WhType::I64 | WhType::F64 | WhType::Str => Ok(lt),
                    _ => Err(Diagnostic::error(
                        "E0369",
                        format!("Cannot add values of type `{lt:?}`"),
                        *span,
                    )),
                }
            }
        }
    }

    pub fn check_assign(
        &mut self,
        name: &str,
        expr: &Expr,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let rhs_ty = self.check_expr(expr)?;
        match self.env.get(name) {
            Some(&expected) if expected != rhs_ty => Err(Diagnostic::error(
                "E0308",
                format!("Cannot assign `{rhs_ty:?}` to `{name}` of type `{expected:?}`"),
                span,
            )),
            Some(_) => Ok(()),
            None => {
                self.env.insert(name.to_string(), rhs_ty);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_positive_and_negative_type_fixtures() {
        let mut tc = TypeChecker::new();
        tc.declare("x", WhType::I64);
        let sp = Span::default();

        // Positive: i64 + i64
        let ok_expr = Expr::BinAdd(
            Box::new(Expr::Var("x".to_string(), sp)),
            Box::new(Expr::IntLit(5, sp)),
            sp,
        );
        assert_eq!(tc.check_expr(&ok_expr).unwrap(), WhType::I64);

        // Negative: i64 + str
        let bad_expr = Expr::BinAdd(
            Box::new(Expr::Var("x".to_string(), sp)),
            Box::new(Expr::StrLit("hi".to_string(), sp)),
            sp,
        );
        let err = tc.check_expr(&bad_expr).expect_err("i64 + str must fail typecheck");
        assert_eq!(err.code, "E0308");
    }
}
