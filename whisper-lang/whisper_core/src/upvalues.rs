//! Shared mutable captures for the bytecode VM.
//!
//! Locals are heap-backed from allocation, so closing a frame never invalidates
//! an escaped reference. `close` marks the defining frame's lifetime boundary.
//! This is reference counting, not a tracing collector for cyclic object graphs.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

use crate::compiler::Value;

struct Cell {
    value: Value,
    open: bool,
}

#[derive(Clone)]
pub struct Upvalue(Rc<RefCell<Cell>>);

impl Upvalue {
    pub fn open(value: Value) -> Self {
        Self(Rc::new(RefCell::new(Cell { value, open: true })))
    }

    pub fn read(&self) -> Value {
        self.0.borrow().value.clone()
    }

    pub fn write(&self, value: Value) {
        self.0.borrow_mut().value = value;
    }

    pub fn close(&self) {
        self.0.borrow_mut().open = false;
    }

    pub fn is_open(&self) -> bool {
        self.0.borrow().open
    }
}

impl PartialEq for Upvalue {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for Upvalue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Upvalue")
            .field("open", &self.is_open())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{Chunk, Expr, FnDecl, OpCode, Stmt};
    use crate::exec_vm::{ExecProgram, ExecVm};

    fn function(name: &str, params: &[&str], body: Vec<Stmt>) -> FnDecl {
        FnDecl {
            name: name.into(),
            params: params.iter().map(|name| (*name).into()).collect(),
            body,
        }
    }

    fn counter_program() -> ExecProgram {
        ExecProgram::compile(&[
            function(
                "counter",
                &["count"],
                vec![
                    Stmt::Assign(
                        "count".into(),
                        Expr::Add(Box::new(Expr::Var("count".into())), Box::new(Expr::Int(1))),
                    ),
                    Stmt::Return(Expr::Var("count".into())),
                ],
            ),
            function(
                "factory",
                &["initial"],
                vec![Stmt::Return(Expr::MakeClosure(
                    "counter".into(),
                    vec![Expr::Var("initial".into())],
                ))],
            ),
            function(
                "main",
                &[],
                vec![
                    Stmt::Let(
                        "next".into(),
                        Expr::Call("factory".into(), vec![Expr::Int(40)]),
                    ),
                    Stmt::Let(
                        "first".into(),
                        Expr::CallClosure(Box::new(Expr::Var("next".into())), vec![]),
                    ),
                    Stmt::Return(Expr::CallClosure(
                        Box::new(Expr::Var("next".into())),
                        vec![],
                    )),
                ],
            ),
        ])
        .unwrap()
    }

    #[test]
    fn upvalues_stateful_counter_runs_existing_compiler_and_vm() {
        let mut vm = ExecVm::new(counter_program());
        assert_eq!(vm.run("main", &[]).unwrap(), Value::Int(42));
    }

    #[test]
    fn upvalues_escaped_closures_persist_and_factory_instances_are_isolated() {
        let mut program = counter_program();
        program
            .add_function(
                "invoke",
                1,
                Chunk {
                    constants: vec![],
                    code: vec![OpCode::LoadLocal(0), OpCode::CallClosure(0), OpCode::Return],
                    locals_count: 1,
                },
            )
            .unwrap();
        let mut vm = ExecVm::new(program);
        let first = vm.run("factory", &[Value::Int(0)]).unwrap();
        let second = vm.run("factory", &[Value::Int(10)]).unwrap();
        let Value::CapturedClosure { captures, .. } = &first else {
            panic!("expected shared capture")
        };
        assert!(!captures[0].is_open());
        assert_eq!(vm.run("invoke", &[first.clone()]).unwrap(), Value::Int(1));
        assert_eq!(vm.run("invoke", &[first.clone()]).unwrap(), Value::Int(2));
        assert_eq!(vm.run("invoke", &[second]).unwrap(), Value::Int(11));
        assert_eq!(captures[0].read(), Value::Int(2));
    }

    #[test]
    fn upvalues_sibling_closures_share_one_mutable_cell() {
        let program = ExecProgram::compile(&[
            function(
                "inc",
                &["x"],
                vec![
                    Stmt::Assign(
                        "x".into(),
                        Expr::Add(Box::new(Expr::Var("x".into())), Box::new(Expr::Int(1))),
                    ),
                    Stmt::Return(Expr::Var("x".into())),
                ],
            ),
            function(
                "main",
                &[],
                vec![
                    Stmt::Let("x".into(), Expr::Int(0)),
                    Stmt::Let(
                        "a".into(),
                        Expr::MakeClosure("inc".into(), vec![Expr::Var("x".into())]),
                    ),
                    Stmt::Let(
                        "b".into(),
                        Expr::MakeClosure("inc".into(), vec![Expr::Var("x".into())]),
                    ),
                    Stmt::Let(
                        "first".into(),
                        Expr::CallClosure(Box::new(Expr::Var("a".into())), vec![]),
                    ),
                    Stmt::Let(
                        "second".into(),
                        Expr::CallClosure(Box::new(Expr::Var("b".into())), vec![]),
                    ),
                    Stmt::Return(Expr::Var("x".into())),
                ],
            ),
        ])
        .unwrap();
        assert_eq!(
            ExecVm::new(program).run("main", &[]).unwrap(),
            Value::Int(2)
        );
    }

    #[test]
    fn upvalues_nested_capture_survives_two_returned_frames() {
        let program = ExecProgram::compile(&[
            function("get", &["x"], vec![Stmt::Return(Expr::Var("x".into()))]),
            function(
                "wrap",
                &["x"],
                vec![Stmt::Return(Expr::MakeClosure(
                    "get".into(),
                    vec![Expr::Var("x".into())],
                ))],
            ),
            function(
                "factory",
                &[],
                vec![
                    Stmt::Let("x".into(), Expr::Int(73)),
                    Stmt::Let(
                        "outer".into(),
                        Expr::MakeClosure("wrap".into(), vec![Expr::Var("x".into())]),
                    ),
                    Stmt::Return(Expr::CallClosure(
                        Box::new(Expr::Var("outer".into())),
                        vec![],
                    )),
                ],
            ),
            function(
                "main",
                &[],
                vec![
                    Stmt::Let("nested".into(), Expr::Call("factory".into(), vec![])),
                    Stmt::Return(Expr::CallClosure(
                        Box::new(Expr::Var("nested".into())),
                        vec![],
                    )),
                ],
            ),
        ])
        .unwrap();
        assert_eq!(
            ExecVm::new(program).run("main", &[]).unwrap(),
            Value::Int(73)
        );
    }

    #[test]
    fn upvalues_close_is_idempotent_and_aliases_observe_writes() {
        let value = Upvalue::open(Value::Int(1));
        let alias = value.clone();
        assert!(value.is_open());
        alias.write(Value::Int(2));
        assert_eq!(value.read(), Value::Int(2));
        value.close();
        value.close();
        alias.write(Value::Int(3));
        assert!(!alias.is_open());
        assert_eq!(value.read(), Value::Int(3));
    }

    #[test]
    fn upvalues_mixed_capture_expressions_share_only_named_locals() {
        let program = ExecProgram::compile(&[
            function(
                "add",
                &["x", "offset", "argument"],
                vec![
                    Stmt::Assign(
                        "x".into(),
                        Expr::Add(
                            Box::new(Expr::Var("x".into())),
                            Box::new(Expr::Var("argument".into())),
                        ),
                    ),
                    Stmt::Return(Expr::Add(
                        Box::new(Expr::Var("x".into())),
                        Box::new(Expr::Var("offset".into())),
                    )),
                ],
            ),
            function(
                "main",
                &[],
                vec![
                    Stmt::Let("x".into(), Expr::Int(1)),
                    Stmt::Let(
                        "closure".into(),
                        Expr::MakeClosure("add".into(), vec![Expr::Var("x".into()), Expr::Int(10)]),
                    ),
                    Stmt::Assign("x".into(), Expr::Int(20)),
                    Stmt::Return(Expr::CallClosure(
                        Box::new(Expr::Var("closure".into())),
                        vec![Expr::Int(3)],
                    )),
                ],
            ),
        ])
        .unwrap();
        assert_eq!(
            ExecVm::new(program).run("main", &[]).unwrap(),
            Value::Int(33)
        );
    }

    #[test]
    fn upvalues_invalid_bytecode_is_an_error_and_vm_can_run_again() {
        let mut program = counter_program();
        program
            .add_function(
                "bad",
                0,
                Chunk {
                    constants: vec![],
                    code: vec![
                        OpCode::CaptureClosure("counter".into(), vec![99]),
                        OpCode::Return,
                    ],
                    locals_count: 0,
                },
            )
            .unwrap();
        let mut vm = ExecVm::new(program);
        assert!(matches!(
            vm.run("bad", &[]),
            Err(crate::exec_vm::ExecError::InvalidLocal { index: 99, .. })
        ));
        assert_eq!(vm.run("main", &[]).unwrap(), Value::Int(42));
    }
}
