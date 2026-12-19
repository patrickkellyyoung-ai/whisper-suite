//! WHISP-272: Rust `whisper_core` bytecode compiler (functions, locals, loops).

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Bool(bool),
    Str(String),
    Unit,
    Closure { function: String, captures: Vec<Value> },
    CapturedClosure { function: String, captures: Vec<crate::upvalues::Upvalue> },
}

#[derive(Debug, Clone, PartialEq)]
pub enum OpCode {
    LoadConst(usize),
    LoadLocal(usize),
    StoreLocal(usize),
    Add,
    Sub,
    Mul,
    Lt,
    Jump(usize),
    JumpIfFalse(usize),
    Call(String, usize),
    MakeClosure(String, usize),
    CaptureClosure(String, Vec<usize>),
    CallClosure(usize),
    Return,
}

#[derive(Debug, Clone, Default)]
pub struct Chunk {
    pub constants: Vec<Value>,
    pub code: Vec<OpCode>,
    pub locals_count: usize,
}

#[derive(Debug, Clone)]
pub enum Expr {
    Int(i64),
    Bool(bool),
    Var(String),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Lt(Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    MakeClosure(String, Vec<Expr>),
    CallClosure(Box<Expr>, Vec<Expr>),
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    While(Expr, Vec<Stmt>),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    Return(Expr),
}

#[derive(Debug, Clone)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
}

pub struct BytecodeCompiler {
    locals: HashMap<String, usize>,
    chunk: Chunk,
}

impl BytecodeCompiler {
    pub fn new() -> Self {
        Self {
            locals: HashMap::new(),
            chunk: Chunk::default(),
        }
    }

    pub fn compile_function(mut self, func: &FnDecl) -> Result<Chunk, String> {
        for p in &func.params {
            let slot = self.alloc_local(p);
            let _ = slot;
        }
        for stmt in &func.body {
            self.compile_stmt(stmt)?;
        }
        if !matches!(self.chunk.code.last(), Some(OpCode::Return)) {
            self.chunk.code.push(OpCode::Return);
        }
        Ok(self.chunk)
    }

    fn alloc_local(&mut self, name: &str) -> usize {
        if let Some(&slot) = self.locals.get(name) {
            return slot;
        }
        let slot = self.chunk.locals_count;
        self.chunk.locals_count += 1;
        self.locals.insert(name.to_string(), slot);
        slot
    }

    fn add_const(&mut self, val: Value) -> usize {
        self.chunk.constants.push(val);
        self.chunk.constants.len() - 1
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Let(name, expr) => {
                self.compile_expr(expr)?;
                let slot = self.alloc_local(name);
                self.chunk.code.push(OpCode::StoreLocal(slot));
            }
            Stmt::Assign(name, expr) => {
                self.compile_expr(expr)?;
                let slot = *self
                    .locals
                    .get(name)
                    .ok_or_else(|| format!("Undefined local: {name}"))?;
                self.chunk.code.push(OpCode::StoreLocal(slot));
            }
            Stmt::While(cond, body) => {
                let loop_start = self.chunk.code.len();
                self.compile_expr(cond)?;
                let jump_exit_idx = self.chunk.code.len();
                self.chunk.code.push(OpCode::JumpIfFalse(0));
                for s in body {
                    self.compile_stmt(s)?;
                }
                self.chunk.code.push(OpCode::Jump(loop_start));
                let exit_target = self.chunk.code.len();
                self.chunk.code[jump_exit_idx] = OpCode::JumpIfFalse(exit_target);
            }
            Stmt::If(cond, then_body, else_body) => {
                self.compile_expr(cond)?;
                let branch_index = self.chunk.code.len();
                self.chunk.code.push(OpCode::JumpIfFalse(0));
                for nested in then_body { self.compile_stmt(nested)?; }
                let done_index = self.chunk.code.len();
                self.chunk.code.push(OpCode::Jump(0));
                let else_start = self.chunk.code.len();
                self.chunk.code[branch_index] = OpCode::JumpIfFalse(else_start);
                for nested in else_body { self.compile_stmt(nested)?; }
                let done = self.chunk.code.len();
                self.chunk.code[done_index] = OpCode::Jump(done);
            }
            Stmt::Return(expr) => {
                self.compile_expr(expr)?;
                self.chunk.code.push(OpCode::Return);
            }
        }
        Ok(())
    }

    fn compile_expr(&mut self, expr: &Expr) -> Result<(), String> {
        match expr {
            Expr::Int(v) => {
                let idx = self.add_const(Value::Int(*v));
                self.chunk.code.push(OpCode::LoadConst(idx));
            }
            Expr::Bool(b) => {
                let idx = self.add_const(Value::Bool(*b));
                self.chunk.code.push(OpCode::LoadConst(idx));
            }
            Expr::Var(name) => {
                let slot = *self
                    .locals
                    .get(name)
                    .ok_or_else(|| format!("Undefined variable: {name}"))?;
                self.chunk.code.push(OpCode::LoadLocal(slot));
            }
            Expr::Add(a, b) => {
                self.compile_expr(a)?;
                self.compile_expr(b)?;
                self.chunk.code.push(OpCode::Add);
            }
            Expr::Sub(a, b) => {
                self.compile_expr(a)?;
                self.compile_expr(b)?;
                self.chunk.code.push(OpCode::Sub);
            }
            Expr::Mul(a, b) => {
                self.compile_expr(a)?;
                self.compile_expr(b)?;
                self.chunk.code.push(OpCode::Mul);
            }
            Expr::Lt(a, b) => {
                self.compile_expr(a)?;
                self.compile_expr(b)?;
                self.chunk.code.push(OpCode::Lt);
            }
            Expr::Call(callee, args) => {
                for arg in args {
                    self.compile_expr(arg)?;
                }
                self.chunk.code.push(OpCode::Call(callee.clone(), args.len()));
            }
            Expr::MakeClosure(function, captures) => {
                let mut slots = Vec::new();
                for capture in captures {
                    if let Expr::Var(name) = capture {
                        slots.push(*self.locals.get(name)
                            .ok_or_else(|| format!("Undefined variable: {name}"))?);
                    } else {
                        self.compile_expr(capture)?;
                        let slot = self.chunk.locals_count;
                        self.chunk.locals_count += 1;
                        self.chunk.code.push(OpCode::StoreLocal(slot));
                        slots.push(slot);
                    }
                }
                self.chunk.code.push(OpCode::CaptureClosure(function.clone(), slots));
            }
            Expr::CallClosure(callee, args) => {
                self.compile_expr(callee)?;
                for arg in args {
                    self.compile_expr(arg)?;
                }
                self.chunk.code.push(OpCode::CallClosure(args.len()));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_function_locals_and_while_loop() {
        let func = FnDecl {
            name: "sum_to".to_string(),
            params: vec!["n".to_string()],
            body: vec![
                Stmt::Let("i".to_string(), Expr::Int(0)),
                Stmt::Let("acc".to_string(), Expr::Int(0)),
                Stmt::While(
                    Expr::Lt(Box::new(Expr::Var("i".to_string())), Box::new(Expr::Var("n".to_string()))),
                    vec![
                        Stmt::Assign(
                            "acc".to_string(),
                            Expr::Add(Box::new(Expr::Var("acc".to_string())), Box::new(Expr::Var("i".to_string()))),
                        ),
                        Stmt::Assign(
                            "i".to_string(),
                            Expr::Add(Box::new(Expr::Var("i".to_string())), Box::new(Expr::Int(1))),
                        ),
                    ],
                ),
                Stmt::Return(Expr::Var("acc".to_string())),
            ],
        };
        let chunk = BytecodeCompiler::new().compile_function(&func).expect("compile failed");
        assert_eq!(chunk.locals_count, 3);
        assert!(chunk.code.iter().any(|op| matches!(op, OpCode::JumpIfFalse(_))));
        assert!(chunk.code.iter().any(|op| matches!(op, OpCode::Jump(_))));
        assert_eq!(chunk.code.last(), Some(&OpCode::Return));
    }

    #[test]
    fn compiles_function_call() {
        let func = FnDecl {
            name: "main".to_string(),
            params: vec![],
            body: vec![Stmt::Return(Expr::Call("sum_to".to_string(), vec![Expr::Int(5)]))],
        };
        let chunk = BytecodeCompiler::new().compile_function(&func).expect("compile failed");
        assert!(chunk.code.iter().any(|op| matches!(op, OpCode::Call(name, 1) if name == "sum_to")));
    }
}
