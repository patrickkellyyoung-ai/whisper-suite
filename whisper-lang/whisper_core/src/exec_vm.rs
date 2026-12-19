//! WHISP-273: stack-bytecode executor with bounded call frames and native calls.
//!
//! The executor consumes `compiler::Chunk` directly. Each call gets an isolated
//! operand stack and local array; recursive calls therefore cannot overwrite a
//! caller's temporaries. Closure values carry explicit captured values, and the
//! `CallClosure` opcode prepends them to the callee's arguments.

use std::collections::HashMap;
use std::fmt;

use crate::compiler::{BytecodeCompiler, Chunk, FnDecl, OpCode, Value};
use crate::upvalues::Upvalue;

pub const DEFAULT_STEP_LIMIT: u64 = 1_000_000;
pub const DEFAULT_RECURSION_LIMIT: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecError {
    UnknownFunction(String),
    ArityMismatch { function: String, expected: usize, got: usize },
    RecursionLimitExceeded { limit: usize },
    StepLimitExceeded { limit: u64 },
    MissingReturn { function: String },
    InvalidConstant { function: String, index: usize },
    InvalidLocal { function: String, index: usize },
    InvalidJump { function: String, target: usize, code_len: usize },
    StackUnderflow { function: String, pc: usize },
    TypeMismatch { operation: String, expected: String, got: String },
    DivisionByZero,
    ArithmeticOverflow,
    AssertionFailed(String),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFunction(name) => write!(f, "unknown function `{name}`"),
            Self::ArityMismatch { function, expected, got } => {
                write!(f, "function `{function}` expects {expected} arguments, got {got}")
            }
            Self::RecursionLimitExceeded { limit } => write!(f, "recursion limit {limit} exceeded"),
            Self::StepLimitExceeded { limit } => write!(f, "instruction limit {limit} exceeded"),
            Self::MissingReturn { function } => write!(f, "function `{function}` ended without return"),
            Self::InvalidConstant { function, index } => write!(f, "constant {index} out of bounds in `{function}`"),
            Self::InvalidLocal { function, index } => write!(f, "local {index} out of bounds in `{function}`"),
            Self::InvalidJump { function, target, code_len } => {
                write!(f, "jump target {target} out of bounds in `{function}` (code length {code_len})")
            }
            Self::StackUnderflow { function, pc } => write!(f, "operand stack underflow in `{function}` at {pc}"),
            Self::TypeMismatch { operation, expected, got } => {
                write!(f, "{operation} expected {expected}, got {got}")
            }
            Self::DivisionByZero => write!(f, "division by zero"),
            Self::ArithmeticOverflow => write!(f, "integer arithmetic overflow"),
            Self::AssertionFailed(message) => write!(f, "assertion failed: {message}"),
        }
    }
}

impl std::error::Error for ExecError {}

#[derive(Debug, Clone)]
pub struct ExecFunction {
    pub name: String,
    pub arity: usize,
    pub chunk: Chunk,
}

#[derive(Debug, Clone, Default)]
pub struct ExecProgram {
    functions: Vec<ExecFunction>,
    by_name: HashMap<String, usize>,
}

impl ExecProgram {
    pub fn new() -> Self { Self::default() }

    pub fn compile(declarations: &[FnDecl]) -> Result<Self, String> {
        let mut program = Self::new();
        for declaration in declarations {
            let chunk = BytecodeCompiler::new().compile_function(declaration)?;
            program.add_function(declaration.name.clone(), declaration.params.len(), chunk)?;
        }
        Ok(program)
    }

    pub fn add_function(&mut self, name: impl Into<String>, arity: usize, chunk: Chunk) -> Result<(), String> {
        let name = name.into();
        if name.is_empty() { return Err("function name must not be empty".to_string()); }
        if self.by_name.contains_key(&name) { return Err(format!("duplicate function `{name}`")); }
        let index = self.functions.len();
        self.functions.push(ExecFunction { name: name.clone(), arity, chunk });
        self.by_name.insert(name, index);
        Ok(())
    }

    fn function_index(&self, name: &str) -> Result<usize, ExecError> {
        self.by_name.get(name).copied().ok_or_else(|| ExecError::UnknownFunction(name.to_string()))
    }
}

#[derive(Debug)]
struct CallFrame {
    function: usize,
    pc: usize,
    locals: Vec<Upvalue>,
    captured_count: usize,
    operands: Vec<Value>,
}

impl Drop for CallFrame {
    fn drop(&mut self) {
        for local in &self.locals[self.captured_count..] {
            local.close();
        }
    }
}

pub struct ExecVm {
    program: ExecProgram,
    frames: Vec<CallFrame>,
    pub output: Vec<String>,
    pub steps_executed: u64,
    pub max_steps: u64,
    pub max_recursion: usize,
}

impl ExecVm {
    pub fn new(program: ExecProgram) -> Self {
        Self::with_limits(program, DEFAULT_STEP_LIMIT, DEFAULT_RECURSION_LIMIT)
    }

    pub fn with_limits(program: ExecProgram, max_steps: u64, max_recursion: usize) -> Self {
        Self { program, frames: Vec::new(), output: Vec::new(), steps_executed: 0,
               max_steps, max_recursion }
    }

    pub fn run(&mut self, entry: &str, args: &[Value]) -> Result<Value, ExecError> {
        let result = self.execute(entry, args);
        self.frames.clear();
        result
    }

    fn execute(&mut self, entry: &str, args: &[Value]) -> Result<Value, ExecError> {
        let entry_index = self.program.function_index(entry)?;
        self.frames.clear();
        self.output.clear();
        self.steps_executed = 0;
        self.push_frame(entry_index, args.to_vec())?;

        loop {
            if self.steps_executed >= self.max_steps {
                return Err(ExecError::StepLimitExceeded { limit: self.max_steps });
            }
            let frame_index = self.frames.len() - 1;
            let function_index = self.frames[frame_index].function;
            let function = &self.program.functions[function_index];
            let pc = self.frames[frame_index].pc;
            let instruction = function.chunk.code.get(pc).cloned().ok_or_else(|| {
                ExecError::MissingReturn { function: function.name.clone() }
            })?;
            self.frames[frame_index].pc += 1;
            self.steps_executed += 1;

            match instruction {
                OpCode::LoadConst(index) => {
                    let function = &self.program.functions[function_index];
                    let value = function.chunk.constants.get(index).cloned().ok_or_else(|| {
                        ExecError::InvalidConstant { function: function.name.clone(), index }
                    })?;
                    self.frames[frame_index].operands.push(value);
                }
                OpCode::LoadLocal(index) => {
                    let function = &self.program.functions[function_index];
                    let value = self.frames[frame_index].locals.get(index).map(Upvalue::read).ok_or_else(|| {
                        ExecError::InvalidLocal { function: function.name.clone(), index }
                    })?;
                    self.frames[frame_index].operands.push(value);
                }
                OpCode::StoreLocal(index) => {
                    let value = self.pop_operand(frame_index)?;
                    let function = &self.program.functions[function_index];
                    let local = self.frames[frame_index].locals.get_mut(index).ok_or_else(|| {
                        ExecError::InvalidLocal { function: function.name.clone(), index }
                    })?;
                    local.write(value);
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Lt => {
                    let right = self.pop_operand(frame_index)?;
                    let left = self.pop_operand(frame_index)?;
                    let value = eval_binary(instruction, left, right)?;
                    self.frames[frame_index].operands.push(value);
                }
                OpCode::Jump(target) => self.set_pc(frame_index, target)?,
                OpCode::JumpIfFalse(target) => {
                    let condition = self.pop_operand(frame_index)?;
                    match condition {
                        Value::Bool(false) => self.set_pc(frame_index, target)?,
                        Value::Bool(true) => {}
                        other => return Err(type_error("branch", "Bool", &other)),
                    }
                }
                OpCode::Call(name, arity) => {
                    let args = self.pop_args(frame_index, arity)?;
                    if let Some(value) = self.call_native(&name, &args)? {
                        self.frames[frame_index].operands.push(value);
                    } else {
                        let callee = self.program.function_index(&name)?;
                        self.check_arity(callee, args.len())?;
                        self.push_frame(callee, args)?;
                    }
                }
                OpCode::MakeClosure(name, capture_count) => {
                    let function = self.program.function_index(&name)?;
                    let captures = self.pop_args(frame_index, capture_count)?;
                    if captures.len() > self.program.functions[function].arity {
                        return Err(ExecError::ArityMismatch {
                            function: name,
                            expected: self.program.functions[function].arity,
                            got: captures.len(),
                        });
                    }
                    self.frames[frame_index].operands.push(Value::Closure { function: self.program.functions[function].name.clone(), captures });
                }
                OpCode::CaptureClosure(name, slots) => {
                    let function = self.program.function_index(&name)?;
                    if slots.len() > self.program.functions[function].arity {
                        return Err(ExecError::ArityMismatch {
                            function: name, expected: self.program.functions[function].arity,
                            got: slots.len(),
                        });
                    }
                    let mut captures = Vec::new();
                    for index in slots {
                        captures.push(self.frames[frame_index].locals.get(index).cloned().ok_or_else(|| {
                            ExecError::InvalidLocal {
                                function: self.program.functions[function_index].name.clone(), index,
                            }
                        })?);
                    }
                    self.frames[frame_index].operands.push(Value::CapturedClosure { function: name, captures });
                }
                OpCode::CallClosure(arity) => {
                    let args = self.pop_args(frame_index, arity)?;
                    let callee_value = self.pop_operand(frame_index)?;
                    if let Value::CapturedClosure { function: name, captures } = callee_value {
                        let callee = self.program.function_index(&name)?;
                        self.push_captured_frame(callee, args, captures)?;
                        continue;
                    }
                    let Value::Closure { function: name, captures } = callee_value else {
                        return Err(ExecError::TypeMismatch {
                            operation: "closure call".to_string(), expected: "Closure".to_string(),
                            got: value_type(&callee_value).to_string(),
                        });
                    };
                    let callee = self.program.function_index(&name)?;
                    let mut all_args = captures;
                    all_args.extend(args);
                    self.check_arity(callee, all_args.len())?;
                    self.push_frame(callee, all_args)?;
                }
                OpCode::Return => {
                    let result = self.frames[frame_index].operands.pop().unwrap_or(Value::Unit);
                    self.frames.pop();
                    if let Some(caller) = self.frames.last_mut() {
                        caller.operands.push(result);
                    } else {
                        return Ok(result);
                    }
                }
            }
        }
    }

    fn push_frame(&mut self, function: usize, args: Vec<Value>) -> Result<(), ExecError> {
        self.push_captured_frame(function, args, Vec::new())
    }

    fn push_captured_frame(&mut self, function: usize, args: Vec<Value>, captures: Vec<Upvalue>) -> Result<(), ExecError> {
        if self.frames.len() >= self.max_recursion {
            return Err(ExecError::RecursionLimitExceeded { limit: self.max_recursion });
        }
        self.check_arity(function, args.len() + captures.len())?;
        let function_data = &self.program.functions[function];
        if function_data.chunk.locals_count < function_data.arity {
            return Err(ExecError::InvalidLocal {
                function: function_data.name.clone(), index: function_data.arity - 1,
            });
        }
        let mut locals: Vec<Upvalue> = (0..function_data.chunk.locals_count)
            .map(|_| Upvalue::open(Value::Unit)).collect();
        let captured_count = captures.len();
        for (slot, capture) in captures.into_iter().enumerate() {
            locals[slot] = capture;
        }
        for (slot, arg) in args.into_iter().enumerate() {
            locals[slot + captured_count].write(arg);
        }
        self.frames.push(CallFrame { function, pc: 0, locals, captured_count, operands: Vec::new() });
        Ok(())
    }

    fn check_arity(&self, function: usize, got: usize) -> Result<(), ExecError> {
        let target = &self.program.functions[function];
        if target.arity != got {
            return Err(ExecError::ArityMismatch { function: target.name.clone(), expected: target.arity, got });
        }
        Ok(())
    }

    fn pop_operand(&mut self, frame: usize) -> Result<Value, ExecError> {
        self.frames[frame].operands.pop().ok_or_else(|| ExecError::StackUnderflow {
            function: self.program.functions[self.frames[frame].function].name.clone(),
            pc: self.frames[frame].pc.saturating_sub(1),
        })
    }

    fn pop_args(&mut self, frame: usize, count: usize) -> Result<Vec<Value>, ExecError> {
        if count > self.frames[frame].operands.len() {
            return Err(ExecError::StackUnderflow {
                function: self.program.functions[self.frames[frame].function].name.clone(),
                pc: self.frames[frame].pc.saturating_sub(1),
            });
        }
        let split = self.frames[frame].operands.len() - count;
        Ok(self.frames[frame].operands.split_off(split))
    }

    fn set_pc(&mut self, frame: usize, target: usize) -> Result<(), ExecError> {
        let function = &self.program.functions[self.frames[frame].function];
        if target >= function.chunk.code.len() {
            return Err(ExecError::InvalidJump { function: function.name.clone(), target,
                                                code_len: function.chunk.code.len() });
        }
        self.frames[frame].pc = target;
        Ok(())
    }

    /// Return true when a native function handled the call.
    fn call_native(&mut self, name: &str, args: &[Value]) -> Result<Option<Value>, ExecError> {
        match name {
            "print" => {
                self.output.push(args.iter().map(display_value).collect::<Vec<_>>().join(" "));
                Ok(Some(Value::Unit))
            }
            "assert" => {
                if !(1..=2).contains(&args.len()) {
                    return Err(ExecError::ArityMismatch { function: name.to_string(), expected: 1, got: args.len() });
                }
                match &args[0] {
                    Value::Bool(true) => Ok(Some(Value::Unit)),
                    Value::Bool(false) => Err(ExecError::AssertionFailed(args.get(1).map(display_value).unwrap_or_default())),
                    other => Err(type_error("assert", "Bool", other)),
                }
            }
            _ => Ok(None),
        }
    }
}

fn eval_binary(op: OpCode, left: Value, right: Value) -> Result<Value, ExecError> {
    match (op, left, right) {
        (OpCode::Add, Value::Int(a), Value::Int(b)) => a.checked_add(b).map(Value::Int).ok_or(ExecError::ArithmeticOverflow),
        (OpCode::Sub, Value::Int(a), Value::Int(b)) => a.checked_sub(b).map(Value::Int).ok_or(ExecError::ArithmeticOverflow),
        (OpCode::Mul, Value::Int(a), Value::Int(b)) => a.checked_mul(b).map(Value::Int).ok_or(ExecError::ArithmeticOverflow),
        (OpCode::Lt, Value::Int(a), Value::Int(b)) => Ok(Value::Bool(a < b)),
        (OpCode::Add, Value::Str(a), Value::Str(b)) => Ok(Value::Str(a + &b)),
        (op, a, b) => Err(ExecError::TypeMismatch {
            operation: match op { OpCode::Add => "add", OpCode::Sub => "sub", OpCode::Mul => "mul", OpCode::Lt => "lt", _ => "binary op" }.to_string(),
            expected: "compatible Int values (or two Str values for add)".to_string(),
            got: format!("{} and {}", value_type(&a), value_type(&b)),
        }),
    }
}

fn value_type(value: &Value) -> &'static str {
    match value {
        Value::Int(_) => "Int", Value::Bool(_) => "Bool", Value::Str(_) => "Str", Value::Unit => "Unit",
        Value::Closure { .. } | Value::CapturedClosure { .. } => "Closure",
    }
}

fn type_error(operation: &str, expected: &str, got: &Value) -> ExecError {
    ExecError::TypeMismatch { operation: operation.to_string(), expected: expected.to_string(), got: value_type(got).to_string() }
}

fn display_value(value: &Value) -> String {
    match value {
        Value::Int(v) => v.to_string(), Value::Bool(v) => v.to_string(), Value::Str(v) => v.clone(),
        Value::Unit => "()".to_string(),
        Value::Closure { function, .. } | Value::CapturedClosure { function, .. } => format!("<closure {function}>"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{Expr, Stmt};

    fn decl(name: &str, params: &[&str], body: Vec<Stmt>) -> FnDecl {
        FnDecl { name: name.to_string(), params: params.iter().map(|p| (*p).to_string()).collect(), body }
    }

    fn run(functions: Vec<FnDecl>, entry: &str, args: &[Value]) -> (Value, Vec<String>) {
        let program = ExecProgram::compile(&functions).expect("compile functions");
        let mut vm = ExecVm::new(program);
        let result = vm.run(entry, args).expect("execute bytecode");
        (result, vm.output)
    }

    #[test]
    fn exec_vm_executes_recursive_factorial_and_fibonacci() {
        let fact = decl("factorial", &["n"], vec![
            Stmt::If(
                Expr::Lt(Box::new(Expr::Var("n".into())), Box::new(Expr::Int(2))),
                vec![Stmt::Return(Expr::Int(1))],
                vec![Stmt::Return(Expr::Mul(
                    Box::new(Expr::Var("n".into())),
                    Box::new(Expr::Call("factorial".into(), vec![Expr::Sub(
                        Box::new(Expr::Var("n".into())), Box::new(Expr::Int(1)),
                    )])),
                ))],
            ),
        ]);
        let fib = decl("fib", &["n"], vec![
            Stmt::If(
                Expr::Lt(Box::new(Expr::Var("n".into())), Box::new(Expr::Int(2))),
                vec![Stmt::Return(Expr::Var("n".into()))],
                vec![Stmt::Return(Expr::Add(
                    Box::new(Expr::Call("fib".into(), vec![Expr::Sub(Box::new(Expr::Var("n".into())), Box::new(Expr::Int(1)))])),
                    Box::new(Expr::Call("fib".into(), vec![Expr::Sub(Box::new(Expr::Var("n".into())), Box::new(Expr::Int(2)))])),
                ))],
            ),
        ]);
        let sum = decl("sum", &["n"], vec![
            Stmt::Return(Expr::Call("sum_loop".into(), vec![Expr::Var("n".into()), Expr::Int(0)])),
        ]);
        let sum_loop = decl("sum_loop", &["n", "total"], vec![
            Stmt::While(Expr::Lt(Box::new(Expr::Int(0)), Box::new(Expr::Var("n".into()))), vec![
                Stmt::Assign("total".into(), Expr::Add(Box::new(Expr::Var("total".into())), Box::new(Expr::Var("n".into())))),
                Stmt::Assign("n".into(), Expr::Sub(Box::new(Expr::Var("n".into())), Box::new(Expr::Int(1)))),
            ]),
            Stmt::Return(Expr::Var("total".into())),
        ]);
        let funcs = vec![fact, fib, sum, sum_loop];
        assert_eq!(run(funcs.clone(), "factorial", &[Value::Int(6)]).0, Value::Int(720));
        assert_eq!(run(funcs.clone(), "fib", &[Value::Int(10)]).0, Value::Int(55));
        assert_eq!(run(funcs, "sum", &[Value::Int(100)]).0, Value::Int(5050));
    }

    #[test]
    fn exec_vm_native_print_and_assert_are_executable() {
        let fib = decl("fib", &["n"], vec![
            Stmt::Return(Expr::Call("fib_inner".into(), vec![Expr::Var("n".into()), Expr::Int(0), Expr::Int(1)])),
        ]);
        let inner = decl("fib_inner", &["n", "a", "b"], vec![
            Stmt::While(Expr::Lt(Box::new(Expr::Int(0)), Box::new(Expr::Var("n".into()))), vec![
                Stmt::Assign("n".into(), Expr::Sub(Box::new(Expr::Var("n".into())), Box::new(Expr::Int(1)))),
                Stmt::Assign("b".into(), Expr::Add(Box::new(Expr::Var("a".into())), Box::new(Expr::Var("b".into())))),
                Stmt::Assign("a".into(), Expr::Sub(Box::new(Expr::Var("b".into())), Box::new(Expr::Var("a".into())))),
            ]), Stmt::Return(Expr::Var("a".into())),
        ]);
        let main = decl("main", &[], vec![
            Stmt::Let("answer".into(), Expr::Call("fib".into(), vec![Expr::Int(8)])),
            Stmt::Let("printed".into(), Expr::Call("print".into(), vec![Expr::Var("answer".into())])),
            Stmt::Return(Expr::Call("assert".into(), vec![Expr::Lt(Box::new(Expr::Int(0)), Box::new(Expr::Var("answer".into())))])),
        ]);
        let program = ExecProgram::compile(&[fib, inner, main]).unwrap();
        let mut vm = ExecVm::new(program);
        assert_eq!(vm.run("main", &[]).unwrap(), Value::Unit);
        assert_eq!(vm.output, vec!["21"]);
    }

    #[test]
    fn exec_vm_closure_captures_values_and_checks_limits() {
        let add_capture = decl("add_capture", &["captured", "x"], vec![
            Stmt::Return(Expr::Add(Box::new(Expr::Var("captured".into())), Box::new(Expr::Var("x".into())))),
        ]);
        let chunk = Chunk {
            constants: vec![Value::Int(40), Value::Int(2)],
            code: vec![OpCode::LoadConst(0), OpCode::MakeClosure("add_capture".into(), 1),
                       OpCode::LoadConst(1), OpCode::CallClosure(1), OpCode::Return],
            locals_count: 0,
        };
        let mut program = ExecProgram::compile(&[add_capture]).unwrap();
        program.add_function("closure_main", 0, chunk).unwrap();
        let mut vm = ExecVm::new(program);
        assert_eq!(vm.run("closure_main", &[]).unwrap(), Value::Int(42));

        let recurse = decl("again", &[], vec![Stmt::Return(Expr::Call("again".into(), vec![]))]);
        let mut vm = ExecVm::with_limits(ExecProgram::compile(&[recurse]).unwrap(), 100, 12);
        assert_eq!(vm.run("again", &[]), Err(ExecError::RecursionLimitExceeded { limit: 12 }));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use crate::compiler::{Expr, Stmt};
    let declaration = FnDecl { name: "main".into(), params: vec![], body: vec![
        Stmt::Return(Expr::Int(244)),
    ] };
    let program = ExecProgram::compile(&[declaration])?;
    let mut vm = ExecVm::new(program);
    assert_eq!(vm.run("main", &[])?, Value::Int(244));
    println!("WHISP-273 PASS");
    Ok(())
}
