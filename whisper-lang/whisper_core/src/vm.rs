//! WHISP-068: register-based bytecode VM for Whisper Lang.
//!
//! A compact stackless VM: each function owns a fixed register file
//! (parameters in registers `0..n_params`, temporaries above), and
//! instructions name their destination registers explicitly
//! (`add r2, r0, r1`). Calls push a fresh frame; `ret` pops it and
//! writes the return value into the caller's destination register.
//!
//! Safety is enforced at runtime with typed errors, never panics:
//! out-of-bounds registers/jump targets, division by zero, operand
//! type mismatches, unknown functions, and step-limit exhaustion are
//! all `VmError` values. Arithmetic is checked (i64 overflow is a
//! `VmError`, not a wrap or a panic in debug builds).

use std::fmt;

/// A runtime value on the VM's register files.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Unit,
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Int(v) => write!(f, "{v}"),
            Value::Float(v) => write!(f, "{v}"),
            Value::Bool(v) => write!(f, "{v}"),
            Value::Str(v) => write!(f, "{v}"),
            Value::Unit => write!(f, "()"),
        }
    }
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Int(_) => "Int",
            Value::Float(_) => "Float",
            Value::Bool(_) => "Bool",
            Value::Str(_) => "Str",
            Value::Unit => "Unit",
        }
    }
}

/// One bytecode instruction. Register operands are indices into the
/// current frame's register file; jump targets are instruction indices.
#[derive(Debug, Clone, PartialEq)]
pub enum Instr {
    ConstInt(i32, i64),
    ConstFloat(i32, f64),
    ConstBool(i32, bool),
    ConstStr(i32, String),
    Move(i32, i32),
    Add(i32, i32, i32),
    Sub(i32, i32, i32),
    Mul(i32, i32, i32),
    Div(i32, i32, i32),
    Rem(i32, i32, i32),
    Neg(i32, i32),
    Not(i32, i32),
    Eq(i32, i32, i32),
    Ne(i32, i32, i32),
    Lt(i32, i32, i32),
    Le(i32, i32, i32),
    Gt(i32, i32, i32),
    Ge(i32, i32, i32),
    StrConcat(i32, i32, i32),
    Jump(usize),
    JumpIfFalse(i32, usize),
    Call(i32, String, Vec<i32>),
    Ret(Option<i32>),
    Print(i32),
}

impl Instr {
    fn dst(&self) -> Option<usize> {
        match self {
            Instr::ConstInt(r, _)
            | Instr::ConstFloat(r, _)
            | Instr::ConstBool(r, _)
            | Instr::ConstStr(r, _)
            | Instr::Move(r, _)
            | Instr::Add(r, _, _)
            | Instr::Sub(r, _, _)
            | Instr::Mul(r, _, _)
            | Instr::Div(r, _, _)
            | Instr::Rem(r, _, _)
            | Instr::Neg(r, _)
            | Instr::Not(r, _)
            | Instr::Eq(r, _, _)
            | Instr::Ne(r, _, _)
            | Instr::Lt(r, _, _)
            | Instr::Le(r, _, _)
            | Instr::Gt(r, _, _)
            | Instr::Ge(r, _, _)
            | Instr::StrConcat(r, _, _)
            | Instr::Call(r, _, _) => Some(*r as usize),
            _ => None,
        }
    }
}

/// A compiled function: fixed register allocation + instruction stream.
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: String,
    pub num_params: usize,
    pub num_regs: usize,
    pub code: Vec<Instr>,
}

impl Function {
    pub fn new(name: impl Into<String>, num_params: usize, num_regs: usize, code: Vec<Instr>) -> Self {
        assert!(num_regs >= num_params, "num_regs must cover params");
        Function { name: name.into(), num_params, num_regs, code }
    }
}

/// A whole program: a set of named functions.
#[derive(Debug, Clone, Default)]
pub struct Program {
    pub functions: Vec<Function>,
}

impl Program {
    pub fn new(functions: Vec<Function>) -> Self {
        Program { functions }
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.functions.iter().position(|f| f.name == name)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum VmError {
    UnknownFunction(String),
    ArityMismatch { function: String, expected: usize, got: usize },
    RegisterOutOfBounds { register: i32, num_regs: usize },
    JumpOutOfBounds { target: usize, code_len: usize },
    TypeMismatch { op: String, left: String, right: String },
    DivisionByZero,
    ArithmeticOverflow,
    StepLimitExceeded { limit: u64 },
    MissingReturn { function: String },
}

impl fmt::Display for VmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VmError::UnknownFunction(n) => write!(f, "unknown function @{n}"),
            VmError::ArityMismatch { function, expected, got } => {
                write!(f, "function @{function} expects {expected} args, got {got}")
            }
            VmError::RegisterOutOfBounds { register, num_regs } => {
                write!(f, "register r{register} out of bounds (num_regs={num_regs})")
            }
            VmError::JumpOutOfBounds { target, code_len } => {
                write!(f, "jump target {target} out of bounds (code_len={code_len})")
            }
            VmError::TypeMismatch { op, left, right } => {
                write!(f, "type mismatch in {op}: {left} vs {right}")
            }
            VmError::DivisionByZero => write!(f, "division by zero"),
            VmError::ArithmeticOverflow => write!(f, "integer arithmetic overflow"),
            VmError::StepLimitExceeded { limit } => write!(f, "step limit {limit} exceeded"),
            VmError::MissingReturn { function } => write!(f, "function @{function} ended without ret"),
        }
    }
}

impl std::error::Error for VmError {}

struct Frame {
    func: usize,
    pc: usize,
    regs: Vec<Value>,
    return_dst: Option<usize>,
}

/// The virtual machine. One `Vm` owns a program, a frame stack, a
/// captured print log, and a hard step budget.
pub struct Vm {
    program: Program,
    frames: Vec<Frame>,
    pub steps_executed: u64,
    pub max_steps: u64,
    pub output: Vec<String>,
}

impl Vm {
    pub fn new(program: Program) -> Self {
        Vm { program, frames: Vec::new(), steps_executed: 0, max_steps: 1_000_000, output: Vec::new() }
    }

    pub fn with_step_limit(program: Program, max_steps: u64) -> Self {
        let mut vm = Vm::new(program);
        vm.max_steps = max_steps;
        vm
    }

    fn reg(&self, frame: &Frame, r: i32) -> Result<Value, VmError> {
        if r < 0 || (r as usize) >= frame.regs.len() {
            return Err(VmError::RegisterOutOfBounds { register: r, num_regs: frame.regs.len() });
        }
        Ok(frame.regs[r as usize].clone())
    }

    fn set_reg(&mut self, frame_idx: usize, r: i32, v: Value) -> Result<(), VmError> {
        let frame = &mut self.frames[frame_idx];
        if r < 0 || (r as usize) >= frame.regs.len() {
            return Err(VmError::RegisterOutOfBounds { register: r, num_regs: frame.regs.len() });
        }
        frame.regs[r as usize] = v;
        Ok(())
    }

    fn check_jump(&self, target: usize, code_len: usize) -> Result<(), VmError> {
        if target >= code_len {
            return Err(VmError::JumpOutOfBounds { target, code_len });
        }
        Ok(())
    }

    /// Execute `entry` with `args`; returns the function's return value.
    pub fn run(&mut self, entry: &str, args: &[Value]) -> Result<Value, VmError> {
        let entry_idx = self
            .program
            .find(entry)
            .ok_or_else(|| VmError::UnknownFunction(entry.to_string()))?;
        self.frames.clear();
        self.push_frame(entry_idx, args.to_vec(), None)?;
        loop {
            if self.frames.is_empty() {
                return Err(VmError::MissingReturn { function: entry.to_string() });
            }
            if self.steps_executed >= self.max_steps {
                return Err(VmError::StepLimitExceeded { limit: self.max_steps });
            }
            let frame_idx = self.frames.len() - 1;
            let (func_idx, pc) = {
                let fr = &self.frames[frame_idx];
                (fr.func, fr.pc)
            };
            let code_len = self.program.functions[func_idx].code.len();
            if pc >= code_len {
                let fname = self.program.functions[func_idx].name.clone();
                return Err(VmError::MissingReturn { function: fname });
            }
            let instr = self.program.functions[func_idx].code[pc].clone();
            self.frames[frame_idx].pc += 1;
            self.steps_executed += 1;

            match instr {
                Instr::Ret(src) => {
                    let value = match src {
                        Some(r) => self.reg(&self.frames[frame_idx], r)?,
                        None => Value::Unit,
                    };
                    let frame = self.frames.pop().unwrap();
                    match frame.return_dst {
                        None => return Ok(value),
                        Some(dst) => {
                            let caller_idx = self.frames.len() - 1;
                            self.set_reg(caller_idx, dst as i32, value)?;
                        }
                    }
                }
                Instr::Jump(target) => {
                    self.check_jump(target, code_len)?;
                    self.frames[frame_idx].pc = target;
                }
                Instr::JumpIfFalse(cond, target) => {
                    let v = self.reg(&self.frames[frame_idx], cond)?;
                    match v {
                        Value::Bool(false) => {
                            self.check_jump(target, code_len)?;
                            self.frames[frame_idx].pc = target;
                        }
                        Value::Bool(true) => {}
                        other => {
                            return Err(VmError::TypeMismatch {
                                op: "cond_br".to_string(),
                                left: other.type_name().to_string(),
                                right: "Bool".to_string(),
                            })
                        }
                    }
                }
                Instr::Call(dst, ref name, ref arg_regs) => {
                    let callee = self
                        .program
                        .find(name)
                        .ok_or_else(|| VmError::UnknownFunction(name.clone()))?;
                    let mut argv = Vec::with_capacity(arg_regs.len());
                    for &r in arg_regs {
                        argv.push(self.reg(&self.frames[frame_idx], r)?);
                    }
                    self.push_frame(callee, argv, Some(dst as usize))?;
                }
                Instr::Print(r) => {
                    let v = self.reg(&self.frames[frame_idx], r)?;
                    self.output.push(v.to_string());
                }
                other => {
                    let value = self.eval(&other, frame_idx)?;
                    if let Some(dst) = other.dst() {
                        self.set_reg(frame_idx, dst as i32, value)?;
                    }
                }
            }
        }
    }

    fn push_frame(&mut self, func_idx: usize, args: Vec<Value>, return_dst: Option<usize>) -> Result<(), VmError> {
        let func = &self.program.functions[func_idx];
        if args.len() != func.num_params {
            return Err(VmError::ArityMismatch {
                function: func.name.clone(),
                expected: func.num_params,
                got: args.len(),
            });
        }
        let mut regs = vec![Value::Unit; func.num_regs];
        for (i, a) in args.into_iter().enumerate() {
            regs[i] = a;
        }
        self.frames.push(Frame { func: func_idx, pc: 0, regs, return_dst });
        Ok(())
    }

    fn eval(&self, instr: &Instr, frame_idx: usize) -> Result<Value, VmError> {
        let frame = &self.frames[frame_idx];
        let get = |r: i32| self.reg(frame, r);
        match instr {
            Instr::ConstInt(_, v) => Ok(Value::Int(*v)),
            Instr::ConstFloat(_, v) => Ok(Value::Float(*v)),
            Instr::ConstBool(_, v) => Ok(Value::Bool(*v)),
            Instr::ConstStr(_, v) => Ok(Value::Str(v.clone())),
            Instr::Move(_, s) => get(*s),
            Instr::Neg(_, s) => match get(*s)? {
                Value::Int(v) => v.checked_neg().map(Value::Int).ok_or(VmError::ArithmeticOverflow),
                Value::Float(v) => Ok(Value::Float(-v)),
                other => Err(type_err("neg", other.type_name(), "Int|Float")),
            },
            Instr::Not(_, s) => match get(*s)? {
                Value::Bool(b) => Ok(Value::Bool(!b)),
                Value::Int(v) => Ok(Value::Int(!v)),
                other => Err(type_err("not", other.type_name(), "Bool|Int")),
            },
            Instr::StrConcat(_, a, b) => match (get(*a)?, get(*b)?) {
                (Value::Str(x), Value::Str(y)) => Ok(Value::Str(x + &y)),
                (x, y) => Err(type_err("str_concat", x.type_name(), y.type_name())),
            },
            Instr::Add(_, a, b) => self.arith("add", get(*a)?, get(*b)?),
            Instr::Sub(_, a, b) => self.arith("sub", get(*a)?, get(*b)?),
            Instr::Mul(_, a, b) => self.arith("mul", get(*a)?, get(*b)?),
            Instr::Div(_, a, b) => self.arith("div", get(*a)?, get(*b)?),
            Instr::Rem(_, a, b) => self.arith("rem", get(*a)?, get(*b)?),
            Instr::Eq(_, a, b) => Ok(Value::Bool(get(*a)? == get(*b)?)),
            Instr::Ne(_, a, b) => Ok(Value::Bool(get(*a)? != get(*b)?)),
            Instr::Lt(_, a, b) => self.compare("lt", get(*a)?, get(*b)?),
            Instr::Le(_, a, b) => self.compare("le", get(*a)?, get(*b)?),
            Instr::Gt(_, a, b) => self.compare("gt", get(*a)?, get(*b)?),
            Instr::Ge(_, a, b) => self.compare("ge", get(*a)?, get(*b)?),
            // Control instructions are handled in run(); reaching eval is a bug.
            _ => unreachable!("non-evaluable instruction in eval"),
        }
    }

    fn arith(&self, op: &'static str, a: Value, b: Value) -> Result<Value, VmError> {
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => {
                let r = match op {
                    "add" => x.checked_add(y),
                    "sub" => x.checked_sub(y),
                    "mul" => x.checked_mul(y),
                    "div" => {
                        if y == 0 { return Err(VmError::DivisionByZero); }
                        x.checked_div(y)
                    }
                    "rem" => {
                        if y == 0 { return Err(VmError::DivisionByZero); }
                        x.checked_rem(y)
                    }
                    _ => unreachable!(),
                };
                r.map(Value::Int).ok_or(VmError::ArithmeticOverflow)
            }
            (Value::Float(x), Value::Float(y)) => {
                let r = match op {
                    "add" => x + y,
                    "sub" => x - y,
                    "mul" => x * y,
                    "div" => {
                        if y == 0.0 { return Err(VmError::DivisionByZero); }
                        x / y
                    }
                    "rem" => {
                        if y == 0.0 { return Err(VmError::DivisionByZero); }
                        x % y
                    }
                    _ => unreachable!(),
                };
                Ok(Value::Float(r))
            }
            (x, y) => Err(type_err(op, x.type_name(), y.type_name())),
        }
    }

    fn compare(&self, op: &'static str, a: Value, b: Value) -> Result<Value, VmError> {
        let r = match (a, b) {
            (Value::Int(x), Value::Int(y)) => cmp_int(op, x, y),
            (Value::Float(x), Value::Float(y)) => cmp_float(op, x, y),
            (x, y) => return Err(type_err(op, x.type_name(), y.type_name())),
        };
        Ok(Value::Bool(r))
    }
}

fn type_err(op: &str, left: &str, right: &str) -> VmError {
    VmError::TypeMismatch { op: op.to_string(), left: left.to_string(), right: right.to_string() }
}

fn cmp_int(op: &str, x: i64, y: i64) -> bool {
    match op {
        "lt" => x < y, "le" => x <= y, "gt" => x > y, _ => x >= y,
    }
}

fn cmp_float(op: &str, x: f64, y: f64) -> bool {
    match op {
        "lt" => x < y, "le" => x <= y, "gt" => x > y, _ => x >= y,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run1(code: Vec<Instr>, num_regs: usize, args: &[Value]) -> Result<Value, VmError> {
        let prog = Program::new(vec![Function::new("main", args.len(), num_regs, code)]);
        Vm::new(prog).run("main", args)
    }

    #[test]
    fn arithmetic_and_constants() {
        // r2 = 6*7 + 2 = 44
        let v = run1(vec![
            Instr::ConstInt(0, 6),
            Instr::ConstInt(1, 7),
            Instr::Mul(2, 0, 1),
            Instr::ConstInt(1, 2),
            Instr::Add(2, 2, 1),
            Instr::Ret(Some(2)),
        ], 3, &[]).unwrap();
        assert_eq!(v, Value::Int(44));
    }

    #[test]
    fn loop_sums_one_to_ten() {
        // r0=i, r1=acc, r2=1, r3=10 ; loop while i<=10
        let code = vec![
            Instr::ConstInt(0, 1),          // 0 i=1
            Instr::ConstInt(1, 0),          // 1 acc=0
            Instr::ConstInt(2, 1),          // 2 one
            Instr::ConstInt(3, 10),         // 3 ten
            Instr::Le(4, 0, 3),             // 4 loop: cond = i<=10
            Instr::JumpIfFalse(4, 9),       // 5 -> end
            Instr::Add(1, 1, 0),            // 6 acc+=i
            Instr::Add(0, 0, 2),            // 7 i+=1
            Instr::Jump(4),                 // 8 -> loop
            Instr::Ret(Some(1)),            // 9 end
        ];
        assert_eq!(run1(code, 5, &[]).unwrap(), Value::Int(55));
    }

    #[test]
    fn recursive_fib_calls() {
        // fib(n): if n<2 ret n; else fib(n-1)+fib(n-2). regs: 0=n,1=tmp,2=a,3=b,4=one,5=two
        let fib = Function::new("fib", 1, 6, vec![
            Instr::ConstInt(4, 1),              // 0
            Instr::ConstInt(5, 2),              // 1
            Instr::Lt(1, 0, 5),                 // 2 cond=n<2
            Instr::JumpIfFalse(1, 5),           // 3 -> else
            Instr::Ret(Some(0)),                // 4 base
            Instr::Sub(1, 0, 4),                // 5 else: n-1
            Instr::Call(2, "fib".into(), vec![1]), // 6 a=fib(n-1)
            Instr::Sub(1, 0, 5),                // 7 n-2
            Instr::Call(3, "fib".into(), vec![1]), // 8 b=fib(n-2)
            Instr::Add(2, 2, 3),                // 9 a+b
            Instr::Ret(Some(2)),                // 10
        ]);
        let prog = Program::new(vec![fib]);
        let mut vm = Vm::new(prog);
        assert_eq!(vm.run("fib", &[Value::Int(10)]).unwrap(), Value::Int(55));
        assert_eq!(vm.run("fib", &[Value::Int(0)]).unwrap(), Value::Int(0));
        assert_eq!(vm.run("fib", &[Value::Int(1)]).unwrap(), Value::Int(1));
    }

    #[test]
    fn print_captures_output() {
        let mut vm = Vm::new(Program::new(vec![Function::new("main", 0, 2, vec![
            Instr::ConstStr(0, "hello".into()),
            Instr::Print(0),
            Instr::ConstInt(1, 42),
            Instr::Print(1),
            Instr::Ret(None),
        ])]));
        assert_eq!(vm.run("main", &[]).unwrap(), Value::Unit);
        assert_eq!(vm.output, vec!["hello".to_string(), "42".to_string()]);
    }

    #[test]
    fn errors_are_typed_not_panics() {
        // division by zero
        let div0 = run1(vec![
            Instr::ConstInt(0, 10), Instr::ConstInt(1, 0),
            Instr::Div(2, 0, 1), Instr::Ret(Some(2)),
        ], 3, &[]);
        assert_eq!(div0, Err(VmError::DivisionByZero));

        // type mismatch
        let mismatch = run1(vec![
            Instr::ConstInt(0, 1), Instr::ConstStr(1, "x".into()),
            Instr::Add(2, 0, 1), Instr::Ret(Some(2)),
        ], 3, &[]);
        assert!(matches!(&mismatch, Err(VmError::TypeMismatch { op, .. }) if op == "add"), "{mismatch:?}");

        // jump out of bounds
        let badjump = run1(vec![Instr::Jump(99)], 1, &[]);
        assert!(matches!(badjump, Err(VmError::JumpOutOfBounds { target: 99, .. })));

        // register out of bounds
        let badreg = run1(vec![Instr::ConstInt(7, 1), Instr::Ret(Some(7))], 2, &[]);
        assert!(matches!(badreg, Err(VmError::RegisterOutOfBounds { register: 7, .. })));

        // missing return
        let falloff = run1(vec![Instr::ConstInt(0, 1)], 1, &[]);
        assert!(matches!(falloff, Err(VmError::MissingReturn { .. })));

        // unknown entry function
        let mut vm = Vm::new(Program::new(vec![]));
        assert_eq!(vm.run("nope", &[]), Err(VmError::UnknownFunction("nope".into())));

        // arity mismatch (entry declared with 0 params, called with 2)
        let mut vm = Vm::new(Program::new(vec![Function::new("main", 0, 2, vec![Instr::Ret(None)])]));
        let arity = vm.run("main", &[Value::Int(1), Value::Int(2)]);
        assert!(matches!(arity, Err(VmError::ArityMismatch { expected: 0, got: 2, .. })), "{arity:?}");
    }

    #[test]
    fn step_limit_stops_infinite_loop() {
        let prog = Program::new(vec![Function::new("spin", 0, 1, vec![
            Instr::ConstInt(0, 1),
            Instr::Jump(1),
        ])]);
        let mut vm = Vm::with_step_limit(prog, 1000);
        let r = vm.run("spin", &[]);
        assert_eq!(r, Err(VmError::StepLimitExceeded { limit: 1000 }));
        assert_eq!(vm.steps_executed, 1000);
    }

    #[test]
    fn comparisons_and_floats() {
        let v = run1(vec![
            Instr::ConstFloat(0, 1.5),
            Instr::ConstFloat(1, 2.25),
            Instr::Add(2, 0, 1),
            Instr::Ret(Some(2)),
        ], 3, &[]).unwrap();
        assert_eq!(v, Value::Float(3.75));
    }
}
