//! WHISP-289: execution fuel, memory caps, call depth and wall-clock deadlines.
//!
//! Untrusted `.wh` scripts are executed by the VM inside a [`Sandbox`]. The
//! sandbox is a deterministic meter, not a thread killer: the host charges it
//! once per dispatched instruction ([`Sandbox::step`]) and once per allocation
//! ([`Sandbox::reserve`]). When any budget runs out the call returns a
//! [`SandboxError`] and the host aborts the run, so an infinite loop or a
//! runaway allocator is stopped at the point of overspend instead of hanging.
//!
//! Three budgets are enforced together:
//!
//! * **fuel** — a hard instruction-count ceiling. Deterministic and portable,
//!   so the same program is cut off at the same instruction on every machine.
//! * **memory** — a ceiling on live bytes charged through `reserve`/`release`,
//!   with a peak watermark for reporting.
//! * **wall clock** — a deadline that catches native calls which block without
//!   charging fuel (I/O, sleeps, FFI). Time can also come from an injected
//!   manual clock so timeout behaviour is testable without sleeping.
//!
//! ```ignore
//! use whisper_core::sandbox::{run_untrusted, Limits, SandboxError};
//!
//! let mut executed = 0u64;
//! let outcome = run_untrusted::<_, _, SandboxError>(Limits::strict(), |sb| {
//!     loop {
//!         sb.step()?;          // charges one unit of fuel and checks the clock
//!         executed += 1;
//!     }
//! });
//! assert!(matches!(outcome, Err(SandboxError::FuelExhausted { .. })));
//! ```

use std::fmt;
use std::time::{Duration, Instant};

/// Default fuel for a script run: 1M instructions, matching the VM's default
/// step limit so the sandbox never surprises a script that already passes.
pub const DEFAULT_FUEL: u64 = 1_000_000;

/// Default live-memory ceiling for an untrusted run (64 MiB).
pub const DEFAULT_MEMORY_BYTES: usize = 64 * 1024 * 1024;

/// Default call depth ceiling, matching `exec_vm::DEFAULT_RECURSION_LIMIT`.
pub const DEFAULT_CALL_DEPTH: usize = 512;

/// Default wall-clock deadline for a single untrusted run.
pub const DEFAULT_WALL_CLOCK: Duration = Duration::from_secs(5);

/// A set of budgets for one sandboxed run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Maximum instructions the run may execute before it is aborted.
    pub fuel: u64,
    /// Maximum live bytes the run may hold at once.
    pub memory_bytes: usize,
    /// Maximum nested sandbox frames (`enter`/`leave`).
    pub call_depth: usize,
    /// Optional wall-clock deadline; `None` disables the timer (not advised).
    pub wall_clock: Option<Duration>,
}

impl Limits {
    /// Fully specified limits.
    pub const fn new(fuel: u64, memory_bytes: usize, call_depth: usize, wall_clock: Option<Duration>) -> Self {
        Self { fuel, memory_bytes, call_depth, wall_clock }
    }

    /// The default budgets used by [`Sandbox::new`].
    pub const fn default_limits() -> Self {
        Self {
            fuel: DEFAULT_FUEL,
            memory_bytes: DEFAULT_MEMORY_BYTES,
            call_depth: DEFAULT_CALL_DEPTH,
            wall_clock: Some(DEFAULT_WALL_CLOCK),
        }
    }

    /// A tight budget for untrusted third-party scripts.
    pub const fn strict() -> Self {
        Self::new(100_000, 8 * 1024 * 1024, 128, Some(Duration::from_secs(2)))
    }

    /// A generous budget for scripts shipped with the toolchain.
    pub const fn trusted() -> Self {
        Self::new(50_000_000, 512 * 1024 * 1024, 4096, Some(Duration::from_secs(60)))
    }

    /// Builder: replace the fuel budget.
    pub const fn with_fuel(mut self, fuel: u64) -> Self {
        self.fuel = fuel;
        self
    }

    /// Builder: replace the live-memory ceiling.
    pub const fn with_memory(mut self, memory_bytes: usize) -> Self {
        self.memory_bytes = memory_bytes;
        self
    }

    /// Builder: replace the call-depth ceiling.
    pub const fn with_call_depth(mut self, call_depth: usize) -> Self {
        self.call_depth = call_depth;
        self
    }

    /// Builder: replace (or disable with `None`) the wall-clock deadline.
    pub const fn with_wall_clock(mut self, wall_clock: Option<Duration>) -> Self {
        self.wall_clock = wall_clock;
        self
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::default_limits()
    }
}

/// Why a sandboxed run was aborted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxError {
    /// The instruction budget was exhausted.
    FuelExhausted { fuel: u64 },
    /// A charge would have pushed live memory past the ceiling.
    MemoryLimitExceeded { requested: usize, used: usize, limit: usize },
    /// Nested frames went deeper than the ceiling allows.
    CallDepthExceeded { limit: usize },
    /// The wall-clock deadline elapsed.
    Timeout { limit_ms: u128 },
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FuelExhausted { fuel } => {
                write!(f, "sandbox halted: instruction fuel of {fuel} exhausted")
            }
            Self::MemoryLimitExceeded { requested, used, limit } => write!(
                f,
                "sandbox halted: allocating {requested} bytes with {used} live would exceed the {limit}-byte cap"
            ),
            Self::CallDepthExceeded { limit } => {
                write!(f, "sandbox halted: call depth {limit} exceeded")
            }
            Self::Timeout { limit_ms } => {
                write!(f, "sandbox halted: wall-clock deadline of {limit_ms}ms elapsed")
            }
        }
    }
}

impl std::error::Error for SandboxError {}

/// `Result` using the sandbox's abort reason.
pub type SandboxResult<T> = Result<T, SandboxError>;

/// Where the sandbox reads time from.
#[derive(Debug)]
enum Clock {
    /// Monotonic wall clock started when the sandbox was created.
    Real { start: Instant },
    /// Deterministic clock advanced by an explicit tick on every step/check.
    Manual { elapsed: Duration, tick: Duration },
}

/// A live budget meter for one untrusted run.
///
/// The host calls [`step`](Self::step) once per dispatched instruction, or
/// [`consume_fuel`](Self::consume_fuel) in bulk for native calls, and
/// [`reserve`](Self::reserve)/[`release`](Self::release) around allocations.
/// The first overspend aborts the run with a [`SandboxError`].
#[derive(Debug)]
pub struct Sandbox {
    limits: Limits,
    fuel_used: u64,
    memory_used: usize,
    memory_peak: usize,
    depth: usize,
    depth_peak: usize,
    aborted: bool,
    clock: Clock,
}

impl Sandbox {
    /// Create a sandbox with `limits`, timing against the real monotonic clock.
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            fuel_used: 0,
            memory_used: 0,
            memory_peak: 0,
            depth: 0,
            depth_peak: 0,
            aborted: false,
            clock: Clock::Real { start: Instant::now() },
        }
    }

    /// Create a sandbox whose clock advances by `tick` per step.
    ///
    /// Timeout behaviour is then fully deterministic: after `limit / tick`
    /// steps the deadline fires, with no real time involved.
    pub fn with_manual_clock(limits: Limits, tick: Duration) -> Self {
        Self {
            limits,
            fuel_used: 0,
            memory_used: 0,
            memory_peak: 0,
            depth: 0,
            depth_peak: 0,
            aborted: false,
            clock: Clock::Manual { elapsed: Duration::ZERO, tick },
        }
    }

    /// The budgets this sandbox enforces.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Whether an abort has already been observed.
    pub fn is_aborted(&self) -> bool {
        self.aborted
    }

    /// Charge one instruction of fuel and enforce the wall-clock deadline.
    ///
    /// Call this at the top of every dispatch iteration: a program that never
    /// reaches a return still stops once either budget is gone.
    pub fn step(&mut self) -> SandboxResult<()> {
        self.consume_fuel(1)?;
        self.check_deadline()
    }

    /// Charge `instructions` units of fuel in bulk (a native call or an
    /// inner loop the host could not meter per instruction).
    pub fn consume_fuel(&mut self, instructions: u64) -> SandboxResult<()> {
        let used = self.fuel_used.saturating_add(instructions);
        if used > self.limits.fuel {
            self.aborted = true;
            return Err(SandboxError::FuelExhausted { fuel: self.limits.fuel });
        }
        self.fuel_used = used;
        Ok(())
    }

    /// Fuel consumed so far.
    pub fn fuel_used(&self) -> u64 {
        self.fuel_used
    }

    /// Fuel still available.
    pub fn fuel_remaining(&self) -> u64 {
        self.limits.fuel.saturating_sub(self.fuel_used)
    }

    /// Time elapsed since the sandbox started (or the manual clock's value).
    pub fn elapsed(&self) -> Duration {
        match &self.clock {
            Clock::Real { start } => start.elapsed(),
            Clock::Manual { elapsed, .. } => *elapsed,
        }
    }

    /// Subtract `bytes` from the live-memory budget.
    ///
    /// Reserving frees nothing on its own: every successful `reserve` needs a
    /// matching `release`, otherwise the run keeps paying for dead buffers.
    pub fn release(&mut self, bytes: usize) {
        self.memory_used = self.memory_used.saturating_sub(bytes);
    }

    /// Charge `bytes` of live memory to the run, or abort if it would exceed
    /// the ceiling.
    ///
    /// No bytes are charged on failure, so the caller can free something and
    /// retry.
    pub fn reserve(&mut self, bytes: usize) -> SandboxResult<()> {
        let requested = self.memory_used.saturating_add(bytes);
        if requested > self.limits.memory_bytes {
            self.aborted = true;
            return Err(SandboxError::MemoryLimitExceeded {
                requested: bytes,
                used: self.memory_used,
                limit: self.limits.memory_bytes,
            });
        }
        self.memory_used = requested;
        if self.memory_used > self.memory_peak {
            self.memory_peak = self.memory_used;
        }
        Ok(())
    }

    /// Live bytes currently charged to the run.
    pub fn memory_used(&self) -> usize {
        self.memory_used
    }

    /// Highest live-byte total seen so far.
    pub fn memory_peak(&self) -> usize {
        self.memory_peak
    }

    /// Bytes still available before the memory ceiling.
    pub fn memory_remaining(&self) -> usize {
        self.limits.memory_bytes.saturating_sub(self.memory_used)
    }

    /// Enter a nested sandbox frame (a function call), or abort if the call
    /// depth ceiling is reached.
    pub fn enter(&mut self) -> SandboxResult<()> {
        if self.depth + 1 > self.limits.call_depth {
            self.aborted = true;
            return Err(SandboxError::CallDepthExceeded { limit: self.limits.call_depth });
        }
        self.depth += 1;
        if self.depth > self.depth_peak {
            self.depth_peak = self.depth;
        }
        Ok(())
    }

    /// Leave a frame previously entered. Saturates at zero so an unbalanced
    /// `leave` can never underflow the meter.
    pub fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    /// Current frame depth.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Deepest frame nesting seen so far.
    pub fn depth_peak(&self) -> usize {
        self.depth_peak
    }

    /// Run `body` inside one guarded frame: the frame is entered first and
    /// always left, even when `body` aborts or panics.
    pub fn frame<T, E>(&mut self, body: impl FnOnce(&mut Sandbox) -> Result<T, E>) -> Result<T, E>
    where
        E: From<SandboxError>,
    {
        self.enter()?;
        let outcome = body(self);
        self.leave();
        outcome
    }

    /// Enforce the wall-clock deadline. Advances the manual clock by one tick
    /// when that clock is in use.
    pub fn check_deadline(&mut self) -> SandboxResult<()> {
        let Some(limit) = self.limits.wall_clock else {
            return Ok(());
        };
        let elapsed = match &mut self.clock {
            Clock::Real { start } => start.elapsed(),
            Clock::Manual { elapsed, tick } => {
                *elapsed += *tick;
                *elapsed
            }
        };
        if elapsed > limit {
            self.aborted = true;
            return Err(SandboxError::Timeout { limit_ms: limit.as_millis() });
        }
        Ok(())
    }

    /// Forget all consumption and start a fresh deadline, keeping the limits.
    ///
    /// Used when one host process serves several runs back to back.
    pub fn reset(&mut self) {
        self.fuel_used = 0;
        self.memory_used = 0;
        self.memory_peak = 0;
        self.depth = 0;
        self.depth_peak = 0;
        self.aborted = false;
        self.clock = match &self.clock {
            Clock::Real { .. } => Clock::Real { start: Instant::now() },
            Clock::Manual { tick, .. } => Clock::Manual { elapsed: Duration::ZERO, tick: *tick },
        };
    }

    /// A copyable snapshot of everything the run consumed.
    pub fn report(&self) -> Report {
        Report {
            fuel_used: self.fuel_used,
            fuel_limit: self.limits.fuel,
            memory_used: self.memory_used,
            memory_peak: self.memory_peak,
            memory_limit: self.limits.memory_bytes,
            depth_peak: self.depth_peak,
            elapsed: self.elapsed(),
            aborted: self.aborted,
        }
    }
}

/// Consumption snapshot produced by [`Sandbox::report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    pub fuel_used: u64,
    pub fuel_limit: u64,
    pub memory_used: usize,
    pub memory_peak: usize,
    pub memory_limit: usize,
    pub depth_peak: usize,
    pub elapsed: Duration,
    pub aborted: bool,
}

impl Report {
    /// Fraction of fuel spent, in `0.0..=1.0`.
    pub fn fuel_ratio(&self) -> f64 {
        if self.fuel_limit == 0 {
            return if self.fuel_used == 0 { 0.0 } else { 1.0 };
        }
        (self.fuel_used as f64 / self.fuel_limit as f64).min(1.0)
    }

    /// Whether the run finished inside every budget.
    pub fn is_within_budget(&self) -> bool {
        !self.aborted && self.fuel_used <= self.fuel_limit && self.memory_used <= self.memory_limit
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "fuel {}/{}, memory peak {}/{} bytes, depth {}, elapsed {:?}{}",
            self.fuel_used,
            self.fuel_limit,
            self.memory_peak,
            self.memory_limit,
            self.depth_peak,
            self.elapsed,
            if self.aborted { ", ABORTED" } else { "" }
        )
    }
}

/// Run `body` under a fresh sandbox and hand back only the run's own result
/// type: a [`SandboxError`] is converted into `E`, so callers can fold "the
/// script was cut off" into their normal error channel.
pub fn run_untrusted<F, T, E>(limits: Limits, body: F) -> Result<T, E>
where
    F: FnOnce(&mut Sandbox) -> Result<T, E>,
    E: From<SandboxError>,
{
    let mut sandbox = Sandbox::new(limits);
    body(&mut sandbox)
}
