//! WHISP-289 acceptance tests: fuel, memory, depth and timeout sandbox limits.
//!
//! Every test drives the real meter; the "runaway" cases below are genuine
//! infinite loops that only stop because the sandbox aborts them.

use std::time::{Duration, Instant};

use whisper_core::sandbox::{
    run_untrusted, Limits, Sandbox, SandboxError, SandboxResult, DEFAULT_FUEL, DEFAULT_MEMORY_BYTES,
};

#[test]
fn sandbox_halts_infinite_loop_when_fuel_expires() {
    let fuel = 500u64;
    let mut sb = Sandbox::new(Limits::default_limits().with_fuel(fuel).with_wall_clock(None));

    let mut iterations: u64 = 0;
    // A genuine runaway loop: nothing but the sandbox can stop it.
    let abort = loop {
        if let Err(err) = sb.step() {
            break err;
        }
        iterations += 1;
    };

    assert_eq!(abort, SandboxError::FuelExhausted { fuel });
    assert_eq!(iterations, fuel, "loop must stop exactly when the fuel is spent");
    assert_eq!(sb.fuel_used(), fuel);
    assert_eq!(sb.fuel_remaining(), 0);
    assert!(sb.is_aborted());
    assert!(abort.to_string().contains("fuel of 500 exhausted"), "{abort}");
}

#[test]
fn sandbox_default_fuel_matches_the_vm_step_limit() {
    assert_eq!(Limits::default_limits().fuel, DEFAULT_FUEL);
    assert_eq!(Limits::default_limits().memory_bytes, DEFAULT_MEMORY_BYTES);
    assert_eq!(DEFAULT_FUEL, whisper_core::exec_vm::DEFAULT_STEP_LIMIT);
    assert!(Limits::strict().fuel < Limits::trusted().fuel);
}

#[test]
fn sandbox_fuel_is_charged_in_bulk_and_never_overspends() {
    let mut sb = Sandbox::new(Limits::default_limits().with_fuel(1_000).with_wall_clock(None));

    sb.consume_fuel(400).expect("400 of 1000 is affordable");
    assert_eq!(sb.fuel_used(), 400);
    assert_eq!(sb.fuel_remaining(), 600);

    // A native call that would cross the ceiling is refused, uncharged.
    let err = sb.consume_fuel(601).unwrap_err();
    assert_eq!(err, SandboxError::FuelExhausted { fuel: 1_000 });
    assert_eq!(sb.fuel_used(), 400, "a failed charge must not be recorded");

    // Saturation: a huge charge aborts instead of wrapping the counter.
    let mut fresh = Sandbox::new(Limits::default_limits().with_fuel(10).with_wall_clock(None));
    assert_eq!(
        fresh.consume_fuel(u64::MAX).unwrap_err(),
        SandboxError::FuelExhausted { fuel: 10 }
    );
    assert_eq!(fresh.fuel_used(), 0);

    // Exactly reaching the ceiling is legal; the next unit is not.
    sb.consume_fuel(600).expect("600 completes the budget");
    assert_eq!(sb.fuel_remaining(), 0);
    assert_eq!(sb.step().unwrap_err(), SandboxError::FuelExhausted { fuel: 1_000 });
}

#[test]
fn sandbox_memory_cap_refuses_oversized_allocation() {
    let cap = 4 * 1024;
    let mut sb = Sandbox::new(Limits::default_limits().with_memory(cap).with_wall_clock(None));
    let mut held: Vec<Vec<u8>> = Vec::new();

    for _ in 0..4 {
        sb.reserve(1024).expect("1024-byte chunk fits under the 4 KiB cap");
        held.push(vec![0xAB; 1024]);
    }
    assert_eq!(sb.memory_used(), cap);
    assert_eq!(held.iter().map(Vec::len).sum::<usize>(), cap);

    let err = sb.reserve(1).unwrap_err();
    assert_eq!(
        err,
        SandboxError::MemoryLimitExceeded { requested: 1, used: cap, limit: cap }
    );
    assert_eq!(sb.memory_used(), cap, "a refused charge must not be recorded");
    assert!(sb.is_aborted());
    assert!(err.to_string().contains("4096-byte cap"), "{err}");
    drop(held);
}

#[test]
fn sandbox_memory_release_lets_a_loop_reuse_its_budget() {
    let cap = 2 * 1024;
    let mut sb = Sandbox::new(Limits::default_limits().with_memory(cap).with_wall_clock(None));

    // 50 allocate/free cycles of a 1 KiB buffer inside a 2 KiB budget: only
    // possible if released bytes really go back to the pool.
    for _ in 0..50 {
        sb.reserve(1024).expect("released memory is reusable");
        sb.release(1024);
    }
    assert_eq!(sb.memory_used(), 0);
    assert_eq!(sb.memory_peak(), 1024, "peak keeps the high-water mark");
    assert_eq!(sb.memory_remaining(), cap);

    // Over-releasing saturates instead of underflowing.
    sb.release(usize::MAX);
    assert_eq!(sb.memory_used(), 0);
}

#[test]
fn sandbox_timeout_halts_runaway_loop_on_manual_clock() {
    let limit = Duration::from_millis(50);
    let mut sb = Sandbox::with_manual_clock(
        Limits::default_limits()
            .with_fuel(u64::MAX)
            .with_wall_clock(Some(limit)),
        Duration::from_millis(1),
    );

    let mut ticks: u64 = 0;
    let abort = loop {
        if let Err(err) = sb.step() {
            break err;
        }
        ticks += 1;
    };

    assert_eq!(abort, SandboxError::Timeout { limit_ms: 50 });
    assert_eq!(ticks, 50, "one tick per millisecond is charged per step");
    assert_eq!(sb.elapsed(), Duration::from_millis(51));
    assert!(sb.is_aborted());
}

#[test]
fn sandbox_timeout_halts_spin_loop_on_real_clock() {
    let limit = Duration::from_millis(20);
    let mut sb = Sandbox::new(
        Limits::default_limits()
            .with_fuel(u64::MAX)
            .with_wall_clock(Some(limit)),
    );

    let started = Instant::now();
    let abort = loop {
        if let Err(err) = sb.step() {
            break err;
        }
    };
    let wall = started.elapsed();

    assert_eq!(abort, SandboxError::Timeout { limit_ms: 20 });
    assert!(wall >= limit, "the loop ran until the deadline: {wall:?}");
    assert!(wall < Duration::from_secs(5), "the deadline must fire promptly: {wall:?}");
    assert!(sb.fuel_used() > 1_000, "real time, real instructions: {}", sb.fuel_used());
}

#[test]
fn sandbox_call_depth_guard_limits_recursion() {
    /// Enter `budget + 1` nested frames and report the deepest depth reached.
    fn descend(sb: &mut Sandbox, budget: u64) -> SandboxResult<u64> {
        sb.enter()?;
        let deepest = if budget == 0 {
            sb.depth() as u64
        } else {
            descend(sb, budget - 1)?
        };
        sb.leave();
        Ok(deepest)
    }

    let depth = 32;
    let mut sb = Sandbox::new(
        Limits::default_limits()
            .with_call_depth(depth)
            .with_wall_clock(None),
    );
    assert_eq!(
        descend(&mut sb, depth as u64 - 1).expect("exactly `depth` frames fit"),
        depth as u64
    );
    assert_eq!(sb.depth(), 0, "every entered frame is left again");
    assert_eq!(sb.depth_peak(), depth);

    let err = descend(&mut sb, depth as u64 + 1).unwrap_err();
    assert_eq!(err, SandboxError::CallDepthExceeded { limit: depth });
    assert!(err.to_string().contains("call depth 32 exceeded"), "{err}");
}

#[test]
fn sandbox_frame_always_balances_depth() {
    let mut sb = Sandbox::new(Limits::default_limits().with_call_depth(2).with_wall_clock(None));

    let ok = sb.frame(|inner| {
        assert_eq!(inner.depth(), 1);
        inner.frame(|innermost| {
            assert_eq!(innermost.depth(), 2);
            Ok::<_, SandboxError>(())
        })
    });
    assert!(ok.is_ok());
    assert_eq!(sb.depth(), 0);

    // The third nested frame is refused, and the failed frame still unwinds.
    let err = sb
        .frame(|inner| inner.frame(|i| i.frame(|_| Ok::<(), SandboxError>(()))))
        .unwrap_err();
    assert_eq!(err, SandboxError::CallDepthExceeded { limit: 2 });
    assert_eq!(sb.depth(), 0);
}

#[test]
fn sandbox_report_snapshots_consumption() {
    let mut sb = Sandbox::with_manual_clock(
        Limits::new(1_000, 4_096, 8, Some(Duration::from_millis(100))),
        Duration::from_millis(5),
    );
    sb.step().unwrap();
    sb.reserve(2_048).unwrap();
    sb.release(1_024);
    sb.step().unwrap();

    let report = sb.report();
    assert_eq!(report.fuel_used, 2);
    assert_eq!(report.fuel_limit, 1_000);
    assert_eq!(report.memory_used, 1_024);
    assert_eq!(report.memory_peak, 2_048);
    assert_eq!(report.memory_limit, 4_096);
    assert_eq!(report.elapsed, Duration::from_millis(10));
    assert!(report.is_within_budget());
    assert!((report.fuel_ratio() - 0.002).abs() < f64::EPSILON);
    assert!(report.to_string().starts_with("fuel 2/1000, memory peak 2048/4096 bytes"));
}

#[test]
fn sandbox_reset_restores_a_fresh_budget() {
    let mut sb = Sandbox::with_manual_clock(
        Limits::default_limits().with_fuel(10).with_wall_clock(Some(Duration::from_millis(3))),
        Duration::from_millis(1),
    );
    for _ in 0..3 {
        sb.step().unwrap();
    }
    sb.reserve(128).unwrap();
    let _ = sb.consume_fuel(100);
    assert!(sb.is_aborted());

    sb.reset();
    assert!(!sb.is_aborted());
    assert_eq!(sb.fuel_used(), 0);
    assert_eq!(sb.memory_used(), 0);
    assert_eq!(sb.memory_peak(), 0);
    assert_eq!(sb.elapsed(), Duration::ZERO);
    assert_eq!(sb.fuel_remaining(), 10);
}

#[test]
fn sandbox_run_untrusted_stops_a_real_infinite_script() {
    let mut executed = 0u64;
    let outcome: Result<(), SandboxError> = run_untrusted(Limits::default_limits().with_fuel(64), |sb| {
        loop {
            sb.step()?;
            executed += 1;
        }
    });

    assert_eq!(outcome.unwrap_err(), SandboxError::FuelExhausted { fuel: 64 });
    assert_eq!(executed, 64);

    // A well-behaved script inside the same helper returns normally.
    let value: Result<u64, SandboxError> = run_untrusted(Limits::default_limits(), |sb| {
        for _ in 0..100 {
            sb.step()?;
        }
        Ok(42)
    });
    assert_eq!(value.unwrap(), 42);
}
