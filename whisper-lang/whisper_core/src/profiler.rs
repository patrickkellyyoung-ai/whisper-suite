//! WHISP-293: Rust `whisper_core` profiler & opcode hotspot counters.

use std::collections::HashMap;
use std::time::Duration;

#[derive(Debug, Default)]
pub struct VmProfiler {
    pub opcode_counts: HashMap<String, u64>,
    pub fn_calls: HashMap<String, u64>,
    pub fn_time_ns: HashMap<String, u128>,
}

impl VmProfiler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_opcode(&mut self, op: &str) {
        *self.opcode_counts.entry(op.to_string()).or_insert(0) += 1;
    }

    pub fn record_function(&mut self, name: &str, elapsed: Duration) {
        *self.fn_calls.entry(name.to_string()).or_insert(0) += 1;
        *self.fn_time_ns.entry(name.to_string()).or_insert(0) += elapsed.as_nanos();
    }

    pub fn top_opcodes(&self, n: usize) -> Vec<(String, u64)> {
        let mut items: Vec<(String, u64)> =
            self.opcode_counts.iter().map(|(k, v)| (k.clone(), *v)).collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(n);
        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiler_tracks_opcodes_and_functions() {
        let mut prof = VmProfiler::new();
        prof.record_opcode("ADD");
        prof.record_opcode("ADD");
        prof.record_opcode("LOAD_CONST");
        prof.record_function("fib", Duration::from_micros(120));
        prof.record_function("fib", Duration::from_micros(80));

        assert_eq!(prof.top_opcodes(1), vec![("ADD".to_string(), 2)]);
        assert_eq!(prof.fn_calls.get("fib"), Some(&2));
        assert_eq!(prof.fn_time_ns.get("fib"), Some(&200_000));
    }
}
