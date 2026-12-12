//! ATLAS-051: reference-counted GGUF lifetime stress test.
//!
//! Opens, reads and closes real GGUF files 200 times in a loop and 200 times
//! across threads, and proves three things with measurements, not assertions
//! of intent:
//!
//! * **zero leaks** - the process handle count (Windows `GetProcessHandleCount`,
//!   Linux `/proc/self/fd`) does not grow across 200 open/close cycles, and the
//!   mapping `Arc` count returns to exactly 1 after every cycle;
//! * **zero use-after-free** - views handed to other threads stay readable and
//!   byte-identical after the `GgufReader` that produced them has been dropped;
//!   the mapping is released only when the last view goes away;
//! * **file handle cleanly released** - after the last handle is dropped the
//!   file can be deleted (Windows refuses to delete a still-mapped file, so a
//!   leaked mapping or handle fails these tests), while it *cannot* be deleted
//!   on Windows as long as one view is alive.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard};
use std::thread;

use atlas_core::gguf::reader::GgufReader;

const ITERATIONS: usize = 200;
const THREADS: usize = 8;
const PER_THREAD: usize = ITERATIONS / THREADS; // 8 * 25 = 200

/// Handle-count measurements are process wide, so every test in this file
/// runs under one lock; otherwise a parallel test's open files would show up
/// as a "leak".
static SERIAL: Mutex<()> = Mutex::new(());
static TEMP_ID: AtomicUsize = AtomicUsize::new(0);

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("fixtures")
        .join("golden_llama_tiny")
        .join("model_f32.gguf")
}

/// FNV-1a over bytes: cheap, deterministic fingerprint of a tensor payload.
fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// (name, fnv) for every tensor, in file order.
fn fingerprint(reader: &GgufReader) -> Vec<(String, u64)> {
    reader
        .tensor_names()
        .map(|n| (n.to_string(), fnv(reader.tensor_bytes(n).unwrap())))
        .collect()
}

/// Private copy of the fixture that the test may delete.
struct TempCopy(PathBuf);

impl TempCopy {
    fn new() -> Self {
        let id = TEMP_ID.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!("atlas051_{}_{}.gguf", std::process::id(), id));
        fs::copy(fixture(), &p).expect("copy fixture");
        TempCopy(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempCopy {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Open `path` with share mode 0 (no sharing at all). On Windows this fails
/// with a sharing violation while ANY other handle to the file - including the
/// one a live mapping keeps - is open, so success proves everything was
/// released. (Plain `remove_file` is not evidence: on current Windows it can
/// unlink a file that is still mapped.) Elsewhere there is no such mode and
/// this simply opens the file.
fn open_exclusive(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        fs::OpenOptions::new().read(true).share_mode(0).open(path)
    }
    #[cfg(not(windows))]
    {
        fs::File::open(path)
    }
}

#[cfg(windows)]
mod os {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessHandleCount(process: isize, count: *mut u32) -> i32;
    }

    pub fn open_handles() -> usize {
        let mut count: u32 = 0;
        let ok = unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut count) };
        assert_ne!(ok, 0, "GetProcessHandleCount failed");
        count as usize
    }
}

#[cfg(not(windows))]
mod os {
    pub fn open_handles() -> usize {
        std::fs::read_dir("/proc/self/fd").map(|d| d.count()).unwrap_or(0)
    }
}

#[test]
fn open_read_close_200_times_is_stable_and_leak_free() {
    let _guard = serial();
    let baseline = fingerprint(&GgufReader::open(fixture()).unwrap());
    assert_eq!(baseline.len(), 21);

    let handles_before = os::open_handles();
    for i in 0..ITERATIONS {
        let reader = GgufReader::open(fixture()).unwrap();
        assert_eq!(reader.mapping_ref_count(), 1, "iteration {i}: fresh reader must own the only handle");
        assert_eq!(fingerprint(&reader), baseline, "iteration {i}: bytes changed between opens");
        {
            let view = reader.view("model.embed_tokens.weight").unwrap();
            assert_eq!(reader.mapping_ref_count(), 2);
            assert_eq!(view.as_f32_slice().unwrap().len(), 256 * 64);
        }
        assert_eq!(reader.mapping_ref_count(), 1, "iteration {i}: view leaked a mapping reference");
    }
    let handles_after = os::open_handles();
    assert!(
        handles_after <= handles_before + 2,
        "handle leak: {handles_before} before, {handles_after} after {ITERATIONS} cycles"
    );
}

#[test]
fn file_is_deletable_after_every_close_so_the_handle_is_released() {
    let _guard = serial();
    for i in 0..ITERATIONS {
        let copy = TempCopy::new();
        {
            let reader = GgufReader::open(copy.path()).unwrap();
            let sum: u64 = fingerprint(&reader).iter().map(|(_, h)| *h).fold(0, u64::wrapping_add);
            assert_ne!(sum, 0);
        } // reader and its mapping dropped here
        drop(open_exclusive(copy.path()).unwrap_or_else(|e| panic!("iteration {i}: file handle still held after close: {e}")));
        fs::remove_file(copy.path())
            .unwrap_or_else(|e| panic!("iteration {i}: file still locked after close: {e}"));
        assert!(!copy.path().exists());
    }
}

#[test]
fn live_view_pins_the_mapping_until_the_last_clone_drops() {
    let _guard = serial();
    let copy = TempCopy::new();
    let reader = GgufReader::open(copy.path()).unwrap();
    let expected = fnv(reader.tensor_bytes("model.norm.weight").unwrap());
    let view = reader.view("model.norm.weight").unwrap();
    let clone = view.clone();
    drop(reader);
    assert_eq!(view.mapping_ref_count(), 2, "view + clone remain");

    // Use-after-free probe: the reader is gone, the bytes must still be intact.
    assert_eq!(fnv(view.bytes()), expected);
    #[cfg(windows)]
    assert!(
        open_exclusive(copy.path()).is_err(),
        "a live view must keep the file handle open (exclusive open should hit a sharing violation)"
    );

    drop(view);
    assert_eq!(clone.mapping_ref_count(), 1);
    assert_eq!(fnv(clone.bytes()), expected);
    #[cfg(windows)]
    assert!(open_exclusive(copy.path()).is_err(), "the surviving clone still pins the file");
    drop(clone);
    drop(open_exclusive(copy.path()).expect("last handle dropped: file must open exclusively"));
    fs::remove_file(copy.path()).expect("last handle dropped: file must be deletable");
}

#[test]
fn threads_open_read_close_200_times_with_identical_bytes() {
    let _guard = serial();
    let baseline = Arc::new(fingerprint(&GgufReader::open(fixture()).unwrap()));
    let handles_before = os::open_handles();
    let barrier = Arc::new(Barrier::new(THREADS));
    let workers: Vec<_> = (0..THREADS)
        .map(|t| {
            let baseline = Arc::clone(&baseline);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait(); // start together to maximise overlap
                for i in 0..PER_THREAD {
                    let reader = GgufReader::open(fixture()).unwrap();
                    assert_eq!(fingerprint(&reader), *baseline, "thread {t} iteration {i}");
                    assert_eq!(reader.mapping_ref_count(), 1);
                }
            })
        })
        .collect();
    for w in workers {
        w.join().expect("worker panicked");
    }
    assert_eq!(THREADS * PER_THREAD, ITERATIONS);
    let handles_after = os::open_handles();
    assert!(
        handles_after <= handles_before + 2,
        "handle leak across threads: {handles_before} -> {handles_after}"
    );
}

#[test]
fn one_shared_reader_serves_many_threads_concurrently() {
    let _guard = serial();
    let reader = Arc::new(GgufReader::open(fixture()).unwrap());
    let baseline = Arc::new(fingerprint(&reader));
    let workers: Vec<_> = (0..THREADS)
        .map(|t| {
            let reader = Arc::clone(&reader);
            let baseline = Arc::clone(&baseline);
            thread::spawn(move || {
                for i in 0..PER_THREAD {
                    assert_eq!(fingerprint(&reader), *baseline, "shared reader, thread {t} pass {i}");
                    let v = reader.view("model.embed_tokens.weight").unwrap();
                    assert_eq!(v.nbytes(), 256 * 64 * 4);
                }
            })
        })
        .collect();
    for w in workers {
        w.join().unwrap();
    }
    assert_eq!(Arc::strong_count(&reader), 1, "worker threads leaked reader clones");
    assert_eq!(reader.mapping_ref_count(), 1, "worker threads leaked mapping references");
}

#[test]
fn views_sent_to_threads_survive_the_reader_being_dropped() {
    let _guard = serial();
    let copy = TempCopy::new();
    let handles_before = os::open_handles();
    let expected: Vec<(String, u64)>;
    let views;
    {
        let reader = GgufReader::open(copy.path()).unwrap();
        expected = fingerprint(&reader);
        views = reader
            .tensor_names()
            .map(|n| reader.view(n).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(reader.mapping_ref_count(), 1 + views.len());
    } // reader dropped while every view is still alive

    let expected = Arc::new(expected);
    let barrier = Arc::new(Barrier::new(views.len()));
    let workers: Vec<_> = views
        .into_iter()
        .enumerate()
        .map(|(idx, view)| {
            let expected = Arc::clone(&expected);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                for _ in 0..ITERATIONS {
                    // Read every byte repeatedly: an unmapped region would fault here.
                    assert_eq!(view.name(), expected[idx].0);
                    assert_eq!(fnv(view.bytes()), expected[idx].1, "{} corrupted", view.name());
                }
                // The last thread to finish drops the last handle.
            })
        })
        .collect();
    for w in workers {
        w.join().expect("view thread panicked");
    }
    // Every view is gone: nothing may still hold the file.
    drop(open_exclusive(copy.path()).expect("all views dropped: file must open exclusively"));
    fs::remove_file(copy.path()).expect("all views dropped: file must be deletable");
    let handles_after = os::open_handles();
    assert!(handles_after <= handles_before + 2, "handles {handles_before} -> {handles_after}");
}

#[test]
fn failed_opens_do_not_leak_handles() {
    let _guard = serial();
    let dir = std::env::temp_dir();
    let bad = dir.join(format!("atlas051_bad_{}.gguf", std::process::id()));
    fs::write(&bad, b"GGUFxxxx-not-a-real-model").unwrap();
    let missing = dir.join("atlas051_missing_file.gguf");
    let handles_before = os::open_handles();
    for _ in 0..ITERATIONS {
        assert!(GgufReader::open(&bad).is_err());
        assert!(GgufReader::open(&missing).is_err());
    }
    let handles_after = os::open_handles();
    assert!(handles_after <= handles_before + 2, "error paths leaked: {handles_before} -> {handles_after}");
    drop(open_exclusive(&bad).expect("failed parse must not keep the file open"));
    fs::remove_file(&bad).expect("bad file must not stay locked after failed parses");
}
