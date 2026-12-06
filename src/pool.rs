//! A tiny persistent thread pool built for batch-1 inference: every call runs one closure on all
//! threads (the caller is thread 0) and returns when all are done. Workers spin briefly between
//! calls (an op is ~10-100 us), then yield, then park, so an idle engine costs no CPU.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Job = *const (dyn Fn(usize, usize) + Sync);

struct Shared {
    job: std::cell::UnsafeCell<Option<Job>>,
    epoch: AtomicUsize,
    done: AtomicUsize,
    sleeping: AtomicUsize,
    quit: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
    n: usize,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    slots: Vec<Slot>,
}

/// Per-thread work cursor for `run_rows`: each thread walks its own contiguous share (so on
/// balanced cores it always touches the same weight rows), then steals what is left elsewhere.
#[repr(align(128))]
struct Slot {
    cur: AtomicUsize,
    end: AtomicUsize,
}

const SPIN: u32 = 1 << 14;
const YIELD: u32 = 1 << 12;

/// Pins the calling thread to the `i`-th CPU this process may run on (Linux; no-op elsewhere).
/// The allowed set is read once, before any pinning: a pinned thread's own mask (which threads it
/// spawns inherit) is a single CPU, so reading it per thread would put every thread on one core.
fn pin(i: Option<usize>) {
    #[cfg(target_os = "linux")]
    if let Some(i) = i {
        static CPUS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
        let cpus = CPUS.get_or_init(|| unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 { return Vec::new(); }
            (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
        });
        if cpus.is_empty() { return; }
        unsafe {
            let mut one: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpus[i % cpus.len()], &mut one);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &one);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = i;
}

impl Pool {
    pub fn new(n: usize) -> Pool {
        Self::new_at(n, None)
    }

    /// With `first_cpu`, thread t (the caller is thread 0) is pinned to allowed CPU first_cpu + t.
    pub fn new_at(n: usize, first_cpu: Option<usize>) -> Pool {
        let n = n.max(1);
        pin(first_cpu);
        let shared = Arc::new(Shared {
            job: std::cell::UnsafeCell::new(None),
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            n,
        });
        let handles = (1..n)
            .map(|tid| {
                let s = shared.clone();
                std::thread::Builder::new()
                    .name(format!("tte-{tid}"))
                    .spawn(move || { pin(first_cpu.map(|c| c + tid)); worker(s, tid) })
                    .expect("spawn worker")
            })
            .collect();
        let slots = (0..n).map(|_| Slot { cur: AtomicUsize::new(0), end: AtomicUsize::new(0) }).collect();
        Pool { shared, handles, slots }
    }

    pub fn threads(&self) -> usize {
        self.shared.n
    }

    /// Runs `f(rows)` over `0..n` in chunks of `chunk` (a multiple of the kernel's row block),
    /// owner-first with stealing.
    pub fn run_rows<F: Fn(std::ops::Range<usize>) + Sync>(&self, n: usize, chunk: usize, f: F) {
        let parts = self.shared.n;
        let chunk = chunk.max(1);
        let units = n.div_ceil(chunk);
        for t in 0..parts {
            let a = (units * t / parts * chunk).min(n);
            let b = (units * (t + 1) / parts * chunk).min(n);
            self.slots[t].cur.store(a, Relaxed);
            self.slots[t].end.store(b, Relaxed);
        }
        let slots = &self.slots;
        self.run(|tid, parts| {
            for k in 0..parts {
                let s = &slots[(tid + k) % parts];
                let end = s.end.load(Relaxed);
                loop {
                    let a = s.cur.fetch_add(chunk, Relaxed);
                    if a >= end { break; }
                    f(a..(a + chunk).min(end));
                }
            }
        });
    }

    /// Runs `f(tid, n)` on every thread and waits for all of them.
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        let s = &*self.shared;
        if s.n == 1 {
            f(0, 1);
            return;
        }
        let job: &(dyn Fn(usize, usize) + Sync) = &f;
        // Safety: the job pointer is only used until every worker has reported done below.
        let job: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize, usize) + Sync), Job>(job) };
        unsafe { *s.job.get() = Some(job) };
        s.done.store(0, SeqCst);
        s.epoch.fetch_add(1, SeqCst);
        if s.sleeping.load(SeqCst) > 0 {
            let _g = s.lock.lock().unwrap();
            s.cv.notify_all();
        }
        f(0, s.n);
        let mut spins = 0u32;
        while s.done.load(Acquire) != s.n - 1 {
            if spins < SPIN { std::hint::spin_loop(); spins += 1; } else { std::thread::yield_now(); }
        }
    }
}

fn worker(s: Arc<Shared>, tid: usize) {
    let mut seen = 0usize;
    loop {
        let mut spins = 0u32;
        loop {
            let e = s.epoch.load(Acquire);
            if e != seen { seen = e; break; }
            if s.quit.load(Relaxed) { return; }
            if spins < SPIN {
                std::hint::spin_loop();
            } else if spins < SPIN + YIELD {
                std::thread::yield_now();
            } else {
                let mut g = s.lock.lock().unwrap();
                s.sleeping.fetch_add(1, SeqCst);
                while s.epoch.load(SeqCst) == seen && !s.quit.load(SeqCst) {
                    g = s.cv.wait(g).unwrap();
                }
                s.sleeping.fetch_sub(1, SeqCst);
                drop(g);
                spins = 0;
                continue;
            }
            spins += 1;
        }
        let job = unsafe { (*s.job.get()).unwrap() };
        unsafe { (*job)(tid, s.n) };
        s.done.fetch_add(1, Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, SeqCst);
        {
            let _g = self.shared.lock.lock().unwrap();
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Even split of `0..n` into `parts`, rounded to multiples of `align`.
pub fn split(n: usize, tid: usize, parts: usize, align: usize) -> std::ops::Range<usize> {
    let units = n.div_ceil(align);
    let a = units * tid / parts * align;
    let b = units * (tid + 1) / parts * align;
    a.min(n)..b.min(n)
}

/// A raw pointer that may be shared across pool threads; each thread writes a disjoint range.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    pub fn new(s: &mut [T]) -> Self { SyncPtr(s.as_mut_ptr()) }
    #[inline(always)]
    pub fn ptr(&self) -> *mut T { self.0 }
    /// Safety: callers must only touch disjoint ranges from different threads.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, r: std::ops::Range<usize>) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(r.start), r.end - r.start)
    }
}
