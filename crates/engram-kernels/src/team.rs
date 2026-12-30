//! A fixed group of threads that runs one forward pass together.
//!
//! The forward pass is a long chain of short steps (a 10-token query has 72
//! matrix multiplies of well under a millisecond each). Handing each step to
//! a thread pool as a new task costs a wake-up per step, which measured
//! slower than one thread for a query (`docs/contributors/burn-inference.md`).
//! Instead every thread of the team runs the whole pass, takes its share of
//! each step, and waits for the others at a [`SpinBarrier`] between steps,
//! as OpenMP-style runtimes (and ONNX Runtime's thread pool) do.
//!
//! One pass runs at a time per team: a second caller waits on a mutex.
//! Two passes sharing threads would each wait at a barrier for a thread the
//! other one holds.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// The threads of one model instance.
pub struct Team {
    pool: Option<rayon::ThreadPool>,
    threads: usize,
    lock: Mutex<()>,
}

impl std::fmt::Debug for Team {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Team")
            .field("threads", &self.threads)
            .finish()
    }
}

/// What one team member knows about its place in the team.
pub struct Member<'a> {
    /// This thread's index, `0..threads`.
    pub id: usize,
    pub threads: usize,
    barrier: &'a SpinBarrier,
}

impl Member<'_> {
    /// Waits until every member reached this point.
    #[inline]
    pub fn sync(&self) {
        if self.threads > 1 {
            self.barrier.wait();
        }
    }

    /// This member's share `[start, end)` of `0..n`, contiguous.
    #[inline]
    pub fn share(&self, n: usize) -> (usize, usize) {
        (n * self.id / self.threads, n * (self.id + 1) / self.threads)
    }
}

impl Team {
    /// A team of `threads` threads (1 = run on the caller's thread).
    pub fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let pool = (threads > 1).then(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("engram-kern-{i}"))
                .build()
                .ok()
        });
        let pool = pool.flatten();
        let threads = if pool.is_some() { threads } else { 1 };
        Self {
            pool,
            threads,
            lock: Mutex::new(()),
        }
    }

    /// Shared process-wide team initialized lazily with [`Self::default_threads`].
    pub fn global() -> &'static Self {
        static GLOBAL: std::sync::OnceLock<Team> = std::sync::OnceLock::new();
        GLOBAL.get_or_init(|| Self::new(Self::default_threads()))
    }

    /// The default size: `ENGRAMDB_INFER_THREADS` or `ENGRAMDB_BURN_THREADS`,
    /// else the number of performance CPUs (on Apple Silicon, where mixing
    /// efficiency cores into a spin-barrier team stalls every barrier behind
    /// the slowest E-core) or all available CPUs.
    pub fn default_threads() -> usize {
        std::env::var("ENGRAMDB_INFER_THREADS")
            .or_else(|_| std::env::var("ENGRAMDB_BURN_THREADS"))
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(default_cpu_count)
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `f` once on every member and returns when all are done.
    pub fn run(&self, f: impl Fn(&Member<'_>) + Sync) {
        struct PoisonOnPanic<'a>(&'a SpinBarrier);
        impl Drop for PoisonOnPanic<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.poison();
                }
            }
        }

        let _one_pass = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let barrier = SpinBarrier::new(self.threads);
        match &self.pool {
            None => f(&Member {
                id: 0,
                threads: 1,
                barrier: &barrier,
            }),
            Some(pool) => {
                pool.broadcast(|ctx| {
                    let _guard = PoisonOnPanic(&barrier);
                    f(&Member {
                        id: ctx.index(),
                        threads: self.threads,
                        barrier: &barrier,
                    });
                });
            }
        }
    }
}

/// A reusable barrier that spins, then sleeps.
///
/// Steps between barriers are microseconds long, so a member first spins:
/// sleeping on every step would cost more than the step. A member that
/// still waits after [`SPINS_BEFORE_SLEEP`] sleeps on a condition variable.
/// Yielding instead is not enough: when two members share a CPU (the
/// scheduler often starts a new team that way), `sched_yield` barely lets
/// the other one run, and a 10-token query took 15 to 45 ms instead of
/// 1.5 until the scheduler moved one of them.
pub struct SpinBarrier {
    n: usize,
    arrived: AtomicUsize,
    generation: AtomicUsize,
    sleepers: AtomicUsize,
    poisoned: std::sync::atomic::AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
}

impl SpinBarrier {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            poisoned: std::sync::atomic::AtomicBool::new(false),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    /// Marks the barrier poisoned and wakes every waiting member so a panic in
    /// one worker never deadlocks the rest of the team.
    pub fn poison(&self) {
        self.poisoned.store(true, Ordering::SeqCst);
        self.generation.fetch_add(1, Ordering::SeqCst);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.notify_all();
    }

    #[inline]
    pub fn wait(&self) {
        let gen = self.generation.load(Ordering::Acquire);
        if self.poisoned.load(Ordering::Acquire) {
            panic!("SpinBarrier poisoned by another team member");
        }
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            // Last one in: reset the count before releasing the others, so
            // a member that races ahead to the next barrier counts from 0.
            self.arrived.store(0, Ordering::Relaxed);
            self.generation.store(gen.wrapping_add(1), Ordering::SeqCst);
            // SeqCst on both sides: either a sleeper sees the new
            // generation before it sleeps, or this load sees the sleeper.
            if self.sleepers.load(Ordering::SeqCst) > 0 {
                let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                self.wake.notify_all();
            }
            return;
        }
        for _ in 0..SPINS_BEFORE_SLEEP {
            if self.generation.load(Ordering::Acquire) != gen {
                if self.poisoned.load(Ordering::Acquire) {
                    panic!("SpinBarrier poisoned by another team member");
                }
                return;
            }
            std::hint::spin_loop();
        }
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        // Checked under the lock: the releaser takes it before notifying,
        // so the wake-up cannot fall between this check and the wait.
        while self.generation.load(Ordering::SeqCst) == gen {
            g = self.wake.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        self.sleepers.fetch_sub(1, Ordering::SeqCst);
        if self.poisoned.load(Ordering::Acquire) {
            panic!("SpinBarrier poisoned by another team member");
        }
    }
}

/// Roughly 50 to 500 µs of spinning, depending on the CPU's pause latency.
/// Measured on 4 cores: 500 made a query 3× slower (members slept in
/// ordinary steps); 5,000 kept steady-state speed and a first call of
/// 2 to 3.5 ms, where yielding instead had taken up to 45 ms. Higher spin
/// counts starve a preempted sibling under load on macOS.
const SPINS_BEFORE_SLEEP: u32 = 5_000;

fn default_cpu_count() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Some(pcores) = macos_perf_cores() {
            return pcores;
        }
    }
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

#[cfg(target_os = "macos")]
fn macos_perf_cores() -> Option<usize> {
    use std::ffi::c_void;
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut count: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: `hw.perflevel0.physicalcpu` is a NUL-terminated static C string,
    // and `count` / `len` point to valid writable stack storage.
    let rc = unsafe {
        sysctlbyname(
            c"hw.perflevel0.physicalcpu".as_ptr(),
            (&mut count as *mut u32).cast::<c_void>(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 && count > 0 {
        Some(count as usize)
    } else {
        None
    }
}

/// A buffer the team members write in disjoint parts.
///
/// Each step writes rows (or columns) no other member writes in that step,
/// and reads only data a previous step finished before a barrier. The
/// accessors are `unsafe` because that discipline is the caller's to keep.
pub struct Shared<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: access goes through the unsafe accessors, whose callers keep
// writes disjoint and separated from reads by barriers.
unsafe impl<T: Send> Sync for Shared<T> {}
unsafe impl<T: Send> Send for Shared<T> {}

impl<T> Shared<T> {
    /// Keeps a pointer to `v` with no lifetime: every accessor is `unsafe`
    /// and requires `v` to still be alive when it is called.
    pub fn new(v: &mut [T]) -> Self {
        Self {
            ptr: v.as_mut_ptr(),
            len: v.len(),
        }
    }

    /// `len` elements from `ptr`, for buffers that share one allocation
    /// at different times (all derived from one pointer, so no borrow of
    /// the allocation invalidates another).
    ///
    /// # Safety
    ///
    /// `ptr..ptr + len` is inside one live allocation for as long as the
    /// `Shared` is used, and the users keep writes and reads to overlapping
    /// parts in separate steps, as for [`Shared::part`].
    pub unsafe fn from_raw(ptr: *mut T, len: usize) -> Self {
        Self { ptr, len }
    }

    #[inline]
    pub fn ptr(&self) -> *mut T {
        self.ptr
    }

    /// The whole buffer, read-only.
    ///
    /// # Safety
    ///
    /// The buffer the `Shared` was made from is still alive (`Shared`
    /// keeps no borrow of it), and no member writes any part of it until
    /// the next barrier.
    #[inline]
    pub unsafe fn get(&self) -> &[T] {
        std::slice::from_raw_parts(self.ptr, self.len)
    }

    /// Elements `[start, end)`, read-only, for a step in which other members
    /// write other parts of the buffer (where [`Shared::get`] would alias
    /// their writes).
    ///
    /// # Safety
    ///
    /// The buffer the `Shared` was made from is still alive (`Shared`
    /// keeps no borrow of it), and no member writes these elements while the
    /// slice is in use.
    #[inline]
    pub unsafe fn range(&self, start: usize, end: usize) -> &[T] {
        assert!(start <= end && end <= self.len, "range out of bounds");
        std::slice::from_raw_parts(self.ptr.add(start), end - start)
    }

    /// Elements `[start, end)`, writable.
    ///
    /// # Safety
    ///
    /// The buffer the `Shared` was made from is still alive (`Shared`
    /// keeps no borrow of it), and no other member reads or writes them
    /// until the next barrier.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub unsafe fn part(&self, start: usize, end: usize) -> &mut [T] {
        assert!(start <= end && end <= self.len, "range out of bounds");
        std::slice::from_raw_parts_mut(self.ptr.add(start), end - start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_member_runs_and_the_barrier_orders_steps() {
        for threads in [1, 2, 4] {
            let team = Team::new(threads);
            let n = team.threads();
            let mut v = vec![0usize; n * 100];
            let buf = Shared::new(&mut v);
            team.run(|m| {
                for step in 0..100 {
                    // Each member writes its own slot, then checks every
                    // slot of the previous step after the barrier.
                    unsafe { buf.part(step * n + m.id, step * n + m.id + 1)[0] = step + 1 };
                    m.sync();
                    let all = unsafe { buf.get() };
                    assert!(all[step * n..(step + 1) * n].iter().all(|&x| x == step + 1));
                    m.sync();
                }
            });
            assert!(v.iter().enumerate().all(|(i, &x)| x == i / n + 1));
        }
    }

    /// A member updates its own part and reads it back in the same step,
    /// while the others do the same with theirs (T5's residual add, then its
    /// norm). `get` in place of `range` would alias their
    /// writes, which only Miri can see.
    #[test]
    fn a_member_reads_its_range_while_others_write_theirs() {
        let team = Team::new(2);
        let n = team.threads();
        let mut v = vec![1usize; n * 8];
        let mut sums = vec![0usize; n];
        let (buf, out) = (Shared::new(&mut v), Shared::new(&mut sums));
        team.run(|m| {
            let (a, b) = (m.id * 8, (m.id + 1) * 8);
            // SAFETY: each member writes and reads only its own elements.
            unsafe {
                buf.part(a, b).iter_mut().for_each(|x| *x += m.id);
                out.part(m.id, m.id + 1)[0] = buf.range(a, b).iter().sum();
            }
        });
        assert!(sums.iter().enumerate().all(|(id, &s)| s == 8 * (1 + id)));
    }

    #[test]
    fn panic_in_member_does_not_deadlock_team() {
        let team = Team::new(2);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            team.run(|m| {
                if m.id == 0 {
                    panic!("simulated worker panic");
                }
                m.sync();
            });
        }));
        assert!(res.is_err(), "worker panic must propagate without deadlock");
    }
}
