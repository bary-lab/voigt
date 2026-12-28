#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

/// Single non-generic thread-pool launcher so `std::thread::scope` is instantiated once.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn spawn_n_workers(n: usize, body: &(dyn Fn(usize) + Sync)) {
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n);
        for tid in 0..n {
            handles.push(s.spawn(move || body(tid)));
        }
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

/// Platform-portable wall-clock timer (zero-cost stub on `wasm32-unknown-unknown`
/// where `std::time::Instant::now()` would otherwise trap in browsers).
#[derive(Debug, Clone, Copy)]
pub struct Timer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl Timer {
    pub fn now() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    pub fn elapsed_ms(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_secs_f64() * 1e3
        }
        #[cfg(target_arch = "wasm32")]
        {
            0.0
        }
    }
}

/// Detect available logical CPU threads (clamped to [1, 64]; 1 on WASM32).
pub fn num_threads() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 64)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn split_ranges(total: usize, min_parallel: usize) -> Option<Vec<(usize, usize)>> {
    let nthreads = num_threads();
    if nthreads <= 1 || total < min_parallel {
        return None;
    }
    let chunk = total.div_ceil(nthreads);
    let mut ranges = Vec::with_capacity(nthreads);
    let mut start = 0;
    while start < total {
        let end = (start + chunk).min(total);
        ranges.push((start, end));
        start = end;
    }
    Some(ranges)
}

/// Zero-dependency multi-threaded chunked map using `std::thread::scope`
/// (automatic sequential fallback on `wasm32-unknown-unknown`).
pub fn parallel_range_map<R, F>(total: usize, min_parallel: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize, usize) -> R + Sync,
{
    #[cfg(target_arch = "wasm32")]
    {
        let _ = min_parallel;
        vec![f(0, total)]
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(ranges) = split_ranges(total, min_parallel) else {
            return vec![f(0, total)];
        };
        let n = ranges.len();
        let slots: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
        spawn_n_workers(n, &|tid| {
            let (lo, hi) = ranges[tid];
            let val = f(lo, hi);
            if let Ok(mut guard) = slots[tid].lock() {
                *guard = Some(val);
            }
        });
        let mut out = Vec::with_capacity(n);
        for slot in slots {
            if let Ok(Some(v)) = slot.into_inner() {
                out.push(v);
            }
        }
        out
    }
}

/// Zero-dependency parallel fill of a mutable output slice in contiguous chunks
/// (automatic sequential fallback on `wasm32-unknown-unknown`).
pub fn parallel_fill_mut<T, F>(out: &mut [T], min_parallel: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    #[cfg(target_arch = "wasm32")]
    {
        let _ = min_parallel;
        f(0, out);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let total = out.len();
        let nthreads = num_threads();
        if nthreads <= 1 || total < min_parallel {
            f(0, out);
            return;
        }
        let chunk = total.div_ceil(nthreads);
        let mut work = Vec::with_capacity(nthreads);
        let mut offset = 0;
        for slice in out.chunks_mut(chunk) {
            let start = offset;
            offset += slice.len();
            work.push((start, slice));
        }
        let n = work.len();
        let queue = Mutex::new(work);
        spawn_n_workers(n, &|_| {
            let item = queue.lock().ok().and_then(|mut g| g.pop());
            if let Some((start, slice)) = item {
                f(start, slice);
            }
        });
    }
}

/// Dynamic work-stealing parallel execution over `0..total` in tiles of `tile_size`
/// (automatic sequential fallback on `wasm32-unknown-unknown`).
pub fn parallel_for_tiles<R, F>(total: usize, tile_size: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize, usize) -> R + Sync,
{
    #[cfg(target_arch = "wasm32")]
    {
        let _ = tile_size;
        vec![f(0, total)]
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let nthreads = num_threads();
        if nthreads <= 1 || total <= tile_size {
            return vec![f(0, total)];
        }
        let next = AtomicUsize::new(0);
        let step = tile_size.max(1);
        let slots: Vec<Mutex<Vec<R>>> = (0..nthreads).map(|_| Mutex::new(Vec::new())).collect();
        spawn_n_workers(nthreads, &|tid| {
            let mut local = Vec::new();
            loop {
                let lo = next.fetch_add(step, Ordering::Relaxed);
                if lo >= total {
                    break;
                }
                let hi = (lo + step).min(total);
                local.push(f(lo, hi));
            }
            if let Ok(mut guard) = slots[tid].lock() {
                *guard = local;
            }
        });
        let mut all = Vec::new();
        for slot in slots {
            if let Ok(v) = slot.into_inner() {
                all.extend(v);
            }
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_map_and_fill() {
        let parts = parallel_range_map(1000, 64, |lo, hi| (lo..hi).sum::<usize>());
        let sum: usize = parts.into_iter().sum();
        assert_eq!(sum, (0..1000).sum::<usize>());

        let mut buf = vec![0usize; 500];
        parallel_fill_mut(&mut buf, 64, |offset, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = (offset + i) * 2;
            }
        });
        assert_eq!(buf[0], 0);
        assert_eq!(buf[499], 998);
    }
}
