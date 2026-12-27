#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicUsize, Ordering};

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
        let nthreads = num_threads();
        if nthreads <= 1 || total < min_parallel {
            return vec![f(0, total)];
        }

        let chunk = total.div_ceil(nthreads);
        let mut ranges = Vec::with_capacity(nthreads);
        let mut start = 0;
        while start < total {
            let end = (start + chunk).min(total);
            ranges.push((start, end));
            start = end;
        }

        std::thread::scope(|s| {
            let handles: Vec<_> = ranges
                .into_iter()
                .map(|(lo, hi)| {
                    let f_ref = &f;
                    s.spawn(move || f_ref(lo, hi))
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(v) => out.push(v),
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
            out
        })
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
        std::thread::scope(|s| {
            let mut offset = 0;
            for slice in out.chunks_mut(chunk) {
                let start = offset;
                offset += slice.len();
                let f_ref = &f;
                s.spawn(move || f_ref(start, slice));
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
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..nthreads)
                .map(|_| {
                    let next_ref = &next;
                    let f_ref = &f;
                    s.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let lo = next_ref.fetch_add(step, Ordering::Relaxed);
                            if lo >= total {
                                break;
                            }
                            let hi = (lo + step).min(total);
                            local.push(f_ref(lo, hi));
                        }
                        local
                    })
                })
                .collect();
            let mut all = Vec::new();
            for h in handles {
                match h.join() {
                    Ok(v) => all.extend(v),
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
            all
        })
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
