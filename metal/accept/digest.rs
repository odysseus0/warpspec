//! Host-side per-level frontier digest computation for the Metal acceptance test.
//!
//! Computes `[depth, count, sum, xor]` over a BFS level's new states, where:
//! - `depth` is the 0-based BFS level index (0 = distinct initial states),
//! - `count` is the number of new states in the level,
//! - `sum` is the wrapping 64-bit sum of `fingerprint(state)` over the level's new states,
//! - `xor` is the bitwise XOR of `fingerprint(state)` over the level's new states.
//!
//! Because wrapping addition and XOR are commutative and associative, the digest depends only
//! on the multiset of fingerprints in the level, never on thread or GPU scheduling order.
//!
//! This module is language-neutral: it depends only on packed states and a pure
//! `fingerprint: fn(&St) -> u64` function. Both the CPU reference path and Metal backends call
//! these functions on the host from the frontier produced for each level.

#![allow(dead_code)]

use std::sync::atomic::{AtomicUsize, Ordering};

/// One BFS level's digest: `[depth, count, sum, xor]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelDigest {
    pub depth: u64,
    pub count: u64,
    pub sum: u64,
    pub xor: u64,
}

impl LevelDigest {
    /// Returns `[depth, count, sum, xor]` as emitted in `extra.levels`.
    pub fn as_array(self) -> [u64; 4] {
        [self.depth, self.count, self.sum, self.xor]
    }
}

/// Computes the digest of a contiguous slice of packed states on the host.
pub fn digest_states<St: Sync>(
    depth: u64,
    states: &[St],
    threads: usize,
    fp: fn(&St) -> u64,
) -> LevelDigest {
    let segs = [states];
    digest_segments(depth, &segs, threads, fp)
}

/// Computes the digest of a segmented frontier (e.g. per-worker vectors) on the host.
pub fn digest_segments<St: Sync, V: AsRef<[St]> + Sync>(
    depth: u64,
    segs: &[V],
    threads: usize,
    fp: fn(&St) -> u64,
) -> LevelDigest {
    let total: usize = segs.iter().map(|s| s.as_ref().len()).sum();
    if total == 0 {
        return LevelDigest {
            depth,
            count: 0,
            sum: 0,
            xor: 0,
        };
    }

    let workers = threads.max(1);
    if workers == 1 || total < 65_536 {
        let (mut sum, mut xor) = (0u64, 0u64);
        for seg in segs {
            for s in seg.as_ref() {
                let h = fp(s);
                sum = sum.wrapping_add(h);
                xor ^= h;
            }
        }
        return LevelDigest {
            depth,
            count: total as u64,
            sum,
            xor,
        };
    }

    const CHUNK: usize = 4096;
    let chunks: Vec<(usize, usize)> = segs
        .iter()
        .enumerate()
        .flat_map(|(g, v)| (0..v.as_ref().len()).step_by(CHUNK).map(move |a| (g, a)))
        .collect();
    let idx = AtomicUsize::new(0);
    let partials: Vec<(u64, u64)> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..workers.min(chunks.len()))
            .map(|_| {
                sc.spawn(|| {
                    let (mut sum, mut xor) = (0u64, 0u64);
                    loop {
                        let k = idx.fetch_add(1, Ordering::Relaxed);
                        let Some(&(g, a)) = chunks.get(k) else {
                            break;
                        };
                        let seg = segs[g].as_ref();
                        for s in &seg[a..(a + CHUNK).min(seg.len())] {
                            let h = fp(s);
                            sum = sum.wrapping_add(h);
                            xor ^= h;
                        }
                    }
                    (sum, xor)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("digest worker panicked"))
            .collect()
    });

    let (mut sum, mut xor) = (0u64, 0u64);
    for (s, x) in partials {
        sum = sum.wrapping_add(s);
        xor ^= x;
    }
    LevelDigest {
        depth,
        count: total as u64,
        sum,
        xor,
    }
}

/// Computes the digest of a flat word buffer (`count * w` consecutive `u64` words) produced by
/// a GPU or shared-memory frontier, decoding each state through `load` and hashing via `fp`.
pub fn digest_words<St: Sync>(
    depth: u64,
    words: &[u64],
    w: usize,
    threads: usize,
    load: fn(&[u64]) -> St,
    fp: fn(&St) -> u64,
) -> LevelDigest {
    assert!(w > 0, "state word width must be nonzero");
    assert!(
        words.len() % w == 0,
        "frontier word buffer length {} is not a multiple of state width {}",
        words.len(),
        w
    );
    let total = words.len() / w;
    if total == 0 {
        return LevelDigest {
            depth,
            count: 0,
            sum: 0,
            xor: 0,
        };
    }

    let workers = threads.max(1);
    if workers == 1 || total < 65_536 {
        let (mut sum, mut xor) = (0u64, 0u64);
        for chunk in words.chunks_exact(w) {
            let st = load(chunk);
            let h = fp(&st);
            sum = sum.wrapping_add(h);
            xor ^= h;
        }
        return LevelDigest {
            depth,
            count: total as u64,
            sum,
            xor,
        };
    }

    const CHUNK_STATES: usize = 4096;
    let n_chunks = total.div_ceil(CHUNK_STATES);
    let idx = AtomicUsize::new(0);
    let partials: Vec<(u64, u64)> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..workers.min(n_chunks))
            .map(|_| {
                sc.spawn(|| {
                    let (mut sum, mut xor) = (0u64, 0u64);
                    loop {
                        let c = idx.fetch_add(1, Ordering::Relaxed);
                        if c >= n_chunks {
                            break;
                        }
                        let start = c * CHUNK_STATES;
                        let end = (start + CHUNK_STATES).min(total);
                        for chunk in words[start * w..end * w].chunks_exact(w) {
                            let st = load(chunk);
                            let h = fp(&st);
                            sum = sum.wrapping_add(h);
                            xor ^= h;
                        }
                    }
                    (sum, xor)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("digest worker panicked"))
            .collect()
    });

    let (mut sum, mut xor) = (0u64, 0u64);
    for (s, x) in partials {
        sum = sum.wrapping_add(s);
        xor ^= x;
    }
    LevelDigest {
        depth,
        count: total as u64,
        sum,
        xor,
    }
}
