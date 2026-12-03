//! Machine characterization microbenchmarks (Phase 1 Step 1).
//!
//! Measures:
//! 1. GPU launch cost (sync single launch and pipelined batch)
//! 2. Sequential memory bus bandwidth ceiling (CPU and unified buffer)
//! 3. Random 8-byte reads & writes over a multi-GB unified shared buffer:
//!    - CPU cores (1, 12, 16 threads; with and without ARM64 software prefetching)
//!    - Metal GPU (across thread counts)
//! 4. Raw GPU expand + fingerprint rate (no deduplication) on real model frontiers

use std::sync::atomic::Ordering;
use std::time::Instant;

use color_eyre::eyre::Result;
use objc2_metal::MTLCommandBuffer;
use serde_json::{Value, json};

use crate::dedup::{prefetch_read, prefetch_write, slot_of_u128};
use crate::metal_rt::{
    MetalContext, RandRwParams, RawBenchParams, TgStats, bind_buffer, bind_bytes,
};
use crate::model_abi::LoadedModel;

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub fn run_microbench(ctx: &MetalContext, buf_gb: usize) -> Result<Value> {
    let util = ctx.compile_utility_pipelines()?;

    // 1. GPU Launch Cost
    let dummy = ctx.alloc_shared(256)?;
    // Warmup
    for _ in 0..10 {
        let _ = ctx.dispatch_1d_sync(util.noop_pipe.as_ref(), 32, 32, |enc| unsafe {
            bind_buffer(enc, &dummy, 0, 0);
        })?;
    }
    let reps = 200usize;
    let mut sync_us = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        let _ = ctx.dispatch_1d_sync(util.noop_pipe.as_ref(), 32, 32, |enc| unsafe {
            bind_buffer(enc, &dummy, 0, 0);
        })?;
        sync_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    sync_us.sort_by(|a, b| a.total_cmp(b));
    let launch_sync_med_us = sync_us[reps / 2];
    let launch_sync_p95_us = sync_us[(reps * 95) / 100];

    // Pipelined 100 launches
    let t_pipe = Instant::now();
    let mut cbs = Vec::with_capacity(100);
    for _ in 0..100 {
        let cb = ctx.dispatch_threadgroups_async(util.noop_pipe.as_ref(), 1, 32, |enc| unsafe {
            bind_buffer(enc, &dummy, 0, 0);
        })?;
        cbs.push(cb);
    }
    for cb in &cbs {
        cb.waitUntilCompleted();
        MetalContext::check_cmd_buf(cb.as_ref())?;
    }
    let launch_pipelined_us = t_pipe.elapsed().as_secs_f64() * 1e6 / 100.0;

    // 2. Multi-GB shared buffer allocation and page-touching (populate pages so page faults aren't measured)
    let bytes = buf_gb.max(1) << 30;
    let cap_u64 = (bytes / 8) as u64;
    let mut shared = ctx.alloc_shared(bytes)?;
    {
        // Touch pages in parallel and measure sequential write + read bandwidth!
        let slice = shared.as_mut_slice::<u64>(cap_u64 as usize);
        let n_threads = 12usize;
        let chunk = slice.len().div_ceil(n_threads);
        std::thread::scope(|sc| {
            for (tid, c) in slice.chunks_mut(chunk).enumerate() {
                sc.spawn(move || {
                    for (i, slot) in c.iter_mut().enumerate() {
                        *slot = ((tid as u64) << 40) | (i as u64) | 1;
                    }
                });
            }
        });
    }

    // Measure sequential read bandwidth on 12P and 16 cores
    let mut seq_bw = Vec::new();
    for &threads in &[12usize, 16] {
        let slice = shared.as_slice::<u64>(cap_u64 as usize);
        let chunk = slice.len().div_ceil(threads);
        let t0 = Instant::now();
        let sum: u64 = std::thread::scope(|sc| {
            let hs: Vec<_> = slice
                .chunks(chunk)
                .map(|c| {
                    sc.spawn(move || {
                        let mut acc = 0u64;
                        let mut i = 0;
                        while i + 4 <= c.len() {
                            acc = acc
                                .wrapping_add(c[i])
                                .wrapping_add(c[i + 1])
                                .wrapping_add(c[i + 2])
                                .wrapping_add(c[i + 3]);
                            i += 4;
                        }
                        acc
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).fold(0u64, u64::wrapping_add)
        });
        let secs = t0.elapsed().as_secs_f64();
        seq_bw.push(json!({
            "threads": threads,
            "gb": bytes as f64 / 1e9,
            "seconds": secs,
            "gb_per_s": (bytes as f64 / 1e9) / secs,
            "checksum": sum,
        }));
    }

    // 3. Random 8-byte READS and WRITES from CPU cores (1, 12, 16; plain vs prefetched)
    let cpu_ops_total: usize = 64_000_000;
    let mut cpu_rand = Vec::new();
    for &threads in &[1usize, 12, 16] {
        for &prefetch in &[false, true] {
            // Random reads
            let ops_per_t = cpu_ops_total / threads;
            let slice = shared.as_slice::<u64>(cap_u64 as usize);
            let t0 = Instant::now();
            let acc: u64 = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..threads)
                    .map(|tid| {
                        sc.spawn(move || {
                            let mut h = splitmix64(tid as u64 ^ 0x1234_5678);
                            let mut a = 0u64;
                            if prefetch {
                                const PF: usize = 24;
                                let mut ring = [0usize; PF];
                                for r in &mut ring {
                                    *r = slot_of_u128(h, cap_u64) as usize;
                                    prefetch_read(unsafe { slice.as_ptr().add(*r) });
                                    h = splitmix64(h);
                                }
                                for i in 0..ops_per_t {
                                    let slot = i % PF;
                                    let idx = ring[slot];
                                    a ^= unsafe { *slice.get_unchecked(idx) };
                                    let next_idx = slot_of_u128(h, cap_u64) as usize;
                                    ring[slot] = next_idx;
                                    prefetch_read(unsafe { slice.as_ptr().add(next_idx) });
                                    h = splitmix64(h);
                                }
                            } else {
                                for _ in 0..ops_per_t {
                                    let idx = slot_of_u128(h, cap_u64) as usize;
                                    a ^= unsafe { *slice.get_unchecked(idx) };
                                    h = splitmix64(h ^ (a & 1));
                                }
                            }
                            a
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).fold(0u64, |x, y| x ^ y)
            });
            let read_s = t0.elapsed().as_secs_f64();
            let read_mops = (ops_per_t * threads) as f64 / read_s / 1e6;

            // Random 64-bit atomic CAS / writes
            let atomic_slice = shared.as_atomic_u64_slice(cap_u64 as usize);
            let t1 = Instant::now();
            std::thread::scope(|sc| {
                let hs: Vec<_> = (0..threads)
                    .map(|tid| {
                        sc.spawn(move || {
                            let mut h = splitmix64(tid as u64 ^ 0xCAFE_BABE);
                            if prefetch {
                                const PF: usize = 24;
                                let mut ring = [0usize; PF];
                                for r in &mut ring {
                                    *r = slot_of_u128(h, cap_u64) as usize;
                                    prefetch_write(unsafe { atomic_slice.as_ptr().add(*r) });
                                    h = splitmix64(h);
                                }
                                for i in 0..ops_per_t {
                                    let slot = i % PF;
                                    let idx = ring[slot];
                                    unsafe {
                                        atomic_slice
                                            .get_unchecked(idx)
                                            .store(h | 1, Ordering::Relaxed);
                                    }
                                    let next_idx = slot_of_u128(h, cap_u64) as usize;
                                    ring[slot] = next_idx;
                                    prefetch_write(unsafe { atomic_slice.as_ptr().add(next_idx) });
                                    h = splitmix64(h);
                                }
                            } else {
                                for _ in 0..ops_per_t {
                                    let idx = slot_of_u128(h, cap_u64) as usize;
                                    unsafe {
                                        atomic_slice
                                            .get_unchecked(idx)
                                            .store(h | 1, Ordering::Relaxed);
                                    }
                                    h = splitmix64(h);
                                }
                            }
                        })
                    })
                    .collect();
                for h in hs {
                    h.join().unwrap();
                }
            });
            let write_s = t1.elapsed().as_secs_f64();
            let write_mops = (ops_per_t * threads) as f64 / write_s / 1e6;

            cpu_rand.push(json!({
                "threads": threads,
                "prefetch": prefetch,
                "read_mops_per_s": read_mops,
                "write_mops_per_s": write_mops,
                "read_s": read_s,
                "write_s": write_s,
                "sink": acc,
            }));
        }
    }

    // 4. Random 8-byte READS and WRITES from Metal GPU on the exact same multi-GB shared buffer
    let sink_buf = ctx.alloc_shared(256 * 8)?;
    let gpu_threads = 262_144usize;
    let ops_per_thr = 256u32;
    let gpu_total_ops = (gpu_threads as u64) * (ops_per_thr as u64);
    let params = RandRwParams {
        cap: cap_u64,
        ops_per_thread: ops_per_thr,
        seed: 42,
    };

    // Warmup
    let _ = ctx.dispatch_1d_sync(util.rand_read_pipe.as_ref(), gpu_threads, 256, |enc| unsafe {
        bind_buffer(enc, &shared, 0, 0);
        bind_buffer(enc, &sink_buf, 0, 1);
        bind_bytes(enc, &params, 2);
    })?;

    let t_gr = Instant::now();
    let gpu_read_gpu_s =
        ctx.dispatch_1d_sync(util.rand_read_pipe.as_ref(), gpu_threads, 256, |enc| unsafe {
            bind_buffer(enc, &shared, 0, 0);
            bind_buffer(enc, &sink_buf, 0, 1);
            bind_bytes(enc, &params, 2);
        })?;
    let gpu_read_wall_s = t_gr.elapsed().as_secs_f64();

    let t_gw = Instant::now();
    let gpu_write_gpu_s =
        ctx.dispatch_1d_sync(util.rand_write_pipe.as_ref(), gpu_threads, 256, |enc| unsafe {
            bind_buffer(enc, &shared, 0, 0);
            bind_bytes(enc, &params, 1);
        })?;
    let gpu_write_wall_s = t_gw.elapsed().as_secs_f64();

    Ok(json!({
        "device": ctx.device_name,
        "has_unified_memory": ctx.has_unified_memory,
        "max_buffer_gb": ctx.max_buffer_len as f64 / 1e9,
        "buffer_gib": buf_gb,
        "launch_sync_median_us": launch_sync_med_us,
        "launch_sync_p95_us": launch_sync_p95_us,
        "launch_pipelined_avg_us": launch_pipelined_us,
        "cpu_seq_read_bw": seq_bw,
        "cpu_random_8b": cpu_rand,
        "gpu_random_8b": {
            "total_ops": gpu_total_ops,
            "read_wall_s": gpu_read_wall_s,
            "read_gpu_s": gpu_read_gpu_s,
            "read_mops_per_s": gpu_total_ops as f64 / gpu_read_wall_s / 1e6,
            "write_wall_s": gpu_write_wall_s,
            "write_gpu_s": gpu_write_gpu_s,
            "write_mops_per_s": gpu_total_ops as f64 / gpu_write_wall_s / 1e6,
        }
    }))
}

/// Generates a real BFS frontier of at least `target_width` states on CPU, then benchmarks
/// raw GPU expand+fingerprint throughput (NO deduplication, NO candidate writes) AND raw CPU
/// expand+fingerprint throughput on the exact same frontier!
pub fn run_gpu_raw_expand_bench(
    ctx: &MetalContext,
    model: &LoadedModel,
    target_width: usize,
    threads: usize,
) -> Result<Value> {
    let w = model.w();
    let (pipes, shader_build_s) =
        ctx.compile_model_pipelines(&model.source_text, &model.source_hash)?;

    // Build a real frontier by running quick CPU BFS until width >= target_width (or widest found)
    let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut cur: Vec<u64> = Vec::new();
    for ch in model.init_words().chunks_exact(w) {
        let fp = model.fingerprint_one(ch);
        if seen.insert(fp) {
            cur.extend_from_slice(ch);
        }
    }
    let mut best_frontier = cur.clone();
    let mut depth = 0usize;
    let mut fps_tmp = vec![0u64; 8192];
    let mut st_tmp = vec![0u64; 8192 * w];

    while !cur.is_empty() && cur.len() / w < target_width && depth < 40 {
        let cur_n = cur.len() / w;
        if cur_n > best_frontier.len() / w {
            best_frontier = cur.clone();
        }
        let mut next = Vec::new();
        let mut pos = 0;
        while pos < cur_n {
            let st = model.expand_batch_flat(
                &cur[pos * w..],
                cur_n - pos,
                false,
                &mut fps_tmp,
                &mut st_tmp,
            );
            for j in 0..st.emitted {
                if seen.insert(fps_tmp[j]) {
                    next.extend_from_slice(&st_tmp[j * w..(j + 1) * w]);
                }
            }
            pos += st.states_consumed.max(1);
            if next.len() / w > target_width * 2 {
                break;
            }
        }
        cur = next;
        depth += 1;
    }
    if cur.len() / w > best_frontier.len() / w {
        best_frontier = cur;
    }

    // Tile frontier to at least `target_width` if model was smaller, so GPU is saturated
    let base_n = best_frontier.len() / w;
    let mut bench_states = best_frontier;
    while bench_states.len() / w < target_width && base_n > 0 {
        let copy = bench_states.clone();
        bench_states.extend_from_slice(&copy);
    }
    let n_states = (bench_states.len() / w).min(target_width * 2);
    bench_states.truncate(n_states * w);

    // 1. Copy into shared Metal buffer and time GPU raw expand + fp
    let mut front_buf = ctx.alloc_shared(n_states * w * 8)?;
    front_buf
        .as_mut_slice::<u64>(n_states * w)
        .copy_from_slice(&bench_states);

    let tg_size = 256usize;
    let n_tgs = n_states.div_ceil(tg_size).max(1);
    let tg_buf = ctx.alloc_shared(n_tgs * size_of::<TgStats>())?;
    let params = RawBenchParams {
        base: 0,
        count: n_states as u64,
    };

    // Warmup
    let _ = ctx.dispatch_threadgroups_sync(
        pipes.expand_bench_pipe.as_ref(),
        n_tgs,
        tg_size,
        |enc| unsafe {
            bind_buffer(enc, &front_buf, 0, 0);
            bind_buffer(enc, &tg_buf, 0, 1);
            bind_bytes(enc, &params, 2);
        },
    )?;

    let mut gpu_walls = Vec::new();
    let mut gpu_hw = Vec::new();
    let mut gen_all = 0u64;
    let mut gen_in = 0u64;
    let mut fp_xor = 0u64;
    for _ in 0..5 {
        let t0 = Instant::now();
        let gs = ctx.dispatch_threadgroups_sync(
            pipes.expand_bench_pipe.as_ref(),
            n_tgs,
            tg_size,
            |enc| unsafe {
                bind_buffer(enc, &front_buf, 0, 0);
                bind_buffer(enc, &tg_buf, 0, 1);
                bind_bytes(enc, &params, 2);
            },
        )?;
        gpu_walls.push(t0.elapsed().as_secs_f64());
        gpu_hw.push(gs);
        gen_all = 0;
        gen_in = 0;
        fp_xor = 0;
        for ts in tg_buf.as_slice::<TgStats>(n_tgs) {
            gen_all += ts.gen_all;
            gen_in += ts.gen_in;
            fp_xor ^= ts.extra_u64;
        }
    }
    gpu_walls.sort_by(|a, b| a.total_cmp(b));
    gpu_hw.sort_by(|a, b| a.total_cmp(b));
    let med_gpu_wall = gpu_walls[2];
    let med_gpu_hw = gpu_hw[2];

    // 2. Time CPU raw expand + fp on the exact same frontier (no dedup!) on `threads` cores
    let t_cpu = Instant::now();
    let chunk = n_states.div_ceil(threads.max(1));
    let (cpu_ga, cpu_gi, cpu_xor) = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|tid| {
                let lo = tid * chunk;
                let hi = (lo + chunk).min(n_states);
                let slice = &bench_states[lo * w..hi * w];
                sc.spawn(move || {
                    let mut fps = vec![0u64; 4096];
                    let mut sts = vec![0u64; 4096 * w];
                    let mut ga = 0u64;
                    let mut gi = 0u64;
                    let mut xr = 0u64;
                    let mut p = 0;
                    let cnt = hi - lo;
                    while p < cnt {
                        let st =
                            model.expand_batch_flat(&slice[p * w..], cnt - p, false, &mut fps, &mut sts);
                        ga += st.gen_all;
                        gi += st.gen_in;
                        for &fp in &fps[..st.emitted] {
                            xr ^= fp;
                        }
                        p += st.states_consumed.max(1);
                    }
                    (ga, gi, xr)
                })
            })
            .collect();
        let (mut ga, mut gi, mut xr) = (0u64, 0u64, 0u64);
        for h in hs {
            let (a, b, c) = h.join().unwrap();
            ga += a;
            gi += b;
            xr ^= c;
        }
        (ga, gi, xr)
    });
    let cpu_s = t_cpu.elapsed().as_secs_f64();

    Ok(json!({
        "model": model.name,
        "w": w,
        "frontier_states": n_states,
        "shader_build_s": shader_build_s,
        "gpu_gen_all": gen_all,
        "gpu_gen_in": gen_in,
        "gpu_fp_xor": format!("{fp_xor:016x}"),
        "cpu_gen_all": cpu_ga,
        "cpu_gen_in": cpu_gi,
        "cpu_fp_xor": format!("{cpu_xor:016x}"),
        "parity_exact": gen_all == cpu_ga && gen_in == cpu_gi && fp_xor == cpu_xor,
        "gpu_wall_s": med_gpu_wall,
        "gpu_hw_s": med_gpu_hw,
        "gpu_mgen_per_s": gen_all as f64 / med_gpu_wall / 1e6,
        "cpu_threads": threads,
        "cpu_s": cpu_s,
        "cpu_mgen_per_s": cpu_ga as f64 / cpu_s / 1e6,
        "gpu_vs_cpu_speedup": cpu_s / med_gpu_wall,
    }))
}

/// Benchmarks custom GPU 4-bit LSD radix sort, parallel CPU radix+pdqsort, and CPU exclusive scan
/// on random 64-bit fingerprints for direct apples-to-apples comparison against MLX Metal kernels.
pub fn run_sort_scan_bench(ctx: &MetalContext, threads: usize) -> Result<Value> {
    use crate::bfs::{cpu_par_sort_pairs, gpu_radix_sort_pairs};

    let util = ctx.compile_utility_pipelines()?;
    let sizes = [65_536usize, 1_048_576, 4_194_304, 16_777_216];
    let max_n = *sizes.last().unwrap();
    let max_blocks = max_n.div_ceil(4096).max(1);

    let mut orig_keys = vec![0u64; max_n];
    let mut h = 0x1234_5678_9abc_def0u64;
    for k in &mut orig_keys {
        h = splitmix64(h);
        *k = h | 1;
    }

    let mut keys_a = ctx.alloc_shared(max_n * 8)?;
    let mut vals_a = ctx.alloc_shared(max_n * 4)?;
    let mut keys_b = ctx.alloc_shared(max_n * 8)?;
    let mut vals_b = ctx.alloc_shared(max_n * 4)?;
    let mut hists = ctx.alloc_shared(16 * max_blocks * 4)?;
    let mut keys_orig_buf = ctx.alloc_shared(max_n * 8)?;
    let mlx_part_buf = ctx.alloc_shared((max_n.div_ceil(1024) + 2) * 4)?;

    let mut sort_rows = Vec::new();
    let mut cpu_out = Vec::with_capacity(max_n);

    for &n in &sizes {
        keys_orig_buf.as_mut_slice::<u64>(n).copy_from_slice(&orig_keys[..n]);

        // Warmup + verify adopted MLX multi-block merge sort (single command buffer)
        let (in_b, _) = ctx.mlx_merge_sort_pairs(
            &util,
            &keys_orig_buf,
            &keys_a,
            &vals_a,
            &keys_b,
            &vals_b,
            &mlx_part_buf,
            n,
        )?;
        {
            let (sk, sv) = if in_b {
                (keys_b.as_slice::<u64>(n), vals_b.as_slice::<u32>(n))
            } else {
                (keys_a.as_slice::<u64>(n), vals_a.as_slice::<u32>(n))
            };
            assert!(sk.windows(2).all(|w| w[0] <= w[1]), "MLX merge sort not sorted!");
            for i in [0, 1, n / 2, n - 1] {
                assert_eq!(orig_keys[sv[i] as usize], sk[i], "MLX merge sort idx mismatch!");
            }
        }
        let mut mlx_wall_ms = Vec::new();
        let mut mlx_hw_ms = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let (_, hw) = ctx.mlx_merge_sort_pairs(
                &util,
                &keys_orig_buf,
                &keys_a,
                &vals_a,
                &keys_b,
                &vals_b,
                &mlx_part_buf,
                n,
            )?;
            mlx_wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            mlx_hw_ms.push(hw);
        }
        mlx_wall_ms.sort_by(|a, b| a.total_cmp(b));
        mlx_hw_ms.sort_by(|a, b| a.total_cmp(b));

        // Warmup custom GPU radix sort
        keys_a.as_mut_slice::<u64>(n).copy_from_slice(&orig_keys[..n]);
        for (i, v) in vals_a.as_mut_slice::<u32>(n).iter_mut().enumerate() {
            *v = i as u32;
        }
        let _ = gpu_radix_sort_pairs(
            ctx,
            &util,
            &mut keys_a,
            &mut vals_a,
            &mut keys_b,
            &mut vals_b,
            &mut hists,
            n,
        )?;
        // Verify sorted order
        let sk = keys_a.as_slice::<u64>(n);
        assert!(sk.windows(2).all(|w| w[0] <= w[1]), "custom GPU radix sort not sorted!");

        let mut gpu_wall_ms = Vec::new();
        let mut gpu_hw_ms = Vec::new();
        for _ in 0..5 {
            keys_a.as_mut_slice::<u64>(n).copy_from_slice(&orig_keys[..n]);
            for (i, v) in vals_a.as_mut_slice::<u32>(n).iter_mut().enumerate() {
                *v = i as u32;
            }
            let t0 = Instant::now();
            let hw = gpu_radix_sort_pairs(
                ctx,
                &util,
                &mut keys_a,
                &mut vals_a,
                &mut keys_b,
                &mut vals_b,
                &mut hists,
                n,
            )?;
            gpu_wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            gpu_hw_ms.push(hw);
        }
        gpu_wall_ms.sort_by(|a, b| a.total_cmp(b));
        gpu_hw_ms.sort_by(|a, b| a.total_cmp(b));

        // Warmup + benchmark parallel CPU sort
        cpu_par_sort_pairs(&orig_keys[..n], &mut cpu_out, threads);
        assert!(cpu_out.windows(2).all(|w| w[0].0 <= w[1].0));
        let mut cpu_ms = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            cpu_par_sort_pairs(&orig_keys[..n], &mut cpu_out, threads);
            cpu_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        cpu_ms.sort_by(|a, b| a.total_cmp(b));

        sort_rows.push(json!({
            "n": n,
            "mlx_merge_sort_wall_ms": mlx_wall_ms[2],
            "mlx_merge_sort_hw_ms": mlx_hw_ms[2],
            "mlx_merge_sort_mkeys_per_s": n as f64 / (mlx_wall_ms[2] * 1e-3) / 1e6,
            "custom_gpu_radix_wall_ms": gpu_wall_ms[2],
            "custom_gpu_radix_hw_ms": gpu_hw_ms[2],
            "custom_gpu_radix_mkeys_per_s": n as f64 / (gpu_wall_ms[2] * 1e-3) / 1e6,
            "cpu_par_sort_ms": cpu_ms[2],
            "cpu_par_sort_mkeys_per_s": n as f64 / (cpu_ms[2] * 1e-3) / 1e6,
            "cpu_threads": threads,
        }));
    }

    // Benchmark CPU exclusive scan (u32) on [4096, 65536, 1M, 16M]
    let mut scan_rows = Vec::new();
    for &n in &[4_096usize, 65_536, 1_048_576, 16_777_216] {
        let mut buf = vec![1u32; n];
        let mut ts = Vec::new();
        for _ in 0..7 {
            buf.fill(1);
            let t0 = Instant::now();
            let mut sum = 0u32;
            for v in &mut buf {
                let c = *v;
                *v = sum;
                sum = sum.wrapping_add(c);
            }
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(sum);
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        let med_ms = ts[3];
        let bw_gbs = (n as f64 * 8.0 / 1e9) / (med_ms * 1e-3);
        scan_rows.push(json!({
            "n": n,
            "cpu_1t_scan_ms": med_ms,
            "cpu_1t_scan_m_per_s": n as f64 / (med_ms * 1e-3) / 1e6,
            "cpu_1t_scan_gb_per_s": bw_gbs,
        }));
    }

    Ok(json!({
        "sort_pairs_u64_u32": sort_rows,
        "scan_u32": scan_rows,
    }))
}
