//! Metal runtime wrapper built on `objc2-metal` (Apple Silicon unified memory).
//!
//! Provides:
//! - `MetalContext` (`MTLCreateSystemDefaultDevice`, command queue, device properties)
//! - `SharedBuffer` (zero-copy `MTLStorageModeShared` buffer supporting >4 GB with 64-bit indexing)
//! - `ModelPipelines` (content-addressed MSL translation + `MTLBinaryArchive` disk cache)
//! - `UtilityPipelines` (microbenchmark & GPU radix-sort/scan kernels)

use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use color_eyre::eyre::{Result, bail, eyre};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLBuffer, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineDescriptor, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion, MTLLibrary, MTLPipelineOption,
    MTLResourceOptions, MTLSize,
};

use crate::model_abi::{cache_dir, sha256_hex};
use crate::msl_trans::translate_model_to_msl;
use crate::profiler::{Phase, SignpostGuard};

/// Threadgroup statistics emitted by GPU expand kernels (`struct TgStats` in MSL).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct TgStats {
    pub gen_all: u64,
    pub gen_in: u64,
    pub extra_u64: u64,
    pub err_and_extra: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FpParams {
    pub count: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawBenchParams {
    pub base: u64,
    pub count: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExpandParams {
    pub base: u64,
    pub count: u64,
    pub cand_cap: u64,
    pub table_cap: u64,
    pub filter_mode: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SetFilterParams {
    pub count: u64,
    pub table_cap: u64,
}

pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub device_name: String,
    pub has_unified_memory: bool,
    pub max_buffer_len: usize,
    pub recommended_max_working_set: u64,
    pub validation_active: bool,
}

impl MetalContext {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| eyre!("MTLCreateSystemDefaultDevice returned nil (no Metal GPU)"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| eyre!("failed to create MTLCommandQueue"))?;
        let device_name = device.name().to_string();
        let has_unified_memory = device.hasUnifiedMemory();
        let max_buffer_len = device.maxBufferLength();
        let recommended_max_working_set = device.recommendedMaxWorkingSetSize();
        let validation_active = std::env::var("MTL_SHADER_VALIDATION")
            .ok()
            .is_some_and(|v| v != "0" && !v.is_empty())
            || std::env::var("MTL_DEBUG_LAYER")
                .ok()
                .is_some_and(|v| v != "0" && !v.is_empty());

        Ok(Self {
            device,
            queue,
            device_name,
            has_unified_memory,
            max_buffer_len,
            recommended_max_working_set,
            validation_active,
        })
    }

    /// Allocates a zero-initialized `StorageModeShared` buffer of `bytes` (at least 64 bytes).
    pub fn alloc_shared(&self, bytes: usize) -> Result<SharedBuffer> {
        let alloc_bytes = bytes.max(64);
        if alloc_bytes > self.max_buffer_len {
            bail!(
                "requested shared Metal buffer of {} bytes exceeds device maxBufferLength ({} bytes)",
                alloc_bytes,
                self.max_buffer_len
            );
        }
        let buf = self
            .device
            .newBufferWithLength_options(alloc_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                eyre!(
                    "Metal newBufferWithLength({alloc_bytes} bytes, StorageModeShared) failed (out of memory)"
                )
            })?;
        Ok(SharedBuffer { buf, alloc_bytes })
    }

    pub fn compile_library_source(&self, msl_src: &str) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let src_ns = NSString::from_str(msl_src);
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        self.device
            .newLibraryWithSource_options_error(&src_ns, Some(&opts))
            .map_err(|e| eyre!("Metal shader compilation failed: {e}"))
    }

    fn build_pipeline(
        &self,
        lib: &ProtocolObject<dyn MTLLibrary>,
        fn_name: &str,
        archive: Option<&ProtocolObject<dyn MTLBinaryArchive>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let name_ns = NSString::from_str(fn_name);
        let func = lib
            .newFunctionWithName(&name_ns)
            .ok_or_else(|| eyre!("Metal kernel function {fn_name:?} not found in library"))?;

        let desc = MTLComputePipelineDescriptor::new();
        desc.setComputeFunction(Some(&func));
        if let Some(arch) = archive {
            let arr = NSArray::from_slice(&[arch]);
            desc.setBinaryArchives(Some(&arr));
        }

        self.device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|e| eyre!("creating compute pipeline {fn_name:?} failed: {e}"))
    }

    fn open_or_create_archive(
        &self,
        archive_path: &PathBuf,
    ) -> Option<(Retained<ProtocolObject<dyn MTLBinaryArchive>>, bool)> {
        if self.validation_active {
            // Never load/store cached binary archives when shader validation is active
            return None;
        }
        let desc = MTLBinaryArchiveDescriptor::new();
        if archive_path.is_file() {
            let path_ns = NSString::from_str(archive_path.to_str()?);
            let url = NSURL::fileURLWithPath(&path_ns);
            desc.setUrl(Some(&url));
            if let Ok(arch) = self.device.newBinaryArchiveWithDescriptor_error(&desc) {
                return Some((arch, true));
            }
            // Corrupt/stale archive: fall back to fresh archive
            desc.setUrl(None);
        }
        self.device
            .newBinaryArchiveWithDescriptor_error(&desc)
            .ok()
            .map(|a| (a, false))
    }

    fn save_archive(
        &self,
        arch: &ProtocolObject<dyn MTLBinaryArchive>,
        lib: &ProtocolObject<dyn MTLLibrary>,
        fn_names: &[&str],
        archive_path: &PathBuf,
    ) {
        for &fn_name in fn_names {
            let name_ns = NSString::from_str(fn_name);
            let Some(func) = lib.newFunctionWithName(&name_ns) else {
                continue;
            };
            let desc = MTLComputePipelineDescriptor::new();
            desc.setComputeFunction(Some(&func));
            let _ = arch.addComputePipelineFunctionsWithDescriptor_error(&desc);
        }
        if let Some(parent) = archive_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp_path = archive_path.with_extension(format!("tmp.{}", std::process::id()));
        if let Some(s) = tmp_path.to_str() {
            let path_ns = NSString::from_str(s);
            let url = NSURL::fileURLWithPath(&path_ns);
            if arch.serializeToURL_error(&url).is_ok() {
                let _ = fs::rename(&tmp_path, archive_path);
            } else {
                let _ = fs::remove_file(&tmp_path);
            }
        }
    }

    /// Translate, compile, and create compute pipelines for a generated model.
    /// Binary archive is keyed on the exact SHA-256 of the emitted MSL source + device name, so
    /// any change to the model, translator, or `RO_FILTER_MSL` invalidates the cache automatically.
    /// Returns `(ModelPipelines, shader_build_s)`.
    pub fn compile_model_pipelines(
        &self,
        model_src: &str,
        _model_hash: &str,
    ) -> Result<(ModelPipelines, f64)> {
        let sg = SignpostGuard::begin(Phase::ShaderBuild, 0, model_src.len() as u64);
        let t0 = Instant::now();

        let msl_src = translate_model_to_msl(model_src)?;
        let key = sha256_hex(&[msl_src.as_bytes()]);
        let dir = cache_dir()?.join("shaders").join(&key[..32]);
        let msl_path = dir.join("model.metal");
        if !msl_path.is_file() {
            let _ = fs::create_dir_all(&dir);
            let tmp = dir.join(format!("model.{}.metal", std::process::id()));
            if fs::write(&tmp, &msl_src).is_ok() {
                let _ = fs::rename(&tmp, &msl_path);
            }
        }

        let dev_tag = sha256_hex(&[self.device_name.as_bytes(), b"\0msl31"]);
        let archive_path = dir.join(format!("arch-{}.binarchive", &dev_tag[..12]));
        let archive_state = self.open_or_create_archive(&archive_path);
        let lib = self.compile_library_source(&msl_src)?;

        let arch_ref = archive_state.as_ref().map(|(a, _)| a.as_ref());
        let fn_names = [
            "metal_fp_kernel",
            "metal_expand_bench_kernel",
            "metal_expand_emit_kernel",
        ];

        // If archive was newly created, populate & serialize it so future runs skip GPU backend codegen
        if let Some((ref arch, false)) = archive_state {
            self.save_archive(arch.as_ref(), lib.as_ref(), &fn_names, &archive_path);
        }

        let fp_pipe = self.build_pipeline(lib.as_ref(), "metal_fp_kernel", arch_ref)?;
        let expand_bench_pipe =
            self.build_pipeline(lib.as_ref(), "metal_expand_bench_kernel", arch_ref)?;
        let expand_emit_pipe =
            self.build_pipeline(lib.as_ref(), "metal_expand_emit_kernel", arch_ref)?;

        let build_s = t0.elapsed().as_secs_f64();
        sg.finish(msl_src.len() as u64);

        Ok((
            ModelPipelines {
                fp_pipe,
                expand_bench_pipe,
                expand_emit_pipe,
            },
            build_s,
        ))
    }

    /// Pre-translate and pre-compile shader binary archive for `metal-build`.
    pub fn precompile_model_shader(&self, model_src: &str, model_hash: &str) -> Result<()> {
        let msl_src = translate_model_to_msl(model_src)?;
        let key = sha256_hex(&[msl_src.as_bytes()]);
        let dir = cache_dir()?.join("shaders").join(&key[..32]);
        let dev_tag = sha256_hex(&[self.device_name.as_bytes(), b"\0msl31"]);
        let archive_path = dir.join(format!("arch-{}.binarchive", &dev_tag[..12]));
        if archive_path.is_file() {
            return Ok(());
        }
        let _ = self.compile_model_pipelines(model_src, model_hash)?;
        Ok(())
    }

    pub fn compile_utility_pipelines(&self) -> Result<UtilityPipelines> {
        let msl_src = format!(
            "#include <metal_stdlib>\nusing namespace metal;\n{RO_FILTER_MSL}\n{UTILITY_MSL}"
        );
        let key = sha256_hex(&[
            b"util-v2\0",
            self.device_name.as_bytes(),
            b"\0",
            msl_src.as_bytes(),
        ]);
        let archive_path = cache_dir()?
            .join("shaders")
            .join("util")
            .join(format!("{}.binarchive", &key[..24]));
        let archive_state = self.open_or_create_archive(&archive_path);
        let lib = self.compile_library_source(&msl_src)?;
        let arch_ref = archive_state.as_ref().map(|(a, _)| a.as_ref());
        let fn_names = [
            "util_noop_kernel",
            "util_rand_read_kernel",
            "util_rand_write_kernel",
            "util_set_ro_filter_kernel",
        ];
        if let Some((ref arch, false)) = archive_state {
            self.save_archive(arch.as_ref(), lib.as_ref(), &fn_names, &archive_path);
        }

        let noop_pipe = self.build_pipeline(lib.as_ref(), "util_noop_kernel", arch_ref)?;
        let rand_read_pipe =
            self.build_pipeline(lib.as_ref(), "util_rand_read_kernel", arch_ref)?;
        let rand_write_pipe =
            self.build_pipeline(lib.as_ref(), "util_rand_write_kernel", arch_ref)?;
        let set_ro_filter_pipe =
            self.build_pipeline(lib.as_ref(), "util_set_ro_filter_kernel", arch_ref)?;
        Ok(UtilityPipelines {
            noop_pipe,
            rand_read_pipe,
            rand_write_pipe,
            set_ro_filter_pipe,
        })
    }

    pub fn check_cmd_buf(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
        if cb.status() == MTLCommandBufferStatus::Error {
            if let Some(err) = cb.error() {
                bail!("Metal command buffer error: {err}");
            }
            bail!("Metal command buffer failed with unknown error");
        }
        Ok(())
    }

    pub fn dispatch_1d_sync(
        &self,
        pipe: &ProtocolObject<dyn MTLComputePipelineState>,
        n_threads: usize,
        tg_size: usize,
        bind: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    ) -> Result<f64> {
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| eyre!("failed to create MTLCommandBuffer"))?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| eyre!("failed to create MTLComputeCommandEncoder"))?;
        enc.setComputePipelineState(pipe);
        bind(enc.as_ref());
        let max_tg = pipe.maxTotalThreadsPerThreadgroup().min(tg_size).max(1);
        let grid = MTLSize {
            width: n_threads.max(1),
            height: 1,
            depth: 1,
        };
        let tg = MTLSize {
            width: max_tg.min(n_threads.max(1)),
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Self::check_cmd_buf(cb.as_ref())?;
        let gpu_s = (cb.GPUEndTime() - cb.GPUStartTime()).max(0.0);
        Ok(gpu_s)
    }

    pub fn dispatch_threadgroups_sync(
        &self,
        pipe: &ProtocolObject<dyn MTLComputePipelineState>,
        n_tgs: usize,
        tg_size: usize,
        bind: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    ) -> Result<f64> {
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| eyre!("failed to create MTLCommandBuffer"))?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| eyre!("failed to create MTLComputeCommandEncoder"))?;
        enc.setComputePipelineState(pipe);
        bind(enc.as_ref());
        let grid_tgs = MTLSize {
            width: n_tgs.max(1),
            height: 1,
            depth: 1,
        };
        let tg = MTLSize {
            width: tg_size.max(1),
            height: 1,
            depth: 1,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid_tgs, tg);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Self::check_cmd_buf(cb.as_ref())?;
        let gpu_s = (cb.GPUEndTime() - cb.GPUStartTime()).max(0.0);
        Ok(gpu_s)
    }

    /// Submits a compute command buffer asynchronously without waiting (for GPU/CPU pipelining).
    pub fn dispatch_threadgroups_async(
        &self,
        pipe: &ProtocolObject<dyn MTLComputePipelineState>,
        n_tgs: usize,
        tg_size: usize,
        bind: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| eyre!("failed to create MTLCommandBuffer"))?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| eyre!("failed to create MTLComputeCommandEncoder"))?;
        enc.setComputePipelineState(pipe);
        bind(enc.as_ref());
        let grid_tgs = MTLSize {
            width: n_tgs.max(1),
            height: 1,
            depth: 1,
        };
        let tg = MTLSize {
            width: tg_size.max(1),
            height: 1,
            depth: 1,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid_tgs, tg);
        enc.endEncoding();
        cb.commit();
        Ok(cb)
    }
}

pub struct SharedBuffer {
    pub buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub alloc_bytes: usize,
}

unsafe impl Send for SharedBuffer {}
unsafe impl Sync for SharedBuffer {}

impl SharedBuffer {
    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        self.buf.as_ref()
    }

    #[inline]
    pub fn ptr(&self) -> *mut c_void {
        self.buf.contents().as_ptr()
    }

    #[inline]
    pub fn as_slice<T>(&self, count: usize) -> &[T] {
        assert!(count * size_of::<T>() <= self.alloc_bytes);
        if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr() as *const T, count) }
        }
    }

    #[inline]
    pub fn as_mut_slice<T>(&mut self, count: usize) -> &mut [T] {
        assert!(count * size_of::<T>() <= self.alloc_bytes);
        if count == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr() as *mut T, count) }
        }
    }

    /// Zero-copy shared atomic view for lock-free concurrent CPU/GPU access (e.g. visited table).
    #[inline]
    pub fn as_atomic_u64_slice(&self, count: usize) -> &[AtomicU64] {
        assert!(count * size_of::<AtomicU64>() <= self.alloc_bytes);
        if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr() as *const AtomicU64, count) }
        }
    }
}

pub struct ModelPipelines {
    pub fp_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub expand_bench_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub expand_emit_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

pub struct UtilityPipelines {
    pub noop_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rand_read_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rand_write_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub set_ro_filter_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RandRwParams {
    pub cap: u64,
    pub ops_per_thread: u32,
    pub seed: u32,
}

pub unsafe fn bind_bytes<T>(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: &T, index: usize) {
    let ptr = NonNull::new(val as *const T as *mut c_void).unwrap();
    unsafe { enc.setBytes_length_atIndex(ptr, size_of::<T>(), index) };
}

pub unsafe fn bind_buffer(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    buf: &SharedBuffer,
    offset: usize,
    index: usize,
) {
    unsafe { enc.setBuffer_offset_atIndex(Some(buf.raw()), offset, index) };
}

/// Single-source read-only visited-table probe shared by `metal_expand_emit_kernel`
/// (`gen-metal-bfs`) and `util_set_ro_filter_kernel` (`metal-set`).
pub const RO_FILTER_MSL: &str = r#"
constant uint32_t MAX_PROBE_RO = 65536u;

static inline uint64_t slot_of_u64(uint64_t fp, uint64_t cap) {
    uint64_t hi = fp >> 32;
    // Exact 128-bit product ((fp >> 32) * cap) >> 32 using 64-bit mulhi + lo
    uint64_t lo = hi * cap;
    uint64_t mh = mulhi(hi, cap);
    return (mh << 32) | (lo >> 32);
}

/// Read-only probe against the shared visited hash table.
/// Returns true ONLY if exact 64-bit key `fp` is observed in the table; returns false on empty slot
/// or probe limit (any uncertainty survives to the exact CPU 64-bit CAS stage).
static inline bool ro_table_contains(device const uint64_t* table, uint64_t cap, uint64_t fp) {
    uint64_t i = slot_of_u64(fp, cap);
    uint32_t probes = (cap < uint64_t(MAX_PROBE_RO)) ? uint32_t(cap) : MAX_PROBE_RO;
    for (uint32_t p = 0; p < probes; p++) {
        uint64_t cur = table[i];
        if (cur == fp) return true;
        if (cur == 0ULL) return false;
        i++;
        if (i == cap) i = 0ULL;
    }
    return false;
}
"#;

const UTILITY_MSL: &str = r#"
kernel void util_noop_kernel(
    device uint32_t* out [[buffer(0)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid == 0u) out[0] = 1u;
}

struct RandRwParams {
    uint64_t cap;
    uint32_t ops_per_thread;
    uint32_t seed;
};

static inline uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

kernel void util_rand_read_kernel(
    device const uint64_t* buf [[buffer(0)]],
    device uint64_t* sink [[buffer(1)]],
    constant RandRwParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint64_t h = splitmix(uint64_t(tid) ^ (uint64_t(p.seed) << 32));
    uint64_t acc = 0ULL;
    for (uint32_t i = 0; i < p.ops_per_thread; i++) {
        uint64_t idx = slot_of_u64(h, p.cap);
        acc ^= buf[idx];
        h = splitmix(h ^ (acc & 1ULL));
    }
    if (acc == 0x123456789ABCDEF0ULL) {
        sink[tid & 255u] = acc;
    }
}

kernel void util_rand_write_kernel(
    device uint64_t* buf [[buffer(0)]],
    constant RandRwParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    uint64_t h = splitmix(uint64_t(tid) ^ (uint64_t(p.seed) << 32));
    for (uint32_t i = 0; i < p.ops_per_thread; i++) {
        uint64_t idx = slot_of_u64(h, p.cap);
        buf[idx] = h | 1ULL;
        h = splitmix(h);
    }
}

struct SetFilterParams {
    uint64_t count;
    uint64_t table_cap;
};

kernel void util_set_ro_filter_kernel(
    device const uint64_t* keys [[buffer(0)]],
    device uint8_t* keep [[buffer(1)]],
    device const uint64_t* visited_table [[buffer(2)]],
    constant SetFilterParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint64_t idx = uint64_t(tid);
    if (idx >= p.count) return;
    keep[idx] = ro_table_contains(visited_table, p.table_cap, keys[idx]) ? 0u : 1u;
}
"#;
