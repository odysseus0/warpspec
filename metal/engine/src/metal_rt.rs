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

use color_eyre::eyre::{Context, Result, bail, eyre};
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
use crate::msl_trans::{MSL_TRANSLATOR_VERSION, translate_model_to_msl};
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
pub struct PartParams {
    pub base: u64,
    pub count: u64,
    pub cand_cap: u64,
    pub part_bits: u32,
    pub _pad: u32,
}

pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub device_name: String,
    pub has_unified_memory: bool,
    pub max_buffer_len: usize,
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
        Ok(SharedBuffer {
            buf,
            len_bytes: bytes,
            alloc_bytes,
        })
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

    /// Translate (with cache), compile, and create compute pipelines for a generated model.
    /// Returns `(ModelPipelines, shader_build_s)`.
    pub fn compile_model_pipelines(
        &self,
        model_src: &str,
        model_hash: &str,
    ) -> Result<(ModelPipelines, f64)> {
        let sg = SignpostGuard::begin(Phase::ShaderBuild, 0, model_src.len() as u64);
        let t0 = Instant::now();

        let key = sha256_hex(&[
            MSL_TRANSLATOR_VERSION.as_bytes(),
            b"\0",
            model_hash.as_bytes(),
        ]);
        let dir = cache_dir()?.join("shaders").join(&key[..32]);
        let msl_path = dir.join("model.metal");

        let msl_src = if msl_path.is_file() {
            fs::read_to_string(&msl_path)
                .wrap_err_with(|| format!("reading cached MSL {}", msl_path.display()))?
        } else {
            let generated = translate_model_to_msl(model_src)?;
            fs::create_dir_all(&dir)?;
            let tmp = dir.join(format!("model.{}.metal", std::process::id()));
            fs::write(&tmp, &generated)?;
            let _ = fs::rename(&tmp, &msl_path);
            generated
        };

        let dev_tag = sha256_hex(&[self.device_name.as_bytes(), b"\0msl31"]);
        let archive_path = dir.join(format!("arch-{}.binarchive", &dev_tag[..12]));
        let archive_state = self.open_or_create_archive(&archive_path);
        let lib = self.compile_library_source(&msl_src)?;

        let arch_ref = archive_state.as_ref().map(|(a, _)| a.as_ref());
        let fn_names = [
            "metal_fp_kernel",
            "metal_expand_bench_kernel",
            "metal_expand_emit_kernel",
            "metal_part_count_kernel",
            "metal_part_scatter_kernel",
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
        let part_count_pipe =
            self.build_pipeline(lib.as_ref(), "metal_part_count_kernel", arch_ref)?;
        let part_scatter_pipe =
            self.build_pipeline(lib.as_ref(), "metal_part_scatter_kernel", arch_ref)?;

        let build_s = t0.elapsed().as_secs_f64();
        sg.finish(msl_src.len() as u64);

        Ok((
            ModelPipelines {
                fp_pipe,
                expand_bench_pipe,
                expand_emit_pipe,
                part_count_pipe,
                part_scatter_pipe,
                msl_path,
            },
            build_s,
        ))
    }

    /// Pre-translate and pre-compile shader binary archive for `metal-build`.
    pub fn precompile_model_shader(&self, model_src: &str, model_hash: &str) -> Result<()> {
        let key = sha256_hex(&[
            MSL_TRANSLATOR_VERSION.as_bytes(),
            b"\0",
            model_hash.as_bytes(),
        ]);
        let dir = cache_dir()?.join("shaders").join(&key[..32]);
        let msl_path = dir.join("model.metal");
        let dev_tag = sha256_hex(&[self.device_name.as_bytes(), b"\0msl31"]);
        let archive_path = dir.join(format!("arch-{}.binarchive", &dev_tag[..12]));
        if msl_path.is_file() && archive_path.is_file() {
            return Ok(());
        }
        let _ = self.compile_model_pipelines(model_src, model_hash)?;
        Ok(())
    }

    pub fn compile_utility_pipelines(&self) -> Result<UtilityPipelines> {
        let lib = self.compile_library_source(UTILITY_MSL)?;
        let noop_pipe = self.build_pipeline(lib.as_ref(), "util_noop_kernel", None)?;
        let rand_read_pipe = self.build_pipeline(lib.as_ref(), "util_rand_read_kernel", None)?;
        let rand_write_pipe = self.build_pipeline(lib.as_ref(), "util_rand_write_kernel", None)?;
        let radix_hist_pipe = self.build_pipeline(lib.as_ref(), "util_radix_hist_kernel", None)?;
        let radix_scatter_pipe =
            self.build_pipeline(lib.as_ref(), "util_radix_scatter_kernel", None)?;
        let mlx_mb_sort_pipe = self.build_pipeline(lib.as_ref(), "mlx_mb_block_sort", None)?;
        let mlx_mb_part_pipe =
            self.build_pipeline(lib.as_ref(), "mlx_mb_block_partition", None)?;
        let mlx_mb_merge_pipe = self.build_pipeline(lib.as_ref(), "mlx_mb_block_merge", None)?;
        Ok(UtilityPipelines {
            noop_pipe,
            rand_read_pipe,
            rand_write_pipe,
            radix_hist_pipe,
            radix_scatter_pipe,
            mlx_mb_sort_pipe,
            mlx_mb_part_pipe,
            mlx_mb_merge_pipe,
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

    /// Single-command-buffer GPU multi-block merge sort of `(uint64_t key, uint32_t idx)` pairs,
    /// adopted from Apple MLX (`sort.h`, `bn256_tn4`).
    /// Reads unsorted `keys_in[0..n]`, writes sorted keys + original indices into either
    /// `(keys_a, vals_a)` (returns `false`) or `(keys_b, vals_b)` (returns `true`), plus GPU time in ms.
    /// `part_buf` must hold at least `(n.div_ceil(1024) + 1) * 4` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_merge_sort_pairs(
        &self,
        util: &UtilityPipelines,
        keys_in: &SharedBuffer,
        keys_a: &SharedBuffer,
        vals_a: &SharedBuffer,
        keys_b: &SharedBuffer,
        vals_b: &SharedBuffer,
        part_buf: &SharedBuffer,
        n: usize,
    ) -> Result<(bool, f64)> {
        if n == 0 {
            return Ok((false, 0.0));
        }
        const BLOCK_ELEMS: usize = 1024;
        const TG_SIZE: usize = 256;
        let n_blocks = n.div_ceil(BLOCK_ELEMS).max(1);

        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| eyre!("failed to create MTLCommandBuffer"))?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| eyre!("failed to create MTLComputeCommandEncoder"))?;

        let p0 = MlxMergeParams {
            n: n as i32,
            merge_tiles: 1,
            n_blocks: n_blocks as i32,
            _pad: 0,
        };
        enc.setComputePipelineState(util.mlx_mb_sort_pipe.as_ref());
        unsafe {
            bind_buffer(enc.as_ref(), keys_in, 0, 0);
            bind_buffer(enc.as_ref(), keys_a, 0, 1);
            bind_buffer(enc.as_ref(), vals_a, 0, 2);
            bind_bytes(enc.as_ref(), &p0, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: n_blocks, height: 1, depth: 1 },
            MTLSize { width: TG_SIZE, height: 1, depth: 1 },
        );

        let mut ping = false; // false => current sorted runs are in (keys_a, vals_a)
        let mut merge_tiles = 2usize;
        let part_tg = (n_blocks + 1).min(1024).next_power_of_two().min(1024).max(32);
        while (merge_tiles >> 1) < n_blocks {
            let (cur_k, cur_v, nxt_k, nxt_v) = if !ping {
                (keys_a, vals_a, keys_b, vals_b)
            } else {
                (keys_b, vals_b, keys_a, vals_a)
            };
            let pm = MlxMergeParams {
                n: n as i32,
                merge_tiles: merge_tiles as i32,
                n_blocks: n_blocks as i32,
                _pad: 0,
            };

            enc.setComputePipelineState(util.mlx_mb_part_pipe.as_ref());
            unsafe {
                bind_buffer(enc.as_ref(), part_buf, 0, 0);
                bind_buffer(enc.as_ref(), cur_k, 0, 1);
                bind_bytes(enc.as_ref(), &pm, 2);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: part_tg, height: 1, depth: 1 },
            );

            enc.setComputePipelineState(util.mlx_mb_merge_pipe.as_ref());
            unsafe {
                bind_buffer(enc.as_ref(), part_buf, 0, 0);
                bind_buffer(enc.as_ref(), cur_k, 0, 1);
                bind_buffer(enc.as_ref(), cur_v, 0, 2);
                bind_buffer(enc.as_ref(), nxt_k, 0, 3);
                bind_buffer(enc.as_ref(), nxt_v, 0, 4);
                bind_bytes(enc.as_ref(), &pm, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: n_blocks, height: 1, depth: 1 },
                MTLSize { width: TG_SIZE, height: 1, depth: 1 },
            );

            ping = !ping;
            merge_tiles <<= 1;
        }

        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Self::check_cmd_buf(cb.as_ref())?;
        let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()).max(0.0) * 1e3;
        Ok((ping, gpu_ms))
    }
}

pub struct SharedBuffer {
    pub buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub len_bytes: usize,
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

    #[inline]
    pub fn zero_bytes(&mut self, bytes: usize) {
        let n = bytes.min(self.alloc_bytes);
        unsafe { std::ptr::write_bytes(self.ptr() as *mut u8, 0, n) };
    }
}

pub struct ModelPipelines {
    pub fp_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub expand_bench_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub expand_emit_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub part_count_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub part_scatter_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub msl_path: PathBuf,
}

pub struct UtilityPipelines {
    pub noop_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rand_read_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rand_write_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub radix_hist_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub radix_scatter_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub mlx_mb_sort_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub mlx_mb_part_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub mlx_mb_merge_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RandRwParams {
    pub cap: u64,
    pub ops_per_thread: u32,
    pub seed: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RadixPassParams {
    pub n: u32,
    pub shift: u32,
    pub num_blocks: u32,
    pub elems_per_block: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MlxMergeParams {
    pub n: i32,
    pub merge_tiles: i32,
    pub n_blocks: i32,
    pub _pad: i32,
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

const UTILITY_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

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

static inline uint64_t fast_mod(uint64_t h, uint64_t cap) {
    uint64_t hi = h >> 32;
    uint64_t lo = hi * cap;
    uint64_t mh = mulhi(hi, cap);
    return (mh << 32) | (lo >> 32);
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
        uint64_t idx = fast_mod(h, p.cap);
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
        uint64_t idx = fast_mod(h, p.cap);
        buf[idx] = h | 1ULL;
        h = splitmix(h);
    }
}

// ---------------------------------------------------------------------------
// 4-bit (16-bin) strictly stable LSD Radix Sort kernels for (uint64_t key, uint32_t val) pairs
// Each threadgroup of 256 threads processes `elems_per_block` consecutive elements in
// lockstep rounds of 256, using simdgroup + threadgroup prefix sums for 100% stable,
// atomic-free scattering.
// ---------------------------------------------------------------------------
struct RadixPassParams {
    uint32_t n;
    uint32_t shift;
    uint32_t num_blocks;
    uint32_t elems_per_block;
};

kernel void util_radix_hist_kernel(
    device const uint64_t* keys [[buffer(0)]],
    device uint32_t* block_hists [[buffer(1)]], // layout: [bin * num_blocks + block_id], 16 bins
    constant RadixPassParams& p [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup atomic_uint hist[16];
    if (lid < 16u) {
        atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t start = bid * p.elems_per_block;
    uint32_t end = min(start + p.elems_per_block, p.n);
    for (uint32_t i = start + lid; i < end; i += tg_size) {
        uint32_t digit = uint32_t((keys[i] >> p.shift) & 0xFULL);
        atomic_fetch_add_explicit(&hist[digit], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 16u) {
        block_hists[lid * p.num_blocks + bid] = atomic_load_explicit(&hist[lid], memory_order_relaxed);
    }
}

kernel void util_radix_scatter_kernel(
    device const uint64_t* keys_in [[buffer(0)]],
    device const uint32_t* vals_in [[buffer(1)]],
    device uint64_t* keys_out [[buffer(2)]],
    device uint32_t* vals_out [[buffer(3)]],
    device const uint32_t* block_offsets [[buffer(4)]], // exclusive prefix sum over [bin * num_blocks + bid]
    constant RadixPassParams& p [[buffer(5)]],
    uint lid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    // Assumes tg_size == 256 (8 simdgroups of 32)
    threadgroup uint32_t bin_base[16];
    threadgroup uint32_t sg_totals[8][16];
    if (lid < 16u) {
        bin_base[lid] = block_offsets[lid * p.num_blocks + bid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t start = bid * p.elems_per_block;
    uint32_t end = min(start + p.elems_per_block, p.n);
    uint32_t n_sg = (tg_size + 31u) / 32u;

    for (uint32_t base = start; base < end; base += tg_size) {
        uint32_t idx = base + lid;
        bool valid = idx < end;
        uint64_t k = valid ? keys_in[idx] : 0ULL;
        uint32_t v = valid ? vals_in[idx] : 0u;
        uint32_t digit = valid ? uint32_t((k >> p.shift) & 0xFULL) : 16u;

        uint32_t my_in_sg_rank = 0u;
        for (uint32_t b = 0u; b < 16u; b++) {
            uint32_t m = (digit == b) ? 1u : 0u;
            uint32_t excl = simd_prefix_exclusive_sum(m);
            uint32_t tot = simd_sum(m);
            if (digit == b) {
                my_in_sg_rank = excl;
            }
            if (simd_lane == 0u) {
                sg_totals[simd_id][b] = tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            uint32_t prior_sg = 0u;
            for (uint32_t s = 0u; s < simd_id; s++) {
                prior_sg += sg_totals[s][digit];
            }
            uint32_t dst = bin_base[digit] + prior_sg + my_in_sg_rank;
            keys_out[dst] = k;
            vals_out[dst] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < 16u) {
            uint32_t round_sum = 0u;
            for (uint32_t s = 0u; s < n_sg; s++) {
                round_sum += sg_totals[s][lid];
            }
            bin_base[lid] += round_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// Adopted from Apple MLX (MIT License, Copyright © 2023-2024 Apple Inc.,
// mlx/backend/metal/kernels/sort.h, CUB-derived multi-block merge sort).
// Instantiated for (uint64_t key, uint32_t idx) pairs with BLOCK_THREADS=256,
// N_PER_THREAD=4 (N_PER_BLOCK=1024), matching MLX's sort_mbsort_uint64_uint32_bn256_tn4.
// ---------------------------------------------------------------------------
struct MlxMergeParams {
    int n;
    int merge_tiles;
    int n_blocks;
    int _pad;
};

constant constexpr short MLX_BT = 256;
constant constexpr short MLX_NT = 4;
constant constexpr short MLX_NB = MLX_BT * MLX_NT; // 1024

static inline short mlx_tg_merge_partition(
    const threadgroup uint64_t* As,
    const threadgroup uint64_t* Bs,
    short A_sz,
    short B_sz,
    short sort_md
) {
    short A_st = max(short(0), short(sort_md - B_sz));
    short A_ed = min(sort_md, A_sz);
    while (A_st < A_ed) {
        short md = A_st + (A_ed - A_st) / 2;
        uint64_t a = As[md];
        uint64_t b = Bs[sort_md - 1 - md];
        if (b < a) {
            A_ed = md;
        } else {
            A_st = md + 1;
        }
    }
    return A_ed;
}

static inline int mlx_dev_merge_partition(
    const device uint64_t* As,
    const device uint64_t* Bs,
    int A_sz,
    int B_sz,
    int sort_md
) {
    int A_st = max(0, sort_md - B_sz);
    int A_ed = min(sort_md, A_sz);
    while (A_st < A_ed) {
        int md = A_st + (A_ed - A_st) / 2;
        uint64_t a = As[md];
        uint64_t b = Bs[sort_md - 1 - md];
        if (b < a) {
            A_ed = md;
        } else {
            A_st = md + 1;
        }
    }
    return A_ed;
}

static inline void mlx_tg_merge_step(
    const threadgroup uint64_t* As,
    const threadgroup uint64_t* Bs,
    const threadgroup uint32_t* As_idx,
    const threadgroup uint32_t* Bs_idx,
    short A_sz,
    short B_sz,
    thread uint64_t (&vals)[MLX_NT],
    thread uint32_t (&idxs)[MLX_NT]
) {
    short a_idx = 0;
    short b_idx = 0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < MLX_NT; ++i) {
        uint64_t a = (a_idx < A_sz) ? As[a_idx] : ~0ULL;
        uint64_t b = (b_idx < B_sz) ? Bs[b_idx] : ~0ULL;
        bool pred = (b_idx < B_sz) && (a_idx >= A_sz || (b < a));
        vals[i] = pred ? b : a;
        idxs[i] = pred ? Bs_idx[b_idx] : As_idx[a_idx];
        b_idx += short(pred);
        a_idx += short(!pred);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mlx_mb_block_sort(
    const device uint64_t* inp [[buffer(0)]],
    device uint64_t* out_vals [[buffer(1)]],
    device uint32_t* out_idxs [[buffer(2)]],
    constant MlxMergeParams& p [[buffer(3)]],
    uint tid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup uint64_t tgp_vals[MLX_NB];
    threadgroup uint32_t tgp_idxs[MLX_NB];
    int base_idx = int(tid) * int(MLX_NB);

    for (short i = short(lid); i < MLX_NB; i += MLX_BT) {
        int idx = base_idx + int(i);
        tgp_vals[i] = (idx < p.n) ? inp[idx] : ~0ULL;
        tgp_idxs[i] = uint32_t(idx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int t_off = int(lid) * int(MLX_NT);
    uint64_t thread_vals[MLX_NT];
    uint32_t thread_idxs[MLX_NT];
    #pragma clang loop unroll(full)
    for (int i = 0; i < MLX_NT; ++i) {
        thread_vals[i] = tgp_vals[t_off + i];
        thread_idxs[i] = tgp_idxs[t_off + i];
    }

    // Odd-even thread sort (N_PER_THREAD = 4)
    #pragma clang loop unroll(full)
    for (short i = 0; i < MLX_NT; ++i) {
        #pragma clang loop unroll(full)
        for (short j = i & 1; j < MLX_NT - 1; j += 2) {
            if (thread_vals[j + 1] < thread_vals[j]) {
                uint64_t tv = thread_vals[j + 1]; thread_vals[j + 1] = thread_vals[j]; thread_vals[j] = tv;
                uint32_t ti = thread_idxs[j + 1]; thread_idxs[j + 1] = thread_idxs[j]; thread_idxs[j] = ti;
            }
        }
    }

    for (int merge_threads = 2; merge_threads <= MLX_BT; merge_threads *= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < MLX_NT; ++i) {
            tgp_vals[t_off + i] = thread_vals[i];
            tgp_idxs[t_off + i] = thread_idxs[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int merge_group = int(lid) / merge_threads;
        int merge_lane = int(lid) % merge_threads;
        int sort_sz = int(MLX_NT) * merge_threads;
        int sort_st = sort_sz * merge_group;
        int A_st = sort_st;
        int B_st = sort_st + sort_sz / 2;
        short A_sz = short(sort_sz / 2);
        short B_sz = short(sort_sz / 2);
        short sort_md = short(int(MLX_NT) * merge_lane);
        short part = mlx_tg_merge_partition(tgp_vals + A_st, tgp_vals + B_st, A_sz, B_sz, sort_md);
        mlx_tg_merge_step(
            tgp_vals + A_st + part,
            tgp_vals + B_st + (sort_md - part),
            tgp_idxs + A_st + part,
            tgp_idxs + B_st + (sort_md - part),
            short(A_sz - part),
            short(B_sz - (sort_md - part)),
            thread_vals,
            thread_idxs
        );
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int i = 0; i < MLX_NT; ++i) {
        tgp_vals[t_off + i] = thread_vals[i];
        tgp_idxs[t_off + i] = thread_idxs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(lid); i < int(MLX_NB); i += int(MLX_BT)) {
        int idx = base_idx + i;
        if (idx < p.n) {
            out_vals[idx] = tgp_vals[i];
            out_idxs[idx] = tgp_idxs[i];
        }
    }
}

kernel void mlx_mb_block_partition(
    device uint32_t* block_partitions [[buffer(0)]],
    const device uint64_t* dev_vals [[buffer(1)]],
    constant MlxMergeParams& p [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    for (int i = int(lid); i <= p.n_blocks; i += int(tg_size)) {
        int merge_group = i / p.merge_tiles;
        int merge_lane = i % p.merge_tiles;
        int sort_sz = int(MLX_NB) * p.merge_tiles;
        int sort_st = sort_sz * merge_group;
        int A_st = min(p.n, sort_st);
        int A_ed = min(p.n, sort_st + sort_sz / 2);
        int B_st = A_ed;
        int B_ed = min(p.n, B_st + sort_sz / 2);
        int partition_at = min(B_ed - A_st, int(MLX_NB) * merge_lane);
        int part = mlx_dev_merge_partition(dev_vals + A_st, dev_vals + B_st, A_ed - A_st, B_ed - B_st, partition_at);
        block_partitions[i] = uint32_t(A_st + part);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mlx_mb_block_merge(
    const device uint32_t* block_partitions [[buffer(0)]],
    const device uint64_t* dev_vals_in [[buffer(1)]],
    const device uint32_t* dev_idxs_in [[buffer(2)]],
    device uint64_t* dev_vals_out [[buffer(3)]],
    device uint32_t* dev_idxs_out [[buffer(4)]],
    constant MlxMergeParams& p [[buffer(5)]],
    uint tid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    int block_idx = int(tid);
    int merge_group = block_idx / p.merge_tiles;
    int sort_sz = int(MLX_NB) * p.merge_tiles;
    int sort_st = sort_sz * merge_group;
    int sort_md = int(MLX_NB) * block_idx - sort_st;

    int A_st = int(block_partitions[block_idx]);
    int A_ed = int(block_partitions[block_idx + 1]);
    int B_st = min(p.n, 2 * sort_st + sort_sz / 2 + sort_md - A_st);
    int B_ed = min(p.n, 2 * sort_st + sort_sz / 2 + sort_md + int(MLX_NB) - A_ed);

    if ((block_idx % p.merge_tiles) == p.merge_tiles - 1) {
        A_ed = min(p.n, sort_st + sort_sz / 2);
        B_ed = min(p.n, sort_st + sort_sz);
    }

    int A_sz = A_ed - A_st;
    int B_sz = B_ed - B_st;

    uint64_t thread_vals[MLX_NT];
    uint32_t thread_idxs[MLX_NT];
    #pragma clang loop unroll(full)
    for (int i = 0; i < MLX_NT; ++i) {
        int idx = int(MLX_BT) * i + int(lid);
        if (idx < (A_sz + B_sz)) {
            thread_vals[i] = (idx < A_sz) ? dev_vals_in[A_st + idx] : dev_vals_in[B_st + idx - A_sz];
            thread_idxs[i] = (idx < A_sz) ? dev_idxs_in[A_st + idx] : dev_idxs_in[B_st + idx - A_sz];
        } else {
            thread_vals[i] = ~0ULL;
            thread_idxs[i] = 0u;
        }
    }

    threadgroup uint64_t tgp_vals[MLX_NB];
    threadgroup uint32_t tgp_idxs[MLX_NB];
    #pragma clang loop unroll(full)
    for (int i = 0; i < MLX_NT; ++i) {
        int idx = int(MLX_BT) * i + int(lid);
        tgp_vals[idx] = thread_vals[i];
        tgp_idxs[idx] = thread_idxs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    short sort_md_local = short(min(A_sz + B_sz, int(MLX_NT) * int(lid)));
    short A_st_local = mlx_tg_merge_partition(tgp_vals, tgp_vals + A_sz, short(A_sz), short(B_sz), sort_md_local);
    short B_st_local = short(sort_md_local - A_st_local);
    mlx_tg_merge_step(
        tgp_vals + A_st_local,
        tgp_vals + A_sz + B_st_local,
        tgp_idxs + A_st_local,
        tgp_idxs + A_sz + B_st_local,
        short(A_sz - A_st_local),
        short(B_sz - B_st_local),
        thread_vals,
        thread_idxs
    );

    threadgroup_barrier(mem_flags::mem_threadgroup);
    int t_off = int(lid) * int(MLX_NT);
    #pragma clang loop unroll(full)
    for (int i = 0; i < MLX_NT; ++i) {
        tgp_vals[t_off + i] = thread_vals[i];
        tgp_idxs[t_off + i] = thread_idxs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base_idx = block_idx * int(MLX_NB);
    for (int i = int(lid); i < int(MLX_NB); i += int(MLX_BT)) {
        int idx = base_idx + i;
        if (idx < p.n) {
            dev_vals_out[idx] = tgp_vals[i];
            dev_idxs_out[idx] = tgp_idxs[i];
        }
    }
}
"#;
