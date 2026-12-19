//! Dynamic cross-version CUDA driver backend for VAMPIRE v2 (`--gpu`).
//!
//! Engineering guarantees:
//! - **Zero compile-time CUDA dependency**: uses POSIX `dlopen`/`dlsym` to load `libcuda.so.1`
//!   at runtime ONLY when `--gpu` is explicitly requested.
//! - **Multi-version CUDA compatibility (CUDA 11 / 12 / 13 & Volta..Blackwell)**:
//!   prefers `libnvrtc.so` JIT compilation targeting the native `sm_XX` CUBIN (or forward-compatible
//!   PTX) with atomic on-disk caching under `~/.cache/vampire/cuda/`, and falls back to an embedded
//!   evergreen `compute_75` PTX module when NVRTC is absent (or `VAMPIRE_CUDA_FORCE_PTX=1`).
//! - **Minimal PCIe overhead**: 1-byte packed sequences, on-device homopolymer gap computation,
//!   pinned host memory + 2-stream async pipeline, dynamic VRAM chunking, and on-device traceback so
//!   `trace[n*m]` matrices NEVER cross PCIe.

use crate::seed::HitPosDist;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex};

/// Minimal zero-dependency fast non-cryptographic 64-bit FxHash for hot GPU batch packing.
#[derive(Default)]
pub(crate) struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let v = u64::from_ne_bytes(chunk.try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(K);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(K);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(K);
    }
}

pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub const NUM_GPU_LANES: usize = 4;

use rayon::prelude::*;

use crate::dp::{
    compute_alignment_metrics, compute_copy_number_from_ops, cyclic_dp_align_checkpointed_banded,
    extend_border_xdrop, extend_border_xdrop_resume, extend_border_xdrop_rev, ops_to_cigar,
    refine_motif_cyclic_opts, AlignmentResult, ExtendPrefixOutcome, ExtendResult,
    ExtendSuspendedState, ForwardScore, ScoringParams, NEG_INF,
};
use crate::seq::is_periodic_seq;

const KERNEL_SOURCE: &str = include_str!("kernels/cyclic_dp.cu");
const EMBEDDED_PTX_75: &str = include_str!("kernels/cyclic_dp_compute75.ptx");

pub const MAX_GPU_MOTIF_LEN: usize = 1024;
pub const MAX_GPU_EDIT_LEN: usize = 1024;
const BAND_WARMUP_ROWS: usize = 24;
const MAX_UNBANDED_LOCK_ROWS: usize = 160;

// CUDA Driver API types & constants (64-bit LP64 Linux ABI, evergreen CUDA 9+)
type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;
type CUevent = *mut c_void;
type CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;

const NVRTC_SUCCESS: c_int = 0;

// Structs matching `kernels/cyclic_dp.cu` byte-for-byte with zero implicit padding
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ScoringParamsGpu {
    match_score: i32,
    mismatch_penalty: i32,
    gap_open_penalty: i32,
    gap_extend_penalty: i32,
    homopolymer_alpha: f32,
    homopolymer_min_scale: f32,
}

impl From<&ScoringParams> for ScoringParamsGpu {
    #[inline]
    fn from(p: &ScoringParams) -> Self {
        Self {
            match_score: p.match_score,
            mismatch_penalty: p.mismatch_penalty,
            gap_open_penalty: p.gap_open_penalty,
            gap_extend_penalty: p.gap_extend_penalty,
            homopolymer_alpha: p.homopolymer_alpha,
            homopolymer_min_scale: p.homopolymer_min_scale,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct BStateTaskDesc {
    seq_off: u64,
    trace_off: u64,
    b_off: u64,
    seg_out_off: u64,
    ops_out_off: u64,
    seq_len: u32,
    motif_off: u32,
    motif_len: u32,
    seg_open: i32,
    seg_cap: u32,
    ops_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SegmentHeaderGpu {
    start: u32,
    start_j: u32,
    ops_off: u32,
    ops_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ForwardTaskDesc {
    seq_off: u64,
    seq_len: u32,
    motif_off: u32,
    motif_len: u32,
    band_half_width: u32,
    reverse_seq: u32,
    is_relaxed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ForwardResultGpu {
    score: i32,
    end_j: u32,
    end_state: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Phase0SeedJob {
    core_off: u64,
    core_len: u32,
    period: u32,
    seed_bw: u32,
    off: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Phase0SeedOut {
    ss: f64,
    rs: f64,
    strict_raw: i32,
    has_strict: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Phase0TaskDesc {
    win_off: u64,
    win_len: u32,
    core_rel_start: u32,
    core_len: u32,
    period: u32,
    seed_base: u32,
    n_seeds: u32,
    fold: u32,
    seed_offsets: [u32; 6],
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Phase0ResultGpu {
    status: u32,
    best_off: u32,
    s_short_seed: i32,
    seed_cand_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EditDistCandidateGpu {
    pub pair_idx: u32,
    pub a_off: u32,
    pub la: u32,
    pub b_off: u32,
    pub lb: u32,
    pub shift_r: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ExtendTaskDesc {
    seq_off: u64,
    seq_len: u32,
    motif_off: u32,
    motif_len: u32,
    band_half_width: u32,
    reverse_seq: u32,
    anchor_end: u32,
    x_drop: i32,
    max_stagnant: u32,
    global_row_off: u32,
    state_dp_slot: u32,
    resume_flag: u32,
    save_state: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ExtendStateGpu {
    peak_pos: u32,
    cur_s: i32,
    min_s: i32,
    anchor_score: i32,
    peak_score: i32,
    min_after: i32,
    row_best_j: i32,
    run_len: i32,
    prev_si: i32,
    locked: u32,
    stopped: u32,
    band_peak_s: i32,
    unlocked_rows: u32,
    rows_done: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct RefineTaskDesc {
    seq_off: u64,
    trace_off: u64,
    row_start_off: u64,
    seq_len: u32,
    motif_off: u32,
    motif_len: u32,
    band_half_width: u32,
    out_motif_off: u32,
    out_len_idx: u32,
    is_relaxed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct RefineEndMeta {
    locked_row: u32,
    best_j: u32,
    best_st: u32,
    warmup_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CheckpointTaskDesc {
    seq_off: u64,
    ckpt_off: u64,
    centers_off: u64,
    ops_out_off: u64,
    seq_len: u32,
    motif_off: u32,
    motif_len: u32,
    band_half_width: u32,
    ops_cap: u32,
    num_blocks: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CheckpointAlignMeta {
    score: i32,
    best_j: u32,
    best_st: u32,
    locked_row: u32,
    cur_j: u32,
    cur_st: u32,
    ops_written: u32,
    overflow: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CheckpointBlockJob {
    trace_off: u64,
    task_idx: u32,
    blk_idx: u32,
    row_stride: u32,
    is_banded_blk: u32,
}

#[derive(Clone, Debug)]
pub struct ExtendGpuTask {
    pub seq_idx: usize,
    pub slice_start: usize,
    pub slice_len: usize,
    pub anchor_end: usize,
    pub motif_idx: usize,
    pub band_half_width: usize,
    pub reverse_seq: bool,
    pub x_drop: i32,
    pub max_stagnant: usize,
}

#[derive(Clone, Debug)]
pub struct ExtendResumeGpuTask {
    pub seq_idx: usize,
    pub slice_start: usize,
    pub slice_len: usize,
    pub anchor_end: usize,
    pub motif_idx: usize,
    pub band_half_width: usize,
    pub reverse_seq: bool,
    pub x_drop: i32,
    pub max_stagnant: usize,
    pub state: ExtendSuspendedState,
}

struct ExtendTaskView<'a> {
    seq_idx: usize,
    slice_start: usize,
    slice_len: usize,
    anchor_end: usize,
    motif_idx: usize,
    band_half_width: usize,
    reverse_seq: bool,
    x_drop: i32,
    max_stagnant: usize,
    resume: Option<&'a ExtendSuspendedState>,
}

#[derive(Clone, Debug)]
pub struct RefineGpuTask {
    pub seq_idx: usize,
    pub start: usize,
    pub len: usize,
    pub init_motif: Vec<i8>,
    pub iters: usize,
    pub fold_periodicity: bool,
    pub is_relaxed: bool,
}

#[derive(Clone, Debug)]
pub struct StagedRefineGpuTask {
    pub seq_idx: usize,
    pub start: usize,
    pub len: usize,
    pub init_motif: Vec<i8>,
    pub iters: usize,
    pub fold_periodicity: bool,
    pub is_relaxed: bool,
    pub strict_followup: bool,
}

#[derive(Clone, Debug, Default)]
pub struct StagedRefineOutcome {
    pub stage1_motif: Vec<i8>,
    pub stage2_motif: Vec<i8>,
}

#[derive(Clone, Debug)]
pub struct CheckpointGpuTask {
    pub seq_idx: usize,
    pub start: usize,
    pub len: usize,
    pub motif_idx: usize,
    pub band_half_width: usize,
}

#[derive(Clone, Debug, Default)]
pub struct CheckpointRawGpuResult {
    pub score: i32,
    pub start_j: usize,
    pub ops_written: usize,
    pub packed_ops: Vec<u8>,
    pub overflow: bool,
}

/// Unpack raw GPU checkpointed alignment 2-bit ops into CIGAR + metrics on CPU
/// (or fall back cleanly to CPU DP when `raw.overflow` is set).
pub fn decode_checkpoint_raw(
    raw: &CheckpointRawGpuResult,
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    band_half_width: Option<usize>,
) -> AlignmentResult {
    decode_checkpoint_raw_impl(raw, seq, motif, params, band_half_width, true)
}

/// Unpack raw GPU checkpointed alignment 2-bit ops into metrics without formatting CIGAR yet.
pub fn decode_checkpoint_raw_no_cigar(
    raw: &CheckpointRawGpuResult,
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    band_half_width: Option<usize>,
) -> AlignmentResult {
    decode_checkpoint_raw_impl(raw, seq, motif, params, band_half_width, false)
}

fn decode_checkpoint_raw_impl(
    raw: &CheckpointRawGpuResult,
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    band_half_width: Option<usize>,
    build_cigar: bool,
) -> AlignmentResult {
    if raw.overflow {
        return cyclic_dp_align_checkpointed_banded(seq, motif, params, 512, band_half_width);
    }
    let n = seq.len();
    let m = motif.len();
    if n == 0 || m == 0 {
        return AlignmentResult {
            score: 0,
            start_j: 0,
            ops: Vec::new(),
            cigar: String::new(),
            copy_number: 0.0,
            pct_matches: 0,
            pct_indels: 0,
        };
    }
    let ops_cnt = raw.ops_written;
    let mut ops = Vec::with_capacity(ops_cnt);
    for k in (0..ops_cnt).rev() {
        let code = (raw.packed_ops[k >> 2] >> ((k & 3) * 2)) & 3;
        ops.push(match code {
            0 => b'=',
            1 => b'X',
            2 => b'I',
            _ => b'D',
        });
    }
    let cigar = if build_cigar {
        ops_to_cigar(&ops, m)
    } else {
        String::new()
    };
    let copy_number = compute_copy_number_from_ops(&ops, m);
    let (pct_matches, pct_indels) = compute_alignment_metrics(&ops, n);
    AlignmentResult {
        score: raw.score,
        start_j: raw.start_j,
        ops,
        cigar,
        copy_number,
        pct_matches,
        pct_indels,
    }
}

#[derive(Clone, Debug)]
pub struct BStateGpuTask {
    pub win_idx: usize,
    pub motif_idx: usize,
    pub seg_open: i32,
}

#[derive(Clone, Debug)]
pub struct GpuLocalSegment {
    pub start: usize,
    pub start_j: usize,
    pub ops: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct ForwardGpuTask {
    pub seq_idx: usize,
    pub start: usize,
    pub len: usize,
    pub motif_idx: usize,
    pub band_half_width: usize,
    pub reverse_seq: bool,
    pub is_relaxed: bool,
}

#[derive(Clone, Debug)]
pub struct Phase0GpuTask {
    pub seq_idx: usize,
    pub win_start: usize,
    pub win_len: usize,
    pub core_rel_start: usize,
    pub core_len: usize,
    pub period: usize,
    pub seed_bw: usize,
    pub n_seeds: usize,
    pub fold: bool,
    pub seed_offsets: [usize; 6],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Phase0GpuResult {
    pub status: u8,
    pub best_off: usize,
    pub s_short_seed: i32,
    pub seed_cand_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct VramBudget {
    pub hardware_free_bytes: usize,
    pub total_bytes: usize,
    pub effective_free_bytes: usize,
    pub usable_bytes: usize,
    pub trace_chunk_bytes: usize,
    pub io_chunk_bytes: usize,
}

impl VramBudget {
    pub fn from_free_total(free_bytes: usize, total_bytes: usize) -> Self {
        let limit_bytes = std::env::var("VAMPIRE_GPU_VRAM_LIMIT_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| (mb as usize).saturating_mul(1024 * 1024));
        let effective_free_bytes = match limit_bytes {
            Some(lim) => free_bytes.min(lim),
            None => free_bytes,
        };
        let usable_bytes = if effective_free_bytes < 256 * 1024 * 1024 {
            (effective_free_bytes / 2).max(16 * 1024 * 1024)
        } else {
            (effective_free_bytes * 65 / 100)
                .clamp(128 * 1024 * 1024, 8usize * 1024 * 1024 * 1024)
        };
        let trace_chunk_bytes = (usable_bytes * 45 / 100)
            .clamp(32 * 1024 * 1024, 2usize * 1024 * 1024 * 1024)
            .min(usable_bytes);
        let io_chunk_bytes = (usable_bytes * 20 / 100)
            .clamp(16 * 1024 * 1024, 512 * 1024 * 1024)
            .min(usable_bytes);
        Self {
            hardware_free_bytes: free_bytes,
            total_bytes,
            effective_free_bytes,
            usable_bytes,
            trace_chunk_bytes,
            io_chunk_bytes,
        }
    }

    pub fn divided(self, divisor: usize) -> Self {
        let d = divisor.max(1);
        let usable = (self.usable_bytes / d).max(16 * 1024 * 1024);
        Self {
            usable_bytes: usable,
            trace_chunk_bytes: (self.trace_chunk_bytes / d)
                .max(8 * 1024 * 1024)
                .min(usable),
            io_chunk_bytes: (self.io_chunk_bytes / d)
                .max(4 * 1024 * 1024)
                .min(usable),
            ..self
        }
    }
}

#[derive(Clone, Debug)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub driver_version: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub sm_count: i32,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub usable_vram_mb: u64,
    pub compiler_mode: String,
    pub cache_path: Option<String>,
}

impl CudaDeviceInfo {
    pub fn to_map(&self) -> HashMap<String, String> {
        let mut m = HashMap::new();
        m.insert("available".to_string(), "true".to_string());
        m.insert("name".to_string(), self.name.clone());
        m.insert(
            "driver_version".to_string(),
            format!(
                "{}.{}",
                self.driver_version / 1000,
                (self.driver_version % 1000) / 10
            ),
        );
        m.insert(
            "compute_capability".to_string(),
            format!("{}.{}", self.compute_major, self.compute_minor),
        );
        m.insert("sm_count".to_string(), self.sm_count.to_string());
        m.insert("total_vram_mb".to_string(), self.total_vram_mb.to_string());
        m.insert("free_vram_mb".to_string(), self.free_vram_mb.to_string());
        m.insert("usable_vram_mb".to_string(), self.usable_vram_mb.to_string());
        m.insert("compiler_mode".to_string(), self.compiler_mode.clone());
        if let Some(ref p) = self.cache_path {
            m.insert("cache_path".to_string(), p.clone());
        }
        m
    }
}

#[cfg(unix)]
mod dynload {
    use super::*;
    const RTLD_LAZY: c_int = 1;
    const RTLD_LOCAL: c_int = 0;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub struct DynLib {
        handle: *mut c_void,
    }

    unsafe impl Send for DynLib {}
    unsafe impl Sync for DynLib {}

    impl DynLib {
        pub fn open(path: &str) -> Result<Self, String> {
            let cstr = CString::new(path).map_err(|e| format!("invalid path {path}: {e}"))?;
            let h = unsafe { dlopen(cstr.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if h.is_null() {
                let err_p = unsafe { dlerror() };
                let msg = if err_p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    unsafe { CStr::from_ptr(err_p) }
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(msg);
            }
            Ok(Self { handle: h })
        }

        pub unsafe fn sym<T>(&self, name: &str) -> Result<T, String> {
            let cstr = CString::new(name).map_err(|e| format!("invalid symbol {name}: {e}"))?;
            let p = dlsym(self.handle, cstr.as_ptr());
            if p.is_null() {
                return Err(format!("missing symbol {name}"));
            }
            Ok(std::mem::transmute_copy(&p))
        }

        pub unsafe fn opt_sym<T>(&self, name: &str) -> Option<T> {
            let cstr = CString::new(name).ok()?;
            let p = dlsym(self.handle, cstr.as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute_copy(&p))
            }
        }
    }

    impl Drop for DynLib {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    dlclose(self.handle);
                }
            }
        }
    }
}

#[cfg(not(unix))]
mod dynload {
    use super::*;
    pub struct DynLib;
    impl DynLib {
        pub fn open(_path: &str) -> Result<Self, String> {
            Err("dynamic CUDA driver loading is only supported on Unix/Linux".to_string())
        }
        pub unsafe fn sym<T>(&self, _name: &str) -> Result<T, String> {
            unreachable!()
        }
        pub unsafe fn opt_sym<T>(&self, _name: &str) -> Option<T> {
            None
        }
    }
}

use dynload::DynLib;

struct DriverApi {
    _lib: DynLib,
    cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
    cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    cu_device_primary_ctx_release: unsafe extern "C" fn(CUdevice) -> CUresult,
    cu_ctx_push_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_ctx_pop_current: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CUresult,
    cu_memcpy_htod_async: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_event_create: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    cu_event_destroy: unsafe extern "C" fn(CUevent) -> CUresult,
    cu_event_record: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    cu_stream_wait_event: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    cu_module_load_data_ex:
        unsafe extern "C" fn(*mut CUmodule, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CUresult,
    cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    cu_module_get_function: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cu_func_set_attribute: Option<unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult>,
    cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    cu_get_error_string: Option<unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult>,
}

impl DriverApi {
    fn load() -> Result<Self, String> {
        let candidates: Vec<String> = if let Ok(explicit) = std::env::var("VAMPIRE_CUDA_LIB") {
            vec![explicit]
        } else {
            vec![
                "libcuda.so.1".to_string(),
                "libcuda.so".to_string(),
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1".to_string(),
                "/usr/lib64/libcuda.so.1".to_string(),
            ]
        };

        let mut last_err = String::new();
        let mut opened = None;
        for cand in candidates {
            if cand.trim().is_empty() {
                continue;
            }
            match DynLib::open(&cand) {
                Ok(l) => {
                    opened = Some(l);
                    break;
                }
                Err(e) => last_err = e,
            }
        }
        let lib = opened.ok_or_else(|| format!("unable to load libcuda.so.1 ({last_err})"))?;

        unsafe {
            Ok(Self {
                cu_init: lib.sym("cuInit")?,
                cu_driver_get_version: lib.sym("cuDriverGetVersion")?,
                cu_device_get_count: lib.sym("cuDeviceGetCount")?,
                cu_device_get: lib.sym("cuDeviceGet")?,
                cu_device_get_name: lib.sym("cuDeviceGetName")?,
                cu_device_get_attribute: lib.sym("cuDeviceGetAttribute")?,
                cu_device_primary_ctx_retain: lib.sym("cuDevicePrimaryCtxRetain")?,
                cu_device_primary_ctx_release: lib.sym("cuDevicePrimaryCtxRelease")?,
                cu_ctx_push_current: lib.sym("cuCtxPushCurrent_v2")?,
                cu_ctx_pop_current: lib.sym("cuCtxPopCurrent_v2")?,
                cu_mem_get_info: lib.sym("cuMemGetInfo_v2")?,
                cu_mem_alloc: lib.sym("cuMemAlloc_v2")?,
                cu_mem_free: lib.sym("cuMemFree_v2")?,
                cu_mem_host_alloc: lib.sym("cuMemHostAlloc")?,
                cu_mem_free_host: lib.sym("cuMemFreeHost")?,
                cu_memcpy_htod_async: lib.sym("cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_dtoh_async: lib.sym("cuMemcpyDtoHAsync_v2")?,
                cu_stream_create: lib.sym("cuStreamCreate")?,
                cu_stream_destroy: lib.sym("cuStreamDestroy_v2")?,
                cu_stream_synchronize: lib.sym("cuStreamSynchronize")?,
                cu_event_create: lib.sym("cuEventCreate")?,
                cu_event_destroy: lib.sym("cuEventDestroy_v2")?,
                cu_event_record: lib.sym("cuEventRecord")?,
                cu_stream_wait_event: lib.sym("cuStreamWaitEvent")?,
                cu_module_load_data_ex: lib.sym("cuModuleLoadDataEx")?,
                cu_module_unload: lib.sym("cuModuleUnload")?,
                cu_module_get_function: lib.sym("cuModuleGetFunction")?,
                cu_func_set_attribute: lib.opt_sym("cuFuncSetAttribute"),
                cu_launch_kernel: lib.sym("cuLaunchKernel")?,
                cu_get_error_string: lib.opt_sym("cuGetErrorString"),
                _lib: lib,
            })
        }
    }

    fn err_str(&self, code: CUresult) -> String {
        if let Some(f) = self.cu_get_error_string {
            let mut p: *const c_char = ptr::null();
            unsafe {
                if f(code, &mut p) == CUDA_SUCCESS && !p.is_null() {
                    return CStr::from_ptr(p).to_string_lossy().into_owned();
                }
            }
        }
        format!("CUresult({code})")
    }

    #[inline]
    fn check(&self, code: CUresult, op: &str) -> Result<(), String> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(format!("CUDA {op} failed: {}", self.err_str(code)))
        }
    }
}

struct NvrtcApi {
    _lib: DynLib,
    version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int,
    create_program: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    destroy_program: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    compile_program: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    get_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    get_ptx_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_ptx: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    get_cubin_size: Option<unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int>,
    get_cubin: Option<unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int>,
}

impl NvrtcApi {
    fn load() -> Result<Self, String> {
        let candidates: Vec<String> = if let Ok(explicit) = std::env::var("VAMPIRE_NVRTC_LIB") {
            vec![explicit]
        } else {
            vec![
                "libnvrtc.so".to_string(),
                "libnvrtc.so.13".to_string(),
                "libnvrtc.so.12".to_string(),
                "libnvrtc.so.11.2".to_string(),
                "libnvrtc.so.11.0".to_string(),
                "/usr/local/cuda/lib64/libnvrtc.so".to_string(),
                "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so".to_string(),
            ]
        };

        let mut last_err = String::new();
        let mut opened = None;
        for cand in candidates {
            if cand.trim().is_empty() {
                continue;
            }
            match DynLib::open(&cand) {
                Ok(l) => {
                    opened = Some(l);
                    break;
                }
                Err(e) => last_err = e,
            }
        }
        let lib = opened.ok_or_else(|| format!("unable to load libnvrtc.so ({last_err})"))?;

        unsafe {
            Ok(Self {
                version: lib.sym("nvrtcVersion")?,
                create_program: lib.sym("nvrtcCreateProgram")?,
                destroy_program: lib.sym("nvrtcDestroyProgram")?,
                compile_program: lib.sym("nvrtcCompileProgram")?,
                get_log_size: lib.sym("nvrtcGetProgramLogSize")?,
                get_log: lib.sym("nvrtcGetProgramLog")?,
                get_ptx_size: lib.sym("nvrtcGetPTXSize")?,
                get_ptx: lib.sym("nvrtcGetPTX")?,
                get_cubin_size: lib.opt_sym("nvrtcGetCUBINSize"),
                get_cubin: lib.opt_sym("nvrtcGetCUBIN"),
                _lib: lib,
            })
        }
    }

    fn max_supported_cc(&self) -> (i32, i32, i32) {
        let mut maj: c_int = 11;
        let mut min: c_int = 0;
        unsafe {
            (self.version)(&mut maj, &mut min);
        }
        let max_cc = if maj >= 13 {
            120
        } else if maj == 12 && min >= 8 {
            100
        } else if maj == 12 {
            90
        } else if maj == 11 && min >= 8 {
            89
        } else if maj == 11 && min >= 1 {
            86
        } else if maj == 11 {
            80
        } else {
            75
        };
        (maj, min, max_cc)
    }

    fn compile(&self, arch_flag: &str, want_cubin: bool) -> Result<Vec<u8>, String> {
        let c_src = CString::new(KERNEL_SOURCE).map_err(|e| format!("source NUL: {e}"))?;
        let c_name = CString::new("cyclic_dp.cu").unwrap();
        let mut prog: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            (self.create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if rc != NVRTC_SUCCESS || prog.is_null() {
            return Err(format!("nvrtcCreateProgram failed ({rc})"));
        }

        let arch_opt = CString::new(format!("--gpu-architecture={arch_flag}")).unwrap();
        let fmad_opt = CString::new("--fmad=false").unwrap();
        let opts = [arch_opt.as_ptr(), fmad_opt.as_ptr()];
        let comp_rc = unsafe { (self.compile_program)(prog, opts.len() as c_int, opts.as_ptr()) };

        if comp_rc != NVRTC_SUCCESS {
            let mut log_sz: usize = 0;
            let mut log_str = String::new();
            unsafe {
                if (self.get_log_size)(prog, &mut log_sz) == NVRTC_SUCCESS && log_sz > 1 {
                    let mut buf = vec![0u8; log_sz];
                    if (self.get_log)(prog, buf.as_mut_ptr() as *mut c_char) == NVRTC_SUCCESS {
                        log_str = CStr::from_bytes_until_nul(&buf)
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_default();
                    }
                }
                (self.destroy_program)(&mut prog);
            }
            return Err(format!(
                "nvrtcCompileProgram({arch_flag}) failed ({comp_rc}): {log_str}"
            ));
        }

        let out_res = unsafe {
            if want_cubin && self.get_cubin_size.is_some() && self.get_cubin.is_some() {
                let mut sz: usize = 0;
                let r1 = (self.get_cubin_size.unwrap())(prog, &mut sz);
                if r1 == NVRTC_SUCCESS && sz > 0 {
                    let mut buf = vec![0u8; sz];
                    let r2 = (self.get_cubin.unwrap())(prog, buf.as_mut_ptr() as *mut c_char);
                    if r2 == NVRTC_SUCCESS {
                        Ok(buf)
                    } else {
                        Err(format!("nvrtcGetCUBIN failed ({r2})"))
                    }
                } else {
                    Err(format!("nvrtcGetCUBINSize failed ({r1})"))
                }
            } else {
                let mut sz: usize = 0;
                let r1 = (self.get_ptx_size)(prog, &mut sz);
                if r1 != NVRTC_SUCCESS || sz == 0 {
                    Err(format!("nvrtcGetPTXSize failed ({r1})"))
                } else {
                    let mut buf = vec![0u8; sz];
                    let r2 = (self.get_ptx)(prog, buf.as_mut_ptr() as *mut c_char);
                    if r2 != NVRTC_SUCCESS {
                        Err(format!("nvrtcGetPTX failed ({r2})"))
                    } else {
                        if *buf.last().unwrap_or(&1) != 0 {
                            buf.push(0);
                        }
                        Ok(buf)
                    }
                }
            }
        };

        unsafe {
            (self.destroy_program)(&mut prog);
        }
        out_res
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn cache_dir() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("VAMPIRE_CUDA_CACHE_DIR") {
        if !explicit.trim().is_empty() {
            return Some(PathBuf::from(explicit));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return Some(PathBuf::from(xdg).join("vampire").join("cuda"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return Some(PathBuf::from(home).join(".cache").join("vampire").join("cuda"));
        }
    }
    None
}

fn ensure_ptx_nul(mut image: Vec<u8>) -> Vec<u8> {
    if image.starts_with(&[0x7f, b'E', b'L', b'F']) {
        return image;
    }
    if image.last().copied() != Some(0) {
        image.push(0);
    }
    image
}

struct Kernels {
    bstate_score: CUfunction,
    bstate_fill_trace: CUfunction,
    bstate_traceback: CUfunction,
    forward_2row: CUfunction,
    edit_dist_batch: CUfunction,
    extend_xdrop_batch: CUfunction,
    refine_motif_fill: CUfunction,
    refine_motif_consensus: CUfunction,
    checkpoint_forward: CUfunction,
    checkpoint_block_trace: CUfunction,
    checkpoint_traceback: CUfunction,
    phase0_eval_seed: CUfunction,
    phase0_finalize: CUfunction,
    eval_harmonic_windows: CUfunction,
}

struct CtxGuard<'a> {
    api: &'a DriverApi,
}

impl<'a> CtxGuard<'a> {
    fn enter(api: &'a DriverApi, ctx: CUcontext) -> Result<Self, String> {
        api.check(unsafe { (api.cu_ctx_push_current)(ctx) }, "cuCtxPushCurrent")?;
        Ok(Self { api })
    }
}

impl<'a> Drop for CtxGuard<'a> {
    fn drop(&mut self) {
        let mut popped: CUcontext = ptr::null_mut();
        unsafe {
            (self.api.cu_ctx_pop_current)(&mut popped);
        }
    }
}

struct DeviceBuf<'a> {
    api: &'a DriverApi,
    ptr: CUdeviceptr,
}

impl<'a> DeviceBuf<'a> {
    fn alloc(api: &'a DriverApi, bytes: usize) -> Result<Self, String> {
        let alloc_sz = bytes.max(16);
        let mut dptr: CUdeviceptr = 0;
        api.check(unsafe { (api.cu_mem_alloc)(&mut dptr, alloc_sz) }, "cuMemAlloc")?;
        Ok(Self { api, ptr: dptr })
    }
}

impl<'a> Drop for DeviceBuf<'a> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                (self.api.cu_mem_free)(self.ptr);
            }
        }
    }
}

struct PinnedBuf<'a, T> {
    api: &'a DriverApi,
    ptr: *mut T,
    len: usize,
}

impl<'a, T: Copy> PinnedBuf<'a, T> {
    fn alloc(api: &'a DriverApi, len: usize) -> Result<Self, String> {
        let count = len.max(1);
        let bytes = count * std::mem::size_of::<T>();
        let mut raw: *mut c_void = ptr::null_mut();
        api.check(
            unsafe { (api.cu_mem_host_alloc)(&mut raw, bytes, CU_MEMHOSTALLOC_PORTABLE) },
            "cuMemHostAlloc",
        )?;
        Ok(Self {
            api,
            ptr: raw as *mut T,
            len,
        })
    }

    fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl<'a, T> Drop for PinnedBuf<'a, T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.api.cu_mem_free_host)(self.ptr as *mut c_void);
            }
        }
    }
}

#[derive(Default)]
struct PinSlab {
    ptr: *mut u8,
    cap: usize,
}

unsafe impl Send for PinSlab {}

impl PinSlab {
    fn ensure_bytes(&mut self, api: &DriverApi, need_bytes: usize) -> Result<(), String> {
        let req = need_bytes.max(16);
        if req <= self.cap && !self.ptr.is_null() {
            return Ok(());
        }
        let new_cap = req.checked_next_power_of_two().unwrap_or(req);
        let mut raw: *mut c_void = ptr::null_mut();
        api.check(
            unsafe { (api.cu_mem_host_alloc)(&mut raw, new_cap, CU_MEMHOSTALLOC_PORTABLE) },
            "cuMemHostAlloc(slab)",
        )?;
        if !self.ptr.is_null() {
            unsafe {
                (api.cu_mem_free_host)(self.ptr as *mut c_void);
            }
        }
        self.ptr = raw as *mut u8;
        self.cap = new_cap;
        Ok(())
    }

    #[inline]
    unsafe fn as_slice<T>(&self, len: usize) -> &[T] {
        if len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.ptr as *const T, len)
        }
    }

    #[inline]
    unsafe fn as_mut_slice<T>(&mut self, len: usize) -> &mut [T] {
        if len == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.ptr as *mut T, len)
        }
    }

    fn release(&mut self, api: &DriverApi) {
        if !self.ptr.is_null() {
            unsafe {
                (api.cu_mem_free_host)(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
            self.cap = 0;
        }
    }
}

#[derive(Default)]
struct DevSlab {
    ptr: CUdeviceptr,
    cap: usize,
}

impl DevSlab {
    fn ensure_bytes(&mut self, api: &DriverApi, need_bytes: usize) -> Result<(), String> {
        let req = need_bytes.max(16);
        if req <= self.cap && self.ptr != 0 {
            return Ok(());
        }
        let new_cap = req.checked_next_power_of_two().unwrap_or(req);
        let mut dptr: CUdeviceptr = 0;
        api.check(unsafe { (api.cu_mem_alloc)(&mut dptr, new_cap) }, "cuMemAlloc(slab)")?;
        if self.ptr != 0 {
            unsafe {
                (api.cu_mem_free)(self.ptr);
            }
        }
        self.ptr = dptr;
        self.cap = new_cap;
        Ok(())
    }

    fn release(&mut self, api: &DriverApi) {
        if self.ptr != 0 {
            unsafe {
                (api.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
            self.cap = 0;
        }
    }
}

#[derive(Default)]
struct Pass2SlotPool {
    h_ctasks: PinSlab,
    h_segs: PinSlab,
    h_n_segs: PinSlab,
    h_ops: PinSlab,
    h_overflow: PinSlab,
    d_ctasks: DevSlab,
    d_trace: DevSlab,
    d_btrace: DevSlab,
    d_segs: DevSlab,
    d_n_segs: DevSlab,
    d_ops: DevSlab,
    d_ops_used: DevSlab,
    d_ovf: DevSlab,
}

impl Pass2SlotPool {
    fn device_bytes(&self) -> usize {
        self.d_ctasks.cap
            + self.d_trace.cap
            + self.d_btrace.cap
            + self.d_segs.cap
            + self.d_n_segs.cap
            + self.d_ops.cap
            + self.d_ops_used.cap
            + self.d_ovf.cap
    }

    fn release(&mut self, api: &DriverApi) {
        self.h_ctasks.release(api);
        self.h_segs.release(api);
        self.h_n_segs.release(api);
        self.h_ops.release(api);
        self.h_overflow.release(api);
        self.d_ctasks.release(api);
        self.d_trace.release(api);
        self.d_btrace.release(api);
        self.d_segs.release(api);
        self.d_n_segs.release(api);
        self.d_ops.release(api);
        self.d_ops_used.release(api);
        self.d_ovf.release(api);
    }
}

#[derive(Default)]
struct CudaScratchPool {
    h_seqs: PinSlab,
    h_motifs: PinSlab,
    h_tasks: PinSlab,
    h_final_b: PinSlab,
    h_n_exits: PinSlab,
    d_seqs: DevSlab,
    d_motifs: DevSlab,
    d_tasks: DevSlab,
    d_final_b: DevSlab,
    d_n_exits: DevSlab,
    slots: [Pass2SlotPool; 2],
    // Reusable scan / wavefront scratch slabs
    scan_h_u32_a: PinSlab,
    scan_h_u32_b: PinSlab,
    scan_h_misc: PinSlab,
    scan_d_a: DevSlab,
    scan_d_b: DevSlab,
    scan_d_c: DevSlab,
    scan_d_d: DevSlab,
    scan_d_e: DevSlab,
    harmonic_ln_lut: DevSlab,
    harmonic_ln_max_d: usize,
    cached_budget: Option<VramBudget>,
    cached_limit_mb: Option<usize>,
    budget_calls: u32,
}

impl CudaScratchPool {
    fn device_bytes(&self) -> usize {
        self.d_seqs.cap
            + self.d_motifs.cap
            + self.d_tasks.cap
            + self.d_final_b.cap
            + self.d_n_exits.cap
            + self.slots[0].device_bytes()
            + self.slots[1].device_bytes()
            + self.scan_d_a.cap
            + self.scan_d_b.cap
            + self.scan_d_c.cap
            + self.scan_d_d.cap
            + self.scan_d_e.cap
            + self.harmonic_ln_lut.cap
    }

    fn release_scan_slabs(&mut self, api: &DriverApi) {
        self.scan_h_u32_a.release(api);
        self.scan_h_u32_b.release(api);
        self.scan_h_misc.release(api);
        self.scan_d_a.release(api);
        self.scan_d_b.release(api);
        self.scan_d_c.release(api);
        self.scan_d_d.release(api);
        self.scan_d_e.release(api);
    }

    fn trim_device_to(&mut self, api: &DriverApi, max_bytes: usize) {
        if self.device_bytes() <= max_bytes {
            return;
        }
        self.slots[0].release(api);
        self.slots[1].release(api);
        self.cached_budget = None;
        if self.device_bytes() <= max_bytes {
            return;
        }
        self.release_scan_slabs(api);
        if self.device_bytes() <= max_bytes {
            return;
        }
        self.d_seqs.release(api);
        self.d_motifs.release(api);
        self.d_tasks.release(api);
        self.d_final_b.release(api);
        self.d_n_exits.release(api);
        if self.device_bytes() <= max_bytes {
            return;
        }
        self.harmonic_ln_lut.release(api);
        self.harmonic_ln_max_d = 0;
    }

    fn release_all(&mut self, api: &DriverApi) {
        self.h_seqs.release(api);
        self.h_motifs.release(api);
        self.h_tasks.release(api);
        self.h_final_b.release(api);
        self.h_n_exits.release(api);
        self.d_seqs.release(api);
        self.d_motifs.release(api);
        self.d_tasks.release(api);
        self.d_final_b.release(api);
        self.d_n_exits.release(api);
        self.slots[0].release(api);
        self.slots[1].release(api);
        self.release_scan_slabs(api);
        self.harmonic_ln_lut.release(api);
        self.harmonic_ln_max_d = 0;
    }
}

struct CudaLane {
    streams: [CUstream; 5],
    ev_h2d: CUevent,
    ev_buckets: [CUevent; 4],
    pool: Mutex<CudaScratchPool>,
}

impl CudaLane {
    fn init(api: &DriverApi) -> Result<Self, String> {
        let mut streams: [CUstream; 5] = [ptr::null_mut(); 5];
        for st in &mut streams {
            if let Err(e) = api.check(
                unsafe { (api.cu_stream_create)(st, CU_STREAM_NON_BLOCKING) },
                "cuStreamCreate",
            ) {
                for s_prev in streams {
                    if !s_prev.is_null() {
                        unsafe {
                            (api.cu_stream_destroy)(s_prev);
                        }
                    }
                }
                return Err(e);
            }
        }

        let mut ev_h2d: CUevent = ptr::null_mut();
        let mut ev_buckets: [CUevent; 4] = [ptr::null_mut(); 4];
        let mut ev_ok = api.check(
            unsafe { (api.cu_event_create)(&mut ev_h2d, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate(h2d)",
        );
        if ev_ok.is_ok() {
            for ev in &mut ev_buckets {
                ev_ok = api.check(
                    unsafe { (api.cu_event_create)(ev, CU_EVENT_DISABLE_TIMING) },
                    "cuEventCreate(bucket)",
                );
                if ev_ok.is_err() {
                    break;
                }
            }
        }
        if let Err(e) = ev_ok {
            unsafe {
                if !ev_h2d.is_null() {
                    (api.cu_event_destroy)(ev_h2d);
                }
                for ev in ev_buckets {
                    if !ev.is_null() {
                        (api.cu_event_destroy)(ev);
                    }
                }
                for s_prev in streams {
                    if !s_prev.is_null() {
                        (api.cu_stream_destroy)(s_prev);
                    }
                }
            }
            return Err(e);
        }

        Ok(Self {
            streams,
            ev_h2d,
            ev_buckets,
            pool: Mutex::new(CudaScratchPool::default()),
        })
    }

    fn release(&self, api: &DriverApi) {
        unsafe {
            if let Ok(mut pool) = self.pool.lock() {
                pool.release_all(api);
            }
            if !self.ev_h2d.is_null() {
                (api.cu_event_destroy)(self.ev_h2d);
            }
            for ev in self.ev_buckets {
                if !ev.is_null() {
                    (api.cu_event_destroy)(ev);
                }
            }
            for st in self.streams {
                if !st.is_null() {
                    (api.cu_stream_destroy)(st);
                }
            }
        }
    }

    #[inline]
    fn stream_for_bucket(&self, active_mask: u8, bi: usize) -> CUstream {
        if active_mask.count_ones() <= 1 {
            self.streams[0]
        } else {
            self.streams[bi]
        }
    }

    #[inline]
    fn fork_streams_from_0(&self, api: &DriverApi, active_mask: u8) -> Result<(), String> {
        if (active_mask & 0b1_1110) == 0 {
            return Ok(());
        }
        api.check(
            unsafe { (api.cu_event_record)(self.ev_h2d, self.streams[0]) },
            "cuEventRecord(ev_h2d)",
        )?;
        for bi in 1..5 {
            if (active_mask & (1 << bi)) != 0 {
                api.check(
                    unsafe { (api.cu_stream_wait_event)(self.streams[bi], self.ev_h2d, 0) },
                    "cuStreamWaitEvent(fork)",
                )?;
            }
        }
        Ok(())
    }

    #[inline]
    fn join_streams_to_0(&self, api: &DriverApi, active_mask: u8) -> Result<(), String> {
        for bi in 1..5 {
            if (active_mask & (1 << bi)) != 0 {
                api.check(
                    unsafe { (api.cu_event_record)(self.ev_buckets[bi - 1], self.streams[bi]) },
                    "cuEventRecord(ev_bucket)",
                )?;
                api.check(
                    unsafe { (api.cu_stream_wait_event)(self.streams[0], self.ev_buckets[bi - 1], 0) },
                    "cuStreamWaitEvent(join)",
                )?;
            }
        }
        Ok(())
    }
}

pub struct CudaBackend {
    api: DriverApi,
    dev: CUdevice,
    ctx: CUcontext,
    module: CUmodule,
    kernels: Kernels,
    lanes: [CudaLane; NUM_GPU_LANES],
    pub info: CudaDeviceInfo,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        let mut pushed = false;
        unsafe {
            if (self.api.cu_ctx_push_current)(self.ctx) == CUDA_SUCCESS {
                pushed = true;
            }
            for lane in &self.lanes {
                lane.release(&self.api);
            }
            if !self.module.is_null() {
                (self.api.cu_module_unload)(self.module);
            }
            if pushed {
                let mut popped: CUcontext = ptr::null_mut();
                (self.api.cu_ctx_pop_current)(&mut popped);
            }
            (self.api.cu_device_primary_ctx_release)(self.dev);
        }
    }
}

impl CudaBackend {
    fn init() -> Result<Self, String> {
        let api = DriverApi::load()?;
        api.check(unsafe { (api.cu_init)(0) }, "cuInit")?;

        let mut driver_version: c_int = 0;
        api.check(
            unsafe { (api.cu_driver_get_version)(&mut driver_version) },
            "cuDriverGetVersion",
        )?;

        let mut dev_count: c_int = 0;
        api.check(
            unsafe { (api.cu_device_get_count)(&mut dev_count) },
            "cuDeviceGetCount",
        )?;
        if dev_count <= 0 {
            return Err("no CUDA devices available".to_string());
        }

        let dev_idx = std::env::var("VAMPIRE_CUDA_DEVICE")
            .ok()
            .and_then(|s| s.parse::<c_int>().ok())
            .filter(|&i| i >= 0 && i < dev_count)
            .unwrap_or(0);

        let mut dev: CUdevice = 0;
        api.check(unsafe { (api.cu_device_get)(&mut dev, dev_idx) }, "cuDeviceGet")?;

        let mut name_buf = [0u8; 256];
        api.check(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 256, dev) },
            "cuDeviceGetName",
        )?;
        let dev_name = CStr::from_bytes_until_nul(&name_buf)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "NVIDIA GPU".to_string());

        let mut cc_maj: c_int = 0;
        let mut cc_min: c_int = 0;
        let mut sm_count: c_int = 0;
        unsafe {
            api.check(
                (api.cu_device_get_attribute)(
                    &mut cc_maj,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                ),
                "cuDeviceGetAttribute(CC_MAJOR)",
            )?;
            api.check(
                (api.cu_device_get_attribute)(
                    &mut cc_min,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                ),
                "cuDeviceGetAttribute(CC_MINOR)",
            )?;
            api.check(
                (api.cu_device_get_attribute)(
                    &mut sm_count,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    dev,
                ),
                "cuDeviceGetAttribute(SM_COUNT)",
            )?;
        }

        let mut ctx: CUcontext = ptr::null_mut();
        api.check(
            unsafe { (api.cu_device_primary_ctx_retain)(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;

        let guard = CtxGuard::enter(&api, ctx);
        if let Err(e) = guard {
            unsafe {
                (api.cu_device_primary_ctx_release)(dev);
            }
            return Err(e);
        }
        let _guard = guard.unwrap();

        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        if let Err(e) = api.check(
            unsafe { (api.cu_mem_get_info)(&mut free_bytes, &mut total_bytes) },
            "cuMemGetInfo",
        ) {
            drop(_guard);
            unsafe {
                (api.cu_device_primary_ctx_release)(dev);
            }
            return Err(e);
        }

        let (module, compiler_mode, cache_path) =
            match Self::load_or_compile_module(&api, driver_version, cc_maj, cc_min) {
                Ok(v) => v,
                Err(e) => {
                    drop(_guard);
                    unsafe {
                        (api.cu_device_primary_ctx_release)(dev);
                    }
                    return Err(e);
                }
            };

        let get_fn = |name: &str| -> Result<CUfunction, String> {
            let cname = CString::new(name).unwrap();
            let mut func: CUfunction = ptr::null_mut();
            api.check(
                unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) },
                &format!("cuModuleGetFunction({name})"),
            )?;
            if let Some(set_attr) = api.cu_func_set_attribute {
                unsafe {
                    // Best-effort opt-in to >48KB dynamic smem and 100% SMEM carveout on Volta+ / Blackwell.
                    let _ = set_attr(
                        func,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        65536,
                    );
                    let _ = set_attr(
                        func,
                        CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        100,
                    );
                }
            }
            Ok(func)
        };

        let kernels = match (|| -> Result<Kernels, String> {
            Ok(Kernels {
                bstate_score: get_fn("bstate_cyclic_dp_score_kernel")?,
                bstate_fill_trace: get_fn("bstate_dp_fill_trace_kernel")?,
                bstate_traceback: get_fn("bstate_dp_traceback_kernel")?,
                forward_2row: get_fn("cyclic_dp_forward_2row_batch_kernel")?,
                edit_dist_batch: get_fn("cyclic_edit_dist_batch_kernel")?,
                extend_xdrop_batch: get_fn("extend_border_xdrop_batch_kernel")?,
                refine_motif_fill: get_fn("refine_motif_cyclic_fill_kernel")?,
                refine_motif_consensus: get_fn("refine_motif_cyclic_consensus_kernel")?,
                checkpoint_forward: get_fn("checkpoint_align_forward_kernel")?,
                checkpoint_block_trace: get_fn("checkpoint_block_trace_kernel")?,
                checkpoint_traceback: get_fn("checkpoint_giant_traceback_kernel")?,
                phase0_eval_seed: get_fn("phase0_eval_seed_kernel")?,
                phase0_finalize: get_fn("phase0_finalize_kernel")?,
                eval_harmonic_windows: get_fn("eval_harmonic_windows_kernel")?,
            })
        })() {
            Ok(k) => k,
            Err(e) => {
                unsafe {
                    (api.cu_module_unload)(module);
                }
                drop(_guard);
                unsafe {
                    (api.cu_device_primary_ctx_release)(dev);
                }
                return Err(e);
            }
        };

        let mut lane_vec = Vec::with_capacity(NUM_GPU_LANES);
        for _ in 0..NUM_GPU_LANES {
            match CudaLane::init(&api) {
                Ok(l) => lane_vec.push(l),
                Err(e) => {
                    for l in &lane_vec {
                        l.release(&api);
                    }
                    unsafe {
                        (api.cu_module_unload)(module);
                    }
                    drop(_guard);
                    unsafe {
                        (api.cu_device_primary_ctx_release)(dev);
                    }
                    return Err(e);
                }
            }
        }
        let lanes: [CudaLane; NUM_GPU_LANES] = match lane_vec.try_into() {
            Ok(arr) => arr,
            Err(_) => unreachable!("lane_vec initialized with NUM_GPU_LANES elements"),
        };

        drop(_guard);

        let init_budget = VramBudget::from_free_total(free_bytes, total_bytes);
        let info = CudaDeviceInfo {
            name: dev_name,
            driver_version,
            compute_major: cc_maj,
            compute_minor: cc_min,
            sm_count,
            total_vram_mb: (total_bytes as u64) / (1024 * 1024),
            free_vram_mb: (free_bytes as u64) / (1024 * 1024),
            usable_vram_mb: (init_budget.usable_bytes as u64) / (1024 * 1024),
            compiler_mode,
            cache_path,
        };

        Ok(Self {
            api,
            dev,
            ctx,
            module,
            kernels,
            lanes,
            info,
        })
    }

    fn load_or_compile_module(
        api: &DriverApi,
        driver_version: c_int,
        cc_maj: c_int,
        cc_min: c_int,
    ) -> Result<(CUmodule, String, Option<String>), String> {
        let force_ptx = std::env::var("VAMPIRE_CUDA_FORCE_PTX")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let src_hash = fnv1a_64(KERNEL_SOURCE.as_bytes());
        let cc_num = cc_maj * 10 + cc_min;
        let c_dir = cache_dir();

        if !force_ptx {
            if let Ok(nvrtc) = NvrtcApi::load() {
                let (nmaj, nmin, max_cc) = nvrtc.max_supported_cc();
                let target_cc = cc_num.min(max_cc).max(75);
                let want_cubin = cc_num <= max_cc && nvrtc.get_cubin.is_some();
                let mode_tag = if want_cubin {
                    format!("nvrtc-cubin-sm_{target_cc}")
                } else {
                    format!("nvrtc-ptx-compute_{target_cc}")
                };
                let arch_flag = if want_cubin {
                    format!("sm_{target_cc}")
                } else {
                    format!("compute_{target_cc}")
                };

                let cache_file = c_dir.as_ref().map(|d| {
                    d.join(format!(
                        "v1_sm{cc_num}_drv{driver_version}_nvrtc{nmaj}_{nmin}_{arch_flag}_{src_hash:016x}.bin"
                    ))
                });

                if let Some(ref cp) = cache_file {
                    if let Ok(bytes) = std::fs::read(cp) {
                        if !bytes.is_empty() {
                            let img = ensure_ptx_nul(bytes);
                            let mut mod_handle: CUmodule = ptr::null_mut();
                            if unsafe {
                                (api.cu_module_load_data_ex)(
                                    &mut mod_handle,
                                    img.as_ptr() as *const c_void,
                                    0,
                                    ptr::null_mut(),
                                    ptr::null_mut(),
                                )
                            } == CUDA_SUCCESS
                            {
                                return Ok((
                                    mod_handle,
                                    format!("{mode_tag}(cached)"),
                                    Some(cp.to_string_lossy().into_owned()),
                                ));
                            }
                        }
                    }
                }

                // Compile via NVRTC (try CUBIN first if supported, else PTX)
                let compiled = nvrtc.compile(&arch_flag, want_cubin).or_else(|_| {
                    let ptx_flag = format!("compute_{target_cc}");
                    nvrtc.compile(&ptx_flag, false)
                });
                if let Ok(img) = compiled {
                    let img = ensure_ptx_nul(img);
                    let mut mod_handle: CUmodule = ptr::null_mut();
                    if api
                        .check(
                            unsafe {
                                (api.cu_module_load_data_ex)(
                                    &mut mod_handle,
                                    img.as_ptr() as *const c_void,
                                    0,
                                    ptr::null_mut(),
                                    ptr::null_mut(),
                                )
                            },
                            "cuModuleLoadDataEx(NVRTC)",
                        )
                        .is_ok()
                    {
                        let mut saved_path = None;
                        if let Some(ref cp) = cache_file {
                            if let Some(parent) = cp.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            let tmp = cp.with_extension(format!("tmp.{}", std::process::id()));
                            if std::fs::write(&tmp, &img).is_ok() {
                                if std::fs::rename(&tmp, cp).is_ok() {
                                    saved_path = Some(cp.to_string_lossy().into_owned());
                                } else {
                                    let _ = std::fs::remove_file(&tmp);
                                }
                            }
                        }
                        return Ok((mod_handle, mode_tag, saved_path));
                    }
                }
            }
        }

        // Embedded evergreen compute_75 PTX fallback (no toolkit / NVRTC required)
        let ptx_bytes = ensure_ptx_nul(EMBEDDED_PTX_75.as_bytes().to_vec());
        let mut mod_handle: CUmodule = ptr::null_mut();
        api.check(
            unsafe {
                (api.cu_module_load_data_ex)(
                    &mut mod_handle,
                    ptx_bytes.as_ptr() as *const c_void,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            "cuModuleLoadDataEx(embedded-ptx-75)",
        )?;
        Ok((mod_handle, "embedded-ptx-compute_75".to_string(), None))
    }

    #[inline]
    fn choose_warp_launch(max_m: usize) -> (u32, u32) {
        // Shared memory per warp: 6 * m i32s + 2 * m bytes (s_motif + s_tr) rounded to 16-byte alignment.
        let ints_per_warp = (6 * max_m + (2 * max_m).div_ceil(4) + 3) & !3;
        let bytes_per_warp = ints_per_warp * 4;
        let warps_per_block = if bytes_per_warp * 8 <= 44_000 {
            8
        } else if bytes_per_warp * 4 <= 44_000 {
            4
        } else if bytes_per_warp * 2 <= 44_000 {
            2
        } else {
            1
        };
        (warps_per_block as u32, ints_per_warp as u32)
    }

    #[inline]
    fn choose_warp_launch_notrace(max_m: usize) -> (u32, u32) {
        // Shared memory per warp for trace-free kernels: 6 * m i32s + m bytes (s_motif) rounded to 16B.
        let ints_per_warp = (6 * max_m + max_m.div_ceil(4) + 3) & !3;
        let bytes_per_warp = ints_per_warp * 4;
        let warps_per_block = if bytes_per_warp * 8 <= 44_000 {
            8
        } else if bytes_per_warp * 4 <= 44_000 {
            4
        } else if bytes_per_warp * 2 <= 44_000 {
            2
        } else {
            1
        };
        (warps_per_block as u32, ints_per_warp as u32)
    }

    #[inline]
    fn choose_warp_launch_for_notrace(max_m: usize, num_tasks: usize, sm_count: usize) -> (u32, u32) {
        let (max_wpb, smem_stride_ints) = Self::choose_warp_launch_notrace(max_m);
        let target_blocks = (sm_count.max(1) * 4) as u32;
        let mut wpb = max_wpb;
        while wpb > 1 && (num_tasks as u32).div_ceil(wpb) < target_blocks {
            wpb >>= 1;
        }
        (wpb, smem_stride_ints)
    }

    #[inline]
    fn choose_warp_launch_for(max_m: usize, num_tasks: usize, sm_count: usize) -> (u32, u32) {
        let (max_wpb, smem_stride_ints) = Self::choose_warp_launch(max_m);
        let target_blocks = (sm_count.max(1) * 4) as u32;
        let mut wpb = max_wpb;
        while wpb > 1 && (num_tasks as u32).div_ceil(wpb) < target_blocks {
            wpb >>= 1;
        }
        (wpb, smem_stride_ints)
    }

    #[inline]
    fn choose_consensus_launch(max_m: usize) -> (u32, u32) {
        // Consensus kernel uses 9 * m u16s per warp (s_prof[m*5] + s_ins[m*4]).
        let ints_per_warp = ((9 * max_m).div_ceil(2) + 3) & !3;
        let bytes_per_warp = ints_per_warp * 4;
        let warps_per_block = if bytes_per_warp * 8 <= 44_000 {
            8
        } else if bytes_per_warp * 4 <= 44_000 {
            4
        } else if bytes_per_warp * 2 <= 44_000 {
            2
        } else {
            1
        };
        (warps_per_block as u32, ints_per_warp as u32)
    }

    #[inline]
    fn choose_consensus_launch_for(max_m: usize, num_tasks: usize, sm_count: usize) -> (u32, u32) {
        let (max_wpb, smem_stride_ints) = Self::choose_consensus_launch(max_m);
        let target_blocks = (sm_count.max(1) * 4) as u32;
        let mut wpb = max_wpb;
        while wpb > 1 && (num_tasks as u32).div_ceil(wpb) < target_blocks {
            wpb >>= 1;
        }
        (wpb, smem_stride_ints)
    }

    #[inline]
    fn bucket_of_m(m: usize) -> usize {
        if m <= 128 {
            0
        } else if m <= 320 {
            1
        } else if m <= 640 {
            2
        } else {
            3
        }
    }

    #[inline]
    fn merge_small_buckets(buckets: &mut [Vec<usize>; 4], sm_count: usize) {
        let min_bucket = sm_count.clamp(64, 160);
        for b in 0..3 {
            if !buckets[b].is_empty() && buckets[b].len() < min_bucket && !buckets[b + 1].is_empty()
            {
                let drained = std::mem::take(&mut buckets[b]);
                buckets[b + 1].extend(drained);
            }
        }
    }

    /// Return the active GPU streaming multiprocessor count (at least 1).
    pub fn sm_count(&self) -> usize {
        self.info.sm_count.max(1) as usize
    }

    /// Query live free/total VRAM and compute dynamic budget (respecting `VAMPIRE_GPU_VRAM_LIMIT_MB`).
    pub fn query_vram_budget(&self) -> Result<VramBudget, String> {
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;
        Self::budget_from_driver(&self.api)
    }

    fn budget_from_driver(api: &DriverApi) -> Result<VramBudget, String> {
        let mut free_vram: usize = 0;
        let mut total_vram: usize = 0;
        api.check(
            unsafe { (api.cu_mem_get_info)(&mut free_vram, &mut total_vram) },
            "cuMemGetInfo",
        )?;
        Ok(VramBudget::from_free_total(free_vram, total_vram))
    }

    fn cached_budget_lane(
        api: &DriverApi,
        pool: &mut CudaScratchPool,
        lane_divisor: usize,
    ) -> Result<VramBudget, String> {
        let cur_lim = std::env::var("VAMPIRE_GPU_VRAM_LIMIT_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| mb as usize);
        let need_refresh = pool.cached_budget.is_none()
            || pool.cached_limit_mb != cur_lim
            || pool.budget_calls.is_multiple_of(64);
        pool.budget_calls = pool.budget_calls.wrapping_add(1);
        let b = if need_refresh {
            let fresh = Self::budget_from_driver(api)?;
            pool.cached_budget = Some(fresh);
            pool.cached_limit_mb = cur_lim;
            fresh
        } else {
            pool.cached_budget.unwrap()
        };
        Ok(if lane_divisor > 1 {
            b.divided(lane_divisor)
        } else {
            b
        })
    }

    /// Execute batched B-state cyclic roll-motif DP across `tasks` (all with `motif_len <= 1024`).
    /// Returns `(segments_per_task, overflow_task_indices)`.
    pub fn bstate_cyclic_dp_batch(
        &self,
        win_seqs: &[&[i8]],
        oriented_motifs: &[&[i8]],
        tasks: &[BStateGpuTask],
        params: &ScoringParams,
    ) -> Result<(Vec<Vec<GpuLocalSegment>>, Vec<usize>), String> {
        let num_tasks = tasks.len();
        if num_tasks == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let prof = std::env::var("VAMPIRE_CUDA_PROFILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let t_total_start = std::time::Instant::now();

        let lane = &self.lanes[0];
        let mut pool_guard = lane.pool.lock().map_err(|_| "CUDA lane mutex poisoned")?;
        let pool = &mut *pool_guard;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;

        let budget = Self::cached_budget_lane(&self.api, pool, 1)?;
        pool.trim_device_to(&self.api, budget.usable_bytes * 75 / 100);
        // Split double-buffered trace budget safely per slot within live VRAM constraints.
        let slot_budget = budget.trace_chunk_bytes;

        let t_pack = std::time::Instant::now();
        let mut win_offs = Vec::with_capacity(win_seqs.len());
        let mut total_seq_bytes = 0usize;
        for s in win_seqs {
            win_offs.push(total_seq_bytes as u64);
            total_seq_bytes += s.len();
        }
        pool.h_seqs.ensure_bytes(&self.api, total_seq_bytes)?;
        unsafe {
            let dst = pool.h_seqs.as_mut_slice::<i8>(total_seq_bytes);
            for (wi, s) in win_seqs.iter().enumerate() {
                let off = win_offs[wi] as usize;
                dst[off..off + s.len()].copy_from_slice(s);
            }
        }

        let mut motif_offs = Vec::with_capacity(oriented_motifs.len());
        let mut total_motif_bytes = 0usize;
        for m in oriented_motifs {
            motif_offs.push(total_motif_bytes as u32);
            total_motif_bytes += m.len();
        }
        pool.h_motifs.ensure_bytes(&self.api, total_motif_bytes)?;
        unsafe {
            let dst = pool.h_motifs.as_mut_slice::<i8>(total_motif_bytes);
            for (mi, m) in oriented_motifs.iter().enumerate() {
                let off = motif_offs[mi] as usize;
                dst[off..off + m.len()].copy_from_slice(m);
            }
        }

        pool.d_seqs.ensure_bytes(&self.api, total_seq_bytes)?;
        pool.d_motifs.ensure_bytes(&self.api, total_motif_bytes)?;
        if total_seq_bytes > 0 {
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.d_seqs.ptr,
                        pool.h_seqs.ptr as *const c_void,
                        total_seq_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(seqs)",
            )?;
        }
        if total_motif_bytes > 0 {
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.d_motifs.ptr,
                        pool.h_motifs.ptr as *const c_void,
                        total_motif_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(motifs)",
            )?;
        }

        let mut total_trace_bytes: u64 = 0;
        for t in tasks {
            total_trace_bytes = total_trace_bytes.saturating_add(
                (win_seqs[t.win_idx].len() as u64) * (oriented_motifs[t.motif_idx].len() as u64),
            );
        }
        // Single-pass direct mode: skip Pass 1 completely when dense trace fits cleanly in 1 small chunk!
        let skip_pass1 = total_trace_bytes <= (slot_budget.min(512 * 1024 * 1024) as u64)
            && num_tasks <= 2048;

        struct ActiveSpec {
            orig_idx: usize,
            max_m_bucket: usize,
            trace_bytes: usize,
            b_elems: usize,
            seg_cap: usize,
            ops_cap: usize,
            ops_packed_bytes: usize,
        }

        let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
        let mut pass1_ms = 0.0f64;

        let mut active: Vec<ActiveSpec> = Vec::new();
        if skip_pass1 {
            active.reserve(num_tasks);
            for (orig_idx, t) in tasks.iter().enumerate() {
                let n = win_seqs[t.win_idx].len();
                let m = oriented_motifs[t.motif_idx].len();
                if n == 0 || m == 0 {
                    continue;
                }
                let seg_cap = 128.min(n).max(1);
                let ops_cap = (n * 2 + 128).max(64);
                active.push(ActiveSpec {
                    orig_idx,
                    max_m_bucket: Self::bucket_of_m(m),
                    trace_bytes: n * m,
                    b_elems: n,
                    seg_cap,
                    ops_cap,
                    ops_packed_bytes: ops_cap.div_ceil(4),
                });
            }
        } else {
            let t_p1 = std::time::Instant::now();
            let mut buckets: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for (ti, t) in tasks.iter().enumerate() {
                let ml = oriented_motifs[t.motif_idx].len();
                buckets[Self::bucket_of_m(ml)].push(ti);
            }
            let mut reordered_to_orig = Vec::with_capacity(num_tasks);
            let mut bucket_ranges = [(0usize, 0usize, 0usize); 4];
            for (bi, b) in buckets.iter().enumerate() {
                let st = reordered_to_orig.len();
                let mut max_m = 0usize;
                for &ti in b {
                    reordered_to_orig.push(ti);
                    max_m = max_m.max(oriented_motifs[tasks[ti].motif_idx].len());
                }
                bucket_ranges[bi] = (st, b.len(), max_m);
            }

            let task_bytes = num_tasks * std::mem::size_of::<BStateTaskDesc>();
            pool.h_tasks.ensure_bytes(&self.api, task_bytes)?;
            unsafe {
                let slice = pool.h_tasks.as_mut_slice::<BStateTaskDesc>(num_tasks);
                for (ridx, &orig_idx) in reordered_to_orig.iter().enumerate() {
                    let t = &tasks[orig_idx];
                    slice[ridx] = BStateTaskDesc {
                        seq_off: win_offs[t.win_idx],
                        trace_off: 0,
                        b_off: 0,
                        seg_out_off: 0,
                        ops_out_off: 0,
                        seq_len: win_seqs[t.win_idx].len() as u32,
                        motif_off: motif_offs[t.motif_idx],
                        motif_len: oriented_motifs[t.motif_idx].len() as u32,
                        seg_open: t.seg_open,
                        seg_cap: 0,
                        ops_cap: 0,
                    };
                }
            }

            pool.d_tasks.ensure_bytes(&self.api, task_bytes)?;
            pool.d_final_b
                .ensure_bytes(&self.api, num_tasks * std::mem::size_of::<i32>())?;
            pool.d_n_exits
                .ensure_bytes(&self.api, num_tasks * std::mem::size_of::<u32>())?;

            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.d_tasks.ptr,
                        pool.h_tasks.ptr as *const c_void,
                        task_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(tasks)",
            )?;
            self.api
                .check(unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) }, "sync(s0)")?;

            let params_gpu = ScoringParamsGpu::from(params);
            for (bi, &(start, len, max_m)) in bucket_ranges.iter().enumerate() {
                if len == 0 || max_m == 0 {
                    continue;
                }
                let stream = lane.streams[bi & 1];
                let (warps_per_blk, smem_stride_ints) = Self::choose_warp_launch(max_m);
                let grid_x = (len as u32).div_ceil(warps_per_blk);
                let block_x = warps_per_blk * 32;
                let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                let mut arg_seqs = pool.d_seqs.ptr;
                let mut arg_motifs = pool.d_motifs.ptr;
                let mut arg_tasks =
                    pool.d_tasks.ptr + (start * std::mem::size_of::<BStateTaskDesc>()) as u64;
                let mut arg_n = len as u32;
                let mut arg_wpb = warps_per_blk;
                let mut arg_stride = smem_stride_ints;
                let mut arg_params = params_gpu;
                let mut arg_fb = pool.d_final_b.ptr + (start * std::mem::size_of::<i32>()) as u64;
                let mut arg_ne = pool.d_n_exits.ptr + (start * std::mem::size_of::<u32>()) as u64;

                let mut args: [*mut c_void; 9] = [
                    &mut arg_seqs as *mut _ as *mut c_void,
                    &mut arg_motifs as *mut _ as *mut c_void,
                    &mut arg_tasks as *mut _ as *mut c_void,
                    &mut arg_n as *mut _ as *mut c_void,
                    &mut arg_wpb as *mut _ as *mut c_void,
                    &mut arg_stride as *mut _ as *mut c_void,
                    &mut arg_params as *mut _ as *mut c_void,
                    &mut arg_fb as *mut _ as *mut c_void,
                    &mut arg_ne as *mut _ as *mut c_void,
                ];
                self.api.check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.kernels.bstate_score,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            smem_bytes,
                            stream,
                            args.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(bstate_score)",
                )?;
            }

            pool.h_final_b
                .ensure_bytes(&self.api, num_tasks * std::mem::size_of::<i32>())?;
            pool.h_n_exits
                .ensure_bytes(&self.api, num_tasks * std::mem::size_of::<u32>())?;
            for st in lane.streams {
                self.api
                    .check(unsafe { (self.api.cu_stream_synchronize)(st) }, "sync(pass1)")?;
            }
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.h_final_b.ptr as *mut c_void,
                        pool.d_final_b.ptr,
                        num_tasks * std::mem::size_of::<i32>(),
                        lane.streams[0],
                    )
                },
                "cuMemcpyDtoHAsync(final_b)",
            )?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.h_n_exits.ptr as *mut c_void,
                        pool.d_n_exits.ptr,
                        num_tasks * std::mem::size_of::<u32>(),
                        lane.streams[1],
                    )
                },
                "cuMemcpyDtoHAsync(n_exits)",
            )?;
            for st in lane.streams {
                self.api
                    .check(unsafe { (self.api.cu_stream_synchronize)(st) }, "sync(pass1_copy)")?;
            }

            let fb_slice = unsafe { pool.h_final_b.as_slice::<i32>(num_tasks) };
            let ne_slice = unsafe { pool.h_n_exits.as_slice::<u32>(num_tasks) };
            for ridx in 0..num_tasks {
                if fb_slice[ridx] > 0 && ne_slice[ridx] > 0 {
                    let orig_idx = reordered_to_orig[ridx];
                    let t = &tasks[orig_idx];
                    let n = win_seqs[t.win_idx].len();
                    let m = oriented_motifs[t.motif_idx].len();
                    let ne = ne_slice[ridx] as usize;
                    // Cap seg_cap at 128 (`<=2 KB`/task D2H); rare >128-seg pathological tasks fall back via `overflow`.
                    let seg_cap = ne.min(128).min(n).max(1);
                    let ops_cap = (n * 2 + 128).max(64);
                    active.push(ActiveSpec {
                        orig_idx,
                        max_m_bucket: Self::bucket_of_m(m),
                        trace_bytes: n * m,
                        b_elems: n,
                        seg_cap,
                        ops_cap,
                        ops_packed_bytes: ops_cap.div_ceil(4),
                    });
                }
            }
            pass1_ms = t_p1.elapsed().as_secs_f64() * 1000.0;
        }

        let mut results: Vec<Vec<GpuLocalSegment>> = vec![Vec::new(); num_tasks];
        if active.is_empty() {
            if prof {
                eprintln!(
                    "[vampire-cuda-prof] tasks={} active=0 total={:.2}ms pack={:.2}ms pass1={:.2}ms",
                    num_tasks,
                    t_total_start.elapsed().as_secs_f64() * 1000.0,
                    pack_ms,
                    pass1_ms
                );
            }
            return Ok((results, Vec::new()));
        }
        let n_active = active.len();

        // Sort active tasks by m-bucket for coherent SMEM sizing
        active.sort_unstable_by_key(|a| (a.max_m_bucket, a.orig_idx));

        let mut chunks: Vec<Vec<ActiveSpec>> = Vec::new();
        let mut cur_chunk: Vec<ActiveSpec> = Vec::new();
        let mut cur_bytes = 0usize;
        let mut cur_bucket = active[0].max_m_bucket;
        for item in active {
            let item_bytes = item.trace_bytes
                + item.b_elems * 4
                + item.seg_cap * std::mem::size_of::<SegmentHeaderGpu>()
                + item.ops_packed_bytes
                + 128;
            if !cur_chunk.is_empty()
                && (item.max_m_bucket != cur_bucket || cur_bytes + item_bytes > slot_budget)
            {
                chunks.push(std::mem::take(&mut cur_chunk));
                cur_bytes = 0;
            }
            cur_bucket = item.max_m_bucket;
            cur_bytes += item_bytes;
            cur_chunk.push(item);
        }
        if !cur_chunk.is_empty() {
            chunks.push(cur_chunk);
        }

        if skip_pass1 {
            // Make sure initial seqs/motifs uploads complete before Pass 2 stream 0/1 use them
            self.api
                .check(unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) }, "sync(direct_up)")?;
        }

        let t_p2 = std::time::Instant::now();
        let n_chunks = chunks.len();
        let mut total_d2h_bytes: u64 = 0;
        let mut overflow_indices: Vec<usize> = Vec::new();

        struct PendingMeta {
            cn: usize,
            seg_total: usize,
            ops_packed_total: usize,
            orig_indices: Vec<usize>,
            seg_offs: Vec<usize>,
            ops_byte_offs: Vec<usize>,
        }

        let mut pending: [Option<PendingMeta>; 2] = [None, None];
        struct StreamDrain<'a>(&'a DriverApi, [CUstream; 5]);
        impl Drop for StreamDrain<'_> {
            fn drop(&mut self) {
                for st in self.1 {
                    unsafe {
                        (self.0.cu_stream_synchronize)(st);
                    }
                }
            }
        }
        let _drain = StreamDrain(&self.api, lane.streams);

        let params_gpu = ScoringParamsGpu::from(params);

        let decode_slot = |slot_idx: usize,
                           meta_opt: &mut Option<PendingMeta>,
                           slot_pool: &Pass2SlotPool,
                           out_res: &mut Vec<Vec<GpuLocalSegment>>,
                           out_ovf: &mut Vec<usize>|
         -> Result<(), String> {
            const OP_LUT: [u8; 4] = [b'=', b'X', b'I', b'D'];
            let Some(meta) = meta_opt.take() else {
                return Ok(());
            };
            self.api.check(
                unsafe { (self.api.cu_stream_synchronize)(lane.streams[slot_idx]) },
                "sync(pass2_slot)",
            )?;
            let segs = unsafe { slot_pool.h_segs.as_slice::<SegmentHeaderGpu>(meta.seg_total) };
            let n_segs = unsafe { slot_pool.h_n_segs.as_slice::<u32>(meta.cn) };
            let ops = unsafe { slot_pool.h_ops.as_slice::<u8>(meta.ops_packed_total) };
            let ovf = unsafe { slot_pool.h_overflow.as_slice::<u8>(meta.cn) };
            for i in 0..meta.orig_indices.len() {
                let orig = meta.orig_indices[i];
                if ovf[i] != 0 {
                    out_ovf.push(orig);
                    continue;
                }
                let cnt = n_segs[i] as usize;
                let s_base = meta.seg_offs[i];
                let o_byte_base = meta.ops_byte_offs[i];
                let my_packed = &ops[o_byte_base..];
                let mut vec_segs = Vec::with_capacity(cnt);
                for j in (0..cnt).rev() {
                    let h = &segs[s_base + j];
                    let ops_s = h.ops_off as usize;
                    let ops_l = h.ops_len as usize;
                    let mut seg_ops = Vec::with_capacity(ops_l);
                    for k in ops_s..(ops_s + ops_l) {
                        let code = (my_packed[k >> 2] >> ((k & 3) << 1)) & 3;
                        seg_ops.push(OP_LUT[code as usize]);
                    }
                    vec_segs.push(GpuLocalSegment {
                        start: h.start as usize,
                        start_j: h.start_j as usize,
                        ops: seg_ops,
                    });
                }
                out_res[orig] = vec_segs;
            }
            Ok(())
        };

        for (cidx, chunk) in chunks.into_iter().enumerate() {
            let slot_idx = cidx & 1;
            decode_slot(
                slot_idx,
                &mut pending[slot_idx],
                &pool.slots[slot_idx],
                &mut results,
                &mut overflow_indices,
            )?;

            let cn = chunk.len();
            let mut max_m = 0usize;
            let mut trace_total = 0usize;
            let mut b_total = 0usize;
            let mut seg_total = 0usize;
            let mut ops_packed_total = 0usize;
            let mut orig_indices = Vec::with_capacity(cn);
            let mut seg_offs = Vec::with_capacity(cn);
            let mut ops_byte_offs = Vec::with_capacity(cn);

            let sp = &mut pool.slots[slot_idx];
            sp.h_ctasks
                .ensure_bytes(&self.api, cn * std::mem::size_of::<BStateTaskDesc>())?;
            unsafe {
                let ts = sp.h_ctasks.as_mut_slice::<BStateTaskDesc>(cn);
                for (i, a) in chunk.iter().enumerate() {
                    let t = &tasks[a.orig_idx];
                    let m = oriented_motifs[t.motif_idx].len();
                    max_m = max_m.max(m);
                    orig_indices.push(a.orig_idx);
                    seg_offs.push(seg_total);
                    ops_byte_offs.push(ops_packed_total);

                    ts[i] = BStateTaskDesc {
                        seq_off: win_offs[t.win_idx],
                        trace_off: trace_total as u64,
                        b_off: b_total as u64,
                        seg_out_off: seg_total as u64,
                        ops_out_off: ops_packed_total as u64,
                        seq_len: win_seqs[t.win_idx].len() as u32,
                        motif_off: motif_offs[t.motif_idx],
                        motif_len: m as u32,
                        seg_open: t.seg_open,
                        seg_cap: a.seg_cap as u32,
                        ops_cap: a.ops_cap as u32,
                    };

                    trace_total += a.trace_bytes;
                    b_total += a.b_elems;
                    seg_total += a.seg_cap;
                    ops_packed_total += a.ops_packed_bytes;
                }
            }

            sp.d_ctasks
                .ensure_bytes(&self.api, cn * std::mem::size_of::<BStateTaskDesc>())?;
            sp.d_trace.ensure_bytes(&self.api, trace_total)?;
            sp.d_btrace
                .ensure_bytes(&self.api, b_total * std::mem::size_of::<i32>())?;
            sp.d_segs
                .ensure_bytes(&self.api, seg_total * std::mem::size_of::<SegmentHeaderGpu>())?;
            sp.d_n_segs
                .ensure_bytes(&self.api, cn * std::mem::size_of::<u32>())?;
            sp.d_ops.ensure_bytes(&self.api, ops_packed_total)?;
            sp.d_ops_used
                .ensure_bytes(&self.api, cn * std::mem::size_of::<u32>())?;
            sp.d_ovf.ensure_bytes(&self.api, cn)?;

            let stream = lane.streams[slot_idx];
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        sp.d_ctasks.ptr,
                        sp.h_ctasks.ptr as *const c_void,
                        cn * std::mem::size_of::<BStateTaskDesc>(),
                        stream,
                    )
                },
                "cuMemcpyHtoDAsync(ctasks)",
            )?;

            let (warps_per_blk, smem_stride_ints) = Self::choose_warp_launch(max_m);
            let grid_x = (cn as u32).div_ceil(warps_per_blk);
            let block_x = warps_per_blk * 32;
            let smem_bytes = warps_per_blk * smem_stride_ints * 4;
            let mut arg_seqs = pool.d_seqs.ptr;
            let mut arg_motifs = pool.d_motifs.ptr;
            let mut arg_ct = sp.d_ctasks.ptr;
            let mut arg_cn = cn as u32;
            let mut arg_wpb = warps_per_blk;
            let mut arg_stride = smem_stride_ints;
            let mut arg_params = params_gpu;
            let mut arg_tr = sp.d_trace.ptr;
            let mut arg_bt = sp.d_btrace.ptr;
            let mut args_fill: [*mut c_void; 9] = [
                &mut arg_seqs as *mut _ as *mut c_void,
                &mut arg_motifs as *mut _ as *mut c_void,
                &mut arg_ct as *mut _ as *mut c_void,
                &mut arg_cn as *mut _ as *mut c_void,
                &mut arg_wpb as *mut _ as *mut c_void,
                &mut arg_stride as *mut _ as *mut c_void,
                &mut arg_params as *mut _ as *mut c_void,
                &mut arg_tr as *mut _ as *mut c_void,
                &mut arg_bt as *mut _ as *mut c_void,
            ];
            self.api.check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.kernels.bstate_fill_trace,
                        grid_x,
                        1,
                        1,
                        block_x,
                        1,
                        1,
                        smem_bytes,
                        stream,
                        args_fill.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel(bstate_fill_trace)",
            )?;

            let tb_block = 128u32;
            let tb_grid = (cn as u32).div_ceil(tb_block);
            let mut arg_segs = sp.d_segs.ptr;
            let mut arg_nsegs = sp.d_n_segs.ptr;
            let mut arg_ops = sp.d_ops.ptr;
            let mut arg_ops_used = sp.d_ops_used.ptr;
            let mut arg_ovf = sp.d_ovf.ptr;
            let mut args_tb: [*mut c_void; 11] = [
                &mut arg_seqs as *mut _ as *mut c_void,
                &mut arg_motifs as *mut _ as *mut c_void,
                &mut arg_ct as *mut _ as *mut c_void,
                &mut arg_cn as *mut _ as *mut c_void,
                &mut arg_tr as *mut _ as *mut c_void,
                &mut arg_bt as *mut _ as *mut c_void,
                &mut arg_segs as *mut _ as *mut c_void,
                &mut arg_nsegs as *mut _ as *mut c_void,
                &mut arg_ops as *mut _ as *mut c_void,
                &mut arg_ops_used as *mut _ as *mut c_void,
                &mut arg_ovf as *mut _ as *mut c_void,
            ];
            self.api.check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.kernels.bstate_traceback,
                        tb_grid,
                        1,
                        1,
                        tb_block,
                        1,
                        1,
                        0,
                        stream,
                        args_tb.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel(bstate_traceback)",
            )?;

            let segs_bytes = seg_total * std::mem::size_of::<SegmentHeaderGpu>();
            let n_segs_bytes = cn * std::mem::size_of::<u32>();
            sp.h_segs.ensure_bytes(&self.api, segs_bytes)?;
            sp.h_n_segs.ensure_bytes(&self.api, n_segs_bytes)?;
            sp.h_ops.ensure_bytes(&self.api, ops_packed_total)?;
            sp.h_overflow.ensure_bytes(&self.api, cn)?;

            total_d2h_bytes += (segs_bytes + n_segs_bytes + ops_packed_total + cn) as u64;

            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        sp.h_segs.ptr as *mut c_void,
                        sp.d_segs.ptr,
                        segs_bytes,
                        stream,
                    )
                },
                "cuMemcpyDtoHAsync(segs)",
            )?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        sp.h_n_segs.ptr as *mut c_void,
                        sp.d_n_segs.ptr,
                        n_segs_bytes,
                        stream,
                    )
                },
                "cuMemcpyDtoHAsync(n_segs)",
            )?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        sp.h_ops.ptr as *mut c_void,
                        sp.d_ops.ptr,
                        ops_packed_total,
                        stream,
                    )
                },
                "cuMemcpyDtoHAsync(ops)",
            )?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        sp.h_overflow.ptr as *mut c_void,
                        sp.d_ovf.ptr,
                        cn,
                        stream,
                    )
                },
                "cuMemcpyDtoHAsync(ovf)",
            )?;

            pending[slot_idx] = Some(PendingMeta {
                cn,
                seg_total,
                ops_packed_total,
                orig_indices,
                seg_offs,
                ops_byte_offs,
            });
        }

        decode_slot(
            0,
            &mut pending[0],
            &pool.slots[0],
            &mut results,
            &mut overflow_indices,
        )?;
        decode_slot(
            1,
            &mut pending[1],
            &pool.slots[1],
            &mut results,
            &mut overflow_indices,
        )?;

        if prof {
            let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;
            let pass2_ms = t_p2.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[vampire-cuda-prof] tasks={} active={} chunks={} skip_p1={} h2d_seq_mb={:.2} d2h_mb={:.2} | pack={:.1}ms pass1={:.1}ms pass2+d2h={:.1}ms total={:.1}ms",
                num_tasks,
                n_active,
                n_chunks,
                skip_pass1,
                (total_seq_bytes + total_motif_bytes) as f64 / (1024.0 * 1024.0),
                total_d2h_bytes as f64 / (1024.0 * 1024.0),
                pack_ms,
                pass1_ms,
                pass2_ms,
                total_ms
            );
        }

        Ok((results, overflow_indices))
    }

    /// Execute batched 2-row cyclic forward DP scoring (`dp.rs:cyclic_dp_forward_2row` equivalent).
    /// Automatically compacts only referenced `(seq_idx, start, len)` slices and chunks strictly
    /// within `query_vram_budget()` so multi-gigabase contigs work safely on 4 GB / 8 GB / 24 GB GPUs.
    pub fn forward_2row_batch(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ForwardGpuTask],
        params: &ScoringParams,
    ) -> Result<Vec<ForwardScore>, String> {
        self.forward_2row_batch_mixed(contigs, motifs, tasks, params, params)
    }

    /// Mixed strict/relaxed batched 2-row cyclic forward DP scoring selected per-task via `ForwardGpuTask.is_relaxed`.
    pub fn forward_2row_batch_mixed(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ForwardGpuTask],
        params_strict: &ScoringParams,
        params_relaxed: &ScoringParams,
    ) -> Result<Vec<ForwardScore>, String> {
        let num_tasks = tasks.len();
        if num_tasks == 0 {
            return Ok(Vec::new());
        }

        let lane = &self.lanes[1];
        let mut pool_guard = lane.pool.lock().map_err(|_| "CUDA lane mutex poisoned")?;
        let pool = &mut *pool_guard;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;
        let budget = Self::cached_budget_lane(&self.api, pool, NUM_GPU_LANES)?;
        pool.trim_device_to(&self.api, budget.usable_bytes * 75 / 100);
        let io_budget = budget.io_chunk_bytes.max(4 * 1024 * 1024);

        let mut out = vec![
            ForwardScore {
                score: 0,
                end_j: 0,
                end_state: 0,
            };
            num_tasks
        ];

        // Chunk tasks cleanly within `io_budget` while deduplicating seq sub-slices & motifs per chunk.
        let mut idx = 0usize;
        while idx < num_tasks {
            let mut chunk_indices: Vec<usize> = Vec::new();
            let mut uniq_seq: FxHashMap<(usize, usize, usize), u64> = FxHashMap::default();
            let mut uniq_motif: FxHashMap<usize, u32> = FxHashMap::default();
            let mut last_sk: Option<(usize, usize, usize)> = None;
            let mut chunk_seqs: Vec<&[i8]> = Vec::new();
            let mut chunk_motifs: Vec<&[i8]> = Vec::new();
            let mut seq_bytes = 0usize;
            let mut motif_bytes = 0usize;

            while idx < num_tasks {
                let t = &tasks[idx];
                let sk = (t.seq_idx, t.start, t.len);
                let same_as_last = last_sk == Some(sk);
                let seq_present = same_as_last || uniq_seq.contains_key(&sk);
                let add_seq = if seq_present { 0 } else { t.len };
                let add_m = if uniq_motif.contains_key(&t.motif_idx) {
                    0
                } else {
                    motifs[t.motif_idx].len()
                };
                let est = seq_bytes
                    + add_seq
                    + motif_bytes
                    + add_m
                    + (chunk_indices.len() + 1)
                        * (std::mem::size_of::<ForwardTaskDesc>()
                            + std::mem::size_of::<ForwardResultGpu>());
                if !chunk_indices.is_empty() && est > io_budget {
                    break;
                }
                if !seq_present {
                    uniq_seq.insert(sk, seq_bytes as u64);
                    chunk_seqs.push(&contigs[t.seq_idx][t.start..t.start + t.len]);
                    seq_bytes += t.len;
                }
                last_sk = Some(sk);
                if !uniq_motif.contains_key(&t.motif_idx) {
                    uniq_motif.insert(t.motif_idx, motif_bytes as u32);
                    let ms = motifs[t.motif_idx];
                    chunk_motifs.push(ms);
                    motif_bytes += ms.len();
                }
                chunk_indices.push(idx);
                idx += 1;
            }

            let cn = chunk_indices.len();
            pool.h_seqs.ensure_bytes(&self.api, seq_bytes)?;
            unsafe {
                let dst = pool.h_seqs.as_mut_slice::<i8>(seq_bytes);
                let mut cur = 0usize;
                for s in &chunk_seqs {
                    dst[cur..cur + s.len()].copy_from_slice(s);
                    cur += s.len();
                }
            }
            pool.h_motifs.ensure_bytes(&self.api, motif_bytes)?;
            unsafe {
                let dst = pool.h_motifs.as_mut_slice::<i8>(motif_bytes);
                let mut cur = 0usize;
                for m in &chunk_motifs {
                    dst[cur..cur + m.len()].copy_from_slice(m);
                    cur += m.len();
                }
            }

            // Bucket by `m` and sort descending by sequence length (LPT) to avoid intra-warp stalls
            let sm_count = self.info.sm_count.max(1) as usize;
            let mut buckets: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for &ti in &chunk_indices {
                let ml = motifs[tasks[ti].motif_idx].len();
                buckets[Self::bucket_of_m(ml)].push(ti);
            }
            Self::merge_small_buckets(&mut buckets, sm_count);
            let mut reordered = Vec::with_capacity(cn);
            let mut bucket_ranges = [(0usize, 0usize, 0usize); 4];
            for (bi, b) in buckets.iter_mut().enumerate() {
                b.sort_unstable_by(|&a, &b_idx| tasks[b_idx].len.cmp(&tasks[a].len));
                let st = reordered.len();
                let mut max_m = 0usize;
                for &ti in b.iter() {
                    reordered.push(ti);
                    max_m = max_m.max(motifs[tasks[ti].motif_idx].len());
                }
                bucket_ranges[bi] = (st, b.len(), max_m);
            }

            let task_bytes = cn * std::mem::size_of::<ForwardTaskDesc>();
            let res_bytes = cn * std::mem::size_of::<ForwardResultGpu>();
            pool.h_tasks.ensure_bytes(&self.api, task_bytes)?;
            unsafe {
                let ts = pool.h_tasks.as_mut_slice::<ForwardTaskDesc>(cn);
                for (ridx, &orig) in reordered.iter().enumerate() {
                    let t = &tasks[orig];
                    ts[ridx] = ForwardTaskDesc {
                        seq_off: uniq_seq[&(t.seq_idx, t.start, t.len)],
                        seq_len: t.len as u32,
                        motif_off: uniq_motif[&t.motif_idx],
                        motif_len: motifs[t.motif_idx].len() as u32,
                        band_half_width: t.band_half_width as u32,
                        reverse_seq: u32::from(t.reverse_seq),
                        is_relaxed: u32::from(t.is_relaxed),
                    };
                }
            }

            pool.d_seqs.ensure_bytes(&self.api, seq_bytes)?;
            pool.d_motifs.ensure_bytes(&self.api, motif_bytes)?;
            pool.d_tasks.ensure_bytes(&self.api, task_bytes)?;
            pool.scan_d_a.ensure_bytes(&self.api, res_bytes)?;
            pool.scan_h_u32_a.ensure_bytes(&self.api, res_bytes)?;

            if seq_bytes > 0 {
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.d_seqs.ptr,
                            pool.h_seqs.ptr as *const c_void,
                            seq_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(fwd_seqs)",
                )?;
            }
            if motif_bytes > 0 {
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.d_motifs.ptr,
                            pool.h_motifs.ptr as *const c_void,
                            motif_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(fwd_motifs)",
                )?;
            }
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.d_tasks.ptr,
                        pool.h_tasks.ptr as *const c_void,
                        task_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(fwd_tasks)",
            )?;
            let params_strict_gpu = ScoringParamsGpu::from(params_strict);
            let params_relaxed_gpu = ScoringParamsGpu::from(params_relaxed);
            let mut active_mask: u8 = 0;
            for (bi, &(_, len, max_m)) in bucket_ranges.iter().enumerate() {
                if len > 0 && max_m > 0 {
                    active_mask |= 1u8 << bi;
                }
            }
            let multi_stream = active_mask.count_ones() > 1;
            if multi_stream {
                lane.fork_streams_from_0(&self.api, active_mask)?;
            }
            for (bi, &(start, len, max_m)) in bucket_ranges.iter().enumerate() {
                if len == 0 || max_m == 0 {
                    continue;
                }
                let (warps_per_blk, smem_stride_ints) =
                    Self::choose_warp_launch_for_notrace(max_m, len, sm_count);
                let grid_x = (len as u32).div_ceil(warps_per_blk);
                let block_x = warps_per_blk * 32;
                let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                let mut arg_seqs = pool.d_seqs.ptr;
                let mut arg_motifs = pool.d_motifs.ptr;
                let mut arg_tasks =
                    pool.d_tasks.ptr + (start * std::mem::size_of::<ForwardTaskDesc>()) as u64;
                let mut arg_n = len as u32;
                let mut arg_wpb = warps_per_blk;
                let mut arg_stride = smem_stride_ints;
                let mut arg_params_strict = params_strict_gpu;
                let mut arg_params_relaxed = params_relaxed_gpu;
                let mut arg_res = pool.scan_d_a.ptr
                    + (start * std::mem::size_of::<ForwardResultGpu>()) as u64;

                let mut args: [*mut c_void; 9] = [
                    &mut arg_seqs as *mut _ as *mut c_void,
                    &mut arg_motifs as *mut _ as *mut c_void,
                    &mut arg_tasks as *mut _ as *mut c_void,
                    &mut arg_n as *mut _ as *mut c_void,
                    &mut arg_wpb as *mut _ as *mut c_void,
                    &mut arg_stride as *mut _ as *mut c_void,
                    &mut arg_params_strict as *mut _ as *mut c_void,
                    &mut arg_params_relaxed as *mut _ as *mut c_void,
                    &mut arg_res as *mut _ as *mut c_void,
                ];
                self.api.check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.kernels.forward_2row,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            smem_bytes,
                            lane.stream_for_bucket(active_mask, bi),
                            args.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(forward_2row)",
                )?;
            }
            if multi_stream {
                lane.join_streams_to_0(&self.api, active_mask)?;
            }

            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.scan_h_u32_a.ptr as *mut c_void,
                        pool.scan_d_a.ptr,
                        res_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyDtoHAsync(fwd_res)",
            )?;
            self.api.check(
                unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                "sync(fwd_d2h)",
            )?;

            let rs = unsafe { pool.scan_h_u32_a.as_slice::<ForwardResultGpu>(cn) };
            for (ridx, &orig) in reordered.iter().enumerate() {
                let r = rs[ridx];
                out[orig] = ForwardScore {
                    score: r.score,
                    end_j: r.end_j as usize,
                    end_state: r.end_state as u8,
                };
            }
        }
        Ok(out)
    }

    /// Execute 2-kernel seed-parallel Phase-0 seed screening
    /// (`phase0_eval_seed_kernel` across seeds + `phase0_finalize_kernel` per task)
    /// entirely in SMEM with 0 global trace memory.
    pub fn phase0_seed_screen_batch(
        &self,
        contigs: &[&[i8]],
        tasks: &[Phase0GpuTask],
        params_strict: &ScoringParams,
        params_relaxed: &ScoringParams,
    ) -> Result<Vec<Phase0GpuResult>, String> {
        let num_tasks = tasks.len();
        if num_tasks == 0 {
            return Ok(Vec::new());
        }
        if let Some(bad) = tasks.iter().find(|t| t.period > MAX_GPU_MOTIF_LEN) {
            return Err(format!(
                "phase0_seed_screen_batch period {} exceeds MAX_GPU_MOTIF_LEN {}",
                bad.period, MAX_GPU_MOTIF_LEN
            ));
        }

        let lane = &self.lanes[0];
        let mut pool_guard = lane.pool.lock().map_err(|_| "CUDA lane mutex poisoned")?;
        let pool = &mut *pool_guard;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;
        let budget = Self::cached_budget_lane(&self.api, pool, NUM_GPU_LANES)?;
        pool.trim_device_to(&self.api, budget.usable_bytes * 75 / 100);
        let io_budget = budget.io_chunk_bytes.max(4 * 1024 * 1024);

        let mut out = vec![Phase0GpuResult::default(); num_tasks];

        let mut idx = 0usize;
        while idx < num_tasks {
            let mut chunk_indices: Vec<usize> = Vec::new();
            let mut uniq_seq: FxHashMap<(usize, usize, usize), u64> = FxHashMap::default();
            let mut last_sk: Option<(usize, usize, usize)> = None;
            let mut chunk_seqs: Vec<&[i8]> = Vec::new();
            let mut seq_bytes = 0usize;
            let mut total_seeds = 0usize;

            while idx < num_tasks {
                let t = &tasks[idx];
                let ns = t.n_seeds.min(6);
                let sk = (t.seq_idx, t.win_start, t.win_len);
                let same_as_last = last_sk == Some(sk);
                let seq_present = same_as_last || uniq_seq.contains_key(&sk);
                let add_seq = if seq_present { 0 } else { t.win_len };
                let next_seeds = total_seeds + ns;
                let est = seq_bytes
                    + add_seq
                    + (chunk_indices.len() + 1)
                        * (std::mem::size_of::<Phase0TaskDesc>()
                            + std::mem::size_of::<Phase0ResultGpu>())
                    + next_seeds
                        * (std::mem::size_of::<Phase0SeedJob>()
                            + std::mem::size_of::<Phase0SeedOut>());
                if !chunk_indices.is_empty() && est > io_budget {
                    break;
                }
                if !seq_present {
                    uniq_seq.insert(sk, seq_bytes as u64);
                    chunk_seqs.push(&contigs[t.seq_idx][t.win_start..t.win_start + t.win_len]);
                    seq_bytes += t.win_len;
                }
                last_sk = Some(sk);
                chunk_indices.push(idx);
                total_seeds = next_seeds;
                idx += 1;
            }

            let cn = chunk_indices.len();
            pool.h_seqs.ensure_bytes(&self.api, seq_bytes)?;
            unsafe {
                let dst = pool.h_seqs.as_mut_slice::<i8>(seq_bytes);
                let mut cur = 0usize;
                for s in &chunk_seqs {
                    dst[cur..cur + s.len()].copy_from_slice(s);
                    cur += s.len();
                }
            }

            let sm_count = self.info.sm_count.max(1) as usize;
            let mut buckets: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for &ti in &chunk_indices {
                buckets[Self::bucket_of_m(tasks[ti].period)].push(ti);
            }
            Self::merge_small_buckets(&mut buckets, sm_count);
            let mut reordered = Vec::with_capacity(cn);
            let mut bucket_ranges = [(0usize, 0usize, 0usize, 0usize, 0usize); 4];
            let mut seed_cursor = 0usize;
            for (bi, b) in buckets.iter_mut().enumerate() {
                b.sort_unstable_by(|&a, &b_idx| tasks[b_idx].period.cmp(&tasks[a].period));
                let t_start = reordered.len();
                let s_start = seed_cursor;
                let mut max_m = 0usize;
                for &ti in b.iter() {
                    reordered.push(ti);
                    max_m = max_m.max(tasks[ti].period);
                    seed_cursor += tasks[ti].n_seeds.min(6);
                }
                bucket_ranges[bi] = (t_start, b.len(), s_start, seed_cursor - s_start, max_m);
            }

            let task_bytes = cn * std::mem::size_of::<Phase0TaskDesc>();
            let res_bytes = cn * std::mem::size_of::<Phase0ResultGpu>();
            let seed_jobs_bytes = seed_cursor * std::mem::size_of::<Phase0SeedJob>();
            let seed_out_bytes = seed_cursor * std::mem::size_of::<Phase0SeedOut>();

            pool.h_tasks.ensure_bytes(&self.api, task_bytes)?;
            pool.scan_h_u32_b.ensure_bytes(&self.api, seed_jobs_bytes)?;
            unsafe {
                let ts = pool.h_tasks.as_mut_slice::<Phase0TaskDesc>(cn);
                let js = pool.scan_h_u32_b.as_mut_slice::<Phase0SeedJob>(seed_cursor);
                let mut sj_idx = 0usize;
                for (ridx, &orig) in reordered.iter().enumerate() {
                    let t = &tasks[orig];
                    let win_off = uniq_seq[&(t.seq_idx, t.win_start, t.win_len)];
                    let core_off = win_off + (t.core_rel_start as u64);
                    let ns = t.n_seeds.min(6);
                    let mut offs = [0u32; 6];
                    for (k, o) in offs.iter_mut().enumerate() {
                        *o = t.seed_offsets[k] as u32;
                    }
                    let seed_base = sj_idx as u32;
                    for si in 0..ns {
                        js[sj_idx] = Phase0SeedJob {
                            core_off,
                            core_len: t.core_len as u32,
                            period: t.period as u32,
                            seed_bw: t.seed_bw as u32,
                            off: offs[si],
                            _pad0: 0,
                            _pad1: 0,
                        };
                        sj_idx += 1;
                    }
                    ts[ridx] = Phase0TaskDesc {
                        win_off,
                        win_len: t.win_len as u32,
                        core_rel_start: t.core_rel_start as u32,
                        core_len: t.core_len as u32,
                        period: t.period as u32,
                        seed_base,
                        n_seeds: ns as u32,
                        fold: u32::from(t.fold),
                        seed_offsets: offs,
                        _pad: 0,
                    };
                }
            }

            pool.d_seqs.ensure_bytes(&self.api, seq_bytes)?;
            pool.d_tasks.ensure_bytes(&self.api, task_bytes)?;
            pool.scan_d_a.ensure_bytes(&self.api, res_bytes)?;
            pool.scan_d_b.ensure_bytes(&self.api, seed_jobs_bytes)?;
            pool.scan_d_c.ensure_bytes(&self.api, seed_out_bytes)?;
            pool.scan_h_u32_a.ensure_bytes(&self.api, res_bytes)?;

            if seq_bytes > 0 {
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.d_seqs.ptr,
                            pool.h_seqs.ptr as *const c_void,
                            seq_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(p0_seqs)",
                )?;
            }
            if seed_jobs_bytes > 0 {
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.scan_d_b.ptr,
                            pool.scan_h_u32_b.ptr as *const c_void,
                            seed_jobs_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(p0_seed_jobs)",
                )?;
            }
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.d_tasks.ptr,
                        pool.h_tasks.ptr as *const c_void,
                        task_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(p0_tasks)",
            )?;

            let params_strict_gpu = ScoringParamsGpu::from(params_strict);
            let params_relaxed_gpu = ScoringParamsGpu::from(params_relaxed);
            let mut active_mask: u8 = 0;
            for (bi, &(_, t_len, _, s_len, max_m)) in bucket_ranges.iter().enumerate() {
                if (t_len > 0 || s_len > 0) && max_m > 0 {
                    active_mask |= 1u8 << bi;
                }
            }
            let multi_stream = active_mask.count_ones() > 1;
            if multi_stream {
                lane.fork_streams_from_0(&self.api, active_mask)?;
            }
            for (bi, &(_, _, s_start, s_len, max_m)) in bucket_ranges.iter().enumerate() {
                if s_len == 0 || max_m == 0 {
                    continue;
                }
                let (warps_per_blk, smem_stride_ints) =
                    Self::choose_warp_launch_for_notrace(max_m, s_len, sm_count);
                let grid_x = (s_len as u32).div_ceil(warps_per_blk);
                let block_x = warps_per_blk * 32;
                let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                let mut arg_seqs = pool.d_seqs.ptr;
                let mut arg_jobs =
                    pool.scan_d_b.ptr + (s_start * std::mem::size_of::<Phase0SeedJob>()) as u64;
                let mut arg_n = s_len as u32;
                let mut arg_wpb = warps_per_blk;
                let mut arg_stride = smem_stride_ints;
                let mut arg_params_strict = params_strict_gpu;
                let mut arg_params_relaxed = params_relaxed_gpu;
                let mut arg_seed_out =
                    pool.scan_d_c.ptr + (s_start * std::mem::size_of::<Phase0SeedOut>()) as u64;

                let mut args: [*mut c_void; 8] = [
                    &mut arg_seqs as *mut _ as *mut c_void,
                    &mut arg_jobs as *mut _ as *mut c_void,
                    &mut arg_n as *mut _ as *mut c_void,
                    &mut arg_wpb as *mut _ as *mut c_void,
                    &mut arg_stride as *mut _ as *mut c_void,
                    &mut arg_params_strict as *mut _ as *mut c_void,
                    &mut arg_params_relaxed as *mut _ as *mut c_void,
                    &mut arg_seed_out as *mut _ as *mut c_void,
                ];
                self.api.check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.kernels.phase0_eval_seed,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            smem_bytes,
                            lane.stream_for_bucket(active_mask, bi),
                            args.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(phase0_eval_seed)",
                )?;
            }

            for (bi, &(t_start, t_len, _, _, max_m)) in bucket_ranges.iter().enumerate() {
                if t_len == 0 || max_m == 0 {
                    continue;
                }
                let (warps_per_blk, smem_stride_ints) =
                    Self::choose_warp_launch_for_notrace(max_m, t_len, sm_count);
                let grid_x = (t_len as u32).div_ceil(warps_per_blk);
                let block_x = warps_per_blk * 32;
                let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                let mut arg_seqs = pool.d_seqs.ptr;
                let mut arg_tasks =
                    pool.d_tasks.ptr + (t_start * std::mem::size_of::<Phase0TaskDesc>()) as u64;
                let mut arg_seed_out = pool.scan_d_c.ptr;
                let mut arg_n = t_len as u32;
                let mut arg_wpb = warps_per_blk;
                let mut arg_stride = smem_stride_ints;
                let mut arg_params_strict = params_strict_gpu;
                let mut arg_res =
                    pool.scan_d_a.ptr + (t_start * std::mem::size_of::<Phase0ResultGpu>()) as u64;

                let mut args: [*mut c_void; 8] = [
                    &mut arg_seqs as *mut _ as *mut c_void,
                    &mut arg_tasks as *mut _ as *mut c_void,
                    &mut arg_seed_out as *mut _ as *mut c_void,
                    &mut arg_n as *mut _ as *mut c_void,
                    &mut arg_wpb as *mut _ as *mut c_void,
                    &mut arg_stride as *mut _ as *mut c_void,
                    &mut arg_params_strict as *mut _ as *mut c_void,
                    &mut arg_res as *mut _ as *mut c_void,
                ];
                self.api.check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.kernels.phase0_finalize,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            smem_bytes,
                            lane.stream_for_bucket(active_mask, bi),
                            args.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(phase0_finalize)",
                )?;
            }
            if multi_stream {
                lane.join_streams_to_0(&self.api, active_mask)?;
            }

            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.scan_h_u32_a.ptr as *mut c_void,
                        pool.scan_d_a.ptr,
                        res_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyDtoHAsync(p0_res)",
            )?;
            self.api.check(
                unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                "sync(p0_d2h)",
            )?;

            let rs = unsafe { pool.scan_h_u32_a.as_slice::<Phase0ResultGpu>(cn) };
            for (ridx, &orig) in reordered.iter().enumerate() {
                let r = rs[ridx];
                out[orig] = Phase0GpuResult {
                    status: r.status as u8,
                    best_off: r.best_off as usize,
                    s_short_seed: r.s_short_seed,
                    seed_cand_len: r.seed_cand_len as usize,
                };
            }
        }
        Ok(out)
    }

    /// Execute batched cyclic edit distance candidates on GPU (`lb <= 1024`).
    pub fn cyclic_edit_dist_batch(
        &self,
        raw_buf: &[u8],
        cands: &[EditDistCandidateGpu],
        num_pairs: usize,
        max_lb: usize,
    ) -> Result<Vec<usize>, String> {
        if cands.is_empty() || num_pairs == 0 {
            return Ok(vec![0; num_pairs]);
        }

        let lane = &self.lanes[0];
        let _lock = lane.pool.lock().map_err(|_| "CUDA lane mutex poisoned")?;
        if max_lb > MAX_GPU_EDIT_LEN {
            return Err(format!(
                "edit distance motif length {max_lb} exceeds MAX_GPU_EDIT_LEN ({MAX_GPU_EDIT_LEN})"
            ));
        }

        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;

        let mut h_raw: PinnedBuf<u8> = PinnedBuf::alloc(&self.api, raw_buf.len())?;
        h_raw.as_mut_slice().copy_from_slice(raw_buf);
        let mut h_cands: PinnedBuf<EditDistCandidateGpu> = PinnedBuf::alloc(&self.api, cands.len())?;
        h_cands.as_mut_slice().copy_from_slice(cands);
        let mut h_best: PinnedBuf<u32> = PinnedBuf::alloc(&self.api, num_pairs)?;
        for v in h_best.as_mut_slice() {
            *v = u32::MAX;
        }

        let d_raw = DeviceBuf::alloc(&self.api, raw_buf.len())?;
        let d_cands = DeviceBuf::alloc(
            &self.api,
            cands.len() * std::mem::size_of::<EditDistCandidateGpu>(),
        )?;
        let d_best = DeviceBuf::alloc(&self.api, num_pairs * std::mem::size_of::<u32>())?;

        let st = lane.streams[0];
        // Declared AFTER buffers so Drop runs first and drains async DMA before freeing host/device memory.
        struct SingleStreamDrain<'a>(&'a DriverApi, CUstream);
        impl Drop for SingleStreamDrain<'_> {
            fn drop(&mut self) {
                unsafe {
                    (self.0.cu_stream_synchronize)(self.1);
                }
            }
        }
        let _drain = SingleStreamDrain(&self.api, st);
        self.api.check(
            unsafe {
                (self.api.cu_memcpy_htod_async)(
                    d_raw.ptr,
                    h_raw.ptr as *const c_void,
                    raw_buf.len(),
                    st,
                )
            },
            "cuMemcpyHtoDAsync(ed_raw)",
        )?;
        self.api.check(
            unsafe {
                (self.api.cu_memcpy_htod_async)(
                    d_cands.ptr,
                    h_cands.ptr as *const c_void,
                    cands.len() * std::mem::size_of::<EditDistCandidateGpu>(),
                    st,
                )
            },
            "cuMemcpyHtoDAsync(ed_cands)",
        )?;
        self.api.check(
            unsafe {
                (self.api.cu_memcpy_htod_async)(
                    d_best.ptr,
                    h_best.ptr as *const c_void,
                    num_pairs * std::mem::size_of::<u32>(),
                    st,
                )
            },
            "cuMemcpyHtoDAsync(ed_best)",
        )?;

        let row_stride_u16 = ((max_lb + 1) + 1) & !1;
        let threads_per_block = (44_000 / (row_stride_u16 * 2)).clamp(16, 256);
        let grid_x = (cands.len() as u32).div_ceil(threads_per_block as u32);
        let smem_bytes = (threads_per_block * row_stride_u16 * 2) as u32;

        let mut arg_raw = d_raw.ptr;
        let mut arg_cands = d_cands.ptr;
        let mut arg_ncands = cands.len() as u32;
        let mut arg_stride = row_stride_u16 as u32;
        let mut arg_best = d_best.ptr;
        let mut args: [*mut c_void; 5] = [
            &mut arg_raw as *mut _ as *mut c_void,
            &mut arg_cands as *mut _ as *mut c_void,
            &mut arg_ncands as *mut _ as *mut c_void,
            &mut arg_stride as *mut _ as *mut c_void,
            &mut arg_best as *mut _ as *mut c_void,
        ];
        self.api.check(
            unsafe {
                (self.api.cu_launch_kernel)(
                    self.kernels.edit_dist_batch,
                    grid_x,
                    1,
                    1,
                    threads_per_block as u32,
                    1,
                    1,
                    smem_bytes,
                    st,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel(edit_dist_batch)",
        )?;
        self.api.check(
            unsafe {
                (self.api.cu_memcpy_dtoh_async)(
                    h_best.ptr as *mut c_void,
                    d_best.ptr,
                    num_pairs * std::mem::size_of::<u32>(),
                    st,
                )
            },
            "cuMemcpyDtoHAsync(ed_best)",
        )?;
        self.api
            .check(unsafe { (self.api.cu_stream_synchronize)(st) }, "sync(ed)")?;

        Ok(h_best
            .as_slice()
            .iter()
            .map(|&v| if v == u32::MAX { 0 } else { v as usize })
            .collect())
    }

    /// Execute batched X-drop border extensions (forward & reverse) using bounded Wave-0
    /// slices and multi-wave resumable DP state streaming, strictly respecting `VramBudget`.
    pub fn extend_border_xdrop_batch(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ExtendGpuTask],
        params: &ScoringParams,
    ) -> Result<Vec<ExtendResult>, String> {
        self.extend_border_xdrop_batch_with_pool(contigs, motifs, tasks, params, None)
    }

    /// Hybrid GPU/CPU variant of `extend_border_xdrop_batch`: hands off sparse `< 24` Wave 1+
    /// stragglers cleanly to `cpu_pool` in parallel while keeping Wave 0 GPU-saturated.
    pub fn extend_border_xdrop_batch_with_pool(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ExtendGpuTask],
        params: &ScoringParams,
        cpu_pool: Option<&rayon::ThreadPool>,
    ) -> Result<Vec<ExtendResult>, String> {
        let views: Vec<ExtendTaskView<'_>> = tasks
            .iter()
            .map(|t| ExtendTaskView {
                seq_idx: t.seq_idx,
                slice_start: t.slice_start,
                slice_len: t.slice_len,
                anchor_end: t.anchor_end,
                motif_idx: t.motif_idx,
                band_half_width: t.band_half_width,
                reverse_seq: t.reverse_seq,
                x_drop: t.x_drop,
                max_stagnant: t.max_stagnant,
                resume: None,
            })
            .collect();
        self.extend_xdrop_views_with_pool(contigs, motifs, &views, params, cpu_pool)
    }

    /// Resume batched X-drop extensions previously suspended after an L1-cache CPU prefix probe,
    /// completing 80-100 kb satellite arrays in a single saturated GPU wave inside `VramBudget`.
    pub fn extend_border_xdrop_resume_batch_with_pool(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ExtendResumeGpuTask],
        params: &ScoringParams,
        cpu_pool: Option<&rayon::ThreadPool>,
    ) -> Result<Vec<ExtendResult>, String> {
        let views: Vec<ExtendTaskView<'_>> = tasks
            .iter()
            .map(|t| ExtendTaskView {
                seq_idx: t.seq_idx,
                slice_start: t.slice_start,
                slice_len: t.slice_len,
                anchor_end: t.anchor_end,
                motif_idx: t.motif_idx,
                band_half_width: t.band_half_width,
                reverse_seq: t.reverse_seq,
                x_drop: t.x_drop,
                max_stagnant: t.max_stagnant,
                resume: Some(&t.state),
            })
            .collect();
        self.extend_xdrop_views_with_pool(contigs, motifs, &views, params, cpu_pool)
    }

    /// Execute ONLY Wave 0 of batched X-drop extension (`(8*ml).clamp(4096, 16384)` rows),
    /// returning `Done(res)` for arrays/probes that finish inside Wave 0 and `Suspended(state)`
    /// with exact DP state D2H for long satellite survivors so short extensions never stall
    /// behind Wave 1+ multi-wave stragglers.
    pub fn extend_border_xdrop_wave0_batch(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ExtendGpuTask],
        params: &ScoringParams,
    ) -> Result<Vec<ExtendPrefixOutcome>, String> {
        let views: Vec<ExtendTaskView<'_>> = tasks
            .iter()
            .map(|t| ExtendTaskView {
                seq_idx: t.seq_idx,
                slice_start: t.slice_start,
                slice_len: t.slice_len,
                anchor_end: t.anchor_end,
                motif_idx: t.motif_idx,
                band_half_width: t.band_half_width,
                reverse_seq: t.reverse_seq,
                x_drop: t.x_drop,
                max_stagnant: t.max_stagnant,
                resume: None,
            })
            .collect();
        let (out, mut suspended) = self.extend_xdrop_views_inner(
            contigs,
            motifs,
            &views,
            params,
            None,
            true,
            1,
            NUM_GPU_LANES,
        )?;
        let susp = suspended.take().unwrap_or_default();
        Ok(out
            .into_iter()
            .zip(susp.into_iter())
            .map(|(res, st_opt)| match st_opt {
                Some(st) => ExtendPrefixOutcome::Suspended(st),
                None => ExtendPrefixOutcome::Done(res),
            })
            .collect())
    }

    /// Execute ONE GPU step wave for resumed long-satellite X-drop tasks in `ext_long`,
    /// returning `Done(res)` for finished/stopped tasks and `Suspended(state)` for survivors so
    /// rare 400 kb stragglers never stall an entire 100-item batch and instead coalesce across rounds.
    pub fn extend_border_xdrop_resume_step_batch(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ExtendResumeGpuTask],
        params: &ScoringParams,
    ) -> Result<Vec<ExtendPrefixOutcome>, String> {
        let views: Vec<ExtendTaskView<'_>> = tasks
            .iter()
            .map(|t| ExtendTaskView {
                seq_idx: t.seq_idx,
                slice_start: t.slice_start,
                slice_len: t.slice_len,
                anchor_end: t.anchor_end,
                motif_idx: t.motif_idx,
                band_half_width: t.band_half_width,
                reverse_seq: t.reverse_seq,
                x_drop: t.x_drop,
                max_stagnant: t.max_stagnant,
                resume: Some(&t.state),
            })
            .collect();
        let (out, mut suspended) = self.extend_xdrop_views_inner(
            contigs,
            motifs,
            &views,
            params,
            None,
            true,
            2,
            NUM_GPU_LANES,
        )?;
        let susp = suspended.take().unwrap_or_default();
        Ok(out
            .into_iter()
            .zip(susp.into_iter())
            .map(|(res, st_opt)| match st_opt {
                Some(st) => ExtendPrefixOutcome::Suspended(st),
                None => ExtendPrefixOutcome::Done(res),
            })
            .collect())
    }

    fn extend_xdrop_views_with_pool(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ExtendTaskView<'_>],
        params: &ScoringParams,
        cpu_pool: Option<&rayon::ThreadPool>,
    ) -> Result<Vec<ExtendResult>, String> {
        Ok(self
            .extend_xdrop_views_inner(contigs, motifs, tasks, params, cpu_pool, false, 0, 1)?
            .0)
    }

    #[allow(clippy::too_many_arguments)]
    fn extend_xdrop_views_inner(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ExtendTaskView<'_>],
        params: &ScoringParams,
        cpu_pool: Option<&rayon::ThreadPool>,
        wave0_only: bool,
        lane_idx: usize,
        lane_divisor: usize,
    ) -> Result<(Vec<ExtendResult>, Option<Vec<Option<ExtendSuspendedState>>>), String> {
        let num_tasks = tasks.len();
        if num_tasks == 0 {
            return Ok((Vec::new(), wave0_only.then(Vec::new)));
        }

        let lane = &self.lanes[lane_idx];
        let mut pool_guard = lane.pool.lock().map_err(|_| "CUDA lane mutex poisoned")?;
        let pool = &mut *pool_guard;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;
        let budget = Self::cached_budget_lane(&self.api, pool, lane_divisor)?;
        pool.trim_device_to(&self.api, budget.usable_bytes * 75 / 100);
        let io_budget = budget.io_chunk_bytes.max(4 * 1024 * 1024);
        let state_dp_budget = (budget.trace_chunk_bytes / 2)
            .max(8 * 1024 * 1024)
            .min(budget.usable_bytes);
        let params_gpu = ScoringParamsGpu::from(params);

        let mut out = vec![
            ExtendResult {
                extend_len: 0,
                peak_score: 0,
                anchor_score: 0,
                min_score_after_anchor: 0,
            };
            num_tasks
        ];
        let mut suspended: Option<Vec<Option<ExtendSuspendedState>>> = if wave0_only {
            Some(vec![None; num_tasks])
        } else {
            None
        };

        let mut active_all: Vec<usize> = Vec::with_capacity(num_tasks);
        for (ti, t) in tasks.iter().enumerate() {
            let ml = motifs[t.motif_idx].len();
            if t.slice_len == 0 || ml == 0 {
                continue;
            }
            if ml > MAX_GPU_MOTIF_LEN {
                let sl = &contigs[t.seq_idx][t.slice_start..t.slice_start + t.slice_len];
                let bw = if t.band_half_width > 0 {
                    Some(t.band_half_width)
                } else {
                    None
                };
                out[ti] = if let Some(st) = t.resume {
                    extend_border_xdrop_resume(
                        sl,
                        t.reverse_seq,
                        motifs[t.motif_idx],
                        t.anchor_end.min(t.slice_len),
                        params,
                        t.x_drop,
                        t.max_stagnant,
                        bw,
                        st.start_row,
                        st.prev_m.clone(),
                        st.prev_i.clone(),
                        st.prev_d.clone(),
                        st.cur_s,
                        st.min_s,
                        st.row_best_j,
                        st.locked,
                        st.anchor_score,
                        st.peak_score,
                        st.peak_pos,
                        st.min_after,
                        st.run_len,
                        st.prev_b,
                        st.band_peak_s,
                        st.unlocked_rows,
                    )
                } else if t.reverse_seq {
                    extend_border_xdrop_rev(
                        contigs[t.seq_idx],
                        t.slice_start + t.slice_len,
                        motifs[t.motif_idx],
                        t.anchor_end.min(t.slice_len),
                        params,
                        t.x_drop,
                        t.max_stagnant,
                        bw,
                    )
                } else {
                    extend_border_xdrop(
                        sl,
                        motifs[t.motif_idx],
                        t.anchor_end.min(t.slice_len),
                        params,
                        t.x_drop,
                        t.max_stagnant,
                        bw,
                    )
                };
                continue;
            }
            if let Some(st) = t.resume {
                if st.start_row >= t.slice_len {
                    let anchor_end = t.anchor_end.min(t.slice_len);
                    out[ti] = ExtendResult {
                        extend_len: st.peak_pos,
                        peak_score: if anchor_end == 0 {
                            st.peak_score.max(0)
                        } else {
                            st.peak_score
                        },
                        anchor_score: st.anchor_score,
                        min_score_after_anchor: if st.min_after == i32::MAX {
                            st.anchor_score
                        } else {
                            st.min_after
                        },
                    };
                    continue;
                }
            }
            active_all.push(ti);
        }

        // Process in VRAM-bounded super-batches so state_dp and Wave-0 uploads fit budget.
        let mut cursor = 0usize;
        while cursor < active_all.len() {
            let mut super_tasks: Vec<usize> = Vec::new();
            let mut super_max_m = 0usize;
            let mut wave0_seq_bytes = 0usize;
            let mut super_motifs: FxHashMap<usize, u32> = FxHashMap::default();
            let mut motif_bytes = 0usize;
            let mut chunk_motifs: Vec<&[i8]> = Vec::new();
            let mut has_resume_in_super = false;

            while cursor < active_all.len() {
                let ti = active_all[cursor];
                let t = &tasks[ti];
                let ml = motifs[t.motif_idx].len();
                let cand_max_m = super_max_m.max(ml);
                let cand_stride = (3 * cand_max_m + 3) & !3;
                let cand_cnt = super_tasks.len() + 1;
                let state_dp_bytes = cand_cnt * cand_stride * std::mem::size_of::<i32>();
                let anchor_end = t.anchor_end.min(t.slice_len);
                let rem0 = t
                    .slice_len
                    .saturating_sub(t.resume.map_or(0, |s| s.start_row));
                let init_cap = if t.resume.is_some() {
                    49_152
                } else {
                    (8 * ml).clamp(4096, 8192).max(anchor_end + 1024)
                };
                let w0_len = rem0.min(init_cap);
                let add_m = if super_motifs.contains_key(&t.motif_idx) {
                    0
                } else {
                    ml
                };
                let io_est = wave0_seq_bytes
                    + w0_len
                    + motif_bytes
                    + add_m
                    + cand_cnt
                        * (std::mem::size_of::<ExtendTaskDesc>()
                            + std::mem::size_of::<ExtendStateGpu>());
                if !super_tasks.is_empty() && (state_dp_bytes > state_dp_budget || io_est > io_budget)
                {
                    break;
                }
                if t.resume.is_some() {
                    has_resume_in_super = true;
                }
                if !super_motifs.contains_key(&t.motif_idx) {
                    super_motifs.insert(t.motif_idx, motif_bytes as u32);
                    chunk_motifs.push(motifs[t.motif_idx]);
                    motif_bytes += ml;
                }
                super_max_m = cand_max_m;
                wave0_seq_bytes += w0_len;
                super_tasks.push(ti);
                cursor += 1;
            }

            let n_super = super_tasks.len();
            let state_dp_stride_ints = ((3 * super_max_m) + 3) & !3;
            let state_dp_bytes = n_super * state_dp_stride_ints * std::mem::size_of::<i32>();
            pool.scan_d_a.ensure_bytes(&self.api, state_dp_bytes)?;

            pool.h_motifs.ensure_bytes(&self.api, motif_bytes)?;
            unsafe {
                let dst = pool.h_motifs.as_mut_slice::<i8>(motif_bytes);
                let mut cur = 0usize;
                for m in &chunk_motifs {
                    dst[cur..cur + m.len()].copy_from_slice(m);
                    cur += m.len();
                }
            }
            pool.d_motifs.ensure_bytes(&self.api, motif_bytes)?;
            if motif_bytes > 0 {
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.d_motifs.ptr,
                            pool.h_motifs.ptr as *const c_void,
                            motif_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ext_motifs)",
                )?;
            }

            let mut processed = vec![0usize; n_super];
            let mut stopped = vec![false; n_super];
            let mut host_states = vec![ExtendStateGpu::default(); n_super];
            if has_resume_in_super {
                let total_dp_ints = n_super * state_dp_stride_ints;
                pool.scan_h_misc.ensure_bytes(&self.api, state_dp_bytes)?;
                unsafe {
                    let dst = pool.scan_h_misc.as_mut_slice::<i32>(total_dp_ints);
                    for (li, &ti) in super_tasks.iter().enumerate() {
                        let t = &tasks[ti];
                        if let Some(st) = t.resume {
                            let ml = motifs[t.motif_idx].len();
                            let base = li * state_dp_stride_ints;
                            dst[base..base + ml].copy_from_slice(&st.prev_m[..ml]);
                            dst[base + ml..base + 2 * ml].copy_from_slice(&st.prev_i[..ml]);
                            dst[base + 2 * ml..base + 3 * ml].copy_from_slice(&st.prev_d[..ml]);
                            processed[li] = st.start_row;
                            host_states[li] = ExtendStateGpu {
                                peak_pos: st.peak_pos as u32,
                                cur_s: st.cur_s,
                                min_s: st.min_s,
                                anchor_score: st.anchor_score,
                                peak_score: st.peak_score,
                                min_after: st.min_after,
                                row_best_j: st.row_best_j as i32,
                                run_len: st.run_len,
                                prev_si: st.prev_b as i32,
                                locked: u32::from(st.locked),
                                stopped: 0,
                                band_peak_s: st.band_peak_s,
                                unlocked_rows: st.unlocked_rows as u32,
                                rows_done: 0,
                                _pad0: 0,
                                _pad1: 0,
                            };
                        }
                    }
                }
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.scan_d_a.ptr,
                            pool.scan_h_misc.ptr as *const c_void,
                            state_dp_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ext_init_dp)",
                )?;
            }
            let mut wave_idx = 0usize;

            loop {
                let live_locals: Vec<usize> = (0..n_super)
                    .filter(|&li| !stopped[li] && processed[li] < tasks[super_tasks[li]].slice_len)
                    .collect();
                if live_locals.is_empty() {
                    break;
                }

                // Hand very sparse Wave 1+ survivors (< 8) to CPU Rayon instead of spinning a few GPU warps.
                if !wave0_only && wave_idx > 0 && cpu_pool.is_some() && live_locals.len() < 8 {
                    let pool_cpu = cpu_pool.unwrap();
                    let mut row_bytes_per_live: Vec<(usize, usize)> =
                        Vec::with_capacity(live_locals.len());
                    let mut total_dp_ints = 0usize;
                    for &li in &live_locals {
                        let ml = motifs[tasks[super_tasks[li]].motif_idx].len();
                        let n_ints = 3 * ml;
                        row_bytes_per_live.push((total_dp_ints, n_ints));
                        total_dp_ints += n_ints;
                    }
                    let total_dp_bytes = total_dp_ints * std::mem::size_of::<i32>();
                    pool.scan_h_u32_a.ensure_bytes(&self.api, total_dp_bytes)?;
                    let mut dst_off_bytes = 0usize;
                    for (&li, &(_, n_ints)) in live_locals.iter().zip(row_bytes_per_live.iter()) {
                        let bytes = n_ints * std::mem::size_of::<i32>();
                        let src_ptr = pool.scan_d_a.ptr
                            + (li * state_dp_stride_ints * std::mem::size_of::<i32>()) as u64;
                        let dst_ptr =
                            unsafe { (pool.scan_h_u32_a.ptr as *mut u8).add(dst_off_bytes) };
                        self.api.check(
                            unsafe {
                                (self.api.cu_memcpy_dtoh_async)(
                                    dst_ptr as *mut c_void,
                                    src_ptr,
                                    bytes,
                                    lane.streams[0],
                                )
                            },
                            "cuMemcpyDtoHAsync(ext_handoff_dp)",
                        )?;
                        dst_off_bytes += bytes;
                    }
                    self.api.check(
                        unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                        "sync(ext_handoff_dp)",
                    )?;
                    let flat_dp = unsafe { pool.scan_h_u32_a.as_slice::<i32>(total_dp_ints) };
                    let resumed: Vec<(usize, ExtendResult)> = pool_cpu.install(|| {
                        live_locals
                            .par_iter()
                            .zip(row_bytes_per_live.par_iter())
                            .map(|(&li, &(int_off, _))| {
                                let ti = super_tasks[li];
                                let t = &tasks[ti];
                                let motif = motifs[t.motif_idx];
                                let ml = motif.len();
                                let row_slice = &flat_dp[int_off..int_off + 3 * ml];
                                let prev_m = row_slice[..ml].to_vec();
                                let prev_i = row_slice[ml..2 * ml].to_vec();
                                let prev_d = row_slice[2 * ml..3 * ml].to_vec();
                                let st_gpu = host_states[li];
                                let bw = if t.band_half_width > 0 {
                                    Some(t.band_half_width)
                                } else {
                                    None
                                };
                                let sl =
                                    &contigs[t.seq_idx][t.slice_start..t.slice_start + t.slice_len];
                                let res = extend_border_xdrop_resume(
                                    sl,
                                    t.reverse_seq,
                                    motif,
                                    t.anchor_end.min(t.slice_len),
                                    params,
                                    t.x_drop,
                                    t.max_stagnant,
                                    bw,
                                    processed[li],
                                    prev_m,
                                    prev_i,
                                    prev_d,
                                    st_gpu.cur_s,
                                    st_gpu.min_s,
                                    st_gpu.row_best_j as usize,
                                    st_gpu.locked != 0,
                                    st_gpu.anchor_score,
                                    st_gpu.peak_score,
                                    st_gpu.peak_pos as usize,
                                    st_gpu.min_after,
                                    st_gpu.run_len,
                                    st_gpu.prev_si as i8,
                                    st_gpu.band_peak_s,
                                    st_gpu.unlocked_rows as usize,
                                );
                                (ti, res)
                            })
                            .collect()
                    });
                    for (ti, res) in resumed {
                        out[ti] = res;
                    }
                    for &li in &live_locals {
                        stopped[li] = true;
                    }
                    break;
                }

                // Sub-wave chunking guarantees strictly bounded H2D seq transfers on resumed waves too.
                let mut lcur = 0usize;
                while lcur < live_locals.len() {
                    let mut wave_locals: Vec<usize> = Vec::new();
                    let mut wave_lens: Vec<usize> = Vec::new();
                    let mut wave_seqs: Vec<&[i8]> = Vec::new();
                    let mut seq_bytes = 0usize;

                    while lcur < live_locals.len() {
                        let li = live_locals[lcur];
                        let t = &tasks[super_tasks[li]];
                        let ml = motifs[t.motif_idx].len();
                        let rem = t.slice_len - processed[li];
                        let clen = if wave_idx == 0 && t.resume.is_none() {
                            let anchor_end = t.anchor_end.min(t.slice_len);
                            let init_cap = (8 * ml).clamp(4096, 8192).max(anchor_end + 1024);
                            rem.min(init_cap)
                        } else {
                            let wave_cap = if t.resume.is_some() && wave_idx == 0 {
                                if processed[li] < 40_000 {
                                    65_536
                                } else if processed[li] < 120_000 {
                                    131_072
                                } else {
                                    262_144
                                }
                            } else {
                                let eff_wave = if t.resume.is_some() {
                                    wave_idx + 1
                                } else {
                                    wave_idx
                                };
                                match eff_wave {
                                    1 => 49_152,
                                    2 => 98_304,
                                    3 => 262_144,
                                    _ => 1_048_576,
                                }
                            };
                            rem.min(wave_cap)
                        };
                        let est = seq_bytes
                            + clen
                            + (wave_locals.len() + 1)
                                * (std::mem::size_of::<ExtendTaskDesc>()
                                    + std::mem::size_of::<ExtendStateGpu>());
                        if !wave_locals.is_empty() && est > io_budget {
                            break;
                        }
                        let sub = if t.reverse_seq {
                            let end_excl = t.slice_start + t.slice_len - processed[li];
                            &contigs[t.seq_idx][end_excl - clen..end_excl]
                        } else {
                            let st = t.slice_start + processed[li];
                            &contigs[t.seq_idx][st..st + clen]
                        };
                        wave_locals.push(li);
                        wave_lens.push(clen);
                        wave_seqs.push(sub);
                        seq_bytes += clen;
                        lcur += 1;
                    }

                    let wn = wave_locals.len();
                    pool.h_seqs.ensure_bytes(&self.api, seq_bytes)?;
                    let mut seq_offs = Vec::with_capacity(wn);
                    unsafe {
                        let dst = pool.h_seqs.as_mut_slice::<i8>(seq_bytes);
                        let mut cur = 0usize;
                        for s in &wave_seqs {
                            seq_offs.push(cur as u64);
                            dst[cur..cur + s.len()].copy_from_slice(s);
                            cur += s.len();
                        }
                    }

                    // Separate compact-smem tasks (single launch across all m<=1024) from non-compact buckets.
                    let sm_count = self.info.sm_count.max(1) as usize;
                    let mut compact_wis: Vec<usize> = Vec::new();
                    let mut nc_buckets: [Vec<usize>; 4] =
                        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                    for (wi, &li) in wave_locals.iter().enumerate() {
                        let t = &tasks[super_tasks[li]];
                        let ml = motifs[t.motif_idx].len();
                        let is_resuming = wave_idx > 0 || t.resume.is_some();
                        let is_compact = is_resuming
                            && host_states[li].locked != 0
                            && t.band_half_width > 0
                            && t.band_half_width <= 52
                            && (2 * t.band_half_width + 1) < ml;
                        if is_compact {
                            compact_wis.push(wi);
                        } else {
                            nc_buckets[Self::bucket_of_m(ml)].push(wi);
                        }
                    }
                    Self::merge_small_buckets(&mut nc_buckets, sm_count);
                    let mut reordered = Vec::with_capacity(wn);
                    compact_wis.sort_unstable_by(|&a, &b_idx| wave_lens[b_idx].cmp(&wave_lens[a]));
                    let compact_len = compact_wis.len();
                    let mut compact_max_m = 0usize;
                    let mut compact_max_bw = 0usize;
                    for &wi in &compact_wis {
                        reordered.push(wi);
                        let t = &tasks[super_tasks[wave_locals[wi]]];
                        compact_max_m = compact_max_m.max(motifs[t.motif_idx].len());
                        compact_max_bw = compact_max_bw.max(t.band_half_width);
                    }
                    let compact_range = (0usize, compact_len, compact_max_m, compact_max_bw);

                    let mut nc_ranges = [(0usize, 0usize, 0usize); 4];
                    for (bi, b) in nc_buckets.iter_mut().enumerate() {
                        b.sort_unstable_by(|&a, &b_idx| wave_lens[b_idx].cmp(&wave_lens[a]));
                        let st = reordered.len();
                        let mut max_m = 0usize;
                        for &wi in b.iter() {
                            reordered.push(wi);
                            max_m = max_m.max(motifs[tasks[super_tasks[wave_locals[wi]]].motif_idx].len());
                        }
                        nc_ranges[bi] = (st, b.len(), max_m);
                    }

                    let task_bytes = wn * std::mem::size_of::<ExtendTaskDesc>();
                    let state_bytes = wn * std::mem::size_of::<ExtendStateGpu>();
                    pool.h_tasks.ensure_bytes(&self.api, task_bytes)?;
                    pool.scan_h_u32_a.ensure_bytes(&self.api, state_bytes)?;
                    unsafe {
                        let ts = pool.h_tasks.as_mut_slice::<ExtendTaskDesc>(wn);
                        let ss = pool.scan_h_u32_a.as_mut_slice::<ExtendStateGpu>(wn);
                        for (ridx, &wi) in reordered.iter().enumerate() {
                            let li = wave_locals[wi];
                            let ti = super_tasks[li];
                            let t = &tasks[ti];
                            let clen = wave_lens[wi];
                            let ml = motifs[t.motif_idx].len();
                            let will_need_more = processed[li] + clen < t.slice_len;
                            let is_resuming = wave_idx > 0 || t.resume.is_some();
                            let compact_flag = if ridx < compact_len { 2u32 } else { 0u32 };
                            ts[ridx] = ExtendTaskDesc {
                                seq_off: seq_offs[wi],
                                seq_len: clen as u32,
                                motif_off: super_motifs[&t.motif_idx],
                                motif_len: ml as u32,
                                band_half_width: t.band_half_width as u32,
                                reverse_seq: u32::from(t.reverse_seq),
                                anchor_end: t.anchor_end.min(t.slice_len) as u32,
                                x_drop: t.x_drop,
                                max_stagnant: t.max_stagnant as u32,
                                global_row_off: processed[li] as u32,
                                state_dp_slot: li as u32,
                                resume_flag: u32::from(is_resuming),
                                save_state: u32::from(will_need_more) | compact_flag,
                            };
                            if is_resuming {
                                ss[ridx] = host_states[li];
                            }
                        }
                    }

                    pool.d_seqs.ensure_bytes(&self.api, seq_bytes)?;
                    pool.d_tasks.ensure_bytes(&self.api, task_bytes)?;
                    pool.scan_d_b.ensure_bytes(&self.api, state_bytes)?;

                    if seq_bytes > 0 {
                        self.api.check(
                            unsafe {
                                (self.api.cu_memcpy_htod_async)(
                                    pool.d_seqs.ptr,
                                    pool.h_seqs.ptr as *const c_void,
                                    seq_bytes,
                                    lane.streams[0],
                                )
                            },
                            "cuMemcpyHtoDAsync(ext_seqs)",
                        )?;
                    }
                    self.api.check(
                        unsafe {
                            (self.api.cu_memcpy_htod_async)(
                                pool.d_tasks.ptr,
                                pool.h_tasks.ptr as *const c_void,
                                task_bytes,
                                lane.streams[0],
                            )
                        },
                        "cuMemcpyHtoDAsync(ext_tasks)",
                    )?;
                    if wave_idx > 0 || has_resume_in_super {
                        self.api.check(
                            unsafe {
                                (self.api.cu_memcpy_htod_async)(
                                    pool.scan_d_b.ptr,
                                    pool.scan_h_u32_a.ptr as *const c_void,
                                    state_bytes,
                                    lane.streams[0],
                                )
                            },
                            "cuMemcpyHtoDAsync(ext_states)",
                        )?;
                    }

                    let mut nc_mask: u8 = 0;
                    for (bi, &(_, len, max_m)) in nc_ranges.iter().enumerate() {
                        if len > 0 && max_m > 0 {
                            nc_mask |= 1u8 << (bi + 1);
                        }
                    }
                    let has_compact = compact_range.1 > 0 && compact_range.2 > 0;
                    let multi_stream = has_compact || nc_mask.count_ones() > 1;
                    if multi_stream {
                        lane.fork_streams_from_0(&self.api, nc_mask)?;
                    }

                    if compact_range.1 > 0 && compact_range.2 > 0 {
                        let (start, len, max_m, max_bw) = compact_range;
                        let max_w = 2 * max_bw + 1;
                        let ints_per_warp = (6 * max_w + max_m.div_ceil(4) + 3) & !3;
                        let bytes_per_warp = ints_per_warp * 4;
                        let max_wpb = (44_000 / bytes_per_warp.max(1)).clamp(1, 8);
                        let target_blocks = sm_count.max(1) * 4;
                        let mut wpb = max_wpb;
                        while wpb > 1 && len.div_ceil(wpb) < target_blocks {
                            wpb >>= 1;
                        }
                        let warps_per_blk = wpb as u32;
                        let smem_stride_ints = ints_per_warp as u32;
                        let grid_x = (len as u32).div_ceil(warps_per_blk);
                        let block_x = warps_per_blk * 32;
                        let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                        let mut arg_seqs = pool.d_seqs.ptr;
                        let mut arg_motifs = pool.d_motifs.ptr;
                        let mut arg_tasks =
                            pool.d_tasks.ptr + (start * std::mem::size_of::<ExtendTaskDesc>()) as u64;
                        let mut arg_n = len as u32;
                        let mut arg_wpb = warps_per_blk;
                        let mut arg_stride = smem_stride_ints;
                        let mut arg_dp_stride = state_dp_stride_ints as u32;
                        let mut arg_params = params_gpu;
                        let mut arg_dp = pool.scan_d_a.ptr;
                        let mut arg_states = pool.scan_d_b.ptr
                            + (start * std::mem::size_of::<ExtendStateGpu>()) as u64;

                        let mut args: [*mut c_void; 10] = [
                            &mut arg_seqs as *mut _ as *mut c_void,
                            &mut arg_motifs as *mut _ as *mut c_void,
                            &mut arg_tasks as *mut _ as *mut c_void,
                            &mut arg_n as *mut _ as *mut c_void,
                            &mut arg_wpb as *mut _ as *mut c_void,
                            &mut arg_stride as *mut _ as *mut c_void,
                            &mut arg_dp_stride as *mut _ as *mut c_void,
                            &mut arg_params as *mut _ as *mut c_void,
                            &mut arg_dp as *mut _ as *mut c_void,
                            &mut arg_states as *mut _ as *mut c_void,
                        ];
                        self.api.check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.kernels.extend_xdrop_batch,
                                    grid_x,
                                    1,
                                    1,
                                    block_x,
                                    1,
                                    1,
                                    smem_bytes,
                                    lane.streams[0],
                                    args.as_mut_ptr(),
                                    ptr::null_mut(),
                                )
                            },
                            "cuLaunchKernel(extend_xdrop_compact)",
                        )?;
                    }

                    for (bi, &(start, len, max_m)) in nc_ranges.iter().enumerate() {
                        if len == 0 || max_m == 0 {
                            continue;
                        }
                        let (warps_per_blk, smem_stride_ints) =
                            Self::choose_warp_launch_for_notrace(max_m, len, sm_count);
                        let grid_x = (len as u32).div_ceil(warps_per_blk);
                        let block_x = warps_per_blk * 32;
                        let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                        let mut arg_seqs = pool.d_seqs.ptr;
                        let mut arg_motifs = pool.d_motifs.ptr;
                        let mut arg_tasks =
                            pool.d_tasks.ptr + (start * std::mem::size_of::<ExtendTaskDesc>()) as u64;
                        let mut arg_n = len as u32;
                        let mut arg_wpb = warps_per_blk;
                        let mut arg_stride = smem_stride_ints;
                        let mut arg_dp_stride = state_dp_stride_ints as u32;
                        let mut arg_params = params_gpu;
                        let mut arg_dp = pool.scan_d_a.ptr;
                        let mut arg_states = pool.scan_d_b.ptr
                            + (start * std::mem::size_of::<ExtendStateGpu>()) as u64;

                        let mut args: [*mut c_void; 10] = [
                            &mut arg_seqs as *mut _ as *mut c_void,
                            &mut arg_motifs as *mut _ as *mut c_void,
                            &mut arg_tasks as *mut _ as *mut c_void,
                            &mut arg_n as *mut _ as *mut c_void,
                            &mut arg_wpb as *mut _ as *mut c_void,
                            &mut arg_stride as *mut _ as *mut c_void,
                            &mut arg_dp_stride as *mut _ as *mut c_void,
                            &mut arg_params as *mut _ as *mut c_void,
                            &mut arg_dp as *mut _ as *mut c_void,
                            &mut arg_states as *mut _ as *mut c_void,
                        ];
                        self.api.check(
                            unsafe {
                                (self.api.cu_launch_kernel)(
                                    self.kernels.extend_xdrop_batch,
                                    grid_x,
                                    1,
                                    1,
                                    block_x,
                                    1,
                                    1,
                                    smem_bytes,
                                    if multi_stream { lane.streams[bi + 1] } else { lane.streams[0] },
                                    args.as_mut_ptr(),
                                    ptr::null_mut(),
                                )
                            },
                            "cuLaunchKernel(extend_xdrop_batch)",
                        )?;
                    }
                    if multi_stream {
                        lane.join_streams_to_0(&self.api, nc_mask)?;
                    }

                    self.api.check(
                        unsafe {
                            (self.api.cu_memcpy_dtoh_async)(
                                pool.scan_h_u32_a.ptr as *mut c_void,
                                pool.scan_d_b.ptr,
                                state_bytes,
                                lane.streams[0],
                            )
                        },
                        "cuMemcpyDtoHAsync(ext_states)",
                    )?;
                    self.api.check(
                        unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                        "sync(ext_d2h)",
                    )?;

                    let got = unsafe { pool.scan_h_u32_a.as_slice::<ExtendStateGpu>(wn) };
                    for (ridx, &wi) in reordered.iter().enumerate() {
                        let li = wave_locals[wi];
                        let ti = super_tasks[li];
                        let st_gpu = got[ridx];
                        processed[li] += st_gpu.rows_done as usize;
                        host_states[li] = st_gpu;
                        if st_gpu.stopped != 0 || processed[li] >= tasks[ti].slice_len {
                            stopped[li] = true;
                            let anchor_end = tasks[ti].anchor_end.min(tasks[ti].slice_len);
                            out[ti] = ExtendResult {
                                extend_len: st_gpu.peak_pos as usize,
                                peak_score: if anchor_end == 0 {
                                    st_gpu.peak_score.max(0)
                                } else {
                                    st_gpu.peak_score
                                },
                                anchor_score: st_gpu.anchor_score,
                                min_score_after_anchor: if st_gpu.min_after == i32::MAX {
                                    st_gpu.anchor_score
                                } else {
                                    st_gpu.min_after
                                },
                            };
                        }
                    }
                }
                if wave0_only {
                    let surv_locals: Vec<usize> = (0..n_super)
                        .filter(|&li| !stopped[li] && processed[li] < tasks[super_tasks[li]].slice_len)
                        .collect();
                    if !surv_locals.is_empty() {
                        let susp_vec = suspended.as_mut().unwrap();
                        if surv_locals.len() * 4 >= n_super {
                            let bulk_ints = n_super * state_dp_stride_ints;
                            let bulk_bytes = bulk_ints * std::mem::size_of::<i32>();
                            pool.scan_h_u32_a.ensure_bytes(&self.api, bulk_bytes)?;
                            self.api.check(
                                unsafe {
                                    (self.api.cu_memcpy_dtoh_async)(
                                        pool.scan_h_u32_a.ptr as *mut c_void,
                                        pool.scan_d_a.ptr,
                                        bulk_bytes,
                                        lane.streams[0],
                                    )
                                },
                                "cuMemcpyDtoHAsync(ext_wave0_susp_bulk)",
                            )?;
                            self.api.check(
                                unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                                "sync(ext_wave0_susp_bulk)",
                            )?;
                            let flat_dp = unsafe { pool.scan_h_u32_a.as_slice::<i32>(bulk_ints) };
                            for &li in &surv_locals {
                                let ti = super_tasks[li];
                                let ml = motifs[tasks[ti].motif_idx].len();
                                let int_off = li * state_dp_stride_ints;
                                let row_slice = &flat_dp[int_off..int_off + 3 * ml];
                                let st_gpu = host_states[li];
                                susp_vec[ti] = Some(ExtendSuspendedState {
                                    start_row: processed[li],
                                    prev_m: row_slice[..ml].to_vec(),
                                    prev_i: row_slice[ml..2 * ml].to_vec(),
                                    prev_d: row_slice[2 * ml..3 * ml].to_vec(),
                                    cur_s: st_gpu.cur_s,
                                    min_s: st_gpu.min_s,
                                    row_best_j: st_gpu.row_best_j as usize,
                                    locked: st_gpu.locked != 0,
                                    anchor_score: st_gpu.anchor_score,
                                    peak_score: st_gpu.peak_score,
                                    peak_pos: st_gpu.peak_pos as usize,
                                    min_after: st_gpu.min_after,
                                    run_len: st_gpu.run_len,
                                    prev_b: st_gpu.prev_si as i8,
                                    band_peak_s: st_gpu.band_peak_s,
                                    unlocked_rows: st_gpu.unlocked_rows as usize,
                                });
                                stopped[li] = true;
                            }
                        } else {
                            let mut row_bytes_per_surv: Vec<(usize, usize)> =
                                Vec::with_capacity(surv_locals.len());
                            let mut total_dp_ints = 0usize;
                            for &li in &surv_locals {
                                let ml = motifs[tasks[super_tasks[li]].motif_idx].len();
                                let n_ints = 3 * ml;
                                row_bytes_per_surv.push((total_dp_ints, n_ints));
                                total_dp_ints += n_ints;
                            }
                            let total_dp_bytes = total_dp_ints * std::mem::size_of::<i32>();
                            pool.scan_h_u32_a.ensure_bytes(&self.api, total_dp_bytes)?;
                            let mut dst_off_bytes = 0usize;
                            for (&li, &(_, n_ints)) in
                                surv_locals.iter().zip(row_bytes_per_surv.iter())
                            {
                                let bytes = n_ints * std::mem::size_of::<i32>();
                                let src_ptr = pool.scan_d_a.ptr
                                    + (li * state_dp_stride_ints * std::mem::size_of::<i32>())
                                        as u64;
                                let dst_ptr = unsafe {
                                    (pool.scan_h_u32_a.ptr as *mut u8).add(dst_off_bytes)
                                };
                                self.api.check(
                                    unsafe {
                                        (self.api.cu_memcpy_dtoh_async)(
                                            dst_ptr as *mut c_void,
                                            src_ptr,
                                            bytes,
                                            lane.streams[0],
                                        )
                                    },
                                    "cuMemcpyDtoHAsync(ext_wave0_susp)",
                                )?;
                                dst_off_bytes += bytes;
                            }
                            self.api.check(
                                unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                                "sync(ext_wave0_susp)",
                            )?;
                            let flat_dp =
                                unsafe { pool.scan_h_u32_a.as_slice::<i32>(total_dp_ints) };
                            for (&li, &(int_off, _)) in
                                surv_locals.iter().zip(row_bytes_per_surv.iter())
                            {
                                let ti = super_tasks[li];
                                let ml = motifs[tasks[ti].motif_idx].len();
                                let row_slice = &flat_dp[int_off..int_off + 3 * ml];
                                let st_gpu = host_states[li];
                                susp_vec[ti] = Some(ExtendSuspendedState {
                                    start_row: processed[li],
                                    prev_m: row_slice[..ml].to_vec(),
                                    prev_i: row_slice[ml..2 * ml].to_vec(),
                                    prev_d: row_slice[2 * ml..3 * ml].to_vec(),
                                    cur_s: st_gpu.cur_s,
                                    min_s: st_gpu.min_s,
                                    row_best_j: st_gpu.row_best_j as usize,
                                    locked: st_gpu.locked != 0,
                                    anchor_score: st_gpu.anchor_score,
                                    peak_score: st_gpu.peak_score,
                                    peak_pos: st_gpu.peak_pos as usize,
                                    min_after: st_gpu.min_after,
                                    run_len: st_gpu.run_len,
                                    prev_b: st_gpu.prev_si as i8,
                                    band_peak_s: st_gpu.band_peak_s,
                                    unlocked_rows: st_gpu.unlocked_rows as usize,
                                });
                                stopped[li] = true;
                            }
                        }
                    }
                    break;
                }
                wave_idx += 1;
            }
        }

        Ok((out, suspended))
    }

    /// Execute batched cyclic DP consensus motif refinement (`dp.rs:refine_motif_cyclic_opts`),
    /// running Fill + Consensus SMEM kernels round-by-round strictly inside `VramBudget`.
    pub fn refine_motif_cyclic_batch(
        &self,
        contigs: &[&[i8]],
        tasks: &[RefineGpuTask],
        params: &ScoringParams,
    ) -> Result<Vec<Vec<i8>>, String> {
        self.refine_motif_cyclic_batch_mixed(contigs, tasks, params, params)
    }

    /// Mixed strict/relaxed batched iterative motif refinement selected per-task via `RefineGpuTask.is_relaxed`.
    pub fn refine_motif_cyclic_batch_mixed(
        &self,
        contigs: &[&[i8]],
        tasks: &[RefineGpuTask],
        params_strict: &ScoringParams,
        params_relaxed: &ScoringParams,
    ) -> Result<Vec<Vec<i8>>, String> {
        let staged_tasks: Vec<StagedRefineGpuTask> = tasks
            .iter()
            .map(|t| StagedRefineGpuTask {
                seq_idx: t.seq_idx,
                start: t.start,
                len: t.len,
                init_motif: t.init_motif.clone(),
                iters: t.iters,
                fold_periodicity: t.fold_periodicity,
                is_relaxed: t.is_relaxed,
                strict_followup: false,
            })
            .collect();
        let outcomes = self.refine_motif_cyclic_batch_staged(
            contigs,
            &staged_tasks,
            params_strict,
            params_relaxed,
        )?;
        Ok(outcomes.into_iter().map(|o| o.stage1_motif).collect())
    }

    /// Staged batched iterative motif refinement (`Stage 1` + optional `strict_followup` Stage 2)
    /// with device-resident sequences across all iterations and 4-stream concurrent bucket launches.
    pub fn refine_motif_cyclic_batch_staged(
        &self,
        contigs: &[&[i8]],
        tasks: &[StagedRefineGpuTask],
        params_strict: &ScoringParams,
        params_relaxed: &ScoringParams,
    ) -> Result<Vec<StagedRefineOutcome>, String> {
        let num_tasks = tasks.len();
        if num_tasks == 0 {
            return Ok(Vec::new());
        }

        let lane = &self.lanes[1];
        let mut pool_guard = lane.pool.lock().map_err(|_| "CUDA backend mutex poisoned")?;
        let pool = &mut *pool_guard;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;
        let budget = Self::cached_budget_lane(&self.api, pool, NUM_GPU_LANES)?;
        pool.trim_device_to(&self.api, budget.usable_bytes * 75 / 100);
        let io_budget = budget.io_chunk_bytes.max(4 * 1024 * 1024);
        let trace_budget = budget
            .trace_chunk_bytes
            .max(8 * 1024 * 1024)
            .min(budget.usable_bytes);
        let params_strict_gpu = ScoringParamsGpu::from(params_strict);
        let params_relaxed_gpu = ScoringParamsGpu::from(params_relaxed);

        let mut cur_motifs: Vec<Vec<i8>> = tasks.iter().map(|t| t.init_motif.clone()).collect();
        let mut rem_iters: Vec<usize> = tasks.iter().map(|t| t.iters).collect();
        let mut cur_relaxed: Vec<bool> = tasks.iter().map(|t| t.is_relaxed).collect();
        let mut stage: Vec<u8> = vec![0u8; num_tasks];
        let mut outcomes: Vec<StagedRefineOutcome> = vec![StagedRefineOutcome::default(); num_tasks];
        // Match `dp.rs:649`: sample_cap computed once from init_motif.len().
        let mut sample_lens: Vec<usize> = tasks
            .iter()
            .map(|t| {
                let cap = (20 * t.init_motif.len()).max(4000).min(4800);
                t.len.min(cap)
            })
            .collect();

        let all_start_stage0 = tasks.iter().all(|t| t.iters > 0 || !t.strict_followup);
        let mut resident_uniq_seq: Option<FxHashMap<(usize, usize, usize), u64>> = None;
        let mut pass_idx = 0usize;

        loop {
            let mut active: Vec<usize> = Vec::new();
            for ti in 0..num_tasks {
                while stage[ti] < 2 {
                    if sample_lens[ti] == 0 || cur_motifs[ti].is_empty() {
                        if stage[ti] == 0 {
                            outcomes[ti].stage1_motif = cur_motifs[ti].clone();
                        } else {
                            outcomes[ti].stage2_motif = cur_motifs[ti].clone();
                        }
                        stage[ti] = 2;
                        rem_iters[ti] = 0;
                        break;
                    }
                    if rem_iters[ti] == 0 {
                        if stage[ti] == 0 {
                            outcomes[ti].stage1_motif = cur_motifs[ti].clone();
                            if tasks[ti].strict_followup && !cur_motifs[ti].is_empty() {
                                stage[ti] = 1;
                                rem_iters[ti] = 1;
                                cur_relaxed[ti] = false;
                                let new_cap = (20 * cur_motifs[ti].len()).max(4000).min(4800);
                                let new_len = tasks[ti].len.min(new_cap);
                                if new_len != sample_lens[ti] {
                                    sample_lens[ti] = new_len;
                                    resident_uniq_seq = None;
                                }
                                continue;
                            }
                        } else {
                            outcomes[ti].stage2_motif = cur_motifs[ti].clone();
                        }
                        stage[ti] = 2;
                        break;
                    }
                    if cur_motifs[ti].len() > MAX_GPU_MOTIF_LEN {
                        let t = &tasks[ti];
                        let sl = &contigs[t.seq_idx][t.start..t.start + sample_lens[ti]];
                        let p_cpu = if cur_relaxed[ti] {
                            params_relaxed
                        } else {
                            params_strict
                        };
                        cur_motifs[ti] = refine_motif_cyclic_opts(
                            sl,
                            &cur_motifs[ti],
                            p_cpu,
                            rem_iters[ti],
                            t.fold_periodicity,
                        );
                        rem_iters[ti] = 0;
                        continue;
                    }
                    active.push(ti);
                    break;
                }
            }
            if active.is_empty() {
                break;
            }

            let mut idx = 0usize;
            let mut chunks_this_pass = 0usize;
            while idx < active.len() {
                let mut use_resident = resident_uniq_seq.is_some() && chunks_this_pass == 0;
                let mut chunk_indices: Vec<usize> = Vec::new();
                let mut uniq_seq: FxHashMap<(usize, usize, usize), u64> = FxHashMap::default();
                let mut chunk_seqs: Vec<&[i8]> = Vec::new();
                let mut seq_bytes = 0usize;
                let mut motif_bytes = 0usize;
                let mut trace_bytes = 0usize;
                let mut rstarts_elems = 0usize;
                let mut out_motif_bytes = 0usize;

                while idx < active.len() {
                    let ti = active[idx];
                    let t = &tasks[ti];
                    let n = sample_lens[ti];
                    let m = cur_motifs[ti].len();
                    let bw = crate::dp::adaptive_band_width(m).unwrap_or(0);
                    let band_enabled = bw > 0 && (2 * bw + 1) < m;
                    let t_trace = if band_enabled {
                        let warmup_cap = n.min(MAX_UNBANDED_LOCK_ROWS);
                        let max_band_rows = n.saturating_sub(BAND_WARMUP_ROWS);
                        warmup_cap * m + max_band_rows * (2 * bw + 1)
                    } else {
                        n * m
                    };
                    let sk = (t.seq_idx, t.start, n);
                    let add_seq = if use_resident || uniq_seq.contains_key(&sk) {
                        0
                    } else {
                        n
                    };
                    let io_est = seq_bytes
                        + add_seq
                        + motif_bytes
                        + m
                        + out_motif_bytes
                        + 2 * m
                        + (rstarts_elems + n) * 2
                        + (chunk_indices.len() + 1)
                            * (std::mem::size_of::<RefineTaskDesc>()
                                + std::mem::size_of::<RefineEndMeta>()
                                + std::mem::size_of::<u32>());
                    if !chunk_indices.is_empty()
                        && (trace_bytes + t_trace > trace_budget || io_est > io_budget)
                    {
                        if use_resident {
                            // Overflowed single resident chunk: drop residency and restart multi-chunk packing cleanly.
                            use_resident = false;
                            resident_uniq_seq = None;
                            idx -= chunk_indices.len();
                            chunk_indices.clear();
                            uniq_seq.clear();
                            chunk_seqs.clear();
                            seq_bytes = 0;
                            motif_bytes = 0;
                            trace_bytes = 0;
                            rstarts_elems = 0;
                            out_motif_bytes = 0;
                            continue;
                        }
                        break;
                    }
                    if !use_resident && !uniq_seq.contains_key(&sk) {
                        uniq_seq.insert(sk, seq_bytes as u64);
                        chunk_seqs.push(&contigs[t.seq_idx][t.start..t.start + n]);
                        seq_bytes += n;
                    }
                    motif_bytes += m;
                    trace_bytes += t_trace;
                    rstarts_elems += n;
                    out_motif_bytes += 2 * m;
                    chunk_indices.push(ti);
                    idx += 1;
                }

                let seq_map_ref: &FxHashMap<(usize, usize, usize), u64> = if use_resident {
                    resident_uniq_seq.as_ref().unwrap()
                } else {
                    &uniq_seq
                };

                let cn = chunk_indices.len();
                if !use_resident {
                    pool.h_seqs.ensure_bytes(&self.api, seq_bytes)?;
                    unsafe {
                        let dst = pool.h_seqs.as_mut_slice::<i8>(seq_bytes);
                        let mut cur = 0usize;
                        for s in &chunk_seqs {
                            dst[cur..cur + s.len()].copy_from_slice(s);
                            cur += s.len();
                        }
                    }
                }

                let sm_count = self.info.sm_count.max(1) as usize;
                let mut buckets: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for &ti in &chunk_indices {
                    buckets[Self::bucket_of_m(cur_motifs[ti].len())].push(ti);
                }
                Self::merge_small_buckets(&mut buckets, sm_count);
                let mut reordered = Vec::with_capacity(cn);
                let mut bucket_ranges = [(0usize, 0usize, 0usize); 4];
                for (bi, b) in buckets.iter_mut().enumerate() {
                    b.sort_unstable_by(|&a, &b_idx| sample_lens[b_idx].cmp(&sample_lens[a]));
                    let st = reordered.len();
                    let mut max_m = 0usize;
                    for &ti in b.iter() {
                        reordered.push(ti);
                        max_m = max_m.max(cur_motifs[ti].len());
                    }
                    bucket_ranges[bi] = (st, b.len(), max_m);
                }

                let task_bytes = cn * std::mem::size_of::<RefineTaskDesc>();
                pool.h_motifs.ensure_bytes(&self.api, motif_bytes)?;
                pool.h_tasks.ensure_bytes(&self.api, task_bytes)?;

                let mut out_offs = Vec::with_capacity(cn);
                unsafe {
                    let mdst = pool.h_motifs.as_mut_slice::<i8>(motif_bytes);
                    let ts = pool.h_tasks.as_mut_slice::<RefineTaskDesc>(cn);
                    let mut m_off = 0usize;
                    let mut tr_off = 0usize;
                    let mut rs_off = 0usize;
                    let mut out_off = 0usize;
                    for (ridx, &ti) in reordered.iter().enumerate() {
                        let t = &tasks[ti];
                        let n = sample_lens[ti];
                        let ms = &cur_motifs[ti];
                        let m = ms.len();
                        mdst[m_off..m_off + m].copy_from_slice(ms);

                        let bw = crate::dp::adaptive_band_width(m).unwrap_or(0);
                        let band_enabled = bw > 0 && (2 * bw + 1) < m;
                        let t_trace = if band_enabled {
                            n.min(MAX_UNBANDED_LOCK_ROWS) * m
                                + n.saturating_sub(BAND_WARMUP_ROWS) * (2 * bw + 1)
                        } else {
                            n * m
                        };

                        out_offs.push(out_off);
                        ts[ridx] = RefineTaskDesc {
                            seq_off: seq_map_ref[&(t.seq_idx, t.start, n)],
                            trace_off: tr_off as u64,
                            row_start_off: rs_off as u64,
                            seq_len: n as u32,
                            motif_off: m_off as u32,
                            motif_len: m as u32,
                            band_half_width: bw as u32,
                            out_motif_off: out_off as u32,
                            out_len_idx: ridx as u32,
                            is_relaxed: u32::from(cur_relaxed[ti]),
                        };
                        m_off += m;
                        tr_off += t_trace;
                        rs_off += n;
                        out_off += 2 * m;
                    }
                }

                let rstarts_bytes = rstarts_elems * std::mem::size_of::<u16>();
                let metas_bytes = cn * std::mem::size_of::<RefineEndMeta>();
                let out_lens_bytes = cn * std::mem::size_of::<u32>();
                if !use_resident {
                    pool.d_seqs.ensure_bytes(&self.api, seq_bytes)?;
                }
                pool.d_motifs.ensure_bytes(&self.api, motif_bytes)?;
                pool.d_tasks.ensure_bytes(&self.api, task_bytes)?;
                pool.scan_d_a.ensure_bytes(&self.api, trace_bytes)?;
                pool.scan_d_b.ensure_bytes(&self.api, rstarts_bytes)?;
                pool.scan_d_c.ensure_bytes(&self.api, metas_bytes)?;
                pool.scan_d_d.ensure_bytes(&self.api, out_motif_bytes)?;
                pool.scan_d_e.ensure_bytes(&self.api, out_lens_bytes)?;
                pool.scan_h_misc.ensure_bytes(&self.api, out_motif_bytes)?;
                pool.scan_h_u32_a.ensure_bytes(&self.api, out_lens_bytes)?;

                if !use_resident && seq_bytes > 0 {
                    self.api.check(
                        unsafe {
                            (self.api.cu_memcpy_htod_async)(
                                pool.d_seqs.ptr,
                                pool.h_seqs.ptr as *const c_void,
                                seq_bytes,
                                lane.streams[0],
                            )
                        },
                        "cuMemcpyHtoDAsync(ref_seqs)",
                    )?;
                }
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.d_motifs.ptr,
                            pool.h_motifs.ptr as *const c_void,
                            motif_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ref_motifs)",
                )?;
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.d_tasks.ptr,
                            pool.h_tasks.ptr as *const c_void,
                            task_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ref_tasks)",
                )?;

                let mut active_mask: u8 = 0;
                for (bi, &(_, len, max_m)) in bucket_ranges.iter().enumerate() {
                    if len > 0 && max_m > 0 {
                        active_mask |= 1u8 << bi;
                    }
                }
                let multi_stream = active_mask.count_ones() > 1;
                if multi_stream {
                    lane.fork_streams_from_0(&self.api, active_mask)?;
                }

                // Pass A: Fill trace
                for (bi, &(start, len, max_m)) in bucket_ranges.iter().enumerate() {
                    if len == 0 || max_m == 0 {
                        continue;
                    }
                    let (warps_per_blk, smem_stride_ints) =
                        Self::choose_warp_launch_for(max_m, len, sm_count);
                    let grid_x = (len as u32).div_ceil(warps_per_blk);
                    let block_x = warps_per_blk * 32;
                    let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                    let mut arg_seqs = pool.d_seqs.ptr;
                    let mut arg_motifs = pool.d_motifs.ptr;
                    let mut arg_tasks =
                        pool.d_tasks.ptr + (start * std::mem::size_of::<RefineTaskDesc>()) as u64;
                    let mut arg_n = len as u32;
                    let mut arg_wpb = warps_per_blk;
                    let mut arg_stride = smem_stride_ints;
                    let mut arg_params_strict = params_strict_gpu;
                    let mut arg_params_relaxed = params_relaxed_gpu;
                    let mut arg_tr = pool.scan_d_a.ptr;
                    let mut arg_rs = pool.scan_d_b.ptr;
                    let mut arg_metas =
                        pool.scan_d_c.ptr + (start * std::mem::size_of::<RefineEndMeta>()) as u64;

                    let mut args: [*mut c_void; 11] = [
                        &mut arg_seqs as *mut _ as *mut c_void,
                        &mut arg_motifs as *mut _ as *mut c_void,
                        &mut arg_tasks as *mut _ as *mut c_void,
                        &mut arg_n as *mut _ as *mut c_void,
                        &mut arg_wpb as *mut _ as *mut c_void,
                        &mut arg_stride as *mut _ as *mut c_void,
                        &mut arg_params_strict as *mut _ as *mut c_void,
                        &mut arg_params_relaxed as *mut _ as *mut c_void,
                        &mut arg_tr as *mut _ as *mut c_void,
                        &mut arg_rs as *mut _ as *mut c_void,
                        &mut arg_metas as *mut _ as *mut c_void,
                    ];
                    self.api.check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.kernels.refine_motif_fill,
                                grid_x,
                                1,
                                1,
                                block_x,
                                1,
                                1,
                                smem_bytes,
                                lane.stream_for_bucket(active_mask, bi),
                                args.as_mut_ptr(),
                                ptr::null_mut(),
                            )
                        },
                        "cuLaunchKernel(refine_motif_fill)",
                    )?;
                }

                // Pass B: Consensus extraction in shared memory (same stream FIFO per bucket!)
                for (bi, &(start, len, max_m)) in bucket_ranges.iter().enumerate() {
                    if len == 0 || max_m == 0 {
                        continue;
                    }
                    let (warps_per_blk, smem_stride_ints) =
                        Self::choose_consensus_launch_for(max_m, len, sm_count);
                    let grid_x = (len as u32).div_ceil(warps_per_blk);
                    let block_x = warps_per_blk * 32;
                    let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                    let mut arg_seqs = pool.d_seqs.ptr;
                    let mut arg_motifs = pool.d_motifs.ptr;
                    let mut arg_tasks =
                        pool.d_tasks.ptr + (start * std::mem::size_of::<RefineTaskDesc>()) as u64;
                    let mut arg_n = len as u32;
                    let mut arg_wpb = warps_per_blk;
                    let mut arg_stride = smem_stride_ints;
                    let mut arg_tr = pool.scan_d_a.ptr;
                    let mut arg_rs = pool.scan_d_b.ptr;
                    let mut arg_metas =
                        pool.scan_d_c.ptr + (start * std::mem::size_of::<RefineEndMeta>()) as u64;
                    let mut arg_out_m = pool.scan_d_d.ptr;
                    let mut arg_out_l = pool.scan_d_e.ptr;

                    let mut args: [*mut c_void; 11] = [
                        &mut arg_seqs as *mut _ as *mut c_void,
                        &mut arg_motifs as *mut _ as *mut c_void,
                        &mut arg_tasks as *mut _ as *mut c_void,
                        &mut arg_n as *mut _ as *mut c_void,
                        &mut arg_wpb as *mut _ as *mut c_void,
                        &mut arg_stride as *mut _ as *mut c_void,
                        &mut arg_tr as *mut _ as *mut c_void,
                        &mut arg_rs as *mut _ as *mut c_void,
                        &mut arg_metas as *mut _ as *mut c_void,
                        &mut arg_out_m as *mut _ as *mut c_void,
                        &mut arg_out_l as *mut _ as *mut c_void,
                    ];
                    self.api.check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.kernels.refine_motif_consensus,
                                grid_x,
                                1,
                                1,
                                block_x,
                                1,
                                1,
                                smem_bytes,
                                lane.stream_for_bucket(active_mask, bi),
                                args.as_mut_ptr(),
                                ptr::null_mut(),
                            )
                        },
                        "cuLaunchKernel(refine_motif_consensus)",
                    )?;
                }
                if multi_stream {
                    lane.join_streams_to_0(&self.api, active_mask)?;
                }

                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_dtoh_async)(
                            pool.scan_h_misc.ptr as *mut c_void,
                            pool.scan_d_d.ptr,
                            out_motif_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyDtoHAsync(ref_out_m)",
                )?;
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_dtoh_async)(
                            pool.scan_h_u32_a.ptr as *mut c_void,
                            pool.scan_d_e.ptr,
                            out_lens_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyDtoHAsync(ref_out_l)",
                )?;
                self.api.check(
                    unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                    "sync(ref_d2h)",
                )?;

                if pass_idx == 0 && chunks_this_pass == 0 && idx == active.len() && all_start_stage0 {
                    resident_uniq_seq = Some(uniq_seq);
                } else if pass_idx == 0 && chunks_this_pass > 0 {
                    resident_uniq_seq = None;
                }
                chunks_this_pass += 1;

                let raw_out = unsafe { pool.scan_h_misc.as_slice::<i8>(out_motif_bytes) };
                let out_lens = unsafe { pool.scan_h_u32_a.as_slice::<u32>(cn) };
                for (ridx, &ti) in reordered.iter().enumerate() {
                    let olen = out_lens[ridx] as usize;
                    if olen == 0 {
                        rem_iters[ti] = 0;
                        continue;
                    }
                    let off = out_offs[ridx];
                    let mut next_motif = raw_out[off..off + olen].to_vec();
                    if tasks[ti].fold_periodicity {
                        let (is_per, per) = is_periodic_seq(&next_motif);
                        if is_per && per > 0 {
                            next_motif.truncate(per);
                        }
                    }
                    if next_motif == cur_motifs[ti] {
                        rem_iters[ti] = 0;
                    } else {
                        cur_motifs[ti] = next_motif;
                        rem_iters[ti] -= 1;
                    }
                }
            }
            pass_idx += 1;
        }

        Ok(outcomes)
    }

    /// Execute batched checkpointed cyclic banded alignment (`dp.rs:cyclic_dp_align_checkpointed_banded`),
    /// using Pass-1 checkpoints (every 512 rows) + multi-block parallel Pass-2 replay in waves
    /// strictly inside `VramBudget` so even multi-megabase arrays run safely on 4GB..48GB GPUs.
    pub fn checkpoint_align_batch(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[CheckpointGpuTask],
        params: &ScoringParams,
    ) -> Result<Vec<AlignmentResult>, String> {
        self.checkpoint_align_batch_with_pool(contigs, motifs, tasks, params, None)
    }

    /// Hybrid GPU/CPU variant of `checkpoint_align_batch`: unpacks packed 2-bit ops and formats
    /// CIGAR strings across `cpu_pool` in parallel when `cn >= 8`.
    pub fn checkpoint_align_batch_with_pool(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[CheckpointGpuTask],
        params: &ScoringParams,
        cpu_pool: Option<&rayon::ThreadPool>,
    ) -> Result<Vec<AlignmentResult>, String> {
        let raws = self.checkpoint_align_batch_raw(contigs, motifs, tasks, params)?;
        let decode_one = |ti: usize| -> AlignmentResult {
            let t = &tasks[ti];
            let bw = (t.band_half_width > 0).then_some(t.band_half_width);
            decode_checkpoint_raw(
                &raws[ti],
                &contigs[t.seq_idx][t.start..t.start + t.len],
                motifs[t.motif_idx],
                params,
                bw,
            )
        };
        if let (Some(pool_cpu), true) = (cpu_pool, tasks.len() >= 8) {
            Ok(pool_cpu.install(|| (0..tasks.len()).into_par_iter().map(decode_one).collect()))
        } else {
            Ok((0..tasks.len()).map(decode_one).collect())
        }
    }

    /// Execute Pass-1 + Pass-2 + traceback on GPU returning compact 2-bit packed ops (`CheckpointRawGpuResult`)
    /// so CPU CIGAR/metrics decoding can run off the GPU dispatcher thread.
    pub fn checkpoint_align_batch_raw(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[CheckpointGpuTask],
        params: &ScoringParams,
    ) -> Result<Vec<CheckpointRawGpuResult>, String> {
        self.checkpoint_align_batch_raw_inner(contigs, motifs, tasks, params, 0, 1)
    }

    /// Execute `checkpoint_align_batch_raw` on a specific concurrent execution lane (`0..NUM_GPU_LANES`)
    /// with a `1 / NUM_GPU_LANES` VRAM budget so concurrent lanes never overcommit VRAM.
    pub fn checkpoint_align_batch_raw_on_lane(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[CheckpointGpuTask],
        params: &ScoringParams,
        lane_idx: usize,
    ) -> Result<Vec<CheckpointRawGpuResult>, String> {
        assert!(
            lane_idx < NUM_GPU_LANES,
            "lane_idx {} out of bounds (NUM_GPU_LANES={})",
            lane_idx,
            NUM_GPU_LANES
        );
        self.checkpoint_align_batch_raw_inner(
            contigs,
            motifs,
            tasks,
            params,
            lane_idx,
            NUM_GPU_LANES,
        )
    }

    fn checkpoint_align_batch_raw_inner(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[CheckpointGpuTask],
        params: &ScoringParams,
        lane_idx: usize,
        lane_divisor: usize,
    ) -> Result<Vec<CheckpointRawGpuResult>, String> {
        let num_tasks = tasks.len();
        if num_tasks == 0 {
            return Ok(Vec::new());
        }

        let lane = &self.lanes[lane_idx];
        let mut pool_guard = lane.pool.lock().map_err(|_| "CUDA backend mutex poisoned")?;
        let pool = &mut *pool_guard;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;
        let budget = Self::cached_budget_lane(&self.api, pool, lane_divisor)?;
        pool.trim_device_to(&self.api, budget.usable_bytes * 75 / 100);
        let persist_limit = (budget.usable_bytes * 50 / 100)
            .max(16 * 1024 * 1024)
            .min(budget.usable_bytes);
        let single_limit = (budget.usable_bytes * 70 / 100)
            .max(16 * 1024 * 1024)
            .min(budget.usable_bytes);
        let params_gpu = ScoringParamsGpu::from(params);

        let mut out: Vec<CheckpointRawGpuResult> =
            vec![CheckpointRawGpuResult::default(); num_tasks];
        let mut active: Vec<usize> = Vec::with_capacity(num_tasks);
        for (ti, t) in tasks.iter().enumerate() {
            let m = motifs[t.motif_idx].len();
            let n = t.len;
            if n == 0 || m == 0 {
                continue;
            }
            if m > MAX_GPU_MOTIF_LEN {
                out[ti].overflow = true;
                continue;
            }
            let num_blocks = n.div_ceil(512);
            let ckpt_bytes = num_blocks * 3 * m * std::mem::size_of::<i32>();
            let centers_bytes = n * std::mem::size_of::<u16>();
            let ops_cap = n * 2 + m + 128;
            let ops_bytes = (ops_cap.div_ceil(4) + 3) & !3;
            let persist = n + m + ckpt_bytes + centers_bytes + ops_bytes + 128;
            if persist > single_limit {
                out[ti].overflow = true;
                continue;
            }
            active.push(ti);
        }

        let mut cursor = 0usize;
        while cursor < active.len() {
            let mut batch_indices: Vec<usize> = Vec::new();
            let mut uniq_seq: FxHashMap<(usize, usize, usize), u64> = FxHashMap::default();
            let mut uniq_motif: FxHashMap<usize, u32> = FxHashMap::default();
            let mut chunk_seqs: Vec<&[i8]> = Vec::new();
            let mut chunk_motifs: Vec<&[i8]> = Vec::new();
            let mut seq_bytes = 0usize;
            let mut motif_bytes = 0usize;
            let mut ckpt_bytes = 0usize;
            let mut centers_bytes = 0usize;
            let mut ops_bytes = 0usize;

            while cursor < active.len() {
                let ti = active[cursor];
                let t = &tasks[ti];
                let n = t.len;
                let m = motifs[t.motif_idx].len();
                let sk = (t.seq_idx, t.start, n);
                let add_seq = if uniq_seq.contains_key(&sk) { 0 } else { n };
                let add_m = if uniq_motif.contains_key(&t.motif_idx) {
                    0
                } else {
                    m
                };
                let t_ckpt = n.div_ceil(512) * 3 * m * std::mem::size_of::<i32>();
                let t_centers = n * std::mem::size_of::<u16>();
                let t_ops = ((n * 2 + m + 128).div_ceil(4) + 3) & !3;
                let persist_est = seq_bytes
                    + add_seq
                    + motif_bytes
                    + add_m
                    + ckpt_bytes
                    + t_ckpt
                    + centers_bytes
                    + t_centers
                    + ops_bytes
                    + t_ops
                    + (batch_indices.len() + 1) * 128;
                if !batch_indices.is_empty() && persist_est > persist_limit {
                    break;
                }
                if !uniq_seq.contains_key(&sk) {
                    uniq_seq.insert(sk, seq_bytes as u64);
                    chunk_seqs.push(&contigs[t.seq_idx][t.start..t.start + n]);
                    seq_bytes += n;
                }
                if !uniq_motif.contains_key(&t.motif_idx) {
                    uniq_motif.insert(t.motif_idx, motif_bytes as u32);
                    chunk_motifs.push(motifs[t.motif_idx]);
                    motif_bytes += m;
                }
                ckpt_bytes += t_ckpt;
                centers_bytes += t_centers;
                ops_bytes += t_ops;
                batch_indices.push(ti);
                cursor += 1;
            }

            let cn = batch_indices.len();
            pool.h_seqs.ensure_bytes(&self.api, seq_bytes)?;
            unsafe {
                let dst = pool.h_seqs.as_mut_slice::<i8>(seq_bytes);
                let mut cur = 0usize;
                for s in &chunk_seqs {
                    dst[cur..cur + s.len()].copy_from_slice(s);
                    cur += s.len();
                }
            }
            pool.h_motifs.ensure_bytes(&self.api, motif_bytes)?;
            unsafe {
                let dst = pool.h_motifs.as_mut_slice::<i8>(motif_bytes);
                let mut cur = 0usize;
                for ms in &chunk_motifs {
                    dst[cur..cur + ms.len()].copy_from_slice(ms);
                    cur += ms.len();
                }
            }

            // Order super-batch tasks by `bucket_of_m` and sort descending by sequence length (LPT)
            let sm_count = self.info.sm_count.max(1) as usize;
            let mut buckets: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for &ti in &batch_indices {
                buckets[Self::bucket_of_m(motifs[tasks[ti].motif_idx].len())].push(ti);
            }
            Self::merge_small_buckets(&mut buckets, sm_count);
            let mut reordered = Vec::with_capacity(cn);
            let mut bucket_ranges = [(0usize, 0usize, 0usize); 4];
            for (bi, b) in buckets.iter_mut().enumerate() {
                b.sort_unstable_by(|&a, &b_idx| tasks[b_idx].len.cmp(&tasks[a].len));
                let st = reordered.len();
                let mut max_m = 0usize;
                for &ti in b.iter() {
                    reordered.push(ti);
                    max_m = max_m.max(motifs[tasks[ti].motif_idx].len());
                }
                bucket_ranges[bi] = (st, b.len(), max_m);
            }

            let mut task_ops_offs = Vec::with_capacity(cn);
            let mut task_num_blocks = Vec::with_capacity(cn);
            let task_bytes = cn * std::mem::size_of::<CheckpointTaskDesc>();
            pool.h_tasks.ensure_bytes(&self.api, task_bytes)?;
            unsafe {
                let ts = pool.h_tasks.as_mut_slice::<CheckpointTaskDesc>(cn);
                let mut ckpt_int_off = 0u64;
                let mut cent_off = 0u64;
                let mut op_off = 0u64;
                for (ridx, &ti) in reordered.iter().enumerate() {
                    let t = &tasks[ti];
                    let n = t.len;
                    let m = motifs[t.motif_idx].len();
                    let nblk = n.div_ceil(512);
                    let ops_cap = n * 2 + m + 128;
                    let ops_b = ((ops_cap.div_ceil(4) + 3) & !3) as u64;
                    task_ops_offs.push(op_off as usize);
                    task_num_blocks.push(nblk);
                    ts[ridx] = CheckpointTaskDesc {
                        seq_off: uniq_seq[&(t.seq_idx, t.start, n)],
                        ckpt_off: ckpt_int_off,
                        centers_off: cent_off,
                        ops_out_off: op_off,
                        seq_len: n as u32,
                        motif_off: uniq_motif[&t.motif_idx],
                        motif_len: m as u32,
                        band_half_width: t.band_half_width as u32,
                        ops_cap: ops_cap as u32,
                        num_blocks: nblk as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    ckpt_int_off += (nblk * 3 * m) as u64;
                    cent_off += n as u64;
                    op_off += ops_b;
                }
            }

            let metas_bytes = cn * std::mem::size_of::<CheckpointAlignMeta>();
            pool.d_seqs.ensure_bytes(&self.api, seq_bytes)?;
            pool.d_motifs.ensure_bytes(&self.api, motif_bytes)?;
            pool.d_tasks.ensure_bytes(&self.api, task_bytes)?;
            pool.scan_d_a.ensure_bytes(&self.api, ckpt_bytes)?;
            pool.scan_d_b.ensure_bytes(&self.api, centers_bytes)?;
            pool.scan_d_c.ensure_bytes(&self.api, metas_bytes)?;
            pool.scan_d_d.ensure_bytes(&self.api, ops_bytes)?;

            if seq_bytes > 0 {
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            pool.d_seqs.ptr,
                            pool.h_seqs.ptr as *const c_void,
                            seq_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ckpt_seqs)",
                )?;
            }
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.d_motifs.ptr,
                        pool.h_motifs.ptr as *const c_void,
                        motif_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(ckpt_motifs)",
            )?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.d_tasks.ptr,
                        pool.h_tasks.ptr as *const c_void,
                        task_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(ckpt_tasks)",
            )?;
            // Pass 1: Checkpointed forward pass
            let mut p1_mask: u8 = 0;
            for (bi, &(_, len, max_m)) in bucket_ranges.iter().enumerate() {
                if len > 0 && max_m > 0 {
                    p1_mask |= 1u8 << bi;
                }
            }
            let multi_p1 = p1_mask.count_ones() > 1;
            if multi_p1 {
                lane.fork_streams_from_0(&self.api, p1_mask)?;
            }
            for (bi, &(start, len, max_m)) in bucket_ranges.iter().enumerate() {
                if len == 0 || max_m == 0 {
                    continue;
                }
                let (warps_per_blk, smem_stride_ints) =
                    Self::choose_warp_launch_for_notrace(max_m, len, sm_count);
                let grid_x = (len as u32).div_ceil(warps_per_blk);
                let block_x = warps_per_blk * 32;
                let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                let mut arg_seqs = pool.d_seqs.ptr;
                let mut arg_motifs = pool.d_motifs.ptr;
                let mut arg_tasks =
                    pool.d_tasks.ptr + (start * std::mem::size_of::<CheckpointTaskDesc>()) as u64;
                let mut arg_n = len as u32;
                let mut arg_wpb = warps_per_blk;
                let mut arg_stride = smem_stride_ints;
                let mut arg_params = params_gpu;
                let mut arg_ckpt = pool.scan_d_a.ptr;
                let mut arg_centers = pool.scan_d_b.ptr;
                let mut arg_metas = pool.scan_d_c.ptr
                    + (start * std::mem::size_of::<CheckpointAlignMeta>()) as u64;

                let mut args: [*mut c_void; 10] = [
                    &mut arg_seqs as *mut _ as *mut c_void,
                    &mut arg_motifs as *mut _ as *mut c_void,
                    &mut arg_tasks as *mut _ as *mut c_void,
                    &mut arg_n as *mut _ as *mut c_void,
                    &mut arg_wpb as *mut _ as *mut c_void,
                    &mut arg_stride as *mut _ as *mut c_void,
                    &mut arg_params as *mut _ as *mut c_void,
                    &mut arg_ckpt as *mut _ as *mut c_void,
                    &mut arg_centers as *mut _ as *mut c_void,
                    &mut arg_metas as *mut _ as *mut c_void,
                ];
                self.api.check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.kernels.checkpoint_forward,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            smem_bytes,
                            lane.stream_for_bucket(p1_mask, bi),
                            args.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(checkpoint_forward)",
                )?;
            }
            if multi_p1 {
                lane.join_streams_to_0(&self.api, p1_mask)?;
            }

            pool.scan_h_misc.ensure_bytes(&self.api, metas_bytes)?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.scan_h_misc.ptr as *mut c_void,
                        pool.scan_d_c.ptr,
                        metas_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyDtoHAsync(ckpt_p1_metas)",
            )?;
            self.api.check(
                unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                "sync(ckpt_p1_metas)",
            )?;
            let locked_rows: Vec<u32> = unsafe {
                pool.scan_h_misc
                    .as_slice::<CheckpointAlignMeta>(cn)
                    .iter()
                    .map(|m| m.locked_row)
                    .collect()
            };

            // Pass 2: Wave-batched parallel block trace + multi-SM traceback (descending blocks).
            let persist_used = seq_bytes + motif_bytes + ckpt_bytes + centers_bytes + ops_bytes;
            let wave_trace_budget = budget
                .usable_bytes
                .saturating_sub(persist_used)
                .min(budget.trace_chunk_bytes)
                .max(4 * 1024 * 1024);

            let mut rem_blocks = task_num_blocks.clone();
            let mut task_job_starts = vec![0u32; cn];
            let mut task_job_counts = vec![0u32; cn];
            let mut job_list: Vec<CheckpointBlockJob> = Vec::new();
            let mut compact_jobs: Vec<CheckpointBlockJob> = Vec::new();
            let mut nc_jobs: [Vec<CheckpointBlockJob>; 4] =
                [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut launch_jobs: Vec<CheckpointBlockJob> = Vec::new();
            let sp = &mut pool.slots[0];

            while rem_blocks.iter().any(|&r| r > 0) {
                job_list.clear();
                compact_jobs.clear();
                for b in &mut nc_jobs {
                    b.clear();
                }
                launch_jobs.clear();
                let mut wave_tr_bytes = 0usize;
                let mut compact_max_m = 0usize;
                let mut compact_max_bw = 0usize;

                for (bi, &(t_start, t_len, max_m)) in bucket_ranges.iter().enumerate() {
                    let _ = max_m;
                    for ridx in t_start..t_start + t_len {
                        let mut rem = rem_blocks[ridx];
                        if rem == 0 {
                            task_job_starts[ridx] = job_list.len() as u32;
                            task_job_counts[ridx] = 0;
                            continue;
                        }
                        let t = &tasks[reordered[ridx]];
                        let n = t.len;
                        let m = motifs[t.motif_idx].len();
                        let bw = t.band_half_width;
                        let band_width = 2 * bw + 1;
                        let t_jstart = job_list.len();
                        let mut cnt = 0u32;
                        while rem > 0 {
                            let blk = rem - 1;
                            let row_start = blk * 512;
                            let blen = (row_start + 512).min(n) - row_start;
                            let is_banded_blk =
                                bw > 0 && band_width < m && (row_start as u32) >= locked_rows[ridx];
                            let is_compact_blk = is_banded_blk && bw <= 52;
                            let row_stride = if is_banded_blk { band_width } else { m };
                            let need = blen * row_stride;
                            if !job_list.is_empty() && wave_tr_bytes + need > wave_trace_budget {
                                break;
                            }
                            let job = CheckpointBlockJob {
                                trace_off: wave_tr_bytes as u64,
                                task_idx: ridx as u32,
                                blk_idx: blk as u32,
                                row_stride: row_stride as u32,
                                is_banded_blk: if is_compact_blk {
                                    2
                                } else {
                                    u32::from(is_banded_blk)
                                },
                            };
                            job_list.push(job);
                            if is_compact_blk {
                                compact_max_m = compact_max_m.max(m);
                                compact_max_bw = compact_max_bw.max(bw);
                                compact_jobs.push(job);
                            } else {
                                nc_jobs[bi].push(job);
                            }
                            wave_tr_bytes += need;
                            rem -= 1;
                            cnt += 1;
                        }
                        rem_blocks[ridx] = rem;
                        task_job_starts[ridx] = t_jstart as u32;
                        task_job_counts[ridx] = cnt;
                    }
                }

                let njobs = job_list.len();
                let compact_len = compact_jobs.len();
                launch_jobs.extend_from_slice(&compact_jobs);
                let mut nc_ranges = [(0usize, 0usize, 0usize); 4];
                for (bi, b) in nc_jobs.iter().enumerate() {
                    let st = launch_jobs.len();
                    let mut b_max_m = 0usize;
                    for job in b {
                        let m = motifs[tasks[reordered[job.task_idx as usize]].motif_idx].len();
                        b_max_m = b_max_m.max(m);
                    }
                    launch_jobs.extend_from_slice(b);
                    nc_ranges[bi] = (st, b.len(), b_max_m);
                }

                let jobs_bytes = njobs * std::mem::size_of::<CheckpointBlockJob>();
                let jarr_bytes = cn * std::mem::size_of::<u32>();
                sp.h_ctasks.ensure_bytes(&self.api, jobs_bytes)?;
                sp.h_overflow.ensure_bytes(&self.api, jobs_bytes)?;
                sp.h_segs.ensure_bytes(&self.api, jarr_bytes)?;
                sp.h_n_segs.ensure_bytes(&self.api, jarr_bytes)?;
                unsafe {
                    sp.h_ctasks
                        .as_mut_slice::<CheckpointBlockJob>(njobs)
                        .copy_from_slice(&job_list);
                    sp.h_overflow
                        .as_mut_slice::<CheckpointBlockJob>(njobs)
                        .copy_from_slice(&launch_jobs);
                    sp.h_segs
                        .as_mut_slice::<u32>(cn)
                        .copy_from_slice(&task_job_starts);
                    sp.h_n_segs
                        .as_mut_slice::<u32>(cn)
                        .copy_from_slice(&task_job_counts);
                }

                sp.d_ctasks.ensure_bytes(&self.api, jobs_bytes)?;
                sp.d_btrace.ensure_bytes(&self.api, jobs_bytes)?;
                sp.d_segs.ensure_bytes(&self.api, jarr_bytes)?;
                sp.d_n_segs.ensure_bytes(&self.api, jarr_bytes)?;
                sp.d_trace.ensure_bytes(&self.api, wave_tr_bytes)?;

                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            sp.d_ctasks.ptr,
                            sp.h_ctasks.ptr as *const c_void,
                            jobs_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ckpt_jobs)",
                )?;
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            sp.d_btrace.ptr,
                            sp.h_overflow.ptr as *const c_void,
                            jobs_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ckpt_launch_jobs)",
                )?;
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            sp.d_segs.ptr,
                            sp.h_segs.ptr as *const c_void,
                            jarr_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ckpt_jstarts)",
                )?;
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_htod_async)(
                            sp.d_n_segs.ptr,
                            sp.h_n_segs.ptr as *const c_void,
                            jarr_bytes,
                            lane.streams[0],
                        )
                    },
                    "cuMemcpyHtoDAsync(ckpt_jcnts)",
                )?;

                let mut nc_mask: u8 = 0;
                for (bi, &(_, j_len, max_m)) in nc_ranges.iter().enumerate() {
                    if j_len > 0 && max_m > 0 {
                        nc_mask |= 1u8 << (bi + 1);
                    }
                }
                let has_compact = compact_len > 0 && compact_max_m > 0;
                let multi_nc = has_compact || nc_mask.count_ones() > 1;
                if multi_nc {
                    lane.fork_streams_from_0(&self.api, nc_mask)?;
                }

                if compact_len > 0 && compact_max_m > 0 {
                    let max_w = 2 * compact_max_bw + 1;
                    let ints_per_warp = (6 * max_w + compact_max_m.div_ceil(4) + 3) & !3;
                    let bytes_per_warp = ints_per_warp * 4;
                    let max_wpb = (44_000 / bytes_per_warp.max(1)).clamp(1, 8);
                    let target_blocks = sm_count.max(1) * 4;
                    let mut wpb = max_wpb;
                    while wpb > 1 && compact_len.div_ceil(wpb) < target_blocks {
                        wpb >>= 1;
                    }
                    let warps_per_blk = wpb as u32;
                    let smem_stride_ints = ints_per_warp as u32;
                    let grid_x = (compact_len as u32).div_ceil(warps_per_blk);
                    let block_x = warps_per_blk * 32;
                    let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                    let mut arg_seqs = pool.d_seqs.ptr;
                    let mut arg_motifs = pool.d_motifs.ptr;
                    let mut arg_tasks = pool.d_tasks.ptr;
                    let mut arg_ckpt = pool.scan_d_a.ptr;
                    let mut arg_centers = pool.scan_d_b.ptr;
                    let mut arg_metas = pool.scan_d_c.ptr;
                    let mut arg_jobs = sp.d_btrace.ptr;
                    let mut arg_njobs = compact_len as u32;
                    let mut arg_wpb = warps_per_blk;
                    let mut arg_stride = smem_stride_ints;
                    let mut arg_params = params_gpu;
                    let mut arg_wtr = sp.d_trace.ptr;

                    let mut args: [*mut c_void; 12] = [
                        &mut arg_seqs as *mut _ as *mut c_void,
                        &mut arg_motifs as *mut _ as *mut c_void,
                        &mut arg_tasks as *mut _ as *mut c_void,
                        &mut arg_ckpt as *mut _ as *mut c_void,
                        &mut arg_centers as *mut _ as *mut c_void,
                        &mut arg_metas as *mut _ as *mut c_void,
                        &mut arg_jobs as *mut _ as *mut c_void,
                        &mut arg_njobs as *mut _ as *mut c_void,
                        &mut arg_wpb as *mut _ as *mut c_void,
                        &mut arg_stride as *mut _ as *mut c_void,
                        &mut arg_params as *mut _ as *mut c_void,
                        &mut arg_wtr as *mut _ as *mut c_void,
                    ];
                    self.api.check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.kernels.checkpoint_block_trace,
                                grid_x,
                                1,
                                1,
                                block_x,
                                1,
                                1,
                                smem_bytes,
                                lane.streams[0],
                                args.as_mut_ptr(),
                                ptr::null_mut(),
                            )
                        },
                        "cuLaunchKernel(checkpoint_block_trace_compact)",
                    )?;
                }

                for (bi, &(j_start, j_len, max_m)) in nc_ranges.iter().enumerate() {
                    if j_len == 0 || max_m == 0 {
                        continue;
                    }
                    let (warps_per_blk, smem_stride_ints) =
                        Self::choose_warp_launch_for(max_m, j_len, sm_count);
                    let grid_x = (j_len as u32).div_ceil(warps_per_blk);
                    let block_x = warps_per_blk * 32;
                    let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                    let mut arg_seqs = pool.d_seqs.ptr;
                    let mut arg_motifs = pool.d_motifs.ptr;
                    let mut arg_tasks = pool.d_tasks.ptr;
                    let mut arg_ckpt = pool.scan_d_a.ptr;
                    let mut arg_centers = pool.scan_d_b.ptr;
                    let mut arg_metas = pool.scan_d_c.ptr;
                    let mut arg_jobs = sp.d_btrace.ptr
                        + (j_start * std::mem::size_of::<CheckpointBlockJob>()) as u64;
                    let mut arg_njobs = j_len as u32;
                    let mut arg_wpb = warps_per_blk;
                    let mut arg_stride = smem_stride_ints;
                    let mut arg_params = params_gpu;
                    let mut arg_wtr = sp.d_trace.ptr;

                    let mut args: [*mut c_void; 12] = [
                        &mut arg_seqs as *mut _ as *mut c_void,
                        &mut arg_motifs as *mut _ as *mut c_void,
                        &mut arg_tasks as *mut _ as *mut c_void,
                        &mut arg_ckpt as *mut _ as *mut c_void,
                        &mut arg_centers as *mut _ as *mut c_void,
                        &mut arg_metas as *mut _ as *mut c_void,
                        &mut arg_jobs as *mut _ as *mut c_void,
                        &mut arg_njobs as *mut _ as *mut c_void,
                        &mut arg_wpb as *mut _ as *mut c_void,
                        &mut arg_stride as *mut _ as *mut c_void,
                        &mut arg_params as *mut _ as *mut c_void,
                        &mut arg_wtr as *mut _ as *mut c_void,
                    ];
                    self.api.check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.kernels.checkpoint_block_trace,
                                grid_x,
                                1,
                                1,
                                block_x,
                                1,
                                1,
                                smem_bytes,
                                if multi_nc { lane.streams[bi + 1] } else { lane.streams[0] },
                                args.as_mut_ptr(),
                                ptr::null_mut(),
                            )
                        },
                        "cuLaunchKernel(checkpoint_block_trace)",
                    )?;
                }
                if multi_nc {
                    lane.join_streams_to_0(&self.api, nc_mask)?;
                }

                // Append descending wave ops across all SMs (1 task per block)
                let mut arg_seqs = pool.d_seqs.ptr;
                let mut arg_motifs = pool.d_motifs.ptr;
                let mut arg_tasks = pool.d_tasks.ptr;
                let mut arg_centers = pool.scan_d_b.ptr;
                let mut arg_nt = cn as u32;
                let mut arg_jobs = sp.d_ctasks.ptr;
                let mut arg_jstarts = sp.d_segs.ptr;
                let mut arg_jcnts = sp.d_n_segs.ptr;
                let mut arg_wtr = sp.d_trace.ptr;
                let mut arg_metas = pool.scan_d_c.ptr;
                let mut arg_ops = pool.scan_d_d.ptr;
                let mut args_tb: [*mut c_void; 11] = [
                    &mut arg_seqs as *mut _ as *mut c_void,
                    &mut arg_motifs as *mut _ as *mut c_void,
                    &mut arg_tasks as *mut _ as *mut c_void,
                    &mut arg_centers as *mut _ as *mut c_void,
                    &mut arg_nt as *mut _ as *mut c_void,
                    &mut arg_jobs as *mut _ as *mut c_void,
                    &mut arg_jstarts as *mut _ as *mut c_void,
                    &mut arg_jcnts as *mut _ as *mut c_void,
                    &mut arg_wtr as *mut _ as *mut c_void,
                    &mut arg_metas as *mut _ as *mut c_void,
                    &mut arg_ops as *mut _ as *mut c_void,
                ];
                let tb_block = 32u32;
                let tb_grid = cn as u32;
                self.api.check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.kernels.checkpoint_traceback,
                            tb_grid,
                            1,
                            1,
                            tb_block,
                            1,
                            1,
                            0,
                            lane.streams[0],
                            args_tb.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(checkpoint_traceback)",
                )?;
                if rem_blocks.iter().any(|&r| r > 0) {
                    self.api.check(
                        unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                        "sync(ckpt_tb)",
                    )?;
                }
            }

            pool.scan_h_misc.ensure_bytes(&self.api, metas_bytes)?;
            pool.slots[0].h_ops.ensure_bytes(&self.api, ops_bytes)?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.scan_h_misc.ptr as *mut c_void,
                        pool.scan_d_c.ptr,
                        metas_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyDtoHAsync(ckpt_metas)",
            )?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.slots[0].h_ops.ptr as *mut c_void,
                        pool.scan_d_d.ptr,
                        ops_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyDtoHAsync(ckpt_ops)",
            )?;
            self.api.check(
                unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                "sync(ckpt_d2h)",
            )?;

            let metas = unsafe { pool.scan_h_misc.as_slice::<CheckpointAlignMeta>(cn) };
            let raw_ops = unsafe { pool.slots[0].h_ops.as_slice::<u8>(ops_bytes) };
            for ridx in 0..cn {
                let ti = reordered[ridx];
                let t = &tasks[ti];
                let meta = metas[ridx];
                if meta.overflow != 0 {
                    out[ti].overflow = true;
                    continue;
                }
                let m = motifs[t.motif_idx].len();
                let ops_cnt = meta.ops_written as usize;
                let n_bytes = ops_cnt.div_ceil(4);
                let base_off = task_ops_offs[ridx];
                out[ti] = CheckpointRawGpuResult {
                    score: meta.score,
                    start_j: ((meta.cur_j as usize) + 1) % m,
                    ops_written: ops_cnt,
                    packed_ops: raw_ops[base_off..base_off + n_bytes].to_vec(),
                    overflow: false,
                };
            }
        }

        Ok(out)
    }

    /// Hybrid CPU Pass-1 + GPU parallel multi-SM Pass-2 block trace + CPU L3-cache traceback
    /// for single giant arrays (`len >= 131 kb`, e.g. multi-megabase T2T-CHM13 centromeres),
    /// strictly bounded within `VramBudget` so 4 GB / 8 GB / 24 GB / 48 GB GPUs never OOM.
    pub fn checkpoint_align_giant_hybrid(
        &self,
        seq: &[i8],
        motif: &[i8],
        params: &ScoringParams,
        band_half_width: Option<usize>,
    ) -> Result<AlignmentResult, String> {
        let n = seq.len();
        let m = motif.len();
        if n == 0 || m == 0 || m > MAX_GPU_MOTIF_LEN {
            return Ok(cyclic_dp_align_checkpointed_banded(
                seq,
                motif,
                params,
                512,
                band_half_width,
            ));
        }

        let prof = std::env::var("VAMPIRE_CUDA_PROFILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        // Step 1: Run Pass 1 checkpoints + band centers on CPU without holding GPU lock.
        let t_p1 = std::time::Instant::now();
        let pass1 = crate::dp::cyclic_dp_pass1_checkpoints_banded(
            seq,
            motif,
            params,
            512,
            band_half_width,
        );
        let pass1_ms = t_p1.elapsed().as_secs_f64() * 1000.0;
        let num_blocks = n.div_ceil(512);
        let bw = band_half_width.unwrap_or(0);
        let band_width = 2 * bw + 1;
        let params_gpu = ScoringParamsGpu::from(params);
        let sm_count = self.info.sm_count.max(1) as usize;

        let mut ops_rev: Vec<u8> = Vec::with_capacity(n + n / m + 16);
        let mut cur_j = pass1.end_j;
        let mut cur_st = pass1.end_state;
        let mut host_tr: Vec<u8> = Vec::new();
        let mut job_list: Vec<CheckpointBlockJob> = Vec::new();
        let mut job_metas: Vec<(usize, usize, usize, bool)> = Vec::new(); // (tr_off, blen, row_stride, is_banded)
        let mut gpu_p2_ms = 0.0f64;
        let mut tb_ms = 0.0f64;
        let mut waves = 0usize;

        let init_budget = self.query_vram_budget()?.divided(NUM_GPU_LANES);
        let mut blk_hi = num_blocks;
        while blk_hi > 0 {
            waves += 1;
            let budget = init_budget;
            let wave_trace_cap = budget
                .trace_chunk_bytes
                .min(128 * 1024 * 1024)
                .max(4 * 1024 * 1024);
            let wave_total_cap = (budget.usable_bytes * 60 / 100).max(8 * 1024 * 1024);

            let mut blk_lo = blk_hi;
            let mut wave_tr_bytes = 0usize;
            let mut wave_rows = 0usize;
            let mut wave_blocks = 0usize;
            while blk_lo > 0 {
                let b = blk_lo - 1;
                let row_start = b * 512;
                let blen = ((b + 1) * 512).min(n) - row_start;
                let has_unbanded = pass1.row_centers[row_start..row_start + blen]
                    .iter()
                    .any(|&c| (c & crate::dp::ROW_UNBANDED_FLAG) != 0);
                let is_banded_blk = bw > 0 && band_width < m && !has_unbanded;
                let row_stride = if is_banded_blk { band_width } else { m };
                let tr_add = blen * row_stride;
                let prefix_blocks = b.min(8);
                let prefix_overhead =
                    prefix_blocks * (512 * (1 + std::mem::size_of::<u16>()) + 3 * m * 4);
                let new_tr = wave_tr_bytes + tr_add;
                let new_persist = (wave_rows + blen) * (1 + std::mem::size_of::<u16>())
                    + (wave_blocks + 1) * 3 * m * 4
                    + prefix_overhead
                    + m
                    + 4096;
                if wave_blocks > 0
                    && (new_tr > wave_trace_cap || new_tr + new_persist > wave_total_cap)
                {
                    break;
                }
                wave_tr_bytes = new_tr;
                wave_rows += blen;
                wave_blocks += 1;
                blk_lo = b;
            }

            let blk_prefix = blk_lo.saturating_sub(8);
            let row_base = blk_prefix * 512;
            let row_hi = (blk_hi * 512).min(n);
            let wave_seq = &seq[row_base..row_hi];
            let wave_centers = &pass1.row_centers[row_base..row_hi];
            let wave_ckpt = &pass1.checkpoints[blk_prefix * 3 * m..blk_hi * 3 * m];

            job_list.clear();
            job_metas.clear();
            let mut tr_off = 0usize;
            for b in blk_lo..blk_hi {
                let row_start = b * 512;
                let blen = ((b + 1) * 512).min(n) - row_start;
                let has_unbanded = pass1.row_centers[row_start..row_start + blen]
                    .iter()
                    .any(|&c| (c & crate::dp::ROW_UNBANDED_FLAG) != 0);
                let is_banded_blk = bw > 0 && band_width < m && !has_unbanded;
                let is_compact_blk = is_banded_blk && bw <= 52;
                let row_stride = if is_banded_blk { band_width } else { m };
                job_list.push(CheckpointBlockJob {
                    trace_off: tr_off as u64,
                    task_idx: 0,
                    blk_idx: (b - blk_prefix) as u32,
                    row_stride: row_stride as u32,
                    is_banded_blk: if is_compact_blk {
                        2
                    } else {
                        u32::from(is_banded_blk)
                    },
                });
                job_metas.push((tr_off, blen, row_stride, is_banded_blk));
                tr_off += blen * row_stride;
            }
            let mut launch_jobs: Vec<CheckpointBlockJob> = Vec::with_capacity(job_list.len());
            let mut compact_jobs: Vec<CheckpointBlockJob> = Vec::new();
            for &j in &job_list {
                if j.is_banded_blk != 2 {
                    launch_jobs.push(j);
                } else {
                    compact_jobs.push(j);
                }
            }
            let split = launch_jobs.len();
            launch_jobs.extend_from_slice(&compact_jobs);

            let t_gpu = std::time::Instant::now();
            {
                let lane = &self.lanes[3];
                let mut pool_guard = lane.pool.lock().map_err(|_| "CUDA backend mutex poisoned")?;
                let pool = &mut *pool_guard;
                let _ctx = CtxGuard::enter(&self.api, self.ctx)?;
                let live_budget = Self::cached_budget_lane(&self.api, pool, NUM_GPU_LANES)?;
                pool.trim_device_to(&self.api, live_budget.usable_bytes * 75 / 100);

                let seq_bytes = wave_seq.len();
                let motif_bytes = m;
                let ckpt_bytes = wave_ckpt.len() * std::mem::size_of::<i32>();
                let centers_bytes = wave_centers.len() * std::mem::size_of::<u16>();
                let task_bytes = std::mem::size_of::<CheckpointTaskDesc>();
                let meta_bytes = std::mem::size_of::<CheckpointAlignMeta>();
                let njobs = job_list.len();
                let jobs_bytes = njobs * std::mem::size_of::<CheckpointBlockJob>();

                pool.h_seqs.ensure_bytes(&self.api, seq_bytes)?;
                pool.h_motifs.ensure_bytes(&self.api, motif_bytes)?;
                pool.h_tasks.ensure_bytes(&self.api, task_bytes)?;
                pool.scan_h_u32_a.ensure_bytes(&self.api, ckpt_bytes)?;
                pool.scan_h_u32_b.ensure_bytes(&self.api, centers_bytes)?;
                pool.scan_h_misc.ensure_bytes(&self.api, meta_bytes)?;
                pool.slots[0].h_ctasks.ensure_bytes(&self.api, jobs_bytes)?;
                pool.slots[0].h_ops.ensure_bytes(&self.api, wave_tr_bytes)?;

                unsafe {
                    pool.h_seqs
                        .as_mut_slice::<i8>(seq_bytes)
                        .copy_from_slice(wave_seq);
                    pool.h_motifs
                        .as_mut_slice::<i8>(motif_bytes)
                        .copy_from_slice(motif);
                    pool.scan_h_u32_a
                        .as_mut_slice::<i32>(wave_ckpt.len())
                        .copy_from_slice(wave_ckpt);
                    pool.scan_h_u32_b
                        .as_mut_slice::<u16>(wave_centers.len())
                        .copy_from_slice(wave_centers);
                    pool.h_tasks.as_mut_slice::<CheckpointTaskDesc>(1)[0] = CheckpointTaskDesc {
                        seq_off: 0,
                        ckpt_off: 0,
                        centers_off: 0,
                        ops_out_off: 0,
                        seq_len: wave_seq.len() as u32,
                        motif_off: 0,
                        motif_len: m as u32,
                        band_half_width: bw as u32,
                        ops_cap: 0,
                        num_blocks: (blk_hi - blk_prefix) as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    pool.scan_h_misc.as_mut_slice::<CheckpointAlignMeta>(1)[0] =
                        CheckpointAlignMeta {
                            score: pass1.best_score,
                            best_j: pass1.end_j as u32,
                            best_st: u32::from(pass1.end_state),
                            locked_row: pass1.locked_row.saturating_sub(row_base) as u32,
                            cur_j: pass1.end_j as u32,
                            cur_st: u32::from(pass1.end_state),
                            ops_written: 0,
                            overflow: 0,
                        };
                    pool.slots[0]
                        .h_ctasks
                        .as_mut_slice::<CheckpointBlockJob>(njobs)
                        .copy_from_slice(&launch_jobs);
                }

                pool.d_seqs.ensure_bytes(&self.api, seq_bytes)?;
                pool.d_motifs.ensure_bytes(&self.api, motif_bytes)?;
                pool.d_tasks.ensure_bytes(&self.api, task_bytes)?;
                pool.scan_d_a.ensure_bytes(&self.api, ckpt_bytes)?;
                pool.scan_d_b.ensure_bytes(&self.api, centers_bytes)?;
                pool.scan_d_c.ensure_bytes(&self.api, meta_bytes)?;
                pool.slots[0].d_ctasks.ensure_bytes(&self.api, jobs_bytes)?;
                pool.slots[0].d_trace.ensure_bytes(&self.api, wave_tr_bytes)?;

                let s0 = lane.streams[0];
                for (dst, src, bytes, label) in [
                    (pool.d_seqs.ptr, pool.h_seqs.ptr, seq_bytes, "giant_seqs"),
                    (pool.d_motifs.ptr, pool.h_motifs.ptr, motif_bytes, "giant_motif"),
                    (pool.d_tasks.ptr, pool.h_tasks.ptr, task_bytes, "giant_task"),
                    (pool.scan_d_a.ptr, pool.scan_h_u32_a.ptr, ckpt_bytes, "giant_ckpt"),
                    (pool.scan_d_b.ptr, pool.scan_h_u32_b.ptr, centers_bytes, "giant_centers"),
                    (pool.scan_d_c.ptr, pool.scan_h_misc.ptr, meta_bytes, "giant_meta"),
                    (pool.slots[0].d_ctasks.ptr, pool.slots[0].h_ctasks.ptr, jobs_bytes, "giant_jobs"),
                ] {
                    self.api.check(
                        unsafe { (self.api.cu_memcpy_htod_async)(dst, src as *const c_void, bytes, s0) },
                        label,
                    )?;
                }

                let njobs = launch_jobs.len();
                if split > 0 {
                    let (warps_per_blk, smem_stride_ints) =
                        Self::choose_warp_launch_for(m, split, sm_count);
                    let grid_x = (split as u32).div_ceil(warps_per_blk);
                    let block_x = warps_per_blk * 32;
                    let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                    let mut arg_seqs = pool.d_seqs.ptr;
                    let mut arg_motifs = pool.d_motifs.ptr;
                    let mut arg_tasks = pool.d_tasks.ptr;
                    let mut arg_ckpt = pool.scan_d_a.ptr;
                    let mut arg_centers = pool.scan_d_b.ptr;
                    let mut arg_metas = pool.scan_d_c.ptr;
                    let mut arg_jobs = pool.slots[0].d_ctasks.ptr;
                    let mut arg_njobs = split as u32;
                    let mut arg_wpb = warps_per_blk;
                    let mut arg_stride = smem_stride_ints;
                    let mut arg_params = params_gpu;
                    let mut arg_wtr = pool.slots[0].d_trace.ptr;
                    let mut args: [*mut c_void; 12] = [
                        &mut arg_seqs as *mut _ as *mut c_void,
                        &mut arg_motifs as *mut _ as *mut c_void,
                        &mut arg_tasks as *mut _ as *mut c_void,
                        &mut arg_ckpt as *mut _ as *mut c_void,
                        &mut arg_centers as *mut _ as *mut c_void,
                        &mut arg_metas as *mut _ as *mut c_void,
                        &mut arg_jobs as *mut _ as *mut c_void,
                        &mut arg_njobs as *mut _ as *mut c_void,
                        &mut arg_wpb as *mut _ as *mut c_void,
                        &mut arg_stride as *mut _ as *mut c_void,
                        &mut arg_params as *mut _ as *mut c_void,
                        &mut arg_wtr as *mut _ as *mut c_void,
                    ];
                    self.api.check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.kernels.checkpoint_block_trace,
                                grid_x,
                                1,
                                1,
                                block_x,
                                1,
                                1,
                                smem_bytes,
                                s0,
                                args.as_mut_ptr(),
                                ptr::null_mut(),
                            )
                        },
                        "cuLaunchKernel(giant_checkpoint_block_trace)",
                    )?;
                }
                if split < njobs {
                    let c_len = njobs - split;
                    let ints_per_warp = (6 * band_width + m.div_ceil(4) + 3) & !3;
                    let bytes_per_warp = ints_per_warp * 4;
                    let max_wpb = (44_000 / bytes_per_warp.max(1)).clamp(1, 8);
                    let target_blocks = sm_count.max(1) * 4;
                    let mut wpb = max_wpb;
                    while wpb > 1 && c_len.div_ceil(wpb) < target_blocks {
                        wpb >>= 1;
                    }
                    let warps_per_blk = wpb as u32;
                    let smem_stride_ints = ints_per_warp as u32;
                    let grid_x = (c_len as u32).div_ceil(warps_per_blk);
                    let block_x = warps_per_blk * 32;
                    let smem_bytes = warps_per_blk * smem_stride_ints * 4;

                    let mut arg_seqs = pool.d_seqs.ptr;
                    let mut arg_motifs = pool.d_motifs.ptr;
                    let mut arg_tasks = pool.d_tasks.ptr;
                    let mut arg_ckpt = pool.scan_d_a.ptr;
                    let mut arg_centers = pool.scan_d_b.ptr;
                    let mut arg_metas = pool.scan_d_c.ptr;
                    let mut arg_jobs = pool.slots[0].d_ctasks.ptr
                        + (split * std::mem::size_of::<CheckpointBlockJob>()) as u64;
                    let mut arg_njobs = c_len as u32;
                    let mut arg_wpb = warps_per_blk;
                    let mut arg_stride = smem_stride_ints;
                    let mut arg_params = params_gpu;
                    let mut arg_wtr = pool.slots[0].d_trace.ptr;
                    let mut args: [*mut c_void; 12] = [
                        &mut arg_seqs as *mut _ as *mut c_void,
                        &mut arg_motifs as *mut _ as *mut c_void,
                        &mut arg_tasks as *mut _ as *mut c_void,
                        &mut arg_ckpt as *mut _ as *mut c_void,
                        &mut arg_centers as *mut _ as *mut c_void,
                        &mut arg_metas as *mut _ as *mut c_void,
                        &mut arg_jobs as *mut _ as *mut c_void,
                        &mut arg_njobs as *mut _ as *mut c_void,
                        &mut arg_wpb as *mut _ as *mut c_void,
                        &mut arg_stride as *mut _ as *mut c_void,
                        &mut arg_params as *mut _ as *mut c_void,
                        &mut arg_wtr as *mut _ as *mut c_void,
                    ];
                    self.api.check(
                        unsafe {
                            (self.api.cu_launch_kernel)(
                                self.kernels.checkpoint_block_trace,
                                grid_x,
                                1,
                                1,
                                block_x,
                                1,
                                1,
                                smem_bytes,
                                s0,
                                args.as_mut_ptr(),
                                ptr::null_mut(),
                            )
                        },
                        "cuLaunchKernel(giant_checkpoint_block_trace_compact)",
                    )?;
                }
                self.api.check(
                    unsafe {
                        (self.api.cu_memcpy_dtoh_async)(
                            pool.slots[0].h_ops.ptr as *mut c_void,
                            pool.slots[0].d_trace.ptr,
                            wave_tr_bytes,
                            s0,
                        )
                    },
                    "cuMemcpyDtoHAsync(giant_trace)",
                )?;
                self.api.check(
                    unsafe { (self.api.cu_stream_synchronize)(s0) },
                    "sync(giant_trace)",
                )?;

                host_tr.resize(wave_tr_bytes, 0);
                unsafe {
                    host_tr.copy_from_slice(pool.slots[0].h_ops.as_slice::<u8>(wave_tr_bytes));
                }
            }
            gpu_p2_ms += t_gpu.elapsed().as_secs_f64() * 1000.0;

            // Traceback descending in L3 cache while GPU lock is completely free.
            let t_tb = std::time::Instant::now();
            for b in (blk_lo..blk_hi).rev() {
                let (off, blen, row_stride, is_banded) = job_metas[b - blk_lo];
                let row_start = b * 512;
                let row_end = row_start + blen;
                crate::dp::traceback_block_trace_into(
                    &seq[row_start..row_end],
                    motif,
                    &pass1.row_centers[row_start..row_end],
                    &host_tr[off..off + blen * row_stride],
                    row_stride,
                    is_banded,
                    bw,
                    &mut cur_j,
                    &mut cur_st,
                    &mut ops_rev,
                );
            }
            tb_ms += t_tb.elapsed().as_secs_f64() * 1000.0;

            blk_hi = blk_lo;
        }

        let t_fin = std::time::Instant::now();
        ops_rev.reverse();
        let start_j = (cur_j + 1) % m;
        let cigar = ops_to_cigar(&ops_rev, m);
        let copy_number = compute_copy_number_from_ops(&ops_rev, m);
        let (pct_matches, pct_indels) = compute_alignment_metrics(&ops_rev, n);
        tb_ms += t_fin.elapsed().as_secs_f64() * 1000.0;
        if prof {
            eprintln!(
                "[vampire-cuda-giant] n={} m={} bw={} waves={} pass1_ms={:.1}ms gpu_p2_ms={:.1}ms tb_cigar_ms={:.1}ms",
                n, m, bw, waves, pass1_ms, gpu_p2_ms, tb_ms
            );
        }
        Ok(AlignmentResult {
            score: pass1.best_score,
            start_j,
            ops: ops_rev,
            cigar,
            copy_number,
            pct_matches,
            pct_indels,
        })
    }

    /// Evaluate Stage 1 sliding-window harmonic smoothness on GPU in strictly VRAM-bounded chunks.
    /// Returns bit-exact packed flags (`bit 31 = valid`) for windows `0..=hits.len() - hw`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_harmonic_windows_batch(
        &self,
        hits: &[HitPosDist],
        hw: usize,
        min_inliers: usize,
        max_period: usize,
        min_smoothness: i32,
        max_d: usize,
        alpha: f64,
        out_packed: &mut Vec<u32>,
    ) -> Result<(), String> {
        if hits.len() < hw || hw < 3 || hw > 6 {
            out_packed.clear();
            return Ok(());
        }
        let num_windows = hits.len() + 1 - hw;
        out_packed.resize(num_windows, 0u32);

        let lane = &self.lanes[0];
        let mut pool_guard = lane.pool.lock().map_err(|_| "CUDA backend mutex poisoned")?;
        let pool = &mut *pool_guard;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;
        let budget = Self::cached_budget_lane(&self.api, pool, 1)?;
        pool.trim_device_to(&self.api, budget.usable_bytes * 75 / 100);

        let need_max_d = max_d.max(256);
        if pool.harmonic_ln_max_d < need_max_d || pool.harmonic_ln_lut.ptr == 0 {
            let alloc_max_d = need_max_d.next_power_of_two().max(4096);
            let stride = alloc_max_d + 1;
            let n_elems = 4 * stride;
            let bytes = n_elems * std::mem::size_of::<f64>();
            pool.scan_h_misc.ensure_bytes(&self.api, bytes)?;
            pool.harmonic_ln_lut.ensure_bytes(&self.api, bytes)?;
            unsafe {
                let dst = pool.scan_h_misc.as_mut_slice::<f64>(n_elems);
                for (row_idx, div) in [1.0_f64, 0.5_f64, 3.0_f64, 0.25_f64].into_iter().enumerate() {
                    let base = row_idx * stride;
                    dst[base] = 0.0;
                    for d in 1..=alloc_max_d {
                        let df = d as f64;
                        let xf = if row_idx == 2 { df / div } else { df * div };
                        dst[base + d] = xf.max(1.0).ln();
                    }
                }
            }
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.harmonic_ln_lut.ptr,
                        pool.scan_h_misc.ptr as *const c_void,
                        bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(harmonic_ln_lut)",
            )?;
            pool.harmonic_ln_max_d = alloc_max_d;
        }
        let ln_stride = (pool.harmonic_ln_max_d + 1) as u32;

        let chunk_wins = (budget.io_chunk_bytes / 16).clamp(65_536, 4_000_000);
        let mut cursor = 0usize;
        while cursor < num_windows {
            let end = (cursor + chunk_wins).min(num_windows);
            let c_wins = end - cursor;
            let c_hits = c_wins + hw - 1;
            let hits_bytes = c_hits * std::mem::size_of::<HitPosDist>();
            let out_bytes = c_wins * std::mem::size_of::<u32>();

            pool.h_seqs.ensure_bytes(&self.api, hits_bytes)?;
            pool.d_seqs.ensure_bytes(&self.api, hits_bytes)?;
            pool.scan_d_a.ensure_bytes(&self.api, out_bytes)?;
            pool.scan_h_u32_a.ensure_bytes(&self.api, out_bytes)?;

            unsafe {
                let dst = pool.h_seqs.as_mut_slice::<HitPosDist>(c_hits);
                dst.copy_from_slice(&hits[cursor..cursor + c_hits]);
            }
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        pool.d_seqs.ptr,
                        pool.h_seqs.ptr as *const c_void,
                        hits_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(harm_hits)",
            )?;

            let block_x = 256u32;
            let grid_x = (c_wins as u32).div_ceil(block_x);
            let mut arg_hits = pool.d_seqs.ptr;
            let mut arg_lut = pool.harmonic_ln_lut.ptr;
            let mut arg_nwins = c_wins as u32;
            let mut arg_thits = c_hits as u32;
            let mut arg_hw = hw as u32;
            let mut arg_minin = min_inliers as u32;
            let mut arg_maxp = max_period as c_int;
            let mut arg_mins = min_smoothness as c_int;
            let mut arg_stride = ln_stride;
            let mut arg_alpha = alpha;
            let mut arg_out = pool.scan_d_a.ptr;

            let mut args: [*mut c_void; 11] = [
                &mut arg_hits as *mut _ as *mut c_void,
                &mut arg_lut as *mut _ as *mut c_void,
                &mut arg_nwins as *mut _ as *mut c_void,
                &mut arg_thits as *mut _ as *mut c_void,
                &mut arg_hw as *mut _ as *mut c_void,
                &mut arg_minin as *mut _ as *mut c_void,
                &mut arg_maxp as *mut _ as *mut c_void,
                &mut arg_mins as *mut _ as *mut c_void,
                &mut arg_stride as *mut _ as *mut c_void,
                &mut arg_alpha as *mut _ as *mut c_void,
                &mut arg_out as *mut _ as *mut c_void,
            ];
            self.api.check(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.kernels.eval_harmonic_windows,
                        grid_x,
                        1,
                        1,
                        block_x,
                        1,
                        1,
                        0,
                        lane.streams[0],
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel(eval_harmonic_windows)",
            )?;
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.scan_h_u32_a.ptr as *mut c_void,
                        pool.scan_d_a.ptr,
                        out_bytes,
                        lane.streams[0],
                    )
                },
                "cuMemcpyDtoHAsync(harm_packed)",
            )?;
            self.api.check(
                unsafe { (self.api.cu_stream_synchronize)(lane.streams[0]) },
                "sync(eval_harmonic_windows)",
            )?;
            let got = unsafe { pool.scan_h_u32_a.as_slice::<u32>(c_wins) };
            out_packed[cursor..end].copy_from_slice(got);
            cursor = end;
        }
        Ok(())
    }
}

fn env_key() -> String {
    format!(
        "{}|{}|{}|{}|{}|{}",
        std::env::var("VAMPIRE_CUDA_LIB").unwrap_or_default(),
        std::env::var("VAMPIRE_NVRTC_LIB").unwrap_or_default(),
        std::env::var("VAMPIRE_CUDA_FORCE_PTX").unwrap_or_default(),
        std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default(),
        std::env::var("VAMPIRE_CUDA_DEVICE").unwrap_or_default(),
        std::env::var("VAMPIRE_CUDA_CACHE_DIR").unwrap_or_default(),
    )
}

static BACKEND_CACHE: Mutex<Option<(String, Result<Arc<CudaBackend>, String>)>> = Mutex::new(None);

/// Lazily obtain the active `CudaBackend`. Never called unless `--gpu` is enabled.
/// When `gpu_strict` is true, errors propagate loudly; otherwise callers fall back to CPU.
pub fn try_get_backend(gpu_strict: bool) -> Result<Arc<CudaBackend>, String> {
    let key = env_key();
    let mut guard = BACKEND_CACHE
        .lock()
        .map_err(|_| "CUDA cache mutex poisoned".to_string())?;
    if let Some((ref cached_key, ref res)) = *guard {
        if *cached_key == key {
            return res.clone();
        }
    }
    let init_res = CudaBackend::init().map(Arc::new);
    let _ = gpu_strict;
    *guard = Some((key, init_res.clone()));
    init_res
}

/// Inspect CUDA device availability & compiler mode (`nvrtc-cubin` / `embedded-ptx` / error).
pub fn cuda_info() -> Result<CudaDeviceInfo, String> {
    let b = try_get_backend(false)?;
    Ok(b.info.clone())
}

/// Dynamic threshold (in DP cell updates `sum(seq_len * motif_len)`) below which tiny inputs
/// stay on CPU Rayon to avoid PCIe overhead. Overridable via `VAMPIRE_GPU_MIN_CELLS`.
pub fn gpu_min_cells(default: u64) -> u64 {
    if let Ok(val) = std::env::var("VAMPIRE_GPU_MIN_CELLS") {
        if let Ok(parsed) = val.parse::<u64>() {
            return parsed;
        }
    }
    default
}

// Keep `NEG_INF` referenced here for compile-time constant parity check
const _: () = {
    assert!(NEG_INF == -1_000_000_000);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anno::{
        align_motif_with_bg, anno_sequences_rs_checked, compute_motif_distances_rs_with_gpu,
        segment_open_cost, AnnoConfig, AnnoMotif,
    };
    use crate::dp::{adaptive_band_width, compute_scaled_gaps, cyclic_dp_forward_2row};
    use crate::scan::{scan_sequences_rs_checked, ScanConfig};
    use crate::seq::encode_seq_bytes;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard {
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl EnvGuard {
        fn set(pairs: &[(&'static str, Option<&str>)]) -> Self {
            let mut saved = Vec::with_capacity(pairs.len());
            for &(k, val) in pairs {
                saved.push((k, std::env::var(k).ok()));
                match val {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
            Self { saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, orig) in self.saved.drain(..).rev() {
                match orig {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 32) as u32
        }
        fn f64(&mut self) -> f64 {
            (self.next_u32() as f64) / (u32::MAX as f64 + 1.0)
        }
    }

    fn make_motif_enc(len: usize, seed: u64) -> Vec<i8> {
        let mut rng = Rng(seed);
        (0..len).map(|_| (rng.next_u32() % 4) as i8).collect()
    }

    fn make_locus_with_flanks(motif: &[i8], copies: usize, mr: f64, seed: u64) -> Vec<i8> {
        let mut rng = Rng(seed);
        let mut out = Vec::new();
        // Random left flank + homopolymer run + 'N'
        for _ in 0..45 {
            out.push((rng.next_u32() % 4) as i8);
        }
        out.extend_from_slice(&[0i8; 10]); // AAAAAAAAAA
        out.push(-1); // N base
        for _ in 0..copies {
            for &b in motif {
                let r = rng.f64();
                if r < mr * 0.6 {
                    out.push(((b as u32 + 1 + (rng.next_u32() % 3)) % 4) as i8);
                } else if r < mr * 0.8 {
                    out.push((rng.next_u32() % 4) as i8);
                    out.push(b);
                } else if r >= mr {
                    out.push(b);
                }
            }
        }
        for _ in 0..55 {
            out.push((rng.next_u32() % 4) as i8);
        }
        out
    }

    #[test]
    fn test_bstate_gpu_matches_cpu_bit_for_bit() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
        ]);
        let Ok(backend) = try_get_backend(false) else {
            eprintln!("skipping test_bstate_gpu_matches_cpu_bit_for_bit: CUDA unavailable");
            return;
        };

        let periods = [1usize, 3, 5, 18, 31, 32, 33, 64, 171, 350, 662, 1024];
        let mut seq_storage: Vec<Vec<i8>> = Vec::new();
        let mut motif_storage: Vec<Vec<i8>> = Vec::new();
        let mut tasks: Vec<BStateGpuTask> = Vec::new();

        for (idx, &m) in periods.iter().enumerate() {
            let motif = make_motif_enc(m, 1000 + idx as u64);
            let copies = (1400 / m.max(1)).clamp(3, 18);
            let seq = make_locus_with_flanks(&motif, copies, 0.14, 2000 + idx as u64);
            let widx = seq_storage.len();
            let midx = motif_storage.len();
            seq_storage.push(seq);
            motif_storage.push(motif);
            tasks.push(BStateGpuTask {
                win_idx: widx,
                motif_idx: midx,
                seg_open: segment_open_cost(m, &ScoringParams::anno_default()),
            });
        }
        // Add random DNA (no-hit) + poly-homopolymer cases
        let rand_widx = seq_storage.len();
        seq_storage.push(make_motif_enc(600, 9999));
        for midx in [1usize, 4, 8] {
            tasks.push(BStateGpuTask {
                win_idx: rand_widx,
                motif_idx: midx,
                seg_open: segment_open_cost(motif_storage[midx].len(), &ScoringParams::anno_default()),
            });
        }

        let seq_refs: Vec<&[i8]> = seq_storage.iter().map(|v| v.as_slice()).collect();
        let motif_refs: Vec<&[i8]> = motif_storage.iter().map(|v| v.as_slice()).collect();

        for params in [
            ScoringParams::anno_default(),
            ScoringParams {
                match_score: 2,
                mismatch_penalty: 5,
                gap_open_penalty: 3,
                gap_extend_penalty: 6, // gap_open < gap_extend fallback branch!
                homopolymer_alpha: 0.5,
                homopolymer_min_scale: 0.5,
            },
        ] {
            let (gpu_res, ovf) = backend
                .bstate_cyclic_dp_batch(&seq_refs, &motif_refs, &tasks, &params)
                .expect("GPU bstate batch failed");
            assert!(ovf.is_empty(), "unexpected overflow tasks: {:?}", ovf);

            for (ti, t) in tasks.iter().enumerate() {
                let s = seq_refs[t.win_idx];
                let m = motif_refs[t.motif_idx];
                let (go, ge) = compute_scaled_gaps(s, &params);
                let cpu_segs = align_motif_with_bg(s, &go, &ge, m, &params);
                let g_segs = &gpu_res[ti];
                assert_eq!(
                    g_segs.len(),
                    cpu_segs.len(),
                    "segment count mismatch for task {ti} (m={}, gap_open={}, gap_ext={})",
                    m.len(),
                    params.gap_open_penalty,
                    params.gap_extend_penalty
                );
                for (si, (gs, cs)) in g_segs.iter().zip(cpu_segs.iter()).enumerate() {
                    assert_eq!(gs.start, cs.start, "start mismatch task {ti} seg {si}");
                    assert_eq!(gs.start_j, cs.start_j, "start_j mismatch task {ti} seg {si}");
                    assert_eq!(gs.ops, cs.ops, "ops mismatch task {ti} seg {si} (m={})", m.len());
                }
            }
        }
    }

    #[test]
    fn test_forward_2row_gpu_matches_cpu_bit_for_bit() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
        ]);
        let Ok(backend) = try_get_backend(false) else {
            eprintln!("skipping test_forward_2row_gpu_matches_cpu_bit_for_bit: CUDA unavailable");
            return;
        };

        let periods = [1usize, 5, 31, 32, 33, 64, 65, 128, 300, 700, 1024];
        let mut seq_storage: Vec<Vec<i8>> = Vec::new();
        let mut motif_storage: Vec<Vec<i8>> = Vec::new();
        let mut tasks: Vec<ForwardGpuTask> = Vec::new();

        for (idx, &m) in periods.iter().enumerate() {
            let motif = make_motif_enc(m, 5000 + idx as u64);
            let seq = make_locus_with_flanks(&motif, 5, 0.15, 6000 + idx as u64);
            let sidx = seq_storage.len();
            let midx = motif_storage.len();
            let seq_len = seq.len();
            seq_storage.push(seq);
            motif_storage.push(motif);
            let bw = adaptive_band_width(m).unwrap_or(0);
            tasks.push(ForwardGpuTask {
                seq_idx: sidx,
                start: 10,
                len: seq_len - 20,
                motif_idx: midx,
                band_half_width: bw,
                reverse_seq: false,
                is_relaxed: false,
            });
            tasks.push(ForwardGpuTask {
                seq_idx: sidx,
                start: 5,
                len: seq_len - 15,
                motif_idx: midx,
                band_half_width: bw,
                reverse_seq: true,
                is_relaxed: false,
            });
        }

        let seq_refs: Vec<&[i8]> = seq_storage.iter().map(|v| v.as_slice()).collect();
        let motif_refs: Vec<&[i8]> = motif_storage.iter().map(|v| v.as_slice()).collect();

        for params in [ScoringParams::scan_default(), ScoringParams::relaxed_refine()] {
            let gpu_res = backend
                .forward_2row_batch(&seq_refs, &motif_refs, &tasks, &params)
                .expect("GPU forward_2row_batch failed");
            for (ti, t) in tasks.iter().enumerate() {
                let mut slice = seq_refs[t.seq_idx][t.start..t.start + t.len].to_vec();
                if t.reverse_seq {
                    slice.reverse();
                }
                let motif = motif_refs[t.motif_idx];
                let bw = (t.band_half_width > 0).then_some(t.band_half_width);
                let cpu = cyclic_dp_forward_2row(&slice, motif, &params, bw);
                assert_eq!(
                    gpu_res[ti], cpu,
                    "forward_2row parity mismatch task {ti} (m={}, rev={})",
                    motif.len(),
                    t.reverse_seq
                );
            }
        }
    }

    #[test]
    fn test_edit_distance_gpu_matches_cpu_bit_for_bit() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
            ("VAMPIRE_GPU_MIN_CELLS", Some("1")),
        ]);
        let Ok(backend) = try_get_backend(false) else {
            eprintln!("skipping test_edit_distance_gpu_matches_cpu_bit_for_bit: CUDA unavailable");
            return;
        };

        let mut motifs = Vec::new();
        let mut rng = Rng(777);
        let bases = ['A', 'C', 'G', 'T'];
        for i in 0..40 {
            let len = match i % 5 {
                0 => 6,
                1 => 25,
                2 => 64,
                3 => 171,
                _ => 420,
            };
            let s: String = (0..len)
                .map(|_| bases[(rng.next_u32() % 4) as usize])
                .collect();
            motifs.push(AnnoMotif {
                id: i,
                motif: s,
                copy_number: (100 - i) as f64,
                label: "UNKNOWN".into(),
            });
        }

        let cpu = compute_motif_distances_rs_with_gpu(&motifs, 4, None, false).unwrap();
        let gpu = compute_motif_distances_rs_with_gpu(&motifs, 4, Some(&backend), true).unwrap();
        assert_eq!(cpu, gpu, "GPU pairwise motif distance mismatch vs CPU");
    }

    #[test]
    fn test_embedded_compute75_ptx_fallback_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        {
            let _probe_env = EnvGuard::set(&[
                ("VAMPIRE_CUDA_LIB", None),
                ("VAMPIRE_CUDA_FORCE_PTX", None),
            ]);
            if try_get_backend(false).is_err() {
                eprintln!("skipping test_embedded_compute75_ptx_fallback_parity: CUDA unavailable");
                return;
            }
        }
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", Some("1")),
            ("VAMPIRE_GPU_MIN_CELLS", Some("1")),
        ]);
        let backend = try_get_backend(true).expect("embedded PTX load failed");
        assert_eq!(backend.info.compiler_mode, "embedded-ptx-compute_75");

        let unit = encode_seq_bytes(b"ATCGGCATCGATTGACCAGTA");
        let seq = make_locus_with_flanks(&unit, 12, 0.10, 42);
        let (go, ge) = compute_scaled_gaps(&seq, &ScoringParams::anno_default());
        let cpu = align_motif_with_bg(&seq, &go, &ge, &unit, &ScoringParams::anno_default());
        let task = BStateGpuTask {
            win_idx: 0,
            motif_idx: 0,
            seg_open: segment_open_cost(unit.len(), &ScoringParams::anno_default()),
        };
        let (gpu, ovf) = backend
            .bstate_cyclic_dp_batch(&[&seq], &[&unit], &[task], &ScoringParams::anno_default())
            .expect("PTX batch failed");
        assert!(ovf.is_empty());
        assert_eq!(gpu[0].len(), cpu.len());
        for (gs, cs) in gpu[0].iter().zip(cpu.iter()) {
            assert_eq!((gs.start, gs.start_j, &gs.ops), (cs.start, cs.start_j, &cs.ops));
        }
    }

    #[test]
    fn test_cuda_missing_lib_fallback_and_strict() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[("VAMPIRE_CUDA_LIB", Some("/nonexistent/libcuda.so.1"))]);
        assert!(try_get_backend(true).is_err());

        let seq = ("seq1".to_string(), "ATCGATCGATCGATCGATCGATCGATCGATCG".to_string());
        let strict_anno = AnnoConfig {
            gpu: true,
            gpu_strict: true,
            ..AnnoConfig::default()
        };
        assert!(anno_sequences_rs_checked(&[seq.clone()], &[], &strict_anno).is_err());

        let fallback_anno = AnnoConfig {
            gpu: true,
            gpu_strict: false,
            ..AnnoConfig::default()
        };
        assert!(anno_sequences_rs_checked(&[seq.clone()], &[], &fallback_anno).is_ok());

        let strict_scan = ScanConfig {
            ksizes: vec![9, 5],
            max_period: 100,
            min_smoothness: 10,
            seq_win_size: 10_000,
            seq_ovlp_size: 1_000,
            scoring: ScoringParams::scan_default(),
            min_score: 20,
            min_copy: 1.5,
            secondary: 1.0,
            skip_cigar: false,
            threads: 2,
            collect_stats: false,
            gpu: true,
            gpu_strict: true,
        };
        assert!(scan_sequences_rs_checked(&[seq], &strict_scan).is_err());
    }

    #[test]
    fn test_extend_xdrop_gpu_matches_cpu_bit_for_bit() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
            ("VAMPIRE_GPU_VRAM_LIMIT_MB", Some("512")),
        ]);
        let backend = match try_get_backend(true) {
            Ok(b) => b,
            Err(_) => return,
        };

        use crate::dp::{
            adaptive_band_width, extend_border_xdrop, extend_border_xdrop_rev, ScoringParams,
        };
        let params = ScoringParams::scan_default();

        // Include small, anchor_end == 0, multi-chunk (> 40 KB) forward & reverse, unbanded & banded motifs.
        let m5 = encode_seq_bytes(b"ATCGG");
        let m21 = encode_seq_bytes(b"ATCGGCATCGATTGACCAGTA");
        let m320 = {
            let mut rng = Rng(777);
            let bases = [0i8, 1, 2, 3];
            (0..320).map(|_| bases[(rng.next_u32() % 4) as usize]).collect::<Vec<i8>>()
        };
        let m520 = {
            let mut rng = Rng(999);
            let bases = [0i8, 1, 2, 3];
            (0..520).map(|_| bases[(rng.next_u32() % 4) as usize]).collect::<Vec<i8>>()
        };
        let motifs: Vec<&[i8]> = vec![&m5, &m21, &m320, &m520];

        let mut s_long_fwd = make_locus_with_flanks(&m21, 2200, 0.04, 11);
        s_long_fwd.extend(vec![1i8; 2000]); // force X-drop termination > 45 KB
        let mut s_long_rev = vec![2i8; 2000];
        s_long_rev.extend(make_locus_with_flanks(&m320, 140, 0.05, 22));
        let s_band_520 = make_locus_with_flanks(&m520, 18, 0.06, 33);
        let s_short_5 = make_locus_with_flanks(&m5, 30, 0.12, 44);
        let contigs: Vec<&[i8]> = vec![&s_long_fwd, &s_long_rev, &s_band_520, &s_short_5];

        let tasks = vec![
            ExtendGpuTask {
                seq_idx: 0,
                slice_start: 100,
                slice_len: s_long_fwd.len() - 100,
                anchor_end: 42,
                motif_idx: 1,
                band_half_width: adaptive_band_width(m21.len()).unwrap_or(0),
                reverse_seq: false,
                x_drop: 200,
                max_stagnant: 160,
            },
            ExtendGpuTask {
                seq_idx: 1,
                slice_start: 0,
                slice_len: s_long_rev.len() - 50,
                anchor_end: 120,
                motif_idx: 2,
                band_half_width: adaptive_band_width(m320.len()).unwrap_or(0),
                reverse_seq: true,
                x_drop: 320,
                max_stagnant: 320,
            },
            ExtendGpuTask {
                seq_idx: 2,
                slice_start: 20,
                slice_len: s_band_520.len() - 20,
                anchor_end: 0,
                motif_idx: 3,
                band_half_width: adaptive_band_width(m520.len()).unwrap_or(0),
                reverse_seq: false,
                x_drop: 400,
                max_stagnant: 520,
            },
            ExtendGpuTask {
                seq_idx: 3,
                slice_start: 0,
                slice_len: s_short_5.len(),
                anchor_end: 10,
                motif_idx: 0,
                band_half_width: adaptive_band_width(m5.len()).unwrap_or(0),
                reverse_seq: true,
                x_drop: 100,
                max_stagnant: 80,
            },
        ];

        let gpu = backend
            .extend_border_xdrop_batch(&contigs, &motifs, &tasks, &params)
            .expect("GPU extend batch failed");
        for (i, t) in tasks.iter().enumerate() {
            let bw = if t.band_half_width > 0 {
                Some(t.band_half_width)
            } else {
                None
            };
            let cpu = if t.reverse_seq {
                extend_border_xdrop_rev(
                    contigs[t.seq_idx],
                    t.slice_start + t.slice_len,
                    motifs[t.motif_idx],
                    t.anchor_end,
                    &params,
                    t.x_drop,
                    t.max_stagnant,
                    bw,
                )
            } else {
                extend_border_xdrop(
                    &contigs[t.seq_idx][t.slice_start..t.slice_start + t.slice_len],
                    motifs[t.motif_idx],
                    t.anchor_end,
                    &params,
                    t.x_drop,
                    t.max_stagnant,
                    bw,
                )
            };
            assert_eq!(gpu[i], cpu, "extend parity mismatch at task {i}");
        }
    }

    #[test]
    fn test_refine_motif_gpu_matches_cpu_bit_for_bit() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
            ("VAMPIRE_GPU_VRAM_LIMIT_MB", Some("512")),
        ]);
        let backend = match try_get_backend(true) {
            Ok(b) => b,
            Err(_) => return,
        };

        let relaxed = ScoringParams::relaxed_refine();
        let strict = ScoringParams::scan_default();
        let m17 = encode_seq_bytes(b"ATCGGCATCGATTGACC");
        let mut noisy17 = m17.clone();
        noisy17[3] = 2; // mutate 1 base so consensus fixes it
        let m171 = {
            let mut rng = Rng(314);
            let bases = [0i8, 1, 2, 3];
            (0..171).map(|_| bases[(rng.next_u32() % 4) as usize]).collect::<Vec<i8>>()
        };
        let mut noisy171 = m171.clone();
        noisy171[5] = (noisy171[5] + 1) % 4;
        noisy171.push(0); // insertion to prune back to 171
        let m460 = {
            let mut rng = Rng(271);
            let bases = [0i8, 1, 2, 3];
            (0..460).map(|_| bases[(rng.next_u32() % 4) as usize]).collect::<Vec<i8>>()
        };
        let mut noisy460 = m460.clone();
        noisy460[100] = (noisy460[100] + 2) % 4;
        // Periodic 2x17 seed to exercise `fold_periodicity`
        let mut doubled17 = m17.clone();
        doubled17.extend_from_slice(&m17);

        let s1 = make_locus_with_flanks(&m17, 320, 0.05, 51);
        let s2 = make_locus_with_flanks(&m171, 35, 0.06, 52);
        let s3 = make_locus_with_flanks(&m460, 14, 0.05, 53);
        let contigs: Vec<&[i8]> = vec![&s1, &s2, &s3];

        let tasks = vec![
            RefineGpuTask {
                seq_idx: 0,
                start: 100,
                len: s1.len() - 150,
                init_motif: noisy17.clone(),
                iters: 2,
                fold_periodicity: true,
                is_relaxed: false,
            },
            RefineGpuTask {
                seq_idx: 0,
                start: 100,
                len: 2000,
                init_motif: doubled17,
                iters: 2,
                fold_periodicity: true,
                is_relaxed: false,
            },
            RefineGpuTask {
                seq_idx: 1,
                start: 50,
                len: s2.len() - 100,
                init_motif: noisy171,
                iters: 2,
                fold_periodicity: false,
                is_relaxed: false,
            },
            RefineGpuTask {
                seq_idx: 2,
                start: 0,
                len: s3.len(),
                init_motif: noisy460,
                iters: 1,
                fold_periodicity: true,
                is_relaxed: false,
            },
        ];

        for (label, params) in [("relaxed", &relaxed), ("strict", &strict)] {
            let gpu = backend
                .refine_motif_cyclic_batch(&contigs, &tasks, params)
                .expect("GPU refine batch failed");
            for (i, t) in tasks.iter().enumerate() {
                let cpu = refine_motif_cyclic_opts(
                    &contigs[t.seq_idx][t.start..t.start + t.len],
                    &t.init_motif,
                    params,
                    t.iters,
                    t.fold_periodicity,
                );
                assert_eq!(gpu[i], cpu, "refine ({label}) parity mismatch at task {i}");
            }
        }
    }

    #[test]
    fn test_checkpoint_align_gpu_matches_cpu_bit_for_bit() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
            ("VAMPIRE_GPU_VRAM_LIMIT_MB", Some("512")),
        ]);
        let backend = match try_get_backend(true) {
            Ok(b) => b,
            Err(_) => return,
        };

        use crate::dp::adaptive_band_width;
        let params = ScoringParams::scan_default();
        let m7 = encode_seq_bytes(b"ACGTAGC");
        let m48 = {
            let mut rng = Rng(888);
            let bases = [0i8, 1, 2, 3];
            (0..48).map(|_| bases[(rng.next_u32() % 4) as usize]).collect::<Vec<i8>>()
        };
        let m340 = {
            let mut rng = Rng(12345);
            let bases = [0i8, 1, 2, 3];
            (0..340).map(|_| bases[(rng.next_u32() % 4) as usize]).collect::<Vec<i8>>()
        };
        let motifs: Vec<&[i8]> = vec![&m7, &m48, &m340];

        let s_small = make_locus_with_flanks(&m7, 80, 0.08, 61);
        let s_med = make_locus_with_flanks(&m48, 250, 0.07, 62);
        let s_big = make_locus_with_flanks(&m340, 180, 0.06, 63); // > 61 KB => >115 checkpoint blocks!
        let contigs: Vec<&[i8]> = vec![&s_small, &s_med, &s_big];

        let tasks = vec![
            CheckpointGpuTask {
                seq_idx: 0,
                start: 10,
                len: s_small.len() - 20,
                motif_idx: 0,
                band_half_width: adaptive_band_width(m7.len()).unwrap_or(0),
            },
            CheckpointGpuTask {
                seq_idx: 1,
                start: 0,
                len: s_med.len(),
                motif_idx: 1,
                band_half_width: adaptive_band_width(m48.len()).unwrap_or(0),
            },
            CheckpointGpuTask {
                seq_idx: 2,
                start: 200,
                len: s_big.len() - 400,
                motif_idx: 2,
                band_half_width: adaptive_band_width(m340.len()).unwrap_or(0),
            },
        ];

        let gpu = backend
            .checkpoint_align_batch(&contigs, &motifs, &tasks, &params)
            .expect("GPU checkpoint align batch failed");
        for (i, t) in tasks.iter().enumerate() {
            let bw = if t.band_half_width > 0 {
                Some(t.band_half_width)
            } else {
                None
            };
            let cpu = cyclic_dp_align_checkpointed_banded(
                &contigs[t.seq_idx][t.start..t.start + t.len],
                motifs[t.motif_idx],
                &params,
                512,
                bw,
            );
            assert_eq!(gpu[i], cpu, "checkpoint align parity mismatch at task {i}");
        }
    }

    #[test]
    fn test_extend_xdrop_gpu_cpu_handoff_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
            ("VAMPIRE_GPU_VRAM_LIMIT_MB", Some("512")),
        ]);
        let backend = match try_get_backend(true) {
            Ok(b) => b,
            Err(_) => return,
        };

        use crate::dp::adaptive_band_width;
        let params = ScoringParams::scan_default();
        let m21 = encode_seq_bytes(b"ATCGGCATCGATTGACCAGTA");
        let m320 = {
            let mut rng = Rng(77701);
            let bases = [0i8, 1, 2, 3];
            (0..320).map(|_| bases[(rng.next_u32() % 4) as usize]).collect::<Vec<i8>>()
        };
        let motifs: Vec<&[i8]> = vec![&m21, &m320];

        let mut s_long_fwd = make_locus_with_flanks(&m21, 2400, 0.04, 101);
        s_long_fwd.extend(vec![1i8; 2000]); // > 45 KB so Wave 0 stops at 32 KB and CPU finishes Wave 1+
        let mut s_long_rev = vec![2i8; 2000];
        s_long_rev.extend(make_locus_with_flanks(&m320, 150, 0.05, 102));
        let contigs: Vec<&[i8]> = vec![&s_long_fwd, &s_long_rev];

        let tasks = vec![
            ExtendGpuTask {
                seq_idx: 0,
                slice_start: 100,
                slice_len: s_long_fwd.len() - 100,
                anchor_end: 42,
                motif_idx: 0,
                band_half_width: adaptive_band_width(m21.len()).unwrap_or(0),
                reverse_seq: false,
                x_drop: 200,
                max_stagnant: 160,
            },
            ExtendGpuTask {
                seq_idx: 1,
                slice_start: 0,
                slice_len: s_long_rev.len() - 50,
                anchor_end: 120,
                motif_idx: 1,
                band_half_width: adaptive_band_width(m320.len()).unwrap_or(0),
                reverse_seq: true,
                x_drop: 320,
                max_stagnant: 320,
            },
        ];

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("rayon pool");
        let gpu = backend
            .extend_border_xdrop_batch_with_pool(&contigs, &motifs, &tasks, &params, Some(&pool))
            .expect("GPU+CPU handoff extend batch failed");
        for (i, t) in tasks.iter().enumerate() {
            let bw = if t.band_half_width > 0 {
                Some(t.band_half_width)
            } else {
                None
            };
            let cpu = if t.reverse_seq {
                extend_border_xdrop_rev(
                    contigs[t.seq_idx],
                    t.slice_start + t.slice_len,
                    motifs[t.motif_idx],
                    t.anchor_end,
                    &params,
                    t.x_drop,
                    t.max_stagnant,
                    bw,
                )
            } else {
                extend_border_xdrop(
                    &contigs[t.seq_idx][t.slice_start..t.slice_start + t.slice_len],
                    motifs[t.motif_idx],
                    t.anchor_end,
                    &params,
                    t.x_drop,
                    t.max_stagnant,
                    bw,
                )
            };
            assert_eq!(gpu[i], cpu, "handoff extend parity mismatch at task {i}");
        }
    }

    #[test]
    fn test_extend_xdrop_prefix_gpu_resume_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
            ("VAMPIRE_GPU_VRAM_LIMIT_MB", Some("512")),
        ]);
        let backend = match try_get_backend(true) {
            Ok(b) => b,
            Err(_) => return,
        };

        use crate::dp::{adaptive_band_width, extend_border_xdrop_prefix, ExtendPrefixOutcome};
        let params = ScoringParams::scan_default();
        let m21 = encode_seq_bytes(b"ATCGGCATCGATTGACCAGTA");
        let m320 = {
            let mut rng = Rng(88801);
            let bases = [0i8, 1, 2, 3];
            (0..320)
                .map(|_| bases[(rng.next_u32() % 4) as usize])
                .collect::<Vec<i8>>()
        };
        let m320_rev: Vec<i8> = m320.iter().copied().rev().collect();
        let motifs: Vec<&[i8]> = vec![&m21, &m320_rev];

        // Forward > 131 kb triggers Wave 0 GPU (131k) -> Wave 1 CPU handoff; reverse exercises rev+banded.
        let mut s_fwd_giant = make_locus_with_flanks(&m21, 6800, 0.04, 201);
        s_fwd_giant.extend(vec![1i8; 2500]);
        let mut s_rev_long = vec![2i8; 2500];
        s_rev_long.extend(make_locus_with_flanks(&m320, 140, 0.05, 202));
        let s_fwd_unbanded = make_locus_with_flanks(&m21, 450, 0.04, 203);
        let contigs: Vec<&[i8]> = vec![&s_fwd_giant, &s_rev_long, &s_fwd_unbanded];

        let raw_specs: [(usize, usize, usize, usize, usize, usize, bool, i32, usize); 3] = [
            (
                0,
                100,
                s_fwd_giant.len() - 100,
                42,
                0,
                adaptive_band_width(m21.len()).unwrap_or(0),
                false,
                200,
                160,
            ),
            (
                1,
                0,
                s_rev_long.len() - 56,
                120,
                1,
                adaptive_band_width(m320_rev.len()).unwrap_or(0),
                true,
                320,
                320,
            ),
            (2, 50, s_fwd_unbanded.len() - 50, 42, 0, 0, false, 200, 160),
        ];

        let mut tasks = Vec::new();
        for &(seq_idx, slice_start, slice_len, anchor_end, motif_idx, bw_val, reverse_seq, x_drop, max_stagnant) in
            &raw_specs
        {
            let bw = (bw_val > 0).then_some(bw_val);
            let sl = &contigs[seq_idx][slice_start..slice_start + slice_len];
            let state = match extend_border_xdrop_prefix(
                sl,
                reverse_seq,
                motifs[motif_idx],
                anchor_end,
                &params,
                x_drop,
                max_stagnant,
                bw,
                1500,
            ) {
                ExtendPrefixOutcome::Suspended(st) => st,
                ExtendPrefixOutcome::Done(_) => panic!("expected suspended state for test task"),
            };
            tasks.push(ExtendResumeGpuTask {
                seq_idx,
                slice_start,
                slice_len,
                anchor_end,
                motif_idx,
                band_half_width: bw_val,
                reverse_seq,
                x_drop,
                max_stagnant,
                state,
            });
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("rayon pool");
        let gpu = backend
            .extend_border_xdrop_resume_batch_with_pool(&contigs, &motifs, &tasks, &params, Some(&pool))
            .expect("GPU prefix-resume batch failed");
        for (i, &(seq_idx, slice_start, slice_len, anchor_end, motif_idx, bw_val, reverse_seq, x_drop, max_stagnant)) in
            raw_specs.iter().enumerate()
        {
            let bw = (bw_val > 0).then_some(bw_val);
            let cpu = if reverse_seq {
                extend_border_xdrop_rev(
                    contigs[seq_idx],
                    slice_start + slice_len,
                    motifs[motif_idx],
                    anchor_end,
                    &params,
                    x_drop,
                    max_stagnant,
                    bw,
                )
            } else {
                extend_border_xdrop(
                    &contigs[seq_idx][slice_start..slice_start + slice_len],
                    motifs[motif_idx],
                    anchor_end,
                    &params,
                    x_drop,
                    max_stagnant,
                    bw,
                )
            };
            assert_eq!(gpu[i], cpu, "prefix+GPU resume mismatch at task {i}");
        }
    }

    #[test]
    fn test_checkpoint_align_giant_hybrid_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[("VAMPIRE_CUDA_LIB", None)]);
        let Ok(backend) = try_get_backend(false) else {
            return;
        };

        let params = ScoringParams::scan_default();
        let mut cases = Vec::new();
        for (m_len, bw_override, seed_off) in [(171usize, None, 101u64), (476, None, 202), (476, Some(0), 303)] {
            let motif = make_motif_enc(m_len, seed_off);
            let mut seq = make_locus_with_flanks(&motif, 150_000 / m_len + 2, 0.09, seed_off + 1);
            seq.truncate(150_000);
            // Inject homopolymers crossing 512-row block boundaries
            for blk_b in [512 * 10usize, 512 * 50, 512 * 120] {
                if blk_b + 12 < seq.len() {
                    for p in (blk_b - 10)..(blk_b + 10) {
                        seq[p] = 2; // GGG...
                    }
                }
            }
            let bw = match bw_override {
                Some(0) => None,
                _ => adaptive_band_width(m_len),
            };
            cases.push((seq, motif, bw, m_len));
        }

        for (ci, (seq, motif, bw, m_len)) in cases.iter().enumerate() {
            let cpu = crate::dp::cyclic_dp_align_checkpointed_banded(seq, motif, &params, 512, *bw);
            let gpu = backend
                .checkpoint_align_giant_hybrid(seq, motif, &params, *bw)
                .expect("giant hybrid align failed");
            assert_eq!(gpu.score, cpu.score, "case {ci} (m={m_len}, bw={bw:?}) score");
            assert_eq!(gpu.start_j, cpu.start_j, "case {ci} start_j");
            assert_eq!(gpu.ops, cpu.ops, "case {ci} ops");
            assert_eq!(gpu.cigar, cpu.cigar, "case {ci} cigar");
        }
    }

    #[test]
    fn test_extend_xdrop_wave0_then_resume_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[("VAMPIRE_CUDA_LIB", None)]);
        let Ok(backend) = try_get_backend(false) else {
            return;
        };

        let params = ScoringParams::scan_default();
        let m21 = make_motif_enc(21, 51);
        let m320 = make_motif_enc(320, 52);
        let m320_rev: Vec<i8> = m320.iter().copied().rev().collect();
        let motifs = [m21.as_slice(), m320.as_slice(), m320_rev.as_slice()];

        let s_fwd_short = make_locus_with_flanks(&m21, 120, 0.08, 61);
        let s_fwd_long = make_locus_with_flanks(&m320, 140, 0.06, 62);
        let s_rev_long = make_locus_with_flanks(&m320, 140, 0.06, 63);
        let contigs = [s_fwd_short.as_slice(), s_fwd_long.as_slice(), s_rev_long.as_slice()];

        let w0_tasks = vec![
            ExtendGpuTask {
                seq_idx: 0,
                slice_start: 56,
                slice_len: s_fwd_short.len() - 56,
                anchor_end: 42,
                motif_idx: 0,
                band_half_width: adaptive_band_width(m21.len()).unwrap_or(0),
                reverse_seq: false,
                x_drop: 200,
                max_stagnant: 160,
            },
            ExtendGpuTask {
                seq_idx: 1,
                slice_start: 56,
                slice_len: s_fwd_long.len() - 56,
                anchor_end: 120,
                motif_idx: 1,
                band_half_width: adaptive_band_width(m320.len()).unwrap_or(0),
                reverse_seq: false,
                x_drop: 320,
                max_stagnant: 320,
            },
            ExtendGpuTask {
                seq_idx: 2,
                slice_start: 0,
                slice_len: s_rev_long.len() - 56,
                anchor_end: 120,
                motif_idx: 2,
                band_half_width: 0, // unbanded
                reverse_seq: true,
                x_drop: 320,
                max_stagnant: 320,
            },
        ];

        let w0_out = backend
            .extend_border_xdrop_wave0_batch(&contigs, &motifs, &w0_tasks, &params)
            .expect("wave0 batch failed");
        assert!(matches!(w0_out[0], ExtendPrefixOutcome::Done(_)), "short probe should finish in wave0");
        assert!(matches!(w0_out[1], ExtendPrefixOutcome::Suspended(_)), "long fwd should suspend");
        assert!(matches!(w0_out[2], ExtendPrefixOutcome::Suspended(_)), "long rev should suspend");

        let mut res_tasks = Vec::new();
        let mut res_idx = Vec::new();
        for (i, o) in w0_out.iter().enumerate() {
            if let ExtendPrefixOutcome::Suspended(st) = o {
                let t = &w0_tasks[i];
                res_tasks.push(ExtendResumeGpuTask {
                    seq_idx: t.seq_idx,
                    slice_start: t.slice_start,
                    slice_len: t.slice_len,
                    anchor_end: t.anchor_end,
                    motif_idx: t.motif_idx,
                    band_half_width: t.band_half_width,
                    reverse_seq: t.reverse_seq,
                    x_drop: t.x_drop,
                    max_stagnant: t.max_stagnant,
                    state: st.clone(),
                });
                res_idx.push(i);
            }
        }
        let resumed = backend
            .extend_border_xdrop_resume_batch_with_pool(&contigs, &motifs, &res_tasks, &params, None)
            .expect("resume batch failed");
        let mut final_gpu = vec![None; w0_tasks.len()];
        for (i, o) in w0_out.into_iter().enumerate() {
            if let ExtendPrefixOutcome::Done(r) = o {
                final_gpu[i] = Some(r);
            }
        }
        for (k, r) in res_idx.into_iter().zip(resumed.into_iter()) {
            final_gpu[k] = Some(r);
        }

        for (i, t) in w0_tasks.iter().enumerate() {
            let bw = (t.band_half_width > 0).then_some(t.band_half_width);
            let cpu = if t.reverse_seq {
                extend_border_xdrop_rev(
                    contigs[t.seq_idx],
                    t.slice_start + t.slice_len,
                    motifs[t.motif_idx],
                    t.anchor_end,
                    &params,
                    t.x_drop,
                    t.max_stagnant,
                    bw,
                )
            } else {
                extend_border_xdrop(
                    &contigs[t.seq_idx][t.slice_start..t.slice_start + t.slice_len],
                    motifs[t.motif_idx],
                    t.anchor_end,
                    &params,
                    t.x_drop,
                    t.max_stagnant,
                    bw,
                )
            };
            assert_eq!(final_gpu[i].unwrap(), cpu, "wave0+resume mismatch at task {i}");
        }
    }

    #[test]
    fn test_phase0_seed_screen_gpu_matches_cpu_bit_for_bit() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let backend = match try_get_backend(true) {
            Ok(b) => b,
            Err(_) => return,
        };
        let strict = ScoringParams::scan_default();
        let relaxed = ScoringParams::relaxed_refine();

        let make_task = |seq_idx: usize, win_len: usize, core_rel: usize, core_len: usize, p: usize, fold: bool| {
            let max_off = core_len - p;
            let candidates = [
                max_off / 2,
                0,
                max_off / 4,
                (max_off * 3) / 4,
                max_off,
                1.min(max_off),
            ];
            let mut offs = [0usize; 6];
            let mut n_seeds = 0usize;
            for &c in &candidates {
                if !offs[..n_seeds].contains(&c) {
                    offs[n_seeds] = c;
                    n_seeds += 1;
                }
            }
            Phase0GpuTask {
                seq_idx,
                win_start: 0,
                win_len,
                core_rel_start: core_rel,
                core_len,
                period: p,
                seed_bw: adaptive_band_width(p).unwrap_or(0),
                n_seeds,
                fold,
                seed_offsets: offs,
            }
        };

        let cpu_ref = |win: &[i8], t: &Phase0GpuTask| -> Phase0GpuResult {
            let p = t.period;
            let core = &win[t.core_rel_start..t.core_rel_start + t.core_len];
            let seed_bw = (t.seed_bw > 0).then_some(t.seed_bw);
            let lazy_thresh = 0.8 * (strict.match_score as f64);
            let self_strict = strict.match_score * (p as i32);
            let self_rel = relaxed.match_score * (p as i32);
            let mut best_off = t.seed_offsets[0];
            let mut best_ss = f64::NEG_INFINITY;
            let mut best_rs = f64::NEG_INFINITY;
            let mut best_strict_raw = None;
            for si in 0..t.n_seeds {
                let off = t.seed_offsets[si];
                let loc_s = off.saturating_sub(p);
                let loc_e = (off + 2 * p).min(t.core_len);
                let tail_len = loc_e.saturating_sub(loc_s).saturating_sub(p);
                let mut strict_raw_opt = None;
                let (ss, rs) = if tail_len > 0 {
                    let cand = &core[off..off + p];
                    let loc_slice = &core[loc_s..loc_e];
                    let raw_s = cyclic_dp_forward_2row(loc_slice, cand, &strict, seed_bw).score;
                    strict_raw_opt = Some(raw_s);
                    let ss_val = (raw_s - self_strict) as f64 / (tail_len as f64);
                    let rs_val = if ss_val < lazy_thresh {
                        let raw_r = cyclic_dp_forward_2row(loc_slice, cand, &relaxed, seed_bw).score;
                        (raw_r - self_rel) as f64 / (tail_len as f64)
                    } else {
                        ss_val
                    };
                    (ss_val, rs_val)
                } else {
                    (0.0, 0.0)
                };
                if ss > best_ss + 1e-9 || ((ss - best_ss).abs() <= 1e-9 && rs > best_rs) {
                    best_ss = ss;
                    best_rs = rs;
                    best_off = off;
                    best_strict_raw = strict_raw_opt;
                }
            }
            if best_ss < 0.0 && best_rs < 0.55 {
                return Phase0GpuResult {
                    status: 0,
                    best_off,
                    s_short_seed: 0,
                    seed_cand_len: p,
                };
            }
            let seed_pos = t.core_rel_start + best_off;
            let raw_ls = seed_pos.saturating_sub(2 * p);
            let raw_le = (seed_pos + 3 * p).min(t.win_len);
            let (ls, le) = if raw_le > raw_ls && raw_le - raw_ls >= p {
                (raw_ls, raw_le)
            } else {
                (t.core_rel_start, t.core_rel_start + t.core_len)
            };
            let raw_ss = seed_pos.saturating_sub(p);
            let raw_se = (seed_pos + 2 * p).min(t.win_len);
            let (ss_s, ss_e) = if raw_se > raw_ss && raw_se - raw_ss >= p {
                (raw_ss, raw_se)
            } else {
                (ls, le)
            };
            let best_cand = &core[best_off..best_off + p];
            let cand_len = if t.fold {
                let (per, pl) = crate::seq::is_periodic_seq(best_cand);
                if per && pl > 0 { pl } else { p }
            } else {
                p
            };
            let sw_s = t.core_rel_start + best_off.saturating_sub(p);
            let sw_e = t.core_rel_start + (best_off + 2 * p).min(t.core_len);
            let s_short_seed = if let (true, Some(raw)) =
                (cand_len == p && ss_s == sw_s && ss_e == sw_e, best_strict_raw)
            {
                raw
            } else {
                cyclic_dp_forward_2row(
                    &win[ss_s..ss_e],
                    &best_cand[..cand_len],
                    &strict,
                    adaptive_band_width(cand_len),
                )
                .score
            };
            let short_len = ss_e - ss_s;
            let fast_path_ok = if cand_len == p {
                let stail = short_len.saturating_sub(p);
                stail >= (p / 2).max(1)
                    && ((s_short_seed - self_strict) as f64)
                        >= 0.85 * (strict.match_score as f64) * (stail as f64)
            } else {
                let max_s = (strict.match_score as f64) * (short_len as f64);
                max_s > 0.0 && (s_short_seed as f64) >= 0.85 * max_s
            };
            Phase0GpuResult {
                status: if fast_path_ok { 2 } else { 1 },
                best_off,
                s_short_seed,
                seed_cand_len: cand_len,
            }
        };

        let mut rng = Rng(0x2026_1206_u64);
        let mut seqs: Vec<Vec<i8>> = Vec::new();
        let mut tasks: Vec<Phase0GpuTask> = Vec::new();

        // 1. Noise across multiple periods -> Fail (status 0)
        for &p in &[32usize, 48, 64, 65, 96, 171, 342, 680, 1024] {
            let core_len = (12 * p).max(1200).min(12 * p + 200);
            let win_len = core_len + 4 * p;
            let seq: Vec<i8> = (0..win_len).map(|i| if i % 97 == 0 { -1 } else { (rng.next_u32() % 4) as i8 }).collect();
            let sidx = seqs.len();
            seqs.push(seq);
            tasks.push(make_task(sidx, win_len, 2 * p, core_len, p, true));
        }

        // 2. Diverged TR (~15% sub + indels + homopolymer) -> NeedsRefine (status 1)
        for &p in &[48usize, 65, 171, 342, 680] {
            let m = make_motif_enc(p, 100 + p as u64);
            let mut tr = Vec::new();
            while tr.len() < 16 * p {
                for (j, &b) in m.iter().enumerate() {
                    if j == 12 {
                        for _ in 0..8 { tr.push(b); }
                    }
                    let r = rng.f64();
                    if r < 0.14 {
                        tr.push(((b as u32 + 1 + (rng.next_u32() % 3)) % 4) as i8);
                    } else if r < 0.16 {
                        tr.push(-1);
                    } else if r >= 0.18 {
                        tr.push(b);
                    }
                }
            }
            let win_len = tr.len().min(16 * p);
            tr.truncate(win_len);
            let sidx = seqs.len();
            seqs.push(tr);
            tasks.push(make_task(sidx, win_len, 2 * p, 12 * p, p, false));
        }

        // 3. Clean TR -> FastPathExtend (status 2)
        for &p in &[32usize, 64, 96, 171, 512] {
            let m = make_motif_enc(p, 900 + p as u64);
            let mut tr = Vec::with_capacity(14 * p);
            for _ in 0..14 {
                tr.extend_from_slice(&m);
            }
            let win_len = tr.len();
            let sidx = seqs.len();
            seqs.push(tr);
            tasks.push(make_task(sidx, win_len, 2 * p, 10 * p, p, false));
        }

        // 4. Periodic folding (`fold = true` vs `fold = false` on exact 2x harmonic)
        for &sub_p in &[53usize, 85] {
            let m = make_motif_enc(sub_p, 700 + sub_p as u64);
            let p = 2 * sub_p;
            let mut tr = Vec::with_capacity(14 * p);
            for _ in 0..28 {
                tr.extend_from_slice(&m);
            }
            let win_len = tr.len();
            let sidx = seqs.len();
            seqs.push(tr);
            tasks.push(make_task(sidx, win_len, 2 * p, 10 * p, p, true));
            tasks.push(make_task(sidx, win_len, 2 * p, 10 * p, p, false));
        }

        // 5. Edge case: tail_len == 0 (core_len == p) -> must score 0.0 -> Fail
        {
            let m = make_motif_enc(64, 555);
            let sidx = seqs.len();
            seqs.push(m);
            tasks.push(make_task(sidx, 64, 0, 64, 64, false));
        }

        let seq_refs: Vec<&[i8]> = seqs.iter().map(|s| s.as_slice()).collect();
        let gpu = backend
            .phase0_seed_screen_batch(&seq_refs, &tasks, &strict, &relaxed)
            .expect("phase0 batch failed");
        for (i, t) in tasks.iter().enumerate() {
            let expected = cpu_ref(seq_refs[t.seq_idx], t);
            assert_eq!(
                gpu[i], expected,
                "phase0 mismatch at task {i} (p={}, fold={}): gpu={:?}, cpu={:?}",
                t.period, t.fold, gpu[i], expected
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_gpu_vs_cpu_kernels() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
            ("VAMPIRE_GPU_VRAM_LIMIT_MB", None),
        ]);
        let Ok(backend) = try_get_backend(false) else {
            eprintln!("skipping GPU concurrent parity test: CUDA unavailable");
            return;
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .expect("rayon pool");

        let params = ScoringParams::scan_default();
        let relaxed = ScoringParams::relaxed_refine();

        let make_tr_plus_flank = |motif: &[i8], tr_bp: usize, tot_bp: usize, seed: u64| -> Vec<i8> {
            let mut rng = Rng(seed);
            let mut out = Vec::with_capacity(tot_bp);
            while out.len() < tr_bp {
                for &b in motif {
                    if out.len() >= tr_bp {
                        break;
                    }
                    let r = rng.f64();
                    if r < 0.03 {
                        out.push(((b as u32 + 1 + (rng.next_u32() % 3)) % 4) as i8);
                    } else if r < 0.04 {
                        out.push((rng.next_u32() % 4) as i8);
                        if out.len() < tr_bp {
                            out.push(b);
                        }
                    } else if r >= 0.05 {
                        out.push(b);
                    }
                }
            }
            while out.len() < tot_bp {
                out.push((rng.next_u32() % 4) as i8);
            }
            out.truncate(tot_bp);
            out
        };

        // Warmup CUDA backend
        let wm = make_motif_enc(32, 1);
        let ws = make_tr_plus_flank(&wm, 256, 256, 2);
        let _ = backend
            .forward_2row_batch(
                &[ws.as_slice()],
                &[wm.as_slice()],
                &[ForwardGpuTask {
                    seq_idx: 0,
                    start: 0,
                    len: 256,
                    motif_idx: 0,
                    band_half_width: 0,
                    reverse_seq: false,
                    is_relaxed: false,
                }],
                &params,
            )
            .unwrap();

        println!("\n=== GPU ({}) vs CPU16 Kernel Roofline Benchmark ===", backend.info.name);
        println!(
            "{:<30} {:>6} {:>7} {:>5} | {:>10} {:>10} {:>9}",
            "Kernel Case", "N", "n_bp", "m", "CPU16(ms)", "GPU(ms)", "Speedup"
        );
        println!("{}", "-".repeat(90));

        // Helper for forward_2row
        let run_fwd = |label: &str, count: usize, len: usize, m: usize| {
            let n_pool = 32usize;
            let motifs_own: Vec<Vec<i8>> =
                (0..n_pool).map(|i| make_motif_enc(m, 100 + i as u64)).collect();
            let seqs_own: Vec<Vec<i8>> = (0..n_pool)
                .map(|i| make_tr_plus_flank(&motifs_own[i], len, len, 200 + i as u64))
                .collect();
            let seq_refs: Vec<&[i8]> = seqs_own.iter().map(|s| s.as_slice()).collect();
            let motif_refs: Vec<&[i8]> = motifs_own.iter().map(|s| s.as_slice()).collect();
            let bw = adaptive_band_width(m).unwrap_or(0);
            let tasks: Vec<ForwardGpuTask> = (0..count)
                .map(|i| ForwardGpuTask {
                    seq_idx: i % n_pool,
                    start: 0,
                    len,
                    motif_idx: i % n_pool,
                    band_half_width: bw,
                    reverse_seq: false,
                    is_relaxed: false,
                })
                .collect();

            let t0 = std::time::Instant::now();
            let cpu: Vec<ForwardScore> = pool.install(|| {
                tasks
                    .par_iter()
                    .map(|t| {
                        cyclic_dp_forward_2row(
                            &seq_refs[t.seq_idx][t.start..t.start + t.len],
                            motif_refs[t.motif_idx],
                            &params,
                            (t.band_half_width > 0).then_some(t.band_half_width),
                        )
                    })
                    .collect()
            });
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = std::time::Instant::now();
            let gpu = backend
                .forward_2row_batch(&seq_refs, &motif_refs, &tasks, &params)
                .unwrap();
            let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
            for i in 0..4.min(count) {
                assert_eq!(gpu[i], cpu[i], "{label} mismatch at {i}");
            }
            println!(
                "{:<30} {:>6} {:>7} {:>5} | {:>10.2} {:>10.2} {:>8.2}x",
                label,
                count,
                len,
                m,
                cpu_ms,
                gpu_ms,
                cpu_ms / gpu_ms
            );
        };

        // Helper for refine_motif
        let run_ref = |label: &str, count: usize, len: usize, m: usize, iters: usize| {
            let n_pool = 32usize;
            let motifs_own: Vec<Vec<i8>> =
                (0..n_pool).map(|i| make_motif_enc(m, 300 + i as u64)).collect();
            let seqs_own: Vec<Vec<i8>> = (0..n_pool)
                .map(|i| make_tr_plus_flank(&motifs_own[i], len, len, 400 + i as u64))
                .collect();
            let seq_refs: Vec<&[i8]> = seqs_own.iter().map(|s| s.as_slice()).collect();
            let tasks: Vec<RefineGpuTask> = (0..count)
                .map(|i| {
                    let mut seed_m = motifs_own[i % n_pool].clone();
                    seed_m[0] = (seed_m[0] + 1) % 4;
                    RefineGpuTask {
                        seq_idx: i % n_pool,
                        start: 0,
                        len,
                        init_motif: seed_m,
                        iters,
                        fold_periodicity: false,
                        is_relaxed: false,
                    }
                })
                .collect();

            let t0 = std::time::Instant::now();
            let cpu: Vec<Vec<i8>> = pool.install(|| {
                tasks
                    .par_iter()
                    .map(|t| {
                        refine_motif_cyclic_opts(
                            &seq_refs[t.seq_idx][t.start..t.start + t.len],
                            &t.init_motif,
                            &relaxed,
                            t.iters,
                            t.fold_periodicity,
                        )
                    })
                    .collect()
            });
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = std::time::Instant::now();
            let gpu = backend
                .refine_motif_cyclic_batch(&seq_refs, &tasks, &relaxed)
                .unwrap();
            let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
            for i in 0..4.min(count) {
                assert_eq!(gpu[i], cpu[i], "{label} mismatch at {i}");
            }
            println!(
                "{:<30} {:>6} {:>7} {:>5} | {:>10.2} {:>10.2} {:>8.2}x",
                label,
                count,
                len,
                m,
                cpu_ms,
                gpu_ms,
                cpu_ms / gpu_ms
            );
        };

        // Helper for extend_xdrop
        let run_ext = |label: &str, count: usize, tr_bp: usize, tot_bp: usize, m: usize| {
            let n_pool = 32usize;
            let motifs_own: Vec<Vec<i8>> =
                (0..n_pool).map(|i| make_motif_enc(m, 500 + i as u64)).collect();
            let seqs_own: Vec<Vec<i8>> = (0..n_pool)
                .map(|i| make_tr_plus_flank(&motifs_own[i], tr_bp, tot_bp, 600 + i as u64))
                .collect();
            let seq_refs: Vec<&[i8]> = seqs_own.iter().map(|s| s.as_slice()).collect();
            let motif_refs: Vec<&[i8]> = motifs_own.iter().map(|s| s.as_slice()).collect();
            let bw = adaptive_band_width(m).unwrap_or(0);
            let tasks: Vec<ExtendGpuTask> = (0..count)
                .map(|i| ExtendGpuTask {
                    seq_idx: i % n_pool,
                    slice_start: 0,
                    slice_len: tot_bp,
                    anchor_end: m.min(tr_bp),
                    motif_idx: i % n_pool,
                    band_half_width: bw,
                    reverse_seq: false,
                    x_drop: 300,
                    max_stagnant: 500,
                })
                .collect();

            let t0 = std::time::Instant::now();
            let cpu: Vec<ExtendResult> = pool.install(|| {
                tasks
                    .par_iter()
                    .map(|t| {
                        extend_border_xdrop(
                            &seq_refs[t.seq_idx][t.slice_start..t.slice_start + t.slice_len],
                            motif_refs[t.motif_idx],
                            t.anchor_end,
                            &params,
                            t.x_drop,
                            t.max_stagnant,
                            (t.band_half_width > 0).then_some(t.band_half_width),
                        )
                    })
                    .collect()
            });
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = std::time::Instant::now();
            let gpu = backend
                .extend_border_xdrop_batch(&seq_refs, &motif_refs, &tasks, &params)
                .unwrap();
            let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
            for i in 0..4.min(count) {
                assert_eq!(gpu[i], cpu[i], "{label} mismatch at {i}");
            }
            println!(
                "{:<30} {:>6} {:>7} {:>5} | {:>10.2} {:>10.2} {:>8.2}x",
                label,
                count,
                tot_bp,
                m,
                cpu_ms,
                gpu_ms,
                cpu_ms / gpu_ms
            );
        };

        // Helper for checkpoint_align
        let run_ckpt = |label: &str, count: usize, len: usize, m: usize| {
            let n_pool = 32usize;
            let motifs_own: Vec<Vec<i8>> =
                (0..n_pool).map(|i| make_motif_enc(m, 700 + i as u64)).collect();
            let seqs_own: Vec<Vec<i8>> = (0..n_pool)
                .map(|i| make_tr_plus_flank(&motifs_own[i], len, len, 800 + i as u64))
                .collect();
            let seq_refs: Vec<&[i8]> = seqs_own.iter().map(|s| s.as_slice()).collect();
            let motif_refs: Vec<&[i8]> = motifs_own.iter().map(|s| s.as_slice()).collect();
            let bw = adaptive_band_width(m).unwrap_or(0);
            let tasks: Vec<CheckpointGpuTask> = (0..count)
                .map(|i| CheckpointGpuTask {
                    seq_idx: i % n_pool,
                    start: 0,
                    len,
                    motif_idx: i % n_pool,
                    band_half_width: bw,
                })
                .collect();

            let t0 = std::time::Instant::now();
            let cpu: Vec<AlignmentResult> = pool.install(|| {
                tasks
                    .par_iter()
                    .map(|t| {
                        cyclic_dp_align_checkpointed_banded(
                            &seq_refs[t.seq_idx][t.start..t.start + t.len],
                            motif_refs[t.motif_idx],
                            &params,
                            512,
                            (t.band_half_width > 0).then_some(t.band_half_width),
                        )
                    })
                    .collect()
            });
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = std::time::Instant::now();
            let gpu = backend
                .checkpoint_align_batch_with_pool(&seq_refs, &motif_refs, &tasks, &params, Some(&pool))
                .unwrap();
            let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
            for i in 0..4.min(count) {
                assert_eq!(gpu[i], cpu[i], "{label} mismatch at {i}");
            }
            println!(
                "{:<30} {:>6} {:>7} {:>5} | {:>10.2} {:>10.2} {:>8.2}x",
                label,
                count,
                len,
                m,
                cpu_ms,
                gpu_ms,
                cpu_ms / gpu_ms
            );
        };

        run_fwd("1. forward_2row (chr1)", 4096, 200, 40);
        run_fwd("2. forward_2row (sat)", 2048, 1000, 350);
        run_ref("3. refine_motif (chr1)", 1024, 600, 50, 2);
        run_ref("4. refine_motif (sat)", 512, 4000, 350, 2);
        run_ext("5. extend_xdrop (chr1)", 1024, 500, 4000, 50);
        run_ext("6. extend_xdrop (sat350)", 512, 70000, 80000, 350);
        run_ext("7. extend_xdrop (sat700)", 512, 70000, 80000, 700);
        run_ckpt("8. checkpoint (chr1)", 1024, 1000, 50);
        run_ckpt("9. checkpoint (sat350)", 256, 80000, 350);
        run_ckpt("10. checkpoint (sat700)", 256, 80000, 700);
    }

    #[test]
    fn test_eval_harmonic_windows_gpu_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
        ]);
        let Ok(backend) = try_get_backend(false) else {
            eprintln!("skipping test_eval_harmonic_windows_gpu_parity: CUDA unavailable");
            return;
        };

        // Build >100k sparse (pos, dist) hits spanning fast-path uniform TRs,
        // slow-path harmonic-folded repeats (c=1..4), random noise, and edge cases.
        let mut rng = Rng(0x5A17_BEEF_1234_5678);
        let mut hits: Vec<HitPosDist> = Vec::with_capacity(110_000);
        let mut pos: u32 = 10;
        let max_d = 4000usize;
        let max_period = 1000usize;
        for i in 0..110_000usize {
            let mode = (i / 25) % 6;
            let dist = match mode {
                0 => 171,
                1 => 171 + ((rng.next_u32() % 5) as i32) - 2,
                2 => {
                    let h = 1 + (rng.next_u32() % 4) as i32;
                    let base = 85 * h;
                    (base + ((rng.next_u32() % 7) as i32) - 3).clamp(1, max_d as i32)
                }
                3 => {
                    let h = 1 + (rng.next_u32() % 3) as i32;
                    let d = 5 * h + ((rng.next_u32() % 3) as i32) - 1;
                    d.max(1)
                }
                4 => 1 + (rng.next_u32() % 4000) as i32,
                _ => {
                    if i % 7 == 0 {
                        (rng.next_u32() % 3) as i32 + 1
                    } else {
                        ((340 * (1 + (i % 4) as i32)) + ((rng.next_u32() % 11) as i32) - 5)
                            .clamp(1, max_d as i32)
                    }
                }
            };
            hits.push(HitPosDist { pos, dist });
            let step = if i % 41 == 0 {
                12 + (rng.next_u32() % 40)
            } else {
                1 + (rng.next_u32() % 4)
            };
            pos += step;
        }

        let mut packed_buf = Vec::new();
        for &(hw, min_inliers, alpha, k_label, space_size) in &[
            (5usize, 4usize, 0.1_f64, 5usize, 1024.0_f64),
            (6usize, 5usize, 0.1_f64, 3usize, 64.0_f64),
            (5usize, 4usize, 0.05_f64, 9usize, 4.0_f64 * 3.0_f64.powi(8)),
        ] {
            let cpu_rgns = crate::seed::call_harmonic_regions_from_hits(
                &hits,
                k_label,
                space_size,
                max_d,
                max_period,
                hw,
                min_inliers,
                alpha,
                60,
            );
            backend
                .eval_harmonic_windows_batch(
                    &hits,
                    hw,
                    min_inliers,
                    max_period,
                    60,
                    max_d,
                    alpha,
                    &mut packed_buf,
                )
                .expect("GPU harmonic eval failed");

            let gpu_rgns = crate::seed::chain_harmonic_from_packed(
                &hits,
                &packed_buf,
                k_label,
                space_size,
                max_d,
                hw,
            );
            assert_eq!(
                gpu_rgns, cpu_rgns,
                "GPU harmonic region mismatch for hw={hw}, alpha={alpha}"
            );
        }
    }

    #[test]
    fn test_scan_window_batch_gpu_matches_single_window() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
        ]);
        let Ok(backend) = try_get_backend(false) else {
            eprintln!("skipping test_scan_window_batch_gpu_matches_single_window: CUDA unavailable");
            return;
        };

        let mut windows_own: Vec<Vec<i8>> = Vec::with_capacity(24);
        let mut rng = Rng(0xB47C_CAFE_1234_9999);
        for wi in 0..24usize {
            let m = match wi % 6 {
                0 => 4,
                1 => 20,
                2 => 171,
                3 => 340,
                4 => 600,
                _ => 12,
            };
            let motif = make_motif_enc(m, 900 + wi as u64);
            let mut w = make_locus_with_flanks(&motif, (6000 / m).clamp(4, 300), 0.08, 1900 + wi as u64);
            for _ in 0..200 {
                w.push((rng.next_u32() % 4) as i8);
            }
            if wi % 5 == 0 {
                w.splice(10..10, vec![0i8; 25]);
            }
            windows_own.push(w);
        }
        let slices: Vec<&[i8]> = windows_own.iter().map(|w| w.as_slice()).collect();
        let ksizes = [17usize, 13, 9, 5, 3];
        let batch_out = crate::seed::scan_window_batch_with_stats_gpu(
            &slices,
            &ksizes,
            1000,
            60,
            true,
            Some(backend.as_ref()),
            true,
        )
        .expect("GPU batched Stage 1 scan failed");
        assert_eq!(batch_out.len(), slices.len());
        for (wi, (&w, (got_r, got_h))) in slices.iter().zip(batch_out.iter()).enumerate() {
            let (exp_r, exp_h) =
                crate::seed::scan_window_candidates_with_stats(w, &ksizes, 1000, 60, true);
            assert_eq!(got_r, &exp_r, "RawRegion mismatch on window {wi}");
            assert_eq!(got_h, &exp_h, "Histogram mismatch on window {wi}");
        }
    }

    #[test]
    fn test_quad_lane_concurrent_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[
            ("VAMPIRE_CUDA_LIB", None),
            ("VAMPIRE_CUDA_FORCE_PTX", None),
        ]);
        let Ok(backend) = try_get_backend(false) else {
            eprintln!("skipping test_quad_lane_concurrent_parity: CUDA unavailable");
            return;
        };
        let strict = ScoringParams::scan_default();
        let relaxed = ScoringParams::relaxed_refine();

        // Build diverse sequences for Lane 0 (Phase0 + P3Short), Lane 1 (Refine + ExtWave0),
        // Lane 2 (ExtResume), & Lane 3 (Checkpoint P3Long).
        let mut seqs: Vec<Vec<i8>> = Vec::new();
        let mut motifs: Vec<Vec<i8>> = Vec::new();
        let mut p0_tasks: Vec<Phase0GpuTask> = Vec::new();
        let mut ref_tasks: Vec<StagedRefineGpuTask> = Vec::new();
        let mut w0_tasks: Vec<ExtendGpuTask> = Vec::new();
        let mut ck_tasks: Vec<CheckpointGpuTask> = Vec::new();

        for (bi, &m_len) in [24usize, 64, 171, 340].iter().enumerate() {
            let mut m = make_motif_enc(m_len, 700 + bi as u64);
            let mi = motifs.len();
            motifs.push(m.clone());

            // Long TR + random flank for ExtWave0 / ExtResume (> 6144 bp so Wave0 suspends) + Checkpoint.
            let mut long_seq =
                make_locus_with_flanks(&m, (9000 / m_len).max(20), 0.08, 1700 + bi as u64);
            let mut rng = Rng(8800 + bi as u64);
            for _ in 0..800 {
                long_seq.push((rng.next_u32() % 4) as i8);
            }
            let sidx = seqs.len();
            let slen = long_seq.len();
            seqs.push(long_seq);

            // Corrupt motif slightly for StagedRefineGpuTask
            m[m_len / 2] = (m[m_len / 2] + 1) % 4;
            ref_tasks.push(StagedRefineGpuTask {
                seq_idx: sidx,
                start: 56,
                len: (slen - 112).min(4500),
                init_motif: m,
                iters: 3,
                fold_periodicity: true,
                is_relaxed: bi % 2 == 1,
                strict_followup: bi % 2 == 1,
            });
            let win_len = (12 * m_len).min(slen - 56);
            p0_tasks.push(Phase0GpuTask {
                seq_idx: sidx,
                win_start: 56,
                win_len,
                core_rel_start: m_len.min(win_len),
                core_len: m_len.min(win_len),
                period: m_len,
                seed_bw: (m_len / 10).max(2),
                n_seeds: 2,
                fold: bi % 2 == 0,
                seed_offsets: [0, m_len / 2, 0, 0, 0, 0],
            });
            w0_tasks.push(ExtendGpuTask {
                seq_idx: sidx,
                slice_start: 56,
                slice_len: slen - 56,
                anchor_end: (2 * m_len).min(120),
                motif_idx: mi,
                band_half_width: adaptive_band_width(m_len).unwrap_or(0),
                reverse_seq: false,
                x_drop: 320,
                max_stagnant: 320,
            });
            ck_tasks.push(CheckpointGpuTask {
                seq_idx: sidx,
                start: 56,
                len: (slen - 112).min(7000),
                motif_idx: mi,
                band_half_width: adaptive_band_width(m_len).unwrap_or(0),
            });
        }

        let seq_refs: Vec<&[i8]> = seqs.iter().map(|s| s.as_slice()).collect();
        let motif_refs: Vec<&[i8]> = motifs.iter().map(|m| m.as_slice()).collect();

        // Pre-seed suspended Wave0 items so Lane 2 can execute ExtLong resume concurrently.
        let exp_p0 = backend
            .phase0_seed_screen_batch(&seq_refs, &p0_tasks, &strict, &relaxed)
            .expect("baseline phase0 failed");
        let exp_ref = backend
            .refine_motif_cyclic_batch_staged(&seq_refs, &ref_tasks, &strict, &relaxed)
            .expect("baseline refine failed");
        let exp_w0 = backend
            .extend_border_xdrop_wave0_batch(&seq_refs, &motif_refs, &w0_tasks, &strict)
            .expect("baseline wave0 failed");
        let exp_ck = backend
            .checkpoint_align_batch_raw(&seq_refs, &motif_refs, &ck_tasks, &strict)
            .expect("baseline checkpoint failed");

        let mut res_tasks: Vec<ExtendResumeGpuTask> = Vec::new();
        for (t, o) in w0_tasks.iter().zip(exp_w0.iter()) {
            if let ExtendPrefixOutcome::Suspended(st) = o {
                res_tasks.push(ExtendResumeGpuTask {
                    seq_idx: t.seq_idx,
                    slice_start: t.slice_start,
                    slice_len: t.slice_len,
                    anchor_end: t.anchor_end,
                    motif_idx: t.motif_idx,
                    band_half_width: t.band_half_width,
                    reverse_seq: t.reverse_seq,
                    x_drop: t.x_drop,
                    max_stagnant: t.max_stagnant,
                    state: st.clone(),
                });
            }
        }
        assert!(
            !res_tasks.is_empty(),
            "expected at least one suspended wave0 task for ExtLong resume"
        );
        let exp_res = backend
            .extend_border_xdrop_resume_step_batch(&seq_refs, &motif_refs, &res_tasks, &strict)
            .expect("baseline resume_step failed");

        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            let b_ref = backend.as_ref();
            let bar = &barrier;
            let seq_r = &seq_refs;
            let mot_r = &motif_refs;
            let p0_t = &p0_tasks;
            let ref_t = &ref_tasks;
            let w0_t = &w0_tasks;
            let ck_t = &ck_tasks;
            let res_t = &res_tasks;
            let exp_p0_r = &exp_p0;
            let exp_ref_r = &exp_ref;
            let exp_w0_r = &exp_w0;
            let exp_ck_r = &exp_ck;
            let exp_res_r = &exp_res;

            // Lane 0: Phase0 + P3Short
            s.spawn(move || {
                bar.wait();
                for round in 0..3 {
                    let got_p0 = b_ref
                        .phase0_seed_screen_batch(seq_r, p0_t, &strict, &relaxed)
                        .expect("concurrent lane0 phase0 failed");
                    assert_eq!(&got_p0, exp_p0_r, "lane0 phase0 mismatch on round {round}");

                    let got_ck0 = b_ref
                        .checkpoint_align_batch_raw_on_lane(seq_r, mot_r, ck_t, &strict, 0)
                        .expect("concurrent lane0 checkpoint failed");
                    assert_eq!(got_ck0.len(), exp_ck_r.len());
                    for (i, (g, e)) in got_ck0.iter().zip(exp_ck_r.iter()).enumerate() {
                        assert_eq!(g.score, e.score, "lane0 ckpt score mismatch t={i} r={round}");
                        assert_eq!(g.start_j, e.start_j, "lane0 ckpt start_j mismatch t={i} r={round}");
                        assert_eq!(
                            g.ops_written, e.ops_written,
                            "lane0 ckpt ops_written mismatch t={i} r={round}"
                        );
                        assert_eq!(
                            g.packed_ops, e.packed_ops,
                            "lane0 ckpt ops mismatch t={i} r={round}"
                        );
                    }
                }
            });

            // Lane 1: Phase1 (Refine) + ExtShort (Wave0)
            s.spawn(move || {
                bar.wait();
                for round in 0..3 {
                    let got_ref = b_ref
                        .refine_motif_cyclic_batch_staged(seq_r, ref_t, &strict, &relaxed)
                        .expect("concurrent lane1 refine failed");
                    assert_eq!(got_ref.len(), exp_ref_r.len());
                    for (i, (g, e)) in got_ref.iter().zip(exp_ref_r.iter()).enumerate() {
                        assert_eq!(
                            g.stage1_motif, e.stage1_motif,
                            "lane1 ref s1 mismatch t={i} r={round}"
                        );
                        assert_eq!(
                            g.stage2_motif, e.stage2_motif,
                            "lane1 ref s2 mismatch t={i} r={round}"
                        );
                    }

                    let got_w0 = b_ref
                        .extend_border_xdrop_wave0_batch(seq_r, mot_r, w0_t, &strict)
                        .expect("concurrent lane1 wave0 failed");
                    assert_eq!(got_w0.len(), exp_w0_r.len());
                    for (i, (g, e)) in got_w0.iter().zip(exp_w0_r.iter()).enumerate() {
                        assert_eq!(
                            std::mem::discriminant(g),
                            std::mem::discriminant(e),
                            "lane1 wave0 discriminant mismatch t={i} r={round}"
                        );
                    }
                }
            });

            // Lane 2: ExtLong (Resume)
            s.spawn(move || {
                bar.wait();
                for round in 0..3 {
                    let got_res = b_ref
                        .extend_border_xdrop_resume_step_batch(seq_r, mot_r, res_t, &strict)
                        .expect("concurrent lane2 resume_step failed");
                    assert_eq!(got_res.len(), exp_res_r.len());
                    for (i, (g, e)) in got_res.iter().zip(exp_res_r.iter()).enumerate() {
                        assert_eq!(
                            std::mem::discriminant(g),
                            std::mem::discriminant(e),
                            "lane2 resume_step discriminant mismatch t={i} r={round}"
                        );
                        if let (ExtendPrefixOutcome::Done(gr), ExtendPrefixOutcome::Done(er)) =
                            (g, e)
                        {
                            assert_eq!(gr, er, "lane2 resume Done mismatch t={i} r={round}");
                        }
                    }
                }
            });

            // Lane 3: P3Long (Checkpoint)
            s.spawn(move || {
                bar.wait();
                for round in 0..3 {
                    let got_ck = b_ref
                        .checkpoint_align_batch_raw_on_lane(seq_r, mot_r, ck_t, &strict, 3)
                        .expect("concurrent lane3 checkpoint failed");
                    assert_eq!(got_ck.len(), exp_ck_r.len());
                    for (i, (g, e)) in got_ck.iter().zip(exp_ck_r.iter()).enumerate() {
                        assert_eq!(g.score, e.score, "lane3 ckpt score mismatch t={i} r={round}");
                        assert_eq!(g.start_j, e.start_j, "lane3 ckpt start_j mismatch t={i} r={round}");
                        assert_eq!(
                            g.ops_written, e.ops_written,
                            "lane3 ckpt ops_written mismatch t={i} r={round}"
                        );
                        assert_eq!(
                            g.packed_ops, e.packed_ops,
                            "lane3 ckpt ops mismatch t={i} r={round}"
                        );
                    }
                }
            });
        });
    }

    #[test]
    fn test_cuda_dynamic_band_unlock_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::set(&[("VAMPIRE_CUDA_LIB", None)]);
        let Ok(backend) = try_get_backend(false) else {
            return;
        };

        let params = ScoringParams::scan_default();
        let motif = make_motif_enc(340, 7711);
        let motif_rev: Vec<i8> = motif.iter().copied().rev().collect();
        let bw = adaptive_band_width(motif.len());
        let bw_u = bw.unwrap_or(0);

        // Build >14kb repeat containing a 45bp deletion (> bw=37) at copy 6 and a second one past 10kb
        // so both single-shot and wave0 + compact_smem resume_step unlock paths are exercised.
        let mut seq = Vec::with_capacity(16_000);
        for c in 0..42 {
            if c == 5 || c == 32 {
                seq.extend_from_slice(&motif[45..]);
            } else {
                seq.extend_from_slice(&motif);
            }
        }
        let mut seq_giant = Vec::with_capacity(140_000);
        while seq_giant.len() < 140_000 {
            seq_giant.extend_from_slice(&seq);
        }
        seq_giant.truncate(140_000);

        // 1. extend_border_xdrop_batch (fwd & rev) parity
        let contigs = [seq.as_slice()];
        let motifs = [motif.as_slice(), motif_rev.as_slice()];
        let ext_tasks = vec![
            ExtendGpuTask {
                seq_idx: 0,
                slice_start: 0,
                slice_len: seq.len(),
                anchor_end: 120,
                motif_idx: 0,
                band_half_width: bw_u,
                reverse_seq: false,
                x_drop: 540,
                max_stagnant: 1020,
            },
            ExtendGpuTask {
                seq_idx: 0,
                slice_start: 0,
                slice_len: seq.len(),
                anchor_end: 120,
                motif_idx: 1,
                band_half_width: bw_u,
                reverse_seq: true,
                x_drop: 540,
                max_stagnant: 1020,
            },
        ];
        let gpu_ext = backend
            .extend_border_xdrop_batch(&contigs, &motifs, &ext_tasks, &params)
            .expect("extend batch failed");
        let cpu_fwd = extend_border_xdrop(&seq, &motif, 120, &params, 540, 1020, bw);
        let cpu_rev = extend_border_xdrop_rev(&seq, seq.len(), &motif_rev, 120, &params, 540, 1020, bw);
        assert_eq!(gpu_ext[0], cpu_fwd, "fwd dynamic band unlock extend parity failed");
        assert_eq!(gpu_ext[1], cpu_rev, "rev dynamic band unlock extend parity failed");

        // 2. wave0 + resume_step (exercising compact_smem mid-wave unlock at c == 32)
        let mut w0_out = backend
            .extend_border_xdrop_wave0_batch(&contigs, &motifs, &ext_tasks, &params)
            .expect("wave0 failed");
        for (i, o) in w0_out.drain(..).enumerate() {
            let t = &ext_tasks[i];
            let mut cur_out = o;
            let got = loop {
                match cur_out {
                    ExtendPrefixOutcome::Done(r) => break r,
                    ExtendPrefixOutcome::Suspended(st) => {
                        let rtask = ExtendResumeGpuTask {
                            seq_idx: t.seq_idx,
                            slice_start: t.slice_start,
                            slice_len: t.slice_len,
                            anchor_end: t.anchor_end,
                            motif_idx: t.motif_idx,
                            band_half_width: t.band_half_width,
                            reverse_seq: t.reverse_seq,
                            x_drop: t.x_drop,
                            max_stagnant: t.max_stagnant,
                            state: st,
                        };
                        let mut step = backend
                            .extend_border_xdrop_resume_step_batch(&contigs, &motifs, &[rtask], &params)
                            .expect("resume_step failed");
                        cur_out = step.remove(0);
                    }
                }
            };
            let exp = if t.reverse_seq { cpu_rev } else { cpu_fwd };
            assert_eq!(got, exp, "wave0+resume_step unlock parity failed at task {i}");
        }

        // 3. checkpoint_align_batch parity
        let cpu_ck = crate::dp::cyclic_dp_align_checkpointed_banded(&seq, &motif, &params, 512, bw);
        let ck_task = CheckpointGpuTask {
            seq_idx: 0,
            start: 0,
            len: seq.len(),
            motif_idx: 0,
            band_half_width: bw_u,
        };
        let gpu_ck = backend
            .checkpoint_align_batch(&contigs, &[motif.as_slice()], &[ck_task], &params)
            .expect("checkpoint_align_batch failed");
        assert_eq!(gpu_ck[0].score, cpu_ck.score, "ckpt score unlock mismatch");
        assert_eq!(gpu_ck[0].start_j, cpu_ck.start_j, "ckpt start_j unlock mismatch");
        assert_eq!(gpu_ck[0].ops, cpu_ck.ops, "ckpt ops unlock mismatch");

        // 4. checkpoint_align_giant_hybrid parity with mid-array unbanded block(s)
        let cpu_giant =
            crate::dp::cyclic_dp_align_checkpointed_banded(&seq_giant, &motif, &params, 512, bw);
        let gpu_giant = backend
            .checkpoint_align_giant_hybrid(&seq_giant, &motif, &params, bw)
            .expect("checkpoint_align_giant_hybrid failed");
        assert_eq!(gpu_giant.score, cpu_giant.score, "giant score unlock mismatch");
        assert_eq!(gpu_giant.start_j, cpu_giant.start_j, "giant start_j unlock mismatch");
        assert_eq!(gpu_giant.ops, cpu_giant.ops, "giant ops unlock mismatch");
    }
}
