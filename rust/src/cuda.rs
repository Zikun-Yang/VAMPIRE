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

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::dp::{ForwardScore, ScoringParams, NEG_INF};

const KERNEL_SOURCE: &str = include_str!("kernels/cyclic_dp.cu");
const EMBEDDED_PTX_75: &str = include_str!("kernels/cyclic_dp_compute75.ptx");

pub const MAX_GPU_MOTIF_LEN: usize = 1024;
pub const MAX_GPU_EDIT_LEN: usize = 1024;

// CUDA Driver API types & constants (64-bit LP64 Linux ABI, evergreen CUDA 9+)
type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;
type CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
const CU_STREAM_NON_BLOCKING: c_uint = 0x01;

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
    _pad: u32,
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
pub struct EditDistCandidateGpu {
    pub pair_idx: u32,
    pub a_off: u32,
    pub la: u32,
    pub b_off: u32,
    pub lb: u32,
    pub shift_r: u32,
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
        let new_cap = req.next_power_of_two().max(req);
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
        let new_cap = req.next_power_of_two().max(req);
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
}

impl CudaScratchPool {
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
    }
}

pub struct CudaBackend {
    api: DriverApi,
    dev: CUdevice,
    ctx: CUcontext,
    module: CUmodule,
    kernels: Kernels,
    streams: [CUstream; 2],
    lock: Mutex<CudaScratchPool>,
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
            if let Ok(mut pool) = self.lock.lock() {
                pool.release_all(&self.api);
            }
            for st in self.streams {
                if !st.is_null() {
                    (self.api.cu_stream_destroy)(st);
                }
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
        api.check(
            unsafe { (api.cu_mem_get_info)(&mut free_bytes, &mut total_bytes) },
            "cuMemGetInfo",
        )?;

        let (module, compiler_mode, cache_path) =
            Self::load_or_compile_module(&api, driver_version, cc_maj, cc_min)?;

        let get_fn = |name: &str| -> Result<CUfunction, String> {
            let cname = CString::new(name).unwrap();
            let mut func: CUfunction = ptr::null_mut();
            api.check(
                unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) },
                &format!("cuModuleGetFunction({name})"),
            )?;
            if let Some(set_attr) = api.cu_func_set_attribute {
                unsafe {
                    // Best-effort opt-in to >48KB dynamic smem when supported (Volta+)
                    let _ = set_attr(
                        func,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        65536,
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

        let mut streams: [CUstream; 2] = [ptr::null_mut(), ptr::null_mut()];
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

        drop(_guard);

        let info = CudaDeviceInfo {
            name: dev_name,
            driver_version,
            compute_major: cc_maj,
            compute_minor: cc_min,
            sm_count,
            total_vram_mb: (total_bytes as u64) / (1024 * 1024),
            free_vram_mb: (free_bytes as u64) / (1024 * 1024),
            compiler_mode,
            cache_path,
        };

        Ok(Self {
            api,
            dev,
            ctx,
            module,
            kernels,
            streams,
            lock: Mutex::new(CudaScratchPool::default()),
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
    fn bucket_of_m(m: usize) -> usize {
        if m <= 64 {
            0
        } else if m <= 192 {
            1
        } else if m <= 448 {
            2
        } else {
            3
        }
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

        let mut pool_guard = self.lock.lock().map_err(|_| "CUDA backend mutex poisoned")?;
        let pool = &mut *pool_guard;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;

        let mut free_vram: usize = 0;
        let mut total_vram: usize = 0;
        self.api.check(
            unsafe { (self.api.cu_mem_get_info)(&mut free_vram, &mut total_vram) },
            "cuMemGetInfo",
        )?;
        // Reserve up to min(free_vram / 3, 2 GiB) per double-buffered slot.
        let slot_budget = (free_vram / 3).clamp(64 * 1024 * 1024, 2 * 1024 * 1024 * 1024usize);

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
                        self.streams[0],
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
                        self.streams[0],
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
                        self.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(tasks)",
            )?;
            self.api
                .check(unsafe { (self.api.cu_stream_synchronize)(self.streams[0]) }, "sync(s0)")?;

            let params_gpu = ScoringParamsGpu::from(params);
            for (bi, &(start, len, max_m)) in bucket_ranges.iter().enumerate() {
                if len == 0 || max_m == 0 {
                    continue;
                }
                let stream = self.streams[bi & 1];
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
            for st in self.streams {
                self.api
                    .check(unsafe { (self.api.cu_stream_synchronize)(st) }, "sync(pass1)")?;
            }
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_dtoh_async)(
                        pool.h_final_b.ptr as *mut c_void,
                        pool.d_final_b.ptr,
                        num_tasks * std::mem::size_of::<i32>(),
                        self.streams[0],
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
                        self.streams[1],
                    )
                },
                "cuMemcpyDtoHAsync(n_exits)",
            )?;
            for st in self.streams {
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
                .check(unsafe { (self.api.cu_stream_synchronize)(self.streams[0]) }, "sync(direct_up)")?;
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
        struct StreamDrain<'a>(&'a DriverApi, [CUstream; 2]);
        impl Drop for StreamDrain<'_> {
            fn drop(&mut self) {
                for st in self.1 {
                    unsafe {
                        (self.0.cu_stream_synchronize)(st);
                    }
                }
            }
        }
        let _drain = StreamDrain(&self.api, self.streams);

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
                unsafe { (self.api.cu_stream_synchronize)(self.streams[slot_idx]) },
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

            let stream = self.streams[slot_idx];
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
    /// `contigs`: slice of base contigs (`&[i8]`); `motifs`: slice of encoded motifs (`motif.len() <= 1024`).
    pub fn forward_2row_batch(
        &self,
        contigs: &[&[i8]],
        motifs: &[&[i8]],
        tasks: &[ForwardGpuTask],
        params: &ScoringParams,
    ) -> Result<Vec<ForwardScore>, String> {
        let num_tasks = tasks.len();
        if num_tasks == 0 {
            return Ok(Vec::new());
        }

        let _lock = self.lock.lock().map_err(|_| "CUDA backend mutex poisoned")?;
        let _ctx = CtxGuard::enter(&self.api, self.ctx)?;

        let mut contig_offs = Vec::with_capacity(contigs.len());
        let mut total_seq_bytes = 0usize;
        for c in contigs {
            contig_offs.push(total_seq_bytes as u64);
            total_seq_bytes += c.len();
        }
        let mut h_seqs: PinnedBuf<i8> = PinnedBuf::alloc(&self.api, total_seq_bytes)?;
        {
            let dst = h_seqs.as_mut_slice();
            for (ci, c) in contigs.iter().enumerate() {
                let off = contig_offs[ci] as usize;
                dst[off..off + c.len()].copy_from_slice(c);
            }
        }

        let mut motif_offs = Vec::with_capacity(motifs.len());
        let mut total_motif_bytes = 0usize;
        for m in motifs {
            motif_offs.push(total_motif_bytes as u32);
            total_motif_bytes += m.len();
        }
        let mut h_motifs: PinnedBuf<i8> = PinnedBuf::alloc(&self.api, total_motif_bytes)?;
        {
            let dst = h_motifs.as_mut_slice();
            for (mi, m) in motifs.iter().enumerate() {
                let off = motif_offs[mi] as usize;
                dst[off..off + m.len()].copy_from_slice(m);
            }
        }

        // Bucket by `m` for maximum occupancy
        let mut buckets: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (ti, t) in tasks.iter().enumerate() {
            let ml = motifs[t.motif_idx].len();
            buckets[Self::bucket_of_m(ml)].push(ti);
        }
        let mut reordered = Vec::with_capacity(num_tasks);
        let mut bucket_ranges = [(0usize, 0usize, 0usize); 4];
        for (bi, b) in buckets.iter().enumerate() {
            let st = reordered.len();
            let mut max_m = 0usize;
            for &ti in b {
                reordered.push(ti);
                max_m = max_m.max(motifs[tasks[ti].motif_idx].len());
            }
            bucket_ranges[bi] = (st, b.len(), max_m);
        }

        let mut h_tasks: PinnedBuf<ForwardTaskDesc> = PinnedBuf::alloc(&self.api, num_tasks)?;
        {
            let ts = h_tasks.as_mut_slice();
            for (ridx, &orig) in reordered.iter().enumerate() {
                let t = &tasks[orig];
                ts[ridx] = ForwardTaskDesc {
                    seq_off: contig_offs[t.seq_idx] + (t.start as u64),
                    seq_len: t.len as u32,
                    motif_off: motif_offs[t.motif_idx],
                    motif_len: motifs[t.motif_idx].len() as u32,
                    band_half_width: t.band_half_width as u32,
                    reverse_seq: u32::from(t.reverse_seq),
                    _pad: 0,
                };
            }
        }

        let d_seqs = DeviceBuf::alloc(&self.api, total_seq_bytes)?;
        let d_motifs = DeviceBuf::alloc(&self.api, total_motif_bytes)?;
        let d_tasks =
            DeviceBuf::alloc(&self.api, num_tasks * std::mem::size_of::<ForwardTaskDesc>())?;
        let d_res = DeviceBuf::alloc(
            &self.api,
            num_tasks * std::mem::size_of::<ForwardResultGpu>(),
        )?;

        if total_seq_bytes > 0 {
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        d_seqs.ptr,
                        h_seqs.ptr as *const c_void,
                        total_seq_bytes,
                        self.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(fwd_seqs)",
            )?;
        }
        if total_motif_bytes > 0 {
            self.api.check(
                unsafe {
                    (self.api.cu_memcpy_htod_async)(
                        d_motifs.ptr,
                        h_motifs.ptr as *const c_void,
                        total_motif_bytes,
                        self.streams[0],
                    )
                },
                "cuMemcpyHtoDAsync(fwd_motifs)",
            )?;
        }
        self.api.check(
            unsafe {
                (self.api.cu_memcpy_htod_async)(
                    d_tasks.ptr,
                    h_tasks.ptr as *const c_void,
                    num_tasks * std::mem::size_of::<ForwardTaskDesc>(),
                    self.streams[0],
                )
            },
            "cuMemcpyHtoDAsync(fwd_tasks)",
        )?;
        self.api
            .check(unsafe { (self.api.cu_stream_synchronize)(self.streams[0]) }, "sync(fwd_up)")?;

        let params_gpu = ScoringParamsGpu::from(params);
        for (bi, &(start, len, max_m)) in bucket_ranges.iter().enumerate() {
            if len == 0 || max_m == 0 {
                continue;
            }
            let stream = self.streams[bi & 1];
            let (warps_per_blk, smem_stride_ints) = Self::choose_warp_launch(max_m);
            let grid_x = (len as u32).div_ceil(warps_per_blk);
            let block_x = warps_per_blk * 32;
            let smem_bytes = warps_per_blk * smem_stride_ints * 4;

            let mut arg_seqs = d_seqs.ptr;
            let mut arg_motifs = d_motifs.ptr;
            let mut arg_tasks =
                d_tasks.ptr + (start * std::mem::size_of::<ForwardTaskDesc>()) as u64;
            let mut arg_n = len as u32;
            let mut arg_wpb = warps_per_blk;
            let mut arg_stride = smem_stride_ints;
            let mut arg_params = params_gpu;
            let mut arg_res = d_res.ptr + (start * std::mem::size_of::<ForwardResultGpu>()) as u64;

            let mut args: [*mut c_void; 8] = [
                &mut arg_seqs as *mut _ as *mut c_void,
                &mut arg_motifs as *mut _ as *mut c_void,
                &mut arg_tasks as *mut _ as *mut c_void,
                &mut arg_n as *mut _ as *mut c_void,
                &mut arg_wpb as *mut _ as *mut c_void,
                &mut arg_stride as *mut _ as *mut c_void,
                &mut arg_params as *mut _ as *mut c_void,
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
                        stream,
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel(forward_2row)",
            )?;
        }

        for st in self.streams {
            self.api
                .check(unsafe { (self.api.cu_stream_synchronize)(st) }, "sync(fwd_kern)")?;
        }
        let h_res: PinnedBuf<ForwardResultGpu> = PinnedBuf::alloc(&self.api, num_tasks)?;
        self.api.check(
            unsafe {
                (self.api.cu_memcpy_dtoh_async)(
                    h_res.ptr as *mut c_void,
                    d_res.ptr,
                    num_tasks * std::mem::size_of::<ForwardResultGpu>(),
                    self.streams[0],
                )
            },
            "cuMemcpyDtoHAsync(fwd_res)",
        )?;
        self.api
            .check(unsafe { (self.api.cu_stream_synchronize)(self.streams[0]) }, "sync(fwd_d2h)")?;

        let mut out = vec![
            ForwardScore {
                score: 0,
                end_j: 0,
                end_state: 0,
            };
            num_tasks
        ];
        let rs = h_res.as_slice();
        for (ridx, &orig) in reordered.iter().enumerate() {
            let r = rs[ridx];
            out[orig] = ForwardScore {
                score: r.score,
                end_j: r.end_j as usize,
                end_state: r.end_state as u8,
            };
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

        let _lock = self.lock.lock().map_err(|_| "CUDA backend mutex poisoned")?;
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

        let st = self.streams[0];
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
}

fn env_key() -> String {
    format!(
        "{}|{}|{}|{}|{}",
        std::env::var("VAMPIRE_CUDA_LIB").unwrap_or_default(),
        std::env::var("VAMPIRE_NVRTC_LIB").unwrap_or_default(),
        std::env::var("VAMPIRE_CUDA_FORCE_PTX").unwrap_or_default(),
        std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default(),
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
        let backend = try_get_backend(true).expect("CUDA GPU required on dev host");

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
        let backend = try_get_backend(true).expect("CUDA GPU required");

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
            });
            tasks.push(ForwardGpuTask {
                seq_idx: sidx,
                start: 5,
                len: seq_len - 15,
                motif_idx: midx,
                band_half_width: bw,
                reverse_seq: true,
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
        let backend = try_get_backend(true).expect("CUDA GPU required");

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

        let cpu = compute_motif_distances_rs_with_gpu(&motifs, 4, None);
        let gpu = compute_motif_distances_rs_with_gpu(&motifs, 4, Some(&backend));
        assert_eq!(cpu, gpu, "GPU pairwise motif distance mismatch vs CPU");
    }

    #[test]
    fn test_embedded_compute75_ptx_fallback_parity() {
        let _guard_lock = ENV_LOCK.lock().unwrap();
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
            rolling_win_size: 5,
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
}
