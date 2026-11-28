//! AMD GPU runtime: the HIP runtime for memory and kernels, hipBLASLt for
//! matrix products, and gfx12 WMMA flash attention.
//!
//! Kernels are compiled ahead of time by `build.rs` (`hipcc --genco`) into a
//! code object that is embedded in the binary and loaded at start-up.

mod ffi;

use std::ffi::{CStr, CString, c_void};

use super::Buf;
use super::gpu::{Args, DevicePtr, GEMM_WORKSPACE_BYTES, GemmShape, Gpu, Runtime};
use ffi::*;

static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.hsaco"));

/// The HIP backend.
pub type Hip = Gpu<HipRuntime>;

/// Waves per workgroup of the flash attention kernels (`FA_WAVES` in
/// kernels.hip), the rows a workgroup owns, and its threads.
const FLASH_WAVES: usize = 8;
const FLASH_ROWS: usize = 16 * FLASH_WAVES;
const FLASH_THREADS: u32 = 32 * FLASH_WAVES as u32;

/// The HIP runtime of one device.
pub struct HipRuntime {
    device: i32,
    stream: hipStream_t,
    module: hipModule_t,
    lt: hipblasLtHandle_t,
    /// Flash attention kernels by head dimension 16, 32, 64, 128:
    /// `(forward, dq, dk/dv)`.
    flash: [(hipFunction_t, hipFunction_t, hipFunction_t); 4],
    /// `[heads, s, hd]` to `[heads, hd, s]` (operands the WMMA layout reads
    /// transposed).
    heads_t: hipFunction_t,
}

// SAFETY: the handles are only used through the runtime's methods, which
// issue work on the one stream; the HIP runtime is thread-safe.
unsafe impl Send for HipRuntime {}
unsafe impl Sync for HipRuntime {}

/// hipBLASLt descriptors and the chosen algorithm for one problem shape.
pub struct HipPlan {
    desc: hipblasLtMatmulDesc_t,
    a: hipblasLtMatrixLayout_t,
    b: hipblasLtMatrixLayout_t,
    c: hipblasLtMatrixLayout_t,
    /// Candidate algorithms and their workspace sizes, the library's best
    /// guess first, and the one in use.
    algos: Vec<(hipblasLtMatmulAlgo_t, usize)>,
    chosen: usize,
}

impl Drop for HipPlan {
    fn drop(&mut self) {
        unsafe {
            hipblasLtMatrixLayoutDestroy(self.a);
            hipblasLtMatrixLayoutDestroy(self.b);
            hipblasLtMatrixLayoutDestroy(self.c);
            hipblasLtMatmulDescDestroy(self.desc);
        }
    }
}

fn check(err: hipError_t, what: &str) {
    if err != HIP_SUCCESS {
        let msg = unsafe { CStr::from_ptr(hipGetErrorString(err)) }.to_string_lossy().into_owned();
        panic!("HIP error in {}: {} ({})", what, msg, err);
    }
}

fn check_lt(status: hipblasStatus_t, what: &str) {
    if status != HIPBLAS_STATUS_SUCCESS {
        panic!("hipBLASLt error in {}: status {}", what, status);
    }
}

fn ptr(p: DevicePtr) -> *mut c_void {
    p as usize as *mut c_void
}

impl HipRuntime {
    /// `dst[h][c][r] = src[h][r][c]` for `[heads, s, hd]` BF16 `src`.
    fn transpose_heads(gpu: &Hip, src: &Buf<Hip>, dst: &Buf<Hip>, heads: usize, s: usize, hd: usize) {
        assert!(src.len() >= heads * s * hd && dst.len() >= heads * s * hd);
        gpu.launch(
            gpu.runtime().heads_t,
            (s.div_ceil(32) as u32, hd.div_ceil(32) as u32, heads as u32),
            256,
            Args::new().ptr(Hip::addr(src)).ptr(Hip::addr(dst)).i32(s).i32(hd),
        );
    }

    fn flash_index(hd: usize) -> usize {
        match hd {
            16 => 0,
            32 => 1,
            64 => 2,
            128 => 3,
            _ => panic!("attention: head dimension {} is not supported (16, 32, 64, 128)", hd),
        }
    }
}

impl Drop for HipRuntime {
    fn drop(&mut self) {
        unsafe {
            hipStreamSynchronize(self.stream);
            hipblasLtDestroy(self.lt);
            hipModuleUnload(self.module);
            hipStreamDestroy(self.stream);
        }
    }
}

impl Runtime for HipRuntime {
    type Function = hipFunction_t;
    type Plan = HipPlan;

    fn open(device: i32) -> Self {
        unsafe {
            check(hipSetDevice(device), "hipSetDevice");
            let mut stream = std::ptr::null_mut();
            check(hipStreamCreateWithFlags(&mut stream, HIP_STREAM_NON_BLOCKING), "hipStreamCreate");

            // The loader reads the code object as an ELF image; give it 8-byte
            // alignment.
            let mut image = vec![0u64; KERNELS.len().div_ceil(8)];
            std::ptr::copy_nonoverlapping(KERNELS.as_ptr(), image.as_mut_ptr() as *mut u8, KERNELS.len());
            let mut module = std::ptr::null_mut();
            check(hipModuleLoadData(&mut module, image.as_ptr() as *const c_void), "hipModuleLoadData");

            let mut lt = std::ptr::null_mut();
            check_lt(hipblasLtCreate(&mut lt), "hipblasLtCreate");

            let none = std::ptr::null_mut();
            let mut rt = HipRuntime { device, stream, module, lt, flash: [(none, none, none); 4], heads_t: none };
            rt.heads_t = rt.function("heads_t");
            rt.flash = [16, 32, 64, 128].map(|hd| {
                (
                    rt.function(&format!("flash_fwd_hd{}", hd)),
                    rt.function(&format!("flash_bwd_dq_hd{}", hd)),
                    rt.function(&format!("flash_bwd_dkdv_hd{}", hd)),
                )
            });
            rt
        }
    }

    fn name(&self) -> String {
        format!("hip:{}", self.device)
    }

    fn function(&self, name: &str) -> hipFunction_t {
        let c = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        check(unsafe { hipModuleGetFunction(&mut f, self.module, c.as_ptr()) }, name);
        f
    }

    fn malloc(&self, bytes: usize) -> DevicePtr {
        let mut p = std::ptr::null_mut();
        check(unsafe { hipMalloc(&mut p, bytes) }, &format!("hipMalloc({} bytes)", bytes));
        p as usize as DevicePtr
    }

    fn free(&self, p: DevicePtr) {
        // hipFree waits for outstanding work that may use the memory.
        unsafe { hipFree(ptr(p)) };
    }

    unsafe fn copy_to_device(&self, dst: DevicePtr, src: *const u8, bytes: usize) {
        let e =
            unsafe { hipMemcpyAsync(ptr(dst), src as *const c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE, self.stream) };
        check(e, "hipMemcpyAsync(H2D)");
    }

    unsafe fn copy_to_host(&self, dst: *mut u8, src: DevicePtr, bytes: usize) {
        let e = unsafe { hipMemcpyAsync(dst as *mut c_void, ptr(src), bytes, HIP_MEMCPY_DEVICE_TO_HOST, self.stream) };
        check(e, "hipMemcpyAsync(D2H)");
    }

    fn copy_on_device(&self, dst: DevicePtr, src: DevicePtr, bytes: usize) {
        let e = unsafe { hipMemcpyAsync(ptr(dst), ptr(src), bytes, HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream) };
        check(e, "hipMemcpyAsync(D2D)");
    }

    fn zero(&self, dst: DevicePtr, bytes: usize) {
        check(unsafe { hipMemsetAsync(ptr(dst), 0, bytes, self.stream) }, "hipMemsetAsync");
    }

    fn sync(&self) {
        check(unsafe { hipStreamSynchronize(self.stream) }, "hipStreamSynchronize");
    }

    fn memory_info(&self) -> (usize, usize) {
        let (mut free, mut total) = (0usize, 0usize);
        check(unsafe { hipMemGetInfo(&mut free, &mut total) }, "hipMemGetInfo");
        (free, total)
    }

    unsafe fn launch(&self, f: hipFunction_t, grid: (u32, u32, u32), block: u32, args: &mut [u64]) {
        let mut params: Vec<*mut c_void> = args.iter_mut().map(|s| s as *mut u64 as *mut c_void).collect();
        unsafe {
            check(
                hipModuleLaunchKernel(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "hipModuleLaunchKernel",
            );
        }
    }

    fn candidates(plan: &HipPlan) -> usize {
        plan.algos.len()
    }

    fn choose(plan: &mut HipPlan, i: usize) {
        assert!(i < plan.algos.len(), "gemm algorithm {} of {}", i, plan.algos.len());
        plan.chosen = i;
    }

    fn plan(&self, k: &GemmShape, max: usize) -> HipPlan {
        let (first, second, out) = k.column_major();
        unsafe {
            let mut desc = std::ptr::null_mut();
            check_lt(hipblasLtMatmulDescCreate(&mut desc, HIPBLAS_COMPUTE_32F, HIP_R_32F), "MatmulDescCreate");
            let op = |t: bool| -> hipblasOperation_t { if t { HIPBLAS_OP_T } else { HIPBLAS_OP_N } };
            let (op_a, op_b) = (op(first.trans), op(second.trans));
            let sz = std::mem::size_of::<hipblasOperation_t>();
            check_lt(
                hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a as *const _ as _, sz),
                "TRANSA",
            );
            check_lt(
                hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b as *const _ as _, sz),
                "TRANSB",
            );

            let layout = |dtype: hipDataType, m: &super::gpu::ColumnMajor| {
                let mut l = std::ptr::null_mut();
                check_lt(
                    hipblasLtMatrixLayoutCreate(&mut l, dtype, m.rows as u64, m.cols as u64, m.ld as i64),
                    "MatrixLayoutCreate",
                );
                if k.batch > 1 {
                    let count = k.batch as i32;
                    let stride = m.stride as i64;
                    check_lt(
                        hipblasLtMatrixLayoutSetAttribute(
                            l,
                            HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                            &count as *const _ as _,
                            std::mem::size_of::<i32>(),
                        ),
                        "BATCH_COUNT",
                    );
                    check_lt(
                        hipblasLtMatrixLayoutSetAttribute(
                            l,
                            HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                            &stride as *const _ as _,
                            std::mem::size_of::<i64>(),
                        ),
                        "STRIDED_BATCH_OFFSET",
                    );
                }
                l
            };
            let a = layout(HIP_R_16BF, &first);
            let b = layout(HIP_R_16BF, &second);
            let c = layout(if k.c_f32 { HIP_R_32F } else { HIP_R_16BF }, &out);

            let mut pref = std::ptr::null_mut();
            check_lt(hipblasLtMatmulPreferenceCreate(&mut pref), "PreferenceCreate");
            let ws = GEMM_WORKSPACE_BYTES as u64;
            check_lt(
                hipblasLtMatmulPreferenceSetAttribute(
                    pref,
                    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &ws as *const _ as _,
                    std::mem::size_of::<u64>(),
                ),
                "MAX_WORKSPACE_BYTES",
            );
            let max = max.max(1);
            let mut results: Vec<hipblasLtMatmulHeuristicResult_t> = vec![std::mem::zeroed(); max];
            let mut returned = 0;
            let status = hipblasLtMatmulAlgoGetHeuristic(
                self.lt,
                desc,
                a,
                b,
                c,
                c,
                pref,
                max as i32,
                results.as_mut_ptr(),
                &mut returned,
            );
            hipblasLtMatmulPreferenceDestroy(pref);
            let algos: Vec<(hipblasLtMatmulAlgo_t, usize)> = results[..(returned.max(0) as usize).min(max)]
                .iter()
                .filter(|r| r.state == HIPBLAS_STATUS_SUCCESS)
                .map(|r| (r.algo, r.workspace_size))
                .collect();
            if status != HIPBLAS_STATUS_SUCCESS || algos.is_empty() {
                panic!(
                    "hipBLASLt has no algorithm for gemm m={} n={} k={} trans=({}, {}) batch={} c_f32={} (status {})",
                    k.m, k.n, k.k, k.trans_a, k.trans_b, k.batch, k.c_f32, status
                );
            }
            HipPlan { desc, a, b, c, algos, chosen: 0 }
        }
    }

    fn matmul(
        &self,
        plan: &HipPlan,
        alpha: f32,
        a: DevicePtr,
        b: DevicePtr,
        beta: f32,
        c: DevicePtr,
        workspace: DevicePtr,
        workspace_bytes: usize,
    ) {
        // The library's first operand is our B (see `GemmShape`).
        unsafe {
            check_lt(
                hipblasLtMatmul(
                    self.lt,
                    plan.desc,
                    &alpha as *const f32 as *const c_void,
                    ptr(b),
                    plan.a,
                    ptr(a),
                    plan.b,
                    &beta as *const f32 as *const c_void,
                    ptr(c),
                    plan.c,
                    ptr(c),
                    plan.c,
                    &plan.algos[plan.chosen].0,
                    ptr(workspace),
                    plan.algos[plan.chosen].1.min(workspace_bytes),
                    self.stream,
                ),
                "hipblasLtMatmul",
            );
        }
    }

    fn attention(
        gpu: &Hip,
        q: &Buf<Hip>,
        k: &Buf<Hip>,
        v: &Buf<Hip>,
        o: &Buf<Hip>,
        lse: &Buf<Hip>,
        heads: usize,
        s: usize,
        hd: usize,
        scale: f32,
    ) {
        let f = gpu.runtime().flash[Self::flash_index(hd)].0;
        let (_, vt) = gpu.scratch_pair(0, heads * s * hd);
        Self::transpose_heads(gpu, v, &vt, heads, s, hd);
        gpu.launch(
            f,
            (s.div_ceil(FLASH_ROWS) as u32, heads as u32, 1),
            FLASH_THREADS,
            Args::new()
                .ptr(Hip::addr(q))
                .ptr(Hip::addr(k))
                .ptr(Hip::addr(&vt))
                .ptr(Hip::addr(o))
                .ptr(Hip::addr(lse))
                .i32(s)
                .f32(scale),
        );
    }

    fn attention_bwd(
        gpu: &Hip,
        q: &Buf<Hip>,
        k: &Buf<Hip>,
        v: &Buf<Hip>,
        dout: &Buf<Hip>,
        lse: &Buf<Hip>,
        delta: &Buf<Hip>,
        dq: &Buf<Hip>,
        dk: &Buf<Hip>,
        dv: &Buf<Hip>,
        heads: usize,
        s: usize,
        hd: usize,
        scale: f32,
    ) {
        let (_, fdq, fdkdv) = gpu.runtime().flash[Self::flash_index(hd)];
        let n = heads * s * hd;
        // Transposed K, Q and dO, one after the other (each a multiple of 8
        // elements, so every part stays 16-byte aligned).
        let (_, t) = gpu.scratch_pair(0, 3 * n);
        let (kt, qt, dot) = (t.slice(0, n), t.slice(n, n), t.slice(2 * n, n));
        Self::transpose_heads(gpu, k, &kt, heads, s, hd);
        Self::transpose_heads(gpu, q, &qt, heads, s, hd);
        Self::transpose_heads(gpu, dout, &dot, heads, s, hd);
        let common = |a: Args| {
            a.ptr(Hip::addr(q))
                .ptr(Hip::addr(k))
                .ptr(Hip::addr(v))
                .ptr(Hip::addr(dout))
                .ptr(Hip::addr(lse))
                .ptr(Hip::addr(delta))
        };
        let grid = (s.div_ceil(FLASH_ROWS) as u32, heads as u32, 1);
        gpu.launch(
            fdq,
            grid,
            FLASH_THREADS,
            common(Args::new()).ptr(Hip::addr(&kt)).ptr(Hip::addr(dq)).i32(s).f32(scale),
        );
        gpu.launch(
            fdkdv,
            grid,
            FLASH_THREADS,
            common(Args::new())
                .ptr(Hip::addr(&qt))
                .ptr(Hip::addr(&dot))
                .ptr(Hip::addr(dk))
                .ptr(Hip::addr(dv))
                .i32(s)
                .f32(scale),
        );
    }
}
