//! NVIDIA GPU runtime: the CUDA driver API for memory and kernels, and
//! cuBLASLt for matrix products.
//!
//! Kernels are compiled ahead of time by `build.rs` (`nvcc --fatbin`) and
//! embedded in the binary. The kernels shared with the HIP backend come from
//! `src/backend/kernels/common.h`.
//!
//! Attention is computed with batched cuBLASLt products and softmax kernels
//! over an explicit score matrix (`S = scale * Q K^T`, `P = softmax(S)`,
//! `O = P V`, and the matching backward products), processed a few heads at
//! a time so that their scratch is at most `MICHI_ATTN_WORKSPACE_MB`
//! (default 256) megabytes (the scratch allocation itself is rounded up to
//! a power of two, so it can be up to twice that). It computes the full square of scores (twice the
//! causal work) but on tensor cores through cuBLASLt, and it is simple.

mod ffi;

use std::ffi::{CStr, CString, c_void};

use super::gpu::{Args, ColumnMajor, DevicePtr, GEMM_WORKSPACE_BYTES, GemmShape, Gpu, Runtime, THREADS};
use super::{Backend, Buf, Gemm};
use ffi::*;

static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin"));

/// The CUDA backend.
pub type Cuda = Gpu<CudaRuntime>;

/// The CUDA runtime of one device.
pub struct CudaRuntime {
    ordinal: i32,
    device: CUdevice,
    ctx: CUcontext,
    stream: CUstream,
    module: CUmodule,
    lt: cublasLtHandle_t,
    softmax_fwd: CUfunction,
    softmax_p: CUfunction,
    softmax_ds: CUfunction,
    /// Bytes of scratch the attention may use (at least one head is always
    /// processed at a time).
    attn_workspace: usize,
}

// SAFETY: the handles are only used through the runtime's methods, which
// issue work on the one stream; the driver API is thread-safe. Memory is
// freed with the context made current (`free`).
unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

/// cuBLASLt descriptors and the chosen algorithm for one problem shape.
pub struct CudaPlan {
    desc: cublasLtMatmulDesc_t,
    a: cublasLtMatrixLayout_t,
    b: cublasLtMatrixLayout_t,
    c: cublasLtMatrixLayout_t,
    /// Candidate algorithms and their workspace sizes, the library's best
    /// guess first, and the one in use.
    algos: Vec<(cublasLtMatmulAlgo_t, usize)>,
    chosen: usize,
}

impl Drop for CudaPlan {
    fn drop(&mut self) {
        unsafe {
            cublasLtMatrixLayoutDestroy(self.a);
            cublasLtMatrixLayoutDestroy(self.b);
            cublasLtMatrixLayoutDestroy(self.c);
            cublasLtMatmulDescDestroy(self.desc);
        }
    }
}

fn check(err: CUresult, what: &str) {
    if err != CUDA_SUCCESS {
        let mut s: *const std::ffi::c_char = std::ptr::null();
        let msg = if unsafe { cuGetErrorString(err, &mut s) } == CUDA_SUCCESS && !s.is_null() {
            unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
        } else {
            "unknown error".to_string()
        };
        panic!("CUDA error in {}: {} ({})", what, msg, err);
    }
}

fn check_lt(status: cublasStatus_t, what: &str) {
    if status != CUBLAS_STATUS_SUCCESS {
        panic!("cuBLASLt error in {}: status {}", what, status);
    }
}

impl CudaRuntime {
    /// Heads per chunk for sequences of `s` with `bytes_per_score` bytes of
    /// scratch per score.
    fn heads_per_chunk(&self, heads: usize, s: usize, bytes_per_score: usize) -> usize {
        (self.attn_workspace / (s * s * bytes_per_score).max(1)).clamp(1, heads.min(65535))
    }
}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        unsafe {
            cuCtxSetCurrent(self.ctx);
            cuStreamSynchronize(self.stream);
            cublasLtDestroy(self.lt);
            cuModuleUnload(self.module);
            cuStreamDestroy(self.stream);
            cuDevicePrimaryCtxRelease(self.device);
        }
    }
}

impl Runtime for CudaRuntime {
    type Function = CUfunction;
    type Plan = CudaPlan;

    fn open(ordinal: i32) -> Self {
        unsafe {
            check(cuInit(0), "cuInit");
            let mut device = 0;
            check(cuDeviceGet(&mut device, ordinal), "cuDeviceGet");
            let mut ctx = std::ptr::null_mut();
            check(cuDevicePrimaryCtxRetain(&mut ctx, device), "cuDevicePrimaryCtxRetain");
            check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            let mut stream = std::ptr::null_mut();
            check(cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");

            // The loader reads the fat binary as an image in memory; give it
            // 8-byte alignment.
            let mut image = vec![0u64; KERNELS.len().div_ceil(8)];
            std::ptr::copy_nonoverlapping(KERNELS.as_ptr(), image.as_mut_ptr() as *mut u8, KERNELS.len());
            let mut module = std::ptr::null_mut();
            let e = cuModuleLoadData(&mut module, image.as_ptr() as *const c_void);
            if e != CUDA_SUCCESS {
                let (mut major, mut minor) = (0, 0);
                cuDeviceGetAttribute(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
                cuDeviceGetAttribute(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
                eprintln!(
                    "the kernels do not load on device {} (compute capability {}.{}); rebuild with MICHI_CUDA_ARCH={}{}",
                    ordinal, major, minor, major, minor
                );
                check(e, "cuModuleLoadData");
            }

            let mut lt = std::ptr::null_mut();
            check_lt(cublasLtCreate(&mut lt), "cublasLtCreate");

            let mb: usize = match std::env::var("MICHI_ATTN_WORKSPACE_MB") {
                Ok(v) => v.parse().unwrap_or_else(|_| panic!("MICHI_ATTN_WORKSPACE_MB: invalid value {:?}", v)),
                Err(_) => 256,
            };
            let none = std::ptr::null_mut();
            let mut rt = CudaRuntime {
                ordinal,
                device,
                ctx,
                stream,
                module,
                lt,
                softmax_fwd: none,
                softmax_p: none,
                softmax_ds: none,
                attn_workspace: mb << 20,
            };
            rt.softmax_fwd = rt.function("causal_softmax_fwd");
            rt.softmax_p = rt.function("causal_softmax_p");
            rt.softmax_ds = rt.function("causal_softmax_ds");
            rt
        }
    }

    fn name(&self) -> String {
        format!("cuda:{}", self.ordinal)
    }

    fn function(&self, name: &str) -> CUfunction {
        let c = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        check(unsafe { cuModuleGetFunction(&mut f, self.module, c.as_ptr()) }, name);
        f
    }

    fn malloc(&self, bytes: usize) -> DevicePtr {
        let mut p = 0;
        check(unsafe { cuMemAlloc(&mut p, bytes) }, &format!("cuMemAlloc({} bytes)", bytes));
        p
    }

    fn free(&self, p: DevicePtr) {
        // Work queued on the stream may still use the memory; cuMemFree does
        // not wait for a non-blocking stream. The context must be current on
        // the calling thread.
        unsafe {
            cuCtxPushCurrent(self.ctx);
            cuStreamSynchronize(self.stream);
            cuMemFree(p);
            let mut prev = std::ptr::null_mut();
            cuCtxPopCurrent(&mut prev);
        }
    }

    unsafe fn copy_to_device(&self, dst: DevicePtr, src: *const u8, bytes: usize) {
        check(unsafe { cuMemcpyHtoDAsync(dst, src as *const c_void, bytes, self.stream) }, "cuMemcpyHtoDAsync");
    }

    unsafe fn copy_to_host(&self, dst: *mut u8, src: DevicePtr, bytes: usize) {
        check(unsafe { cuMemcpyDtoHAsync(dst as *mut c_void, src, bytes, self.stream) }, "cuMemcpyDtoHAsync");
    }

    fn copy_on_device(&self, dst: DevicePtr, src: DevicePtr, bytes: usize) {
        check(unsafe { cuMemcpyDtoDAsync(dst, src, bytes, self.stream) }, "cuMemcpyDtoDAsync");
    }

    fn zero(&self, dst: DevicePtr, bytes: usize) {
        check(unsafe { cuMemsetD8Async(dst, 0, bytes, self.stream) }, "cuMemsetD8Async");
    }

    fn sync(&self) {
        check(unsafe { cuStreamSynchronize(self.stream) }, "cuStreamSynchronize");
    }

    fn memory_info(&self) -> (usize, usize) {
        let (mut free, mut total) = (0usize, 0usize);
        check(unsafe { cuMemGetInfo(&mut free, &mut total) }, "cuMemGetInfo");
        (free, total)
    }

    unsafe fn launch(&self, f: CUfunction, grid: (u32, u32, u32), block: u32, args: &mut [u64]) {
        let mut params: Vec<*mut c_void> = args.iter_mut().map(|s| s as *mut u64 as *mut c_void).collect();
        unsafe {
            check(
                cuLaunchKernel(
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
                "cuLaunchKernel",
            );
        }
    }

    fn candidates(plan: &CudaPlan) -> usize {
        plan.algos.len()
    }

    fn choose(plan: &mut CudaPlan, i: usize) {
        assert!(i < plan.algos.len(), "gemm algorithm {} of {}", i, plan.algos.len());
        plan.chosen = i;
    }

    fn plan(&self, k: &GemmShape, max: usize) -> CudaPlan {
        let (first, second, out) = k.column_major();
        unsafe {
            let mut desc = std::ptr::null_mut();
            check_lt(cublasLtMatmulDescCreate(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MatmulDescCreate");
            let op = |t: bool| -> cublasOperation_t { if t { CUBLAS_OP_T } else { CUBLAS_OP_N } };
            let (op_a, op_b) = (op(first.trans), op(second.trans));
            let sz = std::mem::size_of::<cublasOperation_t>();
            check_lt(
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a as *const _ as _, sz),
                "TRANSA",
            );
            check_lt(
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b as *const _ as _, sz),
                "TRANSB",
            );
            let layout = |dtype: cudaDataType, m: &ColumnMajor| {
                let mut l = std::ptr::null_mut();
                check_lt(
                    cublasLtMatrixLayoutCreate(&mut l, dtype, m.rows as u64, m.cols as u64, m.ld as i64),
                    "MatrixLayoutCreate",
                );
                if k.batch > 1 {
                    let count = k.batch as i32;
                    let stride = m.stride as i64;
                    check_lt(
                        cublasLtMatrixLayoutSetAttribute(
                            l,
                            CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                            &count as *const _ as _,
                            std::mem::size_of::<i32>(),
                        ),
                        "BATCH_COUNT",
                    );
                    check_lt(
                        cublasLtMatrixLayoutSetAttribute(
                            l,
                            CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                            &stride as *const _ as _,
                            std::mem::size_of::<i64>(),
                        ),
                        "STRIDED_BATCH_OFFSET",
                    );
                }
                l
            };
            let a = layout(CUDA_R_16BF, &first);
            let b = layout(CUDA_R_16BF, &second);
            let c = layout(if k.c_f32 { CUDA_R_32F } else { CUDA_R_16BF }, &out);

            let mut pref = std::ptr::null_mut();
            check_lt(cublasLtMatmulPreferenceCreate(&mut pref), "PreferenceCreate");
            let ws = GEMM_WORKSPACE_BYTES as u64;
            check_lt(
                cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &ws as *const _ as _,
                    std::mem::size_of::<u64>(),
                ),
                "MAX_WORKSPACE_BYTES",
            );
            // The library's A is our B, its B our A, C and D our C. Without
            // these, the heuristic assumes 256-byte alignment.
            let [our_a, our_b, our_c] = k.align;
            for (attr, v) in [
                (CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, our_b),
                (CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, our_a),
                (CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, our_c),
                (CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, our_c),
            ] {
                check_lt(
                    cublasLtMatmulPreferenceSetAttribute(pref, attr, &v as *const u32 as _, std::mem::size_of::<u32>()),
                    "MIN_ALIGNMENT",
                );
            }
            let max = max.max(1);
            let mut results: Vec<cublasLtMatmulHeuristicResult_t> = vec![std::mem::zeroed(); max];
            let mut returned = 0;
            let status = cublasLtMatmulAlgoGetHeuristic(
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
            cublasLtMatmulPreferenceDestroy(pref);
            let algos: Vec<(cublasLtMatmulAlgo_t, usize)> = results[..(returned.max(0) as usize).min(max)]
                .iter()
                .filter(|r| r.state == CUBLAS_STATUS_SUCCESS)
                .map(|r| (r.algo, r.workspace_size))
                .collect();
            if status != CUBLAS_STATUS_SUCCESS || algos.is_empty() {
                panic!(
                    "cuBLASLt has no algorithm for gemm m={} n={} k={} trans=({}, {}) batch={} c_f32={} (status {}); \
                     BF16 products need an NVIDIA GPU of compute capability 8.0 or newer",
                    k.m, k.n, k.k, k.trans_a, k.trans_b, k.batch, k.c_f32, status
                );
            }
            CudaPlan { desc, a, b, c, algos, chosen: 0 }
        }
    }

    fn matmul(
        &self,
        plan: &CudaPlan,
        alpha: f32,
        a: DevicePtr,
        b: DevicePtr,
        beta: f32,
        c: DevicePtr,
        workspace: DevicePtr,
        workspace_bytes: usize,
    ) {
        let p = |x: DevicePtr| x as usize as *mut c_void;
        // The library's first operand is our B (see `GemmShape`).
        unsafe {
            check_lt(
                cublasLtMatmul(
                    self.lt,
                    plan.desc,
                    &alpha as *const f32 as *const c_void,
                    p(b),
                    plan.a,
                    p(a),
                    plan.b,
                    &beta as *const f32 as *const c_void,
                    p(c),
                    plan.c,
                    p(c),
                    plan.c,
                    &plan.algos[plan.chosen].0,
                    p(workspace),
                    plan.algos[plan.chosen].1.min(workspace_bytes),
                    self.stream,
                ),
                "cublasLtMatmul",
            );
        }
    }

    fn attention(
        gpu: &Cuda,
        q: &Buf<Cuda>,
        k: &Buf<Cuda>,
        v: &Buf<Cuda>,
        o: &Buf<Cuda>,
        lse: &Buf<Cuda>,
        heads: usize,
        s: usize,
        hd: usize,
        scale: f32,
    ) {
        let rt = gpu.runtime();
        // Scratch per score: S (F32) and P (BF16).
        let chunk = rt.heads_per_chunk(heads, s, 6);
        let (hs, ss) = (s * hd, s * s);
        let mut h0 = 0;
        while h0 < heads {
            let c = chunk.min(heads - h0);
            let (sc, p) = gpu.scratch_pair(c * ss, c * ss);
            let (qc, kc, vc, oc) = (
                q.slice(h0 * hs, c * hs),
                k.slice(h0 * hs, c * hs),
                v.slice(h0 * hs, c * hs),
                o.slice(h0 * hs, c * hs),
            );
            let lc = lse.slice(h0 * s, c * s);
            gpu.gemm(&Gemm::new(false, true, s, s, hd, scale, &qc, &kc, 0.0, &sc).strided(
                c,
                (hd, hs),
                (hd, hs),
                (s, ss),
            ));
            gpu.launch(
                rt.softmax_fwd,
                (s as u32, c as u32, 1),
                THREADS,
                Args::new().ptr(Cuda::addr(&sc)).ptr(Cuda::addr(&p)).ptr(Cuda::addr(&lc)).i32(s),
            );
            gpu.gemm(&Gemm::new(false, false, s, hd, s, 1.0, &p, &vc, 0.0, &oc).strided(
                c,
                (s, ss),
                (hd, hs),
                (hd, hs),
            ));
            h0 += c;
        }
    }

    fn attention_bwd(
        gpu: &Cuda,
        q: &Buf<Cuda>,
        k: &Buf<Cuda>,
        v: &Buf<Cuda>,
        dout: &Buf<Cuda>,
        lse: &Buf<Cuda>,
        delta: &Buf<Cuda>,
        dq: &Buf<Cuda>,
        dk: &Buf<Cuda>,
        dv: &Buf<Cuda>,
        heads: usize,
        s: usize,
        hd: usize,
        scale: f32,
    ) {
        let rt = gpu.runtime();
        // Scratch per score: S and dP (F32), P then dS (BF16).
        let chunk = rt.heads_per_chunk(heads, s, 10);
        let (hs, ss) = (s * hd, s * s);
        let mut h0 = 0;
        while h0 < heads {
            let c = chunk.min(heads - h0);
            let (f, p) = gpu.scratch_pair(2 * c * ss, c * ss);
            let (sc, dp) = (f.slice(0, c * ss), f.slice(c * ss, c * ss));
            let at = |b: &Buf<Cuda>| b.slice(h0 * hs, c * hs);
            let (qc, kc, vc, doc) = (at(q), at(k), at(v), at(dout));
            let (dqc, dkc, dvc) = (at(dq), at(dk), at(dv));
            let (lc, dc) = (lse.slice(h0 * s, c * s), delta.slice(h0 * s, c * s));
            let rows = (hd, hs);
            let sq = (s, ss);
            // S = scale * Q K^T; P = exp(S - lse).
            gpu.gemm(&Gemm::new(false, true, s, s, hd, scale, &qc, &kc, 0.0, &sc).strided(c, rows, rows, sq));
            gpu.launch(
                rt.softmax_p,
                (s as u32, c as u32, 1),
                THREADS,
                Args::new().ptr(Cuda::addr(&sc)).ptr(Cuda::addr(&lc)).ptr(Cuda::addr(&p)).i32(s),
            );
            // dV = P^T dO; dP = dO V^T.
            gpu.gemm(&Gemm::new(true, false, s, hd, s, 1.0, &p, &doc, 0.0, &dvc).strided(c, sq, rows, rows));
            gpu.gemm(&Gemm::new(false, true, s, s, hd, 1.0, &doc, &vc, 0.0, &dp).strided(c, rows, rows, sq));
            // dS = P * (dP - delta), over P's storage.
            gpu.launch(
                rt.softmax_ds,
                (s as u32, c as u32, 1),
                THREADS,
                Args::new()
                    .ptr(Cuda::addr(&sc))
                    .ptr(Cuda::addr(&dp))
                    .ptr(Cuda::addr(&lc))
                    .ptr(Cuda::addr(&dc))
                    .ptr(Cuda::addr(&p))
                    .i32(s),
            );
            // dQ = scale * dS K; dK = scale * dS^T Q.
            gpu.gemm(&Gemm::new(false, false, s, hd, s, scale, &p, &kc, 0.0, &dqc).strided(c, sq, rows, rows));
            gpu.gemm(&Gemm::new(true, false, s, hd, s, scale, &p, &qc, 0.0, &dkc).strided(c, sq, rows, rows));
            h0 += c;
        }
    }
}
