//! The GPU backend, written once for every GPU runtime.
//!
//! [`Gpu`] implements [`Backend`] with the kernels of
//! `src/backend/kernels/common.h` and a BLASLt library for matrix products.
//! What differs between vendors (memory, streams, kernel loading, matrix
//! product descriptors, and the attention kernels) is behind the [`Runtime`]
//! trait: `hip::HipRuntime` (AMD, ROCm) and `cuda::CudaRuntime` (NVIDIA).
//!
//! A `Gpu` drives one device through one stream, and must be used on the
//! thread that created it (the HIP and CUDA runtimes keep the current device
//! per thread). Training on several devices uses one thread per device (see
//! `src/worker.rs`).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use super::{AdamWStep, Backend, Buf, DType, DescentStep, Gemm, Host, NesterovStep, Permute, RowNormStep};

/// Candidate algorithms measured per matrix-product shape when tuning, and
/// timed runs of each.
const GEMM_CANDIDATES: usize = 16;
const GEMM_TUNE_RUNS: usize = 5;
/// Size of the BLASLt workspace.
pub const GEMM_WORKSPACE_BYTES: usize = 64 << 20;
/// Rows per partial sum in the deterministic column reductions.
const REDUCE_CHUNK: usize = 256;
/// Split-K products ([`Gpu::split_k`]): at most this many output elements,
/// an inner dimension of at least `SPLIT_K_MIN_K`, and parts of at least
/// `SPLIT_K_MIN_PART`.
const SPLIT_K_MAX_OUTPUT: usize = 1 << 21;
const SPLIT_K_MIN_K: usize = 8192;
const SPLIT_K_MIN_PART: usize = 2048;
/// Rows per chunk of the embedding backward's counting sort
/// (`EMBED_CHUNK` in kernels/common.h).
const EMBED_CHUNK: usize = 256;
/// Largest table of [`Backend::embedding_bwd`] (the count kernel's LDS).
const EMBED_MAX_VOCAB: usize = 1024;
/// Elements per partial sum of [`Backend::sum_squares`].
const SUMSQ_CHUNK: usize = 1 << 16;
pub const THREADS: u32 = 256;
/// Groups of 32 threads per block of the local attention kernels.
const LOCAL_ATTN_GROUPS: u32 = 4;

/// A device address.
pub type DevicePtr = u64;

/// The vendor-specific part of a GPU backend.
///
/// Every operation is issued on the runtime's one stream, in order.
/// Errors from the device are unrecoverable and panic.
pub trait Runtime: Sized + Send + Sync + 'static {
    /// A loaded kernel.
    type Function: Copy;
    /// Matrix product descriptors and the chosen algorithm for one shape.
    type Plan;

    /// Open device `device` (on the calling thread) and load the kernels.
    fn open(device: i32) -> Self;
    /// For example `hip:0`.
    fn name(&self) -> String;
    /// A kernel of the loaded code object.
    fn function(&self, name: &str) -> Self::Function;

    fn malloc(&self, bytes: usize) -> DevicePtr;
    /// Free memory from [`Runtime::malloc`]; waits for work that may use it.
    fn free(&self, ptr: DevicePtr);
    /// Asynchronous copies on the stream. For host memory the caller keeps
    /// the memory alive and unchanged until the next [`Runtime::sync`].
    ///
    /// # Safety
    /// The pointers must be valid for `bytes` bytes.
    unsafe fn copy_to_device(&self, dst: DevicePtr, src: *const u8, bytes: usize);
    /// # Safety
    /// The pointers must be valid for `bytes` bytes.
    unsafe fn copy_to_host(&self, dst: *mut u8, src: DevicePtr, bytes: usize);
    fn copy_on_device(&self, dst: DevicePtr, src: DevicePtr, bytes: usize);
    fn zero(&self, dst: DevicePtr, bytes: usize);
    /// Wait for all work issued on the stream.
    fn sync(&self);
    /// `(free, total)` device memory in bytes.
    fn memory_info(&self) -> (usize, usize);
    /// Launch `f` with one 8-byte slot per kernel argument (see [`Args`]).
    ///
    /// # Safety
    /// `f` comes from [`Runtime::function`] and `args` match its parameters.
    unsafe fn launch(&self, f: Self::Function, grid: (u32, u32, u32), block: u32, args: &mut [u64]);

    /// Descriptors for a matrix product shape (see [`GemmShape`] for the
    /// operand mapping) and up to `max` candidate algorithms, the library's
    /// best guess first; at least one. The first is chosen.
    fn plan(&self, shape: &GemmShape, max: usize) -> Self::Plan;
    /// Number of candidate algorithms of `plan`.
    fn candidates(plan: &Self::Plan) -> usize;
    /// Use candidate `i` of `plan` from now on.
    fn choose(plan: &mut Self::Plan, i: usize);
    /// Run a planned product: `c = alpha * op(a) op(b) + beta * c` in the
    /// row-major terms of [`Gemm`].
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &self,
        plan: &Self::Plan,
        alpha: f32,
        a: DevicePtr,
        b: DevicePtr,
        beta: f32,
        c: DevicePtr,
        workspace: DevicePtr,
        workspace_bytes: usize,
    );

    /// [`Backend::attention`].
    #[allow(clippy::too_many_arguments)]
    fn attention(
        gpu: &Gpu<Self>,
        q: &Buf<Gpu<Self>>,
        k: &Buf<Gpu<Self>>,
        v: &Buf<Gpu<Self>>,
        o: &Buf<Gpu<Self>>,
        lse: &Buf<Gpu<Self>>,
        heads: usize,
        s: usize,
        hd: usize,
        scale: f32,
    );
    /// [`Backend::attention_bwd`]; `delta` already holds `dot(dout, o)` per
    /// row when this is called.
    #[allow(clippy::too_many_arguments)]
    fn attention_bwd(
        gpu: &Gpu<Self>,
        q: &Buf<Gpu<Self>>,
        k: &Buf<Gpu<Self>>,
        v: &Buf<Gpu<Self>>,
        dout: &Buf<Gpu<Self>>,
        lse: &Buf<Gpu<Self>>,
        delta: &Buf<Gpu<Self>>,
        dq: &Buf<Gpu<Self>>,
        dk: &Buf<Gpu<Self>>,
        dv: &Buf<Gpu<Self>>,
        heads: usize,
        s: usize,
        hd: usize,
        scale: f32,
    );
}

/// Device memory of a [`Gpu`]. It keeps the runtime alive, so memory is
/// always freed before the runtime is closed.
pub struct DeviceMem<R: Runtime> {
    ptr: DevicePtr,
    bytes: usize,
    rt: Arc<R>,
}

impl<R: Runtime> Drop for DeviceMem<R> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            self.rt.free(self.ptr);
        }
    }
}

/// The shape of a matrix product, which selects a plan.
///
/// BLASLt libraries are column-major; [`Gemm`] is row-major. A row-major
/// `C = op(A) op(B)` is computed as column-major `C^T = op(B)^T op(A)^T`: the
/// library's first operand is our `B`, its second is our `A`, and a
/// row-major matrix is its own transpose when read column-major. So the
/// library sees `m' = n`, `n' = m`, `op'(first) = op(B)` with `(rows, cols) =
/// (k, n)` when `trans_b` and `(n, k)` otherwise, and so on; runtimes build
/// their descriptors from [`GemmShape::column_major`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GemmShape {
    pub trans_a: bool,
    pub trans_b: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    /// Batch strides (0 when `batch == 1`).
    pub stride_a: usize,
    pub stride_b: usize,
    pub stride_c: usize,
    pub batch: usize,
    /// `C` is F32 (otherwise BF16).
    pub c_f32: bool,
    /// Alignment in bytes (a power of two, at most [`GemmShape::MAX_ALIGN`])
    /// that every matrix of our `A`, `B` and `C` has: of the address, the
    /// leading dimension and the batch stride. BLASLt libraries choose
    /// algorithms that may require aligned operands.
    pub align: [u32; 3],
}

/// One column-major operand: whether it is transposed, its stored rows,
/// columns, leading dimension and batch stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnMajor {
    pub trans: bool,
    pub rows: usize,
    pub cols: usize,
    pub ld: usize,
    pub stride: usize,
}

impl GemmShape {
    pub const MAX_ALIGN: u32 = 256;

    /// The alignment of matrices at `addr + i * stride` with rows (columns in
    /// column-major terms) `ld` elements apart, of `elem` bytes.
    fn alignment(addr: DevicePtr, ld: usize, stride: usize, elem: usize) -> u32 {
        let bits = addr | (ld * elem) as u64 | (stride * elem) as u64;
        let lowest = bits & bits.wrapping_neg();
        if lowest == 0 { Self::MAX_ALIGN } else { lowest.min(Self::MAX_ALIGN as u64) as u32 }
    }

    fn of<R: Runtime>(g: &Gemm<Gpu<R>>) -> GemmShape {
        let st = |s: usize| if g.batch > 1 { s } else { 0 };
        let ce = elem_bytes(g.c.dtype);
        GemmShape {
            trans_a: g.trans_a,
            trans_b: g.trans_b,
            m: g.m,
            n: g.n,
            k: g.k,
            lda: g.lda,
            ldb: g.ldb,
            ldc: g.ldc,
            stride_a: if g.batch > 1 { g.stride_a } else { 0 },
            stride_b: if g.batch > 1 { g.stride_b } else { 0 },
            stride_c: if g.batch > 1 { g.stride_c } else { 0 },
            batch: g.batch,
            c_f32: g.c.dtype == DType::F32,
            align: [
                Self::alignment(Gpu::addr(g.a), g.lda, st(g.stride_a), 2),
                Self::alignment(Gpu::addr(g.b), g.ldb, st(g.stride_b), 2),
                Self::alignment(Gpu::addr(g.c), g.ldc, st(g.stride_c), ce),
            ],
        }
    }

    /// A text key of this shape for files of algorithm choices.
    pub fn key(&self) -> String {
        format!(
            "t{}{} m{} n{} k{} ld{},{},{} stride{},{},{} batch{} c{} align{},{},{}",
            self.trans_a as u8,
            self.trans_b as u8,
            self.m,
            self.n,
            self.k,
            self.lda,
            self.ldb,
            self.ldc,
            self.stride_a,
            self.stride_b,
            self.stride_c,
            self.batch,
            if self.c_f32 { "f32" } else { "bf16" },
            self.align[0],
            self.align[1],
            self.align[2]
        )
    }

    /// Elements of `C` the product writes, from its first.
    fn c_extent(&self) -> usize {
        self.batch.saturating_sub(1) * self.stride_c + (self.m - 1) * self.ldc + self.n
    }

    /// The column-major problem: `(first operand, second operand, output)`.
    /// The first operand is our `B`, the second our `A`; the output is `C`
    /// stored as `n x m` with leading dimension `ldc`.
    pub fn column_major(&self) -> (ColumnMajor, ColumnMajor, ColumnMajor) {
        let (fr, fc) = if self.trans_b { (self.k, self.n) } else { (self.n, self.k) };
        let (sr, sc) = if self.trans_a { (self.m, self.k) } else { (self.k, self.m) };
        (
            ColumnMajor { trans: self.trans_b, rows: fr, cols: fc, ld: self.ldb, stride: self.stride_b },
            ColumnMajor { trans: self.trans_a, rows: sr, cols: sc, ld: self.lda, stride: self.stride_a },
            ColumnMajor { trans: false, rows: self.n, cols: self.m, ld: self.ldc, stride: self.stride_c },
        )
    }
}

/// Kernel arguments, each stored in an 8-byte slot (pointer, 64-bit integer,
/// or a 32-bit value in the low bytes; AMD and NVIDIA GPUs are
/// little-endian).
pub struct Args {
    pub slots: Vec<u64>,
}

impl Args {
    pub fn new() -> Self {
        Args { slots: Vec::with_capacity(12) }
    }

    pub fn ptr(mut self, p: DevicePtr) -> Self {
        self.slots.push(p);
        self
    }

    pub fn null(self) -> Self {
        self.ptr(0)
    }

    pub fn i64(mut self, v: usize) -> Self {
        self.slots.push(i64::try_from(v).expect("kernel argument exceeds i64") as u64);
        self
    }

    pub fn i32(mut self, v: usize) -> Self {
        self.slots.push(i32::try_from(v).expect("kernel argument exceeds i32") as u32 as u64);
        self
    }

    pub fn f32(mut self, v: f32) -> Self {
        self.slots.push(v.to_bits() as u64);
        self
    }
}

impl Default for Args {
    fn default() -> Self {
        Self::new()
    }
}

/// The kernels of `kernels/common.h`.
#[derive(Clone, Copy)]
struct Kernels<F: Copy> {
    to_bf16: F,
    add_f32: F,
    sum_parts: F,
    sum_parts_t: F,
    sum_squares: F,
    adamw: F,
    nesterov: F,
    sum_squares_batch: F,
    normalize: F,
    row_stats: F,
    row_total: F,
    row_scale: F,
    descend: F,
    embedding: F,
    embed_count: F,
    embed_scan: F,
    embed_scatter: F,
    embed_sum: F,
    rmsnorm: F,
    rmsnorm_bwd_dx: F,
    rmsnorm_bwd_dw: F,
    reduce_rows_add: F,
    rope: F,
    rows_heads: F,
    /// By patch size 1..=16.
    local_attn: [F; 16],
    local_attn_bwd: [F; 16],
    swiglu: F,
    swiglu_bwd: F,
    cross_entropy: F,
    router: F,
    router_bwd: F,
    gather: F,
    combine_bf16: F,
    combine_f32: F,
    combine_bwd: F,
    attn_delta: F,
}

impl<F: Copy> Kernels<F> {
    fn load<R: Runtime<Function = F>>(rt: &R) -> Self {
        let get = |name: &str| rt.function(name);
        Kernels {
            to_bf16: get("to_bf16"),
            add_f32: get("add_f32"),
            sum_parts: get("sum_parts"),
            sum_parts_t: get("sum_parts_t"),
            sum_squares: get("sum_squares"),
            adamw: get("adamw"),
            nesterov: get("nesterov"),
            sum_squares_batch: get("sum_squares_batch"),
            normalize: get("normalize"),
            row_stats: get("row_stats"),
            row_total: get("row_total"),
            row_scale: get("row_scale"),
            descend: get("descend"),
            embedding: get("embedding"),
            embed_count: get("embed_count"),
            embed_scan: get("embed_scan"),
            embed_scatter: get("embed_scatter"),
            embed_sum: get("embed_sum"),
            rmsnorm: get("rmsnorm"),
            rmsnorm_bwd_dx: get("rmsnorm_bwd_dx"),
            rmsnorm_bwd_dw: get("rmsnorm_bwd_dw"),
            reduce_rows_add: get("reduce_rows_add"),
            rope: get("rope"),
            rows_heads: get("rows_heads"),
            local_attn: std::array::from_fn(|i| get(&format!("local_attn_p{}", i + 1))),
            local_attn_bwd: std::array::from_fn(|i| get(&format!("local_attn_bwd_p{}", i + 1))),
            swiglu: get("swiglu"),
            swiglu_bwd: get("swiglu_bwd"),
            cross_entropy: get("cross_entropy"),
            router: get("router"),
            router_bwd: get("router_bwd"),
            gather: get("gather"),
            combine_bf16: get("combine_bf16"),
            combine_f32: get("combine_f32"),
            combine_bwd: get("combine_bwd"),
            attn_delta: get("attn_delta"),
        }
    }
}

/// Algorithm choices of matrix products ([`Backend::tune_gemm`]).
#[derive(Default)]
struct Tuning {
    /// The file of the choices; `None`: no measurements, the library's first
    /// candidate for every shape.
    path: Option<PathBuf>,
    /// Candidate index by [`GemmShape::key`].
    choices: BTreeMap<String, usize>,
}

/// A GPU backend on runtime `R`. One instance drives one device through one
/// stream.
pub struct Gpu<R: Runtime> {
    // Fields are dropped in order: plans and buffers before the runtime.
    plans: RefCell<HashMap<GemmShape, R::Plan>>,
    scratch: RefCell<Option<Buf<Gpu<R>>>>,
    /// Rotary tables by `(head_dim, theta bits)`: the number of positions
    /// and F32 `[positions, head_dim / 2]` pairs `(cos, sin)`. A table holds
    /// the positions of the longest sequence seen so far (the angle of a
    /// position does not depend on the sequence length).
    rope_tables: RefCell<HashMap<(usize, u32), (usize, Buf<Gpu<R>>)>>,
    tuning: RefCell<Tuning>,
    gemm_workspace: Buf<Gpu<R>>,
    k: Kernels<R::Function>,
    rt: Arc<R>,
}

pub fn elem_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F32 | DType::I32 => 4,
        DType::BF16 => 2,
    }
}

/// Grid size for a grid-stride loop over `n` elements.
pub fn blocks(n: usize) -> u32 {
    n.div_ceil(THREADS as usize).clamp(1, 1 << 16) as u32
}

impl<R: Runtime> Gpu<R> {
    fn check_local_attn(n: usize, p: usize, hd: usize) {
        assert!(
            (1..=16).contains(&p) && hd <= 128 && hd.is_multiple_of(2) && n.is_multiple_of(p),
            "local_attn: 1 <= patch <= 16 and an even head_dim <= 128 are required"
        );
    }

    /// Blocks of [`LOCAL_ATTN_GROUPS`] groups for one group per (patch, head).
    fn local_attn_blocks(n: usize, p: usize, h: usize) -> u32 {
        u32::try_from((n / p * h).div_ceil(LOCAL_ATTN_GROUPS as usize)).expect("local_attn: too many patches")
    }

    /// Run the product of `shape` with its plan, made on first use (and its
    /// algorithm chosen, when tuning).
    fn matmul(&self, shape: &GemmShape, alpha: f32, a: DevicePtr, b: DevicePtr, beta: f32, c: &Buf<Self>) {
        let mut plans = self.plans.borrow_mut();
        if !plans.contains_key(shape) {
            let plan = self.new_plan(shape, alpha, a, b, beta, c);
            plans.insert(*shape, plan);
        }
        let plan = &plans[shape];
        let ws = Self::addr(&self.gemm_workspace);
        self.rt.matmul(plan, alpha, a, b, beta, Self::addr(c), ws, GEMM_WORKSPACE_BYTES);
    }

    /// The plan of a new shape. When tuning, its algorithm is the recorded
    /// choice or, for a shape without one, the fastest candidate on these
    /// operands, which is then recorded.
    fn new_plan(&self, shape: &GemmShape, alpha: f32, a: DevicePtr, b: DevicePtr, beta: f32, c: &Buf<Self>) -> R::Plan {
        let mut tuning = self.tuning.borrow_mut();
        let Some(path) = tuning.path.clone() else { return self.rt.plan(shape, 1) };
        let mut plan = self.rt.plan(shape, GEMM_CANDIDATES);
        let n = R::candidates(&plan);
        let key = shape.key();
        let choice = match tuning.choices.get(&key) {
            Some(&i) if i < n => i,
            saved => {
                if let Some(i) = saved {
                    eprintln!(
                        "warning: {}: recorded algorithm {} of {} for {} does not exist; measuring again \
                         (another GPU or library version?)",
                        path.display(),
                        i,
                        n,
                        key
                    );
                }
                let i = self.fastest(&mut plan, shape, alpha, a, b, beta, c);
                tuning.choices.insert(key, i);
                if let Err(e) = Self::save_choices(&path, &tuning.choices) {
                    eprintln!("warning: {}: {} (a restarted run may choose other algorithms)", path.display(), e);
                }
                i
            }
        };
        R::choose(&mut plan, choice);
        plan
    }

    /// The fastest candidate of `plan` on these operands. A product that
    /// adds into `c` writes a scratch buffer instead; one that overwrites it
    /// may write `c`, which the real product overwrites next.
    #[allow(clippy::too_many_arguments)]
    fn fastest(
        &self,
        plan: &mut R::Plan,
        shape: &GemmShape,
        alpha: f32,
        a: DevicePtr,
        b: DevicePtr,
        beta: f32,
        c: &Buf<Self>,
    ) -> usize {
        let n = R::candidates(plan);
        if n < 2 {
            return 0;
        }
        let tmp = (beta != 0.0).then(|| {
            let t = Self::alloc_on(&self.rt, c.dtype, shape.c_extent());
            self.zero(&t);
            t
        });
        let out = tmp.as_ref().map_or(Self::addr(c), Self::addr);
        let ws = Self::addr(&self.gemm_workspace);
        let mut best = (f64::INFINITY, 0);
        for i in 0..n {
            R::choose(plan, i);
            self.rt.matmul(plan, alpha, a, b, beta, out, ws, GEMM_WORKSPACE_BYTES);
            self.sync();
            let t = Instant::now();
            for _ in 0..GEMM_TUNE_RUNS {
                self.rt.matmul(plan, alpha, a, b, beta, out, ws, GEMM_WORKSPACE_BYTES);
            }
            self.sync();
            let dt = t.elapsed().as_secs_f64();
            if dt < best.0 {
                best = (dt, i);
            }
        }
        best.1
    }

    /// Write the choices as JSON, replacing the file at once.
    fn save_choices(path: &Path, choices: &BTreeMap<String, usize>) -> Result<(), String> {
        let text = serde_json::to_string_pretty(choices).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())
    }

    /// The number of parts to split the inner dimension of `g` into, if
    /// any. Weight gradients of the token-level stack (`dW += dY^T X`: `A`
    /// transposed, `B` not, F32 output) have a small output and an inner
    /// dimension of tens of thousands of rows, and BLASLt runs them far below
    /// its speed on other products. Their parts run as one batched product
    /// into scratch, which [`Self::gemm_split`] then sums in order, so the
    /// result is deterministic. Measured on gfx1200 (hipBLASLt, ROCm 7.2) at
    /// k = 24576: 22 to 59 TFLOPS for m = 512, n = 1536, while splitting
    /// products of the other layouts made them slower.
    fn split_k(g: &Gemm<Self>) -> Option<usize> {
        let small = g.m * g.n <= SPLIT_K_MAX_OUTPUT;
        let weight_grad = g.trans_a && !g.trans_b && g.c.dtype == DType::F32;
        if g.batch != 1 || !weight_grad || !small || g.k < SPLIT_K_MIN_K || g.k < 8 * g.m.max(g.n) {
            return None;
        }
        [8, 4, 2].into_iter().find(|&p| g.k.is_multiple_of(p) && g.k / p >= SPLIT_K_MIN_PART)
    }

    /// `g` (a product that [`Self::split_k`] chose) as `parts` products over
    /// equal ranges of its inner dimension. The parts compute the product
    /// with the smaller output dimension as rows (`C^T = B^T A` when `m >
    /// n`, which has the same operand layout), the faster form in the
    /// measurements of [`Self::split_k`]; the sum writes `C` either way.
    fn gemm_split(&self, g: &Gemm<Self>, parts: usize) {
        let (m, n, kc) = (g.m, g.n, g.k / parts);
        let partial = self.scratch(parts * m * n);
        // Both operands are stored with the inner dimension as rows (A is
        // [k, m], B is [k, n]): part p starts at row p * kc of each.
        let (sa, sb) = (kc * g.lda, kc * g.ldb);
        let transposed = m > n;
        let p = if transposed {
            Gemm::new(true, false, n, m, kc, g.alpha, g.b, g.a, 0.0, &partial).strided(
                parts,
                (g.ldb, sb),
                (g.lda, sa),
                (m, m * n),
            )
        } else {
            Gemm::new(true, false, m, n, kc, g.alpha, g.a, g.b, 0.0, &partial).strided(
                parts,
                (g.lda, sa),
                (g.ldb, sb),
                (n, m * n),
            )
        };
        p.validate();
        self.matmul(&GemmShape::of(&p), p.alpha, Self::addr(p.a), Self::addr(p.b), 0.0, &partial);
        let args = Args::new().ptr(Self::addr(&partial)).ptr(Self::addr(g.c));
        if transposed {
            self.launch(
                self.k.sum_parts_t,
                (m.div_ceil(32) as u32, n.div_ceil(32) as u32, 1),
                THREADS,
                args.i32(m).i32(n).i64(g.ldc).i32(parts).f32(g.beta),
            );
        } else {
            self.launch(
                self.k.sum_parts,
                (blocks(m * n), 1, 1),
                THREADS,
                args.i64(m).i32(n).i64(g.ldc).i32(parts).f32(g.beta),
            );
        }
    }

    /// A rotary table for `head_dim` and `theta` with at least `positions`
    /// positions, made or extended on first use. The angles are computed
    /// exactly as the CPU reference computes them (f32 `powf`, product,
    /// `sin_cos`).
    fn rope_table(&self, positions: usize, head_dim: usize, theta: f32) -> Buf<Self> {
        let key = (head_dim, theta.to_bits());
        if let Some((n, t)) = self.rope_tables.borrow().get(&key)
            && *n >= positions
        {
            return t.clone();
        }
        let half = head_dim / 2;
        let mut v = Vec::with_capacity(positions * half * 2);
        for pos in 0..positions {
            for i in 0..half {
                let freq = theta.powf(-2.0 * i as f32 / head_dim as f32);
                let (s, c) = (pos as f32 * freq).sin_cos();
                v.push(c);
                v.push(s);
            }
        }
        let t = Self::alloc_on(&self.rt, DType::F32, v.len());
        self.write(&t, Host::F32(&v));
        // A replaced table is freed when queued kernels no longer use it.
        self.rope_tables.borrow_mut().insert(key, (positions, t.clone()));
        t
    }

    /// Open device `device` on the calling thread.
    pub fn new(device: i32) -> Self {
        let rt = Arc::new(R::open(device));
        let k = Kernels::load(&*rt);
        let gemm_workspace = Self::alloc_on(&rt, DType::BF16, GEMM_WORKSPACE_BYTES / 2);
        Gpu {
            plans: RefCell::new(HashMap::new()),
            scratch: RefCell::new(None),
            rope_tables: RefCell::new(HashMap::new()),
            tuning: RefCell::new(Tuning::default()),
            gemm_workspace,
            k,
            rt,
        }
    }

    /// The runtime, for runtime-specific operations.
    pub fn runtime(&self) -> &R {
        &self.rt
    }

    fn alloc_on(rt: &Arc<R>, dtype: DType, len: usize) -> Buf<Gpu<R>> {
        let bytes = len * elem_bytes(dtype);
        let ptr = if bytes > 0 { rt.malloc(bytes) } else { 0 };
        Buf { mem: Arc::new(DeviceMem { ptr, bytes, rt: rt.clone() }), offset: 0, len, dtype }
    }

    /// The device address of the first element of a view.
    pub fn addr(buf: &Buf<Self>) -> DevicePtr {
        let off = buf.offset * elem_bytes(buf.dtype);
        debug_assert!(off + buf.len * elem_bytes(buf.dtype) <= buf.mem.bytes);
        buf.mem.ptr + off as u64
    }

    /// Launch a kernel of this backend; an empty grid launches nothing. The
    /// caller passes the kernel's parameters in order.
    pub(crate) fn launch(&self, f: R::Function, grid: (u32, u32, u32), block: u32, args: Args) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return;
        }
        let mut slots = args.slots;
        // SAFETY: kernels come from the loaded module; every call site passes
        // the parameters of its kernel (checked by the parity tests).
        unsafe { self.rt.launch(f, grid, block, &mut slots) };
    }

    /// F32 scratch of at least `len` elements for reductions and runtime
    /// work. The contents are undefined; one user at a time. [`Backend::gemm`]
    /// may use it (split-K), so a caller must not pass a view of the scratch
    /// to a product that [`Self::split_k`] would split.
    pub fn scratch(&self, len: usize) -> Buf<Self> {
        let mut s = self.scratch.borrow_mut();
        if s.as_ref().is_none_or(|b| b.len < len) {
            // The old scratch may still be in use by queued kernels.
            self.sync();
            *s = Some(Self::alloc_on(&self.rt, DType::F32, len.next_power_of_two()));
        }
        s.as_ref().unwrap().slice(0, len)
    }

    /// Scratch as an F32 view of `f32_len` elements followed by a BF16 view
    /// of `bf16_len` elements (same rules as [`Self::scratch`]). Device
    /// memory is byte-addressed, so both views of one allocation are valid.
    pub fn scratch_pair(&self, f32_len: usize, bf16_len: usize) -> (Buf<Self>, Buf<Self>) {
        // The BF16 part starts on a 16-byte boundary.
        let f32_words = f32_len.div_ceil(4) * 4;
        let all = self.scratch(f32_words + bf16_len.div_ceil(2));
        let f = all.slice(0, f32_len);
        let b = Buf { mem: all.mem.clone(), offset: (all.offset + f32_words) * 2, len: bf16_len, dtype: DType::BF16 };
        (f, b)
    }
}

impl<R: Runtime> Backend for Gpu<R> {
    type Mem = DeviceMem<R>;

    fn open(device: i32) -> Self {
        Self::new(device)
    }

    fn name(&self) -> String {
        self.rt.name()
    }

    fn alloc(&self, dtype: DType, len: usize) -> Buf<Self> {
        Self::alloc_on(&self.rt, dtype, len)
    }

    fn write(&self, dst: &Buf<Self>, src: Host) {
        assert_eq!(dst.len, src.len(), "write: length mismatch");
        if let (DType::BF16, Host::F32(s)) = (dst.dtype, &src) {
            let bits: Vec<u16> = s.iter().map(|&v| crate::util::Bf16::from_f32(v)).collect();
            return self.write(dst, Host::BF16(&bits));
        }
        let (ptr, bytes) = match (dst.dtype, &src) {
            (DType::F32, Host::F32(s)) => (s.as_ptr() as *const u8, s.len() * 4),
            (DType::BF16, Host::BF16(s)) => (s.as_ptr() as *const u8, s.len() * 2),
            (DType::I32, Host::I32(s)) => (s.as_ptr() as *const u8, s.len() * 4),
            _ => panic!("write: type mismatch ({})", dst.dtype.name()),
        };
        if bytes == 0 {
            return;
        }
        // SAFETY: `src` is valid for `bytes` bytes and outlives the copy
        // (the sync below waits for it); `dst` is checked by its length.
        unsafe { self.rt.copy_to_device(Self::addr(dst), ptr, bytes) };
        self.sync();
    }

    fn read_f32(&self, src: &Buf<Self>, dst: &mut [f32]) {
        assert_eq!(src.len, dst.len(), "read_f32: length mismatch");
        if dst.is_empty() {
            return;
        }
        match src.dtype {
            DType::F32 => {
                // SAFETY: `dst` holds `src.len` f32 values; the sync waits.
                unsafe { self.rt.copy_to_host(dst.as_mut_ptr() as *mut u8, Self::addr(src), dst.len() * 4) };
                self.sync();
            }
            DType::BF16 => {
                let mut bits = vec![0u16; dst.len()];
                // SAFETY: as above, for `bits`.
                unsafe { self.rt.copy_to_host(bits.as_mut_ptr() as *mut u8, Self::addr(src), bits.len() * 2) };
                self.sync();
                for (d, b) in dst.iter_mut().zip(bits) {
                    *d = f32::from_bits((b as u32) << 16);
                }
            }
            DType::I32 => panic!("read_f32 of an I32 buffer"),
        }
    }

    fn read_bf16(&self, src: &Buf<Self>, dst: &mut [u16]) {
        assert!(src.dtype == DType::BF16 && src.len == dst.len(), "read_bf16: bad operands");
        if dst.is_empty() {
            return;
        }
        // SAFETY: `dst` holds `src.len` BF16 values; the sync waits.
        unsafe { self.rt.copy_to_host(dst.as_mut_ptr() as *mut u8, Self::addr(src), dst.len() * 2) };
        self.sync();
    }

    fn read_i32(&self, src: &Buf<Self>, dst: &mut [i32]) {
        assert_eq!(src.dtype, DType::I32, "read_i32: type mismatch");
        assert_eq!(src.len, dst.len(), "read_i32: length mismatch");
        if dst.is_empty() {
            return;
        }
        // SAFETY: `dst` holds `src.len` i32 values; the sync waits.
        unsafe { self.rt.copy_to_host(dst.as_mut_ptr() as *mut u8, Self::addr(src), dst.len() * 4) };
        self.sync();
    }

    fn zero(&self, dst: &Buf<Self>) {
        if dst.len > 0 {
            self.rt.zero(Self::addr(dst), dst.len * elem_bytes(dst.dtype));
        }
    }

    fn copy(&self, src: &Buf<Self>, dst: &Buf<Self>) {
        assert_eq!(src.dtype, dst.dtype, "copy: type mismatch");
        assert_eq!(src.len, dst.len, "copy: length mismatch");
        if src.len > 0 {
            self.rt.copy_on_device(Self::addr(dst), Self::addr(src), src.len * elem_bytes(src.dtype));
        }
    }

    fn sync(&self) {
        self.rt.sync();
    }

    fn memory_info(&self) -> Option<(usize, usize)> {
        Some(self.rt.memory_info())
    }

    fn tune_gemm(&self, path: &Path) -> Result<(), String> {
        let choices = match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {}", path.display(), e))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(e) => return Err(format!("{}: {}", path.display(), e)),
        };
        // Plans made so far keep the library's first candidate.
        *self.tuning.borrow_mut() = Tuning { path: Some(path.to_path_buf()), choices };
        Ok(())
    }

    fn gemm(&self, g: &Gemm<Self>) {
        g.validate();
        if g.m == 0 || g.n == 0 || g.batch == 0 {
            return;
        }
        if g.k == 0 {
            panic!("gemm with k = 0 is not supported");
        }
        if let Some(parts) = Self::split_k(g) {
            return self.gemm_split(g, parts);
        }
        self.matmul(&GemmShape::of(g), g.alpha, Self::addr(g.a), Self::addr(g.b), g.beta, g.c);
    }

    fn to_bf16(&self, src: &Buf<Self>, dst: &Buf<Self>) {
        assert!(src.dtype == DType::F32 && dst.dtype == DType::BF16 && src.len == dst.len, "to_bf16: bad operands");
        let n = src.len;
        self.launch(
            self.k.to_bf16,
            (blocks(n), 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(src)).ptr(Self::addr(dst)).i64(n),
        );
    }

    fn add(&self, src: &Buf<Self>, dst: &Buf<Self>) {
        assert!(src.dtype == DType::F32 && dst.dtype == DType::F32 && src.len == dst.len, "add: bad operands");
        let n = src.len;
        self.launch(
            self.k.add_f32,
            (blocks(n), 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(src)).ptr(Self::addr(dst)).i64(n),
        );
    }

    fn sum_squares(&self, x: &Buf<Self>) -> f64 {
        assert_eq!(x.dtype, DType::F32, "sum_squares: F32 buffer expected");
        let n = x.len;
        if n == 0 {
            return 0.0;
        }
        let parts = n.div_ceil(SUMSQ_CHUNK);
        assert!(parts < 1 << 31, "sum_squares: buffer too large");
        let partial = self.scratch(parts);
        self.launch(
            self.k.sum_squares,
            (parts as u32, 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(x)).ptr(Self::addr(&partial)).i64(n).i32(SUMSQ_CHUNK),
        );
        let mut p = vec![0.0f32; parts];
        self.read_f32(&partial, &mut p);
        p.iter().map(|&v| v as f64).sum()
    }

    fn adamw(&self, p: &Buf<Self>, m: &Buf<Self>, v: &Buf<Self>, g: &Buf<Self>, w: &Buf<Self>, u: &AdamWStep) {
        let n = p.len;
        assert!([p, m, v, g].iter().all(|b| b.dtype == DType::F32 && b.len == n), "adamw: bad operands");
        assert!(w.dtype == DType::BF16 && w.len == n, "adamw: bad operands");
        self.launch(
            self.k.adamw,
            (blocks(n), 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(p))
                .ptr(Self::addr(m))
                .ptr(Self::addr(v))
                .ptr(Self::addr(g))
                .ptr(Self::addr(w))
                .i64(n)
                .f32(u.clip)
                .f32(u.beta1)
                .f32(u.beta2)
                .f32(u.step)
                .f32(u.bc2_sqrt)
                .f32(u.eps)
                .f32(u.decay),
        );
    }

    fn nesterov(&self, m: &Buf<Self>, g: &Buf<Self>, u: &Buf<Self>, s: &NesterovStep) {
        let n = m.len;
        assert!([m, g, u].iter().all(|b| b.dtype == DType::F32 && b.len == n), "nesterov: bad operands");
        self.launch(
            self.k.nesterov,
            (blocks(n), 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(m)).ptr(Self::addr(g)).ptr(Self::addr(u)).i64(n).f32(s.clip).f32(s.beta),
        );
    }

    fn normalize(&self, x: &Buf<Self>, y: &Buf<Self>, batch: usize, eps: f32) {
        assert!(x.dtype == DType::F32 && y.dtype == DType::BF16 && x.len == y.len, "normalize: bad operands");
        assert!(batch > 0 && x.len.is_multiple_of(batch), "normalize: length is not a multiple of batch");
        assert!(batch < 1 << 16, "normalize: batch too large");
        let n = x.len / batch;
        if n == 0 {
            return;
        }
        let parts = n.div_ceil(SUMSQ_CHUNK);
        assert!(parts < 1 << 31, "normalize: vectors too long");
        let partial = self.scratch(parts * batch);
        self.launch(
            self.k.sum_squares_batch,
            (parts as u32, batch as u32, 1),
            THREADS,
            Args::new().ptr(Self::addr(x)).ptr(Self::addr(&partial)).i64(n).i32(SUMSQ_CHUNK).i32(parts),
        );
        self.launch(
            self.k.normalize,
            (blocks(n), batch as u32, 1),
            THREADS,
            Args::new().ptr(Self::addr(x)).ptr(Self::addr(&partial)).ptr(Self::addr(y)).i64(n).i32(parts).f32(eps),
        );
    }

    fn normalize_rows(&self, o: &Buf<Self>, v: &Buf<Self>, batch: usize, rows: usize, cols: usize, s: &RowNormStep) {
        assert!(o.dtype == DType::BF16 && v.dtype == DType::F32, "normalize_rows: bad operands");
        assert!(o.len == batch * rows * cols && v.len == batch * rows, "normalize_rows: bad lengths");
        // Grid limits: rows * THREADS and batch.
        assert!(batch < 1 << 16 && rows < 1 << 24 && cols < 1 << 31, "normalize_rows: too large");
        if o.len == 0 {
            return;
        }
        let k = batch * rows;
        let all = self.scratch(2 * k + batch);
        let (d, t, den) = (all.slice(0, k), all.slice(k, k), all.slice(2 * k, batch));
        self.launch(
            self.k.row_stats,
            (rows as u32, batch as u32, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(o))
                .ptr(Self::addr(v))
                .ptr(Self::addr(&d))
                .ptr(Self::addr(&t))
                .i32(cols)
                .f32(s.beta)
                .f32(s.eps),
        );
        self.launch(
            self.k.row_total,
            (batch as u32, 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(&t)).ptr(Self::addr(&den)).i32(rows).i32(cols).f32(s.eps),
        );
        self.launch(
            self.k.row_scale,
            (blocks(rows * cols), batch as u32, 1),
            THREADS,
            Args::new().ptr(Self::addr(o)).ptr(Self::addr(&d)).ptr(Self::addr(&den)).i32(rows).i32(cols),
        );
    }

    fn descend(&self, p: &Buf<Self>, d: &Buf<Self>, w: &Buf<Self>, s: &DescentStep) {
        let n = p.len;
        assert!(p.dtype == DType::F32 && p.len == n, "descend: bad operands");
        assert!(d.dtype == DType::BF16 && w.dtype == DType::BF16 && d.len == n && w.len == n, "descend: bad operands");
        self.launch(
            self.k.descend,
            (blocks(n), 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(p)).ptr(Self::addr(d)).ptr(Self::addr(w)).i64(n).f32(s.step).f32(s.decay),
        );
    }

    fn embedding(&self, ids: &Buf<Self>, table: &Buf<Self>, out: &Buf<Self>, n: usize, e: usize, accumulate: bool) {
        assert!(ids.dtype == DType::I32 && ids.len >= n && out.len >= n * e && table.dtype == DType::BF16);
        assert_eq!(table.len % e, 0);
        self.launch(
            self.k.embedding,
            (n as u32, 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(ids))
                .ptr(Self::addr(table))
                .ptr(Self::addr(out))
                .i64(n)
                .i32(e)
                .i32(accumulate as usize),
        );
    }

    fn embedding_bwd(&self, ids: &Buf<Self>, dout: &Buf<Self>, dtable: &Buf<Self>, n: usize, e: usize, vocab: usize) {
        assert!(ids.len >= n && dout.dtype == DType::F32 && dout.len >= n * e);
        assert!(dtable.dtype == DType::F32 && dtable.len >= vocab * e);
        assert!(vocab <= EMBED_MAX_VOCAB, "embedding_bwd: at most {} rows in the table", EMBED_MAX_VOCAB);
        if n == 0 {
            return;
        }
        // Integer scratch: counts and starts [chunks, vocab], offsets, sorted rows.
        let chunks = n.div_ceil(EMBED_CHUNK);
        let words = 2 * chunks * vocab + (vocab + 1) + n;
        let f = self.scratch(words);
        let ints = Buf { mem: f.mem.clone(), offset: f.offset, len: words, dtype: DType::I32 };
        let counts = ints.slice(0, chunks * vocab);
        let starts = ints.slice(chunks * vocab, chunks * vocab);
        let offsets = ints.slice(2 * chunks * vocab, vocab + 1);
        let sorted = ints.slice(2 * chunks * vocab + vocab + 1, n);
        let grid = (chunks as u32, 1, 1);
        let block = EMBED_CHUNK as u32;
        self.launch(
            self.k.embed_count,
            grid,
            block,
            Args::new().ptr(Self::addr(ids)).ptr(Self::addr(&counts)).i64(n).i32(vocab),
        );
        self.launch(
            self.k.embed_scan,
            (1, 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(&counts))
                .ptr(Self::addr(&starts))
                .ptr(Self::addr(&offsets))
                .i32(chunks)
                .i32(vocab),
        );
        self.launch(
            self.k.embed_scatter,
            grid,
            block,
            Args::new().ptr(Self::addr(ids)).ptr(Self::addr(&starts)).ptr(Self::addr(&sorted)).i64(n).i32(vocab),
        );
        self.launch(
            self.k.embed_sum,
            (vocab as u32, e.div_ceil(THREADS as usize) as u32, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(&sorted))
                .ptr(Self::addr(&offsets))
                .ptr(Self::addr(dout))
                .ptr(Self::addr(dtable))
                .i32(e),
        );
    }

    fn rmsnorm(&self, x: &Buf<Self>, w: &Buf<Self>, y: &Buf<Self>, rstd: &Buf<Self>, rows: usize, d: usize, eps: f32) {
        assert!(x.len >= rows * d && y.len >= rows * d && w.len >= d && rstd.len >= rows);
        self.launch(
            self.k.rmsnorm,
            (rows as u32, 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(x))
                .ptr(Self::addr(w))
                .ptr(Self::addr(y))
                .ptr(Self::addr(rstd))
                .i64(rows)
                .i32(d)
                .f32(eps),
        );
    }

    fn rmsnorm_bwd(
        &self,
        dy: &Buf<Self>,
        x: &Buf<Self>,
        w: &Buf<Self>,
        rstd: &Buf<Self>,
        dx: &Buf<Self>,
        dw: &Buf<Self>,
        rows: usize,
        d: usize,
    ) {
        assert!(dy.dtype == DType::F32 && dx.dtype == DType::F32 && dw.dtype == DType::F32);
        assert!(dy.len >= rows * d && x.len >= rows * d && dx.len >= rows * d && dw.len >= d);
        self.launch(
            self.k.rmsnorm_bwd_dx,
            (rows as u32, 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(dy))
                .ptr(Self::addr(x))
                .ptr(Self::addr(w))
                .ptr(Self::addr(rstd))
                .ptr(Self::addr(dx))
                .i64(rows)
                .i32(d),
        );
        let parts = rows.div_ceil(REDUCE_CHUNK);
        let partial = self.scratch(parts * d);
        self.launch(
            self.k.rmsnorm_bwd_dw,
            (d.div_ceil(THREADS as usize) as u32, parts as u32, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(dy))
                .ptr(Self::addr(x))
                .ptr(Self::addr(rstd))
                .ptr(Self::addr(&partial))
                .i64(rows)
                .i32(d)
                .i32(REDUCE_CHUNK),
        );
        self.launch(
            self.k.reduce_rows_add,
            (d.div_ceil(THREADS as usize) as u32, 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(&partial)).ptr(Self::addr(dw)).i32(parts).i32(d),
        );
    }

    fn rope(
        &self,
        x: &Buf<Self>,
        rows: usize,
        row_stride: usize,
        heads: usize,
        head_dim: usize,
        pos_mod: usize,
        theta: f32,
        inverse: bool,
    ) {
        assert!(head_dim.is_multiple_of(2) && heads * head_dim <= row_stride && x.len >= rows * row_stride);
        assert!(pos_mod > 0, "rope: pos_mod must be positive");
        let table = self.rope_table(pos_mod, head_dim, theta);
        self.launch(
            self.k.rope,
            (rows as u32, 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(x))
                .ptr(Self::addr(&table))
                .i64(rows)
                .i64(row_stride)
                .i32(heads)
                .i32(head_dim)
                .i32(pos_mod)
                .i32(inverse as usize),
        );
    }

    fn rows_heads(
        &self,
        rows: &Buf<Self>,
        col: usize,
        row_stride: usize,
        heads: &Buf<Self>,
        b: usize,
        s: usize,
        h: usize,
        hd: usize,
        dir: Permute,
    ) {
        assert!(rows.len >= b * s * row_stride && heads.len >= b * s * h * hd && col + h * hd <= row_stride);
        self.launch(
            self.k.rows_heads,
            ((b * s) as u32, 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(rows))
                .i64(col)
                .i64(row_stride)
                .ptr(Self::addr(heads))
                .i32(b)
                .i32(s)
                .i32(h)
                .i32(hd)
                .i32((dir == Permute::ToHeads) as usize),
        );
    }

    fn attention(
        &self,
        q: &Buf<Self>,
        k: &Buf<Self>,
        v: &Buf<Self>,
        o: &Buf<Self>,
        lse: &Buf<Self>,
        heads: usize,
        s: usize,
        hd: usize,
        scale: f32,
    ) {
        let n = heads * s * hd;
        assert!(q.len >= n && k.len >= n && v.len >= n && o.len >= n && lse.len >= heads * s);
        assert!(lse.dtype == DType::F32 && [q, k, v, o].iter().all(|b| b.dtype == DType::BF16));
        R::attention(self, q, k, v, o, lse, heads, s, hd, scale);
    }

    fn attention_bwd(
        &self,
        q: &Buf<Self>,
        k: &Buf<Self>,
        v: &Buf<Self>,
        o: &Buf<Self>,
        dout: &Buf<Self>,
        lse: &Buf<Self>,
        delta: &Buf<Self>,
        dq: &Buf<Self>,
        dk: &Buf<Self>,
        dv: &Buf<Self>,
        heads: usize,
        s: usize,
        hd: usize,
        scale: f32,
    ) {
        let n = heads * s * hd;
        assert!(dout.len >= n && dq.len >= n && dk.len >= n && dv.len >= n && delta.len >= heads * s);
        assert!(delta.dtype == DType::F32 && [dout, dq, dk, dv].iter().all(|b| b.dtype == DType::BF16));
        self.launch(
            self.k.attn_delta,
            ((heads * s) as u32, 1, 1),
            32,
            Args::new().ptr(Self::addr(o)).ptr(Self::addr(dout)).ptr(Self::addr(delta)).i64(heads * s).i32(hd),
        );
        R::attention_bwd(self, q, k, v, dout, lse, delta, dq, dk, dv, heads, s, hd, scale);
    }

    fn local_attn(&self, qkv: &Buf<Self>, out: &Buf<Self>, n: usize, p: usize, h: usize, hd: usize, scale: f32) {
        Self::check_local_attn(n, p, hd);
        assert!(qkv.len >= n * 3 * h * hd && out.len >= n * h * hd);
        self.launch(
            self.k.local_attn[p - 1],
            (Self::local_attn_blocks(n, p, h), 1, 1),
            LOCAL_ATTN_GROUPS * 32,
            Args::new().ptr(Self::addr(qkv)).ptr(Self::addr(out)).i64(n).i32(h).i32(hd).f32(scale),
        );
    }

    fn local_attn_bwd(
        &self,
        qkv: &Buf<Self>,
        dout: &Buf<Self>,
        dqkv: &Buf<Self>,
        n: usize,
        p: usize,
        h: usize,
        hd: usize,
        scale: f32,
    ) {
        Self::check_local_attn(n, p, hd);
        assert!(qkv.len >= n * 3 * h * hd && dout.len >= n * h * hd && dqkv.len >= n * 3 * h * hd);
        self.launch(
            self.k.local_attn_bwd[p - 1],
            (Self::local_attn_blocks(n, p, h), 1, 1),
            LOCAL_ATTN_GROUPS * 32,
            Args::new()
                .ptr(Self::addr(qkv))
                .ptr(Self::addr(dout))
                .ptr(Self::addr(dqkv))
                .i64(n)
                .i32(h)
                .i32(hd)
                .f32(scale),
        );
    }

    fn swiglu(&self, hx: &Buf<Self>, a: &Buf<Self>, m: usize, f: usize) {
        assert!(hx.len >= m * 2 * f && a.len >= m * f);
        self.launch(
            self.k.swiglu,
            (blocks(m * f), 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(hx)).ptr(Self::addr(a)).i64(m).i32(f),
        );
    }

    fn swiglu_bwd(&self, hx: &Buf<Self>, da: &Buf<Self>, dh: &Buf<Self>, m: usize, f: usize) {
        assert!(hx.len >= m * 2 * f && da.len >= m * f && dh.len >= m * 2 * f);
        self.launch(
            self.k.swiglu_bwd,
            (blocks(m * f), 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(hx)).ptr(Self::addr(da)).ptr(Self::addr(dh)).i64(m).i32(f),
        );
    }

    fn cross_entropy(
        &self,
        logits: &Buf<Self>,
        targets: &Buf<Self>,
        weight: &Buf<Self>,
        loss: &Buf<Self>,
        dlogits: &Buf<Self>,
        n: usize,
        v: usize,
    ) {
        assert!(logits.dtype == DType::F32 && logits.len >= n * v && dlogits.len >= n * v);
        assert!(targets.len >= n && weight.len >= n && loss.len >= n);
        self.launch(
            self.k.cross_entropy,
            (n as u32, 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(logits))
                .ptr(Self::addr(targets))
                .ptr(Self::addr(weight))
                .ptr(Self::addr(loss))
                .ptr(Self::addr(dlogits))
                .i64(n)
                .i32(v),
        );
    }

    fn router(
        &self,
        logits: &Buf<Self>,
        bias: &Buf<Self>,
        scores: &Buf<Self>,
        idx: &Buf<Self>,
        gate: &Buf<Self>,
        t: usize,
        e: usize,
        k: usize,
    ) {
        assert!(e <= 256 && k <= e, "router: at most 256 experts");
        assert!(t <= (1 << 16) * THREADS as usize, "router: too many tokens for one call");
        assert!(logits.len >= t * e && scores.len >= t * e && idx.len >= t * k && gate.len >= t * k && bias.len >= e);
        self.launch(
            self.k.router,
            (blocks(t), 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(logits))
                .ptr(Self::addr(bias))
                .ptr(Self::addr(scores))
                .ptr(Self::addr(idx))
                .ptr(Self::addr(gate))
                .i64(t)
                .i32(e)
                .i32(k),
        );
    }

    fn router_bwd(
        &self,
        dgate: &Buf<Self>,
        gate: &Buf<Self>,
        scores: &Buf<Self>,
        idx: &Buf<Self>,
        aux: Option<&Buf<Self>>,
        dlogits: &Buf<Self>,
        t: usize,
        e: usize,
        k: usize,
    ) {
        assert!(dlogits.dtype == DType::BF16 && dlogits.len >= t * e);
        assert!(t <= (1 << 16) * THREADS as usize, "router_bwd: too many tokens for one call");
        assert!(aux.is_none_or(|a| a.dtype == DType::F32 && a.len >= e));
        let args =
            Args::new().ptr(Self::addr(dgate)).ptr(Self::addr(gate)).ptr(Self::addr(scores)).ptr(Self::addr(idx));
        let args = match aux {
            Some(a) => args.ptr(Self::addr(a)),
            None => args.null(),
        };
        self.launch(self.k.router_bwd, (blocks(t), 1, 1), THREADS, args.ptr(Self::addr(dlogits)).i64(t).i32(e).i32(k));
    }

    fn gather(&self, src: &Buf<Self>, rows: &Buf<Self>, dst: &Buf<Self>, m: usize, d: usize) {
        assert!(rows.len >= m && dst.len >= m * d && src.dtype == DType::BF16 && dst.dtype == DType::BF16);
        self.launch(
            self.k.gather,
            (m as u32, 1, 1),
            THREADS,
            Args::new().ptr(Self::addr(src)).ptr(Self::addr(rows)).ptr(Self::addr(dst)).i64(m).i32(d),
        );
    }

    fn combine(
        &self,
        y: &Buf<Self>,
        pos: &Buf<Self>,
        w: Option<&Buf<Self>>,
        out: &Buf<Self>,
        tokens: usize,
        k: usize,
        d: usize,
    ) {
        assert_eq!(y.dtype, out.dtype, "combine: y and out must have the same type");
        assert!(pos.len >= tokens * k && out.len >= tokens * d);
        let f = match out.dtype {
            DType::BF16 => self.k.combine_bf16,
            DType::F32 => self.k.combine_f32,
            DType::I32 => panic!("combine: I32 is not supported"),
        };
        let args = Args::new().ptr(Self::addr(y)).ptr(Self::addr(pos));
        let args = match w {
            Some(w) => args.ptr(Self::addr(w)),
            None => args.null(),
        };
        self.launch(f, (tokens as u32, 1, 1), THREADS, args.ptr(Self::addr(out)).i64(tokens).i32(k).i32(d));
    }

    fn combine_bwd(
        &self,
        dout: &Buf<Self>,
        y: &Buf<Self>,
        pos: &Buf<Self>,
        w: &Buf<Self>,
        dy: &Buf<Self>,
        dw: &Buf<Self>,
        tokens: usize,
        k: usize,
        d: usize,
    ) {
        assert!(dout.dtype == DType::F32 && y.dtype == DType::BF16 && dy.dtype == DType::BF16);
        assert!(dout.len >= tokens * d && dw.len >= tokens * k);
        self.launch(
            self.k.combine_bwd,
            (tokens as u32, 1, 1),
            THREADS,
            Args::new()
                .ptr(Self::addr(dout))
                .ptr(Self::addr(y))
                .ptr(Self::addr(pos))
                .ptr(Self::addr(w))
                .ptr(Self::addr(dy))
                .ptr(Self::addr(dw))
                .i64(tokens)
                .i32(k)
                .i32(d),
        );
    }
}
