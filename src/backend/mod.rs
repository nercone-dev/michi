//! Compute backends.
//!
//! The model is written once against the [`Backend`] trait. Every backend
//! implements the same small set of primitive operations with the same
//! semantics. [`cpu::Cpu`] is the reference implementation: it is simple,
//! exact (it keeps BF16 buffers in f32), and is used by the tests to check
//! the other backends.
//!
//! All matrices are row-major. Shapes are given in elements.

pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(any(feature = "hip", feature = "cuda"))]
pub mod gpu;
#[cfg(feature = "hip")]
pub mod hip;

use std::sync::Arc;

/// Element type of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    BF16,
    I32,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::BF16 => "BF16",
            DType::I32 => "I32",
        }
    }
}

/// A typed view into backend memory. Cloning a `Buf` clones the view, not the
/// memory. Views of the same allocation may alias; operations document which
/// arguments may alias.
pub struct Buf<B: Backend> {
    pub(crate) mem: Arc<B::Mem>,
    pub(crate) offset: usize,
    pub(crate) len: usize,
    pub(crate) dtype: DType,
}

impl<B: Backend> Clone for Buf<B> {
    fn clone(&self) -> Self {
        Buf { mem: self.mem.clone(), offset: self.offset, len: self.len, dtype: self.dtype }
    }
}

impl<B: Backend> Buf<B> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// A view of `len` elements starting at element `offset` of this view.
    pub fn slice(&self, offset: usize, len: usize) -> Self {
        assert!(offset + len <= self.len, "slice {}+{} out of bounds {}", offset, len, self.len);
        Buf { mem: self.mem.clone(), offset: self.offset + offset, len, dtype: self.dtype }
    }

    /// Whether two views start at the same element of the same allocation.
    pub fn same_start(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.mem, &other.mem) && self.offset == other.offset
    }
}

/// Host data to write into a buffer.
pub enum Host<'a> {
    F32(&'a [f32]),
    /// Raw BF16 bit patterns.
    BF16(&'a [u16]),
    I32(&'a [i32]),
}

impl Host<'_> {
    pub fn len(&self) -> usize {
        match self {
            Host::F32(s) => s.len(),
            Host::BF16(s) => s.len(),
            Host::I32(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `C = alpha * op(A) * op(B) + beta * C` for `batch` independent matrices.
///
/// `op(A)` is `m x k`, `op(B)` is `k x n`, `C` is `m x n`. `A` and `B` are
/// BF16, `C` is BF16 or F32 and accumulation is in F32. When `beta == 0`,
/// the previous contents of `C` are ignored (they may be NaN).
/// Matrix `i` of the batch starts at element `i * stride_*` of each view.
/// `C` must not alias `A` or `B`.
pub struct Gemm<'a, B: Backend> {
    pub trans_a: bool,
    pub trans_b: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub alpha: f32,
    pub a: &'a Buf<B>,
    pub lda: usize,
    pub stride_a: usize,
    pub b: &'a Buf<B>,
    pub ldb: usize,
    pub stride_b: usize,
    pub beta: f32,
    pub c: &'a Buf<B>,
    pub ldc: usize,
    pub stride_c: usize,
    pub batch: usize,
}

impl<'a, B: Backend> Gemm<'a, B> {
    /// `C[m x n] = alpha * op(A) * op(B) + beta * C` with packed leading
    /// dimensions and a batch of one.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &'a Buf<B>,
        b: &'a Buf<B>,
        beta: f32,
        c: &'a Buf<B>,
    ) -> Self {
        let lda = if trans_a { m } else { k };
        let ldb = if trans_b { k } else { n };
        Gemm {
            trans_a,
            trans_b,
            m,
            n,
            k,
            alpha,
            a,
            lda,
            stride_a: 0,
            b,
            ldb,
            stride_b: 0,
            beta,
            c,
            ldc: n,
            stride_c: 0,
            batch: 1,
        }
    }

    /// The same product over `batch` matrices with the given leading
    /// dimensions and strides (`(ld, stride)` for A, B and C).
    pub fn strided(self, batch: usize, a: (usize, usize), b: (usize, usize), c: (usize, usize)) -> Self {
        Gemm { lda: a.0, stride_a: a.1, ldb: b.0, stride_b: b.1, ldc: c.0, stride_c: c.1, batch, ..self }
    }

    /// Number of elements of `A`, `B` and `C` the operation touches.
    pub fn extents(&self) -> (usize, usize, usize) {
        let (ar, ac) = if self.trans_a { (self.k, self.m) } else { (self.m, self.k) };
        let (br, bc) = if self.trans_b { (self.n, self.k) } else { (self.k, self.n) };
        let last = self.batch.saturating_sub(1);
        let ext = |rows: usize, cols: usize, ld: usize, stride: usize| {
            if rows == 0 || cols == 0 { 0 } else { last * stride + (rows - 1) * ld + cols }
        };
        (
            ext(ar, ac, self.lda, self.stride_a),
            ext(br, bc, self.ldb, self.stride_b),
            ext(self.m, self.n, self.ldc, self.stride_c),
        )
    }

    pub(crate) fn validate(&self) {
        assert_eq!(self.a.dtype, DType::BF16, "gemm: A must be BF16");
        assert_eq!(self.b.dtype, DType::BF16, "gemm: B must be BF16");
        assert!(matches!(self.c.dtype, DType::BF16 | DType::F32), "gemm: C must be BF16 or F32");
        let (a, b, c) = self.extents();
        assert!(a <= self.a.len && b <= self.b.len && c <= self.c.len, "gemm: operand out of bounds");
        let ac = if self.trans_a { self.m } else { self.k };
        let bc = if self.trans_b { self.k } else { self.n };
        assert!(self.lda >= ac && self.ldb >= bc && self.ldc >= self.n, "gemm: leading dimension too small");
    }
}

/// Constants of one AdamW update ([`Backend::adamw`]). For each element:
///
/// ```text
/// g' = clip * g
/// m  = beta1 * m + (1 - beta1) * g'
/// v  = beta2 * v + (1 - beta2) * g'^2
/// p -= decay * p
/// p -= step * m / (sqrt(v) / bc2_sqrt + eps)
/// w  = bf16(p)
/// ```
///
/// `step` is `lr / (1 - beta1^t)`, `bc2_sqrt` is `sqrt(1 - beta2^t)` and
/// `decay` is `lr * weight_decay` (0 for elements without weight decay).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWStep {
    pub clip: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub step: f32,
    pub bc2_sqrt: f32,
    pub eps: f32,
    pub decay: f32,
}

impl AdamWStep {
    /// The update of one element; returns the new `(p, m, v)`. Every backend
    /// computes exactly these operations in this order.
    #[inline]
    pub fn apply(&self, p: f32, m: f32, v: f32, g: f32) -> (f32, f32, f32) {
        let g = g * self.clip;
        let m = self.beta1 * m + (1.0 - self.beta1) * g;
        let v = self.beta2 * v + (1.0 - self.beta2) * g * g;
        let p = p - self.decay * p;
        let p = p - self.step * m / (v.sqrt() / self.bc2_sqrt + self.eps);
        (p, m, v)
    }
}

/// Constants of one momentum step with Nesterov's look-ahead
/// ([`Backend::nesterov`]). For each element:
///
/// ```text
/// g' = clip * g
/// m  = beta * m + (1 - beta) * g'
/// u  = beta * m + (1 - beta) * g'
/// ```
///
/// `m` is the new momentum and `u` the look-ahead direction (Muon, Jordan et
/// al. 2024, in the form of an exponential moving average).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NesterovStep {
    pub clip: f32,
    pub beta: f32,
}

impl NesterovStep {
    /// The new `(m, u)` of one element. Every backend computes exactly these
    /// operations in this order.
    #[inline]
    pub fn apply(&self, m: f32, g: f32) -> (f32, f32) {
        let g = g * self.clip;
        let c = 1.0 - self.beta;
        let m = self.beta * m + c * g;
        let u = self.beta * m + c * g;
        (m, u)
    }
}

/// Constants of one step along a given direction `d` ([`Backend::descend`]).
/// For each element:
///
/// ```text
/// p -= decay * p
/// p -= step * d
/// w  = bf16(p)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DescentStep {
    pub step: f32,
    pub decay: f32,
}

impl DescentStep {
    /// The new `p` of one element. Every backend computes exactly these
    /// operations in this order.
    #[inline]
    pub fn apply(&self, p: f32, d: f32) -> f32 {
        let p = p - self.decay * p;
        p - self.step * d
    }
}

/// Constants of the neuron-wise normalisation of NorMuon
/// ([`Backend::normalize_rows`]). For each of the `batch` matrices `o` of
/// `rows x cols` and its row statistics `v` (`[batch, rows]`):
///
/// ```text
/// for each row r:  v[r] = beta * v[r] + (1 - beta) * (sum_j o[r,j]^2 / cols)
///                  d[r] = sqrt(v[r]) + eps
/// rms = sqrt(sum_r (sum_j o[r,j]^2) / (d[r] * d[r]) / (rows * cols))
/// o[r,j] = bf16((o[r,j] / d[r]) / (rms + eps))
/// ```
///
/// so every matrix leaves with an RMS of about 1. The sums have a fixed
/// order (deterministic) with partial sums in at least f32 precision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowNormStep {
    pub beta: f32,
    pub eps: f32,
}

impl RowNormStep {
    /// The new statistic `v`, the row's denominator `d` and its share of the
    /// squared sum `(sum_j o^2) / d^2`, from the old `v` and the row's sum of
    /// squares `ss` over `cols` elements. Every backend computes exactly
    /// these operations in this order.
    #[inline]
    pub fn row(&self, v: f32, ss: f32, cols: usize) -> (f32, f32, f32) {
        let v = self.beta * v + (1.0 - self.beta) * (ss / cols as f32);
        let d = v.sqrt() + self.eps;
        (v, d, ss / (d * d))
    }

    /// The matrix's denominator `rms + eps` from the sum of the rows' shares.
    #[inline]
    pub fn matrix(&self, total: f32, rows: usize, cols: usize) -> f32 {
        (total / (rows * cols) as f32).sqrt() + self.eps
    }
}

/// Direction of [`Backend::rows_heads`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Permute {
    /// `[B*S, row_stride]` rows to `[B, H, S, hd]` heads.
    ToHeads,
    /// `[B, H, S, hd]` heads to `[B*S, row_stride]` rows.
    ToRows,
}

/// The primitive operations a backend provides.
///
/// Operations are issued in order on one queue; a backend may run them
/// asynchronously. Reads (`read_*`) and [`Backend::sync`] wait for all
/// previously issued operations.
///
/// Errors from the device are unrecoverable for a training run and panic.
pub trait Backend: Sized {
    type Mem: Send + Sync;

    /// Open device `device` of this backend on the calling thread (backends
    /// without devices ignore it).
    fn open(device: i32) -> Self;

    fn name(&self) -> String;

    fn alloc(&self, dtype: DType, len: usize) -> Buf<Self>;
    /// Copy host data into `dst` (same length). Accepted pairs: F32 into F32,
    /// BF16 bits into BF16, I32 into I32, and F32 into BF16 (rounded to BF16
    /// by backends that store BF16; the CPU backend keeps the exact value).
    fn write(&self, dst: &Buf<Self>, src: Host);
    /// Read an F32 or BF16 buffer as f32.
    fn read_f32(&self, src: &Buf<Self>, dst: &mut [f32]);
    /// Read a BF16 buffer as its bit patterns.
    fn read_bf16(&self, src: &Buf<Self>, dst: &mut [u16]) {
        assert_eq!(src.dtype(), DType::BF16, "read_bf16: type mismatch");
        let mut v = vec![0.0f32; dst.len()];
        self.read_f32(src, &mut v);
        for (d, x) in dst.iter_mut().zip(v) {
            *d = crate::util::Bf16::from_f32(x);
        }
    }
    fn read_i32(&self, src: &Buf<Self>, dst: &mut [i32]);
    fn zero(&self, dst: &Buf<Self>);
    /// `dst = src` (same type and length, no aliasing).
    fn copy(&self, src: &Buf<Self>, dst: &Buf<Self>);
    fn sync(&self);
    /// Free device memory, if the backend can tell.
    fn memory_info(&self) -> Option<(usize, usize)>;

    /// Choose the algorithm of every matrix-product shape by measuring the
    /// library's candidates on this device, and keep the choices in the file
    /// `path`: read when it exists, rewritten when a new shape is measured.
    /// A run that keeps the file uses the same algorithms after a restart,
    /// and so computes the same results. Without this call, products use the
    /// library's first candidate. Backends with one algorithm per product
    /// ignore it.
    fn tune_gemm(&self, _path: &std::path::Path) -> Result<(), String> {
        Ok(())
    }

    fn gemm(&self, g: &Gemm<Self>);

    /// `dst[i] = bf16(src[i])`, `src` F32, `dst` BF16.
    fn to_bf16(&self, src: &Buf<Self>, dst: &Buf<Self>);

    /// `dst[i] += src[i]`; F32, same length, no aliasing.
    fn add(&self, src: &Buf<Self>, dst: &Buf<Self>);

    /// Sum of the squares of an F32 buffer. Waits for previously issued
    /// work. The summation order is fixed (deterministic), with partial sums
    /// in at least f32 precision.
    fn sum_squares(&self, x: &Buf<Self>) -> f64;

    /// One AdamW update ([`AdamWStep`]) in place on the F32 master weights
    /// `p` and moments `m`, `v`, from the F32 gradients `g`; writes the new
    /// weights to BF16 `w`. All five have the same length and do not alias.
    fn adamw(&self, p: &Buf<Self>, m: &Buf<Self>, v: &Buf<Self>, g: &Buf<Self>, w: &Buf<Self>, u: &AdamWStep);

    /// One momentum step ([`NesterovStep`]): updates the F32 momentum `m` in
    /// place from the F32 gradients `g` and writes the F32 look-ahead
    /// direction `u`. All three have the same length and do not alias.
    fn nesterov(&self, m: &Buf<Self>, g: &Buf<Self>, u: &Buf<Self>, s: &NesterovStep);

    /// Scale each of `batch` vectors to unit L2 norm: F32 `x` and BF16 `y`
    /// are `[batch, n]`, and `y[b] = bf16(x[b] / (sqrt(sum of x[b]^2) +
    /// eps))`. The sums have a fixed order (deterministic), with partial sums
    /// in at least f32 precision.
    fn normalize(&self, x: &Buf<Self>, y: &Buf<Self>, batch: usize, eps: f32);

    /// NorMuon's neuron-wise normalisation ([`RowNormStep`]) in place on the
    /// `batch` BF16 matrices `o` of `rows x cols`, with the F32 row
    /// statistics `v` (`[batch, rows]`, updated in place).
    fn normalize_rows(&self, o: &Buf<Self>, v: &Buf<Self>, batch: usize, rows: usize, cols: usize, s: &RowNormStep);

    /// One step along the BF16 direction `d` ([`DescentStep`]) in place on
    /// the F32 master weights `p`; writes the new weights to BF16 `w`. All
    /// three have the same length and do not alias.
    fn descend(&self, p: &Buf<Self>, d: &Buf<Self>, w: &Buf<Self>, s: &DescentStep);

    /// `out[r] (+)= table[ids[r]]` for `r < n`.
    /// `table` BF16 `[V, e]`, `out` BF16 `[n, e]`, `ids` I32 in `0..V`.
    fn embedding(&self, ids: &Buf<Self>, table: &Buf<Self>, out: &Buf<Self>, n: usize, e: usize, accumulate: bool);
    /// `dtable[v] += sum over r with ids[r] == v of dout[r]`.
    /// `dout` F32 `[n, e]`, `dtable` F32 `[V, e]`. Deterministic.
    fn embedding_bwd(&self, ids: &Buf<Self>, dout: &Buf<Self>, dtable: &Buf<Self>, n: usize, e: usize, vocab: usize);

    /// RMSNorm over rows: `rstd = 1/sqrt(mean(x^2) + eps)`, `y = x * rstd * w`.
    /// `x`, `w`, `y` BF16, `rstd` F32 `[rows]`.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm(&self, x: &Buf<Self>, w: &Buf<Self>, y: &Buf<Self>, rstd: &Buf<Self>, rows: usize, d: usize, eps: f32);
    /// Backward of [`Backend::rmsnorm`]. `dy` F32. Adds into `dx` (F32) and
    /// `dw` (F32). Deterministic.
    #[allow(clippy::too_many_arguments)]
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
    );

    /// Rotary position embedding, in place on BF16 `x`.
    ///
    /// Row `r` has position `r % pos_mod`. The first `heads * head_dim`
    /// elements of each row (stride `row_stride`) are `heads` vectors; each
    /// rotates pairs `(i, i + head_dim/2)` by `pos * theta^(-2i/head_dim)`.
    /// `inverse` rotates by the negative angle (the backward pass).
    #[allow(clippy::too_many_arguments)]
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
    );

    /// Move head vectors between row layout and head layout (BF16).
    /// Row layout: element `(b*S + s) * row_stride + col + h*hd + i`.
    /// Head layout: element `((b*H + h)*S + s)*hd + i`.
    #[allow(clippy::too_many_arguments)]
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
    );

    /// Causal attention for `heads` independent heads of `s` positions.
    /// `q`, `k`, `v`, `o`: BF16 `[heads, s, hd]`, `hd` one of 16, 32, 64, 128.
    /// `o[i] = sum_{j <= i} softmax_j(scale * q[i] . k[j]) v[j]`; `lse` (F32
    /// `[heads, s]`) receives the log-sum-exp of the scaled scores of each row.
    #[allow(clippy::too_many_arguments)]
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
    );
    /// Backward of [`Backend::attention`]. Writes (does not add) BF16 `dq`,
    /// `dk`, `dv`. `delta` is F32 `[heads, s]` scratch. Deterministic.
    #[allow(clippy::too_many_arguments)]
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
    );

    /// Causal attention inside each group of `p` consecutive rows (one patch).
    /// `qkv` BF16 `[n, 3*h*hd]` (q, k, v), `out` BF16 `[n, h*hd]`.
    #[allow(clippy::too_many_arguments)]
    fn local_attn(&self, qkv: &Buf<Self>, out: &Buf<Self>, n: usize, p: usize, h: usize, hd: usize, scale: f32);
    /// Backward of [`Backend::local_attn`]; writes (does not add) BF16 `dqkv`.
    #[allow(clippy::too_many_arguments)]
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
    );

    /// `a = silu(hx[:, :f]) * hx[:, f:]`; `hx` BF16 `[m, 2f]`, `a` BF16 `[m, f]`.
    fn swiglu(&self, hx: &Buf<Self>, a: &Buf<Self>, m: usize, f: usize);
    /// Backward of [`Backend::swiglu`]; `da` BF16, writes BF16 `dh` `[m, 2f]`.
    fn swiglu_bwd(&self, hx: &Buf<Self>, da: &Buf<Self>, dh: &Buf<Self>, m: usize, f: usize);

    /// Fused softmax cross entropy over F32 `logits` `[n, v]`.
    /// Writes `loss[r] = -log softmax(logits[r])[targets[r]]` (F32) and BF16
    /// `dlogits[r] = weight[r] * (softmax(logits[r]) - onehot(targets[r]))`.
    #[allow(clippy::too_many_arguments)]
    fn cross_entropy(
        &self,
        logits: &Buf<Self>,
        targets: &Buf<Self>,
        weight: &Buf<Self>,
        loss: &Buf<Self>,
        dlogits: &Buf<Self>,
        n: usize,
        v: usize,
    );

    /// MoE routing. `s = sigmoid(logits)` (F32 `[t, e]`, stored in `scores`);
    /// the `k` experts with the largest `s + bias` are selected (ties go to the
    /// lower index) and written to `idx` (I32 `[t, k]`, descending order);
    /// `gate[t, j] = s[idx] / sum of selected s` (F32 `[t, k]`).
    #[allow(clippy::too_many_arguments)]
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
    );
    /// Backward of the gate computation in [`Backend::router`]. Writes BF16
    /// `dlogits` `[t, e]` (zero for experts that were not selected, unless
    /// `aux` is given).
    ///
    /// With `aux` (F32 `[e]` coefficients `c`), the gradient of the balance
    /// term `sum_t sum_j c_j * s[t, j] / sum_i s[t, i]` (over all experts) is
    /// added.
    #[allow(clippy::too_many_arguments)]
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
    );

    /// `dst[i] = src[rows[i]]` (BF16 `[m, d]`), or zero when `rows[i] < 0`.
    fn gather(&self, src: &Buf<Self>, rows: &Buf<Self>, dst: &Buf<Self>, m: usize, d: usize);
    /// `out[t] += sum_j w[t, j] * y[pos[t, j]]` for `t < tokens`, `j < k`.
    /// `w` is F32 `[t, k]` or `None` for all ones. `y` and `out` are both BF16
    /// or both F32. Deterministic.
    #[allow(clippy::too_many_arguments)]
    fn combine(
        &self,
        y: &Buf<Self>,
        pos: &Buf<Self>,
        w: Option<&Buf<Self>>,
        out: &Buf<Self>,
        tokens: usize,
        k: usize,
        d: usize,
    );
    /// Backward of [`Backend::combine`] with weights. `dout` F32 `[t, d]`,
    /// `y` BF16. Writes BF16 `dy[pos[t, j]] = w[t, j] * dout[t]` (other rows
    /// of `dy` are untouched) and F32 `dw[t, j] = dot(dout[t], y[pos[t, j]])`.
    #[allow(clippy::too_many_arguments)]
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
    );
}
