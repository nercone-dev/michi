//! Micro-benchmarks of backend primitives.

use std::time::Instant;

use crate::backend::{Backend, DType, Gemm};

/// Throughput measurements for the matrix products a model uses.
pub struct Bench;

impl Bench {
    /// Seconds per call of the row-major product `C[m, n] = op(A) op(B)`
    /// (`A` BF16 `[m, k]` or `[k, m]` with `trans_a`, `B` BF16 `[k, n]` or
    /// `[n, k]` with `trans_b`), averaged over `iters` calls. `accumulate`
    /// adds into `C` (as weight gradients do).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_op<B: Backend>(
        be: &B,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        c_dtype: DType,
        accumulate: bool,
        iters: usize,
    ) -> f64 {
        let a = be.alloc(DType::BF16, m * k);
        let b = be.alloc(DType::BF16, n * k);
        let c = be.alloc(c_dtype, m * n);
        be.zero(&a);
        be.zero(&b);
        be.zero(&c);
        let beta = if accumulate { 1.0 } else { 0.0 };
        let g = Gemm::new(trans_a, trans_b, m, n, k, 1.0, &a, &b, beta, &c);
        be.gemm(&g);
        be.sync();
        let t = Instant::now();
        for _ in 0..iters {
            be.gemm(&g);
        }
        be.sync();
        t.elapsed().as_secs_f64() / iters as f64
    }

    /// Seconds per call of a row-major `[m, k] x [k, n]` product (B given as
    /// `[n, k]`, as for a linear layer), averaged over `iters` calls.
    pub fn gemm<B: Backend>(be: &B, m: usize, n: usize, k: usize, c_dtype: DType, iters: usize) -> f64 {
        Self::gemm_op(be, false, true, m, n, k, c_dtype, false, iters)
    }

    /// Print TFLOPS for a list of linear-layer shapes `(m, n, k)`: the
    /// forward product `Y[m, n] = X[m, k] W[n, k]^T` with BF16 and F32
    /// output, and the two products of its backward pass, `dX = dY W` (BF16)
    /// and `dW += dY^T X` (F32, accumulated).
    pub fn gemm_report<B: Backend>(be: &B, shapes: &[(usize, usize, usize)], iters: usize) {
        println!("{:>7} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}", "m", "n", "k", "bf16 TF", "f32out TF", "dX TF", "dW TF");
        for &(m, n, k) in shapes {
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            let t16 = Self::gemm(be, m, n, k, DType::BF16, iters);
            let t32 = Self::gemm(be, m, n, k, DType::F32, iters);
            let tdx = Self::gemm_op(be, false, false, m, k, n, DType::BF16, false, iters);
            let tdw = Self::gemm_op(be, true, false, n, k, m, DType::F32, true, iters);
            println!(
                "{:>7} {:>7} {:>7} {:>9.1} {:>9.1} {:>9.1} {:>9.1}",
                m,
                n,
                k,
                flops / t16 / 1e12,
                flops / t32 / 1e12,
                flops / tdx / 1e12,
                flops / tdw / 1e12
            );
        }
    }

    /// Seconds per causal attention forward and backward pass over `heads`
    /// heads of `s` positions.
    pub fn attention<B: Backend>(be: &B, heads: usize, s: usize, hd: usize, iters: usize) -> (f64, f64) {
        let n = heads * s * hd;
        let bufs: Vec<_> = (0..8).map(|_| be.alloc(DType::BF16, n)).collect();
        for b in &bufs {
            be.zero(b);
        }
        let lse = be.alloc(DType::F32, heads * s);
        let delta = be.alloc(DType::F32, heads * s);
        let scale = 1.0 / (hd as f32).sqrt();
        let [q, k, v, o, d, dq, dk, dv] = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| &bufs[i]);
        be.attention(q, k, v, o, &lse, heads, s, hd, scale);
        be.sync();
        let t = Instant::now();
        for _ in 0..iters {
            be.attention(q, k, v, o, &lse, heads, s, hd, scale);
        }
        be.sync();
        let fwd = t.elapsed().as_secs_f64() / iters as f64;
        let t = Instant::now();
        for _ in 0..iters {
            be.attention_bwd(q, k, v, o, d, &lse, &delta, dq, dk, dv, heads, s, hd, scale);
        }
        be.sync();
        (fwd, t.elapsed().as_secs_f64() / iters as f64)
    }
}
