//! Every GPU operation against the CPU reference, on the same inputs. The
//! GPU backend is HIP when built with `--features hip`, otherwise CUDA.
//! Inputs of BF16 operands are rounded to BF16 before both backends see
//! them, so differences come only from BF16 outputs and summation order.

#![cfg(any(feature = "hip", feature = "cuda"))]

use michi::arch::march1::tokens::{Media, Tokens, vocab};
use michi::arch::march1::{Config, Model};
use michi::arch::{Batch, Output, Passes, Pooling};
use michi::backend::cpu::Cpu;
#[cfg(all(feature = "cuda", not(feature = "hip")))]
use michi::backend::cuda::Cuda as Gpu;
#[cfg(feature = "hip")]
use michi::backend::hip::Hip as Gpu;
use michi::backend::{AdamWStep, Backend, Buf, DType, DescentStep, Gemm, Host, NesterovStep, Permute, RowNormStep};
use michi::config::MuonConfig;
use michi::data::media::MediaItem;
use michi::optim::NewtonSchulz;
use michi::util::{Bf16, Rng};

struct Pair {
    cpu: Cpu,
    gpu: Gpu,
    rng: Rng,
}

/// One logical buffer on both backends.
struct B2 {
    c: Buf<Cpu>,
    h: Buf<Gpu>,
}

impl Pair {
    fn new() -> Self {
        Pair { cpu: Cpu::new(), gpu: Gpu::new(0), rng: Rng::new(42) }
    }

    fn zeros(&self, dtype: DType, n: usize) -> B2 {
        let (c, h) = (self.cpu.alloc(dtype, n), self.gpu.alloc(dtype, n));
        self.cpu.zero(&c);
        self.gpu.zero(&h);
        B2 { c, h }
    }

    fn rand(&mut self, dtype: DType, n: usize, scale: f32) -> B2 {
        let b = self.zeros(dtype, n);
        let v: Vec<f32> = (0..n).map(|_| (self.rng.normal() as f32) * scale).collect();
        self.set(&b, &v);
        b
    }

    fn set(&self, b: &B2, v: &[f32]) {
        match b.c.dtype() {
            DType::BF16 => {
                let bits: Vec<u16> = v.iter().map(|&x| Bf16::from_f32(x)).collect();
                self.cpu.write(&b.c, Host::BF16(&bits));
                self.gpu.write(&b.h, Host::BF16(&bits));
            }
            DType::F32 => {
                self.cpu.write(&b.c, Host::F32(v));
                self.gpu.write(&b.h, Host::F32(v));
            }
            DType::I32 => panic!("use ints()"),
        }
    }

    fn ints(&self, v: &[i32]) -> B2 {
        let b = self.zeros(DType::I32, v.len());
        self.cpu.write(&b.c, Host::I32(v));
        self.gpu.write(&b.h, Host::I32(v));
        b
    }

    fn below(&mut self, n: usize, bound: usize) -> Vec<i32> {
        (0..n).map(|_| self.rng.below(bound as u64) as i32).collect()
    }

    /// Compare the two copies: |cpu - gpu| <= atol + rtol * |cpu|.
    fn assert_close(&self, what: &str, b: &B2, atol: f32, rtol: f32) {
        let mut c = vec![0.0; b.c.len()];
        let mut h = vec![0.0; b.h.len()];
        if b.c.dtype() == DType::I32 {
            let (mut ci, mut hi) = (vec![0; c.len()], vec![0; h.len()]);
            self.cpu.read_i32(&b.c, &mut ci);
            self.gpu.read_i32(&b.h, &mut hi);
            assert_eq!(ci, hi, "{}: integer outputs differ", what);
            return;
        }
        self.cpu.read_f32(&b.c, &mut c);
        self.gpu.read_f32(&b.h, &mut h);
        let mut worst = (0.0f32, 0usize);
        for i in 0..c.len() {
            let excess = (c[i] - h[i]).abs() - (atol + rtol * c[i].abs());
            assert!(!h[i].is_nan() || c[i].is_nan(), "{}: NaN at {}", what, i);
            if excess > worst.0 {
                worst = (excess, i);
            }
        }
        assert!(worst.0 <= 0.0, "{}: element {} cpu {} gpu {}", what, worst.1, c[worst.1], h[worst.1]);
    }
}

#[test]
fn gemm_all_layouts() {
    let mut p = Pair::new();
    let (m, n, k) = (70, 48, 40);
    for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
        for &out in &[DType::BF16, DType::F32] {
            for &beta in &[0.0f32, 1.0] {
                let a = p.rand(DType::BF16, m * k, 1.0);
                let b = p.rand(DType::BF16, k * n, 1.0);
                let c = p.rand(out, m * n, 1.0);
                p.cpu.gemm(&Gemm::new(ta, tb, m, n, k, 0.5, &a.c, &b.c, beta, &c.c));
                p.gpu.gemm(&Gemm::new(ta, tb, m, n, k, 0.5, &a.h, &b.h, beta, &c.h));
                let tol = if out == DType::BF16 { 1e-2 } else { 1e-4 };
                p.assert_close(&format!("gemm ta={} tb={} {:?} beta={}", ta, tb, out, beta), &c, 1e-3, tol);
            }
        }
    }
}

/// Weight-gradient products with a long inner dimension, which the GPU
/// backend splits into parts (and computes transposed when m > n): both
/// orientations, overwriting and accumulating, and leading dimensions wider
/// than the matrices.
#[test]
fn gemm_split_inner_dimension() {
    let mut p = Pair::new();
    let k = 16384;
    for &(m, n) in &[(96, 40), (40, 96), (64, 64)] {
        for &beta in &[0.0f32, 1.0] {
            let (lda, ldb, ldc) = (m + 8, n + 8, n + 3);
            let a = p.rand(DType::BF16, k * lda, 0.1);
            let b = p.rand(DType::BF16, k * ldb, 0.1);
            let c = p.rand(DType::F32, m * ldc, 1.0);
            let ld = ((lda, 0), (ldb, 0), (ldc, 0));
            p.cpu.gemm(&Gemm::new(true, false, m, n, k, 0.5, &a.c, &b.c, beta, &c.c).strided(1, ld.0, ld.1, ld.2));
            p.gpu.gemm(&Gemm::new(true, false, m, n, k, 0.5, &a.h, &b.h, beta, &c.h).strided(1, ld.0, ld.1, ld.2));
            p.assert_close(&format!("split gemm m={} n={} beta={}", m, n, beta), &c, 1e-3, 1e-3);
        }
    }
}

/// Products whose algorithm was chosen by measurement give the reference
/// results (an accumulating product is measured on scratch, so its output
/// is added to once), the choices are written, and a backend that reads
/// them computes bitwise the same without measuring again.
#[test]
fn tuned_gemm_is_correct_and_repeatable() {
    let dir = std::env::temp_dir().join(format!("michi-tune-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("gemm.json");
    let mut p = Pair::new();
    p.gpu.tune_gemm(&path).unwrap();
    let shapes = [(false, true, 512, 384, 256, 0.0f32), (true, false, 256, 320, 512, 1.0)];
    let mut outputs = Vec::new();
    for &(ta, tb, m, n, k, beta) in &shapes {
        let a = p.rand(DType::BF16, m * k, 1.0);
        let b = p.rand(DType::BF16, k * n, 1.0);
        let c = p.rand(DType::F32, m * n, 1.0);
        let mut c0 = vec![0.0f32; m * n];
        p.gpu.read_f32(&c.h, &mut c0);
        p.cpu.gemm(&Gemm::new(ta, tb, m, n, k, 0.5, &a.c, &b.c, beta, &c.c));
        p.gpu.gemm(&Gemm::new(ta, tb, m, n, k, 0.5, &a.h, &b.h, beta, &c.h));
        p.assert_close(&format!("tuned gemm ta={} tb={} beta={}", ta, tb, beta), &c, 1e-3, 1e-4);
        let mut out = vec![0.0f32; m * n];
        p.gpu.read_f32(&c.h, &mut out);
        outputs.push((a, b, c0, out));
    }
    let saved = std::fs::read_to_string(&path).unwrap();
    let choices: std::collections::BTreeMap<String, usize> = serde_json::from_str(&saved).unwrap();
    assert_eq!(choices.len(), shapes.len(), "{}", saved);
    let again = Gpu::new(0);
    again.tune_gemm(&path).unwrap();
    for (&(ta, tb, m, n, k, beta), (a, b, c0, out)) in shapes.iter().zip(&outputs) {
        let (a2, b2, c2) =
            (again.alloc(DType::BF16, m * k), again.alloc(DType::BF16, k * n), again.alloc(DType::F32, m * n));
        let mut v = vec![0.0f32; m * k];
        p.gpu.read_f32(&a.h, &mut v);
        again.write(&a2, Host::F32(&v));
        let mut v = vec![0.0f32; k * n];
        p.gpu.read_f32(&b.h, &mut v);
        again.write(&b2, Host::F32(&v));
        again.write(&c2, Host::F32(c0));
        again.gemm(&Gemm::new(ta, tb, m, n, k, 0.5, &a2, &b2, beta, &c2));
        let mut got = vec![0.0f32; m * n];
        again.read_f32(&c2, &mut got);
        assert!(got == *out, "the recorded choice gave another result (ta={} tb={})", ta, tb);
    }
    assert_eq!(std::fs::read_to_string(&path).unwrap(), saved, "a recorded shape was measured again");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn gemm_strided_batch() {
    let mut p = Pair::new();
    let (h, s, hd) = (3, 20, 16);
    let q = p.rand(DType::BF16, h * s * hd, 1.0);
    let k = p.rand(DType::BF16, h * s * hd, 1.0);
    let sc = p.zeros(DType::F32, h * s * s);
    let sh = (hd, s * hd);
    let ss = (s, s * s);
    p.cpu.gemm(&Gemm::new(false, true, s, s, hd, 0.25, &q.c, &k.c, 0.0, &sc.c).strided(h, sh, sh, ss));
    p.gpu.gemm(&Gemm::new(false, true, s, s, hd, 0.25, &q.h, &k.h, 0.0, &sc.h).strided(h, sh, sh, ss));
    p.assert_close("batched q k^T", &sc, 1e-4, 1e-4);
    let o = p.zeros(DType::BF16, h * s * hd);
    let pr = p.rand(DType::BF16, h * s * s, 1.0);
    p.cpu.gemm(&Gemm::new(true, false, s, hd, s, 1.0, &pr.c, &q.c, 0.0, &o.c).strided(h, ss, sh, sh));
    p.gpu.gemm(&Gemm::new(true, false, s, hd, s, 1.0, &pr.h, &q.h, 0.0, &o.h).strided(h, ss, sh, sh));
    p.assert_close("batched p^T q", &o, 1e-2, 1e-2);
}

#[test]
fn elementwise_and_norms() {
    let mut p = Pair::new();
    let (rows, d) = (37, 300);
    let x = p.rand(DType::F32, rows * d, 2.0);
    let y = p.zeros(DType::BF16, rows * d);
    p.cpu.to_bf16(&x.c, &y.c);
    p.gpu.to_bf16(&x.h, &y.h);
    p.assert_close("to_bf16", &y, 0.0, 4e-3);

    let x = p.rand(DType::BF16, rows * d, 2.0);
    let w = p.rand(DType::BF16, d, 1.0);
    let out = p.zeros(DType::BF16, rows * d);
    let rstd = p.zeros(DType::F32, rows);
    p.cpu.rmsnorm(&x.c, &w.c, &out.c, &rstd.c, rows, d, 1e-6);
    p.gpu.rmsnorm(&x.h, &w.h, &out.h, &rstd.h, rows, d, 1e-6);
    p.assert_close("rmsnorm y", &out, 1e-3, 1e-2);
    p.assert_close("rmsnorm rstd", &rstd, 0.0, 1e-5);

    // more rows than one reduction chunk
    let rows2 = 600;
    let x2 = p.rand(DType::BF16, rows2 * d, 2.0);
    let r2 = p.zeros(DType::F32, rows2);
    let o2 = p.zeros(DType::BF16, rows2 * d);
    p.cpu.rmsnorm(&x2.c, &w.c, &o2.c, &r2.c, rows2, d, 1e-6);
    p.gpu.rmsnorm(&x2.h, &w.h, &o2.h, &r2.h, rows2, d, 1e-6);
    let dy = p.rand(DType::F32, rows2 * d, 1.0);
    let dx = p.rand(DType::F32, rows2 * d, 1.0);
    let dw = p.rand(DType::F32, d, 1.0);
    p.cpu.rmsnorm_bwd(&dy.c, &x2.c, &w.c, &r2.c, &dx.c, &dw.c, rows2, d);
    p.gpu.rmsnorm_bwd(&dy.h, &x2.h, &w.h, &r2.h, &dx.h, &dw.h, rows2, d);
    p.assert_close("rmsnorm_bwd dx", &dx, 1e-4, 1e-4);
    p.assert_close("rmsnorm_bwd dw", &dw, 1e-2, 1e-4);

    let (m, f) = (29, 70);
    let hx = p.rand(DType::BF16, m * 2 * f, 2.0);
    let a = p.zeros(DType::BF16, m * f);
    p.cpu.swiglu(&hx.c, &a.c, m, f);
    p.gpu.swiglu(&hx.h, &a.h, m, f);
    p.assert_close("swiglu", &a, 1e-3, 1e-2);
    let da = p.rand(DType::BF16, m * f, 1.0);
    let dh = p.zeros(DType::BF16, m * 2 * f);
    p.cpu.swiglu_bwd(&hx.c, &da.c, &dh.c, m, f);
    p.gpu.swiglu_bwd(&hx.h, &da.h, &dh.h, m, f);
    p.assert_close("swiglu_bwd", &dh, 1e-3, 1e-2);
}

#[test]
fn embeddings() {
    let mut p = Pair::new();
    let (n, e, v) = (500, 40, 777);
    let ids = p.below(n, v);
    let ids = p.ints(&ids);
    let table = p.rand(DType::BF16, v * e, 1.0);
    let out = p.rand(DType::BF16, n * e, 1.0);
    p.cpu.embedding(&ids.c, &table.c, &out.c, n, e, true);
    p.gpu.embedding(&ids.h, &table.h, &out.h, n, e, true);
    p.assert_close("embedding accumulate", &out, 1e-3, 1e-2);
    p.cpu.embedding(&ids.c, &table.c, &out.c, n, e, false);
    p.gpu.embedding(&ids.h, &table.h, &out.h, n, e, false);
    p.assert_close("embedding", &out, 0.0, 0.0);
    let dout = p.rand(DType::F32, n * e, 1.0);
    let dt = p.rand(DType::F32, v * e, 1.0);
    p.cpu.embedding_bwd(&ids.c, &dout.c, &dt.c, n, e, v);
    p.gpu.embedding_bwd(&ids.h, &dout.h, &dt.h, n, e, v);
    p.assert_close("embedding_bwd", &dt, 1e-5, 1e-5);
}

#[test]
fn rope_and_heads() {
    let mut p = Pair::new();
    let (b, s, h, hd) = (2, 33, 3, 16);
    let d = h * hd;
    let qkv = p.rand(DType::BF16, b * s * 3 * d, 1.0);
    p.cpu.rope(&qkv.c, b * s, 3 * d, 2 * h, hd, s, 10000.0, false);
    p.gpu.rope(&qkv.h, b * s, 3 * d, 2 * h, hd, s, 10000.0, false);
    p.assert_close("rope", &qkv, 1e-2, 1e-2);
    p.cpu.rope(&qkv.c, b * s, 3 * d, 2 * h, hd, s, 10000.0, true);
    p.gpu.rope(&qkv.h, b * s, 3 * d, 2 * h, hd, s, 10000.0, true);
    p.assert_close("rope inverse", &qkv, 2e-2, 2e-2);
    // Permutations copy values exactly; start from BF16-exact inputs.
    let qkv = p.rand(DType::BF16, b * s * 3 * d, 1.0);
    for col in [0, d, 2 * d] {
        let heads = p.zeros(DType::BF16, b * s * d);
        p.cpu.rows_heads(&qkv.c, col, 3 * d, &heads.c, b, s, h, hd, Permute::ToHeads);
        p.gpu.rows_heads(&qkv.h, col, 3 * d, &heads.h, b, s, h, hd, Permute::ToHeads);
        p.assert_close("to heads", &heads, 0.0, 0.0);
        let rows = p.zeros(DType::BF16, b * s * 3 * d);
        p.cpu.rows_heads(&rows.c, col, 3 * d, &heads.c, b, s, h, hd, Permute::ToRows);
        p.gpu.rows_heads(&rows.h, col, 3 * d, &heads.h, b, s, h, hd, Permute::ToRows);
        p.assert_close("to rows", &rows, 0.0, 0.0);
    }
}

#[test]
fn local_attention() {
    let mut p = Pair::new();
    for &(patch, h, hd) in &[(6, 2, 16), (16, 3, 128), (1, 1, 8), (6, 4, 128), (3, 2, 96), (5, 1, 62)] {
        let n = patch * 9;
        let d = h * hd;
        let qkv = p.rand(DType::BF16, n * 3 * d, 1.0);
        let out = p.zeros(DType::BF16, n * d);
        let scale = 1.0 / (hd as f32).sqrt();
        p.cpu.local_attn(&qkv.c, &out.c, n, patch, h, hd, scale);
        p.gpu.local_attn(&qkv.h, &out.h, n, patch, h, hd, scale);
        p.assert_close("local_attn", &out, 1e-2, 1e-2);
        let dout = p.rand(DType::BF16, n * d, 1.0);
        let dqkv = p.zeros(DType::BF16, n * 3 * d);
        p.cpu.local_attn_bwd(&qkv.c, &dout.c, &dqkv.c, n, patch, h, hd, scale);
        p.gpu.local_attn_bwd(&qkv.h, &dout.h, &dqkv.h, n, patch, h, hd, scale);
        p.assert_close("local_attn_bwd", &dqkv, 1e-2, 1e-2);
    }
}

#[test]
fn flash_attention() {
    attention_cases(&mut Pair::new());
}

/// The CUDA attention processes heads in pieces that fit its scratch
/// limit; with a limit of 0 every head is a piece of its own.
#[test]
fn attention_in_small_pieces() {
    // SAFETY: the parity tests run on one thread (`--test-threads=1`).
    unsafe { std::env::set_var("MICHI_ATTN_WORKSPACE_MB", "0") };
    let mut p = Pair::new();
    unsafe { std::env::remove_var("MICHI_ATTN_WORKSPACE_MB") };
    attention_cases(&mut p);
}

fn attention_cases(p: &mut Pair) {
    for &(heads, s, hd) in &[(2, 64, 16), (3, 100, 32), (2, 130, 64), (2, 200, 128), (1, 17, 128)] {
        let n = heads * s * hd;
        let q = p.rand(DType::BF16, n, 1.0);
        let k = p.rand(DType::BF16, n, 1.0);
        let v = p.rand(DType::BF16, n, 1.0);
        let o = p.zeros(DType::BF16, n);
        let lse = p.zeros(DType::F32, heads * s);
        let scale = 1.0 / (hd as f32).sqrt();
        p.cpu.attention(&q.c, &k.c, &v.c, &o.c, &lse.c, heads, s, hd, scale);
        p.gpu.attention(&q.h, &k.h, &v.h, &o.h, &lse.h, heads, s, hd, scale);
        let what = format!("heads {} s {} hd {}", heads, s, hd);
        p.assert_close(&format!("attention o ({})", what), &o, 2e-2, 2e-2);
        p.assert_close(&format!("attention lse ({})", what), &lse, 1e-3, 1e-3);
        // The backward pass gets the same (BF16) output on both sides.
        let mut ob = vec![0.0; n];
        p.cpu.read_f32(&o.c, &mut ob);
        let o = p.zeros(DType::BF16, n);
        p.set(&o, &ob);
        let dout = p.rand(DType::BF16, n, 1.0);
        let delta = p.zeros(DType::F32, heads * s);
        let (dq, dk, dv) = (p.zeros(DType::BF16, n), p.zeros(DType::BF16, n), p.zeros(DType::BF16, n));
        p.cpu
            .attention_bwd(&q.c, &k.c, &v.c, &o.c, &dout.c, &lse.c, &delta.c, &dq.c, &dk.c, &dv.c, heads, s, hd, scale);
        p.gpu
            .attention_bwd(&q.h, &k.h, &v.h, &o.h, &dout.h, &lse.h, &delta.h, &dq.h, &dk.h, &dv.h, heads, s, hd, scale);
        p.assert_close(&format!("attention dv ({})", what), &dv, 3e-2, 3e-2);
        p.assert_close(&format!("attention dk ({})", what), &dk, 3e-2, 3e-2);
        p.assert_close(&format!("attention dq ({})", what), &dq, 3e-2, 3e-2);
    }
}

#[test]
fn add_and_sum_squares() {
    let mut p = Pair::new();
    // Several reduction chunks and a partial one.
    let n = 3 * 65536 + 17;
    let x = p.rand(DType::F32, n, 1.5);
    let y = p.rand(DType::F32, n, 1.0);
    p.cpu.add(&x.c, &y.c);
    p.gpu.add(&x.h, &y.h);
    p.assert_close("add", &y, 0.0, 0.0);
    let (c, g) = (p.cpu.sum_squares(&y.c), p.gpu.sum_squares(&y.h));
    assert!((c - g).abs() <= 1e-6 * c, "sum_squares cpu {} gpu {}", c, g);
    let empty = p.zeros(DType::F32, 0);
    assert_eq!(p.gpu.sum_squares(&empty.h), 0.0);
}

/// The fused AdamW kernel computes the reference's IEEE operations exactly.
#[test]
fn adamw_is_exact() {
    let mut p = Pair::new();
    let n = 70_001;
    for decay in [0.0, 3e-5] {
        let w = p.rand(DType::F32, n, 0.05);
        let m = p.rand(DType::F32, n, 1e-3);
        let v = p.zeros(DType::F32, n);
        // Moments are non-negative.
        let vv: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 1e-7).collect();
        p.set(&v, &vv);
        let g = p.rand(DType::F32, n, 2e-2);
        let out = p.zeros(DType::BF16, n);
        let u = AdamWStep { clip: 0.7, beta1: 0.9, beta2: 0.95, step: 3e-4, bc2_sqrt: 0.4, eps: 1e-8, decay };
        p.cpu.adamw(&w.c, &m.c, &v.c, &g.c, &out.c, &u);
        p.gpu.adamw(&w.h, &m.h, &v.h, &g.h, &out.h, &u);
        p.assert_close("adamw m", &m, 0.0, 0.0);
        p.assert_close("adamw v", &v, 0.0, 0.0);
        p.assert_close("adamw p", &w, 0.0, 0.0);
        // The CPU keeps the BF16 output exact; the device rounds it.
        p.assert_close("adamw w", &out, 0.0, 1.0 / 256.0);
    }
}

/// The elementwise Muon kernels compute the reference's IEEE operations
/// exactly; the normalisation agrees up to the order of its sums.
#[test]
fn muon_kernels() {
    let mut p = Pair::new();
    let n = 70_001;
    let m = p.rand(DType::F32, n, 1e-3);
    let g = p.rand(DType::F32, n, 2e-2);
    let u = p.zeros(DType::F32, n);
    let s = NesterovStep { clip: 0.7, beta: 0.95 };
    p.cpu.nesterov(&m.c, &g.c, &u.c, &s);
    p.gpu.nesterov(&m.h, &g.h, &u.h, &s);
    p.assert_close("nesterov m", &m, 0.0, 0.0);
    p.assert_close("nesterov u", &u, 0.0, 0.0);
    // Three vectors, each over several reduction chunks.
    let x = p.rand(DType::F32, 3 * 70_000, 0.3);
    let y = p.zeros(DType::BF16, 3 * 70_000);
    p.cpu.normalize(&x.c, &y.c, 3, 1e-7);
    p.gpu.normalize(&x.h, &y.h, 3, 1e-7);
    p.assert_close("normalize", &y, 1e-9, 1.0 / 128.0);
    for decay in [0.0, 3e-5] {
        let w = p.rand(DType::F32, n, 0.05);
        let d = p.rand(DType::BF16, n, 1.0);
        let out = p.zeros(DType::BF16, n);
        let s = DescentStep { step: 3e-4, decay };
        p.cpu.descend(&w.c, &d.c, &out.c, &s);
        p.gpu.descend(&w.h, &d.h, &out.h, &s);
        p.assert_close("descend p", &w, 0.0, 0.0);
        p.assert_close("descend w", &out, 0.0, 1.0 / 256.0);
    }
}

/// NorMuon's neuron-wise normalisation agrees with the CPU up to the order
/// of its sums, for wide and tall matrices in a batch, rows with very
/// different scales and previous statistics, and rows longer than a block.
#[test]
fn normalize_rows() {
    let mut p = Pair::new();
    for (batch, rows, cols) in [(3, 8, 600), (2, 600, 8), (1, 1, 1), (4, 37, 1000)] {
        let o = p.zeros(DType::BF16, batch * rows * cols);
        let vals: Vec<f32> =
            (0..batch * rows * cols).map(|i| p.rng.normal() as f32 * (1.0 + (i / cols % 7) as f32)).collect();
        p.set(&o, &vals);
        let v = p.rand(DType::F32, batch * rows, 1e-3);
        let abs: Vec<f32> = {
            let mut x = vec![0.0; batch * rows];
            p.cpu.read_f32(&v.c, &mut x);
            x.iter().map(|a| a.abs()).collect()
        };
        p.set(&v, &abs);
        let s = RowNormStep { beta: 0.95, eps: 1e-7 };
        // Twice, so that the second pass starts from updated statistics
        // (the matrices start equal on both backends each time).
        for _ in 0..2 {
            p.set(&o, &vals);
            p.cpu.normalize_rows(&o.c, &v.c, batch, rows, cols, &s);
            p.gpu.normalize_rows(&o.h, &v.h, batch, rows, cols, &s);
            p.assert_close("normalize_rows v", &v, 1e-12, 1e-5);
            p.assert_close("normalize_rows o", &o, 1e-6, 1.0 / 128.0);
        }
    }
}

/// The Newton–Schulz iteration in BF16 on the GPU agrees with the exact CPU
/// reference, for wide and tall matrices in a batch, at the shapes of
/// routers and larger matrices (and an odd one).
#[test]
fn newton_schulz() {
    let mut p = Pair::new();
    let ns = NewtonSchulz::new(&MuonConfig::default());
    for (batch, r, c) in
        [(3, 128, 128), (2, 192, 64), (2, 96, 160), (1, 8, 768), (2, 256, 512), (1, 512, 96), (1, 37, 53)]
    {
        let n = batch * r * c;
        let g = p.rand(DType::F32, n, 1.0);
        let x = p.zeros(DType::BF16, n);
        p.cpu.normalize(&g.c, &x.c, batch, 1e-7);
        p.gpu.normalize(&g.h, &x.h, batch, 1e-7);
        let y = p.zeros(DType::BF16, n);
        let gram = NewtonSchulz::gram_len(batch, r, c);
        let (a, b) = (p.zeros(DType::BF16, gram), p.zeros(DType::BF16, gram));
        let oc = ns.run(&p.cpu, &x.c, &y.c, &a.c, &b.c, batch, r, c);
        let oh = ns.run(&p.gpu, &x.h, &y.h, &a.h, &b.h, batch, r, c);
        let (mut vc, mut vh) = (vec![0.0f32; n], vec![0.0f32; n]);
        p.cpu.read_f32(&oc, &mut vc);
        p.gpu.read_f32(&oh, &mut vh);
        let diff: f64 = vc.iter().zip(&vh).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
        let norm: f64 = vc.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
        assert!(diff <= 2e-2 * norm, "{}x{}x{}: relative difference {}", batch, r, c, diff / norm);
        // Repeatable: the same inputs give bitwise the same output.
        p.gpu.normalize(&g.h, &x.h, batch, 1e-7);
        let again = ns.run(&p.gpu, &x.h, &y.h, &a.h, &b.h, batch, r, c);
        let mut va = vec![0.0f32; n];
        p.gpu.read_f32(&again, &mut va);
        assert_eq!(va, vh, "{}x{}x{}: not repeatable", batch, r, c);
    }
}

#[test]
fn cross_entropy() {
    let mut p = Pair::new();
    let (n, v) = (77, vocab().size());
    let lg = p.rand(DType::F32, n * v, 3.0);
    let t = p.below(n, v);
    let t = p.ints(&t);
    let w = p.rand(DType::F32, n, 1.0);
    let loss = p.zeros(DType::F32, n);
    let dl = p.zeros(DType::BF16, n * v);
    p.cpu.cross_entropy(&lg.c, &t.c, &w.c, &loss.c, &dl.c, n, v);
    p.gpu.cross_entropy(&lg.h, &t.h, &w.h, &loss.h, &dl.h, n, v);
    p.assert_close("ce loss", &loss, 1e-4, 1e-5);
    p.assert_close("ce dlogits", &dl, 1e-4, 1e-2);
}

#[test]
fn moe_kernels() {
    let mut p = Pair::new();
    let (t, e, k, d) = (300, 16, 2, 40);
    let lg = p.rand(DType::F32, t * e, 2.0);
    let bias = p.rand(DType::F32, e, 0.1);
    let sc = p.zeros(DType::F32, t * e);
    let idx = p.zeros(DType::I32, t * k);
    let gate = p.zeros(DType::F32, t * k);
    p.cpu.router(&lg.c, &bias.c, &sc.c, &idx.c, &gate.c, t, e, k);
    p.gpu.router(&lg.h, &bias.h, &sc.h, &idx.h, &gate.h, t, e, k);
    p.assert_close("router scores", &sc, 1e-6, 1e-5);
    p.assert_close("router idx", &idx, 0.0, 0.0);
    p.assert_close("router gate", &gate, 1e-6, 1e-5);
    let dg = p.rand(DType::F32, t * k, 1.0);
    let dl = p.zeros(DType::BF16, t * e);
    p.cpu.router_bwd(&dg.c, &gate.c, &sc.c, &idx.c, None, &dl.c, t, e, k);
    p.gpu.router_bwd(&dg.h, &gate.h, &sc.h, &idx.h, None, &dl.h, t, e, k);
    p.assert_close("router_bwd", &dl, 1e-4, 1e-2);
    let coef = p.rand(DType::F32, e, 0.01);
    p.cpu.router_bwd(&dg.c, &gate.c, &sc.c, &idx.c, Some(&coef.c), &dl.c, t, e, k);
    p.gpu.router_bwd(&dg.h, &gate.h, &sc.h, &idx.h, Some(&coef.h), &dl.h, t, e, k);
    p.assert_close("router_bwd with balance loss", &dl, 1e-4, 1e-2);

    let mut ihost = vec![0; t * k];
    p.cpu.read_i32(&idx.c, &mut ihost);
    let (routing, src, pos) = michi::arch::march1::stack::Routing::build(&ihost, t, k, e, 64);
    let m = routing.rows;
    let src = p.ints(&src);
    let pos = p.ints(&pos);
    let x = p.rand(DType::BF16, t * d, 1.0);
    let xg = p.rand(DType::BF16, m * d, 1.0);
    p.cpu.gather(&x.c, &src.c, &xg.c, m, d);
    p.gpu.gather(&x.h, &src.h, &xg.h, m, d);
    p.assert_close("gather", &xg, 0.0, 0.0);
    let out = p.rand(DType::BF16, t * d, 1.0);
    p.cpu.combine(&xg.c, &pos.c, Some(&gate.c), &out.c, t, k, d);
    p.gpu.combine(&xg.h, &pos.h, Some(&gate.h), &out.h, t, k, d);
    p.assert_close("combine bf16", &out, 1e-2, 1e-2);
    let yf = p.rand(DType::F32, m * d, 1.0);
    let of = p.rand(DType::F32, t * d, 1.0);
    p.cpu.combine(&yf.c, &pos.c, None, &of.c, t, k, d);
    p.gpu.combine(&yf.h, &pos.h, None, &of.h, t, k, d);
    p.assert_close("combine f32", &of, 1e-5, 1e-5);
    let dout = p.rand(DType::F32, t * d, 1.0);
    let dy = p.zeros(DType::BF16, m * d);
    let dw = p.zeros(DType::F32, t * k);
    p.cpu.combine_bwd(&dout.c, &xg.c, &pos.c, &gate.c, &dy.c, &dw.c, t, k, d);
    p.gpu.combine_bwd(&dout.h, &xg.h, &pos.h, &gate.h, &dy.h, &dw.h, t, k, d);
    p.assert_close("combine_bwd dy", &dy, 1e-3, 1e-2);
    p.assert_close("combine_bwd dw", &dw, 1e-4, 1e-4);
}

/// The whole model: losses and gradients agree within BF16 precision.
#[test]
fn model_forward_backward() {
    // BF16 results rounded on both sides, so that the routing decisions agree.
    let cpu = Cpu::rounding();
    let gpu = Gpu::new(0);
    let cfg = Config::preset("tiny").unwrap();
    let (b, s) = (2, cfg.context);
    let mut mc = Model::new(&cpu, &cfg, b, s, &Passes::train(), Output::Tokens);
    let mut mh = Model::new(&gpu, &cfg, b, s, &Passes::train(), Output::Tokens);
    // BF16-exact weights for both.
    let w: Vec<f32> = mc.layout.arena.init(1).iter().map(|&v| Bf16::to_f32(Bf16::from_f32(v * 3.0))).collect();
    mc.set_weights(&cpu, &w);
    mh.set_weights(&gpu, &w);
    let mut rng = Rng::new(9);
    let n = b * s * cfg.patch;
    // Some media tokens with payloads, so that the media path runs too.
    let mut media = Vec::new();
    let tokens: Vec<u16> = (0..n)
        .map(|i| {
            let t = match rng.below(8) {
                0 => Tokens::media(Media::Visual).id(),
                1 => Tokens::media(Media::Audio).id(),
                _ => rng.below(vocab().size() as u64) as u16,
            };
            if let Some(len) = Tokens::payload_of(t) {
                media.push(MediaItem { index: i, values: (0..len).map(|_| rng.below(256) as u8).collect() });
            }
            t
        })
        .collect();
    let batch = Batch { b, len: s * cfg.patch, tokens, weights: vec![1.0 / n as f32; n], media };
    mc.zero_grads(&cpu);
    mh.zero_grads(&gpu);
    mc.forward(&cpu, &batch, false);
    mh.forward(&gpu, &batch, false);
    let (lc, lh) = (mc.losses(&cpu), mh.losses(&gpu));
    let mean = |l: &[f32]| l.iter().map(|&x| x as f64).sum::<f64>() / l.len() as f64;
    assert!((mean(&lc) - mean(&lh)).abs() < 2e-2, "mean loss cpu {} gpu {}", mean(&lc), mean(&lh));
    assert_eq!(mc.routing_indices(&cpu), mh.routing_indices(&gpu), "routing differs (BF16 noise near a tie?)");
    mc.backward(&cpu);
    mh.backward(&gpu);
    let mut gc = vec![0.0; mc.layout.arena.total];
    let mut gh = vec![0.0; mh.layout.arena.total];
    cpu.read_f32(&mc.grads, &mut gc);
    gpu.read_f32(&mh.grads, &mut gh);
    for e in &mc.layout.arena.entries {
        let r = e.offset..e.offset + e.numel();
        let (c, h) = (&gc[r.clone()], &gh[r]);
        let dot: f64 = c.iter().zip(h).map(|(a, b)| *a as f64 * *b as f64).sum();
        let nc: f64 = c.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
        let nh: f64 = h.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (nc * nh).max(1e-30);
        assert!(cos > 0.99 && (nc / nh - 1.0).abs() < 0.05, "{}: cosine {} norms cpu {} gpu {}", e.name, cos, nc, nh);
    }
}

/// The embedding pass of the whole model: embeddings and gradients agree
/// within BF16 precision.
#[test]
fn embedding_model_forward_backward() {
    let cpu = Cpu::rounding();
    let gpu = Gpu::new(0);
    let cfg = Config::preset("tiny").unwrap();
    let p = cfg.patch;
    let mut rng = Rng::new(4);
    let seqs: Vec<Vec<u16>> = [1, p, 2 * p + 1, (cfg.context - 1) * p]
        .iter()
        .map(|&n| (0..n).map(|_| rng.below(vocab().size() as u64) as u16).collect())
        .collect();
    let len = cfg.context * p;
    for pooling in [Pooling::Last, Pooling::Mean] {
        let mut mc = Model::new(&cpu, &cfg, seqs.len(), cfg.context, &Passes::train(), Output::Embedding);
        let mut mg = Model::new(&gpu, &cfg, seqs.len(), cfg.context, &Passes::train(), Output::Embedding);
        let w: Vec<f32> = mc.layout.arena.init(2).iter().map(|&v| Bf16::to_f32(Bf16::from_f32(v * 3.0))).collect();
        mc.set_weights(&cpu, &w);
        mg.set_weights(&gpu, &w);
        mc.zero_grads(&cpu);
        mg.zero_grads(&gpu);
        mc.embed_forward(&cpu, &seqs, len, pooling, false);
        mg.embed_forward(&gpu, &seqs, len, pooling, false);
        assert_eq!(mc.routing_indices(&cpu), mg.routing_indices(&gpu), "routing differs (BF16 noise near a tie?)");
        let (ec, eg) = (mc.embeddings(&cpu), mg.embeddings(&gpu));
        let scale = ec.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        for (i, (a, b)) in ec.iter().zip(&eg).enumerate() {
            assert!((a - b).abs() <= 2e-2 * scale, "{:?} embedding element {}: cpu {} gpu {}", pooling, i, a, b);
        }
        let g: Vec<f32> = (0..ec.len()).map(|_| rng.normal() as f32).collect();
        mc.embed_backward(&cpu, &g);
        mg.embed_backward(&gpu, &g);
        let mut gc = vec![0.0; mc.layout.arena.total];
        let mut gg = vec![0.0; mg.layout.arena.total];
        cpu.read_f32(&mc.grads, &mut gc);
        gpu.read_f32(&mg.grads, &mut gg);
        let (start, _) = mc.layout.local_range();
        for e in mc.layout.arena.entries.iter().filter(|e| e.offset < start) {
            let r = e.offset..e.offset + e.numel();
            let (c, h) = (&gc[r.clone()], &gg[r]);
            let dot: f64 = c.iter().zip(h).map(|(a, b)| *a as f64 * *b as f64).sum();
            let nc: f64 = c.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let nh: f64 = h.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            if nc == 0.0 {
                // Parameters an embedding pass does not use (the media
                // projections without media inputs) get no gradient.
                assert_eq!(nh, 0.0, "{:?} {}: gradient on the GPU only", pooling, e.name);
                continue;
            }
            let cos = dot / (nc * nh).max(1e-30);
            assert!(
                cos > 0.99 && (nc / nh - 1.0).abs() < 0.05,
                "{:?} {}: cosine {} norms cpu {} gpu {}",
                pooling,
                e.name,
                cos,
                nc,
                nh
            );
        }
        assert!(gg[start..].iter().all(|&x| x == 0.0), "the local stack received a gradient");
    }
}
