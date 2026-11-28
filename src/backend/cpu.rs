//! Reference backend on the CPU.
//!
//! Every buffer is stored as 32-bit words: F32 and BF16 buffers hold f32
//! values, I32 buffers hold i32 values. By default BF16 buffers are *not*
//! rounded, so the backend computes in exact f32 ([`Cpu::new`]);
//! [`Cpu::rounding`] instead rounds every BF16 result to BF16, like a device
//! backend. The code favours being obviously correct over speed; it is meant
//! for tests and small debugging runs.

use std::sync::Arc;

use super::{AdamWStep, Backend, Buf, DType, DescentStep, Gemm, Host, NesterovStep, Permute, RowNormStep};

/// Host memory of the CPU backend: `len` 32-bit words owned through a raw
/// pointer, so that views of disjoint ranges never create overlapping Rust
/// references to the whole allocation.
pub struct CpuMem {
    ptr: *mut u32,
    len: usize,
}

impl CpuMem {
    fn new(len: usize) -> Self {
        let words: Box<[u32]> = vec![0u32; len].into_boxed_slice();
        CpuMem { ptr: Box::into_raw(words) as *mut u32, len }
    }

    /// The words `offset..offset + len`.
    #[allow(clippy::mut_from_ref)]
    fn words(&self, offset: usize, len: usize) -> &mut [u32] {
        assert!(offset + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(offset), len) }
    }
}

impl Drop for CpuMem {
    fn drop(&mut self) {
        unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr, self.len))) };
    }
}

// SAFETY: the CPU backend runs every operation on the calling thread, one at
// a time; buffers are never accessed concurrently.
unsafe impl Send for CpuMem {}
unsafe impl Sync for CpuMem {}

/// The CPU reference backend.
#[derive(Default)]
pub struct Cpu {
    round_bf16: bool,
}

impl Cpu {
    /// Exact f32 arithmetic, also for BF16 buffers.
    pub fn new() -> Self {
        Cpu { round_bf16: false }
    }

    /// Round every value stored into a BF16 buffer to BF16.
    pub fn rounding() -> Self {
        Cpu { round_bf16: true }
    }

    /// Apply BF16 rounding to an output buffer when enabled.
    fn fin(&self, buf: &Buf<Cpu>) {
        if self.round_bf16 && buf.dtype == DType::BF16 {
            for v in Self::f(buf) {
                *v = crate::util::Bf16::to_f32(crate::util::Bf16::from_f32(*v));
            }
        }
    }

    /// The elements of a buffer as f32. The returned slice aliases the
    /// buffer; callers must not hold two overlapping mutable views.
    #[allow(clippy::mut_from_ref)]
    fn f(buf: &Buf<Cpu>) -> &mut [f32] {
        assert!(matches!(buf.dtype, DType::F32 | DType::BF16), "expected a float buffer, got {}", buf.dtype.name());
        let w = buf.mem.words(buf.offset, buf.len);
        unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut f32, w.len()) }
    }

    #[allow(clippy::mut_from_ref)]
    fn i(buf: &Buf<Cpu>) -> &mut [i32] {
        assert_eq!(buf.dtype, DType::I32, "expected an I32 buffer");
        let w = buf.mem.words(buf.offset, buf.len);
        unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut i32, w.len()) }
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
}

impl Backend for Cpu {
    type Mem = CpuMem;

    fn open(_device: i32) -> Self {
        Cpu::new()
    }

    fn name(&self) -> String {
        "cpu".to_string()
    }

    fn alloc(&self, dtype: DType, len: usize) -> Buf<Self> {
        Buf { mem: Arc::new(CpuMem::new(len)), offset: 0, len, dtype }
    }

    fn write(&self, dst: &Buf<Self>, src: Host) {
        let fin_dst = dst.clone();
        {
            assert_eq!(dst.len, src.len(), "write: length mismatch");
            match (dst.dtype, src) {
                (DType::F32, Host::F32(s)) => Self::f(dst).copy_from_slice(s),
                (DType::BF16, Host::BF16(s)) => {
                    for (d, b) in Self::f(dst).iter_mut().zip(s) {
                        *d = f32::from_bits((*b as u32) << 16);
                    }
                }
                (DType::I32, Host::I32(s)) => Self::i(dst).copy_from_slice(s),
                (DType::BF16, Host::F32(s)) => Self::f(dst).copy_from_slice(s),
                (t, _) => panic!("write: type mismatch ({})", t.name()),
            }
        }
        self.fin(&fin_dst);
    }

    fn read_f32(&self, src: &Buf<Self>, dst: &mut [f32]) {
        dst.copy_from_slice(Self::f(src));
    }

    fn read_i32(&self, src: &Buf<Self>, dst: &mut [i32]) {
        dst.copy_from_slice(Self::i(src));
    }

    fn zero(&self, dst: &Buf<Self>) {
        dst.mem.words(dst.offset, dst.len).fill(0);
    }

    fn copy(&self, src: &Buf<Self>, dst: &Buf<Self>) {
        assert!(src.dtype == dst.dtype && src.len == dst.len, "copy: mismatch");
        let tmp: Vec<u32> = src.mem.words(src.offset, src.len).to_vec();
        dst.mem.words(dst.offset, dst.len).copy_from_slice(&tmp);
    }

    fn sync(&self) {}

    fn memory_info(&self) -> Option<(usize, usize)> {
        None
    }

    fn gemm(&self, g: &Gemm<Self>) {
        let fin_g_c = g.c.clone();
        {
            g.validate();
            let a = Self::f(g.a).to_vec();
            let b = Self::f(g.b).to_vec();
            let c = Self::f(g.c);
            for batch in 0..g.batch {
                let (oa, ob, oc) = (batch * g.stride_a, batch * g.stride_b, batch * g.stride_c);
                for i in 0..g.m {
                    for j in 0..g.n {
                        let mut acc = 0.0f32;
                        for p in 0..g.k {
                            let av = if g.trans_a { a[oa + p * g.lda + i] } else { a[oa + i * g.lda + p] };
                            let bv = if g.trans_b { b[ob + j * g.ldb + p] } else { b[ob + p * g.ldb + j] };
                            acc += av * bv;
                        }
                        let dst = &mut c[oc + i * g.ldc + j];
                        *dst = if g.beta == 0.0 { g.alpha * acc } else { g.alpha * acc + g.beta * *dst };
                    }
                }
            }
        }
        self.fin(&fin_g_c);
    }

    fn to_bf16(&self, src: &Buf<Self>, dst: &Buf<Self>) {
        let fin_dst = dst.clone();
        {
            assert!(src.dtype == DType::F32 && dst.dtype == DType::BF16 && src.len == dst.len);
            let s = Self::f(src).to_vec();
            Self::f(dst).copy_from_slice(&s);
        }
        self.fin(&fin_dst);
    }

    fn add(&self, src: &Buf<Self>, dst: &Buf<Self>) {
        assert!(src.dtype == DType::F32 && dst.dtype == DType::F32 && src.len == dst.len, "add: bad operands");
        let s = Self::f(src).to_vec();
        for (d, v) in Self::f(dst).iter_mut().zip(s) {
            *d += v;
        }
    }

    fn sum_squares(&self, x: &Buf<Self>) -> f64 {
        assert_eq!(x.dtype, DType::F32, "sum_squares: F32 buffer expected");
        Self::f(x).iter().map(|&v| v as f64 * v as f64).sum()
    }

    fn adamw(&self, p: &Buf<Self>, m: &Buf<Self>, v: &Buf<Self>, g: &Buf<Self>, w: &Buf<Self>, u: &AdamWStep) {
        let n = p.len;
        assert!([p, m, v, g].iter().all(|b| b.dtype == DType::F32 && b.len == n), "adamw: bad operands");
        assert!(w.dtype == DType::BF16 && w.len == n, "adamw: bad operands");
        let fin_w = w.clone();
        {
            let g = Self::f(g).to_vec();
            let (p, m, v, w) = (Self::f(p), Self::f(m), Self::f(v), Self::f(w));
            for i in 0..n {
                (p[i], m[i], v[i]) = u.apply(p[i], m[i], v[i], g[i]);
                w[i] = p[i];
            }
        }
        self.fin(&fin_w);
    }

    fn nesterov(&self, m: &Buf<Self>, g: &Buf<Self>, u: &Buf<Self>, s: &NesterovStep) {
        let n = m.len;
        assert!([m, g, u].iter().all(|b| b.dtype == DType::F32 && b.len == n), "nesterov: bad operands");
        let g = Self::f(g).to_vec();
        let (m, u) = (Self::f(m), Self::f(u));
        for i in 0..n {
            (m[i], u[i]) = s.apply(m[i], g[i]);
        }
    }

    fn normalize(&self, x: &Buf<Self>, y: &Buf<Self>, batch: usize, eps: f32) {
        assert!(x.dtype == DType::F32 && y.dtype == DType::BF16 && x.len == y.len, "normalize: bad operands");
        assert!(batch > 0 && x.len.is_multiple_of(batch), "normalize: length is not a multiple of batch");
        let n = x.len / batch;
        let fin_y = y.clone();
        {
            let (x, y) = (Self::f(x).to_vec(), Self::f(y));
            for b in 0..batch {
                let (xb, yb) = (&x[b * n..][..n], &mut y[b * n..][..n]);
                let norm = xb.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt() as f32;
                let den = norm + eps;
                for (yi, &xi) in yb.iter_mut().zip(xb) {
                    *yi = xi / den;
                }
            }
        }
        self.fin(&fin_y);
    }

    fn normalize_rows(&self, o: &Buf<Self>, v: &Buf<Self>, batch: usize, rows: usize, cols: usize, s: &RowNormStep) {
        assert!(o.dtype == DType::BF16 && v.dtype == DType::F32, "normalize_rows: bad operands");
        assert!(o.len == batch * rows * cols && v.len == batch * rows, "normalize_rows: bad lengths");
        let fin_o = o.clone();
        {
            let (o, v) = (Self::f(o), Self::f(v));
            let mut d = vec![0.0f32; rows];
            for b in 0..batch {
                let (ob, vb) = (&mut o[b * rows * cols..][..rows * cols], &mut v[b * rows..][..rows]);
                let mut total = 0.0f64;
                for r in 0..rows {
                    let ss = ob[r * cols..][..cols].iter().map(|&x| x as f64 * x as f64).sum::<f64>() as f32;
                    let (vr, dr, t) = s.row(vb[r], ss, cols);
                    (vb[r], d[r]) = (vr, dr);
                    total += t as f64;
                }
                let den = s.matrix(total as f32, rows, cols);
                for r in 0..rows {
                    for x in &mut ob[r * cols..][..cols] {
                        *x = (*x / d[r]) / den;
                    }
                }
            }
        }
        self.fin(&fin_o);
    }

    fn descend(&self, p: &Buf<Self>, d: &Buf<Self>, w: &Buf<Self>, s: &DescentStep) {
        let n = p.len;
        assert!(p.dtype == DType::F32 && p.len == n, "descend: bad operands");
        assert!(d.dtype == DType::BF16 && w.dtype == DType::BF16 && d.len == n && w.len == n, "descend: bad operands");
        let fin_w = w.clone();
        {
            let d = Self::f(d).to_vec();
            let (p, w) = (Self::f(p), Self::f(w));
            for i in 0..n {
                p[i] = s.apply(p[i], d[i]);
                w[i] = p[i];
            }
        }
        self.fin(&fin_w);
    }

    fn embedding(&self, ids: &Buf<Self>, table: &Buf<Self>, out: &Buf<Self>, n: usize, e: usize, accumulate: bool) {
        let fin_out = out.clone();
        {
            let (ids, table, out) = (Self::i(ids), Self::f(table).to_vec(), Self::f(out));
            for r in 0..n {
                let src = &table[ids[r] as usize * e..][..e];
                let dst = &mut out[r * e..][..e];
                for c in 0..e {
                    dst[c] = if accumulate { dst[c] + src[c] } else { src[c] };
                }
            }
        }
        self.fin(&fin_out);
    }

    fn embedding_bwd(&self, ids: &Buf<Self>, dout: &Buf<Self>, dtable: &Buf<Self>, n: usize, e: usize, vocab: usize) {
        let (ids, dout, dtable) = (Self::i(ids), Self::f(dout), Self::f(dtable));
        for r in 0..n {
            let v = ids[r] as usize;
            assert!(v < vocab, "embedding_bwd: id {} out of range", v);
            for c in 0..e {
                dtable[v * e + c] += dout[r * e + c];
            }
        }
    }

    fn rmsnorm(&self, x: &Buf<Self>, w: &Buf<Self>, y: &Buf<Self>, rstd: &Buf<Self>, rows: usize, d: usize, eps: f32) {
        let fin_y = y.clone();
        {
            let (x, w, rs) = (Self::f(x).to_vec(), Self::f(w), Self::f(rstd));
            let y = Self::f(y);
            for r in 0..rows {
                let xr = &x[r * d..][..d];
                let ms = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
                let s = 1.0 / (ms + eps).sqrt();
                rs[r] = s;
                for c in 0..d {
                    y[r * d + c] = xr[c] * s * w[c];
                }
            }
        }
        self.fin(&fin_y);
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
        let (dy, x, w, rs) = (Self::f(dy).to_vec(), Self::f(x).to_vec(), Self::f(w).to_vec(), Self::f(rstd).to_vec());
        let dx = Self::f(dx);
        let dw = Self::f(dw);
        for r in 0..rows {
            let s = rs[r];
            let mut dot = 0.0f32;
            for c in 0..d {
                dot += dy[r * d + c] * w[c] * x[r * d + c] * s;
            }
            dot /= d as f32;
            for c in 0..d {
                let xhat = x[r * d + c] * s;
                dx[r * d + c] += s * (dy[r * d + c] * w[c] - xhat * dot);
                dw[c] += dy[r * d + c] * xhat;
            }
        }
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
        let fin_x = x.clone();
        {
            let x = Self::f(x);
            let half = head_dim / 2;
            for r in 0..rows {
                let pos = (r % pos_mod) as f32;
                for h in 0..heads {
                    let v = &mut x[r * row_stride + h * head_dim..][..head_dim];
                    for i in 0..half {
                        let freq = theta.powf(-2.0 * i as f32 / head_dim as f32);
                        let (mut s, c) = (pos * freq).sin_cos();
                        if inverse {
                            s = -s;
                        }
                        let (a, b) = (v[i], v[i + half]);
                        v[i] = a * c - b * s;
                        v[i + half] = a * s + b * c;
                    }
                }
            }
        }
        self.fin(&fin_x);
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
        let fin_rows = rows.clone();
        let fin_heads = heads.clone();
        {
            let (rows, heads) = (Self::f(rows), Self::f(heads));
            for bi in 0..b {
                for si in 0..s {
                    for hi in 0..h {
                        for i in 0..hd {
                            let r = (bi * s + si) * row_stride + col + hi * hd + i;
                            let q = ((bi * h + hi) * s + si) * hd + i;
                            match dir {
                                Permute::ToHeads => heads[q] = rows[r],
                                Permute::ToRows => rows[r] = heads[q],
                            }
                        }
                    }
                }
            }
        }
        self.fin(&fin_rows);
        self.fin(&fin_heads);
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
        let fin_o = o.clone();
        {
            let (q, k, v) = (Self::f(q).to_vec(), Self::f(k).to_vec(), Self::f(v).to_vec());
            let (o, lse) = (Self::f(o), Self::f(lse));
            for h in 0..heads {
                let base = h * s * hd;
                for i in 0..s {
                    let sc: Vec<f32> = (0..=i)
                        .map(|j| (0..hd).map(|c| q[base + i * hd + c] * k[base + j * hd + c]).sum::<f32>() * scale)
                        .collect();
                    let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = sc.iter().map(|x| (x - m).exp()).sum();
                    lse[h * s + i] = m + sum.ln();
                    for c in 0..hd {
                        o[base + i * hd + c] = (0..=i).map(|j| (sc[j] - m).exp() / sum * v[base + j * hd + c]).sum();
                    }
                }
            }
        }
        self.fin(&fin_o);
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
        let (fin_dq, fin_dk, fin_dv) = (dq.clone(), dk.clone(), dv.clone());
        {
            let (q, k, v, o, d_o, lse) = (
                Self::f(q).to_vec(),
                Self::f(k).to_vec(),
                Self::f(v).to_vec(),
                Self::f(o).to_vec(),
                Self::f(dout).to_vec(),
                Self::f(lse).to_vec(),
            );
            let delta = Self::f(delta);
            let (dq, dk, dv) = (Self::f(dq), Self::f(dk), Self::f(dv));
            for h in 0..heads {
                let base = h * s * hd;
                dq[base..base + s * hd].fill(0.0);
                dk[base..base + s * hd].fill(0.0);
                dv[base..base + s * hd].fill(0.0);
                for i in 0..s {
                    delta[h * s + i] = (0..hd).map(|c| d_o[base + i * hd + c] * o[base + i * hd + c]).sum();
                }
                for i in 0..s {
                    for j in 0..=i {
                        let dot: f32 = (0..hd).map(|c| q[base + i * hd + c] * k[base + j * hd + c]).sum();
                        let p = (dot * scale - lse[h * s + i]).exp();
                        let dp: f32 = (0..hd).map(|c| d_o[base + i * hd + c] * v[base + j * hd + c]).sum();
                        let ds = p * (dp - delta[h * s + i]);
                        for c in 0..hd {
                            dv[base + j * hd + c] += p * d_o[base + i * hd + c];
                            dq[base + i * hd + c] += ds * scale * k[base + j * hd + c];
                            dk[base + j * hd + c] += ds * scale * q[base + i * hd + c];
                        }
                    }
                }
            }
        }
        self.fin(&fin_dq);
        self.fin(&fin_dk);
        self.fin(&fin_dv);
    }

    fn local_attn(&self, qkv: &Buf<Self>, out: &Buf<Self>, n: usize, p: usize, h: usize, hd: usize, scale: f32) {
        let fin_out = out.clone();
        {
            let (qkv, out) = (Self::f(qkv).to_vec(), Self::f(out));
            let d = h * hd;
            let at = |row: usize, part: usize, head: usize, c: usize| qkv[row * 3 * d + part * d + head * hd + c];
            for base in (0..n).step_by(p) {
                for head in 0..h {
                    for i in 0..p {
                        let s: Vec<f32> = (0..=i)
                            .map(|j| {
                                (0..hd).map(|c| at(base + i, 0, head, c) * at(base + j, 1, head, c)).sum::<f32>()
                                    * scale
                            })
                            .collect();
                        let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let sum: f32 = s.iter().map(|v| (v - m).exp()).sum();
                        for c in 0..hd {
                            let mut acc = 0.0;
                            for j in 0..=i {
                                acc += (s[j] - m).exp() / sum * at(base + j, 2, head, c);
                            }
                            out[(base + i) * d + head * hd + c] = acc;
                        }
                    }
                }
            }
        }
        self.fin(&fin_out);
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
        let fin_dqkv = dqkv.clone();
        {
            let (qkv, dout) = (Self::f(qkv).to_vec(), Self::f(dout).to_vec());
            let dqkv = Self::f(dqkv);
            let d = h * hd;
            let at = |row: usize, part: usize, head: usize, c: usize| qkv[row * 3 * d + part * d + head * hd + c];
            for base in (0..n).step_by(p) {
                for head in 0..h {
                    // probs[i][j] and dS[i][j]
                    let mut pr = vec![0.0f32; p * p];
                    let mut dsm = vec![0.0f32; p * p];
                    for i in 0..p {
                        let s: Vec<f32> = (0..=i)
                            .map(|j| {
                                (0..hd).map(|c| at(base + i, 0, head, c) * at(base + j, 1, head, c)).sum::<f32>()
                                    * scale
                            })
                            .collect();
                        let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let sum: f32 = s.iter().map(|v| (v - m).exp()).sum();
                        let dpv: Vec<f32> = (0..=i)
                            .map(|j| {
                                (0..hd).map(|c| dout[(base + i) * d + head * hd + c] * at(base + j, 2, head, c)).sum()
                            })
                            .collect();
                        let mut dot = 0.0;
                        for j in 0..=i {
                            pr[i * p + j] = (s[j] - m).exp() / sum;
                            dot += pr[i * p + j] * dpv[j];
                        }
                        for j in 0..=i {
                            dsm[i * p + j] = pr[i * p + j] * (dpv[j] - dot) * scale;
                        }
                    }
                    for i in 0..p {
                        for c in 0..hd {
                            let dq: f32 = (0..=i).map(|j| dsm[i * p + j] * at(base + j, 1, head, c)).sum();
                            let dk: f32 = (i..p).map(|a| dsm[a * p + i] * at(base + a, 0, head, c)).sum();
                            let dv: f32 = (i..p).map(|a| pr[a * p + i] * dout[(base + a) * d + head * hd + c]).sum();
                            let row = (base + i) * 3 * d + head * hd + c;
                            dqkv[row] = dq;
                            dqkv[row + d] = dk;
                            dqkv[row + 2 * d] = dv;
                        }
                    }
                }
            }
        }
        self.fin(&fin_dqkv);
    }

    fn swiglu(&self, hx: &Buf<Self>, a: &Buf<Self>, m: usize, f: usize) {
        let fin_a = a.clone();
        {
            let (hx, a) = (Self::f(hx).to_vec(), Self::f(a));
            for r in 0..m {
                for c in 0..f {
                    let g = hx[r * 2 * f + c];
                    let u = hx[r * 2 * f + f + c];
                    a[r * f + c] = g * Self::sigmoid(g) * u;
                }
            }
        }
        self.fin(&fin_a);
    }

    fn swiglu_bwd(&self, hx: &Buf<Self>, da: &Buf<Self>, dh: &Buf<Self>, m: usize, f: usize) {
        let fin_dh = dh.clone();
        {
            let (hx, da) = (Self::f(hx).to_vec(), Self::f(da).to_vec());
            let dh = Self::f(dh);
            for r in 0..m {
                for c in 0..f {
                    let g = hx[r * 2 * f + c];
                    let u = hx[r * 2 * f + f + c];
                    let s = Self::sigmoid(g);
                    let d = da[r * f + c];
                    dh[r * 2 * f + c] = d * u * s * (1.0 + g * (1.0 - s));
                    dh[r * 2 * f + f + c] = d * g * s;
                }
            }
        }
        self.fin(&fin_dh);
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
        let fin_dlogits = dlogits.clone();
        {
            let (lg, t, w) = (Self::f(logits).to_vec(), Self::i(targets), Self::f(weight));
            let (loss, dl) = (Self::f(loss), Self::f(dlogits));
            for r in 0..n {
                let row = &lg[r * v..][..v];
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
                let tr = t[r] as usize;
                loss[r] = lse - row[tr];
                for j in 0..v {
                    let pj = (row[j] - lse).exp();
                    dl[r * v + j] = w[r] * (pj - if j == tr { 1.0 } else { 0.0 });
                }
            }
        }
        self.fin(&fin_dlogits);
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
        let (lg, bias) = (Self::f(logits).to_vec(), Self::f(bias).to_vec());
        let (sc, idx, gate) = (Self::f(scores), Self::i(idx), Self::f(gate));
        for r in 0..t {
            for j in 0..e {
                sc[r * e + j] = Self::sigmoid(lg[r * e + j]);
            }
            let mut taken = vec![false; e];
            let mut total = 0.0;
            for a in 0..k {
                let mut best: Option<usize> = None;
                for j in 0..e {
                    if taken[j] {
                        continue;
                    }
                    let v = sc[r * e + j] + bias[j];
                    if best.is_none_or(|b| v > sc[r * e + b] + bias[b]) {
                        best = Some(j);
                    }
                }
                let b = best.unwrap();
                taken[b] = true;
                idx[r * k + a] = b as i32;
                total += sc[r * e + b];
            }
            // sigmoid can underflow to 0 for every selected expert; avoid 0 / 0.
            let total = total.max(1e-30);
            for a in 0..k {
                gate[r * k + a] = sc[r * e + idx[r * k + a] as usize] / total;
            }
        }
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
        let fin_dlogits = dlogits.clone();
        {
            let (dg, g, sc, idx) = (Self::f(dgate), Self::f(gate), Self::f(scores), Self::i(idx));
            let aux = aux.map(|a| Self::f(a).to_vec());
            let dl = Self::f(dlogits);
            for r in 0..t {
                let total: f32 = (0..k).map(|a| sc[r * e + idx[r * k + a] as usize]).sum::<f32>().max(1e-30);
                let dot: f32 = (0..k).map(|a| dg[r * k + a] * g[r * k + a]).sum();
                // gradient with respect to the scores s
                let mut ds = vec![0.0f32; e];
                for a in 0..k {
                    ds[idx[r * k + a] as usize] = (dg[r * k + a] - dot) / total;
                }
                if let Some(c) = &aux {
                    let z: f32 = sc[r * e..][..e].iter().sum::<f32>().max(1e-30);
                    let cdot: f32 = (0..e).map(|j| c[j] * sc[r * e + j]).sum::<f32>() / z;
                    for j in 0..e {
                        ds[j] += (c[j] - cdot) / z;
                    }
                }
                for j in 0..e {
                    let s = sc[r * e + j];
                    dl[r * e + j] = ds[j] * s * (1.0 - s);
                }
            }
        }
        self.fin(&fin_dlogits);
    }

    fn gather(&self, src: &Buf<Self>, rows: &Buf<Self>, dst: &Buf<Self>, m: usize, d: usize) {
        let fin_dst = dst.clone();
        {
            let (src, rows) = (Self::f(src).to_vec(), Self::i(rows));
            let dst = Self::f(dst);
            for i in 0..m {
                let r = rows[i];
                for c in 0..d {
                    dst[i * d + c] = if r < 0 { 0.0 } else { src[r as usize * d + c] };
                }
            }
        }
        self.fin(&fin_dst);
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
        let fin_out = out.clone();
        {
            assert_eq!(y.dtype, out.dtype, "combine: y and out must have the same type");
            let (y, pos) = (Self::f(y).to_vec(), Self::i(pos));
            let w = w.map(|w| Self::f(w).to_vec());
            let out = Self::f(out);
            for t in 0..tokens {
                for c in 0..d {
                    let mut acc = out[t * d + c];
                    for j in 0..k {
                        let wj = w.as_ref().map_or(1.0, |w| w[t * k + j]);
                        acc += wj * y[pos[t * k + j] as usize * d + c];
                    }
                    out[t * d + c] = acc;
                }
            }
        }
        self.fin(&fin_out);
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
        let fin_dy = dy.clone();
        {
            let (dout, y, pos, w) = (Self::f(dout).to_vec(), Self::f(y).to_vec(), Self::i(pos), Self::f(w).to_vec());
            let (dy, dw) = (Self::f(dy), Self::f(dw));
            for t in 0..tokens {
                for j in 0..k {
                    let p = pos[t * k + j] as usize;
                    let mut dot = 0.0;
                    for c in 0..d {
                        dot += dout[t * d + c] * y[p * d + c];
                        dy[p * d + c] = w[t * k + j] * dout[t * d + c];
                    }
                    dw[t * k + j] = dot;
                }
            }
        }
        self.fin(&fin_dy);
    }
}
