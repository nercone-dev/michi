//! AdamW with f32 master weights, on the host or on a device.
//!
//! The device holds BF16 weights and F32 gradients. With [`AdamW`] the
//! optimizer state is in host memory: after each step the gradients are
//! copied to the host, the f32 master copy and its moments are updated there,
//! and the new BF16 weights are copied back. That keeps device memory free
//! (a 2B model trains on a 16 GB GPU), at the cost of moving 6 bytes per
//! parameter over the bus and updating on the host every step.
//!
//! [`DeviceOptimizer`] keeps the same state in device memory (12 more bytes
//! per parameter) and updates it with one fused kernel ([`Backend::adamw`]),
//! so a step moves nothing over the bus. Both compute every element with
//! [`AdamWStep::apply`], so they give the same results.
//!
//! [`DeviceOptimizer`] can instead update the hidden matrices of the model
//! with Muon ([`MuonPlan`]; Jordan et al. 2024): each matrix moves along the
//! orthogonalised Nesterov momentum of its gradient ([`NewtonSchulz`]),
//! scaled so that the update has the RMS of an AdamW update (Liu et al.
//! 2025). Muon keeps its momentum in the arena's first moment `m`; `v` is
//! unused, or holds NorMuon's row statistics (`row_norm`), so checkpoints
//! have the same form for every rule. With the state on the host,
//! [`HostMuon`] runs the same Muon update: the momentum and the descent on
//! the host, Newton–Schulz on the first device.

use crate::arch::params::{Matrices, ParamLayout};
use crate::backend::{AdamWStep, Backend, Buf, DType, DescentStep, Gemm, Host, NesterovStep, RowNormStep};
use crate::config::{MuonConfig, OptimizerConfig};
use crate::util::Bf16;

pub struct AdamW {
    pub master: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// Steps taken.
    pub t: u64,
    /// `(start, end)` ranges of the arena that receive weight decay.
    decay: Vec<(usize, usize)>,
    /// `(start, end)` ranges of the arena that are not updated at all.
    frozen: Vec<(usize, usize)>,
    /// `(start, end)` ranges of the arena that another rule updates
    /// ([`HostMuon`]).
    excluded: Vec<(usize, usize)>,
    /// [`Self::segments`], kept for [`Self::apply`].
    updated: Vec<(usize, usize, bool)>,
    threads: usize,
}

/// Result of one step.
#[derive(Clone, Copy, Debug)]
pub struct StepStats {
    /// Global gradient norm before clipping.
    pub grad_norm: f64,
}

/// The constants of one optimizer step, from [`AdamW::prepare`], applied to
/// the arena piece by piece with [`AdamW::apply`].
#[derive(Clone, Copy, Debug)]
pub struct Update {
    lr: f32,
    /// `lr / (1 - beta1^t)`
    step: f32,
    /// `sqrt(1 - beta2^t)`
    bc2_sqrt: f32,
    /// Factor on the gradient from norm clipping.
    clip: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
}

impl Update {
    /// Begin step `*t + 1` with learning rate `lr` for gradients of global
    /// norm `grad_norm`. A non-finite norm is an error and changes nothing;
    /// otherwise `*t` advances.
    pub fn next(t: &mut u64, grad_norm: f64, lr: f32, cfg: &OptimizerConfig) -> Result<Update, String> {
        if !grad_norm.is_finite() {
            return Err(format!("gradient norm is {}; step skipped", grad_norm));
        }
        let clip = if cfg.grad_clip > 0.0 && grad_norm > cfg.grad_clip as f64 {
            (cfg.grad_clip as f64 / grad_norm) as f32
        } else {
            1.0
        };
        *t += 1;
        let (b1, b2) = (cfg.beta1, cfg.beta2);
        let bc1 = 1.0 - (b1 as f64).powi(*t as i32);
        let bc2 = 1.0 - (b2 as f64).powi(*t as i32);
        Ok(Update {
            lr,
            step: (lr as f64 / bc1) as f32,
            bc2_sqrt: bc2.sqrt() as f32,
            clip,
            beta1: b1,
            beta2: b2,
            eps: cfg.eps,
            weight_decay: cfg.weight_decay,
        })
    }

    /// The per-element constants for elements with or without weight decay.
    pub fn element(&self, decays: bool) -> AdamWStep {
        AdamWStep {
            clip: self.clip,
            beta1: self.beta1,
            beta2: self.beta2,
            step: self.step,
            bc2_sqrt: self.bc2_sqrt,
            eps: self.eps,
            decay: if decays { self.lr * self.weight_decay } else { 0.0 },
        }
    }
}

/// Whether `i` lies in one of the sorted, disjoint `ranges`, advancing the
/// cursor `ri` (indices must be visited in increasing order).
fn in_ranges(ranges: &[(usize, usize)], ri: &mut usize, i: usize) -> bool {
    while *ri < ranges.len() && ranges[*ri].1 <= i {
        *ri += 1;
    }
    *ri < ranges.len() && ranges[*ri].0 <= i
}

impl AdamW {
    /// `threads`: worker threads for the update (0: all available).
    pub fn new(layout: &ParamLayout, master: Vec<f32>, threads: usize) -> AdamW {
        assert_eq!(master.len(), layout.total);
        let n = master.len();
        let decay = layout.decay_ranges();
        let threads = if threads > 0 { threads } else { std::thread::available_parallelism().map_or(1, |n| n.get()) };
        let mut a = AdamW {
            master,
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
            decay,
            frozen: Vec::new(),
            excluded: Vec::new(),
            updated: Vec::new(),
            threads,
        };
        a.updated = a.segments();
        a
    }

    /// Restore state saved by a checkpoint.
    pub fn restore(layout: &ParamLayout, master: Vec<f32>, m: Vec<f32>, v: Vec<f32>, t: u64, threads: usize) -> AdamW {
        assert!(m.len() == master.len() && v.len() == master.len());
        let mut a = AdamW::new(layout, master, threads);
        a.m = m;
        a.v = v;
        a.t = t;
        a
    }

    /// Leave the arena ranges `ranges` (`(start, end)`) unchanged by every
    /// later step: no gradient update, no weight decay, moments untouched.
    pub fn freeze(&mut self, mut ranges: Vec<(usize, usize)>) {
        ranges.sort();
        assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0), "frozen ranges overlap");
        assert!(ranges.iter().all(|r| r.0 <= r.1 && r.1 <= self.master.len()), "frozen range out of bounds");
        self.frozen = ranges;
        self.updated = self.segments_excluding(&self.excluded.clone());
    }

    /// Leave the arena ranges `ranges` to another update rule: later steps
    /// neither update them nor touch their moments, but
    /// [`Self::apply`] still writes their (current) BF16 weights.
    pub fn exclude(&mut self, ranges: Vec<(usize, usize)>) {
        assert!(ranges.iter().all(|r| r.0 <= r.1 && r.1 <= self.master.len()), "excluded range out of bounds");
        self.excluded = ranges;
        self.updated = self.segments_excluding(&self.excluded.clone());
    }

    /// Whether [`Self::apply`] updates any element of `start..end`.
    pub fn updates_any(&self, start: usize, end: usize) -> bool {
        let from = self.updated.partition_point(|r| r.1 <= start);
        self.updated.get(from).is_some_and(|r| r.0 < end)
    }

    /// `(start, end)` pieces of `0..n` for the update threads.
    fn chunks(&self, n: usize) -> Vec<(usize, usize)> {
        let per = n.div_ceil(self.threads).max(1 << 16);
        (0..n).step_by(per).map(|s| (s, (s + per).min(n))).collect()
    }

    /// Global L2 norm of `grads` (f64 accumulation, fixed order per chunk).
    pub fn norm(&self, grads: &[f32]) -> f64 {
        let parts: Vec<f64> = std::thread::scope(|sc| {
            let hs: Vec<_> = self
                .chunks(grads.len())
                .into_iter()
                .map(|(s, e)| sc.spawn(move || grads[s..e].iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>()))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        parts.iter().sum::<f64>().sqrt()
    }

    /// Begin a step with learning rate `lr` for gradients of global norm
    /// `grad_norm`. A non-finite norm is an error and changes nothing.
    /// Otherwise the step counter advances, and the caller must then
    /// [`Self::apply`] the update to every element of the arena exactly once.
    pub fn prepare(&mut self, grad_norm: f64, lr: f32, cfg: &OptimizerConfig) -> Result<Update, String> {
        Update::next(&mut self.t, grad_norm, lr, cfg)
    }

    /// Apply `u` to the elements `start..start + grads.len()` of the arena,
    /// given their gradients; writes their new weights as BF16 bits into
    /// `out` (same length).
    pub fn apply(&mut self, u: &Update, start: usize, grads: &[f32], out: &mut [u16]) {
        let len = grads.len();
        assert!(out.len() == len && start + len <= self.master.len());
        let chunks = self.chunks(len);
        let updated = &self.updated;
        let u = *u;
        let mut rest_p: &mut [f32] = &mut self.master[start..start + len];
        let mut rest_m: &mut [f32] = &mut self.m[start..start + len];
        let mut rest_v: &mut [f32] = &mut self.v[start..start + len];
        let mut rest_o: &mut [u16] = out;
        std::thread::scope(|sc| {
            for &(s, e) in &chunks {
                let n = e - s;
                let (p, tp) = std::mem::take(&mut rest_p).split_at_mut(n);
                let (m, tm) = std::mem::take(&mut rest_m).split_at_mut(n);
                let (v, tv) = std::mem::take(&mut rest_v).split_at_mut(n);
                let (o, to) = std::mem::take(&mut rest_o).split_at_mut(n);
                rest_p = tp;
                rest_m = tm;
                rest_v = tv;
                rest_o = to;
                let g = &grads[s..e];
                let first = start + s;
                sc.spawn(move || {
                    // Straight loops over each updated segment of this chunk
                    // (no per-element branches, so they vectorise), then the
                    // BF16 copy of every element.
                    let (with, without) = (u.element(true), u.element(false));
                    let from = updated.partition_point(|r| r.1 <= first);
                    for &(a, b, decays) in updated[from..].iter().take_while(|r| r.0 < first + n) {
                        let (a, b) = (a.max(first) - first, b.min(first + n) - first);
                        let el = if decays { &with } else { &without };
                        let pm = p[a..b].iter_mut().zip(m[a..b].iter_mut());
                        for ((pi, mi), (vi, gi)) in pm.zip(v[a..b].iter_mut().zip(&g[a..b])) {
                            (*pi, *mi, *vi) = el.apply(*pi, *mi, *vi, *gi);
                        }
                    }
                    for (oi, pi) in o.iter_mut().zip(p.iter()) {
                        *oi = Bf16::from_f32(*pi);
                    }
                });
            }
        });
    }

    /// One whole AdamW step with learning rate `lr` over all of `grads`;
    /// writes the new weights as BF16 bits into `out`. Non-finite gradients
    /// abort the step (returning an error) without changing any state.
    pub fn step(
        &mut self,
        grads: &[f32],
        lr: f32,
        cfg: &OptimizerConfig,
        out: &mut [u16],
    ) -> Result<StepStats, String> {
        let n = self.master.len();
        assert!(grads.len() == n && out.len() == n);
        let grad_norm = self.norm(grads);
        let u = self.prepare(grad_norm, lr, cfg)?;
        self.apply(&u, 0, grads, out);
        Ok(StepStats { grad_norm })
    }

    /// The updated ranges of the arena: `(start, end, decays)` for every
    /// maximal run of elements that are not frozen and either all receive
    /// weight decay or none do, in order.
    pub fn segments(&self) -> Vec<(usize, usize, bool)> {
        self.segments_excluding(&[])
    }

    /// [`Self::segments`] without the elements of the arena ranges
    /// `excluded` (`(start, end)`, in any order, possibly overlapping).
    pub fn segments_excluding(&self, excluded: &[(usize, usize)]) -> Vec<(usize, usize, bool)> {
        let n = self.master.len();
        // The skipped elements as sorted, disjoint ranges.
        let mut all: Vec<(usize, usize)> = self.frozen.iter().chain(excluded).copied().collect();
        all.sort();
        let mut skipped: Vec<(usize, usize)> = Vec::new();
        for r in all {
            match skipped.last_mut() {
                Some(last) if r.0 <= last.1 => last.1 = last.1.max(r.1),
                _ => skipped.push(r),
            }
        }
        // Boundaries where the decay or skipped state may change.
        let mut cuts: Vec<usize> = vec![0, n];
        for r in self.decay.iter().chain(&skipped) {
            cuts.push(r.0);
            cuts.push(r.1);
        }
        cuts.sort();
        cuts.dedup();
        let mut out: Vec<(usize, usize, bool)> = Vec::new();
        let (mut di, mut fi) = (0, 0);
        for w in cuts.windows(2) {
            let (s, e) = (w[0], w[1]);
            if s == e {
                continue;
            }
            let decays = in_ranges(&self.decay, &mut di, s);
            if in_ranges(&skipped, &mut fi, s) {
                continue;
            }
            match out.last_mut() {
                Some(last) if last.1 == s && last.2 == decays => last.1 = e,
                _ => out.push((s, e, decays)),
            }
        }
        out
    }

    /// The master weights `start..start + out.len()` as BF16 bits.
    pub fn weights_bf16(&self, start: usize, out: &mut [u16]) {
        let n = out.len();
        for (o, &v) in out.iter_mut().zip(&self.master[start..start + n]) {
            *o = Bf16::from_f32(v);
        }
    }

    /// Whether the arena range `(start, end)` is frozen: `Some(true)` if all
    /// of it is, `Some(false)` if none of it is, `None` if only a part is.
    pub fn frozen(&self, range: (usize, usize)) -> Option<bool> {
        let overlap: usize = self.frozen.iter().map(|f| f.1.min(range.1).saturating_sub(f.0.max(range.0))).sum();
        match overlap {
            0 => Some(false),
            o if o == range.1 - range.0 => Some(true),
            _ => None,
        }
    }
}

/// The Newton–Schulz iteration that orthogonalises matrices (Jordan et al.
/// 2024): starting from `X` of Frobenius norm at most 1, each step computes
///
/// ```text
/// A = X X^T          (X^T X when X has more rows than columns)
/// X = a X + (b A + c A A) X      (a X + X (b A + c A A))
/// ```
///
/// which maps every singular value `s` of `X` to `a s + b s^3 + c s^5` and
/// keeps the singular vectors. With the default coefficients, five steps
/// bring every singular value that is not tiny to about 0.7–1.2, so `X`
/// approaches `U V^T` of its singular value decomposition `U S V^T`. Every
/// product is a BF16 matrix product ([`Backend::gemm`]) with F32
/// accumulation and BF16 results.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewtonSchulz {
    pub steps: usize,
    /// `(a, b, c)`
    pub coefficients: [f32; 3],
}

impl NewtonSchulz {
    pub fn new(cfg: &MuonConfig) -> NewtonSchulz {
        NewtonSchulz { steps: cfg.ns_steps, coefficients: cfg.ns_coefficients }
    }

    /// Elements of the `a` and `b` workspaces for `batch` matrices of
    /// `rows x cols`.
    pub fn gram_len(batch: usize, rows: usize, cols: usize) -> usize {
        let s = rows.min(cols);
        batch * s * s
    }

    /// Orthogonalise the `batch` BF16 matrices of `rows x cols` in `x`
    /// (packed, one after another), using `y` (at least as long as `x`) and
    /// the BF16 workspaces `a` and `b` (at least [`Self::gram_len`] each).
    /// Returns the view of `x` or `y` that holds the result; the other is
    /// overwritten.
    #[allow(clippy::too_many_arguments)]
    pub fn run<B: Backend>(
        &self,
        be: &B,
        x: &Buf<B>,
        y: &Buf<B>,
        a: &Buf<B>,
        b: &Buf<B>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Buf<B> {
        let (r, c) = (rows, cols);
        let n = r * c;
        let s = r.min(c);
        let ss = s * s;
        let (mut cur, mut next) = (x.slice(0, batch * n), y.slice(0, batch * n));
        let (a, b) = (a.slice(0, batch * ss), b.slice(0, batch * ss));
        let [ca, cb, cc] = self.coefficients;
        for _ in 0..self.steps {
            // A = X X^T or X^T X: [s, s] per matrix.
            if r <= c {
                be.gemm(&Gemm::new(false, true, r, r, c, 1.0, &cur, &cur, 0.0, &a).strided(
                    batch,
                    (c, n),
                    (c, n),
                    (r, ss),
                ));
            } else {
                be.gemm(&Gemm::new(true, false, c, c, r, 1.0, &cur, &cur, 0.0, &a).strided(
                    batch,
                    (c, n),
                    (c, n),
                    (c, ss),
                ));
            }
            // B = b A + c A A
            be.copy(&a, &b);
            be.gemm(&Gemm::new(false, false, s, s, s, cc, &a, &a, cb, &b).strided(batch, (s, ss), (s, ss), (s, ss)));
            // X' = a X + B X or a X + X B
            be.copy(&cur, &next);
            if r <= c {
                be.gemm(&Gemm::new(false, false, r, c, r, 1.0, &b, &cur, ca, &next).strided(
                    batch,
                    (r, ss),
                    (c, n),
                    (c, n),
                ));
            } else {
                be.gemm(&Gemm::new(false, false, r, c, c, 1.0, &cur, &b, ca, &next).strided(
                    batch,
                    (c, n),
                    (c, ss),
                    (c, n),
                ));
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur
    }
}

/// The matrices that Muon updates, and its settings.
#[derive(Clone, Debug)]
pub struct MuonPlan {
    pub cfg: MuonConfig,
    pub matrices: Vec<Matrices>,
}

impl MuonPlan {
    /// The scale of the orthogonalised direction of an `rows x cols` matrix
    /// per unit learning rate. With `row_norm` the direction already has an
    /// RMS of 1 ([`RowNormStep`]); otherwise its singular values are about 1,
    /// so its RMS is about `1 / sqrt(max(rows, cols))`.
    pub fn scale(&self, rows: usize, cols: usize) -> f64 {
        if self.cfg.row_norm {
            self.cfg.rms as f64
        } else {
            self.cfg.rms as f64 * (rows.max(cols) as f64).sqrt()
        }
    }


    /// The descent constants of the matrices of piece `p` in step `u`.
    pub fn descent(&self, p: &MuonPiece, u: &Update) -> DescentStep {
        DescentStep { step: (u.lr as f64 * self.scale(p.rows, p.cols)) as f32, decay: u.lr * u.weight_decay }
    }

    /// The matrices grouped by shape (shapes in order of first appearance,
    /// matrices in plan order) into pieces of at most `cfg.workspace`
    /// elements (at least one matrix each). Small matrices of many layers
    /// share one batch of products, which runs much faster than a batch per
    /// tensor.
    pub fn pieces(&self) -> Vec<MuonPiece> {
        let mut shapes: Vec<(usize, usize)> = Vec::new();
        for m in &self.matrices {
            if !shapes.contains(&(m.rows, m.cols)) {
                shapes.push((m.rows, m.cols));
            }
        }
        let mut out = Vec::new();
        for (rows, cols) in shapes {
            let size = rows * cols;
            let per = (self.cfg.workspace / size.max(1)).max(1);
            let mut cur = MuonPiece { rows, cols, runs: Vec::new() };
            for m in self.matrices.iter().filter(|m| (m.rows, m.cols) == (rows, cols)) {
                let mut first = 0;
                while first < m.batch {
                    let k = (per - cur.count()).min(m.batch - first);
                    cur.runs.push((m.offset + first * size, k));
                    first += k;
                    if cur.count() == per {
                        out.push(std::mem::replace(&mut cur, MuonPiece { rows, cols, runs: Vec::new() }));
                    }
                }
            }
            if cur.count() > 0 {
                out.push(cur);
            }
        }
        out
    }
}

/// Matrices of one shape that are orthogonalised together: `runs` of
/// `(arena offset, count)` consecutive `rows x cols` matrices, packed one
/// after another in the workspace.
///
/// With `row_norm`, the row statistics of each matrix (`rows` values) live
/// at the start of its range in the second moment `v` of the optimizer
/// state, which Muon does not otherwise use; so their place depends only on
/// the matrix, not on how the matrices are grouped into pieces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuonPiece {
    pub rows: usize,
    pub cols: usize,
    pub runs: Vec<(usize, usize)>,
}

impl MuonPiece {
    /// Number of matrices.
    pub fn count(&self) -> usize {
        self.runs.iter().map(|r| r.1).sum()
    }

    /// `(offset, len)` of the row statistics of each matrix in `v`, in
    /// packed order; packed one after another, they fill [`Self::row_len`].
    pub fn row_runs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let size = self.rows * self.cols;
        self.runs.iter().flat_map(move |&(offset, count)| (0..count).map(move |i| (offset + i * size, self.rows)))
    }

    /// Number of row statistics of the piece.
    pub fn row_len(&self) -> usize {
        self.count() * self.rows
    }
}

/// The device buffers that orthogonalise one [`MuonPiece`] at a time: the
/// F32 look-ahead directions `u` (filled by the caller), the BF16 matrices
/// of the Newton–Schulz iteration and its Gram matrices. Used by the device
/// optimizer and, for the host optimizer, on the first device.
pub struct MuonWorkspace<B: Backend> {
    /// F32 look-ahead directions of one piece, packed.
    pub u: Buf<B>,
    /// F32 row statistics of one piece (`row_norm`), packed.
    pub rows: Buf<B>,
    x: Buf<B>,
    y: Buf<B>,
    a: Buf<B>,
    b: Buf<B>,
}

impl<B: Backend> MuonWorkspace<B> {
    /// Buffers large enough for every piece of `pieces`.
    pub fn new(be: &B, pieces: &[MuonPiece]) -> MuonWorkspace<B> {
        let (mut elems, mut gram, mut rows) = (1, 1, 1);
        for p in pieces {
            elems = elems.max(p.count() * p.rows * p.cols);
            gram = gram.max(NewtonSchulz::gram_len(p.count(), p.rows, p.cols));
            rows = rows.max(p.row_len());
        }
        MuonWorkspace {
            u: be.alloc(DType::F32, elems),
            rows: be.alloc(DType::F32, rows),
            x: be.alloc(DType::BF16, elems),
            y: be.alloc(DType::BF16, elems),
            a: be.alloc(DType::BF16, gram),
            b: be.alloc(DType::BF16, gram),
        }
    }

    /// Orthogonalise the directions of piece `p` in [`Self::u`]: each matrix
    /// is scaled to unit Frobenius norm, then run through the Newton–Schulz
    /// iteration; with `row_norm`, the result is normalised per row with the
    /// statistics in [`Self::rows`] (updated in place). Returns the BF16 view
    /// that holds the result.
    pub fn orthogonalize(&self, be: &B, cfg: &MuonConfig, p: &MuonPiece) -> Buf<B> {
        let (k, n) = (p.count(), p.count() * p.rows * p.cols);
        let x = self.x.slice(0, n);
        be.normalize(&self.u.slice(0, n), &x, k, cfg.eps);
        let o = NewtonSchulz::new(cfg).run(be, &x, &self.y, &self.a, &self.b, k, p.rows, p.cols);
        if cfg.row_norm {
            let s = RowNormStep { beta: cfg.row_beta, eps: cfg.eps };
            be.normalize_rows(&o, &self.rows.slice(0, p.row_len()), k, p.rows, p.cols, &s);
        }
        o
    }
}

/// Muon's part of a [`DeviceOptimizer`]: the plan, its pieces and the
/// workspace.
struct DeviceMuon<B: Backend> {
    plan: MuonPlan,
    pieces: Vec<MuonPiece>,
    ws: MuonWorkspace<B>,
}

impl<B: Backend> DeviceMuon<B> {
    fn new(be: &B, plan: MuonPlan) -> DeviceMuon<B> {
        let pieces = plan.pieces();
        let ws = MuonWorkspace::new(be, &pieces);
        DeviceMuon { plan, pieces, ws }
    }

    /// Update every planned matrix with `u` (its learning rate, clipping and
    /// weight decay).
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        be: &B,
        master: &Buf<B>,
        mom: &Buf<B>,
        v: &Buf<B>,
        grads: &Buf<B>,
        weights: &Buf<B>,
        u: &Update,
    ) {
        let cfg = &self.plan.cfg;
        let nesterov = NesterovStep { clip: u.clip, beta: cfg.momentum };
        for p in &self.pieces {
            let size = p.rows * p.cols;
            let descent = self.plan.descent(p, u);
            let mut at = 0;
            for &(offset, count) in &p.runs {
                let len = count * size;
                be.nesterov(&mom.slice(offset, len), &grads.slice(offset, len), &self.ws.u.slice(at, len), &nesterov);
                at += len;
            }
            let rows = |into_ws: bool| {
                let mut at = 0;
                for (offset, len) in p.row_runs() {
                    let (state, ws) = (v.slice(offset, len), self.ws.rows.slice(at, len));
                    if into_ws { be.copy(&state, &ws) } else { be.copy(&ws, &state) }
                    at += len;
                }
            };
            if cfg.row_norm {
                rows(true);
            }
            let o = self.ws.orthogonalize(be, cfg, p);
            if cfg.row_norm {
                rows(false);
            }
            at = 0;
            for &(offset, count) in &p.runs {
                let len = count * size;
                be.descend(&master.slice(offset, len), &o.slice(at, len), &weights.slice(offset, len), &descent);
                at += len;
            }
        }
    }
}

/// Muon with its state in host memory, for the host optimizer ([`AdamW`]):
/// the momentum of the planned matrices is [`AdamW::m`] and their master
/// weights [`AdamW::master`], which AdamW then leaves alone
/// ([`AdamW::exclude`]). Each step, per piece, the host computes the
/// look-ahead directions ([`Self::look_ahead`]), a device orthogonalises them
/// ([`MuonWorkspace::orthogonalize`]), and the host moves the master weights
/// along the result ([`Self::descend`]). Every element goes through the same
/// operations as in [`DeviceOptimizer`], so both placements give the same
/// results.
///
/// Per parameter, a step moves 4 bytes of directions to the device and 2
/// bytes of results back, besides the gradients; the host reads and writes
/// the momentum and the master weight, as AdamW does with its two moments.
pub struct HostMuon {
    pub plan: MuonPlan,
    pub pieces: Vec<MuonPiece>,
}

impl HostMuon {
    /// Muon for the matrices of `plan` that `opt` does not freeze; `opt`
    /// stops updating them.
    pub fn new(opt: &mut AdamW, mut plan: MuonPlan) -> HostMuon {
        let n = opt.master.len();
        plan.matrices.retain(|m| {
            assert!(m.range().1 <= n, "Muon matrix out of bounds");
            !opt.frozen(m.range()).expect("a Muon matrix is partly frozen")
        });
        opt.exclude(plan.matrices.iter().map(|m| m.range()).collect());
        let pieces = plan.pieces();
        HostMuon { plan, pieces }
    }

    /// The momentum step of piece `p`: `grads` holds the gradients of its
    /// runs, packed in run order; updates the momentum and writes the packed
    /// look-ahead directions into `out` (same length).
    pub fn look_ahead(&self, opt: &mut AdamW, p: &MuonPiece, grads: &[f32], u: &Update, out: &mut [f32]) {
        let s = NesterovStep { clip: u.clip, beta: self.plan.cfg.momentum };
        let threads = opt.threads;
        Self::parallel(threads, Self::runs_mut(&mut opt.m, p), grads, out, |m, g, o| {
            for ((mi, &gi), oi) in m.iter_mut().zip(g).zip(o.iter_mut()) {
                (*mi, *oi) = s.apply(*mi, gi);
            }
        });
    }

    /// The row statistics of piece `p` (`row_norm`), packed in run order
    /// into `out`.
    pub fn rows_in(&self, opt: &AdamW, p: &MuonPiece, out: &mut Vec<f32>) {
        out.clear();
        for (offset, len) in p.row_runs() {
            out.extend_from_slice(&opt.v[offset..offset + len]);
        }
    }

    /// Store the packed row statistics `rows` of piece `p`.
    pub fn rows_out(&self, opt: &mut AdamW, p: &MuonPiece, rows: &[f32]) {
        assert_eq!(rows.len(), p.row_len(), "Muon: row statistics length mismatch");
        let mut at = 0;
        for (offset, len) in p.row_runs() {
            opt.v[offset..offset + len].copy_from_slice(&rows[at..at + len]);
            at += len;
        }
    }

    /// Move the master weights of piece `p` along `dirs`, its orthogonalised
    /// directions (packed in run order, BF16 bit patterns).
    pub fn descend(&self, opt: &mut AdamW, p: &MuonPiece, dirs: &[u16], u: &Update) {
        let s = self.plan.descent(p, u);
        let threads = opt.threads;
        Self::parallel(threads, Self::runs_mut(&mut opt.master, p), dirs, &mut [], |w, d, _| {
            for (wi, &di) in w.iter_mut().zip(d) {
                *wi = s.apply(*wi, f32::from_bits((di as u32) << 16));
            }
        });
    }

    /// Mutable views of the runs of `p` in the arena `data`, in run order
    /// (the plan lists matrices in arena order).
    fn runs_mut<'a>(data: &'a mut [f32], p: &MuonPiece) -> Vec<&'a mut [f32]> {
        let size = p.rows * p.cols;
        let (mut rest, mut at) = (data, 0);
        let mut out = Vec::with_capacity(p.runs.len());
        for &(offset, count) in &p.runs {
            assert!(offset >= at, "Muon runs are not in arena order");
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(offset - at);
            let (run, tail) = tail.split_at_mut(count * size);
            out.push(run);
            rest = tail;
            at = offset + count * size;
        }
        out
    }

    /// Run `f` on `threads` threads over matching parts of the arena runs
    /// `runs`, the packed input `inp` and the packed output `out` (empty, or
    /// as long as `inp`).
    fn parallel<I: Sync>(
        threads: usize,
        runs: Vec<&mut [f32]>,
        inp: &[I],
        mut out: &mut [f32],
        f: impl Fn(&mut [f32], &[I], &mut [f32]) + Sync,
    ) {
        let total: usize = runs.iter().map(|r| r.len()).sum();
        assert!(inp.len() == total && (out.is_empty() || out.len() == total), "Muon: packed length mismatch");
        // Each thread takes `per` consecutive packed elements, which may
        // span several runs.
        let per = total.div_ceil(threads.max(1)).max(1 << 16);
        let mut parts: Vec<Vec<(&mut [f32], &[I], &mut [f32])>> = Vec::new();
        let (mut at, mut room) = (0, 0);
        for mut run in runs {
            while !run.is_empty() {
                if room == 0 {
                    parts.push(Vec::new());
                    room = per;
                }
                let n = room.min(run.len());
                let (a, rest) = run.split_at_mut(n);
                run = rest;
                let o: &mut [f32] = if out.is_empty() {
                    &mut []
                } else {
                    let (o, rest) = std::mem::take(&mut out).split_at_mut(n);
                    out = rest;
                    o
                };
                parts.last_mut().unwrap().push((a, &inp[at..at + n], o));
                at += n;
                room -= n;
            }
        }
        let f = &f;
        std::thread::scope(|sc| {
            for part in parts {
                sc.spawn(move || part.into_iter().for_each(|(a, i, o)| f(a, i, o)));
            }
        });
    }
}

/// The optimizer with its state in device memory (see the module
/// documentation): AdamW, or Muon for the planned matrices and AdamW for
/// the rest. It must be used on the thread of the backend that created it.
pub struct DeviceOptimizer<B: Backend> {
    pub master: Buf<B>,
    pub m: Buf<B>,
    pub v: Buf<B>,
    /// Steps taken.
    t: u64,
    /// The ranges updated with AdamW ([`AdamW::segments`]).
    segments: Vec<(usize, usize, bool)>,
    muon: Option<DeviceMuon<B>>,
}

impl<B: Backend> DeviceOptimizer<B> {
    /// Move the state of `opt` (including its frozen ranges) to the device.
    /// With `muon`, its matrices are updated with Muon (frozen ones are
    /// left unchanged) and the rest with AdamW.
    pub fn new(be: &B, opt: AdamW, muon: Option<MuonPlan>) -> DeviceOptimizer<B> {
        let n = opt.master.len();
        let muon = muon.map(|mut plan| {
            plan.matrices.retain(|m| {
                assert!(m.range().1 <= n, "Muon matrix out of bounds");
                !opt.frozen(m.range()).expect("a Muon matrix is partly frozen")
            });
            plan
        });
        let excluded: Vec<(usize, usize)> = muon.iter().flat_map(|p| p.matrices.iter().map(|m| m.range())).collect();
        let segments = opt.segments_excluding(&excluded);
        let upload = |v: &[f32]| {
            let b = be.alloc(DType::F32, n);
            be.write(&b, Host::F32(v));
            b
        };
        let (master, m, v) = (upload(&opt.master), upload(&opt.m), upload(&opt.v));
        let muon = muon.map(|p| DeviceMuon::new(be, p));
        DeviceOptimizer { master, m, v, t: opt.t, segments, muon }
    }

    /// Steps taken.
    pub fn t(&self) -> u64 {
        self.t
    }

    /// Write the master weights as BF16 into `weights`.
    pub fn weights_bf16(&self, be: &B, weights: &Buf<B>) {
        be.to_bf16(&self.master, weights);
    }

    /// One step with learning rate `lr` from the gradients `grads` (whose
    /// global norm is `grad_norm`), writing the new weights to `weights`. A
    /// non-finite norm is an error and changes nothing.
    pub fn step(
        &mut self,
        be: &B,
        grads: &Buf<B>,
        weights: &Buf<B>,
        grad_norm: f64,
        lr: f32,
        cfg: &OptimizerConfig,
    ) -> Result<(), String> {
        let u = Update::next(&mut self.t, grad_norm, lr, cfg)?;
        let (with, without) = (u.element(true), u.element(false));
        for &(s, e, decays) in &self.segments {
            let at = |b: &Buf<B>| b.slice(s, e - s);
            let el = if decays { &with } else { &without };
            be.adamw(&at(&self.master), &at(&self.m), &at(&self.v), &at(grads), &at(weights), el);
        }
        if let Some(muon) = &self.muon {
            muon.step(be, &self.master, &self.m, &self.v, grads, weights, &u);
        }
        Ok(())
    }

    /// Copy the state to the host: `(master, m, v, t)`.
    pub fn download(&self, be: &B) -> (Vec<f32>, Vec<f32>, Vec<f32>, u64) {
        let read = |b: &Buf<B>| {
            let mut v = vec![0.0f32; b.len()];
            be.read_f32(b, &mut v);
            v
        };
        (read(&self.master), read(&self.m), read(&self.v), self.t)
    }

    /// Copy the master weights to the host.
    pub fn download_master(&self, be: &B) -> Vec<f32> {
        let mut v = vec![0.0f32; self.master.len()];
        be.read_f32(&self.master, &mut v);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Arch;

    /// Against a direct transcription of the AdamW update (Loshchilov &
    /// Hutter, decoupled weight decay) with bias correction.
    #[test]
    fn matches_reference_update() {
        let layout = Arch::MArch1.preset("tiny").unwrap().layout();
        let n = layout.total;
        let init: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let mut opt = AdamW::new(&layout, init.clone(), 3);
        let cfg = OptimizerConfig { weight_decay: 0.1, grad_clip: 0.0, threads: 3, ..Default::default() };
        let mask = layout.decay_mask();
        let (mut p, mut m, mut v) =
            (init.iter().map(|&x| x as f64).collect::<Vec<_>>(), vec![0.0f64; n], vec![0.0f64; n]);
        let mut out = vec![0u16; n];
        for t in 1..=3 {
            let g: Vec<f32> = (0..n).map(|i| (((i * 7 + t) % 13) as f32 - 6.0) * 0.003).collect();
            let lr = 1e-2;
            opt.step(&g, lr, &cfg, &mut out).unwrap();
            for i in 0..n {
                let gi = g[i] as f64;
                m[i] = 0.9 * m[i] + 0.1 * gi;
                v[i] = 0.95 * v[i] + 0.05 * gi * gi;
                let mh = m[i] / (1.0 - 0.9f64.powi(t as i32));
                let vh = v[i] / (1.0 - 0.95f64.powi(t as i32));
                if mask[i] {
                    p[i] -= lr as f64 * 0.1 * p[i];
                }
                p[i] -= lr as f64 * mh / (vh.sqrt() + 1e-8);
            }
        }
        for i in 0..n {
            assert!((opt.master[i] as f64 - p[i]).abs() < 1e-5, "element {}: {} vs {}", i, opt.master[i], p[i]);
            assert_eq!(out[i], Bf16::from_f32(opt.master[i]));
        }
    }

    /// Applying a step in pieces gives the same result as one whole step,
    /// and frozen ranges stay exactly as they were.
    #[test]
    fn pieces_and_frozen_ranges() {
        let layout = Arch::MArch1.preset("tiny").unwrap().layout();
        let n = layout.total;
        let init: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
        let cfg = OptimizerConfig { threads: 2, ..Default::default() };
        let g: Vec<f32> = (0..n).map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.01).collect();
        let mut whole = AdamW::new(&layout, init.clone(), 2);
        let mut out_whole = vec![0u16; n];
        whole.step(&g, 1e-2, &cfg, &mut out_whole).unwrap();
        let mut parts = AdamW::new(&layout, init.clone(), 2);
        let u = parts.prepare(parts.norm(&g), 1e-2, &cfg).unwrap();
        let mut out_parts = vec![0u16; n];
        for s in (0..n).step_by(1000) {
            let e = (s + 1000).min(n);
            parts.apply(&u, s, &g[s..e], &mut out_parts[s..e]);
        }
        assert_eq!(whole.master, parts.master);
        assert_eq!((whole.m, whole.v), (parts.m, parts.v));
        assert_eq!(out_whole, out_parts);
        let mut frozen = AdamW::new(&layout, init.clone(), 2);
        let (a, b) = (n / 3, n / 2);
        frozen.freeze(vec![(b, n), (a, a + 10)]);
        let mut out = vec![0u16; n];
        frozen.step(&g, 1e-2, &cfg, &mut out).unwrap();
        for i in 0..n {
            let is_frozen = (a..a + 10).contains(&i) || i >= b;
            if is_frozen {
                assert_eq!((frozen.master[i], frozen.m[i], frozen.v[i]), (init[i], 0.0, 0.0), "element {}", i);
            } else {
                assert_eq!(frozen.master[i], parts.master[i], "element {}", i);
            }
            assert_eq!(out[i], Bf16::from_f32(frozen.master[i]));
        }
    }

    #[test]
    fn clipping_and_non_finite() {
        let layout = Arch::MArch1.preset("tiny").unwrap().layout();
        let n = layout.total;
        let mut opt = AdamW::new(&layout, vec![0.0; n], 0);
        let cfg = OptimizerConfig { grad_clip: 1.0, ..Default::default() };
        let mut out = vec![0u16; n];
        let g = vec![1.0f32; n];
        let s = opt.step(&g, 1e-3, &cfg, &mut out).unwrap();
        assert!((s.grad_norm - (n as f64).sqrt()).abs() < 1e-6);
        // Clipped gradient: m = (1 - b1) * g / norm.
        assert!((opt.m[0] as f64 - 0.1 / (n as f64).sqrt()).abs() < 1e-9);
        let before = opt.master.clone();
        let mut bad = vec![0.0f32; n];
        bad[3] = f32::NAN;
        assert!(opt.step(&bad, 1e-3, &cfg, &mut out).is_err());
        assert_eq!(opt.master, before);
        assert_eq!(opt.t, 1);
    }

    /// Segments cover exactly the elements that are not frozen, each with
    /// its decay flag, and adjacent segments differ in their flag.
    #[test]
    fn segments_cover_the_updated_elements() {
        let layout = Arch::MArch1.preset("tiny").unwrap().layout();
        let n = layout.total;
        let mask = layout.decay_mask();
        let mut opt = AdamW::new(&layout, vec![0.0; n], 1);
        let (a, b) = (n / 3, n / 2);
        opt.freeze(vec![(a, a + 7), (b, n)]);
        let segs = opt.segments();
        let mut seen = vec![None; n];
        for w in segs.windows(2) {
            assert!(w[0].1 <= w[1].0 && (w[0].1 < w[1].0 || w[0].2 != w[1].2), "{:?}", w);
        }
        for &(s, e, d) in &segs {
            assert!(s < e);
            for x in &mut seen[s..e] {
                assert!(x.is_none());
                *x = Some(d);
            }
        }
        for i in 0..n {
            let frozen = (a..a + 7).contains(&i) || i >= b;
            assert_eq!(seen[i], if frozen { None } else { Some(mask[i]) }, "element {}", i);
        }
    }

    /// The device optimizer (here on the CPU backend) gives bitwise the same
    /// state and weights as the host optimizer, frozen ranges included.
    #[test]
    fn device_matches_host() {
        use crate::backend::cpu::Cpu;
        let be = Cpu::rounding();
        let layout = Arch::MArch1.preset("tiny").unwrap().layout();
        let n = layout.total;
        let init: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.01).collect();
        let cfg = OptimizerConfig { weight_decay: 0.1, grad_clip: 0.5, ..Default::default() };
        let frozen = vec![(n / 4, n / 4 + 100)];
        let mut host = AdamW::new(&layout, init.clone(), 2);
        host.freeze(frozen.clone());
        let mut dev_opt = AdamW::new(&layout, init.clone(), 2);
        dev_opt.freeze(frozen);
        let mut dev = DeviceOptimizer::new(&be, dev_opt, None);
        let (grads, weights) = (be.alloc(DType::F32, n), be.alloc(DType::BF16, n));
        dev.weights_bf16(&be, &weights);
        let mut out = vec![0u16; n];
        for t in 1..=4 {
            let g: Vec<f32> = (0..n).map(|i| (((i * 11 + t * 3) % 17) as f32 - 8.0) * 0.004).collect();
            be.write(&grads, Host::F32(&g));
            let norm = host.norm(&g);
            host.step(&g, 2e-2, &cfg, &mut out).unwrap();
            dev.step(&be, &grads, &weights, norm, 2e-2, &cfg).unwrap();
        }
        let (master, m, v, t) = dev.download(&be);
        assert_eq!((master, m, v, t), (host.master.clone(), host.m.clone(), host.v.clone(), host.t));
        let mut w = vec![0.0f32; n];
        be.read_f32(&weights, &mut w);
        let bits: Vec<u16> = w.iter().map(|&x| Bf16::from_f32(x)).collect();
        assert_eq!(bits, out);
        // A non-finite norm changes nothing.
        assert!(dev.step(&be, &grads, &weights, f64::NAN, 2e-2, &cfg).is_err());
        assert_eq!(dev.t(), 4);
    }

    /// Row-major `[r, k] x [k, c]` in f64.
    fn matmul(a: &[f64], b: &[f64], r: usize, k: usize, c: usize) -> Vec<f64> {
        let mut out = vec![0.0; r * c];
        for i in 0..r {
            for p in 0..k {
                let av = a[i * k + p];
                for j in 0..c {
                    out[i * c + j] += av * b[p * c + j];
                }
            }
        }
        out
    }

    fn transpose(a: &[f64], r: usize, c: usize) -> Vec<f64> {
        let mut out = vec![0.0; r * c];
        for i in 0..r {
            for j in 0..c {
                out[j * r + i] = a[i * c + j];
            }
        }
        out
    }

    /// A random orthogonal `n x n` matrix (Gram–Schmidt of normal rows).
    fn orthogonal(n: usize, rng: &mut crate::util::Rng) -> Vec<f64> {
        let mut q: Vec<f64> = (0..n * n).map(|_| rng.normal()).collect();
        for i in 0..n {
            for j in 0..i {
                let d: f64 = (0..n).map(|k| q[i * n + k] * q[j * n + k]).sum();
                for k in 0..n {
                    q[i * n + k] -= d * q[j * n + k];
                }
            }
            let norm = (0..n).map(|k| q[i * n + k] * q[i * n + k]).sum::<f64>().sqrt();
            for k in 0..n {
                q[i * n + k] /= norm;
            }
        }
        q
    }

    /// The Newton–Schulz iteration written directly from its definition
    /// (Jordan et al. 2024), in f64, for one `r x c` matrix.
    fn newton_schulz_reference(x: &[f64], r: usize, c: usize, steps: usize, k: [f64; 3]) -> Vec<f64> {
        // Work on the wide orientation: X^T when X is tall.
        let tall = r > c;
        let (mut x, r, c) = if tall { (transpose(x, r, c), c, r) } else { (x.to_vec(), r, c) };
        for _ in 0..steps {
            let a = matmul(&x, &transpose(&x, r, c), r, c, r);
            let aa = matmul(&a, &a, r, r, r);
            let b: Vec<f64> = a.iter().zip(&aa).map(|(a, aa)| k[1] * a + k[2] * aa).collect();
            let bx = matmul(&b, &x, r, r, c);
            x = x.iter().zip(&bx).map(|(x, bx)| k[0] * x + bx).collect();
        }
        if tall { transpose(&x, r, c) } else { x }
    }

    /// The iteration maps each singular value `s` of its (normalised) input
    /// to `p(p(p(p(p(s)))))` with `p(s) = a s + b s^3 + c s^5`, keeping the
    /// singular vectors: checked on matrices built from known singular value
    /// decompositions, wide and tall, two at a time.
    #[test]
    fn newton_schulz_maps_singular_values() {
        use crate::backend::cpu::Cpu;
        let be = Cpu::new();
        let ns = NewtonSchulz::new(&MuonConfig::default());
        let [a, b, c] = ns.coefficients.map(|v| v as f64);
        let p = |s: f64| a * s + b * s * s * s + c * s * s * s * s * s;
        let mut rng = crate::util::Rng::new(5);
        for (r, cols) in [(6, 10), (12, 5)] {
            let s = r.min(cols);
            let batch = 2;
            let (mut input, mut expect) = (Vec::new(), Vec::new());
            for k in 0..batch {
                let (u, v) = (orthogonal(r, &mut rng), orthogonal(cols, &mut rng));
                // Singular values from 0.01 to 1, Frobenius norm 1.
                let sv: Vec<f64> = (0..s).map(|i| 0.01f64.powf(i as f64 / (s - 1) as f64) * (k + 1) as f64).collect();
                let norm = sv.iter().map(|x| x * x).sum::<f64>().sqrt();
                let sv: Vec<f64> = sv.iter().map(|x| x / norm).collect();
                let build = |vals: &[f64]| {
                    let mut m = vec![0.0; r * cols];
                    for (i, &val) in vals.iter().enumerate() {
                        for row in 0..r {
                            for col in 0..cols {
                                m[row * cols + col] += u[row * r + i] * val * v[col * cols + i];
                            }
                        }
                    }
                    m
                };
                input.extend(build(&sv));
                let mapped: Vec<f64> = sv.iter().map(|&x| (0..ns.steps).fold(x, |x, _| p(x))).collect();
                // Every singular value above 0.003 lands in about 0.7–1.2.
                assert!(mapped.iter().zip(&sv).all(|(m, s)| *s < 3e-3 || (0.6..1.2).contains(m)), "{:?}", mapped);
                expect.extend(build(&mapped));
            }
            let n = batch * r * cols;
            let x = be.alloc(DType::BF16, n);
            let y = be.alloc(DType::BF16, n);
            let g = NewtonSchulz::gram_len(batch, r, cols);
            let (ga, gb) = (be.alloc(DType::BF16, g), be.alloc(DType::BF16, g));
            be.write(&x, Host::F32(&input.iter().map(|&v| v as f32).collect::<Vec<_>>()));
            let out = ns.run(&be, &x, &y, &ga, &gb, batch, r, cols);
            let mut got = vec![0.0f32; n];
            be.read_f32(&out, &mut got);
            for i in 0..n {
                assert!(
                    (got[i] as f64 - expect[i]).abs() < 1e-4,
                    "{}x{} element {}: {} vs {}",
                    r,
                    cols,
                    i,
                    got[i],
                    expect[i]
                );
            }
        }
    }

    fn muon_plan(layout_cfg: &crate::arch::ModelConfig) -> MuonPlan {
        MuonPlan { cfg: MuonConfig::default(), matrices: layout_cfg.hidden_matrices() }
    }

    /// Muon on the hidden matrices and AdamW on the rest, against a direct
    /// transcription of both updates in f64: Nesterov momentum, Frobenius
    /// normalisation, the Newton–Schulz iteration, the update scale
    /// `0.2 sqrt(max(A, B))` and decoupled weight decay (Liu et al. 2025).
    #[test]
    fn muon_matches_reference_update() {
        use crate::backend::cpu::Cpu;
        let be = Cpu::new();
        let model = Arch::MArch1.preset("tiny").unwrap();
        let layout = model.layout();
        // The whole model in one piece per shape, and pieces that split
        // tensors.
        for workspace in [MuonConfig::default().workspace, 700] {
            let mut plan = muon_plan(&model);
            plan.cfg.workspace = workspace;
            muon_reference_case(&be, &layout, plan);
        }
    }

    /// NorMuon (`row_norm`) against a direct transcription in f64 of Li et
    /// al. 2025, Algorithm 1: after the orthogonalisation, each row is
    /// divided by the square root of a moving average of its mean square,
    /// and the matrix is scaled to RMS `0.2` per unit learning rate. The
    /// statistics stay at their matrix's place for any piece size.
    #[test]
    fn normuon_matches_reference_update() {
        use crate::backend::cpu::Cpu;
        let be = Cpu::new();
        let model = Arch::MArch1.preset("tiny").unwrap();
        let layout = model.layout();
        for workspace in [MuonConfig::default().workspace, 700] {
            let mut plan = muon_plan(&model);
            plan.cfg.workspace = workspace;
            plan.cfg.row_norm = true;
            muon_reference_case(&be, &layout, plan);
        }
    }

    fn muon_reference_case(be: &crate::backend::cpu::Cpu, layout: &ParamLayout, plan: MuonPlan) {
        let n = layout.total;
        let init: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
        let cfg = OptimizerConfig { weight_decay: 0.1, grad_clip: 0.5, ..Default::default() };
        let mut dev = DeviceOptimizer::new(be, AdamW::new(layout, init.clone(), 1), Some(plan.clone()));
        let (grads, weights) = (be.alloc(DType::F32, n), be.alloc(DType::BF16, n));
        let mask = layout.decay_mask();
        let mut muon_elem = vec![false; n];
        for m in &plan.matrices {
            muon_elem[m.range().0..m.range().1].fill(true);
        }
        let (mut p, mut m1, mut v) =
            (init.iter().map(|&x| x as f64).collect::<Vec<_>>(), vec![0.0f64; n], vec![0.0f64; n]);
        let mu = plan.cfg.momentum as f64;
        let (row_norm, row_beta, eps) = (plan.cfg.row_norm, plan.cfg.row_beta as f64, plan.cfg.eps as f64);
        // Row statistics, at the start of each matrix's range.
        let mut rows_v = vec![0.0f64; n];
        let k = plan.cfg.ns_coefficients.map(|c| c as f64);
        for t in 1..=3 {
            let g: Vec<f32> = (0..n).map(|i| (((i * 7 + t * 5) % 23) as f32 - 11.0) * 0.004).collect();
            be.write(&grads, Host::F32(&g));
            let norm = g.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
            let lr = 2e-2;
            dev.step(be, &grads, &weights, norm, lr, &cfg).unwrap();
            let clip = (0.5 / norm).min(1.0);
            let lr = lr as f64;
            for i in (0..n).filter(|&i| !muon_elem[i]) {
                let gi = g[i] as f64 * clip;
                m1[i] = 0.9 * m1[i] + 0.1 * gi;
                v[i] = 0.95 * v[i] + 0.05 * gi * gi;
                let mh = m1[i] / (1.0 - 0.9f64.powi(t as i32));
                let vh = v[i] / (1.0 - 0.95f64.powi(t as i32));
                if mask[i] {
                    p[i] -= lr * 0.1 * p[i];
                }
                p[i] -= lr * mh / (vh.sqrt() + 1e-8);
            }
            for mat in &plan.matrices {
                for b in 0..mat.batch {
                    let s = mat.offset + b * mat.size();
                    let mut look = vec![0.0f64; mat.size()];
                    for (j, l) in look.iter_mut().enumerate() {
                        let gi = g[s + j] as f64 * clip;
                        m1[s + j] = mu * m1[s + j] + (1.0 - mu) * gi;
                        *l = mu * m1[s + j] + (1.0 - mu) * gi;
                    }
                    let fro = look.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let x: Vec<f64> = look.iter().map(|x| x / (fro + 1e-7)).collect();
                    let mut o = newton_schulz_reference(&x, mat.rows, mat.cols, 5, k);
                    let mut scale = 0.2 * (mat.rows.max(mat.cols) as f64).sqrt();
                    if row_norm {
                        let (r, c) = (mat.rows, mat.cols);
                        for i in 0..r {
                            let row = &mut o[i * c..][..c];
                            let ms = row.iter().map(|x| x * x).sum::<f64>() / c as f64;
                            rows_v[s + i] = row_beta * rows_v[s + i] + (1.0 - row_beta) * ms;
                            let d = rows_v[s + i].sqrt() + eps;
                            row.iter_mut().for_each(|x| *x /= d);
                        }
                        let rms = (o.iter().map(|x| x * x).sum::<f64>() / (r * c) as f64).sqrt();
                        o.iter_mut().for_each(|x| *x /= rms + eps);
                        scale = 0.2;
                    }
                    for (j, oj) in o.iter().enumerate() {
                        p[s + j] -= lr * 0.1 * p[s + j];
                        p[s + j] -= lr * scale * oj;
                    }
                }
            }
        }
        let (master, m, vv, t) = dev.download(be);
        assert_eq!(t, 3);
        for i in 0..n {
            assert!((master[i] as f64 - p[i]).abs() < 2e-5, "element {}: {} vs {}", i, master[i], p[i]);
            assert!((m[i] as f64 - m1[i]).abs() < 1e-6, "momentum {}: {} vs {}", i, m[i], m1[i]);
            if muon_elem[i] {
                if row_norm {
                    let tol = 1e-4 * rows_v[i].abs().max(1e-6);
                    assert!((vv[i] as f64 - rows_v[i]).abs() <= tol, "row statistic {}: {} vs {}", i, vv[i], rows_v[i]);
                } else {
                    assert_eq!(vv[i], 0.0, "Muon element {} has a second moment", i);
                }
            }
        }
    }

    /// Muon with its state on the host ([`HostMuon`], the orthogonalisation
    /// on a device) gives exactly the state of [`DeviceOptimizer`].
    #[test]
    fn host_muon_matches_device_muon() {
        for row_norm in [false, true] {
            host_muon_case(row_norm);
        }
    }

    fn host_muon_case(row_norm: bool) {
        use crate::backend::cpu::Cpu;
        // BF16 results rounded, as on a device.
        let be = Cpu::rounding();
        let model = Arch::MArch1.preset("tiny").unwrap();
        let layout = model.layout();
        let n = layout.total;
        let mut plan = muon_plan(&model);
        plan.cfg.workspace = 700;
        plan.cfg.row_norm = row_norm;
        let init: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
        let cfg = OptimizerConfig { weight_decay: 0.1, grad_clip: 0.5, ..Default::default() };
        let mut dev = DeviceOptimizer::new(&be, AdamW::new(&layout, init.clone(), 1), Some(plan.clone()));
        let mut host = AdamW::new(&layout, init, 3);
        let muon = HostMuon::new(&mut host, plan);
        let ws = MuonWorkspace::new(&be, &muon.pieces);
        let (grads, weights) = (be.alloc(DType::F32, n), be.alloc(DType::BF16, n));
        let mut bits = vec![0u16; n];
        for t in 1..=3 {
            let g: Vec<f32> = (0..n).map(|i| (((i * 7 + t * 5) % 23) as f32 - 11.0) * 0.004).collect();
            be.write(&grads, Host::F32(&g));
            let norm = g.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
            dev.step(&be, &grads, &weights, norm, 2e-2, &cfg).unwrap();
            let u = host.prepare(norm, 2e-2, &cfg).unwrap();
            for p in &muon.pieces {
                let size = p.rows * p.cols;
                let packed: Vec<f32> =
                    p.runs.iter().flat_map(|&(o, c)| g[o..o + c * size].iter().copied()).collect();
                let mut dirs = vec![0.0; packed.len()];
                muon.look_ahead(&mut host, p, &packed, &u, &mut dirs);
                be.write(&ws.u.slice(0, dirs.len()), Host::F32(&dirs));
                let mut rows = Vec::new();
                muon.rows_in(&host, p, &mut rows);
                be.write(&ws.rows.slice(0, rows.len()), Host::F32(&rows));
                let o = ws.orthogonalize(&be, &muon.plan.cfg, p);
                let mut out = vec![0u16; dirs.len()];
                be.read_bf16(&o, &mut out);
                be.read_f32(&ws.rows.slice(0, rows.len()), &mut rows);
                muon.rows_out(&mut host, p, &rows);
                muon.descend(&mut host, p, &out, &u);
            }
            host.apply(&u, 0, &g, &mut bits);
        }
        let (master, m, v, t) = dev.download(&be);
        assert_eq!(t, host.t);
        for i in 0..n {
            assert_eq!(master[i].to_bits(), host.master[i].to_bits(), "master {}", i);
            assert_eq!(m[i].to_bits(), host.m[i].to_bits(), "m {}", i);
            assert_eq!(v[i].to_bits(), host.v[i].to_bits(), "v {}", i);
        }
        let mut w = vec![0u16; n];
        be.read_bf16(&weights, &mut w);
        assert_eq!(w, bits);
    }

    /// Pieces hold every planned matrix exactly once, each piece one shape
    /// and at most `workspace` elements unless it is a single matrix.
    #[test]
    fn muon_pieces_cover_the_plan() {
        let model = Arch::MArch1.preset("michi-1-base").unwrap();
        for workspace in [1, 1 << 20, MuonConfig::default().workspace, usize::MAX / 2] {
            let plan =
                MuonPlan { cfg: MuonConfig { workspace, ..MuonConfig::default() }, matrices: model.hidden_matrices() };
            let mut seen: Vec<(usize, usize, usize)> = Vec::new();
            for p in plan.pieces() {
                let size = p.rows * p.cols;
                assert!(p.count() > 0 && (p.count() == 1 || p.count() * size <= workspace), "{:?}", (p.count(), size));
                for &(offset, count) in &p.runs {
                    seen.extend((0..count).map(|i| (offset + i * size, p.rows, p.cols)));
                }
            }
            let mut expect: Vec<(usize, usize, usize)> = plan
                .matrices
                .iter()
                .flat_map(|m| (0..m.batch).map(move |i| (m.offset + i * m.size(), m.rows, m.cols)))
                .collect();
            seen.sort();
            expect.sort();
            assert_eq!(seen, expect, "workspace {}", workspace);
        }
    }

    /// A device optimizer restored from downloaded state continues exactly
    /// as an uninterrupted one (Muon, BF16 rounding, a frozen range).
    #[test]
    fn muon_resume_is_exact() {
        for row_norm in [false, true] {
            muon_resume_case(row_norm);
        }
    }

    fn muon_resume_case(row_norm: bool) {
        use crate::backend::cpu::Cpu;
        let be = Cpu::rounding();
        let model = Arch::MArch1.preset("tiny").unwrap();
        let layout = model.layout();
        let n = layout.total;
        let init: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let cfg = OptimizerConfig { weight_decay: 0.1, ..Default::default() };
        // Freeze the local stack and head, as contrastive runs do.
        let local = model.hidden_matrices().iter().map(|m| m.offset).max().unwrap();
        let frozen = vec![(local, n)];
        type State = (Vec<f32>, Vec<f32>, Vec<f32>, u64);
        let fresh = |state: Option<State>| {
            let mut o = match state {
                Some((p, m, v, t)) => AdamW::restore(&layout, p, m, v, t, 1),
                None => AdamW::new(&layout, init.clone(), 1),
            };
            o.freeze(frozen.clone());
            let mut plan = muon_plan(&model);
            plan.cfg.row_norm = row_norm;
            DeviceOptimizer::new(&be, o, Some(plan))
        };
        let (grads, weights) = (be.alloc(DType::F32, n), be.alloc(DType::BF16, n));
        let grad = |t: usize| -> Vec<f32> { (0..n).map(|i| (((i * 3 + t * 7) % 29) as f32 - 14.0) * 0.003).collect() };
        let run = |opt: &mut DeviceOptimizer<Cpu>, steps: std::ops::Range<usize>| {
            for t in steps {
                let g = grad(t);
                be.write(&grads, Host::F32(&g));
                let norm = g.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
                opt.step(&be, &grads, &weights, norm, 1e-2, &cfg).unwrap();
            }
        };
        let mut whole = fresh(None);
        run(&mut whole, 0..4);
        let mut first = fresh(None);
        run(&mut first, 0..2);
        let mut resumed = fresh(Some(first.download(&be)));
        run(&mut resumed, 2..4);
        let (a, b) = (whole.download(&be), resumed.download(&be));
        assert_eq!(a, b);
        // The frozen range is untouched.
        assert_eq!(&a.0[local..], &init[local..]);
        assert!(a.1[local..].iter().all(|&x| x == 0.0));
    }
}
