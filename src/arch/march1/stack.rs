//! One transformer stack (global or local): pre-norm blocks of attention and
//! a feed-forward (dense SwiGLU or mixture of experts), with forward,
//! recomputation and backward passes.
//!
//! The backward pass of a block reads the activations of its forward pass
//! ([`Acts`]). A stack either keeps them for every block (`store`), or keeps
//! only the block inputs (which the model holds) and one set of activations
//! that every block shares: the backward pass of a block then first
//! recomputes its forward pass into that set. Storing costs memory per
//! block and saves the recomputation, about a quarter of the training
//! FLOPs of the stack.

use super::config::StackConfig;
use crate::backend::{Backend, Buf, DType, Gemm, Host, Permute};
use crate::util::Profiler;

use super::params::{BlockParams, FfnParams, Layout};
use crate::arch::params::ParamId;

/// Weights (BF16) and gradients (F32) of a model, as views into two arenas.
pub struct Params<'a, B: Backend> {
    pub layout: &'a Layout,
    pub weights: &'a Buf<B>,
    pub grads: &'a Buf<B>,
}

impl<B: Backend> Params<'_, B> {
    pub fn w(&self, id: ParamId) -> Buf<B> {
        let e = self.layout.entry(id);
        self.weights.slice(e.offset, e.numel())
    }

    pub fn g(&self, id: ParamId) -> Buf<B> {
        let e = self.layout.entry(id);
        self.grads.slice(e.offset, e.numel())
    }
}

/// How a stack mixes positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    /// Causal attention over the whole sequence of rows (flash attention).
    Global,
    /// Causal attention inside each patch of `patch` rows.
    Local { patch: usize },
}

/// Expert assignment of one MoE layer for one micro-batch.
#[derive(Clone, Debug, Default)]
pub struct Routing {
    /// `(first row, padded row count)` of each expert's segment.
    pub segments: Vec<(usize, usize)>,
    /// Total padded rows.
    pub rows: usize,
    /// Tokens routed to each expert (without padding).
    pub counts: Vec<usize>,
}

impl Routing {
    /// Group the `tokens * k` assignments in `idx` by expert, in token order,
    /// padding each expert's segment to a multiple of `align` rows. Returns
    /// the routing, the source row of every permuted row (`-1` for padding)
    /// and the permuted row of every assignment.
    pub fn build(idx: &[i32], tokens: usize, k: usize, experts: usize, align: usize) -> (Routing, Vec<i32>, Vec<i32>) {
        let mut counts = vec![0usize; experts];
        for &e in &idx[..tokens * k] {
            counts[e as usize] += 1;
        }
        let mut segments = Vec::with_capacity(experts);
        let mut start = 0;
        for &c in &counts {
            let padded = c.div_ceil(align) * align;
            segments.push((start, padded));
            start += padded;
        }
        let mut src = vec![-1i32; start];
        let mut pos = vec![0i32; tokens * k];
        let mut next: Vec<usize> = segments.iter().map(|s| s.0).collect();
        for t in 0..tokens {
            for j in 0..k {
                let e = idx[t * k + j] as usize;
                let row = next[e];
                next[e] += 1;
                src[row] = t as i32;
                pos[t * k + j] = row as i32;
            }
        }
        (Routing { segments, rows: start, counts }, src, pos)
    }

    /// Upper bound of padded rows for `tokens` tokens.
    pub fn max_rows(tokens: usize, k: usize, experts: usize, align: usize) -> usize {
        tokens * k + experts * align
    }
}

/// Saved routing state of one MoE layer (device side and host side).
pub struct MoeSlot<B: Backend> {
    pub idx: Buf<B>,
    pub gate: Buf<B>,
    pub scores: Buf<B>,
    pub src_rows: Buf<B>,
    pub pos: Buf<B>,
    pub routing: Routing,
    /// Router bias used for selection (not trained by gradients).
    pub bias: Buf<B>,
}

/// Whether a forward pass of an MoE layer computes its routing or reuses
/// the saved one (recomputation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutingMode {
    Fresh,
    Saved,
}

/// Forward activations of one block that its backward pass reads (and the
/// forward pass writes).
pub struct Acts<B: Backend> {
    /// Attention norm output and its reciprocal RMS.
    xn: Buf<B>,
    rstd1: Buf<B>,
    /// Rotated q, k and v as rows. The local attention reads them in the
    /// backward pass; the global stack only uses them to fill `heads`, so
    /// all its blocks share one buffer.
    qkv: Buf<B>,
    /// Attention output (before the output projection).
    attn: Buf<B>,
    /// `x + attn(norm(x))`, the feed-forward input.
    mid: Buf<B>,
    /// Feed-forward norm output and its reciprocal RMS.
    xn2: Buf<B>,
    rstd2: Buf<B>,
    /// Global attention: q, k, v, o in head layout, and the log-sum-exp.
    heads: Option<[Buf<B>; 4]>,
    lse: Option<Buf<B>>,
    /// Dense feed-forward (or shared expert): gate and up, and the product.
    hx: Buf<B>,
    act: Buf<B>,
    /// Mixture of experts: gathered inputs, gate and up, products, outputs.
    xg: Option<Buf<B>>,
    ehx: Option<Buf<B>>,
    eact: Option<Buf<B>>,
    ey: Option<Buf<B>>,
}

/// Workspace and runtime state of one stack.
pub struct Stack<B: Backend> {
    pub cfg: StackConfig,
    pub kind: AttnKind,
    pub eps: f32,
    pub theta: f32,
    /// Capacity: sequences and rows per sequence.
    pub max_batch: usize,
    pub max_seq: usize,
    pub moe: Vec<MoeSlot<B>>,
    /// Factor on the load-balancing loss of each micro-batch (the model sets
    /// `1 / grad_accum` in `begin_step`, so that the loss is a mean over
    /// micro-batches).
    pub aux_scale: f32,
    /// Whether every block keeps its activations (`acts[l]` for block `l`)
    /// instead of recomputing them into `acts[0]`.
    store: bool,
    acts: Vec<Acts<B>>,
    aux_coef: Option<Buf<B>>,
    /// Block output of a recomputation (recomputing stacks only).
    out: Buf<B>,
    router_logits: Option<Buf<B>>,
    // backward
    dheads: Option<[Buf<B>; 4]>, // dq, dk, dv, do
    delta: Option<Buf<B>>,
    dhx: Buf<B>,
    dact: Buf<B>,
    dey: Option<Buf<B>>,
    dehx: Option<Buf<B>>,
    deact: Option<Buf<B>>,
    dex: Option<Buf<B>>,
    dgate: Option<Buf<B>>,
    drouter: Option<Buf<B>>,
    dyb: Buf<B>,
    dattn: Buf<B>,
    dqkv: Buf<B>,
    dxn: Buf<B>,
}

impl<B: Backend> Stack<B> {
    /// Allocate the workspace for up to `max_batch` sequences of `max_seq`
    /// rows. `moe_layers` lists the MoE layers of this stack in order.
    /// Without `train` there are no backward buffers; with `store` (and
    /// `train`) every block keeps its activations for the backward pass.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        be: &B,
        cfg: &StackConfig,
        kind: AttnKind,
        eps: f32,
        theta: f32,
        max_batch: usize,
        max_seq: usize,
        moe_layers: usize,
        train: bool,
        store: bool,
    ) -> Self {
        let store = store && train;
        let rows = max_batch * max_seq;
        let d = cfg.dim;
        let bf = |n: usize| be.alloc(DType::BF16, n);
        let f = |n: usize| be.alloc(DType::F32, n);
        // Hidden size of the dense feed-forward (or shared expert) of layer
        // `l`, or of any layer (`None`).
        let shared_hidden = cfg.moe.as_ref().map_or(0, |m| m.shared_hidden);
        let hidden_of = |l: usize| if cfg.is_moe(l) { shared_hidden } else { cfg.dense_hidden(l) };
        let max_hidden = (0..cfg.layers).map(hidden_of).max().unwrap_or(0).max(1);
        let global = kind == AttnKind::Global;
        let moe_cfg = cfg.moe.clone();
        let mrows = moe_cfg.as_ref().map_or(0, |m| Routing::max_rows(rows, m.top_k, m.experts, m.row_align));
        let opt = |on: bool, b: Buf<B>| on.then_some(b);
        // Buffers used only by recomputation and the backward pass are left
        // empty in a model for inference.
        let g = |n: usize| if train { n } else { 0 };
        let has_moe = moe_layers > 0;
        let (e, k, h) = moe_cfg.as_ref().map_or((0, 0, 0), |m| (m.experts, m.top_k, cfg.hidden));
        let shared_qkv = global.then(|| bf(rows * 3 * d));
        // The activations of block `l`, or of every block (`None`).
        let acts_for = |l: Option<usize>| {
            let hidden = l.map_or(max_hidden, hidden_of);
            let moe = l.map_or(has_moe, |l| cfg.is_moe(l));
            Acts {
                xn: bf(rows * d),
                rstd1: f(rows),
                qkv: shared_qkv.clone().unwrap_or_else(|| bf(rows * 3 * d)),
                attn: bf(rows * d),
                mid: bf(g(rows * d)),
                xn2: bf(rows * d),
                rstd2: f(rows),
                heads: global.then(|| [bf(rows * d), bf(rows * d), bf(rows * d), bf(rows * d)]),
                lse: global.then(|| f(rows * cfg.heads)),
                hx: bf(rows * 2 * hidden),
                act: bf(rows * hidden),
                xg: opt(moe, bf(mrows * d)),
                ehx: opt(moe, bf(mrows * 2 * h)),
                eact: opt(moe, bf(mrows * h)),
                ey: opt(moe, bf(mrows * d)),
            }
        };
        let acts = if store { (0..cfg.layers).map(|l| acts_for(Some(l))).collect() } else { vec![acts_for(None)] };
        let moe = (0..moe_layers)
            .map(|_| {
                let bias = f(e);
                be.zero(&bias);
                MoeSlot {
                    idx: be.alloc(DType::I32, rows * k),
                    gate: f(rows * k),
                    scores: f(rows * e),
                    src_rows: be.alloc(DType::I32, mrows),
                    pos: be.alloc(DType::I32, rows * k),
                    routing: Routing::default(),
                    bias,
                }
            })
            .collect();
        Stack {
            cfg: cfg.clone(),
            kind,
            eps,
            theta,
            max_batch,
            max_seq,
            moe,
            aux_scale: 1.0,
            store,
            acts,
            aux_coef: opt(has_moe, f(e)),
            out: bf(if train && !store { rows * d } else { 0 }),
            router_logits: opt(has_moe, f(rows * e)),
            dheads: global.then(|| [bf(g(rows * d)), bf(g(rows * d)), bf(g(rows * d)), bf(g(rows * d))]),
            delta: global.then(|| f(g(rows * cfg.heads))),
            dhx: bf(g(rows * 2 * max_hidden)),
            dact: bf(g(rows * max_hidden)),
            dey: opt(has_moe, bf(g(mrows * d))),
            dehx: opt(has_moe, bf(g(mrows * 2 * h))),
            deact: opt(has_moe, bf(g(mrows * h))),
            dex: opt(has_moe, f(g(mrows * d))),
            dgate: opt(has_moe, f(g(rows * k))),
            drouter: opt(has_moe, bf(g(rows * e))),
            dyb: bf(g(rows * d)),
            dattn: bf(g(rows * d)),
            dqkv: bf(g(rows * 3 * d)),
            dxn: f(g(rows * d)),
        }
    }

    fn check_shape(&self, b: usize, s: usize) -> usize {
        assert!(b <= self.max_batch && s <= self.max_seq, "batch {}x{} exceeds workspace", b, s);
        if let AttnKind::Local { patch } = self.kind {
            assert_eq!(s % patch, 0, "local stack rows must be whole patches");
        }
        b * s
    }

    /// Index into `acts` of the activations of block `layer`.
    fn slot(&self, layer: usize) -> usize {
        if self.store { layer } else { 0 }
    }

    /// Forward pass of block `layer` on `b` sequences of `s` rows: `out`
    /// receives `mid + ffn(norm(mid))` with `mid = x + attn(norm(x))`. `out`
    /// must not be the same view as `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn block_forward(
        &mut self,
        be: &B,
        p: &Params<B>,
        blk: &BlockParams,
        layer: usize,
        b: usize,
        s: usize,
        x: &Buf<B>,
        out: &Buf<B>,
    ) {
        // A recomputing stack keeps `mid` only during a recomputation.
        let mid = if self.store { self.acts[layer].mid.clone() } else { out.clone() };
        self.block_forward_into(be, p, blk, layer, b, s, x, &mid, out, RoutingMode::Fresh);
    }

    /// [`Self::block_forward`] with `mid` written to `mid`, which may be the
    /// same view as `out`; `x` may be the same view as `mid`.
    #[allow(clippy::too_many_arguments)]
    fn block_forward_into(
        &mut self,
        be: &B,
        p: &Params<B>,
        blk: &BlockParams,
        layer: usize,
        b: usize,
        s: usize,
        x: &Buf<B>,
        mid: &Buf<B>,
        out: &Buf<B>,
        mode: RoutingMode,
    ) {
        let rows = self.check_shape(b, s);
        let d = self.cfg.dim;
        let n = rows * d;
        let a = self.slot(layer);
        let (x, mid, out) = (x.slice(0, n), mid.slice(0, n), out.slice(0, n));
        let sec = Profiler::section(be, self.tag("attn.fwd"));
        let (xn, rstd1) = (self.acts[a].xn.clone(), self.acts[a].rstd1.clone());
        be.rmsnorm(&x, &p.w(blk.attn_norm), &xn, &rstd1, rows, d, self.eps);
        self.attention_forward(be, p, blk, a, b, s);
        if !mid.same_start(&x) {
            be.copy(&x, &mid);
        }
        be.gemm(&Gemm::new(false, true, rows, d, d, 1.0, &self.acts[a].attn, &p.w(blk.out), 1.0, &mid));
        if !out.same_start(&mid) {
            be.copy(&mid, &out);
        }
        drop(sec);
        let _sec = Profiler::section(be, self.tag("ffn.fwd"));
        let (xn2, rstd2) = (self.acts[a].xn2.clone(), self.acts[a].rstd2.clone());
        be.rmsnorm(&mid, &p.w(blk.ffn_norm), &xn2, &rstd2, rows, d, self.eps);
        self.ffn_forward(be, p, &blk.ffn, a, rows, &xn2, &out, mode);
    }

    /// Backward pass of block `layer`. `x` is the block input saved during
    /// the forward pass; `dx` (F32) holds the gradient of the block output on
    /// entry and of the block input on return. Gradients are added to
    /// `p.grads`.
    #[allow(clippy::too_many_arguments)]
    pub fn block_backward(
        &mut self,
        be: &B,
        p: &Params<B>,
        blk: &BlockParams,
        layer: usize,
        b: usize,
        s: usize,
        x: &Buf<B>,
        dx: &Buf<B>,
    ) {
        let rows = self.check_shape(b, s);
        let d = self.cfg.dim;
        let a = self.slot(layer);
        if !self.store {
            let (mid, out) = (self.acts[a].mid.clone(), self.out.clone());
            self.block_forward_into(be, p, blk, layer, b, s, x, &mid, &out, RoutingMode::Saved);
        }
        let dx = dx.slice(0, rows * d);
        let x = x.slice(0, rows * d);
        let mid = self.acts[a].mid.slice(0, rows * d);
        let (xn, rstd1, xn2, rstd2, attn) = {
            let ac = &self.acts[a];
            (ac.xn.clone(), ac.rstd1.clone(), ac.xn2.clone(), ac.rstd2.clone(), ac.attn.clone())
        };

        // feed-forward
        let sec = Profiler::section(be, self.tag("ffn.bwd"));
        self.ffn_backward(be, p, &blk.ffn, a, rows, &xn2, &dx);
        be.rmsnorm_bwd(&self.dxn, &mid, &p.w(blk.ffn_norm), &rstd2, &dx, &p.g(blk.ffn_norm), rows, d);

        drop(sec);

        // attention
        let _sec = Profiler::section(be, self.tag("attn.bwd"));
        let dyb = self.dyb.slice(0, rows * d);
        be.to_bf16(&dx, &dyb);
        be.gemm(&Gemm::new(true, false, d, d, rows, 1.0, &dyb, &attn, 1.0, &p.g(blk.out)));
        be.gemm(&Gemm::new(false, false, rows, d, d, 1.0, &dyb, &p.w(blk.out), 0.0, &self.dattn));
        self.attention_backward(be, a, b, s);
        let h = self.cfg.heads;
        let hd = self.cfg.head_dim();
        be.rope(&self.dqkv, rows, 3 * d, 2 * h, hd, self.pos_mod(s), self.theta, true);
        be.gemm(&Gemm::new(true, false, 3 * d, d, rows, 1.0, &self.dqkv, &xn, 1.0, &p.g(blk.qkv)));
        be.gemm(&Gemm::new(false, false, rows, d, 3 * d, 1.0, &self.dqkv, &p.w(blk.qkv), 0.0, &self.dxn));
        be.rmsnorm_bwd(&self.dxn, &x, &p.w(blk.attn_norm), &rstd1, &dx, &p.g(blk.attn_norm), rows, d);
    }

    /// Coefficients `c_j = alpha * E * f_j / T` of the balance loss
    /// `alpha * E * sum_j f_j * P_j`, where `f_j` is the fraction of the
    /// `T * k` assignments that went to expert `j` (a constant for the
    /// gradient) and `P_j = mean_t s[t, j] / sum_i s[t, i]`.
    pub fn aux_coefficients(counts: &[usize], tokens: usize, k: usize, alpha: f32) -> Vec<f32> {
        let e = counts.len() as f32;
        let assignments = (tokens * k) as f32;
        counts.iter().map(|&c| alpha * e * (c as f32 / assignments) / tokens as f32).collect()
    }

    /// Profiler label of a section of this stack.
    fn tag(&self, what: &'static str) -> &'static str {
        let global = self.kind == AttnKind::Global;
        match (global, what) {
            (true, "attn.fwd") => "global.attn.fwd",
            (true, "ffn.fwd") => "global.ffn.fwd",
            (true, "attn.bwd") => "global.attn.bwd",
            (true, "ffn.bwd") => "global.ffn.bwd",
            (false, "attn.fwd") => "local.attn.fwd",
            (false, "ffn.fwd") => "local.ffn.fwd",
            (false, "attn.bwd") => "local.attn.bwd",
            (false, "ffn.bwd") => "local.ffn.bwd",
            _ => "other",
        }
    }

    fn pos_mod(&self, s: usize) -> usize {
        match self.kind {
            AttnKind::Global => s,
            AttnKind::Local { patch } => patch,
        }
    }

    /// `acts[a].xn` -> `acts[a].attn` (also leaves the rotated `qkv` and, for
    /// global attention, the head-layout q, k, v, o and the log-sum-exp).
    fn attention_forward(&mut self, be: &B, p: &Params<B>, blk: &BlockParams, a: usize, b: usize, s: usize) {
        let rows = b * s;
        let (d, h, hd) = (self.cfg.dim, self.cfg.heads, self.cfg.head_dim());
        let scale = 1.0 / (hd as f32).sqrt();
        let ac = &self.acts[a];
        be.gemm(&Gemm::new(false, true, rows, 3 * d, d, 1.0, &ac.xn, &p.w(blk.qkv), 0.0, &ac.qkv));
        be.rope(&ac.qkv, rows, 3 * d, 2 * h, hd, self.pos_mod(s), self.theta, false);
        match self.kind {
            AttnKind::Local { patch } => be.local_attn(&ac.qkv, &ac.attn, rows, patch, h, hd, scale),
            AttnKind::Global => {
                let [q, k, v, o] = ac.heads.as_ref().unwrap();
                be.rows_heads(&ac.qkv, 0, 3 * d, q, b, s, h, hd, Permute::ToHeads);
                be.rows_heads(&ac.qkv, d, 3 * d, k, b, s, h, hd, Permute::ToHeads);
                be.rows_heads(&ac.qkv, 2 * d, 3 * d, v, b, s, h, hd, Permute::ToHeads);
                be.attention(q, k, v, o, ac.lse.as_ref().unwrap(), b * h, s, hd, scale);
                be.rows_heads(&ac.attn, 0, d, o, b, s, h, hd, Permute::ToRows);
            }
        }
    }

    /// `self.dattn` -> `self.dqkv` (gradient of the rotated q, k and v).
    fn attention_backward(&mut self, be: &B, a: usize, b: usize, s: usize) {
        let rows = b * s;
        let (d, h, hd) = (self.cfg.dim, self.cfg.heads, self.cfg.head_dim());
        let scale = 1.0 / (hd as f32).sqrt();
        let ac = &self.acts[a];
        match self.kind {
            AttnKind::Local { patch } => be.local_attn_bwd(&ac.qkv, &self.dattn, &self.dqkv, rows, patch, h, hd, scale),
            AttnKind::Global => {
                let [q, k, v, o] = ac.heads.as_ref().unwrap();
                let [dq, dk, dv, dout] = self.dheads.as_ref().unwrap();
                be.rows_heads(&self.dattn, 0, d, dout, b, s, h, hd, Permute::ToHeads);
                let (lse, delta) = (ac.lse.as_ref().unwrap(), self.delta.as_ref().unwrap());
                be.attention_bwd(q, k, v, o, dout, lse, delta, dq, dk, dv, b * h, s, hd, scale);
                be.rows_heads(&self.dqkv, 0, 3 * d, dq, b, s, h, hd, Permute::ToRows);
                be.rows_heads(&self.dqkv, d, 3 * d, dk, b, s, h, hd, Permute::ToRows);
                be.rows_heads(&self.dqkv, 2 * d, 3 * d, dv, b, s, h, hd, Permute::ToRows);
            }
        }
    }

    /// Dense SwiGLU on `x` (`rows x d`), added into `out`, with the
    /// intermediates in `acts[a]`.
    #[allow(clippy::too_many_arguments)]
    fn dense_forward(
        &self,
        be: &B,
        p: &Params<B>,
        w13: ParamId,
        w2: ParamId,
        hidden: usize,
        a: usize,
        rows: usize,
        x: &Buf<B>,
        out: &Buf<B>,
    ) {
        let d = self.cfg.dim;
        let ac = &self.acts[a];
        be.gemm(&Gemm::new(false, true, rows, 2 * hidden, d, 1.0, x, &p.w(w13), 0.0, &ac.hx));
        be.swiglu(&ac.hx, &ac.act, rows, hidden);
        be.gemm(&Gemm::new(false, true, rows, d, hidden, 1.0, &ac.act, &p.w(w2), 1.0, out));
    }

    /// Backward of [`Self::dense_forward`] (whose intermediates `acts[a]`
    /// still holds). `dout` F32; adds into `self.dxn` when `accumulate`,
    /// otherwise overwrites it.
    #[allow(clippy::too_many_arguments)]
    fn dense_backward(
        &self,
        be: &B,
        p: &Params<B>,
        w13: ParamId,
        w2: ParamId,
        hidden: usize,
        a: usize,
        rows: usize,
        x: &Buf<B>,
        dout: &Buf<B>,
        accumulate: bool,
    ) {
        let d = self.cfg.dim;
        let ac = &self.acts[a];
        let dyb = self.dyb.slice(0, rows * d);
        be.to_bf16(dout, &dyb);
        be.gemm(&Gemm::new(true, false, d, hidden, rows, 1.0, &dyb, &ac.act, 1.0, &p.g(w2)));
        be.gemm(&Gemm::new(false, false, rows, hidden, d, 1.0, &dyb, &p.w(w2), 0.0, &self.dact));
        be.swiglu_bwd(&ac.hx, &self.dact, &self.dhx, rows, hidden);
        be.gemm(&Gemm::new(true, false, 2 * hidden, d, rows, 1.0, &self.dhx, x, 1.0, &p.g(w13)));
        let beta = if accumulate { 1.0 } else { 0.0 };
        be.gemm(&Gemm::new(false, false, rows, d, 2 * hidden, 1.0, &self.dhx, &p.w(w13), beta, &self.dxn));
    }

    #[allow(clippy::too_many_arguments)]
    fn ffn_forward(
        &mut self,
        be: &B,
        p: &Params<B>,
        ffn: &FfnParams,
        a: usize,
        rows: usize,
        x: &Buf<B>,
        out: &Buf<B>,
        mode: RoutingMode,
    ) {
        match ffn {
            FfnParams::Dense { w13, w2, hidden } => self.dense_forward(be, p, *w13, *w2, *hidden, a, rows, x, out),
            FfnParams::Moe { router, w13, w2, shared, moe_index } => {
                self.moe_forward(be, p, *router, *w13, *w2, *moe_index, a, rows, x, out, mode);
                if let Some(sh) = shared
                    && let FfnParams::Dense { w13, w2, hidden } = **sh
                {
                    self.dense_forward(be, p, w13, w2, hidden, a, rows, x, out);
                }
            }
        }
    }

    /// Writes `self.dxn` = gradient of the feed-forward input.
    #[allow(clippy::too_many_arguments)]
    fn ffn_backward(
        &mut self,
        be: &B,
        p: &Params<B>,
        ffn: &FfnParams,
        a: usize,
        rows: usize,
        x: &Buf<B>,
        dout: &Buf<B>,
    ) {
        match ffn {
            FfnParams::Dense { w13, w2, hidden } => {
                self.dense_backward(be, p, *w13, *w2, *hidden, a, rows, x, dout, false)
            }
            FfnParams::Moe { router, w13, w2, shared, moe_index } => {
                if let Some(sh) = shared {
                    if let FfnParams::Dense { w13, w2, hidden } = **sh {
                        // The shared expert has its own intermediates (the
                        // routed experts use others), so its backward can
                        // run first and initialise dxn.
                        self.dense_backward(be, p, w13, w2, hidden, a, rows, x, dout, false);
                    }
                } else {
                    be.zero(&self.dxn.slice(0, rows * self.cfg.dim));
                }
                self.moe_backward(be, p, *router, *w13, *w2, *moe_index, a, rows, x, dout);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_forward(
        &mut self,
        be: &B,
        p: &Params<B>,
        router: ParamId,
        w13: ParamId,
        w2: ParamId,
        slot: usize,
        a: usize,
        rows: usize,
        x: &Buf<B>,
        out: &Buf<B>,
        mode: RoutingMode,
    ) {
        let m = self.cfg.moe.clone().unwrap();
        let (d, h, e, k) = (self.cfg.dim, self.cfg.hidden, m.experts, m.top_k);
        if mode == RoutingMode::Fresh {
            let _sec = Profiler::section(be, "global.moe.route");
            let logits = self.router_logits.clone().unwrap();
            be.gemm(&Gemm::new(false, true, rows, e, d, 1.0, x, &p.w(router), 0.0, &logits));
            let s = &mut self.moe[slot];
            be.router(&logits, &s.bias, &s.scores, &s.idx, &s.gate, rows, e, k);
            let mut idx = vec![0i32; rows * k];
            be.read_i32(&s.idx.slice(0, rows * k), &mut idx);
            let (routing, src, pos) = Routing::build(&idx, rows, k, e, m.row_align);
            be.write(&s.src_rows.slice(0, routing.rows), Host::I32(&src));
            be.write(&s.pos.slice(0, rows * k), Host::I32(&pos));
            s.routing = routing;
        }
        let s = &self.moe[slot];
        let mrows = s.routing.rows;
        let ac = &self.acts[a];
        let (xg, ehx, eact, ey) =
            (ac.xg.as_ref().unwrap(), ac.ehx.as_ref().unwrap(), ac.eact.as_ref().unwrap(), ac.ey.as_ref().unwrap());
        be.gather(x, &s.src_rows, xg, mrows, d);
        let (w13, w2) = (p.w(w13), p.w(w2));
        for (ex, &(start, cnt)) in s.routing.segments.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let xe = xg.slice(start * d, cnt * d);
            let he = ehx.slice(start * 2 * h, cnt * 2 * h);
            be.gemm(&Gemm::new(false, true, cnt, 2 * h, d, 1.0, &xe, &w13.slice(ex * 2 * h * d, 2 * h * d), 0.0, &he));
        }
        be.swiglu(ehx, eact, mrows, h);
        for (ex, &(start, cnt)) in s.routing.segments.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let ae = eact.slice(start * h, cnt * h);
            let ye = ey.slice(start * d, cnt * d);
            be.gemm(&Gemm::new(false, true, cnt, d, h, 1.0, &ae, &w2.slice(ex * d * h, d * h), 0.0, &ye));
        }
        be.combine(ey, &s.pos, Some(&s.gate), out, rows, k, d);
    }

    /// Adds the gradient of the routed experts and the router into
    /// `self.dxn` (which must already be initialised).
    #[allow(clippy::too_many_arguments)]
    fn moe_backward(
        &mut self,
        be: &B,
        p: &Params<B>,
        router: ParamId,
        w13: ParamId,
        w2: ParamId,
        slot: usize,
        a: usize,
        rows: usize,
        x: &Buf<B>,
        dout: &Buf<B>,
    ) {
        let m = self.cfg.moe.clone().unwrap();
        let (d, h, e, k) = (self.cfg.dim, self.cfg.hidden, m.experts, m.top_k);
        let s = &self.moe[slot];
        let mrows = s.routing.rows;
        let ac = &self.acts[a];
        let (xg, ehx, eact, ey) =
            (ac.xg.as_ref().unwrap(), ac.ehx.as_ref().unwrap(), ac.eact.as_ref().unwrap(), ac.ey.as_ref().unwrap());
        let (dey, dehx, deact, dex) = (
            self.dey.clone().unwrap(),
            self.dehx.clone().unwrap(),
            self.deact.clone().unwrap(),
            self.dex.clone().unwrap(),
        );
        let dgate = self.dgate.clone().unwrap();
        be.zero(&dey.slice(0, mrows * d));
        be.combine_bwd(dout, ey, &s.pos, &s.gate, &dey, &dgate, rows, k, d);
        let (w13w, w2w, w13g, w2g) = (p.w(w13), p.w(w2), p.g(w13), p.g(w2));
        for (ex, &(start, cnt)) in s.routing.segments.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let dye = dey.slice(start * d, cnt * d);
            let ae = eact.slice(start * h, cnt * h);
            let dae = deact.slice(start * h, cnt * h);
            be.gemm(&Gemm::new(true, false, d, h, cnt, 1.0, &dye, &ae, 1.0, &w2g.slice(ex * d * h, d * h)));
            be.gemm(&Gemm::new(false, false, cnt, h, d, 1.0, &dye, &w2w.slice(ex * d * h, d * h), 0.0, &dae));
        }
        be.swiglu_bwd(ehx, &deact, &dehx, mrows, h);
        for (ex, &(start, cnt)) in s.routing.segments.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let dhe = dehx.slice(start * 2 * h, cnt * 2 * h);
            let xe = xg.slice(start * d, cnt * d);
            let dxe = dex.slice(start * d, cnt * d);
            be.gemm(&Gemm::new(
                true,
                false,
                2 * h,
                d,
                cnt,
                1.0,
                &dhe,
                &xe,
                1.0,
                &w13g.slice(ex * 2 * h * d, 2 * h * d),
            ));
            be.gemm(&Gemm::new(
                false,
                false,
                cnt,
                d,
                2 * h,
                1.0,
                &dhe,
                &w13w.slice(ex * 2 * h * d, 2 * h * d),
                0.0,
                &dxe,
            ));
        }
        be.combine(&dex, &s.pos, None, &self.dxn, rows, k, d);
        let drouter = self.drouter.clone().unwrap();
        let aux = if m.aux_loss > 0.0 {
            let coef = self.aux_coef.clone().unwrap();
            be.write(
                &coef,
                Host::F32(&Self::aux_coefficients(&s.routing.counts, rows, k, m.aux_loss * self.aux_scale)),
            );
            Some(coef)
        } else {
            None
        };
        be.router_bwd(&dgate, &s.gate, &s.scores, &s.idx, aux.as_ref(), &drouter, rows, e, k);
        be.gemm(&Gemm::new(true, false, e, d, rows, 1.0, &drouter, x, 1.0, &p.g(router)));
        be.gemm(&Gemm::new(false, false, rows, d, e, 1.0, &drouter, &p.w(router), 1.0, &self.dxn));
    }
}
