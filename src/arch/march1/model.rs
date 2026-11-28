//! The MArch 1 model: a patch-level global transformer (optionally with a
//! mixture of experts) and a token-level local transformer.
//!
//! For a sequence of `S` patches of `P` tokens (`t[0..S*P]`):
//!
//! 1. Global input of patch `i`: the embeddings of the `P` tokens of patch
//!    `i - 1` (PAD for `i = 0`), concatenated and projected to the global
//!    width. The embedding of a media token also gets a linear projection of
//!    its payload (values `q / 127.5 - 1` for bytes `q`).
//! 2. Global stack: causal attention over patches.
//! 3. Local input of token `j` of patch `i`: a slice of a projection of the
//!    global output `h[i]`, plus the embedding of token `j - 1` of the same
//!    patch (PAD for `j = 0`).
//! 4. Local stack: causal attention inside the patch.
//! 5. Head: logits over the vocabulary; token `t[i*P + j]` is the target.
//!
//! Embeddings ([`Output::Embedding`]) use the global stack only: a sequence
//! of `n` tokens is followed by PAD inputs, and its embedding is the final
//! global state `h[i]` of patch `i = ceil(n / P)`, the first patch whose
//! state has seen every token (`last` pooling), or the mean of `h[1..=i]`
//! (`mean` pooling; `h[0]` has seen no token).

use super::config::Config;
use super::params::Layout;
use super::stack::{AttnKind, Params, Stack};
use super::tokens::{Media, Tokens, vocab};
use crate::arch::params::ParamLayout;
use crate::arch::{Batch, LanguageModel, ModelConfig, Output, Passes, Pooling};
use crate::backend::{Backend, Buf, DType, Gemm, Host};
use crate::data::media::MediaItem;
use crate::util::Profiler;

/// A model instance on a backend: weights, optional gradients, and the
/// workspace for micro-batches up to a fixed size.
pub struct Model<B: Backend> {
    pub cfg: Config,
    /// `cfg` as a configuration of any architecture.
    model_config: ModelConfig,
    /// Shared, so that a pass can hold it while borrowing the model mutably.
    pub layout: std::sync::Arc<Layout>,
    pub weights: Buf<B>,
    /// Empty when the model was created for inference.
    pub grads: Buf<B>,
    pub max_batch: usize,
    pub max_patches: usize,
    /// Patches per pass of the local stack and the head (a chunk of the
    /// micro-batch; [`Passes::Train`]).
    local_chunk: usize,
    pub output: Output,
    global: Stack<B>,
    local: Stack<B>,
    ids_g: Buf<B>,
    ids_l: Buf<B>,
    targets: Buf<B>,
    weight: Buf<B>,
    loss: Buf<B>,
    u: Buf<B>,
    xs: Vec<Buf<B>>,
    h: Buf<B>,
    rstd_h: Buf<B>,
    ys: Vec<Buf<B>>,
    yn: Buf<B>,
    rstd_y: Buf<B>,
    logits: Buf<B>,
    dlogits: Buf<B>,
    dy: Buf<B>,
    dyn_: Buf<B>,
    dyb: Buf<B>,
    dx: Buf<B>,
    dh: Buf<B>,
    dxb: Buf<B>,
    du: Buf<B>,
    // embeddings: pooling weights per global row (BF16 for the product, F32
    // for the backward), the sequence of each row, the pooled vectors and
    // their gradient
    pool_w: Buf<B>,
    pool_wf: Buf<B>,
    pool_seq: Buf<B>,
    emb: Buf<B>,
    demb: Buf<B>,
    /// Rows pooled for each sequence of the last embedding pass.
    pool_count: Vec<usize>,
    // media payloads: values (BF16, visual rows then audio rows), their
    // projections (BF16, plus a zero row), the projection row added to each
    // global input row (the zero row for most), the global input row of each
    // payload, and the gathered gradient of those rows
    media_vals: Buf<B>,
    media_proj: Buf<B>,
    media_pos: Buf<B>,
    media_rows: Buf<B>,
    du_bf: Buf<B>,
    media_grad: Buf<B>,
    /// Visual and audio payloads of the last forward pass.
    media_counts: (usize, usize),
    /// Shape of the last forward pass.
    shape: (usize, usize),
    /// Tokens routed to each expert of each MoE layer since the last reset
    /// (training forward passes only).
    pub expert_counts: Vec<Vec<u64>>,
    /// What row 0 of `h` holds for [`Self::next_logits`], if anything.
    decode: Option<Decoded>,
    /// Counts the changes of weights and router biases made through the
    /// model's methods; a [`Decoded`] state of another version is stale.
    version: std::cell::Cell<u64>,
}

/// The global state that [`Model::next_logits`] keeps in row 0 of `h`: the
/// state of patch `patch` given the tokens `prefix` (its first `patch`
/// patches) and their payloads.
struct Decoded {
    patch: usize,
    prefix: Vec<u16>,
    media: Vec<MediaItem>,
    version: u64,
}

impl<B: Backend> Model<B> {
    /// Model inputs derived from the tokens of a batch of sequences of whole
    /// patches: `(global ids, local ids, targets)`, each `b * len` long.
    pub fn inputs(batch: &Batch, patch: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        let n = batch.tokens.len();
        let seq = batch.len;
        assert!(seq.is_multiple_of(patch), "sequence length {} is not a multiple of the patch {}", seq, patch);
        assert_eq!(n, batch.b * seq, "batch has {} tokens, expected {}", n, batch.b * seq);
        let pad = Config::pad();
        let mut g = vec![0i32; n];
        let mut l = vec![0i32; n];
        let mut t = vec![0i32; n];
        for i in 0..n {
            let within = i % seq;
            t[i] = batch.tokens[i] as i32;
            g[i] = if within < patch { pad } else { batch.tokens[i - patch] as i32 };
            l[i] = if i % patch == 0 { pad } else { batch.tokens[i - 1] as i32 };
        }
        (g, l, t)
    }

    /// Allocate a model for micro-batches of up to `max_batch` sequences of
    /// `max_patches` patches. Weights are uninitialised until
    /// [`Self::set_weights`] or [`Self::set_weights_bf16`]. For inference,
    /// gradients and backward workspaces are not allocated; for training,
    /// the stacks named in `passes` (`global`, `local`) store their
    /// activations. For [`Output::Embedding`] the local stack and the head
    /// get no workspace.
    pub fn new(be: &B, cfg: &Config, max_batch: usize, max_patches: usize, passes: &Passes, output: Output) -> Self {
        cfg.validate().expect("invalid model configuration");
        let train = passes.is_train();
        let layout = std::sync::Arc::new(Layout::new(cfg));
        let (p, g, l) = (cfg.patch, &cfg.global, &cfg.local);
        let t = max_batch * max_patches;
        let n = t * p;
        let tokens = output == Output::Tokens;
        let embed = output == Output::Embedding;
        // Workspace of the token path (local stack, head) and of embeddings.
        let nl = if tokens { n } else { 0 };
        let te = if embed { t } else { 0 };
        let local_batch = if tokens { max_batch } else { 0 };
        let v = vocab().size();
        let bf = |len: usize| be.alloc(DType::BF16, len);
        let f = |len: usize| be.alloc(DType::F32, len);
        let i = |len: usize| be.alloc(DType::I32, len);
        let weights = bf(layout.arena.total);
        let grads = f(if train { layout.arena.total } else { 0 });
        let global = Stack::new(
            be,
            g,
            AttnKind::Global,
            cfg.norm_eps,
            cfg.rope_theta,
            max_batch,
            max_patches,
            layout.moe_layers,
            train,
            passes.stores("global"),
        );
        // The local stack attends only inside a patch, so it (and the head)
        // can run on any whole patches at a time. A recomputing local stack
        // runs in chunks of about LOCAL_CHUNK_TOKENS tokens and its workspace
        // holds one chunk; a storing one keeps every block's activations and
        // runs in one pass.
        let local_chunk = match passes.chunk_tokens() {
            Some(tokens) if !passes.stores("local") => (tokens / p).clamp(1, t.max(1)),
            _ => t.max(1),
        };
        let local_rows = if local_batch > 0 { local_chunk * p } else { 0 };
        let local = Stack::new(
            be,
            l,
            AttnKind::Local { patch: p },
            cfg.norm_eps,
            cfg.rope_theta,
            if local_rows > 0 { 1 } else { 0 },
            local_rows,
            0,
            train,
            passes.stores("local"),
        );
        let experts = g.moe.as_ref().map_or(0, |m| m.experts);
        // Payload rows: at most one per token, plus the padding of each kind.
        let nm = if tokens { n + 2 * Self::MEDIA_ROW_ALIGN } else { 0 };
        let payload = Media::ALL.iter().map(|m| m.payload()).max().unwrap();
        let e = cfg.global_embed;
        Model {
            cfg: cfg.clone(),
            model_config: ModelConfig::MArch1(cfg.clone()),
            weights,
            grads,
            max_batch,
            max_patches,
            local_chunk,
            output,
            global,
            local,
            ids_g: i(n),
            ids_l: i(nl),
            targets: i(nl),
            weight: f(nl),
            loss: f(nl),
            u: bf(n * cfg.global_embed),
            xs: (0..=g.layers).map(|_| bf(t * g.dim)).collect(),
            h: bf(t * g.dim),
            rstd_h: f(t),
            ys: (0..=l.layers).map(|_| bf(nl * l.dim)).collect(),
            yn: bf(nl * l.dim),
            rstd_y: f(nl),
            logits: f(nl * v),
            dlogits: bf(nl * v),
            dy: f(if train { local_rows * l.dim } else { 0 }),
            dyn_: f(if train { local_rows * l.dim } else { 0 }),
            dyb: bf(if train { local_rows * l.dim } else { 0 }),
            dx: f(if train { t * g.dim } else { 0 }),
            dh: f(if train { t * g.dim } else { 0 }),
            dxb: bf(if train { t * g.dim } else { 0 }),
            du: f(if train { n * cfg.global_embed } else { 0 }),
            pool_w: bf(te),
            pool_wf: f(if train { te } else { 0 }),
            pool_seq: i(if train { te } else { 0 }),
            emb: f(if embed { max_batch * g.dim } else { 0 }),
            demb: f(if embed && train { max_batch * g.dim } else { 0 }),
            pool_count: Vec::new(),
            media_vals: bf(nm * payload),
            media_proj: bf(if tokens { (nm + 1) * e } else { 0 }),
            media_pos: i(if tokens { n } else { 0 }),
            media_rows: i(nm),
            du_bf: bf(if train && tokens { n * e } else { 0 }),
            media_grad: bf(if train { nm * e } else { 0 }),
            media_counts: (0, 0),
            shape: (0, 0),
            expert_counts: vec![vec![0; experts]; layout.moe_layers],
            decode: None,
            version: std::cell::Cell::new(0),
            layout,
        }
    }

    pub fn is_training(&self) -> bool {
        !self.grads.is_empty()
    }

    /// Set all weights from f32 values of the whole arena (rounded to BF16
    /// on backends that store BF16).
    pub fn set_weights(&self, be: &B, values: &[f32]) {
        assert_eq!(values.len(), self.layout.arena.total);
        be.write(&self.weights, Host::F32(values));
        self.version.set(self.version.get() + 1);
    }

    /// Set all weights from BF16 bit patterns of the whole arena.
    pub fn set_weights_bf16(&self, be: &B, bits: &[u16]) {
        assert_eq!(bits.len(), self.layout.arena.total);
        be.write(&self.weights, Host::BF16(bits));
        self.version.set(self.version.get() + 1);
    }

    pub fn zero_grads(&self, be: &B) {
        be.zero(&self.grads);
    }

    /// Router biases of every MoE layer.
    pub fn router_biases(&self, be: &B) -> Vec<Vec<f32>> {
        self.global
            .moe
            .iter()
            .map(|s| {
                let mut v = vec![0.0; s.bias.len()];
                be.read_f32(&s.bias, &mut v);
                v
            })
            .collect()
    }

    pub fn set_router_biases(&self, be: &B, biases: &[Vec<f32>]) {
        assert_eq!(biases.len(), self.global.moe.len(), "router bias count mismatch");
        for (s, b) in self.global.moe.iter().zip(biases) {
            be.write(&s.bias, Host::F32(b));
        }
        self.version.set(self.version.get() + 1);
    }

    /// Selected experts of every MoE layer in the last forward pass.
    pub fn routing_indices(&self, be: &B) -> Vec<Vec<i32>> {
        let (b, s) = self.shape;
        self.global
            .moe
            .iter()
            .map(|slot| {
                let k = slot.idx.len() / (self.max_batch * self.max_patches);
                let mut v = vec![0; b * s * k];
                be.read_i32(&slot.idx.slice(0, v.len()), &mut v);
                v
            })
            .collect()
    }

    /// Set the factor on the load-balancing loss of each micro-batch.
    pub fn set_aux_scale(&mut self, scale: f32) {
        self.global.aux_scale = scale;
    }

    /// Value of the load-balancing loss of the last forward pass (summed
    /// over MoE layers, before [`Self::set_aux_scale`]).
    pub fn balance_loss(&self, be: &B) -> f64 {
        let Some(m) = &self.cfg.global.moe else { return 0.0 };
        let (b, s) = self.shape;
        let (t, e, k) = (b * s, m.experts, m.top_k);
        let mut total = 0.0f64;
        for slot in &self.global.moe {
            let mut sc = vec![0.0f32; t * e];
            be.read_f32(&slot.scores.slice(0, t * e), &mut sc);
            let c = Stack::<B>::aux_coefficients(&slot.routing.counts, t, k, m.aux_loss);
            for row in sc.chunks(e) {
                let z: f32 = row.iter().sum();
                total += row.iter().zip(&c).map(|(s, c)| (*c * *s / z) as f64).sum::<f64>();
            }
        }
        total
    }

    pub fn reset_expert_counts(&mut self) {
        for c in &mut self.expert_counts {
            c.fill(0);
        }
    }

    fn upload(&mut self, be: &B, batch: &Batch) -> usize {
        assert_eq!(self.output, Output::Tokens, "token forward pass on a model built for embeddings");
        self.decode = None;
        let s = batch.len / self.cfg.patch;
        assert!(batch.b <= self.max_batch && s <= self.max_patches, "batch larger than the model workspace");
        let (g, l, t) = Self::inputs(batch, self.cfg.patch);
        let n = t.len();
        assert_eq!(batch.weights.len(), n);
        be.write(&self.ids_g.slice(0, n), Host::I32(&g));
        be.write(&self.ids_l.slice(0, n), Host::I32(&l));
        be.write(&self.targets.slice(0, n), Host::I32(&t));
        be.write(&self.weight.slice(0, n), Host::F32(&batch.weights));
        self.shape = (batch.b, s);
        self.upload_media(be, batch);
        n
    }

    /// Check the payloads of a batch and upload those that reach a global
    /// input row: the payload of token `j` joins the input of row `j + P`,
    /// which exists unless `j` is in the last patch of its sequence.
    fn upload_media(&mut self, be: &B, batch: &Batch) {
        let (n, seq, p, e) = (batch.tokens.len(), batch.len, self.cfg.patch, self.cfg.global_embed);
        let mut last = None;
        for m in &batch.media {
            assert!(m.index < n && last.is_none_or(|l| m.index > l), "media payloads out of order or range");
            last = Some(m.index);
            let len = Tokens::payload_of(batch.tokens[m.index]);
            assert_eq!(len, Some(m.values.len()), "payload of {} bytes for token {}", m.values.len(), m.index);
        }
        let media = batch.tokens.iter().filter(|&&t| Tokens::payload_of(t).is_some()).count();
        assert_eq!(media, batch.media.len(), "a media token without a payload");
        let used = |m: &&crate::data::media::MediaItem| m.index % seq + p < seq;
        let audio = Tokens::media(Media::Audio).id();
        let (visual, aud): (Vec<_>, Vec<_>) =
            batch.media.iter().filter(used).partition(|m| batch.tokens[m.index] != audio);
        // Row counts are padded with zero payloads (and gradient rows that
        // gather nothing), which bounds the number of distinct matrix shapes.
        let pad = |c: usize| c.div_ceil(Self::MEDIA_ROW_ALIGN) * Self::MEDIA_ROW_ALIGN;
        let (pv, pa) = (pad(visual.len()), pad(aud.len()));
        let r = pv + pa;
        self.media_counts = (pv, pa);
        if r == 0 {
            return;
        }
        let (kv, ka) = (Media::Visual.payload(), Media::Audio.payload());
        let mut vals = vec![0.0f32; pv * kv + pa * ka];
        let mut pos = vec![r as i32; n];
        let mut rows = vec![-1i32; r];
        let slots = visual
            .iter()
            .enumerate()
            .map(|(k, m)| (k, k * kv, m))
            .chain(aud.iter().enumerate().map(|(k, m)| (pv + k, pv * kv + k * ka, m)));
        for (k, at, m) in slots {
            for (v, &q) in vals[at..at + m.values.len()].iter_mut().zip(&m.values) {
                *v = q as f32 / 127.5 - 1.0;
            }
            pos[m.index + p] = k as i32;
            rows[k] = (m.index + p) as i32;
        }
        be.write(&self.media_vals.slice(0, vals.len()), Host::F32(&vals));
        be.write(&self.media_pos.slice(0, n), Host::I32(&pos));
        be.write(&self.media_rows.slice(0, r), Host::I32(&rows));
        be.zero(&self.media_proj.slice(r * e, e));
    }

    /// `(first patch, patches)` of each pass of the local stack over `t`
    /// patches.
    fn local_chunks(&self, t: usize) -> Vec<(usize, usize)> {
        (0..t).step_by(self.local_chunk).map(|t0| (t0, self.local_chunk.min(t - t0))).collect()
    }

    /// Payload rows of each kind are padded to a multiple of this.
    pub const MEDIA_ROW_ALIGN: usize = 64;

    /// `(visual, audio)` slices of the payload values of the last upload.
    fn media_values(&self) -> (Buf<B>, Buf<B>) {
        let (v, a) = self.media_counts;
        let kv = Media::Visual.payload();
        (self.media_vals.slice(0, v * kv), self.media_vals.slice(v * kv, a * Media::Audio.payload()))
    }

    /// Forward pass up to the per-token loss. With `count_experts`, adds the
    /// routing of every MoE layer to [`Self::expert_counts`].
    pub fn forward(&mut self, be: &B, batch: &Batch, count_experts: bool) {
        self.upload(be, batch);
        self.global_forward(be, count_experts);
        let (b, s) = self.shape;
        let (p, gd, ld) = (self.cfg.patch, self.cfg.global.dim, self.cfg.local.dim);
        let t = b * s;
        let (weights, grads) = (self.weights.clone(), self.grads.clone());
        let lay = self.layout.clone();
        let pr = Params { layout: &lay, weights: &weights, grads: &grads };
        let v = vocab().size();
        for (t0, tc) in self.local_chunks(t) {
            let (r0, nc) = (t0 * p, tc * p);
            let rows = |b: &Buf<B>, w: usize| b.slice(r0 * w, nc * w);
            let y0 = rows(&self.ys[0], ld);
            let h = self.h.slice(t0 * gd, tc * gd);
            be.gemm(&Gemm::new(false, true, tc, p * ld, gd, 1.0, &h, &pr.w(lay.local_in), 0.0, &y0));
            be.embedding(&rows(&self.ids_l, 1), &pr.w(lay.local_embed), &y0, nc, ld, true);
            for (i, blk) in lay.local_blocks.iter().enumerate() {
                let (y, next) = (rows(&self.ys[i], ld), rows(&self.ys[i + 1], ld));
                self.local.block_forward(be, &pr, blk, i, 1, nc, &y, &next);
            }
            let _sec = Profiler::section(be, "model.head.fwd");
            let (yl, yn) = (rows(&self.ys[lay.local_blocks.len()], ld), rows(&self.yn, ld));
            be.rmsnorm(&yl, &pr.w(lay.local_norm), &yn, &rows(&self.rstd_y, 1), nc, ld, self.cfg.norm_eps);
            let logits = rows(&self.logits, v);
            be.gemm(&Gemm::new(false, true, nc, v, ld, 1.0, &yn, &pr.w(lay.head), 0.0, &logits));
            let (tg, wt, ls) = (rows(&self.targets, 1), rows(&self.weight, 1), rows(&self.loss, 1));
            be.cross_entropy(&logits, &tg, &wt, &ls, &rows(&self.dlogits, v), nc, v);
        }
    }

    /// Global passes of [`Self::next_logits`] cover a multiple of this many
    /// patches, which bounds the number of distinct shapes a backend sees.
    pub const DECODE_ROUND: usize = 16;

    /// Logits of the token that follows `tokens` (one sequence; `media`
    /// holds the payloads of its media tokens, in index order), equal to
    /// those of a [`Self::forward`] over the same tokens.
    ///
    /// The global stack runs once per patch: the state of the patch being
    /// written depends only on the patches before it, so it is kept (row 0
    /// of `h`) and reused while later calls extend the same patches. Each
    /// call then runs only the local stack and the head over that one patch.
    /// So generating `n` tokens costs `n / patch` global passes over the
    /// context instead of `n` passes of the whole model. The kept state is
    /// dropped by any other pass and by changes of the weights made through
    /// the model's methods; writing the weight buffer directly needs a call
    /// of [`Self::reset_decode`].
    pub fn next_logits(&mut self, be: &B, tokens: &[u16], media: &[MediaItem]) -> Vec<f32> {
        assert_eq!(self.output, Output::Tokens, "next_logits on a model built for embeddings");
        let (p, gd, ld) = (self.cfg.patch, self.cfg.global.dim, self.cfg.local.dim);
        let (i, j) = (tokens.len() / p, tokens.len() % p);
        assert!(i < self.max_patches, "{} tokens do not fit the context of {} patches", tokens.len(), self.max_patches);
        let prefix = &tokens[..i * p];
        let before = &media[..media.partition_point(|m| m.index < i * p)];
        let fresh = self.decode.as_ref().is_some_and(|d| {
            d.patch == i && d.prefix == prefix && d.media == before && d.version == self.version.get()
        });
        if !fresh {
            let before = before.to_vec();
            let s = (i + 1).div_ceil(Self::DECODE_ROUND).saturating_mul(Self::DECODE_ROUND).min(self.max_patches);
            let mut ids = prefix.to_vec();
            ids.resize(s * p, 0);
            let batch = Batch { b: 1, len: s * p, tokens: ids, weights: vec![0.0; s * p], media: before.clone() };
            self.upload(be, &batch);
            self.global_forward(be, false);
            if i > 0 {
                be.copy(&self.h.slice(i * gd, gd), &self.h.slice(0, gd));
            }
            self.decode =
                Some(Decoded { patch: i, prefix: prefix.to_vec(), media: before, version: self.version.get() });
        }
        // The local stack over patch `i`: token `k` reads token `k - 1`;
        // positions after `j` do not influence position `j`.
        let pad = Config::pad();
        let ids: Vec<i32> =
            (0..p).map(|k| if k == 0 { pad } else { tokens.get(i * p + k - 1).map_or(0, |&t| t as i32) }).collect();
        be.write(&self.ids_l.slice(0, p), Host::I32(&ids));
        let (weights, grads) = (self.weights.clone(), self.grads.clone());
        let lay = self.layout.clone();
        let pr = Params { layout: &lay, weights: &weights, grads: &grads };
        let v = vocab().size();
        let y0 = self.ys[0].slice(0, p * ld);
        be.gemm(&Gemm::new(false, true, 1, p * ld, gd, 1.0, &self.h.slice(0, gd), &pr.w(lay.local_in), 0.0, &y0));
        be.embedding(&self.ids_l.slice(0, p), &pr.w(lay.local_embed), &y0, p, ld, true);
        for (k, blk) in lay.local_blocks.iter().enumerate() {
            let (y, next) = (self.ys[k].slice(0, p * ld), self.ys[k + 1].slice(0, p * ld));
            self.local.block_forward(be, &pr, blk, k, 1, p, &y, &next);
        }
        let (yl, yn) = (self.ys[lay.local_blocks.len()].slice(0, p * ld), self.yn.slice(0, p * ld));
        be.rmsnorm(&yl, &pr.w(lay.local_norm), &yn, &self.rstd_y.slice(0, p), p, ld, self.cfg.norm_eps);
        let logits = self.logits.slice(0, p * v);
        be.gemm(&Gemm::new(false, true, p, v, ld, 1.0, &yn, &pr.w(lay.head), 0.0, &logits));
        let mut out = vec![0.0; v];
        be.read_f32(&logits.slice(j * v, v), &mut out);
        out
    }

    /// Drop the state kept by [`Self::next_logits`].
    pub fn reset_decode(&mut self) {
        self.decode = None;
    }

    /// The global part of a forward pass of shape `self.shape` from the
    /// global input ids `self.ids_g`, up to the normalised states `self.h`.
    fn global_forward(&mut self, be: &B, count_experts: bool) {
        let (b, s) = self.shape;
        let (p, gd, e) = (self.cfg.patch, self.cfg.global.dim, self.cfg.global_embed);
        let t = b * s;
        let n = t * p;
        let (weights, grads) = (self.weights.clone(), self.grads.clone());
        let lay = self.layout.clone();
        let pr = Params { layout: &lay, weights: &weights, grads: &grads };

        let sec = Profiler::section(be, "model.io.fwd");
        be.embedding(&self.ids_g, &pr.w(lay.global_embed), &self.u, n, e, false);
        let (nv, na) = self.media_counts;
        if nv + na > 0 {
            let (vv, va) = self.media_values();
            let (kv, ka) = (Media::Visual.payload(), Media::Audio.payload());
            if nv > 0 {
                let out = self.media_proj.slice(0, nv * e);
                be.gemm(&Gemm::new(false, true, nv, e, kv, 1.0, &vv, &pr.w(lay.visual_in), 0.0, &out));
            }
            if na > 0 {
                let out = self.media_proj.slice(nv * e, na * e);
                be.gemm(&Gemm::new(false, true, na, e, ka, 1.0, &va, &pr.w(lay.audio_in), 0.0, &out));
            }
            be.combine(&self.media_proj, &self.media_pos, None, &self.u, n, 1, e);
        }
        be.gemm(&Gemm::new(false, true, t, gd, p * e, 1.0, &self.u, &pr.w(lay.global_in), 0.0, &self.xs[0]));
        drop(sec);
        for (i, blk) in lay.global_blocks.iter().enumerate() {
            let (x, next) = (self.xs[i].clone(), self.xs[i + 1].clone());
            self.global.block_forward(be, &pr, blk, i, b, s, &x, &next);
        }
        if count_experts {
            self.add_expert_counts();
        }
        let xl = self.xs[lay.global_blocks.len()].clone();
        be.rmsnorm(&xl, &pr.w(lay.global_norm), &self.h, &self.rstd_h, t, gd, self.cfg.norm_eps);
    }

    /// Per-token losses (natural log) of the last forward pass.
    pub fn losses(&self, be: &B) -> Vec<f32> {
        let (b, s) = self.shape;
        let n = b * s * self.cfg.patch;
        let mut out = vec![0.0; n];
        be.read_f32(&self.loss.slice(0, n), &mut out);
        out
    }

    /// Logits of token `index` of the last forward pass.
    pub fn logits_at(&self, be: &B, index: usize) -> Vec<f32> {
        let v = vocab().size();
        let mut out = vec![0.0; v];
        be.read_f32(&self.logits.slice(index * v, v), &mut out);
        out
    }

    /// Backward pass of the last forward pass; adds into the gradients. The
    /// loss being differentiated is `sum(weight * loss)`.
    pub fn backward(&mut self, be: &B) {
        assert!(self.is_training(), "backward on a model created for inference");
        assert_eq!(self.output, Output::Tokens, "token backward pass on a model built for embeddings");
        let (b, s) = self.shape;
        let (p, gd, ld) = (self.cfg.patch, self.cfg.global.dim, self.cfg.local.dim);
        let (t, v) = (b * s, vocab().size());
        let embed_rows = Config::embed_rows();
        let (weights, grads) = (self.weights.clone(), self.grads.clone());
        let lay = self.layout.clone();
        let pr = Params { layout: &lay, weights: &weights, grads: &grads };

        // Per chunk of the local pass: head and final local norm, the local
        // blocks, and the local inputs (token embeddings and the projection
        // of the global output).
        for (t0, tc) in self.local_chunks(t) {
            let (r0, nc) = (t0 * p, tc * p);
            let rows = |b: &Buf<B>, w: usize| b.slice(r0 * w, nc * w);
            let sec = Profiler::section(be, "model.head.bwd");
            let (dl, yn) = (rows(&self.dlogits, v), rows(&self.yn, ld));
            let dyn_ = self.dyn_.slice(0, nc * ld);
            be.gemm(&Gemm::new(true, false, v, ld, nc, 1.0, &dl, &yn, 1.0, &pr.g(lay.head)));
            be.gemm(&Gemm::new(false, false, nc, ld, v, 1.0, &dl, &pr.w(lay.head), 0.0, &dyn_));
            let dy = self.dy.slice(0, nc * ld);
            be.zero(&dy);
            let yl = rows(&self.ys[lay.local_blocks.len()], ld);
            let rstd = rows(&self.rstd_y, 1);
            be.rmsnorm_bwd(&dyn_, &yl, &pr.w(lay.local_norm), &rstd, &dy, &pr.g(lay.local_norm), nc, ld);
            drop(sec);
            for (i, blk) in lay.local_blocks.iter().enumerate().rev() {
                let y = rows(&self.ys[i], ld);
                self.local.block_backward(be, &pr, blk, i, 1, nc, &y, &dy);
            }
            let sec = Profiler::section(be, "model.io.bwd");
            be.embedding_bwd(&rows(&self.ids_l, 1), &dy, &pr.g(lay.local_embed), nc, ld, embed_rows);
            let dc = self.dyb.slice(0, nc * ld);
            be.to_bf16(&dy, &dc);
            let h = self.h.slice(t0 * gd, tc * gd);
            be.gemm(&Gemm::new(true, false, p * ld, gd, tc, 1.0, &dc, &h, 1.0, &pr.g(lay.local_in)));
            let dh = self.dh.slice(t0 * gd, tc * gd);
            be.gemm(&Gemm::new(false, false, tc, gd, p * ld, 1.0, &dc, &pr.w(lay.local_in), 0.0, &dh));
            drop(sec);
        }
        self.global_backward(be);
    }

    /// The global part of a backward pass, from the gradient (F32) of the
    /// normalised global states in `self.dh`.
    fn global_backward(&mut self, be: &B) {
        let (b, s) = self.shape;
        let (p, gd, e) = (self.cfg.patch, self.cfg.global.dim, self.cfg.global_embed);
        let (t, n) = (b * s, b * s * p);
        let rows = Config::embed_rows();
        let (weights, grads) = (self.weights.clone(), self.grads.clone());
        let lay = self.layout.clone();
        let pr = Params { layout: &lay, weights: &weights, grads: &grads };
        let sec = Profiler::section(be, "model.io.bwd");
        let dx = self.dx.slice(0, t * gd);
        be.zero(&dx);
        let xl = self.xs[lay.global_blocks.len()].clone();
        be.rmsnorm_bwd(&self.dh, &xl, &pr.w(lay.global_norm), &self.rstd_h, &dx, &pr.g(lay.global_norm), t, gd);
        drop(sec);
        for (i, blk) in lay.global_blocks.iter().enumerate().rev() {
            let x = self.xs[i].clone();
            self.global.block_backward(be, &pr, blk, i, b, s, &x, &dx);
        }
        // global inputs
        let _sec = Profiler::section(be, "model.io.bwd");
        let dxb = self.dxb.slice(0, t * gd);
        be.to_bf16(&dx, &dxb);
        be.gemm(&Gemm::new(true, false, gd, p * e, t, 1.0, &dxb, &self.u, 1.0, &pr.g(lay.global_in)));
        be.gemm(&Gemm::new(false, false, t, p * e, gd, 1.0, &dxb, &pr.w(lay.global_in), 0.0, &self.du));
        let (nv, na) = self.media_counts;
        if nv + na > 0 {
            let du_bf = self.du_bf.slice(0, n * e);
            be.to_bf16(&self.du.slice(0, n * e), &du_bf);
            be.gather(&du_bf, &self.media_rows, &self.media_grad, nv + na, e);
            let (vv, va) = self.media_values();
            let (kv, ka) = (Media::Visual.payload(), Media::Audio.payload());
            if nv > 0 {
                let g = self.media_grad.slice(0, nv * e);
                be.gemm(&Gemm::new(true, false, e, kv, nv, 1.0, &g, &vv, 1.0, &pr.g(lay.visual_in)));
            }
            if na > 0 {
                let g = self.media_grad.slice(nv * e, na * e);
                be.gemm(&Gemm::new(true, false, e, ka, na, 1.0, &g, &va, 1.0, &pr.g(lay.audio_in)));
            }
        }
        be.embedding_bwd(&self.ids_g, &self.du, &pr.g(lay.global_embed), n, e, rows);
    }

    /// Sequence length needed to embed `tokens` tokens: the text's patches
    /// plus the patch whose state has seen them all.
    pub fn embed_len(&self, tokens: usize) -> usize {
        assert!(tokens > 0, "cannot embed an empty sequence");
        (tokens.div_ceil(self.cfg.patch) + 1) * self.cfg.patch
    }

    /// See [`LanguageModel::embed_forward`] and the module documentation.
    pub fn embed_forward(&mut self, be: &B, seqs: &[Vec<u16>], len: usize, pooling: Pooling, count_experts: bool) {
        assert_eq!(self.output, Output::Embedding, "embedding pass on a model built for tokens");
        let p = self.cfg.patch;
        let b = seqs.len();
        assert!(len.is_multiple_of(p), "sequence length {} is not a multiple of the patch {}", len, p);
        let s = len / p;
        assert!(b > 0 && b <= self.max_batch && s <= self.max_patches, "batch larger than the model workspace");
        let pad = Config::pad();
        let v = vocab().size();
        let mut ids = vec![pad; b * len];
        let mut w = vec![0.0f32; b * s];
        self.pool_count.clear();
        for (i, seq) in seqs.iter().enumerate() {
            assert!(self.embed_len(seq.len()) <= len, "sequence of {} tokens does not fit {} tokens", seq.len(), len);
            // Global input position j + P holds token j (patch i sees patch i - 1).
            for (j, &tok) in seq.iter().enumerate() {
                assert!((tok as usize) < v, "token {} outside the vocabulary", tok);
                ids[i * len + p + j] = tok as i32;
            }
            let last = seq.len().div_ceil(p);
            let first = if pooling == Pooling::Last { last } else { 1 };
            w[i * s + first..=i * s + last].fill(1.0);
            self.pool_count.push(last + 1 - first);
        }
        be.write(&self.ids_g.slice(0, b * len), Host::I32(&ids));
        be.write(&self.pool_w.slice(0, b * s), Host::F32(&w));
        if self.is_training() {
            let seq_of: Vec<i32> = (0..b * s).map(|r| (r / s) as i32).collect();
            be.write(&self.pool_wf.slice(0, b * s), Host::F32(&w));
            be.write(&self.pool_seq.slice(0, b * s), Host::I32(&seq_of));
        }
        self.shape = (b, s);
        self.media_counts = (0, 0);
        self.global_forward(be, count_experts);
        // emb[i] = sum_j w[i, j] h[i * s + j]: a batch of [1 x s] x [s x d] products.
        let gd = self.cfg.global.dim;
        let g = Gemm::new(false, false, 1, gd, s, 1.0, &self.pool_w, &self.h, 0.0, &self.emb);
        be.gemm(&g.strided(b, (s, s), (gd, s * gd), (gd, gd)));
    }

    /// See [`LanguageModel::embeddings`].
    pub fn embeddings(&self, be: &B) -> Vec<f32> {
        let gd = self.cfg.global.dim;
        let mut out = vec![0.0f32; self.pool_count.len() * gd];
        be.read_f32(&self.emb.slice(0, out.len()), &mut out);
        // The product summed the pooled states; divide by their count.
        for (row, &c) in out.chunks_mut(gd).zip(&self.pool_count) {
            row.iter_mut().for_each(|x| *x /= c as f32);
        }
        out
    }

    /// See [`LanguageModel::embed_backward`].
    pub fn embed_backward(&mut self, be: &B, grad: &[f32]) {
        assert!(self.is_training(), "backward on a model created for inference");
        assert_eq!(self.output, Output::Embedding, "embedding pass on a model built for tokens");
        let (b, s) = self.shape;
        let gd = self.cfg.global.dim;
        assert_eq!(grad.len(), b * gd, "embedding gradient of the wrong size");
        let mut g = grad.to_vec();
        for (row, &c) in g.chunks_mut(gd).zip(&self.pool_count) {
            row.iter_mut().for_each(|x| *x /= c as f32);
        }
        be.write(&self.demb.slice(0, b * gd), Host::F32(&g));
        // dh[r] = w[r] * demb[sequence of r]
        let dh = self.dh.slice(0, b * s * gd);
        be.zero(&dh);
        be.combine(&self.demb, &self.pool_seq, Some(&self.pool_wf), &dh, b * s, 1, gd);
        self.global_backward(be);
    }

    fn add_expert_counts(&mut self) {
        for (slot, counts) in self.global.moe.iter().zip(&mut self.expert_counts) {
            for (c, r) in counts.iter_mut().zip(&slot.routing.counts) {
                *c += *r as u64;
            }
        }
    }
}

impl<B: Backend> Model<B> {
    /// Auxiliary-loss-free load balancing: move each expert's selection bias
    /// towards equal load by `bias_rate`.
    fn update_router_biases(&mut self, be: &B) {
        let Some(m) = &self.cfg.global.moe else { return };
        let rate = m.bias_rate;
        let mut biases = self.router_biases(be);
        for (b, counts) in biases.iter_mut().zip(&self.expert_counts) {
            let mean = counts.iter().sum::<u64>() as f64 / counts.len() as f64;
            for (bi, &c) in b.iter_mut().zip(counts) {
                if (c as f64) < mean {
                    *bi += rate;
                } else if (c as f64) > mean {
                    *bi -= rate;
                }
            }
        }
        self.set_router_biases(be, &biases);
    }
}

impl<B: Backend> LanguageModel<B> for Model<B> {
    fn config(&self) -> &ModelConfig {
        &self.model_config
    }

    fn layout(&self) -> &ParamLayout {
        &self.layout.arena
    }

    fn weights(&self) -> &Buf<B> {
        &self.weights
    }

    fn grads(&self) -> &Buf<B> {
        &self.grads
    }

    fn output(&self) -> Output {
        self.output
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn max_len(&self) -> usize {
        self.max_patches * self.cfg.patch
    }

    fn set_weights(&self, be: &B, values: &[f32]) {
        Model::set_weights(self, be, values)
    }

    fn set_weights_bf16(&self, be: &B, bits: &[u16]) {
        Model::set_weights_bf16(self, be, bits)
    }

    fn zero_grads(&self, be: &B) {
        Model::zero_grads(self, be)
    }

    fn forward(&mut self, be: &B, batch: &Batch, train: bool) {
        Model::forward(self, be, batch, train)
    }

    fn losses(&self, be: &B) -> Vec<f32> {
        Model::losses(self, be)
    }

    fn logits_at(&self, be: &B, index: usize) -> Vec<f32> {
        Model::logits_at(self, be, index)
    }

    fn backward(&mut self, be: &B) {
        self.decode = None;
        Model::backward(self, be)
    }

    fn next_logits(&mut self, be: &B, tokens: &[u16], media: &[MediaItem]) -> Vec<f32> {
        Model::next_logits(self, be, tokens, media)
    }

    fn reset_decode(&mut self) {
        Model::reset_decode(self)
    }

    fn begin_step(&mut self, micro_batches: usize) {
        self.reset_expert_counts();
        // The balance loss is a mean over the micro-batches of a step.
        self.set_aux_scale(1.0 / micro_batches as f32);
    }

    fn step_stats(&self) -> Vec<f64> {
        self.expert_counts.iter().flatten().map(|&c| c as f64).collect()
    }

    fn end_step(&mut self, be: &B, stats: &[f64]) {
        let n: usize = self.expert_counts.iter().map(|c| c.len()).sum();
        assert_eq!(stats.len(), n, "step statistics of the wrong size");
        // The counts of the whole step (all replicas); they are exact integers.
        let mut it = stats.iter();
        for c in self.expert_counts.iter_mut().flatten() {
            *c = *it.next().unwrap() as u64;
        }
        self.update_router_biases(be);
    }

    fn state(&self, be: &B) -> Vec<(String, Vec<f32>)> {
        self.router_biases(be).into_iter().enumerate().map(|(i, b)| (self.layout.bias_name(i), b)).collect()
    }

    fn set_state(&mut self, be: &B, state: &[(String, Vec<f32>)]) -> Result<(), String> {
        let experts = self.cfg.global.moe.as_ref().map_or(0, |m| m.experts);
        let mut biases = Vec::with_capacity(self.layout.moe_layers);
        for i in 0..self.layout.moe_layers {
            let name = self.layout.bias_name(i);
            let (_, b) =
                state.iter().find(|(n, _)| *n == name).ok_or_else(|| format!("missing state tensor {}", name))?;
            if b.len() != experts {
                return Err(format!("state tensor {} has {} values, expected {}", name, b.len(), experts));
            }
            biases.push(b.clone());
        }
        if state.len() != biases.len() {
            return Err(format!("unexpected state tensors: {} given, {} expected", state.len(), biases.len()));
        }
        self.set_router_biases(be, &biases);
        Ok(())
    }

    fn report(&self) -> (String, serde_json::Map<String, serde_json::Value>) {
        let mut fields = serde_json::Map::new();
        if self.expert_counts.is_empty() {
            return (String::new(), fields);
        }
        // Largest share of the assignments taken by one expert, worst layer
        // (1 / experts when perfectly balanced).
        let max_share = self
            .expert_counts
            .iter()
            .map(|c| *c.iter().max().unwrap() as f64 / c.iter().sum::<u64>().max(1) as f64)
            .fold(0.0f64, f64::max);
        fields.insert("expert_counts".into(), serde_json::json!(self.expert_counts));
        fields.insert("max_expert_share".into(), serde_json::json!(max_share));
        (format!("max expert share {:.3}", max_share), fields)
    }

    fn embedding_dim(&self) -> usize {
        self.cfg.global.dim
    }

    fn embed_len(&self, tokens: usize) -> usize {
        Model::embed_len(self, tokens)
    }

    fn embed_forward(&mut self, be: &B, seqs: &[Vec<u16>], len: usize, pooling: Pooling, train: bool) {
        Model::embed_forward(self, be, seqs, len, pooling, train)
    }

    fn embeddings(&self, be: &B) -> Vec<f32> {
        Model::embeddings(self, be)
    }

    fn embed_backward(&mut self, be: &B, grad: &[f32]) {
        Model::embed_backward(self, be, grad)
    }

    fn embed_unused(&self) -> Vec<(usize, usize)> {
        vec![self.layout.local_range()]
    }
}
