//! Growing a trained MArch 1 model into a larger configuration.
//!
//! The grown model computes the same function as the original (up to the
//! `eps` of the RMS norms), so training continues from where the smaller
//! model stopped instead of from random weights. The rules:
//!
//! - **Width** (model dimension, heads, feed-forward hidden size, embedding
//!   width). New dimensions of a residual stream start at zero: every weight
//!   that writes into them is zero, and every weight that only reads them is
//!   random (it reads zeros, so it changes nothing until training moves the
//!   new dimensions). RMS norms over a widened stream see the same values
//!   plus zeros, which lowers the RMS by `sqrt(old / new)`; their gains are
//!   multiplied by that factor. New heads and new hidden units have random
//!   input weights and zero output weights.
//! - **Depth.** New layers are copies of an existing layer of the same kind
//!   whose output projections (attention output and feed-forward output) are
//!   zero, so that each new layer starts as the identity. They are spread
//!   evenly between the old layers.
//! - **Experts.** A new expert is a copy of an old expert (sparse upcycling)
//!   with a random router row, and its selection bias starts below every old
//!   expert's, so that it is never selected at first. The load-balancing
//!   bias update raises it while it receives no tokens, so new experts take
//!   part gradually.
//!
//! Exactness needs the same patch, head dimension, top-k, number of dense
//! layers, RoPE and norm settings, and sizes that never shrink
//! ([`Growth::new`] checks this).

use super::config::{Config, StackConfig};
use super::params::{BlockParams, FfnParams, Layout};
use crate::arch::params::ParamId;
use crate::util::Rng;

/// Where a layer of the grown stack comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSource {
    /// Layer of the original stack.
    pub layer: usize,
    /// A new layer: a copy of `layer` that starts as the identity.
    pub copy: bool,
}

/// How an element of a grown tensor is set when it has no counterpart in
/// the original.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fill {
    Zero,
    Random,
}

/// Mapping of one tensor axis: the original index of every grown index, and
/// how new indices are filled.
struct Axis {
    map: Vec<Option<usize>>,
    fill: Fill,
}

impl Axis {
    /// Old index `i` stays at `i`; indices `old..new` are new.
    fn prefix(old: usize, new: usize, fill: Fill) -> Axis {
        Axis { map: (0..new).map(|i| (i < old).then_some(i)).collect(), fill }
    }

    /// `blocks` consecutive blocks, each grown from `old` to `new`.
    fn blocks(blocks: usize, old: usize, new: usize, fill: Fill) -> Axis {
        let map = (0..blocks * new).map(|i| (i % new < old).then_some((i / new) * old + i % new)).collect();
        Axis { map, fill }
    }
}

/// A growth from one configuration to a larger one.
pub struct Growth {
    pub from: Config,
    pub to: Config,
    src: Layout,
    dst: Layout,
    pub global_layers: Vec<LayerSource>,
    pub local_layers: Vec<LayerSource>,
}

impl Growth {
    /// Selection bias of a new expert, below the lowest old bias of its
    /// layer: selection compares `sigmoid(logit) + bias`, and the sigmoid is
    /// in `(0, 1)`.
    pub const NEW_EXPERT_BIAS_GAP: f32 = 2.0;

    /// Check that `to` can grow from `from` and plan the layers.
    pub fn new(from: &Config, to: &Config) -> Result<Growth, String> {
        from.validate()?;
        to.validate()?;
        let err = |m: String| Err(format!("cannot grow {} into {}: {}", from.name, to.name, m));
        if from.patch != to.patch {
            return err(format!("the patch differs ({} vs {})", from.patch, to.patch));
        }
        if from.rope_theta != to.rope_theta || from.norm_eps != to.norm_eps {
            return err("rope_theta and norm_eps must stay the same".into());
        }
        if to.context < from.context {
            return err("the context must not shrink".into());
        }
        if to.global_embed < from.global_embed {
            return err("global_embed must not shrink".into());
        }
        for (name, a, b) in [("global", &from.global, &to.global), ("local", &from.local, &to.local)] {
            if let Err(m) = Self::check_stack(a, b) {
                return err(format!("{}: {}", name, m));
            }
        }
        let global_layers = match Self::layer_map(&from.global, &to.global) {
            Ok(m) => m,
            Err(m) => return err(format!("global: {}", m)),
        };
        let local_layers = match Self::layer_map(&from.local, &to.local) {
            Ok(m) => m,
            Err(m) => return err(format!("local: {}", m)),
        };
        Ok(Growth {
            from: from.clone(),
            to: to.clone(),
            src: Layout::new(from),
            dst: Layout::new(to),
            global_layers,
            local_layers,
        })
    }

    fn check_stack(a: &StackConfig, b: &StackConfig) -> Result<(), String> {
        if a.head_dim() != b.head_dim() {
            return Err(format!("the head dimension differs ({} vs {})", a.head_dim(), b.head_dim()));
        }
        if b.dim < a.dim || b.layers < a.layers || b.hidden < a.hidden {
            return Err("dim, layers and hidden must not shrink".into());
        }
        match (&a.moe, &b.moe) {
            (None, None) => Ok(()),
            (Some(x), Some(y)) => {
                if x.top_k != y.top_k || x.first_dense != y.first_dense {
                    return Err("moe.top_k and moe.first_dense must stay the same".into());
                }
                if y.experts < x.experts || y.shared_hidden < x.shared_hidden {
                    return Err("moe.experts and moe.shared_hidden must not shrink".into());
                }
                Ok(())
            }
            _ => Err("both stacks must have a mixture of experts, or neither".into()),
        }
    }

    /// The source of every layer of the grown stack: the old layers in
    /// order, with the new layers spread evenly among them. A new layer
    /// copies the old layer before it, which is of the kind (dense or MoE)
    /// that its position needs.
    pub fn layer_map(a: &StackConfig, b: &StackConfig) -> Result<Vec<LayerSource>, String> {
        let first = a.moe.as_ref().map_or(0, |m| m.first_dense);
        let eligible = a.layers - first;
        let extra = b.layers - a.layers;
        if extra > 0 && eligible == 0 {
            return Err("no layer after the dense layers to copy".into());
        }
        let mut copies = vec![0usize; a.layers];
        for j in 0..extra {
            copies[first + ((2 * j + 1) * eligible) / (2 * extra)] += 1;
        }
        let mut out = Vec::with_capacity(b.layers);
        for (l, &n) in copies.iter().enumerate() {
            out.push(LayerSource { layer: l, copy: false });
            out.extend((0..n).map(|_| LayerSource { layer: l, copy: true }));
        }
        Ok(out)
    }

    /// Weights of the grown model (over its whole arena) from the weights
    /// of the original model. Random elements are drawn from `seed`.
    pub fn weights(&self, src: &[f32], seed: u64) -> Vec<f32> {
        assert_eq!(src.len(), self.src.arena.total, "weights of another model");
        let mut out = vec![0.0f32; self.dst.arena.total];
        let mut w = Writer { growth: self, src, out: &mut out, seed };
        let (f, t) = (&self.from, &self.to);
        let (ge0, ge1) = (f.global_embed, t.global_embed);
        let (gd0, gd1, ld0, ld1) = (f.global.dim, t.global.dim, f.local.dim, t.local.dim);
        let rows = Config::embed_rows();
        let p = f.patch;
        let same = |n: usize| Axis::prefix(n, n, Fill::Zero);
        // Global input: embeddings read by `global.in_proj`, whose columns
        // for new embedding components are zero.
        w.matrix(self.src.global_embed, self.dst.global_embed, &same(rows), &Axis::prefix(ge0, ge1, Fill::Random));
        w.matrix(
            self.src.global_in,
            self.dst.global_in,
            &Axis::prefix(gd0, gd1, Fill::Zero),
            &Axis::blocks(p, ge0, ge1, Fill::Zero),
        );
        // Media payloads write into the embedding components too.
        for (s, d) in [(self.src.visual_in, self.dst.visual_in), (self.src.audio_in, self.dst.audio_in)] {
            let k = self.dst.entry(d).shape[1];
            w.matrix(s, d, &Axis::prefix(ge0, ge1, Fill::Random), &same(k));
        }
        w.stack(&self.src.global_blocks, &self.dst.global_blocks, &f.global, &t.global, &self.global_layers);
        w.norm(self.src.global_norm, self.dst.global_norm, gd0, gd1);
        // Local input: the projection of the global output writes into the
        // local stream (new rows zero) and reads the global output (new
        // columns random); token embeddings write into the local stream.
        w.matrix(
            self.src.local_in,
            self.dst.local_in,
            &Axis::blocks(p, ld0, ld1, Fill::Zero),
            &Axis::prefix(gd0, gd1, Fill::Random),
        );
        w.matrix(self.src.local_embed, self.dst.local_embed, &same(rows), &Axis::prefix(ld0, ld1, Fill::Zero));
        w.stack(&self.src.local_blocks, &self.dst.local_blocks, &f.local, &t.local, &self.local_layers);
        w.norm(self.src.local_norm, self.dst.local_norm, ld0, ld1);
        let v = self.dst.entry(self.dst.head).shape[0];
        w.matrix(self.src.head, self.dst.head, &same(v), &Axis::prefix(ld0, ld1, Fill::Random));
        out
    }

    /// Non-trained state (router biases by name) of the grown model.
    pub fn state(&self, src: &[(String, Vec<f32>)]) -> Result<Vec<(String, Vec<f32>)>, String> {
        let (Some(a), Some(b)) = (&self.from.global.moe, &self.to.global.moe) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for (l, s) in self.global_layers.iter().enumerate() {
            let FfnParams::Moe { moe_index, .. } = self.dst.global_blocks[l].ffn else { continue };
            let FfnParams::Moe { moe_index: src_index, .. } = self.src.global_blocks[s.layer].ffn else {
                unreachable!("layer map pairs MoE layers")
            };
            let name = self.src.bias_name(src_index);
            let (_, old) = src.iter().find(|(n, _)| *n == name).ok_or_else(|| format!("missing state {}", name))?;
            if old.len() != a.experts {
                return Err(format!("state {} has {} values, expected {}", name, old.len(), a.experts));
            }
            let low = old.iter().copied().fold(f32::INFINITY, f32::min) - Self::NEW_EXPERT_BIAS_GAP;
            let mut bias = old.clone();
            bias.resize(b.experts, low);
            out.push((self.dst.bias_name(moe_index), bias));
        }
        Ok(out)
    }
}

/// Writes the grown arena tensor by tensor.
struct Writer<'a> {
    growth: &'a Growth,
    src: &'a [f32],
    out: &'a mut [f32],
    seed: u64,
}

impl Writer<'_> {
    /// The random stream of grown tensor `id` (one per tensor, so that the
    /// values do not depend on the order of the tensors).
    fn rng(&self, id: ParamId, part: u64) -> Rng {
        Rng::new(self.seed ^ (id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ part.wrapping_mul(0xbf58_476d_1ce4_e5b9))
    }

    fn std(&self) -> f32 {
        self.growth.to.init_std
    }

    /// Grow one matrix (or one slice of a 3-D tensor): `src` is
    /// `[rows.old, cols.old]` inside tensor `s` at element `s_off`, the
    /// result `[rows.map.len(), cols.map.len()]` inside `d` at `d_off`.
    #[allow(clippy::too_many_arguments)]
    fn block(&mut self, s: ParamId, s_off: usize, d: ParamId, d_off: usize, rows: &Axis, cols: &Axis, part: u64) {
        let (sl, dl) = (&self.growth.src, &self.growth.dst);
        let s_cols = sl.entry(s).shape.last().copied().unwrap();
        let d_cols = cols.map.len();
        assert_eq!(dl.entry(d).shape.last().copied().unwrap(), d_cols, "{}", dl.entry(d).name);
        let (s_base, d_base) = (sl.entry(s).offset + s_off, dl.entry(d).offset + d_off);
        let std = self.std() as f64;
        let mut rng = self.rng(d, part);
        for (r, sr) in rows.map.iter().enumerate() {
            for (c, sc) in cols.map.iter().enumerate() {
                let zero = (sr.is_none() && rows.fill == Fill::Zero) || (sc.is_none() && cols.fill == Fill::Zero);
                self.out[d_base + r * d_cols + c] = match (sr, sc) {
                    _ if zero => 0.0,
                    (Some(sr), Some(sc)) => {
                        assert!(*sc < s_cols, "column map past the source");
                        self.src[s_base + sr * s_cols + sc]
                    }
                    _ => (rng.normal() * std) as f32,
                };
            }
        }
    }

    fn matrix(&mut self, s: ParamId, d: ParamId, rows: &Axis, cols: &Axis) {
        self.block(s, 0, d, 0, rows, cols, 0);
    }

    /// An RMS norm gain over a stream widened from `old` to `new`.
    fn norm(&mut self, s: ParamId, d: ParamId, old: usize, new: usize) {
        let (sl, dl) = (&self.growth.src, &self.growth.dst);
        let src = &self.src[sl.entry(s).offset..][..old];
        let scale = (old as f64 / new as f64).sqrt();
        let mean = src.iter().map(|&v| v as f64).sum::<f64>() / old as f64;
        let dst = &mut self.out[dl.entry(d).offset..][..new];
        for (i, v) in dst.iter_mut().enumerate() {
            *v = (src.get(i).map_or(mean, |&x| x as f64) * scale) as f32;
        }
    }

    fn zero(&mut self, d: ParamId) {
        let e = self.growth.dst.entry(d);
        self.out[e.offset..e.offset + e.numel()].fill(0.0);
    }

    fn stack(
        &mut self,
        src: &[BlockParams],
        dst: &[BlockParams],
        a: &StackConfig,
        b: &StackConfig,
        map: &[LayerSource],
    ) {
        for (blk, s) in dst.iter().zip(map) {
            self.layer(&src[s.layer], blk, a, b, s.layer, s.copy);
        }
    }

    fn layer(&mut self, s: &BlockParams, d: &BlockParams, a: &StackConfig, b: &StackConfig, l: usize, copy: bool) {
        let (d0, d1) = (a.dim, b.dim);
        let residual_in = || Axis::prefix(d0, d1, Fill::Random);
        self.norm(s.attn_norm, d.attn_norm, d0, d1);
        self.matrix(s.qkv, d.qkv, &Axis::blocks(3, d0, d1, Fill::Random), &residual_in());
        self.matrix(s.out, d.out, &Axis::prefix(d0, d1, Fill::Zero), &Axis::prefix(d0, d1, Fill::Zero));
        self.norm(s.ffn_norm, d.ffn_norm, d0, d1);
        match (&s.ffn, &d.ffn) {
            (FfnParams::Dense { w13: sw13, w2: sw2, hidden: h0 }, FfnParams::Dense { w13, w2, hidden: h1 }) => {
                self.dense(*sw13, *sw2, *w13, *w2, (*h0, *h1), (d0, d1));
            }
            (
                FfnParams::Moe { router: sr, w13: sw13, w2: sw2, shared: ss, .. },
                FfnParams::Moe { router, w13, w2, shared, .. },
            ) => {
                let (ma, mb) = (a.moe.as_ref().unwrap(), b.moe.as_ref().unwrap());
                let (h0, h1) = (a.hidden, b.hidden);
                self.matrix(*sr, *router, &Axis::prefix(ma.experts, mb.experts, Fill::Random), &residual_in());
                for ex in 0..mb.experts {
                    let from = ex % ma.experts;
                    let (s13, d13) = (from * 2 * h0 * d0, ex * 2 * h1 * d1);
                    let (s2, d2) = (from * d0 * h0, ex * d1 * h1);
                    let part = ex as u64 + 1;
                    self.block(*sw13, s13, *w13, d13, &Axis::blocks(2, h0, h1, Fill::Random), &residual_in(), part);
                    let (rows, cols) = (Axis::prefix(d0, d1, Fill::Zero), Axis::prefix(h0, h1, Fill::Zero));
                    self.block(*sw2, s2, *w2, d2, &rows, &cols, part);
                }
                if let (Some(ss), Some(sh)) = (ss, shared)
                    && let (
                        FfnParams::Dense { w13: sw13, w2: sw2, hidden: h0 },
                        FfnParams::Dense { w13, w2, hidden: h1 },
                    ) = (&**ss, &**sh)
                {
                    self.dense(*sw13, *sw2, *w13, *w2, (*h0, *h1), (d0, d1));
                }
                if copy {
                    self.zero(*w2);
                }
            }
            _ => unreachable!("layer map pairs layers of the same kind (layer {})", l),
        }
        if copy {
            self.zero(d.out);
            for w2 in Self::dense_outputs(&d.ffn) {
                self.zero(w2);
            }
        }
    }

    /// The output matrices of the dense feed-forwards of a block (the shared
    /// expert of an MoE block included).
    fn dense_outputs(f: &FfnParams) -> Vec<ParamId> {
        match f {
            FfnParams::Dense { w2, .. } => vec![*w2],
            FfnParams::Moe { shared, .. } => shared.iter().flat_map(|s| Self::dense_outputs(s)).collect(),
        }
    }

    /// A dense SwiGLU (`w13` gate rows then up rows, `w2`) grown from hidden
    /// size `h.0` to `h.1` over a stream widened from `d.0` to `d.1`.
    fn dense(&mut self, sw13: ParamId, sw2: ParamId, w13: ParamId, w2: ParamId, h: (usize, usize), d: (usize, usize)) {
        let rows = Axis::blocks(2, h.0, h.1, Fill::Random);
        self.matrix(sw13, w13, &rows, &Axis::prefix(d.0, d.1, Fill::Random));
        self.matrix(sw2, w2, &Axis::prefix(d.0, d.1, Fill::Zero), &Axis::prefix(h.0, h.1, Fill::Zero));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_form_a_growth_chain() {
        let names = ["michi-1-base", "michi-1-small", "michi-1-medium", "michi-1-large"];
        for w in names.windows(2) {
            let (a, b) = (Config::preset(w[0]).unwrap(), Config::preset(w[1]).unwrap());
            Growth::new(&a, &b).unwrap_or_else(|e| panic!("{}", e));
            assert!(Growth::new(&b, &a).is_err(), "{} must not shrink into {}", w[1], w[0]);
        }
    }

    #[test]
    fn new_layers_are_spread_and_keep_their_kind() {
        let s = |layers: usize, first_dense: Option<usize>| StackConfig {
            dim: 32,
            layers,
            heads: 2,
            hidden: 16,
            moe: first_dense.map(|f| crate::arch::march1::MoeConfig {
                experts: 2,
                top_k: 1,
                shared_hidden: 0,
                first_dense: f,
                bias_rate: 0.0,
                aux_loss: 0.0,
                row_align: 1,
            }),
        };
        let m = Growth::layer_map(&s(14, Some(1)), &s(16, Some(1))).unwrap();
        let copies: Vec<usize> = m.iter().enumerate().filter(|(_, x)| x.copy).map(|(i, _)| i).collect();
        assert_eq!(copies.len(), 2);
        // Old layers keep their order; copies follow their source.
        let old: Vec<usize> = m.iter().filter(|x| !x.copy).map(|x| x.layer).collect();
        assert_eq!(old, (0..14).collect::<Vec<_>>());
        for &i in &copies {
            assert_eq!(m[i].layer, m[i - 1].layer);
            assert!(m[i].layer >= 1, "a copy of the dense layer would sit at an MoE position");
        }
        // Spread: not next to each other.
        assert!(copies[1] - copies[0] > 3, "{:?}", copies);
        // A stack without MoE layers after the dense ones cannot gain layers.
        assert!(Growth::layer_map(&s(2, Some(2)), &s(3, Some(2))).is_err());
        // Dense stacks copy any layer.
        assert_eq!(Growth::layer_map(&s(1, None), &s(3, None)).unwrap().len(), 3);
    }

    #[test]
    fn axis_maps() {
        let a = Axis::blocks(2, 2, 3, Fill::Zero);
        assert_eq!(a.map, vec![Some(0), Some(1), None, Some(2), Some(3), None]);
        let b = Axis::prefix(2, 3, Fill::Random);
        assert_eq!(b.map, vec![Some(0), Some(1), None]);
    }
}
