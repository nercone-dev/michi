//! The tensors of an MArch 1 model and their roles.

use super::config::{Config, StackConfig};
use super::tokens::{Media, vocab};
use crate::arch::params::{Matrices, ParamBuilder, ParamEntry, ParamId, ParamKind, ParamLayout};

/// Feed-forward parameters of one block.
#[derive(Clone, Debug)]
pub enum FfnParams {
    /// `w13`: `[2h, d]` (gate rows then up rows), `w2`: `[d, h]`.
    Dense { w13: ParamId, w2: ParamId, hidden: usize },
    /// `router`: `[E, d]`, `w13`: `[E, 2h, d]`, `w2`: `[E, d, h]`.
    Moe { router: ParamId, w13: ParamId, w2: ParamId, shared: Option<Box<FfnParams>>, moe_index: usize },
}

/// Parameters of one transformer block.
#[derive(Clone, Debug)]
pub struct BlockParams {
    pub attn_norm: ParamId,
    /// `[3d, d]`: q rows, k rows, v rows.
    pub qkv: ParamId,
    /// `[d, d]`
    pub out: ParamId,
    pub ffn_norm: ParamId,
    pub ffn: FfnParams,
}

/// All parameters of an MArch 1 model: the arena and the role of each tensor.
#[derive(Clone, Debug)]
pub struct Layout {
    pub arena: ParamLayout,
    /// `[EMBED_ROWS, global_embed]`
    pub global_embed: ParamId,
    /// `[global.dim, patch * global_embed]`
    pub global_in: ParamId,
    /// `[global_embed, Media::Visual.payload()]`: payload of a visual token
    /// into its global input embedding.
    pub visual_in: ParamId,
    /// `[global_embed, Media::Audio.payload()]`
    pub audio_in: ParamId,
    pub global_blocks: Vec<BlockParams>,
    pub global_norm: ParamId,
    /// `[patch * local.dim, global.dim]`
    pub local_in: ParamId,
    /// `[EMBED_ROWS, local.dim]`
    pub local_embed: ParamId,
    pub local_blocks: Vec<BlockParams>,
    pub local_norm: ParamId,
    /// `[VOCAB, local.dim]`
    pub head: ParamId,
    /// Number of MoE layers (each has a router bias of `experts` values).
    pub moe_layers: usize,
}

/// Tensors start at multiples of this many elements (128-byte rows for BF16).
const ALIGN: usize = 64;

struct Builder {
    b: ParamBuilder,
}

impl Builder {
    fn add(&mut self, name: String, shape: Vec<usize>, kind: ParamKind) -> ParamId {
        self.b.add(name, shape, kind)
    }

    fn ffn_dense(&mut self, prefix: &str, d: usize, h: usize, std: f32, out_std: f32) -> FfnParams {
        let w13 = self.add(format!("{}.w13", prefix), vec![2 * h, d], ParamKind::Matrix { std });
        let w2 = self.add(format!("{}.w2", prefix), vec![d, h], ParamKind::Matrix { std: out_std });
        FfnParams::Dense { w13, w2, hidden: h }
    }

    fn stack(&mut self, prefix: &str, s: &StackConfig, std: f32, moe_count: &mut usize) -> Vec<BlockParams> {
        let d = s.dim;
        let out_std = std / (2.0 * s.layers as f32).sqrt();
        (0..s.layers)
            .map(|l| {
                let p = format!("{}.layers.{}", prefix, l);
                let attn_norm = self.add(format!("{}.attn_norm", p), vec![d], ParamKind::Norm);
                let qkv = self.add(format!("{}.attn.qkv", p), vec![3 * d, d], ParamKind::Matrix { std });
                let out = self.add(format!("{}.attn.out", p), vec![d, d], ParamKind::Matrix { std: out_std });
                let ffn_norm = self.add(format!("{}.ffn_norm", p), vec![d], ParamKind::Norm);
                let ffn = match &s.moe {
                    Some(m) if s.is_moe(l) => {
                        let router =
                            self.add(format!("{}.moe.router", p), vec![m.experts, d], ParamKind::Matrix { std });
                        let w13 = self.add(
                            format!("{}.moe.experts.w13", p),
                            vec![m.experts, 2 * s.hidden, d],
                            ParamKind::Matrix { std },
                        );
                        let w2 = self.add(
                            format!("{}.moe.experts.w2", p),
                            vec![m.experts, d, s.hidden],
                            ParamKind::Matrix { std: out_std },
                        );
                        let shared = (m.shared_hidden > 0).then(|| {
                            Box::new(self.ffn_dense(&format!("{}.moe.shared", p), d, m.shared_hidden, std, out_std))
                        });
                        let moe_index = *moe_count;
                        *moe_count += 1;
                        FfnParams::Moe { router, w13, w2, shared, moe_index }
                    }
                    _ => self.ffn_dense(&format!("{}.ffn", p), d, s.dense_hidden(l), std, out_std),
                };
                BlockParams { attn_norm, qkv, out, ffn_norm, ffn }
            })
            .collect()
    }
}

impl Layout {
    pub fn new(cfg: &Config) -> Layout {
        let mut b = Builder { b: ParamBuilder::new(ALIGN) };
        let std = cfg.init_std;
        let rows = Config::embed_rows();
        let (g, l, p) = (&cfg.global, &cfg.local, cfg.patch);
        let mut moe_layers = 0;
        let global_embed = b.add("global.embed".into(), vec![rows, cfg.global_embed], ParamKind::Embedding { std });
        let global_in = b.add("global.in_proj".into(), vec![g.dim, p * cfg.global_embed], ParamKind::Matrix { std });
        let media = |b: &mut Builder, name: &str, m: Media| {
            b.add(name.into(), vec![cfg.global_embed, m.payload()], ParamKind::Matrix { std })
        };
        let visual_in = media(&mut b, "global.media.visual", Media::Visual);
        let audio_in = media(&mut b, "global.media.audio", Media::Audio);
        let global_blocks = b.stack("global", g, std, &mut moe_layers);
        let global_norm = b.add("global.norm".into(), vec![g.dim], ParamKind::Norm);
        let local_in = b.add("local.in_proj".into(), vec![p * l.dim, g.dim], ParamKind::Matrix { std });
        let local_embed = b.add("local.embed".into(), vec![rows, l.dim], ParamKind::Embedding { std });
        let local_blocks = b.stack("local", l, std, &mut moe_layers);
        let local_norm = b.add("local.norm".into(), vec![l.dim], ParamKind::Norm);
        let head = b.add("local.head".into(), vec![vocab().size(), l.dim], ParamKind::Matrix { std });
        Layout {
            arena: b.b.finish(),
            global_embed,
            global_in,
            visual_in,
            audio_in,
            global_blocks,
            global_norm,
            local_in,
            local_embed,
            local_blocks,
            local_norm,
            head,
            moe_layers,
        }
    }

    pub fn entry(&self, id: ParamId) -> &ParamEntry {
        self.arena.entry(id)
    }

    /// The arena range `(start, end)` of the local stack and the head (every
    /// tensor from `local.in_proj` on), which sequence embeddings do not use.
    pub fn local_range(&self) -> (usize, usize) {
        (self.entry(self.local_in).offset, self.arena.total)
    }

    /// The weight matrices of the transformer blocks, each on its own: the
    /// query, key, value and output matrices of attention, the gate, up and
    /// down matrices of every feed-forward network and expert, and the
    /// routers. Embeddings, input and output projections, media projections
    /// and norms are not among them.
    pub fn hidden_matrices(&self) -> Vec<Matrices> {
        let mut out = Vec::new();
        let m = |id: ParamId, parts: usize| Matrices::of(self.entry(id), parts);
        fn ffn(out: &mut Vec<Matrices>, f: &FfnParams, m: &dyn Fn(ParamId, usize) -> Matrices) {
            match f {
                FfnParams::Dense { w13, w2, .. } => {
                    out.push(m(*w13, 2));
                    out.push(m(*w2, 1));
                }
                FfnParams::Moe { router, w13, w2, shared, .. } => {
                    out.push(m(*router, 1));
                    out.push(m(*w13, 2));
                    out.push(m(*w2, 1));
                    if let Some(s) = shared {
                        ffn(out, s, m);
                    }
                }
            }
        }
        for b in self.global_blocks.iter().chain(&self.local_blocks) {
            out.push(m(b.qkv, 3));
            out.push(m(b.out, 1));
            ffn(&mut out, &b.ffn, &m);
        }
        out
    }

    /// Name of the router-bias tensor of MoE layer `moe_index` in
    /// checkpoints.
    pub fn bias_name(&self, moe_index: usize) -> String {
        for (l, b) in self.global_blocks.iter().enumerate() {
            if let FfnParams::Moe { moe_index: i, .. } = b.ffn
                && i == moe_index
            {
                return format!("global.layers.{}.moe.bias", l);
            }
        }
        unreachable!("no MoE layer {}", moe_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_config_counts() {
        for name in Config::PRESETS {
            let cfg = Config::preset(name).unwrap();
            let layout = Layout::new(&cfg);
            assert_eq!(layout.arena.count(), cfg.parameter_counts().0, "{}", name);
            for w in layout.arena.entries.windows(2) {
                assert!(w[0].offset + w[0].numel() <= w[1].offset);
                assert_eq!(w[1].offset % ALIGN, 0);
            }
            // The hidden matrices are exactly the matrices of the blocks,
            // each tensor covered whole.
            let hidden = layout.hidden_matrices();
            for e in &layout.arena.entries {
                let covered: usize = hidden.iter().filter(|h| h.offset == e.offset).map(|h| h.batch * h.size()).sum();
                let in_block = e.name.contains(".layers.") && e.shape.len() >= 2;
                assert_eq!(covered, if in_block { e.numel() } else { 0 }, "{} {:?}", e.name, e.shape);
            }
            // The local range holds exactly the local stack and the head.
            let (start, _) = layout.local_range();
            for e in &layout.arena.entries {
                assert_eq!(e.offset >= start, e.name.starts_with("local."), "{}", e.name);
            }
        }
    }
}
