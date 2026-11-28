//! MArch 1 model configuration and presets.

use serde::{Deserialize, Serialize};

use super::tokens::{Media, vocab};
use crate::arch::{BenchShapes, Passes};

/// Mixture-of-experts feed-forward settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoeConfig {
    /// Number of routed experts.
    pub experts: usize,
    /// Experts selected per token.
    pub top_k: usize,
    /// Hidden size of the always-active shared expert (0: none).
    pub shared_hidden: usize,
    /// The first `first_dense` layers use a dense feed-forward of hidden size
    /// `hidden * top_k + shared_hidden` instead (same active size).
    pub first_dense: usize,
    /// Step size of the load-balancing bias update
    pub bias_rate: f32,
    /// Weight `alpha` of the load-balancing loss
    /// `alpha * E * sum_i f_i * P_i` (0: off).
    #[serde(default)]
    pub aux_loss: f32,
    /// Rows of each expert's work are padded to a multiple of this, which
    /// bounds the number of distinct matrix shapes (and plan-cache entries).
    #[serde(default = "MoeConfig::default_row_align")]
    pub row_align: usize,
}

impl MoeConfig {
    fn default_row_align() -> usize {
        64
    }
}

/// One transformer stack (the global or the local model).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackConfig {
    /// Model width.
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    /// Hidden size of the dense feed-forward, or of each routed expert.
    pub hidden: usize,
    #[serde(default)]
    pub moe: Option<MoeConfig>,
}

impl StackConfig {
    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }

    /// Whether layer `l` uses the mixture of experts.
    pub fn is_moe(&self, l: usize) -> bool {
        self.moe.as_ref().is_some_and(|m| l >= m.first_dense)
    }

    /// Hidden size of the dense feed-forward of layer `l` (when not MoE).
    pub fn dense_hidden(&self, l: usize) -> usize {
        match &self.moe {
            Some(m) if l < m.first_dense => self.hidden * m.top_k + m.shared_hidden,
            _ => self.hidden,
        }
    }
}

/// An MArch 1 model.
///
/// Bytes are grouped into fixed patches of `patch` tokens. The global stack
/// runs once per patch, the local stack once per token inside a patch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub name: String,
    /// Tokens per patch.
    pub patch: usize,
    /// Embedding width of each token in the global input; the global input of
    /// a patch is the concatenation of `patch` such embeddings.
    pub global_embed: usize,
    /// Trained context length in patches.
    pub context: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub init_std: f32,
    pub global: StackConfig,
    pub local: StackConfig,
}

impl Config {
    /// Rows of the input embeddings: every token plus the internal padding
    /// row ([`Self::pad`]).
    pub fn embed_rows() -> usize {
        vocab().size() + 1
    }

    /// Internal input id meaning "no token" (before the first patch, and
    /// before the first token of each patch in the local stack). It is never
    /// predicted and is not a token.
    pub fn pad() -> i32 {
        vocab().size() as i32
    }

    /// Names of the built-in presets.
    pub const PRESETS: &'static [&'static str] =
        &["tiny", "michi-1-base", "michi-1-small", "michi-1-medium", "michi-1-large"];

    pub fn preset(name: &str) -> Option<Config> {
        let moe = |experts: usize, first_dense: usize, shared: usize| {
            Some(MoeConfig {
                experts,
                top_k: 2,
                shared_hidden: shared,
                first_dense,
                bias_rate: 1e-3,
                aux_loss: 1e-2,
                row_align: MoeConfig::default_row_align(),
            })
        };
        let stack = |dim: usize, layers: usize, heads: usize, hidden: usize, moe: Option<MoeConfig>| StackConfig {
            dim,
            layers,
            heads,
            hidden,
            moe,
        };
        let model = |name: &str, global_embed: usize, global: StackConfig, local: StackConfig| Config {
            name: name.to_string(),
            patch: 6,
            global_embed,
            context: 2048,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            init_std: 0.02,
            global,
            local,
        };
        Some(match name {
            // For tests and smoke runs.
            "tiny" => Config {
                patch: 3,
                context: 8,
                ..model("tiny", 8, stack(32, 3, 2, 16, moe(4, 1, 16)), stack(16, 1, 2, 32, None))
            },
            // The Michi 1 presets form a growth chain (see `grow`): every
            // size is at least the previous one, and the head dimension is
            // 128 everywhere.
            // Michi 1 Base (~259M total, ~121M active)
            "michi-1-base" => {
                model("michi-1-base", 192, stack(768, 14, 6, 768, moe(8, 1, 768)), stack(512, 3, 4, 1536, None))
            }
            // Michi 1 Small (~512M total, ~140M active)
            "michi-1-small" => {
                model("michi-1-small", 192, stack(768, 16, 6, 768, moe(16, 1, 768)), stack(512, 4, 4, 1536, None))
            }
            // Michi 1 Medium (~1016M total, ~384M active)
            "michi-1-medium" => {
                model("michi-1-medium", 256, stack(1152, 18, 9, 768, moe(16, 1, 2560)), stack(640, 5, 5, 1920, None))
            }
            // Michi 1 Large (~2033M total, ~512M active), with a context of
            // 4096 patches (24576 bytes) for long tasks; it trains at 2048
            // patches and is extended in its anneal run.
            "michi-1-large" => Config {
                context: 4096,
                ..model("michi-1-large", 256, stack(1280, 18, 10, 896, moe(28, 1, 3328)), stack(640, 6, 5, 1920, None))
            },
            _ => return None,
        })
    }

    /// The configuration with the settings that only affect training
    /// (load balancing) or speed (`row_align`) reset, so that two runs of
    /// the same model compare equal.
    pub fn structure(&self) -> Config {
        let mut c = self.clone();
        for s in [&mut c.global, &mut c.local] {
            if let Some(m) = &mut s.moe {
                m.bias_rate = 0.0;
                m.aux_loss = 0.0;
                m.row_align = 0;
            }
        }
        c
    }

    /// Parts whose activations training can store ([`crate::arch::Passes`]).
    pub const STACKS: &'static [&'static str] = &["global", "local"];

    /// Limits of the kernels (`Backend::local_attn`, `Backend::attention`).
    pub const MAX_PATCH: usize = 16;
    pub const MAX_LOCAL_HEAD_DIM: usize = 128;
    pub const GLOBAL_HEAD_DIMS: [usize; 4] = [16, 32, 64, 128];

    /// Check the constraints of the implementation.
    pub fn validate(&self) -> Result<(), String> {
        let err = |m: &str| Err(format!("model {}: {}", self.name, m));
        if self.patch == 0 || self.patch > Self::MAX_PATCH {
            return err(&format!("patch must be in 1..={}", Self::MAX_PATCH));
        }
        for (name, s) in [("global", &self.global), ("local", &self.local)] {
            if s.heads == 0 || s.dim % s.heads != 0 {
                return err(&format!("{}.dim must be a multiple of {}.heads", name, name));
            }
            if s.head_dim() % 2 != 0 {
                return err(&format!("{} head dimension must be even (rotary embedding)", name));
            }
            if s.layers == 0 || s.hidden == 0 {
                return err(&format!("{} needs at least one layer and a hidden size", name));
            }
            if let Some(m) = &s.moe {
                if m.experts == 0 || m.experts > 256 || m.top_k == 0 || m.top_k > m.experts {
                    return err(&format!("{}.moe needs 1 <= top_k <= experts <= 256", name));
                }
                if m.first_dense > s.layers {
                    return err(&format!("{}.moe.first_dense exceeds the layer count", name));
                }
                if m.row_align == 0 {
                    return err(&format!("{}.moe.row_align must be positive", name));
                }
            }
        }
        if !Self::GLOBAL_HEAD_DIMS.contains(&self.global.head_dim()) {
            return err(&format!(
                "global head dimension must be one of {:?} (attention kernels)",
                Self::GLOBAL_HEAD_DIMS
            ));
        }
        if self.local.head_dim() > Self::MAX_LOCAL_HEAD_DIM {
            return err(&format!("local head dimension must be at most {}", Self::MAX_LOCAL_HEAD_DIM));
        }
        if self.local.moe.is_some() {
            return err("the local stack must be dense");
        }
        if self.context == 0 {
            return err("context must be positive");
        }
        Ok(())
    }

    /// Total and active (per token) parameter counts.
    pub fn parameter_counts(&self) -> (usize, usize) {
        let v = vocab().size();
        let (p, e) = (self.patch, self.global_embed);
        let (g, l) = (&self.global, &self.local);
        let media = e * (Media::Visual.payload() + Media::Audio.payload());
        let mut total = Self::embed_rows() * e + g.dim * p * e + g.dim + media;
        let mut active = total;
        for i in 0..g.layers {
            let base = 2 * g.dim + 4 * g.dim * g.dim;
            match &g.moe {
                Some(m) if g.is_moe(i) => {
                    let shared = 3 * g.dim * m.shared_hidden;
                    total += base + m.experts * g.dim + m.experts * 3 * g.dim * g.hidden + shared;
                    active += base + m.experts * g.dim + m.top_k * 3 * g.dim * g.hidden + shared;
                }
                _ => {
                    total += base + 3 * g.dim * g.dense_hidden(i);
                    active += base + 3 * g.dim * g.dense_hidden(i);
                }
            }
        }
        let local = p * l.dim * g.dim
            + Self::embed_rows() * l.dim
            + l.layers * (2 * l.dim + 4 * l.dim * l.dim + 3 * l.dim * l.hidden)
            + l.dim
            + v * l.dim;
        (total + local, active + local)
    }

    /// Forward FLOPs per token of the matrix products (without attention
    /// scores), counting the global stack once per patch. The projection of
    /// media payloads (only for media tokens) is not counted.
    pub fn forward_flops_per_token(&self) -> f64 {
        let (p, g, l) = (self.patch, &self.global, &self.local);
        // Multiply-adds once per patch: global input projection, global layers,
        // and the projection from the global output to the local stack.
        let mut per_patch = g.dim * p * self.global_embed + p * l.dim * g.dim;
        for i in 0..g.layers {
            per_patch += 4 * g.dim * g.dim;
            per_patch += match &g.moe {
                Some(m) if g.is_moe(i) => {
                    m.experts * g.dim + m.top_k * 3 * g.dim * g.hidden + 3 * g.dim * m.shared_hidden
                }
                _ => 3 * g.dim * g.dense_hidden(i),
            };
        }
        // Once per token: local layers and the output head.
        let per_token = l.layers * (4 * l.dim * l.dim + 3 * l.dim * l.hidden) + vocab().size() * l.dim;
        2.0 * (per_patch as f64 / p as f64 + per_token as f64)
    }

    /// Forward FLOPs per token of the attention score and value products, at
    /// `seq_patches` patches per sequence (computed as full square products).
    pub fn attention_flops_per_token(&self, seq_patches: usize) -> f64 {
        let (p, g, l) = (self.patch, &self.global, &self.local);
        let global = 2.0 * 2.0 * (seq_patches * g.dim * g.layers) as f64 / p as f64;
        let local = 2.0 * 2.0 * (p * l.dim * l.layers) as f64;
        global + local
    }

    /// Forward FLOPs per token at `seq_patches` patches per sequence, split
    /// into `(global blocks, local blocks, the rest)`; the rest is the input
    /// projections and the head, which are never recomputed. The sum is
    /// [`Self::forward_flops_per_token`] plus
    /// [`Self::attention_flops_per_token`].
    pub fn forward_flops_parts(&self, seq_patches: usize) -> (f64, f64, f64) {
        let (p, g, l) = (self.patch, &self.global, &self.local);
        let rest = 2.0
            * ((g.dim * p * self.global_embed + p * l.dim * g.dim) as f64 / p as f64 + (vocab().size() * l.dim) as f64);
        let local = 2.0 * (l.layers * (4 * l.dim * l.dim + 3 * l.dim * l.hidden)) as f64
            + 2.0 * 2.0 * (p * l.dim * l.layers) as f64;
        let all = self.forward_flops_per_token() + self.attention_flops_per_token(seq_patches);
        (all - local - rest, local, rest)
    }

    /// Device FLOPs per trained token: forward, backward (2x) and, for the
    /// stacks that do not store their activations (`passes`), the recomputed
    /// forward pass of their blocks.
    pub fn train_flops_per_token(&self, seq_len: usize, passes: &Passes) -> f64 {
        let (global, local, rest) = self.forward_flops_parts(seq_len / self.patch);
        let factor = |stack: &str| if passes.stores(stack) { 3.0 } else { 4.0 };
        factor("global") * global + factor("local") * local + 3.0 * rest
    }

    /// Problem sizes of one micro-batch of `micro_batch` sequences.
    pub fn bench_shapes(&self, micro_batch: usize, seq_len: usize) -> BenchShapes {
        let (g, l) = (&self.global, &self.local);
        let t = micro_batch * seq_len / self.patch;
        let n = micro_batch * seq_len;
        let mut gemm = vec![(t, 3 * g.dim, g.dim), (t, g.dim, g.dim)];
        match &g.moe {
            Some(m) => {
                let per_expert = t * m.top_k / m.experts;
                gemm.push((per_expert, 2 * g.hidden, g.dim));
                gemm.push((per_expert, g.dim, g.hidden));
                if m.shared_hidden > 0 {
                    gemm.push((t, 2 * m.shared_hidden, g.dim));
                }
            }
            None => gemm.push((t, 2 * g.hidden, g.dim)),
        }
        gemm.push((n, 3 * l.dim, l.dim));
        gemm.push((n, 2 * l.hidden, l.dim));
        gemm.push((n, vocab().size(), l.dim));
        BenchShapes { gemm, attention: vec![(micro_batch * g.heads, seq_len / self.patch, g.head_dim())] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_valid_and_sized() {
        for name in Config::PRESETS {
            Config::preset(name).unwrap().validate().unwrap();
        }
        let expect = [
            ("michi-1-base", 259.3e6),
            ("michi-1-small", 511.8e6),
            ("michi-1-medium", 1015.7e6),
            ("michi-1-large", 2032.6e6),
        ];
        for (name, total) in expect {
            let (t, a) = Config::preset(name).unwrap().parameter_counts();
            assert!((t as f64 - total).abs() / total < 1e-3, "{}: {} params", name, t);
            assert!(a <= t);
        }
    }
}
