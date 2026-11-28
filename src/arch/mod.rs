//! Model architectures.
//!
//! An architecture defines everything that is specific to one model family:
//! its token vocabulary, how inputs are encoded into tokens, its model
//! configuration and presets, and the model itself. The rest of the
//! software (backends, data shards, optimizer, checkpoints, training,
//! evaluation, generation) works with any architecture through [`Arch`],
//! [`ModelConfig`], [`Encoder`] and [`LanguageModel`].
//!
//! Adding an architecture (for example MArch 2): create `arch/<name>/`,
//! implement [`Encoder`] and [`LanguageModel`] there, then add a variant to
//! [`Arch`] and to [`ModelConfig`] and fill in their `match` arms. The
//! compiler lists every arm that needs it.

pub mod march1;
pub mod params;
pub mod vocab;

use serde::{Deserialize, Serialize};

use crate::backend::{Backend, Buf};
use crate::data::media::{Encoded, MediaItem};
use crate::data::shard::Entry;
use params::ParamLayout;
use vocab::{Token, Vocab};

/// A model architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    MArch1,
}

impl Arch {
    pub const ALL: [Arch; 1] = [Arch::MArch1];

    /// Name used in configurations, checkpoints and shards.
    pub fn name(self) -> &'static str {
        match self {
            Arch::MArch1 => "march1",
        }
    }

    pub fn parse(s: &str) -> Option<Arch> {
        Self::ALL.into_iter().find(|a| a.name() == s)
    }

    pub fn names() -> String {
        Self::ALL.iter().map(|a| a.name()).collect::<Vec<_>>().join(", ")
    }

    pub fn vocab(self) -> &'static Vocab {
        match self {
            Arch::MArch1 => march1::tokens::vocab(),
        }
    }

    /// The encoder of this architecture. `loss_roles` selects which parts of
    /// conversations carry a loss (architecture-specific names; `None` for
    /// the default).
    pub fn encoder(self, loss_roles: Option<&str>) -> Result<Box<dyn Encoder>, String> {
        match self {
            Arch::MArch1 => Ok(Box::new(march1::encode::Encoder::new(loss_roles)?)),
        }
    }

    /// Whether a model of this architecture only reads token `t` and never
    /// predicts it (such as a media token, which needs a payload).
    pub fn input_only(self, t: Token) -> bool {
        self.payload_len(t).is_some()
    }

    /// The number of payload values token `t` carries, if it has a payload.
    pub fn payload_len(self, t: Token) -> Option<usize> {
        match self {
            Arch::MArch1 => march1::Tokens::payload_of(t.id()),
        }
    }

    pub fn presets(self) -> &'static [&'static str] {
        match self {
            Arch::MArch1 => march1::Config::PRESETS,
        }
    }

    pub fn preset(self, name: &str) -> Option<ModelConfig> {
        match self {
            Arch::MArch1 => march1::Config::preset(name).map(ModelConfig::MArch1),
        }
    }
}

/// Turns inputs into shard entries (tokens with loss flags), and knows the
/// conventions needed to prompt a model of the architecture.
pub trait Encoder {
    /// A plain document of raw bytes.
    fn document(&self, bytes: &[u8], out: &mut Vec<Entry>);
    /// One JSONL record: its entries and the payloads of its media tokens.
    fn record(&self, line: &str, out: &mut Encoded) -> Result<(), String>;
    /// Tokens that make the model continue the raw bytes `bytes`.
    fn text_prompt(&self, bytes: &[u8]) -> Vec<Token>;
    /// Tokens that ask the model to reply to `text` as a conversation turn.
    fn chat_prompt(&self, text: &str) -> Vec<Token>;
    /// The tokens and payloads of a conversation record (`{"turns": [...]}`)
    /// followed by the opening of a turn of the model (`self`), so that the
    /// model writes that turn.
    fn reply_prompt(&self, record: &str, out: &mut Encoded) -> Result<(), String>;
    /// Read a turn of the model back from the tokens generated after
    /// [`Self::reply_prompt`] (up to and including the end of the turn, if
    /// it was generated).
    fn parse_reply(&self, tokens: &[Token]) -> crate::chat::Reply;
    /// Tokens that end a reply.
    fn chat_stop(&self) -> Vec<Token>;
    /// The byte a token stands for when printing generated text, if it is a
    /// text byte.
    fn text_byte(&self, t: Token) -> Option<u8>;
}

/// Configuration of a model of any architecture. Serialised with an `arch`
/// field naming the architecture.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "arch")]
pub enum ModelConfig {
    #[serde(rename = "march1")]
    MArch1(march1::Config),
}

impl ModelConfig {
    pub fn arch(&self) -> Arch {
        match self {
            ModelConfig::MArch1(_) => Arch::MArch1,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            ModelConfig::MArch1(c) => &c.name,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            ModelConfig::MArch1(c) => c.validate(),
        }
    }

    /// Whether two configurations describe the same model: same parameters
    /// and computation, ignoring settings that only affect training or speed
    /// (these may change when a run is resumed).
    pub fn same_model(&self, other: &ModelConfig) -> bool {
        match (self, other) {
            (ModelConfig::MArch1(a), ModelConfig::MArch1(b)) => a.structure() == b.structure(),
        }
    }

    /// Weights and non-trained state of a model of configuration `to` grown
    /// from a trained model of this configuration, computing the same
    /// function (see [`march1::grow`]). Random parts are drawn from `seed`.
    pub fn grow(
        &self,
        to: &ModelConfig,
        weights: &[f32],
        state: &[(String, Vec<f32>)],
        seed: u64,
    ) -> Result<(Vec<f32>, Vec<(String, Vec<f32>)>), String> {
        match (self, to) {
            (ModelConfig::MArch1(a), ModelConfig::MArch1(b)) => {
                let g = march1::grow::Growth::new(a, b)?;
                Ok((g.weights(weights, seed), g.state(state)?))
            }
        }
    }

    /// Total and active (per token) parameter counts.
    pub fn parameter_counts(&self) -> (usize, usize) {
        match self {
            ModelConfig::MArch1(c) => c.parameter_counts(),
        }
    }

    /// Device FLOPs per trained token (forward, backward and recomputation)
    /// at sequences of `seq_len` tokens, trained with `passes`.
    pub fn train_flops_per_token(&self, seq_len: usize, passes: &Passes) -> f64 {
        match self {
            ModelConfig::MArch1(c) => c.train_flops_per_token(seq_len, passes),
        }
    }

    /// Longest sequence the model is trained for, in tokens.
    pub fn context_len(&self) -> usize {
        match self {
            ModelConfig::MArch1(c) => c.context * c.patch,
        }
    }

    /// Sequence lengths must be multiples of this.
    pub fn seq_multiple(&self) -> usize {
        match self {
            ModelConfig::MArch1(c) => c.patch,
        }
    }

    /// Check that sequences of `len` tokens are supported.
    pub fn check_seq_len(&self, len: usize) -> Result<(), String> {
        let m = self.seq_multiple();
        if len == 0 || !len.is_multiple_of(m) || len > self.context_len() {
            return Err(format!(
                "sequence length {} must be a positive multiple of {} and at most {} (model {})",
                len,
                m,
                self.context_len(),
                self.name()
            ));
        }
        Ok(())
    }

    /// The parameter arena of the model.
    pub fn layout(&self) -> ParamLayout {
        match self {
            ModelConfig::MArch1(c) => march1::params::Layout::new(c).arena,
        }
    }

    /// The weight matrices of the hidden layers (`march1::params::Layout::hidden_matrices`),
    /// as opposed to embeddings, input and output projections and norms.
    pub fn hidden_matrices(&self) -> Vec<params::Matrices> {
        match self {
            ModelConfig::MArch1(c) => march1::params::Layout::new(c).hidden_matrices(),
        }
    }

    /// Allocate a model on `be` for micro-batches of up to `max_batch`
    /// sequences of up to `max_len` tokens, computing `output`, for `passes`.
    pub fn build<B: Backend + 'static>(
        &self,
        be: &B,
        max_batch: usize,
        max_len: usize,
        passes: &Passes,
        output: Output,
    ) -> Result<Box<dyn LanguageModel<B>>, String> {
        self.validate()?;
        self.check_seq_len(max_len)?;
        self.check_passes(passes)?;
        Ok(match self {
            ModelConfig::MArch1(c) => Box::new(march1::Model::new(be, c, max_batch, max_len / c.patch, passes, output)),
        })
    }

    /// Names of the parts whose activations [`Passes::Train`] can store.
    pub fn activation_parts(&self) -> &'static [&'static str] {
        match self {
            ModelConfig::MArch1(_) => march1::Config::STACKS,
        }
    }

    /// Check that `passes` names only parts of this model.
    pub fn check_passes(&self, passes: &Passes) -> Result<(), String> {
        let Passes::Train { store, chunk_tokens } = passes else { return Ok(()) };
        if *chunk_tokens == 0 {
            return Err("chunk_tokens must be positive".into());
        }
        let known = self.activation_parts();
        for s in store {
            if !known.contains(&s.as_str()) {
                return Err(format!(
                    "model {} has no part {:?} to store activations of (parts: {:?})",
                    self.name(),
                    s,
                    known
                ));
            }
        }
        Ok(())
    }

    /// Matrix-product shapes `(m, n, k)` and attention shapes `(heads, len,
    /// head_dim)` of one micro-batch, for benchmarks.
    pub fn bench_shapes(&self, micro_batch: usize, seq_len: usize) -> BenchShapes {
        match self {
            ModelConfig::MArch1(c) => c.bench_shapes(micro_batch, seq_len),
        }
    }
}

/// Representative problem sizes of a model; see [`ModelConfig::bench_shapes`].
pub struct BenchShapes {
    pub gemm: Vec<(usize, usize, usize)>,
    pub attention: Vec<(usize, usize, usize)>,
}

/// Where the model of a run comes from: a preset name or a full definition.
/// Serialised as a string (preset) or a table (full definition).
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum ModelSpec {
    /// `<arch>/<preset>`, or just `<preset>` when only one architecture has
    /// a preset of that name.
    Preset(String),
    Full(Box<ModelConfig>),
}

// Decided by the shape of the value, so that errors inside a full
// definition are reported precisely instead of "no variant matched".
impl<'de> Deserialize<'de> for ModelSpec {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = ModelSpec;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                write!(f, "a preset name or a model table with an `arch` field")
            }
            fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<ModelSpec, E> {
                Ok(ModelSpec::Preset(s.to_string()))
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(self, m: M) -> Result<ModelSpec, M::Error> {
                let cfg = ModelConfig::deserialize(serde::de::value::MapAccessDeserializer::new(m))?;
                Ok(ModelSpec::Full(Box::new(cfg)))
            }
        }
        d.deserialize_any(V)
    }
}

impl ModelSpec {
    pub fn resolve(&self) -> Result<ModelConfig, String> {
        let cfg = match self {
            ModelSpec::Preset(name) => Self::preset(name)?,
            ModelSpec::Full(cfg) => (**cfg).clone(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn preset(name: &str) -> Result<ModelConfig, String> {
        if let Some((arch, preset)) = name.split_once('/') {
            let a = Arch::parse(arch)
                .ok_or_else(|| format!("unknown architecture {:?} (known: {})", arch, Arch::names()))?;
            return a
                .preset(preset)
                .ok_or_else(|| format!("{} has no preset {:?} (known: {})", a.name(), preset, a.presets().join(", ")));
        }
        let found: Vec<ModelConfig> = Arch::ALL.iter().filter_map(|a| a.preset(name)).collect();
        match found.len() {
            1 => Ok(found.into_iter().next().unwrap()),
            0 => {
                let all: Vec<String> = Arch::ALL
                    .iter()
                    .flat_map(|a| a.presets().iter().map(move |p| format!("{}/{}", a.name(), p)))
                    .collect();
                Err(format!("unknown model preset {:?} (known: {})", name, all.join(", ")))
            }
            _ => Err(format!("preset {:?} exists in several architectures; write <arch>/{}", name, name)),
        }
    }
}

/// Which passes a model instance runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Passes {
    /// Forward passes only: no gradients or backward workspace.
    Inference,
    /// Forward and backward passes. The parts named in `store` (see
    /// [`ModelConfig::activation_parts`]) keep every activation their
    /// backward pass needs; the others keep only their block inputs and
    /// recompute the rest in the backward pass. Parts that can run on part
    /// of a micro-batch at a time (MArch 1: a recomputing local stack and
    /// the head) do so in passes of about `chunk_tokens` tokens, so that
    /// their workspace holds one pass; the results are deterministic and
    /// equal up to the summation order of the weight gradients.
    Train { store: Vec<String>, chunk_tokens: usize },
}

impl Passes {
    /// Tokens per pass of the parts that run in chunks, by default.
    pub const CHUNK_TOKENS: usize = 8192;

    /// Training with every part recomputing its activations (the least
    /// memory), in passes of [`Self::CHUNK_TOKENS`].
    pub fn train() -> Passes {
        Passes::Train { store: Vec::new(), chunk_tokens: Self::CHUNK_TOKENS }
    }

    /// Tokens per pass of the parts that run in chunks (all at once for
    /// inference).
    pub fn chunk_tokens(&self) -> Option<usize> {
        match self {
            Passes::Train { chunk_tokens, .. } => Some(*chunk_tokens),
            Passes::Inference => None,
        }
    }

    pub fn is_train(&self) -> bool {
        matches!(self, Passes::Train { .. })
    }

    /// Whether training stores the activations of part `name`.
    pub fn stores(&self, name: &str) -> bool {
        matches!(self, Passes::Train { store, .. } if store.iter().any(|s| s == name))
    }
}

/// What a model instance computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// Next-token logits and losses ([`LanguageModel::forward`]).
    Tokens,
    /// One vector per sequence ([`LanguageModel::embed_forward`]). Parts of
    /// the model that only serve token prediction are not allocated.
    Embedding,
}

/// How the states of a sequence are reduced to one embedding vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pooling {
    /// The state after the last token.
    #[default]
    Last,
    /// The mean of the states after each prefix of the sequence (each
    /// architecture defines the granularity of the prefixes).
    Mean,
}

/// A micro-batch on the host: `b` sequences of `len` tokens.
#[derive(Clone, Debug)]
pub struct Batch {
    pub b: usize,
    pub len: usize,
    /// `b * len` token ids.
    pub tokens: Vec<u16>,
    /// Loss weight of each token (0 for tokens that are not trained on).
    pub weights: Vec<f32>,
    /// Payloads of the tokens that have one (`index` into `tokens`), in
    /// index order.
    pub media: Vec<MediaItem>,
}

/// What training, evaluation and generation need from a model. Every token
/// of a batch is a prediction target; the model predicts it from earlier
/// tokens of its sequence only.
pub trait LanguageModel<B: Backend> {
    fn config(&self) -> &ModelConfig;
    fn layout(&self) -> &ParamLayout;
    /// BF16 weights over the parameter arena.
    fn weights(&self) -> &Buf<B>;
    /// F32 gradients over the parameter arena (empty for inference models).
    fn grads(&self) -> &Buf<B>;
    /// What this instance computes.
    fn output(&self) -> Output;
    fn max_batch(&self) -> usize;
    /// Longest sequence of a batch, in tokens.
    fn max_len(&self) -> usize;
    /// Set all weights from f32 values of the arena (rounded to BF16 by
    /// backends that store BF16).
    fn set_weights(&self, be: &B, values: &[f32]);
    /// Set all weights from BF16 bit patterns of the arena.
    fn set_weights_bf16(&self, be: &B, bits: &[u16]);
    fn zero_grads(&self, be: &B);
    /// Forward pass up to the per-token loss. `train` marks passes that are
    /// part of an optimizer step (for statistics such as expert load).
    fn forward(&mut self, be: &B, batch: &Batch, train: bool);
    /// Per-token losses (natural log) of the last forward pass.
    fn losses(&self, be: &B) -> Vec<f32>;
    /// Logits of token `index` of the last forward pass.
    fn logits_at(&self, be: &B, index: usize) -> Vec<f32>;
    /// Logits of the token that follows `tokens` (one sequence; `media`
    /// holds the payloads of its media tokens, in index order), as a
    /// [`Self::forward`] over them would give. For generation: a model may
    /// keep work between calls whose sequences begin the same way (MArch 1
    /// runs its global stack once per patch). The kept work is dropped by
    /// other passes and weight changes made through the model's methods;
    /// after writing [`Self::weights`] directly, call [`Self::reset_decode`].
    fn next_logits(&mut self, be: &B, tokens: &[u16], media: &[MediaItem]) -> Vec<f32>;
    /// Drop the work kept by [`Self::next_logits`].
    fn reset_decode(&mut self);
    /// Backward pass of the last forward pass of `sum(weight * loss)` (plus
    /// any auxiliary losses); adds into the gradients.
    fn backward(&mut self, be: &B);
    /// Called before the first micro-batch of an optimizer step.
    fn begin_step(&mut self, micro_batches: usize);
    /// Statistics of the training passes since [`Self::begin_step`] that the
    /// non-trained state is updated from. They add up: with several replicas,
    /// the element-wise sum over replicas is the statistics of the whole step.
    fn step_stats(&self) -> Vec<f64>;
    /// Called after the optimizer has updated the weights, with the summed
    /// [`Self::step_stats`] of the step (every replica receives the same).
    fn end_step(&mut self, be: &B, stats: &[f64]);
    /// Non-trained state saved in checkpoints, by tensor name.
    fn state(&self, be: &B) -> Vec<(String, Vec<f32>)>;
    fn set_state(&mut self, be: &B, state: &[(String, Vec<f32>)]) -> Result<(), String>;
    /// Statistics of the last step: a line for the console (may be empty)
    /// and fields for the JSON log.
    fn report(&self) -> (String, serde_json::Map<String, serde_json::Value>);

    /// Length of an embedding vector.
    fn embedding_dim(&self) -> usize;
    /// Sequence length (tokens, a multiple of `seq_multiple`) needed to
    /// embed a sequence of `tokens` tokens (at least 1).
    fn embed_len(&self, tokens: usize) -> usize;
    /// Forward pass of [`Output::Embedding`] for `seqs.len()` sequences of
    /// token ids (at most `max_batch`), each padded to `len` tokens (at least
    /// the largest [`Self::embed_len`], at most `max_len`). `train` marks
    /// passes that are part of an optimizer step.
    fn embed_forward(&mut self, be: &B, seqs: &[Vec<u16>], len: usize, pooling: Pooling, train: bool);
    /// The embeddings of the last [`Self::embed_forward`] (`seqs.len()` rows
    /// of [`Self::embedding_dim`]), not normalised.
    fn embeddings(&self, be: &B) -> Vec<f32>;
    /// Backward pass of the last [`Self::embed_forward`] given the gradient
    /// of the loss with respect to [`Self::embeddings`]; adds into the
    /// gradients (with any auxiliary losses).
    fn embed_backward(&mut self, be: &B, grad: &[f32]);
    /// Arena ranges `(start, end)` that [`Output::Embedding`] does not use
    /// (they receive no gradient and should not be updated).
    fn embed_unused(&self) -> Vec<(usize, usize)>;
}
