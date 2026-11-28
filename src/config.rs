//! Training configuration.

use serde::{Deserialize, Serialize};

use crate::arch::{ModelConfig, ModelSpec, Passes, Pooling};

/// Learning-rate schedule: linear warm-up, constant, then a decay to
/// `min_lr` over the last `decay_steps` steps (warmup-stable-decay).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Schedule {
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_steps: u64,
    pub decay_steps: u64,
    /// Shape of the decay.
    #[serde(default)]
    pub decay: Decay,
}

/// Shape of the learning-rate decay, as a function of the decay progress
/// `t` in `[0, 1]` (1 at the start, 0 at the end).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Decay {
    /// `1 - sqrt(t)`: keeps the rate high for longer than linear decay.
    #[default]
    Sqrt,
    /// `1 - t`
    Linear,
    /// `(1 + cos(pi t)) / 2`
    Cosine,
}

impl Schedule {
    pub fn lr_at(&self, step: u64, total: u64) -> f32 {
        if step < self.warmup_steps {
            return self.lr * (step + 1) as f32 / self.warmup_steps as f32;
        }
        let decay_start = total.saturating_sub(self.decay_steps);
        if step < decay_start || self.decay_steps == 0 {
            return self.lr;
        }
        let t = ((step - decay_start) as f32 / self.decay_steps as f32).min(1.0);
        let f = match self.decay {
            Decay::Sqrt => 1.0 - t.sqrt(),
            Decay::Linear => 1.0 - t,
            Decay::Cosine => (1.0 + (std::f32::consts::PI * t).cos()) / 2.0,
        };
        self.min_lr + (self.lr - self.min_lr) * f
    }
}

/// Where the optimizer state (f32 master weights and moments) lives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Placement {
    /// Host memory: the device needs 6 bytes per parameter (BF16 weights,
    /// F32 gradients), and every step moves gradients and weights over the
    /// bus and updates on the host.
    #[default]
    Host,
    /// Device memory of the first device: 12 more bytes per parameter, and
    /// the update is one fused kernel without host transfers.
    Device,
}

/// The update rule of the hidden matrices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OptimizerKind {
    /// AdamW for every parameter.
    #[default]
    AdamW,
    /// Muon for the hidden matrices of the model (`ModelConfig::hidden_matrices`),
    /// AdamW for the other parameters. With `placement = "host"`, the
    /// orthogonalisation still runs on the first device.
    Muon,
}

/// Muon settings (Jordan et al. 2024; update scale of Liu et al. 2025,
/// "Muon is Scalable for LLM Training").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct MuonConfig {
    /// Momentum coefficient (Nesterov look-ahead).
    pub momentum: f32,
    /// Newton–Schulz iterations.
    pub ns_steps: usize,
    /// Coefficients `(a, b, c)` of the iteration `X = a X + b (X X^T) X +
    /// c (X X^T)^2 X`.
    pub ns_coefficients: [f32; 3],
    /// RMS of the update of an `A x B` matrix per unit learning rate: the
    /// orthogonalised direction is scaled by `rms * sqrt(max(A, B))`, or
    /// with `row_norm` scaled to exactly this RMS. 0.2 matches the RMS of
    /// AdamW updates, so the updates have AdamW's size; the best learning
    /// rate still differs between the rules (`.docs/optimizer.md`).
    pub rms: f32,
    /// Added to the Frobenius norm before the momentum is normalised, and to
    /// the denominators of `row_norm`.
    pub eps: f32,
    /// NorMuon (Li et al. 2025): after the orthogonalisation, divide each
    /// row (output neuron) by the square root of a moving average of its
    /// mean square, then scale the matrix to RMS `rms`. The averages live
    /// in the second moment of the optimizer state, which Muon otherwise
    /// leaves unused.
    pub row_norm: bool,
    /// Decay of the moving averages of `row_norm`.
    pub row_beta: f32,
    /// Matrix elements per piece of the Newton–Schulz workspace: stacks of
    /// matrices (the experts of an MoE layer) are orthogonalised this many
    /// elements at a time (at least one matrix).
    pub workspace: usize,
}

impl Default for MuonConfig {
    fn default() -> Self {
        MuonConfig {
            momentum: 0.95,
            ns_steps: 5,
            ns_coefficients: [3.4445, -4.7750, 2.0315],
            rms: 0.2,
            eps: 1e-7,
            row_norm: false,
            row_beta: 0.95,
            workspace: 1 << 23,
        }
    }
}

/// Optimizer settings. `beta1`, `beta2` and `eps` are AdamW's; the learning
/// rate, weight decay and gradient clipping apply to every parameter.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerConfig {
    /// The update rule of the hidden matrices.
    #[serde(default)]
    pub kind: OptimizerKind,
    #[serde(default)]
    pub muon: MuonConfig,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Clip the global gradient norm to this value (0: no clipping).
    pub grad_clip: f32,
    /// Where the optimizer state lives and the update runs.
    #[serde(default)]
    pub placement: Placement,
    /// Host threads for the update (0: all available).
    #[serde(default)]
    pub threads: usize,
    /// Parameters per piece when gradients and weights move between the
    /// devices and the host. Host memory for transfers is a few pieces
    /// instead of whole copies of the arena.
    #[serde(default = "OptimizerConfig::default_chunk")]
    pub chunk: usize,
}

impl OptimizerConfig {
    fn default_chunk() -> usize {
        1 << 24
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.kind == OptimizerKind::Muon {
            let m = &self.muon;
            if !(0.0..1.0).contains(&m.momentum) || m.ns_steps == 0 || m.workspace == 0 {
                return Err("optimizer.muon: momentum must be in [0, 1), ns_steps and workspace positive".to_string());
            }
            if !(m.rms > 0.0 && m.rms.is_finite() && m.eps > 0.0 && m.eps.is_finite()) {
                return Err("optimizer.muon: rms and eps must be positive".to_string());
            }
            if m.row_norm && !(0.0..1.0).contains(&m.row_beta) {
                return Err("optimizer.muon: row_beta must be in [0, 1)".to_string());
            }
            if !m.ns_coefficients.iter().all(|c| c.is_finite()) {
                return Err("optimizer.muon: ns_coefficients must be finite".to_string());
            }
        }
        Ok(())
    }
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        OptimizerConfig {
            kind: OptimizerKind::AdamW,
            muon: MuonConfig::default(),
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            grad_clip: 1.0,
            placement: Placement::Host,
            threads: 0,
            chunk: Self::default_chunk(),
        }
    }
}

/// Contrastive training of sequence embeddings (InfoNCE with in-batch negatives)
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContrastiveConfig {
    /// Groups (query, positive, hard negatives) per optimizer step. Every
    /// query is scored against the positives and negatives of all groups of
    /// the step.
    pub groups: usize,
    /// Softmax temperature of the cosine similarities.
    pub temperature: f32,
    #[serde(default)]
    pub pooling: Pooling,
    /// Also score every positive against all queries of the step, and
    /// average the two losses.
    #[serde(default)]
    pub symmetric: bool,
}

impl ContrastiveConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.groups < 2 {
            return Err("contrastive.groups must be at least 2 (other groups are the negatives)".into());
        }
        if !(self.temperature > 0.0 && self.temperature.is_finite()) {
            return Err("contrastive.temperature must be positive".into());
        }
        Ok(())
    }
}

fn default_seed() -> u64 {
    0x4d49_4348_4931
}

fn default_devices() -> Vec<i32> {
    vec![0]
}

fn default_keep() -> usize {
    2
}

fn default_log_every() -> u64 {
    10
}

/// A training run, read from a TOML file.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainConfig {
    pub model: ModelSpec,
    /// Directory of training shards (`*.mtok`).
    pub train_data: String,
    /// Directory of validation shards (optional).
    #[serde(default)]
    pub val_data: Option<String>,
    /// Output directory for checkpoints and logs.
    pub out_dir: String,
    /// Tokens per training sequence (a multiple of the model's
    /// `seq_multiple`, at most its context).
    pub seq_len: usize,
    /// Sequences per micro-batch (one forward/backward pass).
    pub micro_batch: usize,
    /// Micro-batches per optimizer step (language modelling; contrastive
    /// steps are sized by `contrastive.groups`).
    #[serde(default)]
    pub grad_accum: Option<usize>,
    /// Total optimizer steps.
    pub steps: u64,
    pub schedule: Schedule,
    #[serde(default)]
    pub optimizer: OptimizerConfig,
    /// Train sequence embeddings with a contrastive loss instead of
    /// next-token prediction.
    #[serde(default)]
    pub contrastive: Option<ContrastiveConfig>,
    /// Initial weights (and non-trained model state) of a new run: a
    /// checkpoint of the same model. Ignored when the run resumes.
    #[serde(default)]
    pub init_checkpoint: Option<String>,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Parts of the model that keep their activations for the backward pass
    /// instead of recomputing them (for MArch 1: `"global"`, `"local"`).
    /// Each costs device memory per layer and saves its share of the
    /// recomputation, about a quarter of its training FLOPs.
    #[serde(default)]
    pub store_activations: Vec<String>,
    /// Tokens per pass of the parts that can run on part of a micro-batch
    /// at a time (MArch 1: a recomputing local stack and the head), whose
    /// workspace then holds one pass instead of the whole micro-batch.
    #[serde(default = "default_chunk_tokens")]
    pub chunk_tokens: usize,
    /// Choose the algorithm of every matrix-product shape by measuring the
    /// candidates of the GPU's BLASLt library once, keeping the choices in
    /// `out_dir/gemm-device-<index>.json` so that a resumed run uses the
    /// same ones (`Backend::tune_gemm`). Off: the library's first choice.
    #[serde(default = "default_tune_gemm")]
    pub tune_gemm: bool,
    /// GPU indices; the micro-batches of a step are shared among them.
    #[serde(default = "default_devices")]
    pub devices: Vec<i32>,
    /// Save a checkpoint every this many steps (0: only at the end).
    #[serde(default)]
    pub checkpoint_every: u64,
    /// Checkpoints to keep.
    #[serde(default = "default_keep")]
    pub checkpoint_keep: usize,
    /// Validate every this many steps (0: never).
    #[serde(default)]
    pub eval_every: u64,
    /// Validation sequences per evaluation.
    #[serde(default)]
    pub eval_sequences: usize,
    #[serde(default = "default_log_every")]
    pub log_every: u64,
    /// Stop after this many consecutive steps with non-finite gradients.
    #[serde(default = "default_max_bad_steps")]
    pub max_bad_steps: usize,
}

fn default_chunk_tokens() -> usize {
    Passes::CHUNK_TOKENS
}

fn default_tune_gemm() -> bool {
    true
}

fn default_max_bad_steps() -> usize {
    5
}

impl TrainConfig {
    pub fn load(path: &str) -> Result<TrainConfig, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
        let cfg: TrainConfig = toml::from_str(&text).map_err(|e| format!("{}: {}", path, e))?;
        let model = cfg.model.resolve()?;
        model.check_seq_len(cfg.seq_len)?;
        model.check_passes(&cfg.passes())?;
        if cfg.micro_batch == 0 || cfg.steps == 0 || cfg.max_bad_steps == 0 || cfg.optimizer.chunk == 0 {
            return Err("micro_batch, steps, max_bad_steps and optimizer.chunk must be positive".to_string());
        }
        match (&cfg.contrastive, cfg.grad_accum) {
            (None, None) => return Err("grad_accum is required".to_string()),
            (None, Some(0)) => return Err("grad_accum must be positive".to_string()),
            (Some(_), Some(_)) => {
                return Err("grad_accum does not apply to contrastive training (use contrastive.groups)".to_string());
            }
            (Some(c), None) => c.validate()?,
            (None, Some(_)) => {}
        }
        if cfg.devices.is_empty() {
            return Err("devices must list at least one device".to_string());
        }
        let mut d = cfg.devices.clone();
        d.sort();
        d.dedup();
        if d.len() != cfg.devices.len() {
            return Err("devices lists a device twice".to_string());
        }
        cfg.optimizer.validate()?;
        if cfg.schedule.warmup_steps == 0 {
            return Err("schedule.warmup_steps must be positive".to_string());
        }
        if cfg.schedule.warmup_steps + cfg.schedule.decay_steps > cfg.steps {
            return Err("schedule.warmup_steps + schedule.decay_steps must not exceed steps".to_string());
        }
        Ok(cfg)
    }

    /// The passes the models of this run are built for.
    pub fn passes(&self) -> Passes {
        Passes::Train { store: self.store_activations.clone(), chunk_tokens: self.chunk_tokens }
    }

    /// The resolved model of this run.
    pub fn model_config(&self) -> Result<ModelConfig, String> {
        self.model.resolve()
    }

    /// Micro-batches of a language-modelling step (1 for contrastive runs,
    /// whose steps have a variable number of micro-batches).
    pub fn accum(&self) -> usize {
        self.grad_accum.unwrap_or(1)
    }

    /// Sequences per step: windows (language modelling) or groups
    /// (contrastive).
    pub fn units_per_step(&self) -> usize {
        match &self.contrastive {
            Some(c) => c.groups,
            None => self.micro_batch * self.accum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_spec_forms() {
        let parse = |t: &str| -> ModelConfig { toml::from_str::<Wrapper>(t).unwrap().model.resolve().unwrap() };
        #[derive(Deserialize)]
        struct Wrapper {
            model: ModelSpec,
        }
        let a = parse("model = \"tiny\"");
        let b = parse("model = \"march1/tiny\"");
        assert_eq!(a, b);
        // A full definition round-trips through TOML with its `arch` tag.
        let text = toml::to_string(&Wrapper2 { model: ModelSpec::Full(Box::new(a.clone())) }).unwrap();
        assert!(text.contains("arch = \"march1\""));
        assert_eq!(parse(&text), a);
        assert!(ModelSpec::Preset("nope".into()).resolve().is_err());
        assert!(ModelSpec::Preset("march9/q".into()).resolve().is_err());
        #[derive(Serialize)]
        struct Wrapper2 {
            model: ModelSpec,
        }
    }

    #[test]
    fn schedule_shape() {
        let s = Schedule { lr: 1.0, min_lr: 0.1, warmup_steps: 10, decay_steps: 20, decay: Decay::Sqrt };
        assert!((s.lr_at(0, 100) - 0.1).abs() < 1e-6);
        assert_eq!(s.lr_at(9, 100), 1.0);
        assert_eq!(s.lr_at(50, 100), 1.0);
        assert_eq!(s.lr_at(80, 100), 1.0);
        assert!(s.lr_at(90, 100) < 1.0 && s.lr_at(90, 100) > 0.1);
        assert!((s.lr_at(100, 100) - 0.1).abs() < 1e-6);
        for decay in [Decay::Linear, Decay::Cosine] {
            let s = Schedule { decay, ..s.clone() };
            assert_eq!(s.lr_at(80, 100), 1.0);
            assert!((s.lr_at(90, 100) - 0.55).abs() < 1e-6, "{:?} midpoint", decay);
            assert!((s.lr_at(100, 100) - 0.1).abs() < 1e-6);
        }
    }

    #[test]
    fn optimizer_kinds() {
        let parse = |t: &str| toml::from_str::<OptimizerConfig>(t);
        let base = "beta1 = 0.9\nbeta2 = 0.95\neps = 1e-8\nweight_decay = 0.1\ngrad_clip = 1.0\n";
        let a = parse(base).unwrap();
        assert_eq!(a.kind, OptimizerKind::AdamW);
        assert!(a.validate().is_ok());
        let m = parse(&format!("{}kind = \"muon\"\nplacement = \"device\"\n[muon]\nmomentum = 0.9\n", base)).unwrap();
        assert_eq!(m.kind, OptimizerKind::Muon);
        assert_eq!(m.muon, MuonConfig { momentum: 0.9, ..MuonConfig::default() });
        assert!(m.validate().is_ok());
        // Muon runs with either placement.
        let host = OptimizerConfig { placement: Placement::Host, ..m.clone() };
        assert!(host.validate().is_ok());
        let bad = OptimizerConfig { muon: MuonConfig { ns_steps: 0, ..MuonConfig::default() }, ..m.clone() };
        assert!(bad.validate().is_err());
        // NorMuon's decay is checked only when it is used.
        for (row_norm, row_beta, ok) in [(true, 0.95, true), (true, 1.0, false), (true, f32::NAN, false), (false, 1.0, true)] {
            let c = OptimizerConfig { muon: MuonConfig { row_norm, row_beta, ..MuonConfig::default() }, ..m.clone() };
            assert_eq!(c.validate().is_ok(), ok, "row_norm {} row_beta {}", row_norm, row_beta);
        }
        assert!(parse(&format!("{}[muon]\nmomentun = 0.9\n", base)).is_err());
    }

    #[test]
    fn model_errors_are_specific() {
        #[derive(Deserialize)]
        struct W {
            #[allow(dead_code)]
            model: ModelSpec,
        }
        let e = toml::from_str::<W>("[model]\narch = \"march1\"\nnmae = \"x\"\n").err().unwrap().to_string();
        assert!(e.contains("nmae"), "{}", e);
        let e = toml::from_str::<W>("[model]\nname = \"x\"\n").err().unwrap().to_string();
        assert!(e.contains("arch"), "{}", e);
    }

    #[test]
    fn training_settings_do_not_change_the_model() {
        let a = ModelSpec::Preset("march1/tiny".into()).resolve().unwrap();
        let edit = |f: &dyn Fn(&mut crate::arch::march1::Config)| {
            let mut b = a.clone();
            let ModelConfig::MArch1(c) = &mut b;
            f(c);
            b
        };
        let b = edit(&|c| {
            c.global.moe.as_mut().unwrap().bias_rate = 0.5;
            c.global.moe.as_mut().unwrap().row_align = 128;
        });
        assert!(a.same_model(&b) && a != b);
        assert!(!a.same_model(&edit(&|c| c.global.layers += 1)));
    }
}
