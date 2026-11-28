//! The training loop, on one or more devices.
//!
//! Every device holds a full replica of the model (BF16 weights, F32
//! gradients) and runs on its own thread ([`Worker`]). A step shares its
//! micro-batches among the replicas and adds the gradients of the other
//! replicas into replica 0 (through the host, piece by piece). Then, by
//! `optimizer.placement`:
//!
//! - `host`: the optimizer runs on the host while the gradients of replica 0
//!   stream down and the new weights stream up to every replica, piece by
//!   piece. Host memory holds the optimizer state and a few pieces, not
//!   whole copies of the gradients or weights.
//! - `device`: the optimizer state is in the memory of replica 0, which
//!   updates its weights with one fused kernel (and, with `optimizer.kind =
//!   "muon"`, the hidden matrices with Muon); the other replicas receive the
//!   new weights through the host, piece by piece.
//!
//! Objectives:
//!
//! - Language modelling: next-token cross entropy over windows of token
//!   shards.
//! - Contrastive: InfoNCE over sequence embeddings of groups (query,
//!   positive, hard negatives). A step embeds all its sequences without
//!   gradients first, computes the loss and the gradient of every embedding
//!   on the host, then runs each micro-batch again with that gradient (the
//!   "gradient cache" schedule of Gao et al., 2021). The in-batch negatives
//!   therefore span the whole step while device memory holds only one
//!   micro-batch, at the cost of one extra forward pass. The second forward
//!   pass reproduces the first exactly, because every kernel is
//!   deterministic.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::arch::{Batch, LanguageModel, ModelConfig, Output};
use crate::backend::{Backend, Buf, DType, Host};
use crate::checkpoint::{Checkpoint, DataIdentity, TrainState};
use crate::config::{ContrastiveConfig, OptimizerKind, Placement, TrainConfig};
use crate::contrastive::{GroupRows, InfoNce};
use crate::data::dataset::{Dataset, Order};
use crate::data::groups::{Group, GroupDataset};
use crate::data::shard::Entry;
use crate::embed::EmbedPlan;
use crate::eval::Evaluator;
use crate::optim::{AdamW, DeviceOptimizer, HostMuon, MuonPiece, MuonPlan, MuonWorkspace};
use crate::util::Profiler;
use crate::worker::{Pending, Worker};

/// Builds micro-batches from dataset windows.
pub struct Loader {
    pub ds: Dataset,
    order: Option<Order>,
}

impl Loader {
    /// `shuffle_seed`: random order (training) or `None` (storage order).
    pub fn new(ds: Dataset, shuffle_seed: Option<u64>) -> Loader {
        Loader { ds, order: shuffle_seed.map(Order::new) }
    }

    /// `b` sequences starting at window counter `counter`. Token weights are
    /// 1 for trained tokens and 0 otherwise.
    pub fn batch(&mut self, counter: u64, b: usize) -> Result<Batch, String> {
        let mut tokens = Vec::with_capacity(b * self.ds.window);
        let mut weights = Vec::with_capacity(b * self.ds.window);
        let mut media = Vec::new();
        let n = self.ds.windows();
        for i in 0..b as u64 {
            let c = counter + i;
            let idx = match &mut self.order {
                Some(o) => o.index(n, c),
                None => c % n,
            };
            let base = tokens.len();
            for e in self.ds.window_at(idx)? {
                tokens.push(e.id());
                weights.push(if e.loss() { 1.0 } else { 0.0 });
            }
            for mut m in self.ds.media_at(idx)? {
                m.index += base;
                media.push(m);
            }
        }
        Ok(Batch { b, len: self.ds.window, tokens, weights, media })
    }

    pub fn entries(&self, idx: u64) -> Result<Vec<Entry>, String> {
        self.ds.window_at(idx)
    }
}

/// Reads groups in training order.
pub struct GroupLoader {
    pub ds: GroupDataset,
    order: Option<Order>,
}

impl GroupLoader {
    /// `shuffle_seed`: random order (training) or `None` (storage order).
    pub fn new(ds: GroupDataset, shuffle_seed: Option<u64>) -> GroupLoader {
        GroupLoader { ds, order: shuffle_seed.map(Order::new) }
    }

    /// The group at position `counter` of the order.
    pub fn group(&mut self, counter: u64) -> Result<Group, String> {
        let n = self.ds.groups();
        let idx = match &mut self.order {
            Some(o) => o.index(n, counter),
            None => counter % n,
        };
        self.ds.group_at(idx)
    }
}

/// The groups of a contrastive batch flattened into sequences.
pub struct GroupBatch {
    pub seqs: Vec<Vec<u16>>,
    pub rows: Vec<GroupRows>,
    /// Sequences that were cut to fit.
    pub truncated: usize,
}

impl GroupBatch {
    /// Flatten `groups`, cutting every sequence to `max_tokens` tokens.
    pub fn new(groups: Vec<Group>, max_tokens: usize) -> Result<GroupBatch, String> {
        let mut b = GroupBatch { seqs: Vec::new(), rows: Vec::new(), truncated: 0 };
        for g in groups {
            let first = b.seqs.len();
            for mut s in g {
                if s.is_empty() {
                    return Err("a group holds an empty sequence".into());
                }
                if s.len() > max_tokens {
                    s.truncate(max_tokens);
                    b.truncated += 1;
                }
                b.seqs.push(s);
            }
            b.rows.push(GroupRows {
                query: first,
                positive: first + 1,
                negatives: (first + 2..b.seqs.len()).collect(),
            });
        }
        Ok(b)
    }

    pub fn tokens(&self) -> u64 {
        self.seqs.iter().map(|s| s.len() as u64).sum()
    }
}

/// `(start, end)` group ranges of an evaluation over `n` groups in batches of
/// `per` (at least 2). A last batch of one group, which has no negatives, is
/// merged into the batch before it.
pub fn eval_batches(n: u64, per: usize) -> Vec<(u64, u64)> {
    let per = per.max(2) as u64;
    let mut out: Vec<(u64, u64)> = (0..n).step_by(per as usize).map(|s| (s, (s + per).min(n))).collect();
    if out.len() > 1 && out.last().is_some_and(|&(s, e)| e - s == 1) {
        let (_, e) = out.pop().unwrap();
        out.last_mut().unwrap().1 = e;
    }
    out
}

/// One device: its backend, its model replica, a staging buffer for adding
/// other replicas' gradients, and (replica 0) the optimizer with
/// `placement = "device"` or Muon's workspace with `placement = "host"`.
pub struct Replica<B: Backend> {
    pub be: B,
    pub model: Box<dyn LanguageModel<B>>,
    staging: Option<Buf<B>>,
    opt: Option<DeviceOptimizer<B>>,
    muon: Option<MuonWorkspace<B>>,
}

/// What [`Replica::orthogonalize`] returns: the directions (for reuse), the
/// result as BF16 bits and the row statistics.
type Orthogonalized = (Vec<f32>, Vec<u16>, Vec<f32>);

impl<B: Backend + 'static> Replica<B> {
    /// Send BF16 bits for arena range `start..start + bits.len()` to every
    /// replica in `replicas`.
    fn send_weights(replicas: &[Worker<Replica<B>>], start: usize, bits: Arc<Vec<u16>>) -> Vec<Pending<()>> {
        replicas
            .iter()
            .map(|w| {
                let bits = bits.clone();
                w.submit(move |r: &mut Replica<B>| {
                    let dst = r.model.weights().slice(start, bits.len());
                    r.be.write(&dst, Host::BF16(&bits));
                })
            })
            .collect()
    }

    /// Read gradient range `start..start + len` of `replica` into `buf`
    /// (reused, so that its memory is not allocated again for every piece).
    fn read_grads(replica: &Worker<Replica<B>>, start: usize, len: usize, mut buf: Vec<f32>) -> Pending<Vec<f32>> {
        replica.submit(move |r: &mut Replica<B>| {
            buf.resize(len, 0.0);
            r.be.read_f32(&r.model.grads().slice(start, len), &mut buf);
            buf
        })
    }

    /// Read the gradients of the runs of Muon piece `p` of `replica` into
    /// `buf`, packed in run order.
    fn read_piece_grads(replica: &Worker<Replica<B>>, p: MuonPiece, mut buf: Vec<f32>) -> Pending<Vec<f32>> {
        replica.submit(move |r: &mut Replica<B>| {
            let size = p.rows * p.cols;
            buf.resize(p.count() * size, 0.0);
            let mut at = 0;
            for &(offset, count) in &p.runs {
                let len = count * size;
                r.be.read_f32(&r.model.grads().slice(offset, len), &mut buf[at..at + len]);
                at += len;
            }
            buf
        })
    }

    /// Orthogonalise the packed directions `u` of Muon piece `p` with the
    /// workspace of `replica`, with the packed row statistics `rows` when
    /// `cfg.row_norm`; returns `u` (for reuse), the result (BF16 bits) in
    /// `out` and the updated `rows`.
    fn orthogonalize(
        replica: &Worker<Replica<B>>,
        cfg: crate::config::MuonConfig,
        p: MuonPiece,
        u: Vec<f32>,
        mut out: Vec<u16>,
        mut rows: Vec<f32>,
    ) -> Pending<Orthogonalized> {
        replica.submit(move |r: &mut Replica<B>| {
            let ws = r.muon.as_ref().expect("Muon workspace");
            r.be.write(&ws.u.slice(0, u.len()), Host::F32(&u));
            if cfg.row_norm {
                r.be.write(&ws.rows.slice(0, rows.len()), Host::F32(&rows));
            }
            let o = ws.orthogonalize(&r.be, &cfg, &p);
            out.resize(u.len(), 0);
            r.be.read_bf16(&o, &mut out);
            if cfg.row_norm {
                r.be.read_f32(&ws.rows.slice(0, rows.len()), &mut rows);
            }
            (u, out, rows)
        })
    }

    /// An F32 staging buffer of at least `len` elements.
    fn staging(&mut self, len: usize) -> Buf<B> {
        if self.staging.as_ref().is_none_or(|s| s.len() < len) {
            self.staging = Some(self.be.alloc(DType::F32, len));
        }
        self.staging.as_ref().unwrap().slice(0, len)
    }
}

/// Host data being sent to replicas, and the jobs that send it.
type Inflight<T> = Option<(Arc<Vec<T>>, Vec<Pending<()>>)>;

/// Weights being sent to every replica, and buffers free for reuse.
#[derive(Default)]
struct Sent {
    inflight: Inflight<u16>,
    spare: Vec<Vec<u16>>,
}

impl Sent {
    fn start<B: Backend + 'static>(&mut self, replicas: &[Worker<Replica<B>>], start: usize, bits: Vec<u16>) {
        assert!(self.inflight.is_none());
        let bits = Arc::new(bits);
        self.inflight = Some((bits.clone(), Replica::send_weights(replicas, start, bits)));
    }

    /// Wait until the replicas have the weights; keep the buffer.
    fn finish(&mut self) {
        if let Some((bits, pending)) = self.inflight.take() {
            for p in pending {
                p.wait();
            }
            // Every job has finished and dropped its reference.
            self.spare.push(Arc::try_unwrap(bits).unwrap_or_else(|b| (*b).clone()));
        }
    }
}

/// Where the optimizer state is.
pub enum Optimizer {
    /// On the host; Muon's orthogonalisation runs on replica 0.
    Host(AdamW, Option<HostMuon>),
    /// In replica 0 ([`Replica`]).
    Device,
}

/// Training data of the objective.
enum Data {
    Language { train: Loader, val: Option<Loader> },
    Contrastive { train: GroupLoader, val: Option<GroupLoader>, cfg: ContrastiveConfig, max_tokens: usize },
}

/// Why a step changed nothing.
#[derive(Debug)]
enum Skip {
    /// No token of the step's batch carries a loss.
    NoTokens,
    /// The gradient was not finite (the optimizer's message).
    NonFinite(String),
}

impl std::fmt::Display for Skip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Skip::NoTokens => write!(f, "no trained tokens in the batch"),
            Skip::NonFinite(e) => write!(f, "{}", e),
        }
    }
}

/// What a completed step reports.
struct StepResult {
    loss: f64,
    /// Contrastive: fraction of queries ranking their positive first.
    accuracy: Option<f64>,
    grad_norm: f64,
    /// Seconds of device work before the optimizer.
    compute: f64,
    /// Tokens of the step's data.
    tokens: u64,
    /// Sequences cut to fit (contrastive).
    truncated: usize,
}

pub struct Trainer<B: Backend + 'static> {
    pub cfg: TrainConfig,
    pub model_cfg: ModelConfig,
    pub opt: Optimizer,
    /// Parameters in the arena.
    params: usize,
    pub state: TrainState,
    replicas: Vec<Worker<Replica<B>>>,
    data: Data,
    out_dir: PathBuf,
    log: std::fs::File,
}

impl<B: Backend + 'static> Trainer<B> {
    /// Set up a run on the configured devices; resumes from
    /// `out_dir/latest` when it exists.
    pub fn new(cfg: TrainConfig) -> Result<Trainer<B>, String> {
        let model_cfg = cfg.model.resolve()?;
        cfg.optimizer.validate()?;
        let out_dir = PathBuf::from(&cfg.out_dir);
        std::fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {}", out_dir.display(), e))?;
        let arch = model_cfg.arch();
        let (data, objective, shards, output) = match &cfg.contrastive {
            None => {
                let train = Loader::new(Dataset::open(&cfg.train_data, cfg.seq_len, arch)?, Some(cfg.seed));
                let val = match &cfg.val_data {
                    Some(v) => Some(Loader::new(Dataset::open(v, cfg.seq_len, arch)?, None)),
                    None => None,
                };
                let shards = train.ds.shard_list();
                (Data::Language { train, val }, "language", shards, Output::Tokens)
            }
            Some(c) => {
                let train = GroupLoader::new(GroupDataset::open(&cfg.train_data, arch)?, Some(cfg.seed));
                let val = match &cfg.val_data {
                    Some(v) => Some(GroupLoader::new(GroupDataset::open(v, arch)?, None)),
                    None => None,
                };
                let shards = train.ds.shard_list();
                let d = Data::Contrastive { train, val, cfg: c.clone(), max_tokens: 0 };
                (d, "contrastive", shards, Output::Embedding)
            }
        };
        let mut replicas = Vec::with_capacity(cfg.devices.len());
        for &dev in &cfg.devices {
            let (mc, mb, len) = (model_cfg.clone(), cfg.micro_batch, cfg.seq_len);
            let passes = cfg.passes();
            let tuning = cfg.tune_gemm.then(|| out_dir.join(format!("gemm-device-{}.json", dev)));
            replicas.push(Worker::spawn(format!("device-{}", dev), move || {
                let be = B::open(dev);
                if let Some(path) = &tuning {
                    be.tune_gemm(path)?;
                }
                let model = mc.build(&be, mb, len, &passes, output)?;
                Ok(Replica { be, model, staging: None, opt: None, muon: None })
            })?);
        }
        let ident = DataIdentity { objective: objective.into(), seq_len: cfg.seq_len, seed: cfg.seed, shards };
        let latest = Checkpoint::latest(&out_dir);
        if latest.is_none() && !Checkpoint::steps(&out_dir).is_empty() {
            return Err(format!(
                "{} has checkpoints but no valid `latest` file; write the name of the checkpoint to resume \
                 (for example step-00001000) into {}, or use another out_dir",
                out_dir.display(),
                out_dir.join("latest").display()
            ));
        }
        let layout = model_cfg.layout();
        let threads = cfg.optimizer.threads;
        let embedding = cfg.contrastive.as_ref().map(|c| c.pooling);
        let (mut opt, state, model_state) = match latest {
            Some(path) => {
                println!("resuming from {}", path.display());
                let ck = Checkpoint::load(&path, true)?;
                if !ck.state.model.same_model(&model_cfg) {
                    return Err(format!("{}: the checkpoint's model differs from the configuration", path.display()));
                }
                if let Some(why) = ck.state.data.mismatch(&ident) {
                    return Err(format!("{}: cannot resume, the training order would change: {}", path.display(), why));
                }
                let o = ck.optimizer.unwrap();
                // Training-only model settings come from the configuration.
                let state = TrainState { model: model_cfg.clone(), embedding, ..ck.state };
                (AdamW::restore(&layout, o.master, o.m, o.v, o.t, threads), state, Some(ck.model_state))
            }
            None => {
                let (init, model_state) = match &cfg.init_checkpoint {
                    Some(p) => {
                        println!("initialising from {}", p);
                        let ck = Checkpoint::load(Path::new(p), false)?;
                        if !ck.state.model.same_model(&model_cfg) {
                            return Err(format!("{}: init_checkpoint has another model than the configuration", p));
                        }
                        (ck.weights, Some(ck.model_state))
                    }
                    None => (layout.init(cfg.seed), None),
                };
                let state =
                    TrainState { model: model_cfg.clone(), step: 0, position: 0, tokens: 0, data: ident, embedding };
                (AdamW::new(&layout, init, threads), state, model_state)
            }
        };
        if let Some(ms) = model_state {
            let ms = Arc::new(ms);
            let pending: Vec<_> = replicas
                .iter()
                .map(|w| {
                    let ms = ms.clone();
                    w.submit(move |r: &mut Replica<B>| r.model.set_state(&r.be, &ms))
                })
                .collect();
            for p in pending {
                p.wait().map_err(|e| format!("model state: {}", e))?;
            }
        }
        let mut data = data;
        if let Data::Contrastive { max_tokens, .. } = &mut data {
            // The local stack and head take no part in embeddings: keep them as they are.
            let (unused, max) = replicas[0].run(move |r: &mut Replica<B>| {
                (r.model.embed_unused(), EmbedPlan::max_tokens(&*r.model, r.model.max_len()))
            });
            opt.freeze(unused);
            if max == 0 {
                return Err(format!("seq_len {} is too short to embed any sequence", cfg.seq_len));
            }
            *max_tokens = max;
        }
        let params = opt.master.len();
        let muon = (cfg.optimizer.kind == OptimizerKind::Muon)
            .then(|| MuonPlan { cfg: cfg.optimizer.muon.clone(), matrices: model_cfg.hidden_matrices() });
        let opt = match cfg.optimizer.placement {
            Placement::Host => {
                let mut opt = opt;
                let muon = muon.map(|plan| HostMuon::new(&mut opt, plan)).filter(|m| !m.pieces.is_empty());
                if let Some(m) = &muon {
                    let pieces = m.pieces.clone();
                    replicas[0].run(move |r: &mut Replica<B>| r.muon = Some(MuonWorkspace::new(&r.be, &pieces)));
                }
                Optimizer::Host(opt, muon)
            }
            Placement::Device => {
                replicas[0].run(move |r: &mut Replica<B>| r.opt = Some(DeviceOptimizer::new(&r.be, opt, muon)));
                Optimizer::Device
            }
        };
        let log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out_dir.join("train.jsonl"))
            .map_err(|e| e.to_string())?;
        std::fs::write(out_dir.join("config.toml"), toml::to_string(&cfg).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let t = Trainer { cfg, model_cfg, opt, params, state, replicas, data, out_dir, log };
        t.upload_weights();
        Ok(t)
    }

    fn log_json(&mut self, v: serde_json::Value) {
        let _ = writeln!(self.log, "{}", v);
    }

    /// `(start, len)` pieces of the parameter arena.
    fn pieces(&self) -> Vec<(usize, usize)> {
        let (n, c) = (self.params, self.cfg.optimizer.chunk);
        (0..n).step_by(c).map(|s| (s, c.min(n - s))).collect()
    }

    /// Copy the master weights to every replica.
    fn upload_weights(&self) {
        match &self.opt {
            Optimizer::Host(opt, _) => {
                let mut sent = Sent::default();
                for (start, len) in self.pieces() {
                    let mut bits = sent.spare.pop().unwrap_or_default();
                    bits.resize(len, 0);
                    opt.weights_bf16(start, &mut bits);
                    sent.finish();
                    sent.start(&self.replicas, start, bits);
                }
                sent.finish();
            }
            Optimizer::Device => {
                self.replicas[0]
                    .run(|r: &mut Replica<B>| r.opt.as_ref().unwrap().weights_bf16(&r.be, r.model.weights()));
                self.copy_weights_from_first();
            }
        }
    }

    /// Copy the weights of replica 0 to every other replica, piece by piece.
    /// The values travel as f32, which holds every BF16 value exactly.
    fn copy_weights_from_first(&self) {
        let others = &self.replicas[1..];
        if others.is_empty() {
            return;
        }
        let mut spare: Vec<Vec<f32>> = Vec::new();
        let mut inflight: Inflight<f32> = None;
        for (start, len) in self.pieces() {
            let mut buf = spare.pop().unwrap_or_default();
            buf = self.replicas[0].run(move |r: &mut Replica<B>| {
                buf.resize(len, 0.0);
                r.be.read_f32(&r.model.weights().slice(start, len), &mut buf);
                buf
            });
            if let Some((b, pending)) = inflight.take() {
                pending.into_iter().for_each(|p| p.wait());
                spare.push(Arc::try_unwrap(b).unwrap_or_else(|b| (*b).clone()));
            }
            let vals = Arc::new(buf);
            let pending = others
                .iter()
                .map(|w| {
                    let vals = vals.clone();
                    w.submit(move |r: &mut Replica<B>| {
                        r.be.write(&r.model.weights().slice(start, vals.len()), Host::F32(&vals))
                    })
                })
                .collect();
            inflight = Some((vals, pending));
        }
        if let Some((_, pending)) = inflight {
            pending.into_iter().for_each(|p| p.wait());
        }
    }

    /// Add the gradients of every other replica into replica 0, in replica
    /// order (deterministic).
    fn reduce_grads(&self) {
        let _s = Profiler::host("optimizer.reduce");
        let pieces = self.pieces();
        for g in 1..self.replicas.len() {
            // Two host buffers circulate: one being read, one being added.
            let mut spare = vec![Vec::new()];
            let mut next = Some(Replica::read_grads(&self.replicas[g], pieces[0].0, pieces[0].1, Vec::new()));
            let mut adds: Vec<Pending<Vec<f32>>> = Vec::new();
            for (k, &(start, len)) in pieces.iter().enumerate() {
                let data = next.take().unwrap().wait();
                if let Some(&(s, l)) = pieces.get(k + 1) {
                    let buf = match spare.pop() {
                        Some(b) => b,
                        None => adds.remove(0).wait(),
                    };
                    next = Some(Replica::read_grads(&self.replicas[g], s, l, buf));
                }
                adds.push(self.replicas[0].submit(move |r: &mut Replica<B>| {
                    let st = r.staging(len);
                    r.be.write(&st, Host::F32(&data));
                    let dst = r.model.grads().slice(start, len);
                    r.be.add(&st, &dst);
                    data
                }));
            }
            for a in adds {
                a.wait();
            }
        }
    }

    /// Reduce the gradients, update the weights (on the host or the device)
    /// and bring them to every replica, and end the step on every replica.
    /// Returns the gradient norm, or why nothing changed.
    fn optimizer_step(&mut self, lr: f32, stats: Vec<f64>) -> Result<f64, Skip> {
        self.reduce_grads();
        let norm = self.replicas[0].run(|r: &mut Replica<B>| r.be.sum_squares(r.model.grads())).sqrt();
        let pieces = self.pieces();
        match &mut self.opt {
            Optimizer::Host(opt, muon) => {
                Self::host_update(opt, muon.as_ref(), &self.replicas, &pieces, norm, lr, &self.cfg.optimizer)?;
            }
            Optimizer::Device => {
                let _s = Profiler::host("optimizer.update");
                let cfg = self.cfg.optimizer.clone();
                self.replicas[0]
                    .run(move |r: &mut Replica<B>| {
                        let opt = r.opt.as_mut().unwrap();
                        opt.step(&r.be, r.model.grads(), r.model.weights(), norm, lr, &cfg)
                    })
                    .map_err(Skip::NonFinite)?;
                self.copy_weights_from_first();
            }
        }
        let stats = Arc::new(stats);
        let ends: Vec<_> = self
            .replicas
            .iter()
            .map(|w| {
                let stats = stats.clone();
                w.submit(move |r: &mut Replica<B>| r.model.end_step(&r.be, &stats))
            })
            .collect();
        for e in ends {
            e.wait();
        }
        Ok(norm)
    }

    /// The host optimizer's step: stream the gradients of replica 0 down
    /// piece by piece, update, and send the new weights to every replica.
    /// With Muon, its matrices are updated first (their master weights
    /// only); the AdamW pass then sends every weight.
    fn host_update(
        opt: &mut AdamW,
        muon: Option<&HostMuon>,
        replicas: &[Worker<Replica<B>>],
        pieces: &[(usize, usize)],
        norm: f64,
        lr: f32,
        cfg: &crate::config::OptimizerConfig,
    ) -> Result<(), Skip> {
        let u = opt.prepare(norm, lr, cfg).map_err(Skip::NonFinite)?;
        if let Some(muon) = muon {
            Self::host_muon(opt, muon, &replicas[0], &u);
        }
        let _s = Profiler::host("optimizer.update");
        // Buffers circulate: two for gradients (one being read while the
        // other is updated) and two for weights (one being sent).
        let mut grads_spare = vec![Vec::new()];
        let mut sent = Sent::default();
        let (s0, l0) = pieces[0];
        let mut next = opt.updates_any(s0, s0 + l0).then(|| Replica::read_grads(&replicas[0], s0, l0, Vec::new()));
        for (k, &(start, len)) in pieces.iter().enumerate() {
            let g = next.take();
            // A piece that only Muon updates needs no gradients here.
            let read = |k: usize| pieces.get(k).filter(|&&(s, l)| opt.updates_any(s, s + l)).copied();
            if let Some((s, l)) = read(k + 1) {
                next = Some(Replica::read_grads(&replicas[0], s, l, grads_spare.pop().unwrap_or_default()));
            }
            let mut bits = sent.spare.pop().unwrap_or_default();
            bits.resize(len, 0);
            match g {
                Some(g) => {
                    let g = g.wait();
                    opt.apply(&u, start, &g, &mut bits);
                    grads_spare.push(g);
                }
                None => opt.weights_bf16(start, &mut bits),
            }
            sent.finish();
            sent.start(replicas, start, bits);
        }
        sent.finish();
        Ok(())
    }

    /// Muon's part of a host step: per piece, the gradients come down, the
    /// host takes the momentum step, replica 0 orthogonalises, and the host
    /// moves the master weights. Reading the next piece and orthogonalising
    /// one piece overlap with the host's work on the others.
    fn host_muon(opt: &mut AdamW, muon: &HostMuon, first: &Worker<Replica<B>>, u: &crate::optim::Update) {
        let _s = Profiler::host("optimizer.muon");
        let ps = &muon.pieces;
        if ps.is_empty() {
            return;
        }
        let cfg = &muon.plan.cfg;
        let (mut grads_spare, mut u_spare, mut out_spare, mut rows_spare) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut next = Some(Replica::read_piece_grads(first, ps[0].clone(), Vec::new()));
        let mut running: Option<(usize, Pending<Orthogonalized>)> = None;
        for k in 0..ps.len() {
            let g = {
                let _w = Profiler::host("optimizer.muon.wait_grads");
                next.take().unwrap().wait()
            };
            if let Some(p) = ps.get(k + 1) {
                next = Some(Replica::read_piece_grads(first, p.clone(), grads_spare.pop().unwrap_or_default()));
            }
            let mut dirs: Vec<f32> = u_spare.pop().unwrap_or_default();
            dirs.resize(g.len(), 0.0);
            {
                let _w = Profiler::host("optimizer.muon.look_ahead");
                muon.look_ahead(opt, &ps[k], &g, u, &mut dirs);
            }
            grads_spare.push(g);
            let mut rows = rows_spare.pop().unwrap_or_default();
            if cfg.row_norm {
                muon.rows_in(opt, &ps[k], &mut rows);
            }
            let out = out_spare.pop().unwrap_or_default();
            let job = Replica::orthogonalize(first, cfg.clone(), ps[k].clone(), dirs, out, rows);
            if let Some((j, done)) = running.replace((k, job)) {
                let (dirs, o, rows) = {
                    let _w = Profiler::host("optimizer.muon.wait_device");
                    done.wait()
                };
                let _w = Profiler::host("optimizer.muon.descend");
                if cfg.row_norm {
                    muon.rows_out(opt, &ps[j], &rows);
                }
                muon.descend(opt, &ps[j], &o, u);
                u_spare.push(dirs);
                out_spare.push(o);
                rows_spare.push(rows);
            }
        }
        if let Some((j, done)) = running {
            let (_, o, rows) = done.wait();
            if cfg.row_norm {
                muon.rows_out(opt, &ps[j], &rows);
            }
            muon.descend(opt, &ps[j], &o, u);
        }
    }

    /// Element-wise sum of the replicas' step statistics, in replica order.
    fn sum_stats(parts: Vec<Vec<f64>>) -> Vec<f64> {
        let mut it = parts.into_iter();
        let mut total = it.next().unwrap_or_default();
        for p in it {
            assert_eq!(p.len(), total.len(), "replicas report statistics of different sizes");
            total.iter_mut().zip(p).for_each(|(t, v)| *t += v);
        }
        total
    }

    /// One language-modelling step. The outer error is an error of the run
    /// (reading data); the inner one says why the step changed nothing.
    fn language_step(&mut self, lr: f32) -> Result<Result<StepResult, Skip>, String> {
        let (mb, accum) = (self.cfg.micro_batch, self.cfg.accum());
        let Data::Language { train, .. } = &mut self.data else { unreachable!() };
        let mut batches = Vec::with_capacity(accum);
        for i in 0..accum {
            batches.push(train.batch(self.state.position + (i * mb) as u64, mb)?);
        }
        let tokens = (accum * mb * self.cfg.seq_len) as u64;
        self.state.tokens += tokens;
        let trained: f64 = batches.iter().map(|b| b.weights.iter().map(|&w| w as f64).sum::<f64>()).sum();
        if trained == 0.0 {
            return Ok(Err(Skip::NoTokens));
        }
        let t0 = Instant::now();
        // The loss is a mean over the trained tokens of the whole step.
        let scale = (1.0 / trained) as f32;
        for b in batches.iter_mut() {
            b.weights.iter_mut().for_each(|w| *w *= scale);
        }
        let n = self.replicas.len();
        let mut shares: Vec<Vec<Batch>> = (0..n).map(|_| Vec::new()).collect();
        for (i, b) in batches.into_iter().enumerate() {
            shares[i % n].push(b);
        }
        let pending: Vec<_> = self
            .replicas
            .iter()
            .zip(shares)
            .map(|(w, share)| {
                w.submit(move |r: &mut Replica<B>| {
                    r.model.zero_grads(&r.be);
                    r.model.begin_step(accum);
                    let mut loss = 0.0f64;
                    for b in &share {
                        r.model.forward(&r.be, b, true);
                        let l = r.model.losses(&r.be);
                        loss += l.iter().zip(&b.weights).map(|(l, w)| *l as f64 * *w as f64).sum::<f64>();
                        r.model.backward(&r.be);
                    }
                    // Device work is asynchronous: wait for it before taking the time.
                    r.be.sync();
                    (loss, r.model.step_stats())
                })
            })
            .collect();
        let (mut loss, mut stats) = (0.0f64, Vec::new());
        for p in pending {
            let (l, s) = p.wait();
            loss += l;
            stats.push(s);
        }
        let compute = t0.elapsed().as_secs_f64();
        Ok(self.optimizer_step(lr, Self::sum_stats(stats)).map(|grad_norm| StepResult {
            loss,
            accuracy: None,
            grad_norm,
            compute,
            tokens,
            truncated: 0,
        }))
    }

    /// Embed every sequence of `batch` without gradients, the micro-batches
    /// shared among the replicas. Returns the plan and the embeddings.
    fn embed_batch(&self, batch: &GroupBatch, pooling: crate::arch::Pooling) -> (EmbedPlan, Vec<f32>, usize) {
        let need_len = {
            let seqs: Vec<usize> = batch.seqs.iter().map(|s| s.len()).collect();
            self.replicas[0]
                .run(move |r: &mut Replica<B>| -> Vec<usize> { seqs.iter().map(|&n| r.model.embed_len(n)).collect() })
        };
        let unit = self.model_cfg.seq_multiple();
        let plan = EmbedPlan::new(&need_len, self.cfg.micro_batch, unit, self.cfg.seq_len);
        let n = self.replicas.len();
        let seqs = Arc::new(batch.seqs.clone());
        let pending: Vec<_> = (0..n)
            .map(|i| {
                let mine: Vec<(Vec<usize>, usize)> = plan.batches.iter().skip(i).step_by(n).cloned().collect();
                let seqs = seqs.clone();
                self.replicas[i].submit(move |r: &mut Replica<B>| {
                    let d = r.model.embedding_dim();
                    (EmbedPlan::run(&r.be, &mut *r.model, &seqs, &mine, pooling), d)
                })
            })
            .collect();
        let mut parts: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut d = 0;
        for p in pending {
            let (part, dim) = p.wait();
            parts.push(part);
            d = dim;
        }
        // Back to plan order: batch j ran on replica j % n as its (j / n)-th.
        let ordered: Vec<Vec<f32>> =
            (0..plan.batches.len()).map(|j| std::mem::take(&mut parts[j % n][j / n])).collect();
        let emb = plan.assemble(&ordered, batch.seqs.len(), d);
        (plan, emb, d)
    }

    /// One contrastive step (errors as in [`Self::language_step`]).
    fn contrastive_step(&mut self, lr: f32) -> Result<Result<StepResult, Skip>, String> {
        let Data::Contrastive { train, cfg, max_tokens, .. } = &mut self.data else { unreachable!() };
        let (cfg, max_tokens) = (cfg.clone(), *max_tokens);
        let groups: Vec<Group> =
            (0..cfg.groups as u64).map(|i| train.group(self.state.position + i)).collect::<Result<_, _>>()?;
        let batch = GroupBatch::new(groups, max_tokens)?;
        self.state.tokens += batch.tokens();
        let t0 = Instant::now();
        let (plan, emb, d) = self.embed_batch(&batch, cfg.pooling);
        let r = InfoNce::compute(&emb, d, &batch.rows, cfg.temperature as f64, cfg.symmetric);
        // Second pass: each micro-batch again, with the gradient of its embeddings.
        let n = self.replicas.len();
        let micro = plan.batches.len();
        let (seqs, grad) = (Arc::new(batch.seqs.clone()), Arc::new(r.grad));
        let pending: Vec<_> = (0..n)
            .map(|i| {
                let mine: Vec<(Vec<usize>, usize)> = plan.batches.iter().skip(i).step_by(n).cloned().collect();
                let (seqs, grad) = (seqs.clone(), grad.clone());
                let pooling = cfg.pooling;
                self.replicas[i].submit(move |r: &mut Replica<B>| {
                    r.model.zero_grads(&r.be);
                    r.model.begin_step(micro);
                    for (idx, len) in &mine {
                        let b: Vec<Vec<u16>> = idx.iter().map(|&i| seqs[i].clone()).collect();
                        r.model.embed_forward(&r.be, &b, *len, pooling, true);
                        let g: Vec<f32> = idx.iter().flat_map(|&i| grad[i * d..(i + 1) * d].iter().copied()).collect();
                        r.model.embed_backward(&r.be, &g);
                    }
                    r.be.sync();
                    r.model.step_stats()
                })
            })
            .collect();
        let stats: Vec<Vec<f64>> = pending.into_iter().map(|p| p.wait()).collect();
        let compute = t0.elapsed().as_secs_f64();
        Ok(self.optimizer_step(lr, Self::sum_stats(stats)).map(|grad_norm| StepResult {
            loss: r.loss,
            accuracy: Some(r.accuracy),
            grad_norm,
            compute,
            tokens: batch.tokens(),
            truncated: batch.truncated,
        }))
    }

    pub fn save(&mut self) -> Result<PathBuf, String> {
        let model_state = self.replicas[0].run(|r: &mut Replica<B>| r.model.state(&r.be));
        let layout = self.model_cfg.layout();
        let downloaded;
        let (master, m, v, t): (&[f32], &[f32], &[f32], u64) = match &self.opt {
            Optimizer::Host(o, _) => (&o.master, &o.m, &o.v, o.t),
            Optimizer::Device => {
                downloaded = self.replicas[0].run(|r: &mut Replica<B>| r.opt.as_ref().unwrap().download(&r.be));
                (&downloaded.0, &downloaded.1, &downloaded.2, downloaded.3)
            }
        };
        Checkpoint::save(&self.out_dir, &layout, &self.state, master, m, v, t, &model_state, self.cfg.checkpoint_keep)
    }

    /// The f32 master weights.
    pub fn master_weights(&self) -> Vec<f32> {
        match &self.opt {
            Optimizer::Host(o, _) => o.master.clone(),
            Optimizer::Device => {
                self.replicas[0].run(|r: &mut Replica<B>| r.opt.as_ref().unwrap().download_master(&r.be))
            }
        }
    }

    /// Run until `cfg.steps`.
    pub fn run(&mut self) -> Result<(), String> {
        let (total, active) = self.model_cfg.parameter_counts();
        let names: Vec<String> = self.replicas.iter().map(|w| w.run(|r: &mut Replica<B>| r.be.name())).collect();
        println!(
            "model {}: {:.1}M parameters ({:.1}M active per token); {} {} per step; devices {}",
            self.model_cfg.name(),
            total as f64 / 1e6,
            active as f64 / 1e6,
            self.cfg.units_per_step(),
            if self.cfg.contrastive.is_some() { "groups" } else { "windows" },
            names.join(", ")
        );
        for (i, w) in self.replicas.iter().enumerate() {
            if let Some((free, all)) = w.run(|r: &mut Replica<B>| r.be.memory_info()) {
                println!("device {} memory: {:.2} GB free of {:.2} GB", names[i], free as f64 / 1e9, all as f64 / 1e9);
            }
        }
        match &self.data {
            Data::Language { train, .. } => {
                println!("training data: {} tokens, {} windows", train.ds.tokens(), train.ds.windows());
                if !self.cfg.accum().is_multiple_of(self.replicas.len()) {
                    println!(
                        "note: grad_accum {} is not a multiple of the {} devices; some devices idle part of each step",
                        self.cfg.accum(),
                        self.replicas.len()
                    );
                }
            }
            Data::Contrastive { train, max_tokens, .. } => {
                println!("training data: {} groups; sequences are cut to {} tokens", train.ds.groups(), max_tokens);
            }
        }
        let run_start = Instant::now();
        let start_step = self.state.step;
        let mut bad_steps = 0usize;
        // The checkpoint this run resumed from (if any) is already on disk.
        let mut saved_step = (self.state.step > 0).then_some(self.state.step);
        while self.state.step < self.cfg.steps {
            let t0 = Instant::now();
            let step = self.state.step;
            let lr = self.cfg.schedule.lr_at(step, self.cfg.steps);
            let outcome = match self.data {
                Data::Language { .. } => self.language_step(lr)?,
                Data::Contrastive { .. } => self.contrastive_step(lr)?,
            };
            self.state.step += 1;
            self.state.position += self.cfg.units_per_step() as u64;
            let dt = t0.elapsed().as_secs_f64();
            match outcome {
                Ok(r) => {
                    bad_steps = 0;
                    if self.state.step.is_multiple_of(self.cfg.log_every) || self.state.step == self.cfg.steps {
                        let done = (self.state.step - start_step) as f64;
                        let eta = run_start.elapsed().as_secs_f64() / done * (self.cfg.steps - self.state.step) as f64;
                        self.log_step(lr, &r, dt, eta);
                    }
                }
                Err(skip) => {
                    // The step changed no weights or optimizer state; its data is skipped.
                    let why = skip.to_string();
                    eprintln!("step {}: skipped: {}", step + 1, why);
                    self.log_json(serde_json::json!({ "step": step + 1, "skipped": why }));
                    if let Skip::NonFinite(_) = skip {
                        bad_steps += 1;
                        if bad_steps >= self.cfg.max_bad_steps {
                            return Err(format!(
                                "{} consecutive steps had non-finite gradients; the run has diverged \
                                 (resume from an earlier checkpoint with a lower learning rate)",
                                bad_steps
                            ));
                        }
                    }
                }
            }
            if self.cfg.eval_every > 0 && self.state.step.is_multiple_of(self.cfg.eval_every) {
                self.evaluate()?;
            }
            if self.cfg.checkpoint_every > 0 && self.state.step.is_multiple_of(self.cfg.checkpoint_every) {
                let p = self.save()?;
                saved_step = Some(self.state.step);
                println!("saved {}", p.display());
            }
        }
        if saved_step != Some(self.state.step) {
            let p = self.save()?;
            println!("saved {}", p.display());
        }
        Ok(())
    }

    fn log_step(&mut self, lr: f32, r: &StepResult, dt: f64, eta: f64) {
        let tps = r.tokens as f64 / dt;
        let opt_share = 100.0 * (dt - r.compute) / dt;
        let mut v = serde_json::json!({
            "step": self.state.step, "loss": r.loss, "lr": lr, "grad_norm": r.grad_norm,
            "tokens": self.state.tokens, "tokens_per_s": tps, "step_s": dt, "compute_s": r.compute,
        });
        match r.accuracy {
            None => {
                let passes = self.cfg.passes();
                let tflops = tps * self.model_cfg.train_flops_per_token(self.cfg.seq_len, &passes) / 1e12;
                println!(
                    "step {:>7} loss {:.4} ({:.3} bits/token) lr {:.2e} gnorm {:.3} {:.0} tok/s {:.1} TFLOPS opt {:.0}% eta {:.1}h",
                    self.state.step,
                    r.loss,
                    r.loss / std::f64::consts::LN_2,
                    lr,
                    r.grad_norm,
                    tps,
                    tflops,
                    opt_share,
                    eta / 3600.0
                );
                v["tflops"] = serde_json::json!(tflops);
            }
            Some(acc) => {
                println!(
                    "step {:>7} loss {:.4} accuracy {:.3} lr {:.2e} gnorm {:.3} {:.0} tok/s opt {:.0}% eta {:.1}h{}",
                    self.state.step,
                    r.loss,
                    acc,
                    lr,
                    r.grad_norm,
                    tps,
                    opt_share,
                    eta / 3600.0,
                    if r.truncated > 0 { format!(" ({} sequences cut)", r.truncated) } else { String::new() }
                );
                v["accuracy"] = serde_json::json!(acc);
                v["truncated"] = serde_json::json!(r.truncated);
            }
        }
        let (line, fields) = self.replicas[0].run(|r: &mut Replica<B>| r.model.report());
        if !line.is_empty() {
            println!("  {}", line);
        }
        let prof = Profiler::take();
        if !prof.is_empty() {
            let total: f64 = prof.iter().map(|p| p.1).sum();
            for (name, t, n) in &prof {
                println!("  {:<22} {:>8.3}s {:>5.1}% ({} calls)", name, t, 100.0 * t / total, n);
            }
        }
        v.as_object_mut().unwrap().extend(fields);
        self.log_json(v);
    }

    pub fn evaluate(&mut self) -> Result<(), String> {
        let step = self.state.step;
        let v = match &mut self.data {
            Data::Language { val, .. } => {
                let Some(mut loader) = val.take() else { return Ok(()) };
                let n =
                    if self.cfg.eval_sequences == 0 { loader.ds.windows() as usize } else { self.cfg.eval_sequences };
                let (report, loader) = self.replicas[0].run(move |r: &mut Replica<B>| {
                    let rep = Evaluator::run(&r.be, &mut *r.model, &mut loader, n);
                    (rep, loader)
                });
                if let Data::Language { val, .. } = &mut self.data {
                    *val = Some(loader);
                }
                let report = report?;
                println!("eval step {}: {}", step, report.summary());
                report.to_json()
            }
            Data::Contrastive { val, cfg, max_tokens, .. } => {
                let Some(loader) = val.as_mut() else { return Ok(()) };
                let all = loader.ds.groups();
                let n = if self.cfg.eval_sequences == 0 { all } else { (self.cfg.eval_sequences as u64).min(all) };
                let (cfg, max_tokens) = (cfg.clone(), *max_tokens);
                let mut chunks = Vec::new();
                for (a, b) in eval_batches(n, cfg.groups) {
                    let groups: Vec<Group> = (a..b).map(|i| loader.group(i)).collect::<Result<_, _>>()?;
                    chunks.push(GroupBatch::new(groups, max_tokens)?);
                }
                let (mut loss, mut correct, mut count) = (0.0f64, 0.0f64, 0usize);
                for b in &chunks {
                    if b.rows.len() < 2 {
                        continue;
                    }
                    let (_, emb, d) = self.embed_batch(b, cfg.pooling);
                    let r = InfoNce::compute(&emb, d, &b.rows, cfg.temperature as f64, cfg.symmetric);
                    loss += r.loss * b.rows.len() as f64;
                    correct += r.accuracy * b.rows.len() as f64;
                    count += b.rows.len();
                }
                let (loss, acc) = (loss / count.max(1) as f64, correct / count.max(1) as f64);
                println!("eval step {}: loss {:.4} accuracy {:.3} over {} groups", step, loss, acc, count);
                serde_json::json!({ "loss": loss, "accuracy": acc, "groups": count })
            }
        };
        let mut v = v;
        v["step"] = serde_json::json!(step);
        self.log_json(serde_json::json!({ "eval": v }));
        Ok(())
    }

    pub fn out_dir(&self) -> &Path {
        &self.out_dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_batches_never_leave_a_lone_group() {
        assert_eq!(eval_batches(10, 4), vec![(0, 4), (4, 8), (8, 10)]);
        assert_eq!(eval_batches(9, 4), vec![(0, 4), (4, 9)]);
        assert_eq!(eval_batches(1, 4), vec![(0, 1)]);
        assert_eq!(eval_batches(5, 1), vec![(0, 2), (2, 5)]);
        assert!(eval_batches(0, 4).is_empty());
    }
}
