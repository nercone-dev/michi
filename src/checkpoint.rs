//! Checkpoints and the safetensors format.
//!
//! A checkpoint is a directory:
//!
//! - `model.safetensors`: BF16 weights by name, plus the model's F32
//!   non-trained state (for MArch 1, the router biases `<layer>.moe.bias`),
//!   and the model configuration as metadata (`michi_model`; for embedding
//!   models also `michi_embedding`, the pooling). This file alone is enough
//!   for inference and is the file to publish.
//! - `optimizer.safetensors`: F32 master weights and AdamW moments over the
//!   whole parameter arena (`master`, `m`, `v`). Absent from checkpoints
//!   written by [`Checkpoint::save_model`] (such as `michi grow` output),
//!   which can start a run but not be resumed.
//! - `state.json`: model configuration, step counters and data position.
//!
//! Checkpoints are written to `<name>.tmp` and renamed when complete, and
//! `latest` names the newest complete one, so an interrupted save never
//! replaces a good checkpoint.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::arch::params::ParamLayout;
use crate::arch::{ModelConfig, Pooling};
use crate::util::Bf16;

/// Element type in a safetensors file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StDType {
    F32,
    BF16,
}

impl StDType {
    fn name(self) -> &'static str {
        match self {
            StDType::F32 => "F32",
            StDType::BF16 => "BF16",
        }
    }

    fn size(self) -> usize {
        match self {
            StDType::F32 => 4,
            StDType::BF16 => 2,
        }
    }
}

/// Tensor data to write.
pub enum StData<'a> {
    F32(&'a [f32]),
    /// Values converted to BF16 while writing.
    F32AsBF16(&'a [f32]),
}

impl StData<'_> {
    fn len(&self) -> usize {
        match self {
            StData::F32(s) | StData::F32AsBF16(s) => s.len(),
        }
    }

    fn dtype(&self) -> StDType {
        match self {
            StData::F32(_) => StDType::F32,
            StData::F32AsBF16(_) => StDType::BF16,
        }
    }
}

/// The header of a safetensors file.
pub struct SafeHeader {
    pub tensors: BTreeMap<String, StTensor>,
    pub metadata: BTreeMap<String, String>,
    /// File offset of the data section.
    pub data_start: u64,
}

/// Optimizer state stored in a checkpoint.
pub struct OptimizerState {
    pub master: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// AdamW steps taken.
    pub t: u64,
}

/// Minimal safetensors writer and reader
/// (<https://github.com/huggingface/safetensors>).
pub struct SafeTensors;

#[derive(Debug, Clone)]
pub struct StTensor {
    pub dtype: StDType,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

impl SafeTensors {
    pub fn write(
        path: &Path,
        tensors: &[(String, Vec<usize>, StData)],
        metadata: &BTreeMap<String, String>,
    ) -> Result<(), String> {
        let err = |e: std::io::Error| format!("{}: {}", path.display(), e);
        let mut header = serde_json::Map::new();
        if !metadata.is_empty() {
            header.insert("__metadata__".into(), serde_json::to_value(metadata).unwrap());
        }
        let mut offset = 0u64;
        for (name, shape, data) in tensors {
            if header.contains_key(name) || name == "__metadata__" {
                return Err(format!("{}: duplicate tensor name {}", path.display(), name));
            }
            assert_eq!(shape.iter().product::<usize>(), data.len(), "{}: shape does not match data", name);
            let bytes = (data.len() * data.dtype().size()) as u64;
            header.insert(
                name.clone(),
                serde_json::json!({ "dtype": data.dtype().name(), "shape": shape, "data_offsets": [offset, offset + bytes] }),
            );
            offset += bytes;
        }
        let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut f = BufWriter::with_capacity(8 << 20, File::create(path).map_err(err)?);
        f.write_all(&(h.len() as u64).to_le_bytes()).map_err(err)?;
        f.write_all(&h).map_err(err)?;
        let mut buf = Vec::with_capacity(1 << 20);
        for (_, _, data) in tensors {
            match data {
                StData::F32(s) => {
                    for c in s.chunks(1 << 18) {
                        buf.clear();
                        c.iter().for_each(|v| buf.extend_from_slice(&v.to_le_bytes()));
                        f.write_all(&buf).map_err(err)?;
                    }
                }
                StData::F32AsBF16(s) => {
                    for c in s.chunks(1 << 18) {
                        buf.clear();
                        c.iter().for_each(|v| buf.extend_from_slice(&Bf16::from_f32(*v).to_le_bytes()));
                        f.write_all(&buf).map_err(err)?;
                    }
                }
            }
        }
        let file = f.into_inner().map_err(|e| err(e.into_error()))?;
        file.sync_all().map_err(err)?;
        Ok(())
    }

    /// Read the header: tensors by name, and the metadata.
    pub fn header(path: &Path) -> Result<SafeHeader, String> {
        let err = |m: String| format!("{}: {}", path.display(), m);
        let mut f = File::open(path).map_err(|e| err(e.to_string()))?;
        let mut len = [0u8; 8];
        f.read_exact(&mut len).map_err(|e| err(e.to_string()))?;
        let len = u64::from_le_bytes(len);
        if len > 100 << 20 {
            return Err(err("header too large".into()));
        }
        let mut h = vec![0u8; len as usize];
        f.read_exact(&mut h).map_err(|e| err(e.to_string()))?;
        let v: serde_json::Value = serde_json::from_slice(&h).map_err(|e| err(e.to_string()))?;
        let obj = v.as_object().ok_or_else(|| err("header is not an object".into()))?;
        let mut tensors = BTreeMap::new();
        let mut meta = BTreeMap::new();
        for (k, t) in obj {
            if k == "__metadata__" {
                meta = serde_json::from_value(t.clone()).map_err(|e| err(e.to_string()))?;
                continue;
            }
            let dtype = match t["dtype"].as_str() {
                Some("F32") => StDType::F32,
                Some("BF16") => StDType::BF16,
                other => return Err(err(format!("{}: unsupported dtype {:?}", k, other))),
            };
            let shape: Vec<usize> = serde_json::from_value(t["shape"].clone()).map_err(|e| err(e.to_string()))?;
            let off: [u64; 2] = serde_json::from_value(t["data_offsets"].clone()).map_err(|e| err(e.to_string()))?;
            let numel: usize = shape.iter().product();
            if off[1] < off[0] || off[1] - off[0] != (numel * dtype.size()) as u64 {
                return Err(err(format!("{}: data size does not match its shape", k)));
            }
            tensors.insert(k.clone(), StTensor { dtype, shape, start: off[0], end: off[1] });
        }
        Ok(SafeHeader { tensors, metadata: meta, data_start: 8 + len })
    }

    /// Read one tensor as f32.
    pub fn read_f32(path: &Path, t: &StTensor, data_start: u64, out: &mut [f32]) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        let n = out.len();
        assert_eq!(n, t.shape.iter().product::<usize>());
        let f = File::open(path).map_err(|e| format!("{}: {}", path.display(), e))?;
        let size = t.dtype.size();
        let mut buf = vec![0u8; (1usize << 20) * size];
        let mut done = 0usize;
        while done < n {
            let take = (n - done).min(1 << 20);
            let bytes = &mut buf[..take * size];
            f.read_exact_at(bytes, data_start + t.start + (done * size) as u64)
                .map_err(|e| format!("{}: {}", path.display(), e))?;
            for (i, c) in bytes.chunks_exact(size).enumerate() {
                out[done + i] = match t.dtype {
                    StDType::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    StDType::BF16 => Bf16::to_f32(u16::from_le_bytes([c[0], c[1]])),
                };
            }
            done += take;
        }
        Ok(())
    }
}

/// Counters saved with a checkpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainState {
    pub model: ModelConfig,
    /// Optimizer steps completed.
    pub step: u64,
    /// Position in the training order: windows (language modelling) or
    /// groups (contrastive training) consumed.
    #[serde(alias = "windows")]
    pub position: u64,
    /// Tokens consumed.
    pub tokens: u64,
    /// What `position` refers to.
    pub data: DataIdentity,
    /// The pooling of an embedding model (contrastive training).
    #[serde(default)]
    pub embedding: Option<Pooling>,
}

/// The settings that fix the training order. A run can only be resumed with
/// the same values, or `position` would point elsewhere.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataIdentity {
    /// `language` or `contrastive`.
    #[serde(default = "DataIdentity::language")]
    pub objective: String,
    /// Tokens per training sequence.
    pub seq_len: usize,
    pub seed: u64,
    /// `(file name, token or group count)` of every training shard, in order.
    pub shards: Vec<(String, u64)>,
}

impl DataIdentity {
    /// Describe the first difference from `other`, if any.
    fn language() -> String {
        "language".to_string()
    }

    pub fn mismatch(&self, other: &DataIdentity) -> Option<String> {
        if self.objective != other.objective {
            return Some(format!("the objective was {}, now {}", self.objective, other.objective));
        }
        if self.seq_len != other.seq_len {
            return Some(format!("seq_len was {}, now {}", self.seq_len, other.seq_len));
        }
        if self.seed != other.seed {
            return Some(format!("seed was {}, now {}", self.seed, other.seed));
        }
        if self.shards != other.shards {
            return Some("the set of training shards (names or sizes) changed".to_string());
        }
        None
    }
}

/// A loaded checkpoint.
pub struct Checkpoint {
    pub state: TrainState,
    /// The weights (empty when loaded with the optimizer state, whose master
    /// weights hold them in full precision).
    pub weights: Vec<f32>,
    /// The model's non-trained state tensors by name.
    pub model_state: Vec<(String, Vec<f32>)>,
    /// Present when loaded with the optimizer state.
    pub optimizer: Option<OptimizerState>,
}

impl Checkpoint {
    /// Write a checkpoint named `step-<step>` under `dir` and point `latest`
    /// at it; then keep only the newest `keep` checkpoints.
    #[allow(clippy::too_many_arguments)]
    pub fn save(
        dir: &Path,
        layout: &ParamLayout,
        state: &TrainState,
        master: &[f32],
        m: &[f32],
        v: &[f32],
        adam_t: u64,
        model_state: &[(String, Vec<f32>)],
        keep: usize,
    ) -> Result<PathBuf, String> {
        Self::store(dir, layout, state, master, Some((m, v, adam_t)), model_state, keep)
    }

    /// Write a checkpoint without optimizer state (weights, model state and
    /// `state.json`), as [`Self::save`] does. It can start a run
    /// (`init_checkpoint`) or serve inference, but not be resumed.
    pub fn save_model(
        dir: &Path,
        layout: &ParamLayout,
        state: &TrainState,
        weights: &[f32],
        model_state: &[(String, Vec<f32>)],
    ) -> Result<PathBuf, String> {
        Self::store(dir, layout, state, weights, None, model_state, 1)
    }

    fn store(
        dir: &Path,
        layout: &ParamLayout,
        state: &TrainState,
        master: &[f32],
        optimizer: Option<(&[f32], &[f32], u64)>,
        model_state: &[(String, Vec<f32>)],
        keep: usize,
    ) -> Result<PathBuf, String> {
        let name = format!("step-{:08}", state.step);
        let tmp = dir.join(format!("{}.tmp", name));
        let fin = dir.join(&name);
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(|e| format!("{}: {}", tmp.display(), e))?;
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        meta.insert("michi_model".to_string(), serde_json::to_string(&state.model).unwrap());
        if let Some(p) = state.embedding {
            meta.insert("michi_embedding".to_string(), serde_json::json!({ "pooling": p }).to_string());
        }
        // F32 tensors first, so that every tensor is aligned to its element size.
        let mut tensors: Vec<(String, Vec<usize>, StData)> =
            model_state.iter().map(|(name, b)| (name.clone(), vec![b.len()], StData::F32(b))).collect();
        tensors.extend(
            layout
                .entries
                .iter()
                .map(|e| (e.name.clone(), e.shape.clone(), StData::F32AsBF16(&master[e.offset..e.offset + e.numel()]))),
        );
        SafeTensors::write(&tmp.join("model.safetensors"), &tensors, &meta)?;
        if let Some((m, v, adam_t)) = optimizer {
            let n = master.len();
            let mut om = BTreeMap::new();
            om.insert("adam_step".to_string(), adam_t.to_string());
            SafeTensors::write(
                &tmp.join("optimizer.safetensors"),
                &[
                    ("master".into(), vec![n], StData::F32(master)),
                    ("m".into(), vec![n], StData::F32(m)),
                    ("v".into(), vec![n], StData::F32(v)),
                ],
                &om,
            )?;
        }
        let json = serde_json::to_string_pretty(state).unwrap();
        Self::write_synced(&tmp.join("state.json"), json.as_bytes())?;
        Self::sync_dir(&tmp)?;
        // Replacing a checkpoint of the same step: move the old one aside
        // first, so that a complete copy exists at every moment.
        let old = dir.join(format!("{}.old", name));
        let replaced = fin.exists();
        if replaced {
            let _ = std::fs::remove_dir_all(&old);
            std::fs::rename(&fin, &old).map_err(|e| format!("{}: {}", fin.display(), e))?;
        }
        std::fs::rename(&tmp, &fin).map_err(|e| format!("{}: {}", fin.display(), e))?;
        let latest_tmp = dir.join("latest.tmp");
        Self::write_synced(&latest_tmp, name.as_bytes())?;
        std::fs::rename(&latest_tmp, dir.join("latest")).map_err(|e| e.to_string())?;
        Self::sync_dir(dir)?;
        if replaced {
            std::fs::remove_dir_all(&old).map_err(|e| e.to_string())?;
        }
        Self::prune(dir, keep, state.step)?;
        Ok(fin)
    }

    fn write_synced(path: &Path, data: &[u8]) -> Result<(), String> {
        let err = |e: std::io::Error| format!("{}: {}", path.display(), e);
        let mut f = File::create(path).map_err(err)?;
        f.write_all(data).map_err(err)?;
        f.sync_all().map_err(err)
    }

    /// Make renames inside `dir` durable.
    fn sync_dir(dir: &Path) -> Result<(), String> {
        File::open(dir).and_then(|f| f.sync_all()).map_err(|e| format!("{}: {}", dir.display(), e))
    }

    /// Step numbers of the complete checkpoints in `dir`, ascending.
    pub fn steps(dir: &Path) -> Vec<u64> {
        let mut steps: Vec<u64> = std::fs::read_dir(dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter(|e| e.path().join("state.json").exists())
                    .filter_map(|e| e.file_name().to_str()?.strip_prefix("step-")?.parse().ok())
                    .collect()
            })
            .unwrap_or_default();
        steps.sort();
        steps
    }

    /// Delete all but the `keep` newest checkpoints, never `current`.
    fn prune(dir: &Path, keep: usize, current: u64) -> Result<(), String> {
        let steps = Self::steps(dir);
        let keep = keep.max(1);
        if steps.len() > keep {
            for &st in &steps[..steps.len() - keep] {
                if st != current {
                    std::fs::remove_dir_all(dir.join(format!("step-{:08}", st))).map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }

    /// The checkpoint `latest` points to in `dir`, if any.
    pub fn latest(dir: &Path) -> Option<PathBuf> {
        let name = std::fs::read_to_string(dir.join("latest")).ok()?;
        let p = dir.join(name.trim());
        p.join("state.json").exists().then_some(p)
    }

    /// The checkpoint a path names: a checkpoint directory, a
    /// `model.safetensors` file, a `latest` file, or a run directory (its
    /// `latest` checkpoint).
    pub fn resolve(path: &Path) -> Result<PathBuf, String> {
        if path.is_dir() && !path.join("model.safetensors").exists() {
            return Self::latest(path)
                .ok_or_else(|| format!("{}: no checkpoint (and no valid `latest`)", path.display()));
        }
        if path.file_name().is_some_and(|n| n == "latest") {
            let dir = path.parent().unwrap_or(Path::new("."));
            return Self::latest(dir).ok_or_else(|| format!("{}: points to no complete checkpoint", path.display()));
        }
        Ok(path.to_path_buf())
    }

    /// Read only the model configuration of a checkpoint (see [`Self::resolve`]).
    pub fn model_config(path: &Path) -> Result<ModelConfig, String> {
        let path = &Self::resolve(path)?;
        let file = if path.is_dir() { path.join("model.safetensors") } else { path.to_path_buf() };
        let meta = SafeTensors::header(&file)?.metadata;
        let json = meta.get("michi_model").ok_or_else(|| format!("{}: no michi_model metadata", file.display()))?;
        serde_json::from_str(json).map_err(|e| {
            format!(
                "{}: cannot read the model configuration (written by an older version of michi, or for an unknown architecture?): {}",
                file.display(),
                e
            )
        })
    }

    /// The F32 master weights of a checkpoint directory (`path` as for
    /// [`Self::resolve`]), without the AdamW moments; `None` when it has no
    /// optimizer state.
    pub fn master_weights(path: &Path, total: usize) -> Result<Option<Vec<f32>>, String> {
        let path = Self::resolve(path)?;
        let of = path.join("optimizer.safetensors");
        if !path.is_dir() || !of.exists() {
            return Ok(None);
        }
        let h = SafeTensors::header(&of)?;
        let t = h.tensors.get("master").ok_or_else(|| format!("{}: missing master", of.display()))?;
        if t.shape != [total] {
            return Err(format!("{}: master has the wrong size", of.display()));
        }
        let mut v = vec![0.0f32; total];
        SafeTensors::read_f32(&of, t, h.data_start, &mut v)?;
        Ok(Some(v))
    }

    /// Load a checkpoint directory (or a bare `model.safetensors` for
    /// inference). With `optimizer`, load the optimizer state instead of the
    /// BF16 weights (`weights` stays empty).
    pub fn load(path: &Path, optimizer: bool) -> Result<Checkpoint, String> {
        let path = &Self::resolve(path)?;
        let file = if path.is_dir() { path.join("model.safetensors") } else { path.to_path_buf() };
        let cfg = Self::model_config(path)?;
        cfg.validate()?;
        let layout = cfg.layout();
        let SafeHeader { tensors, data_start: data, metadata } = SafeTensors::header(&file)?;
        let mut weights = if optimizer { Vec::new() } else { vec![0.0f32; layout.total] };
        for e in &layout.entries {
            let t = tensors.get(&e.name).ok_or_else(|| format!("{}: missing tensor {}", file.display(), e.name))?;
            if t.shape != e.shape {
                return Err(format!("{}: {} has shape {:?}, expected {:?}", file.display(), e.name, t.shape, e.shape));
            }
            if !optimizer {
                SafeTensors::read_f32(&file, t, data, &mut weights[e.offset..e.offset + e.numel()])?;
            }
        }
        let embedding = match metadata.get("michi_embedding") {
            Some(j) => {
                #[derive(Deserialize)]
                struct E {
                    pooling: Pooling,
                }
                let e: E =
                    serde_json::from_str(j).map_err(|e| format!("{}: michi_embedding: {}", file.display(), e))?;
                Some(e.pooling)
            }
            None => None,
        };
        // Every other tensor is model state; the model checks the names.
        let mut model_state = Vec::new();
        for (name, t) in &tensors {
            if layout.entries.iter().any(|e| &e.name == name) {
                continue;
            }
            if t.dtype != StDType::F32 || t.shape.len() != 1 {
                return Err(format!("{}: unexpected tensor {}", file.display(), name));
            }
            let mut b = vec![0.0; t.shape[0]];
            SafeTensors::read_f32(&file, t, data, &mut b)?;
            model_state.push((name.clone(), b));
        }
        let mut state = if path.is_dir() && path.join("state.json").exists() {
            let s = std::fs::read_to_string(path.join("state.json")).map_err(|e| e.to_string())?;
            serde_json::from_str(&s).map_err(|e| format!("state.json: {}", e))?
        } else {
            TrainState {
                model: cfg.clone(),
                step: 0,
                position: 0,
                tokens: 0,
                data: DataIdentity { objective: DataIdentity::language(), seq_len: 0, seed: 0, shards: vec![] },
                embedding: None,
            }
        };
        // The model file is what is published; its metadata decides.
        state.embedding = embedding;
        if !state.model.same_model(&cfg) {
            return Err(format!("{}: state.json and model.safetensors disagree on the model", path.display()));
        }
        let optimizer = if optimizer {
            let of = path.join("optimizer.safetensors");
            let SafeHeader { tensors: ot, metadata: ometa, data_start: odata } = SafeTensors::header(&of)?;
            let read = |name: &str| -> Result<Vec<f32>, String> {
                let t = ot.get(name).ok_or_else(|| format!("{}: missing {}", of.display(), name))?;
                if t.shape != [layout.total] {
                    return Err(format!("{}: {} has the wrong size", of.display(), name));
                }
                let mut v = vec![0.0f32; layout.total];
                SafeTensors::read_f32(&of, t, odata, &mut v)?;
                Ok(v)
            };
            let (master, m, v) = (read("master")?, read("m")?, read("v")?);
            let t = ometa.get("adam_step").and_then(|s| s.parse().ok()).ok_or("optimizer: missing adam_step")?;
            Some(OptimizerState { master, m, v, t })
        } else {
            None
        };
        Ok(Checkpoint { state, weights, model_state, optimizer })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_and_load_round_trip() {
        let dir = std::env::temp_dir().join(format!("michi-ckpt-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = crate::arch::Arch::MArch1.preset("tiny").unwrap();
        let layout = cfg.layout();
        let master = layout.init(3);
        let m: Vec<f32> = master.iter().map(|x| x * 0.5).collect();
        let v: Vec<f32> = master.iter().map(|x| x * x).collect();
        let biases = vec![("global.layers.1.moe.bias".to_string(), vec![0.25, -0.5, 0.0, 1.0])];
        for step in 1..=3 {
            let data = DataIdentity {
                objective: "language".into(),
                seq_len: 24,
                seed: 1,
                shards: vec![("a.mtok".into(), 100)],
            };
            let state =
                TrainState { model: cfg.clone(), step, position: 10 * step, tokens: 100 * step, data, embedding: None };
            Checkpoint::save(&dir, &layout, &state, &master, &m, &v, step, &biases, 2).unwrap();
        }
        // Saving the same step again replaces it in place.
        let data =
            DataIdentity { objective: "language".into(), seq_len: 24, seed: 1, shards: vec![("a.mtok".into(), 100)] };
        let state = TrainState {
            model: cfg.clone(),
            step: 3,
            position: 30,
            tokens: 300,
            data: data.clone(),
            embedding: Some(Pooling::Mean),
        };
        Checkpoint::save(&dir, &layout, &state, &master, &m, &v, 3, &biases, 2).unwrap();
        let latest = Checkpoint::latest(&dir).unwrap();
        assert!(latest.ends_with("step-00000003"));
        assert_eq!(Checkpoint::steps(&dir), vec![2, 3]);
        assert!(!dir.join("step-00000001").exists() && dir.join("step-00000002").exists());
        let ck = Checkpoint::load(&latest, true).unwrap();
        assert_eq!(ck.state.step, 3);
        assert_eq!(ck.state.position, 30);
        assert_eq!(ck.state.embedding, Some(Pooling::Mean));
        assert_eq!(ck.model_state, biases);
        assert!(ck.weights.is_empty());
        let o = ck.optimizer.unwrap();
        let (om, mm, vm, t) = (o.master, o.m, o.v, o.t);
        assert_eq!((om, mm, vm, t), (master.clone(), m.clone(), v.clone(), 3));
        let ck = Checkpoint::load(&latest, false).unwrap();
        assert!(ck.optimizer.is_none());
        assert_eq!(ck.state.embedding, Some(Pooling::Mean));
        for (a, b) in ck.weights.iter().zip(&master) {
            assert_eq!(*a, Bf16::to_f32(Bf16::from_f32(*b)));
        }
        // A bare model file carries the pooling in its metadata.
        let bare = Checkpoint::load(&latest.join("model.safetensors"), false).unwrap();
        assert_eq!(bare.state.embedding, Some(Pooling::Mean));
        // state.json written before `position` and `objective` existed.
        let old = r#"{"model": MODEL, "step": 1, "windows": 7, "tokens": 9,
                      "data": {"seq_len": 24, "seed": 1, "shards": []}}"#
            .replace("MODEL", &serde_json::to_string(&cfg).unwrap());
        let st: TrainState = serde_json::from_str(&old).unwrap();
        assert_eq!((st.position, st.data.objective.as_str(), st.embedding), (7, "language", None));
        // A checkpoint with a lower step than the ones present is kept.
        let state = TrainState { model: cfg.clone(), step: 1, position: 10, tokens: 100, data, embedding: None };
        Checkpoint::save(&dir, &layout, &state, &master, &m, &v, 1, &biases, 2).unwrap();
        assert!(dir.join("step-00000001").exists());
        assert!(Checkpoint::latest(&dir).unwrap().ends_with("step-00000001"));
        // A run directory or its `latest` file names the latest checkpoint.
        assert!(Checkpoint::resolve(&dir).unwrap().ends_with("step-00000001"));
        assert!(Checkpoint::resolve(&dir.join("latest")).unwrap().ends_with("step-00000001"));
        assert_eq!(Checkpoint::load(&dir, false).unwrap().state.step, 1);
        // State tensors may not reuse parameter names.
        let clash = vec![(layout.entries[0].name.clone(), vec![0.0])];
        let state = TrainState { step: 9, ..state };
        assert!(Checkpoint::save(&dir, &layout, &state, &master, &m, &v, 9, &clash, 2).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn model_only_checkpoints_start_runs_but_do_not_resume() {
        let dir = std::env::temp_dir().join(format!("michi-ckpt-model-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = crate::arch::Arch::MArch1.preset("tiny").unwrap();
        let layout = cfg.layout();
        let w = layout.init(5);
        let biases = vec![("global.layers.1.moe.bias".to_string(), vec![0.5, 0.0, -0.5, 1.0])];
        let data = DataIdentity { objective: "language".into(), seq_len: 0, seed: 0, shards: vec![] };
        let state = TrainState { model: cfg.clone(), step: 0, position: 0, tokens: 0, data, embedding: None };
        let path = Checkpoint::save_model(&dir, &layout, &state, &w, &biases).unwrap();
        assert!(!path.join("optimizer.safetensors").exists());
        let ck = Checkpoint::load(&dir, false).unwrap();
        assert_eq!(ck.model_state, biases);
        for (a, b) in ck.weights.iter().zip(&w) {
            assert_eq!(*a, Bf16::to_f32(Bf16::from_f32(*b)));
        }
        assert!(Checkpoint::load(&dir, true).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
