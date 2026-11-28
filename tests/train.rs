//! Whole training runs on the CPU backend: several replicas, resuming, and
//! contrastive training. The CPU backend opens one replica per listed
//! device, each on its own thread, like the GPU backends.

use std::path::{Path, PathBuf};

use michi::arch::{Arch, ModelSpec, Pooling};
use michi::backend::cpu::Cpu;
use michi::checkpoint::Checkpoint;
use michi::config::{ContrastiveConfig, OptimizerConfig, OptimizerKind, Placement, Schedule, TrainConfig};
use michi::data::groups::GroupWriter;
use michi::data::shard::{Entry, ShardWriter};
use michi::train::Trainer;
use michi::util::Rng;

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("michi-train-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Token shards of random text-like data.
fn token_data(dir: &Path, tokens: usize) {
    let arch = Arch::MArch1;
    let v = arch.vocab();
    let mut rng = Rng::new(1);
    let mut w = ShardWriter::create(&dir.join("shard-00000.mtok"), arch).unwrap();
    for _ in 0..tokens {
        // Data tokens of a small alphabet, so that there is something to learn.
        let t = v.token(10 + rng.below(8) as u16).unwrap();
        w.push(Entry::new(t, rng.below(4) != 0)).unwrap();
    }
    w.finish().unwrap();
}

/// Groups whose positive repeats the query; negatives are other sequences.
fn group_data(dir: &Path, groups: usize, seed: u64) {
    let arch = Arch::MArch1;
    let mut rng = Rng::new(seed);
    let mut w = GroupWriter::create(&dir.join("groups-00000.mgrp"), arch).unwrap();
    let mut seq = |n: usize| -> Vec<u16> { (0..n).map(|_| 10 + rng.below(20) as u16).collect() };
    for i in 0..groups {
        let q = seq(3 + i % 7);
        let neg = seq(2 + i % 5);
        w.push(&[q.clone(), q, neg]).unwrap();
    }
    w.finish().unwrap();
}

fn config(train: &Path, out: &Path, devices: Vec<i32>, steps: u64) -> TrainConfig {
    TrainConfig {
        model: ModelSpec::Preset("march1/tiny".into()),
        train_data: train.to_string_lossy().into_owned(),
        val_data: None,
        out_dir: out.to_string_lossy().into_owned(),
        seq_len: 24,
        micro_batch: 2,
        grad_accum: Some(4),
        steps,
        schedule: Schedule { lr: 3e-3, min_lr: 3e-4, warmup_steps: 2, decay_steps: 2, decay: Default::default() },
        // Small pieces, so that the piecewise transfers are exercised.
        optimizer: OptimizerConfig { chunk: 1000, threads: 2, ..Default::default() },
        contrastive: None,
        init_checkpoint: None,
        seed: 7,
        devices,
        store_activations: Vec::new(),
        chunk_tokens: 8192,
        tune_gemm: true,
        checkpoint_every: 0,
        checkpoint_keep: 2,
        eval_every: 0,
        eval_sequences: 0,
        log_every: 1,
        max_bad_steps: 5,
    }
}

fn train(cfg: TrainConfig) -> Vec<f32> {
    let mut t = Trainer::<Cpu>::new(cfg).unwrap();
    t.run().unwrap();
    t.master_weights()
}

fn losses(out: &Path) -> Vec<f64> {
    let log = std::fs::read_to_string(out.join("train.jsonl")).unwrap();
    log.lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v["loss"].as_f64())
        .collect()
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f64 {
    let scale = a.iter().map(|x| x.abs() as f64).fold(0.0, f64::max).max(1e-12);
    a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max) / scale
}

/// Sharing a step's micro-batches among replicas gives the same training
/// as one replica (up to the order of the f32 gradient sums).
#[test]
fn several_replicas_train_like_one() {
    let root = temp("replicas");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    token_data(&data, 24 * 64);
    let one = train(config(&data, &root.join("one"), vec![0], 4));
    let two = train(config(&data, &root.join("two"), vec![0, 1], 4));
    let three = train(config(&data, &root.join("three"), vec![0, 1, 2], 4));
    assert!(max_rel_diff(&one, &two) < 1e-4, "two replicas: {}", max_rel_diff(&one, &two));
    assert!(max_rel_diff(&one, &three) < 1e-4, "three replicas: {}", max_rel_diff(&one, &three));
    let (l1, l2) = (losses(&root.join("one")), losses(&root.join("two")));
    assert_eq!(l1.len(), 4);
    for (a, b) in l1.iter().zip(&l2) {
        assert!((a - b).abs() < 1e-4 * a.abs(), "losses {:?} vs {:?}", l1, l2);
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// Stopping after a checkpoint and resuming gives exactly the result of an
/// uninterrupted run, also with several replicas.
#[test]
fn resuming_is_exact() {
    let root = temp("resume");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    token_data(&data, 24 * 64);
    let out = root.join("run");
    let mut cfg = config(&data, &out, vec![0, 1], 6);
    cfg.checkpoint_every = 3;
    let whole = train(cfg.clone());
    // As if the run had stopped after step 3.
    std::fs::write(out.join("latest"), "step-00000003").unwrap();
    std::fs::remove_dir_all(out.join("step-00000006")).unwrap();
    let resumed = train(cfg);
    assert_eq!(whole, resumed);
    // A run cannot resume with another objective or data order.
    let mut other = config(&data, &out, vec![0], 8);
    other.seed = 8;
    let e = Trainer::<Cpu>::new(other).err().unwrap();
    assert!(e.contains("seed"), "{}", e);
    std::fs::remove_dir_all(&root).unwrap();
}

/// Training with the optimizer on the device. Its update is bitwise the
/// host's (`optim::tests::device_matches_host`); here the exact CPU backend
/// does not round the weights it updates to BF16 (the host path sends BF16
/// bits), so the runs agree up to BF16 rounding of the weights. Several
/// replicas train like one, and a resumed run is exact.
#[test]
fn device_optimizer_trains() {
    let root = temp("placement");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    token_data(&data, 24 * 64);
    let on_device = |mut c: TrainConfig| {
        c.optimizer.placement = Placement::Device;
        c
    };
    let host = train(config(&data, &root.join("host"), vec![0], 4));
    let device = train(on_device(config(&data, &root.join("device"), vec![0], 4)));
    assert!(max_rel_diff(&host, &device) < 2e-2, "host and device: {}", max_rel_diff(&host, &device));
    let device2 = train(on_device(config(&data, &root.join("device2"), vec![0, 1], 4)));
    assert!(max_rel_diff(&device, &device2) < 1e-4, "two replicas: {}", max_rel_diff(&device, &device2));
    // Resume a device run from a checkpoint of step 3.
    let out = root.join("resume");
    let mut cfg = on_device(config(&data, &out, vec![0, 1], 6));
    cfg.checkpoint_every = 3;
    let whole = train(cfg.clone());
    std::fs::write(out.join("latest"), "step-00000003").unwrap();
    std::fs::remove_dir_all(out.join("step-00000006")).unwrap();
    assert_eq!(train(cfg), whole);
    std::fs::remove_dir_all(&root).unwrap();
}

/// Muon trains, gives the same result on several replicas, resumes exactly,
/// and gives the same result with the optimizer on the host.
#[test]
fn muon_trains_and_resumes() {
    let root = temp("muon");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    token_data(&data, 24 * 64);
    let muon = |mut c: TrainConfig| {
        c.optimizer.placement = Placement::Device;
        c.optimizer.kind = OptimizerKind::Muon;
        c
    };
    let adamw = train(config(&data, &root.join("adamw"), vec![0], 4));
    let one = train(muon(config(&data, &root.join("one"), vec![0], 4)));
    assert!(max_rel_diff(&adamw, &one) > 1e-3, "Muon changed nothing");
    let two = train(muon(config(&data, &root.join("two"), vec![0, 1], 4)));
    assert!(max_rel_diff(&one, &two) < 1e-4, "two replicas: {}", max_rel_diff(&one, &two));
    assert!(losses(&root.join("one")).iter().all(|l| l.is_finite()));
    let out = root.join("resume");
    let mut cfg = muon(config(&data, &out, vec![0], 6));
    cfg.checkpoint_every = 3;
    let whole = train(cfg.clone());
    std::fs::write(out.join("latest"), "step-00000003").unwrap();
    std::fs::remove_dir_all(out.join("step-00000006")).unwrap();
    assert_eq!(train(cfg), whole);
    // With the optimizer on the host (the step itself is checked bit for bit
    // in `optim::tests::host_muon_matches_device_muon`; here the CPU
    // backend keeps unrounded weights on the "device", the host sends BF16
    // ones, as with AdamW above), and resuming it.
    let mut host = muon(config(&data, &root.join("host"), vec![0], 4));
    host.optimizer.placement = Placement::Host;
    let on_host = train(host);
    assert!(max_rel_diff(&on_host, &one) < 2e-2, "host and device: {}", max_rel_diff(&on_host, &one));
    let out = root.join("host-resume");
    let mut cfg = muon(config(&data, &out, vec![0], 6));
    cfg.optimizer.placement = Placement::Host;
    cfg.checkpoint_every = 3;
    let whole = train(cfg.clone());
    std::fs::write(out.join("latest"), "step-00000003").unwrap();
    std::fs::remove_dir_all(out.join("step-00000006")).unwrap();
    assert_eq!(train(cfg), whole);
    std::fs::remove_dir_all(&root).unwrap();
}

fn contrastive_config(train: &Path, val: &Path, out: &Path, devices: Vec<i32>, steps: u64) -> TrainConfig {
    TrainConfig {
        grad_accum: None,
        val_data: Some(val.to_string_lossy().into_owned()),
        micro_batch: 3,
        contrastive: Some(ContrastiveConfig { groups: 8, temperature: 0.1, pooling: Pooling::Mean, symmetric: true }),
        schedule: Schedule { lr: 3e-3, min_lr: 1e-3, warmup_steps: 2, decay_steps: 2, decay: Default::default() },
        eval_every: steps,
        ..config(train, out, devices, steps)
    }
}

/// Contrastive training learns to match a query with its copy, leaves the
/// local stack and the head unchanged, records the pooling, and gives the
/// same result on several replicas.
#[test]
fn contrastive_training() {
    let root = temp("contrastive");
    let (data, val) = (root.join("data"), root.join("val"));
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(&val).unwrap();
    group_data(&data, 64, 1);
    group_data(&val, 16, 2);
    let out = root.join("one");
    let steps = 30;
    let one = train(contrastive_config(&data, &val, &out, vec![0], steps));
    let l = losses(&out);
    let (first, last) = (l[..3].iter().sum::<f64>() / 3.0, l[l.len() - 3..].iter().sum::<f64>() / 3.0);
    assert!(last < 0.7 * first, "the loss did not fall: {:?}", l);
    let log = std::fs::read_to_string(out.join("train.jsonl")).unwrap();
    let eval: serde_json::Value = log
        .lines()
        .filter_map(|x| serde_json::from_str::<serde_json::Value>(x).ok())
        .find(|v| v["eval"].is_object())
        .unwrap();
    assert!(eval["eval"]["accuracy"].as_f64().unwrap() > 0.5, "{}", eval);
    // The local stack and the head kept their initial values.
    let cfg = Arch::MArch1.preset("tiny").unwrap();
    let layout = cfg.layout();
    let init = layout.init(7);
    let start = layout.entries.iter().find(|e| e.name == "local.in_proj").unwrap().offset;
    assert_eq!(one[start..], init[start..]);
    assert_ne!(one[..start], init[..start]);
    let ck = Checkpoint::load(&out, false).unwrap();
    assert_eq!(ck.state.embedding, Some(Pooling::Mean));
    // Several replicas: the same training up to f32 summation order (over a
    // few steps, before Adam amplifies the rounding differences).
    let short_one = train(contrastive_config(&data, &val, &root.join("s1"), vec![0], 4));
    let short_two = train(contrastive_config(&data, &val, &root.join("s2"), vec![0, 1], 4));
    let diff = max_rel_diff(&short_one, &short_two);
    assert!(diff < 1e-4, "two replicas: {}", diff);
    // Starting from a checkpoint of the same model.
    let mut c = contrastive_config(&data, &val, &root.join("init"), vec![0], 1);
    c.init_checkpoint = Some(out.to_string_lossy().into_owned());
    let mut t = Trainer::<Cpu>::new(c).unwrap();
    let master = t.master_weights();
    assert_eq!(master[..start].len(), one[..start].len());
    let bf =
        |v: &[f32]| v.iter().map(|&x| michi::util::Bf16::to_f32(michi::util::Bf16::from_f32(x))).collect::<Vec<_>>();
    assert_eq!(master, bf(&one));
    t.run().unwrap();
    // The optimizer on the device keeps the frozen (local) part unchanged too.
    let mut dc = contrastive_config(&data, &val, &root.join("s1-device"), vec![0], 4);
    dc.optimizer.placement = Placement::Device;
    let on_device = train(dc);
    assert_eq!(on_device[start..], init[start..]);
    assert!(max_rel_diff(&on_device, &short_one) < 2e-2, "device: {}", max_rel_diff(&on_device, &short_one));
    std::fs::remove_dir_all(&root).unwrap();
}

/// Records with images and audio: prepared shards (several, with media
/// files) give every media token its payload in every window, and training
/// on them moves the payload projections, the same on several replicas.
#[test]
fn media_data_prepares_and_trains() {
    use michi::arch::march1::tokens::Tokens;
    use michi::data::dataset::Dataset;
    use michi::data::prepare::{InputFormat, Preparer};
    use michi::util::Base64;
    let root = temp("media");
    let (input, data) = (root.join("in.jsonl"), root.join("data"));
    let mut rng = Rng::new(3);
    let mut lines = Vec::new();
    for i in 0..60 {
        let content = match i % 3 {
            0 => {
                let rgb: Vec<u8> = (0..16 * 8 * 3).map(|_| rng.below(256) as u8).collect();
                format!(r#"{{"type":"visual","width":16,"height":8,"base64":"{}"}}"#, Base64::encode(&rgb))
            }
            1 => {
                let pcm: Vec<u8> = (0..1000).flat_map(|_| (rng.below(20000) as i16 - 10000).to_le_bytes()).collect();
                format!(r#"{{"type":"audio","sample_rate":16000,"base64":"{}"}}"#, Base64::encode(&pcm))
            }
            _ => r#"{"type":"data","text":"plain text here"}"#.to_string(),
        };
        lines.push(format!(
            r#"{{"turns":[{{"role":"other","contents":[{}]}},{{"role":"self","contents":[{{"type":"data","text":"answer {}"}}]}}]}}"#,
            content, i
        ));
    }
    std::fs::write(&input, lines.join("\n")).unwrap();
    let enc = Arch::MArch1.encoder(Some("self")).unwrap();
    let mut p = Preparer::new(Arch::MArch1, &data, 300).unwrap();
    p.run(&[input.to_string_lossy().into_owned()], InputFormat::Jsonl, &*enc).unwrap();
    let p = p.finish().unwrap();
    assert!(p.written.len() > 3, "several shards");
    assert!(p.written.iter().all(|s| s.with_extension("mmed").exists()));
    let ds = Dataset::open(&data.to_string_lossy(), 24, Arch::MArch1).unwrap();
    let mut seen = 0;
    for w in 0..ds.windows() {
        let entries = ds.window_at(w).unwrap();
        let media = ds.media_at(w).unwrap();
        let expect: Vec<usize> =
            entries.iter().enumerate().filter(|(_, e)| Tokens::payload_of(e.id()).is_some()).map(|(i, _)| i).collect();
        assert_eq!(media.iter().map(|m| m.index).collect::<Vec<_>>(), expect, "window {}", w);
        for m in &media {
            assert_eq!(Some(m.values.len()), Tokens::payload_of(entries[m.index].id()));
        }
        seen += media.len();
    }
    assert!(seen > 0);
    // Without weight decay, the media projections change only through
    // their gradients.
    let cfg = |out: &str, devices: Vec<i32>| {
        let mut c = config(&data, &root.join(out), devices, 3);
        c.optimizer.weight_decay = 0.0;
        c
    };
    let one = train(cfg("one", vec![0]));
    let two = train(cfg("two", vec![0, 1]));
    assert!(max_rel_diff(&one, &two) < 1e-4, "two replicas: {}", max_rel_diff(&one, &two));
    let layout = Arch::MArch1.preset("tiny").unwrap().layout();
    let init = layout.init(7);
    for name in ["global.media.visual", "global.media.audio"] {
        let e = layout.entries.iter().find(|e| e.name == name).unwrap();
        assert_ne!(one[e.offset..e.offset + e.numel()], init[e.offset..e.offset + e.numel()], "{} not trained", name);
    }
    std::fs::remove_dir_all(&root).unwrap();
}
