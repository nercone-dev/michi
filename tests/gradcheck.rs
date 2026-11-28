//! Finite-difference check of every gradient of the model on the exact
//! (f32) CPU backend.

use michi::arch::march1::tokens::{Media, Tokens, vocab};
use michi::arch::march1::{Config, Model};
use michi::arch::{Batch, Output, Passes, Pooling};
use michi::backend::Backend;
use michi::backend::cpu::Cpu;
use michi::data::media::MediaItem;
use michi::util::Rng;

/// Random tokens, a fifth of them media tokens (half visual, half audio)
/// with random payloads.
fn tokens_with_media(n: usize, rng: &mut Rng) -> (Vec<u16>, Vec<MediaItem>) {
    let mut tokens = Vec::with_capacity(n);
    let mut media = Vec::new();
    for i in 0..n {
        let t = match rng.below(10) {
            0 => Tokens::media(if rng.below(2) == 0 { Media::Visual } else { Media::VisualRow }).id(),
            1 => Tokens::media(Media::Audio).id(),
            _ => rng.below(vocab().size() as u64) as u16,
        };
        if let Some(len) = Tokens::payload_of(t) {
            media.push(MediaItem { index: i, values: (0..len).map(|_| rng.below(256) as u8).collect() });
        }
        tokens.push(t);
    }
    (tokens, media)
}

fn batch(cfg: &Config, b: usize, s: usize, rng: &mut Rng) -> Batch {
    let len = s * cfg.patch;
    let n = b * len;
    let (tokens, media) = tokens_with_media(n, rng);
    // Some tokens carry no loss; the rest share a total weight of 1.
    let mask: Vec<bool> = (0..n).map(|_| rng.below(5) != 0).collect();
    let count = mask.iter().filter(|&&m| m).count() as f32;
    let weights = mask.iter().map(|&m| if m { 1.0 / count } else { 0.0 }).collect();
    Batch { b, len, tokens, weights, media }
}

fn loss(be: &Cpu, model: &mut Model<Cpu>, batch: &Batch) -> (f64, Vec<Vec<i32>>) {
    model.forward(be, batch, false);
    let l = model.losses(be);
    let total: f64 = l.iter().zip(&batch.weights).map(|(l, w)| *l as f64 * *w as f64).sum();
    (total + model.balance_loss(be), model.routing_indices(be))
}

/// Weights of a model for the checks, and router biases set at random.
fn weights(be: &Cpu, model: &mut Model<Cpu>, cfg: &Config, seed: u64, rng: &mut Rng) -> Vec<f32> {
    let mut w = model.layout.arena.init(seed);
    // Larger weights than a real initialisation (3x), so that every path
    // carries a gradient well above f32 rounding noise.
    for e in &model.layout.arena.entries {
        if e.name.ends_with("norm") {
            continue;
        }
        for v in &mut w[e.offset..e.offset + e.numel()] {
            *v *= 3.0;
        }
    }
    model.set_weights(be, &w);
    if model.layout.moe_layers > 0 {
        let e = cfg.global.moe.as_ref().unwrap().experts;
        let biases: Vec<Vec<f32>> = (0..model.layout.moe_layers)
            .map(|_| (0..e).map(|_| (rng.next_f64() as f32 - 0.5) * 0.2).collect())
            .collect();
        model.set_router_biases(be, &biases);
    }
    w
}

fn check(cfg: Config, seed: u64) {
    let be = Cpu::new();
    let mut rng = Rng::new(seed);
    let (b, s) = (2, cfg.context);
    let mut model = Model::new(&be, &cfg, b, s, &Passes::train(), Output::Tokens);
    let mut w = weights(&be, &mut model, &cfg, seed, &mut rng);
    let data = batch(&cfg, b, s, &mut rng);

    model.zero_grads(&be);
    let (_, routing) = loss(&be, &mut model, &data);
    model.backward(&be);
    let mut grads = vec![0.0f32; model.layout.arena.total];
    be.read_f32(&model.grads, &mut grads);
    let entries = model.layout.arena.entries.clone();
    // The batch exercises the projections of visual and audio payloads.
    for name in ["global.media.visual", "global.media.audio"] {
        let e = entries.iter().find(|e| e.name == name).unwrap();
        assert!(grads[e.offset..e.offset + e.numel()].iter().any(|&g| g != 0.0), "{} has no gradient", name);
    }
    let mut f = |m: &mut Model<Cpu>| loss(&be, m, &data);
    compare(&be, &cfg.name, &mut model, &mut w, &grads, &entries, &routing, &mut rng, &mut f);
}

/// Compare analytic gradients with central differences of `loss_of` for
/// four random elements of every tensor in `entries`.
#[allow(clippy::too_many_arguments)]
fn compare(
    be: &Cpu,
    name: &str,
    model: &mut Model<Cpu>,
    w: &mut [f32],
    grads: &[f32],
    entries: &[michi::arch::params::ParamEntry],
    routing: &[Vec<i32>],
    rng: &mut Rng,
    loss_of: &mut dyn FnMut(&mut Model<Cpu>) -> (f64, Vec<Vec<i32>>),
) {
    // A step large enough that f32 rounding of the loss (about 1e-7
    // relative) stays far below the gradients being checked.
    let eps = 2e-2f32;
    let mut checked = 0;
    let mut skipped = 0;
    let mut worst = (0.0f64, String::new());
    for e in entries {
        for _ in 0..4 {
            let i = e.offset + rng.below(e.numel() as u64) as usize;
            let an = grads[i] as f64;
            // Central differences at decreasing steps: truncation error falls
            // with the square of the step, so a correct gradient agrees at
            // some step while a wrong one disagrees at every step.
            let mut best: Option<(f64, f64)> = None;
            for step in [eps, eps / 2.0, eps / 4.0] {
                let orig = w[i];
                w[i] = orig + step;
                model.set_weights(be, w);
                let (lp, rp) = loss_of(model);
                w[i] = orig - step;
                model.set_weights(be, w);
                let (lm, rm) = loss_of(model);
                w[i] = orig;
                if rp != routing || rm != routing {
                    // The perturbation changed which experts were selected:
                    // the loss is not differentiable across that boundary.
                    continue;
                }
                let fd = (lp - lm) / (2.0 * step as f64);
                let err = (fd - an).abs() / (1e-3 + an.abs().max(fd.abs()));
                if best.is_none_or(|(b, _)| err < b) {
                    best = Some((err, fd));
                }
                if err < 2e-2 {
                    break;
                }
            }
            let Some((err, fd)) = best else {
                skipped += 1;
                continue;
            };
            if err > worst.0 {
                worst = (err, format!("{} [{}]: analytic {:.6e}, numeric {:.6e}", e.name, i - e.offset, an, fd));
            }
            checked += 1;
        }
    }
    model.set_weights(be, w);
    eprintln!(
        "{}: checked {} gradients, skipped {}, worst relative error {:.3e} at {}",
        name, checked, skipped, worst.0, worst.1
    );
    assert!(skipped * 4 < checked, "too many samples changed the routing");
    assert!(worst.0 < 2e-2, "gradient mismatch: {}", worst.1);
}

#[test]
fn gradients_match_finite_differences_moe() {
    let cfg = Config::preset("tiny").unwrap();
    check(cfg, 7);
}

#[test]
fn gradients_match_finite_differences_dense() {
    let mut cfg = Config::preset("tiny").unwrap();
    cfg.name = "tiny-dense".into();
    cfg.global.moe = None;
    check(cfg, 11);
}

#[test]
fn gradients_match_finite_differences_moe_without_shared_expert() {
    let mut cfg = Config::preset("tiny").unwrap();
    cfg.name = "tiny-moe-noshared".into();
    let m = cfg.global.moe.as_mut().unwrap();
    m.shared_hidden = 0;
    m.first_dense = 0;
    check(cfg, 13);
}

/// Changing a token must not change the loss of any earlier token.
/// Sequence lengths that end inside a patch and on a patch boundary.
fn embed_inputs(cfg: &Config, rng: &mut Rng) -> Vec<Vec<u16>> {
    let p = cfg.patch;
    [1, p, 2 * p + 1, (cfg.context - 1) * p]
        .iter()
        .map(|&n| (0..n).map(|_| rng.below(vocab().size() as u64) as u16).collect())
        .collect()
}

/// The embedding gradient: a random linear function of the embeddings
/// (plus the balance loss).
fn check_embedding(cfg: Config, pooling: Pooling, seed: u64) {
    let be = Cpu::new();
    let mut rng = Rng::new(seed);
    let seqs = embed_inputs(&cfg, &mut rng);
    let len = cfg.context * cfg.patch;
    let mut model = Model::new(&be, &cfg, seqs.len(), cfg.context, &Passes::train(), Output::Embedding);
    let mut w = weights(&be, &mut model, &cfg, seed, &mut rng);
    let d = cfg.global.dim;
    let c: Vec<f32> = (0..seqs.len() * d).map(|_| rng.normal() as f32).collect();
    let mut loss_of = |m: &mut Model<Cpu>| {
        m.embed_forward(&be, &seqs, len, pooling, false);
        let e = m.embeddings(&be);
        let l: f64 = e.iter().zip(&c).map(|(a, b)| *a as f64 * *b as f64).sum();
        (l + m.balance_loss(&be), m.routing_indices(&be))
    };
    model.zero_grads(&be);
    let (_, routing) = loss_of(&mut model);
    model.embed_backward(&be, &c);
    let mut grads = vec![0.0f32; model.layout.arena.total];
    be.read_f32(&model.grads, &mut grads);
    // The local stack and head take no part: no gradient at all.
    let (start, end) = model.layout.local_range();
    assert!(grads[start..end].iter().all(|&g| g == 0.0), "the local stack received a gradient");
    let entries: Vec<_> = model.layout.arena.entries.iter().filter(|e| e.offset < start).cloned().collect();
    let name = format!("{} embedding {:?}", cfg.name, pooling);
    compare(&be, &name, &mut model, &mut w, &grads, &entries, &routing, &mut rng, &mut loss_of);
}

/// Storing the activations of a stack instead of recomputing them changes
/// nothing: the same losses and bitwise the same gradients and routing,
/// for MoE layers with and without a shared expert and dense layers, over
/// two micro-batches (the stored routing of the second replaces the first).
#[test]
fn stored_activations_match_recomputation() {
    let moe = Config::preset("tiny").unwrap();
    let mut noshared = moe.clone();
    noshared.global.moe.as_mut().unwrap().shared_hidden = 0;
    let mut dense = moe.clone();
    dense.global.moe = None;
    for cfg in [moe, noshared, dense] {
        let be = Cpu::new();
        let (b, s) = (2, cfg.context);
        let run = |passes: &Passes| {
            let mut rng = Rng::new(3);
            let mut model = Model::new(&be, &cfg, b, s, passes, Output::Tokens);
            weights(&be, &mut model, &cfg, 3, &mut rng);
            model.zero_grads(&be);
            let mut out = Vec::new();
            for _ in 0..2 {
                let data = batch(&cfg, b, s, &mut rng);
                out.push(loss(&be, &mut model, &data));
                model.backward(&be);
            }
            let mut grads = vec![0.0f32; model.layout.arena.total];
            be.read_f32(&model.grads, &mut grads);
            (out, grads)
        };
        let base = run(&Passes::train());
        for store in [vec!["global"], vec!["local"], vec!["global", "local"]] {
            let passes = Passes::Train {
                store: store.iter().map(|s| s.to_string()).collect(),
                chunk_tokens: Passes::CHUNK_TOKENS,
            };
            assert!(run(&passes) == base, "{}: storing {:?} changed the result", cfg.name, store);
        }
    }
}

/// Running the local stack and the head in chunks of a few patches gives
/// the same losses and the same gradients up to the summation order of the
/// weight gradients, with chunks that do not divide the batch evenly.
#[test]
fn chunked_local_passes_match_one_pass() {
    let cfg = Config::preset("tiny").unwrap();
    let be = Cpu::new();
    let (b, s) = (2, cfg.context);
    let run = |chunk_tokens: usize| {
        let mut rng = Rng::new(5);
        let passes = Passes::Train { store: vec!["global".into()], chunk_tokens };
        let mut model = Model::new(&be, &cfg, b, s, &passes, Output::Tokens);
        weights(&be, &mut model, &cfg, 5, &mut rng);
        model.zero_grads(&be);
        let data = batch(&cfg, b, s, &mut rng);
        let (l, routing) = loss(&be, &mut model, &data);
        model.backward(&be);
        let mut grads = vec![0.0f32; model.layout.arena.total];
        be.read_f32(&model.grads, &mut grads);
        (l, routing, grads)
    };
    let whole = run(Passes::CHUNK_TOKENS);
    for chunk_tokens in [cfg.patch, 3 * cfg.patch, 5 * cfg.patch + 1] {
        let (l, routing, grads) = run(chunk_tokens);
        assert_eq!((l, &routing), (whole.0, &whole.1), "chunk of {} tokens", chunk_tokens);
        let scale = whole.2.iter().fold(0.0f32, |m, g| m.max(g.abs()));
        for (i, (a, g)) in whole.2.iter().zip(&grads).enumerate() {
            assert!((a - g).abs() <= 1e-5 * scale, "chunk of {} tokens, element {}: {} vs {}", chunk_tokens, i, a, g);
        }
    }
}

#[test]
fn embedding_gradients_match_finite_differences() {
    let moe = Config::preset("tiny").unwrap();
    let mut dense = moe.clone();
    dense.global.moe = None;
    for (cfg, seed) in [(moe, 3), (dense, 4)] {
        for pooling in [Pooling::Last, Pooling::Mean] {
            check_embedding(cfg.clone(), pooling, seed);
        }
    }
}

/// An embedding depends only on its own sequence: not on the padded
/// length, nor on the other sequences of the batch.
#[test]
fn embedding_ignores_padding_and_batch_mates() {
    let mut cfg = Config::preset("tiny").unwrap();
    cfg.global.moe = None; // routing does not depend on batch-mates anyway; keep the check exact
    cfg.context = 12;
    let be = Cpu::new();
    let mut rng = Rng::new(8);
    let mut model = Model::new(&be, &cfg, 3, cfg.context, &Passes::Inference, Output::Embedding);
    let w = model.layout.arena.init(8);
    model.set_weights(&be, &w);
    let p = cfg.patch;
    let a: Vec<u16> = (0..2 * p + 1).map(|_| rng.below(vocab().size() as u64) as u16).collect();
    let other: Vec<u16> = (0..5 * p).map(|_| rng.below(vocab().size() as u64) as u16).collect();
    for pooling in [Pooling::Last, Pooling::Mean] {
        model.embed_forward(&be, std::slice::from_ref(&a), model.embed_len(a.len()), pooling, false);
        let alone = model.embeddings(&be);
        model.embed_forward(&be, &[other.clone(), a.clone(), other.clone()], cfg.context * p, pooling, false);
        let mixed = model.embeddings(&be);
        let d = cfg.global.dim;
        assert_eq!(alone, mixed[d..2 * d].to_vec(), "{:?}", pooling);
    }
}

#[test]
fn model_is_causal() {
    let be = Cpu::new();
    let cfg = Config::preset("tiny").unwrap();
    let mut rng = Rng::new(3);
    let mut model = Model::new(&be, &cfg, 1, cfg.context, &Passes::Inference, Output::Tokens);
    let w = model.layout.arena.init(5).iter().map(|v| v * 10.0).collect::<Vec<_>>();
    model.set_weights(&be, &w);
    let mut data = batch(&cfg, 1, cfg.context, &mut rng);
    model.forward(&be, &data, false);
    let base = model.losses(&be);
    let n = data.tokens.len();
    let media_at = |d: &michi::arch::Batch, pos: usize| d.media.iter().position(|m| m.index == pos);
    let mut positions = vec![0, 1, cfg.patch - 1, cfg.patch, n / 2, n - 1];
    // Also a media token whose payload reaches a global input.
    positions.extend(data.media.iter().map(|m| m.index).find(|&i| i + cfg.patch < n));
    for pos in positions {
        // Change the token, keeping its kind: another token without a
        // payload, or another payload for a media token.
        let orig = data.tokens[pos];
        let saved = data.clone();
        match media_at(&data, pos) {
            Some(k) => data.media[k].values.iter_mut().for_each(|v| *v = v.wrapping_add(97)),
            None => {
                let mut t = orig;
                while t == orig || Tokens::payload_of(t).is_some() {
                    t = (t + 1) % vocab().size() as u16;
                }
                data.tokens[pos] = t;
            }
        }
        model.forward(&be, &data, false);
        let l = model.losses(&be);
        data = saved;
        for i in 0..=pos {
            if i == pos {
                // The changed token is its own target, so its loss changes.
                continue;
            }
            assert_eq!(l[i], base[i], "loss of token {} changed when token {} changed", i, pos);
        }
        assert!(l[pos + 1..].iter().zip(&base[pos + 1..]).any(|(a, b)| a != b) || pos == n - 1);
    }
}
