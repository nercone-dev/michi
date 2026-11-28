//! Model growth (`michi grow`): the grown model must compute the same
//! function as the original, and its new parts must be trainable.

use michi::arch::march1::grow::Growth;
use michi::arch::march1::tokens::{Media, Tokens, vocab};
use michi::arch::march1::{Config, Model, MoeConfig, StackConfig};
use michi::arch::{Batch, Output, Passes};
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

fn stack(dim: usize, layers: usize, heads: usize, hidden: usize, moe: Option<(usize, usize)>) -> StackConfig {
    StackConfig {
        dim,
        layers,
        heads,
        hidden,
        moe: moe.map(|(experts, shared_hidden)| MoeConfig {
            experts,
            top_k: 2,
            shared_hidden,
            first_dense: 1,
            bias_rate: 1e-3,
            aux_loss: 1e-2,
            row_align: 4,
        }),
    }
}

fn config(name: &str, embed: usize, eps: f32, global: StackConfig, local: StackConfig) -> Config {
    Config {
        name: name.into(),
        patch: 3,
        global_embed: embed,
        context: 8,
        rope_theta: 10000.0,
        norm_eps: eps,
        init_std: 0.02,
        global,
        local,
    }
}

/// A small model, and two larger ones it grows into in sequence (wider,
/// deeper, more experts and heads, larger hidden sizes and embeddings).
fn chain(eps: f32) -> [Config; 3] {
    [
        config("a", 8, eps, stack(32, 3, 2, 16, Some((4, 16))), stack(16, 1, 2, 32, None)),
        config("b", 12, eps, stack(48, 5, 3, 24, Some((6, 24))), stack(24, 2, 3, 48, None)),
        config("c", 16, eps, stack(64, 6, 4, 24, Some((8, 40))), stack(24, 3, 3, 64, None)),
    ]
}

fn batch(cfg: &Config, b: usize, rng: &mut Rng) -> Batch {
    let len = cfg.context * cfg.patch;
    let n = b * len;
    let (tokens, media) = tokens_with_media(n, rng);
    Batch { b, len, tokens, weights: vec![1.0 / n as f32; n], media }
}

/// Weights well away from an initialisation (larger matrices, norm gains
/// that are not all one) and random router biases.
fn trained_like(cfg: &Config, rng: &mut Rng) -> (Vec<f32>, Vec<(String, Vec<f32>)>) {
    let layout = michi::arch::march1::params::Layout::new(cfg);
    let mut w = layout.arena.init(rng.next_u64());
    for e in &layout.arena.entries {
        let norm = e.name.ends_with("norm");
        for v in &mut w[e.offset..e.offset + e.numel()] {
            *v = if norm { 0.5 + rng.next_f64() as f32 } else { *v * 3.0 };
        }
    }
    let e = cfg.global.moe.as_ref().unwrap().experts;
    let state = (0..layout.moe_layers)
        .map(|i| (layout.bias_name(i), (0..e).map(|_| (rng.next_f64() as f32 - 0.5) * 0.2).collect()))
        .collect();
    (w, state)
}

fn model(be: &Cpu, cfg: &Config, w: &[f32], state: &[(String, Vec<f32>)]) -> Model<Cpu> {
    use michi::arch::LanguageModel;
    let mut m = Model::new(be, cfg, 2, cfg.context, &Passes::train(), Output::Tokens);
    m.set_weights(be, w);
    m.set_state(be, state).unwrap();
    m
}

/// The mapping is exact: with a negligible norm `eps`, losses agree to f32
/// rounding.
#[test]
fn grown_models_compute_the_same_function() {
    same_function(1e-20, 2e-5);
}

/// With the presets' `eps`, the only difference is `eps` itself: a widened
/// norm computes `x / sqrt(ms + eps * new / old)` instead of
/// `x / sqrt(ms + eps)`, a relative change of about `eps / ms`.
#[test]
fn grown_models_differ_only_by_the_norm_eps() {
    same_function(1e-6, 2e-3);
}

fn same_function(eps: f32, tolerance: f32) {
    let be = Cpu::new();
    let mut rng = Rng::new(7);
    let [a, b, c] = chain(eps);
    let data = batch(&a, 2, &mut rng);
    let (wa, sa) = trained_like(&a, &mut rng);
    let mut ma = model(&be, &a, &wa, &sa);
    ma.forward(&be, &data, false);
    let la = ma.losses(&be);
    let ra = ma.routing_indices(&be);

    let gab = Growth::new(&a, &b).unwrap();
    let (wb, sb) = (gab.weights(&wa, 1), gab.state(&sa).unwrap());
    let gbc = Growth::new(&b, &c).unwrap();
    let (wc, sc) = (gbc.weights(&wb, 2), gbc.state(&sb).unwrap());
    for (cfg, w, s) in [(&b, &wb, &sb), (&c, &wc, &sc)] {
        let mut m = model(&be, cfg, w, s);
        m.forward(&be, &data, false);
        let l = m.losses(&be);
        for (i, (x, y)) in la.iter().zip(&l).enumerate() {
            assert!((x - y).abs() <= tolerance * x.abs().max(1.0), "{}: token {}: loss {} vs {}", cfg.name, i, x, y);
        }
        // Every original MoE layer routes every token to the same experts
        // (a copied layer sees its source's output, so it may differ).
        let r = m.routing_indices(&be);
        assert_eq!(r.len(), cfg.global.layers - 1);
        assert!(r.iter().all(|x| x.iter().all(|&e| (e as usize) < cfg.global.moe.as_ref().unwrap().experts)));
        if std::ptr::eq(cfg, &b) {
            // Layers of `b` that are originals map one to one to layers of `a`.
            let mut k = 0;
            for (l, ls) in gab.global_layers.iter().enumerate() {
                if l >= 1 && !ls.copy {
                    let old = ra[ls.layer - 1].clone();
                    assert_eq!(r[k], old, "layer {} (from {}, copy {})", l, ls.layer, ls.copy);
                }
                if l >= 1 {
                    k += 1;
                }
            }
        }
    }
}

#[test]
fn new_parts_receive_gradients() {
    let be = Cpu::new();
    let mut rng = Rng::new(11);
    let [a, b, _] = chain(1e-6);
    let (wa, sa) = trained_like(&a, &mut rng);
    let g = Growth::new(&a, &b).unwrap();
    let (wb, sb) = (g.weights(&wa, 3), g.state(&sa).unwrap());
    let mut m = model(&be, &b, &wb, &sb);
    let data = batch(&b, 2, &mut rng);
    m.zero_grads(&be);
    m.forward(&be, &data, false);
    m.backward(&be);
    let mut grads = vec![0.0f32; m.layout.arena.total];
    be.read_f32(&m.grads, &mut grads);
    // The zero output projections of new heads, new dimensions and new
    // layers have gradients, so training moves them away from zero.
    let layer = g.global_layers.iter().position(|s| s.copy).unwrap();
    for name in [format!("global.layers.{}.attn.out", layer), "global.layers.0.attn.out".to_string()] {
        let e = m.layout.arena.entries.iter().find(|e| e.name == name).unwrap();
        let (d, d0) = (b.global.dim, a.global.dim);
        let g = &grads[e.offset..e.offset + e.numel()];
        let new_rows: f64 = g[d0 * d..].iter().map(|v| (*v as f64).abs()).sum();
        let new_cols: f64 = (0..d0).flat_map(|r| &g[r * d + d0..(r + 1) * d]).map(|v| (*v as f64).abs()).sum();
        assert!(new_rows > 0.0 && new_cols > 0.0, "{}: {} {}", name, new_rows, new_cols);
    }
}

#[test]
fn new_experts_start_unselected() {
    let mut rng = Rng::new(5);
    let [a, b, _] = chain(1e-6);
    let (wa, sa) = trained_like(&a, &mut rng);
    let g = Growth::new(&a, &b).unwrap();
    let _ = g.weights(&wa, 0);
    let sb = g.state(&sa).unwrap();
    let (e0, e1) = (4, 6);
    for (name, bias) in &sb {
        assert_eq!(bias.len(), e1, "{}", name);
        let lowest_old = bias[..e0].iter().copied().fold(f32::INFINITY, f32::min);
        for &x in &bias[e0..] {
            // sigmoid scores are below 1, so a gap of at least 1 suffices.
            assert!(x <= lowest_old - 1.0, "{}: {:?}", name, bias);
        }
    }
    assert_eq!(sb.len(), b.global.layers - 1);
}

#[test]
fn rejects_shrinking_and_incompatible_targets() {
    let [a, b, _] = chain(1e-6);
    assert!(Growth::new(&b, &a).is_err());
    let mut p = b.clone();
    p.patch = 6;
    assert!(Growth::new(&a, &p).is_err());
    let mut h = b.clone();
    h.global.heads = 6; // head dimension 8 instead of 16
    assert!(Growth::new(&a, &h).is_err());
    let mut k = b.clone();
    k.global.moe.as_mut().unwrap().top_k = 1;
    assert!(Growth::new(&a, &k).is_err());
    let mut f = b.clone();
    f.global.moe.as_mut().unwrap().first_dense = 2;
    assert!(Growth::new(&a, &f).is_err());
}
