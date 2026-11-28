//! Sampling from a model.
//!
//! [`Generator::run`] extends a sequence token by token with
//! [`LanguageModel::next_logits`], which lets a model keep work between
//! steps (MArch 1 runs its global stack once per patch, not once per
//! token), and gives the same logits as a full forward pass.

use crate::arch::LanguageModel;
use crate::arch::vocab::Token;
use crate::backend::Backend;
use crate::data::media::MediaItem;
use crate::util::Rng;

#[derive(Clone, Debug)]
pub struct Sampling {
    /// 0: always the most likely token.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens (0: all).
    pub top_k: usize,
    /// Keep only the most likely tokens whose probabilities add up to at
    /// least `top_p` (1: all).
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0 }
    }
}

/// Why [`Generator::run`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// A token of the stop list was generated (it is part of the output).
    Token(Token),
    /// `max_new` tokens were generated.
    Length,
    /// The context of the model is full.
    Context,
}

pub struct Generator;

impl Generator {
    /// Pick a token from logits; `None` when no logit is finite (a
    /// diverged model).
    pub fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> Option<usize> {
        let mut idx: Vec<usize> = (0..logits.len()).filter(|&i| logits[i].is_finite()).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        if idx.is_empty() {
            return None;
        }
        if s.temperature <= 0.0 || idx.len() == 1 {
            return Some(idx[0]);
        }
        let keep = if s.top_k == 0 { idx.len() } else { s.top_k.min(idx.len()) };
        let m = logits[idx[0]];
        let mut w: Vec<f64> = idx[..keep].iter().map(|&i| (((logits[i] - m) / s.temperature) as f64).exp()).collect();
        if s.top_p < 1.0 {
            let total: f64 = w.iter().sum();
            let (mut acc, mut n) = (0.0, 0);
            while n < w.len() && acc < s.top_p as f64 * total {
                acc += w[n];
                n += 1;
            }
            w.truncate(n.max(1));
        }
        let total: f64 = w.iter().sum();
        let mut r = rng.next_f64() * total;
        for (k, &wi) in w.iter().enumerate() {
            if r < wi {
                return Some(idx[k]);
            }
            r -= wi;
        }
        Some(idx[w.len() - 1])
    }

    /// Extend `tokens` (whose media tokens have the payloads `media`, in
    /// index order) by up to `max_new` tokens, calling `emit` for each.
    /// Stops early at any token in `stop`, or when the context is full.
    /// Tokens the model only reads (media) are never generated. Returns an
    /// error when the prompt already fills the context or a media token has
    /// no payload.
    #[allow(clippy::too_many_arguments)]
    pub fn run<B: Backend>(
        be: &B,
        model: &mut dyn LanguageModel<B>,
        tokens: &mut Vec<Token>,
        media: &[MediaItem],
        max_new: usize,
        stop: &[Token],
        s: &Sampling,
        mut emit: impl FnMut(Token),
    ) -> Result<Stop, String> {
        let arch = model.config().arch();
        let vocab = arch.vocab();
        let input_only: Vec<usize> =
            (0..vocab.size()).filter(|&i| vocab.token(i as u16).is_some_and(|t| arch.input_only(t))).collect();
        let needing: Vec<usize> = (0..tokens.len()).filter(|&i| arch.input_only(tokens[i])).collect();
        let given: Vec<usize> = media.iter().map(|m| m.index).collect();
        if needing != given {
            return Err(format!(
                "the prompt has media tokens at {:?} but payloads for {:?}",
                needing, given
            ));
        }
        for m in media {
            let want = arch.payload_len(tokens[m.index]);
            if want != Some(m.values.len()) {
                return Err(format!("the payload of token {} has {} values, not {:?}", m.index, m.values.len(), want));
            }
        }
        let cap = model.max_len();
        if tokens.len() >= cap {
            return Err(format!("the prompt has {} tokens; the model context is {}", tokens.len(), cap));
        }
        let mut rng = Rng::new(s.seed);
        let mut ids: Vec<u16> = tokens.iter().map(|t| t.id()).collect();
        for _ in 0..max_new {
            if ids.len() >= cap {
                return Ok(Stop::Context);
            }
            let mut logits = model.next_logits(be, &ids, media);
            for &i in &input_only {
                logits[i] = f32::NEG_INFINITY;
            }
            let id = Self::sample(&logits, s, &mut rng).ok_or("the model gave no finite logits")?;
            let t = vocab.token(id as u16).expect("the model predicts tokens of its vocabulary");
            tokens.push(t);
            ids.push(t.id());
            emit(t);
            if stop.contains(&t) {
                return Ok(Stop::Token(t));
            }
        }
        Ok(Stop::Length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::march1::tokens::{Media, Tokens};
    use crate::arch::{Arch, Output, Passes};
    use crate::backend::cpu::Cpu;
    use crate::data::media::MediaItem;

    /// Media tokens need payloads: they are never sampled, even when the
    /// model rates them highest, and a prompt with one is refused.
    #[test]
    fn input_only_tokens_are_never_generated() {
        let be = Cpu::new();
        let cfg = Arch::MArch1.preset("tiny").unwrap();
        let mut model = cfg.build(&be, 1, cfg.context_len(), &Passes::Inference, Output::Tokens).unwrap();
        let layout = cfg.layout();
        let mut w = layout.init(1);
        let head = layout.entries.iter().find(|e| e.name == "local.head").unwrap();
        let d = head.shape[1];
        for m in Media::ALL {
            let row = Tokens::media(m).id() as usize;
            w[head.offset + row * d..head.offset + (row + 1) * d].fill(5.0);
        }
        // The local norm output has positive components, so these rows win.
        let norm = layout.entries.iter().find(|e| e.name == "local.norm").unwrap();
        w[norm.offset..norm.offset + d].fill(1.0);
        model.set_weights(&be, &w);
        let s = Sampling { temperature: 1.0, seed: 3, ..Sampling::default() };
        let mut tokens = vec![Tokens::data(b'a')];
        Generator::run(&be, &mut *model, &mut tokens, &[], 12, &[], &s, |_| {}).unwrap();
        assert!(tokens.len() > 1 && tokens.iter().all(|t| Tokens::as_media(*t).is_none()), "{:?}", tokens);
        // A media token needs its payload.
        let mut bad = vec![Tokens::media(Media::Audio)];
        assert!(Generator::run(&be, &mut *model, &mut bad, &[], 1, &[], &s, |_| {}).is_err());
        let payload = MediaItem { index: 0, values: vec![7; Media::Audio.payload()] };
        let mut ok = vec![Tokens::media(Media::Audio)];
        Generator::run(&be, &mut *model, &mut ok, &[payload], 3, &[], &s, |_| {}).unwrap();
        assert_eq!(ok.len(), 4);
    }

    /// `next_logits` gives the logits of a full forward pass at every
    /// position, while it reuses the global state within a patch, with
    /// media payloads, and after the weights change.
    #[test]
    fn next_logits_match_the_forward_pass() {
        use crate::arch::Batch;
        let be = Cpu::new();
        // 40 patches, so that global passes of `DECODE_ROUND` patches are
        // shorter than the context.
        let crate::arch::ModelConfig::MArch1(mut c) = Arch::MArch1.preset("tiny").unwrap();
        c.context = 40;
        let cfg = crate::arch::ModelConfig::MArch1(c);
        let len = cfg.context_len();
        let mut model = cfg.build(&be, 1, len, &Passes::Inference, Output::Tokens).unwrap();
        let mut rng = crate::util::Rng::new(5);
        let mut tokens: Vec<u16> = (0..len).map(|_| Tokens::data((rng.next_f64() * 256.0) as u8).id()).collect();
        // Media at the last position of a patch and at the first of another.
        tokens[5] = Tokens::media(Media::Audio).id();
        tokens[51] = Tokens::media(Media::Visual).id();
        let media = vec![
            MediaItem { index: 5, values: (0..Media::Audio.payload()).map(|i| (i * 7 % 256) as u8).collect() },
            MediaItem { index: 51, values: (0..Media::Visual.payload()).map(|i| (i * 5 % 256) as u8).collect() },
        ];
        for seed in [1, 2] {
            model.set_weights(&be, &cfg.layout().init(seed));
            let batch =
                Batch { b: 1, len, tokens: tokens.clone(), weights: vec![1.0; len], media: media.clone() };
            model.forward(&be, &batch, false);
            let full: Vec<Vec<f32>> = (0..len).map(|k| model.logits_at(&be, k)).collect();
            for k in 0..len {
                let m: Vec<MediaItem> = media.iter().filter(|m| m.index < k).cloned().collect();
                let got = model.next_logits(&be, &tokens[..k], &m);
                for (a, b) in got.iter().zip(&full[k]) {
                    assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "seed {} position {}: {} vs {}", seed, k, a, b);
                }
            }
        }
    }
}
