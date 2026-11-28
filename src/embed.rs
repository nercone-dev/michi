//! Embedding many sequences with a model built for [`Output::Embedding`].
//!
//! Sequences are sorted by length and cut into micro-batches, so that each
//! micro-batch is padded only to the length its longest sequence needs.
//! Padded lengths are rounded up to a multiple of [`ROUND`] sequence units
//! (the model's `seq_multiple`), which bounds the number of distinct shapes
//! a backend sees (and the matrix-product plans it caches).
//!
//! [`Output::Embedding`]: crate::arch::Output::Embedding

use crate::arch::{LanguageModel, Pooling};
use crate::backend::Backend;

/// Padded lengths are multiples of this many sequence units.
pub const ROUND: usize = 16;

/// Micro-batches over a list of sequences.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedPlan {
    /// `(sequence indices, padded length in tokens)` of each micro-batch.
    pub batches: Vec<(Vec<usize>, usize)>,
}

impl EmbedPlan {
    /// Plan micro-batches of at most `micro_batch` sequences. `need[i]` is
    /// the length sequence `i` needs (`LanguageModel::embed_len`), each at
    /// most `max_len`; `unit` is the model's `seq_multiple`.
    pub fn new(need: &[usize], micro_batch: usize, unit: usize, max_len: usize) -> EmbedPlan {
        assert!(micro_batch > 0 && unit > 0);
        let mut order: Vec<usize> = (0..need.len()).collect();
        order.sort_by_key(|&i| (need[i], i));
        let step = unit * ROUND;
        let batches = order
            .chunks(micro_batch)
            .map(|c| {
                let longest = c.iter().map(|&i| need[i]).max().unwrap();
                assert!(longest <= max_len, "a sequence needs {} tokens, more than {}", longest, max_len);
                (c.to_vec(), longest.div_ceil(step).saturating_mul(step).min(max_len))
            })
            .collect();
        EmbedPlan { batches }
    }

    /// The longest sequence (tokens) a model can embed within `max_len`.
    pub fn max_tokens<B: Backend>(model: &dyn LanguageModel<B>, max_len: usize) -> usize {
        // `embed_len` grows with the length; find the last length that fits.
        let (mut lo, mut hi) = (0usize, max_len);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if model.embed_len(mid) <= max_len { lo = mid } else { hi = mid - 1 }
        }
        lo
    }

    /// Run `batches` (from a plan over `seqs`) on one model; returns the
    /// embeddings of each batch, in order.
    pub fn run<B: Backend>(
        be: &B,
        model: &mut dyn LanguageModel<B>,
        seqs: &[Vec<u16>],
        batches: &[(Vec<usize>, usize)],
        pooling: Pooling,
    ) -> Vec<Vec<f32>> {
        batches
            .iter()
            .map(|(idx, len)| {
                let b: Vec<Vec<u16>> = idx.iter().map(|&i| seqs[i].clone()).collect();
                model.embed_forward(be, &b, *len, pooling, false);
                model.embeddings(be)
            })
            .collect()
    }

    /// Scatter per-batch embeddings back to sequence order (`rows` rows of
    /// `d` values).
    pub fn assemble(&self, parts: &[Vec<f32>], rows: usize, d: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * d];
        for ((idx, _), part) in self.batches.iter().zip(parts) {
            for (j, &i) in idx.iter().enumerate() {
                out[i * d..(i + 1) * d].copy_from_slice(&part[j * d..(j + 1) * d]);
            }
        }
        out
    }

    /// Embed every sequence on one model (in batches of `model.max_batch()`).
    /// Each sequence must fit `model.max_len()`.
    pub fn embed_all<B: Backend>(
        be: &B,
        model: &mut dyn LanguageModel<B>,
        seqs: &[Vec<u16>],
        pooling: Pooling,
    ) -> Vec<f32> {
        let need: Vec<usize> = seqs.iter().map(|s| model.embed_len(s.len())).collect();
        let unit = model.config().seq_multiple();
        let plan = EmbedPlan::new(&need, model.max_batch(), unit, model.max_len());
        let parts = Self::run(be, model, seqs, &plan.batches, pooling);
        plan.assemble(&parts, seqs.len(), model.embedding_dim())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_sorts_rounds_and_covers_every_sequence() {
        let need = [12, 6, 300, 18, 6, 96];
        let p = EmbedPlan::new(&need, 2, 6, 1000);
        // Sorted by need (ties by index), rounded up to multiples of 96.
        assert_eq!(p.batches, vec![(vec![1, 4], 96), (vec![0, 3], 96), (vec![5, 2], 384)]);
        // The cap: never longer than max_len.
        let p = EmbedPlan::new(&need, 4, 6, 300);
        assert_eq!(p.batches.last().unwrap().1, 300);
        let parts = vec![vec![1.0, 4.0, 0.0, 3.0], vec![5.0, 2.0]];
        assert_eq!(p.assemble(&parts, 6, 1), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }
}
