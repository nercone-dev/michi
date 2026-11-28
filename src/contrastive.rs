//! The contrastive loss of embedding training, computed on the host.
//!
//! InfoNCE with in-batch negatives (van den Oord et al., 2018; the form used
//! for text embeddings by E5 and similar models): every embedding is
//! normalised to unit length, and query `g` is scored against every
//! candidate `c` of the batch (the positives and hard negatives of all
//! groups) with `cos(q_g, c) / temperature`. The loss is the cross entropy
//! of picking the query's own positive, averaged over the queries. With
//! `symmetric`, the positives are also scored against all queries, and the
//! two losses are averaged.
//!
//! The batch's embeddings are small (thousands of rows), so the loss and
//! its exact gradient are computed in f64 on the host; only the gradient of
//! the embeddings goes back to the devices. Rows are processed in parallel
//! without shared sums, so the result does not depend on the thread count.

/// The rows of one group in the embedding matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupRows {
    pub query: usize,
    pub positive: usize,
    pub negatives: Vec<usize>,
}

/// Loss, accuracy and the gradient of the loss with respect to the
/// (unnormalised) embeddings.
#[derive(Clone, Debug)]
pub struct InfoNce {
    pub loss: f64,
    /// Fraction of queries whose best-scoring candidate is their positive.
    pub accuracy: f64,
    pub grad: Vec<f32>,
}

/// Scores of a set of anchors against a set of candidates, and the cross
/// entropy of each anchor picking its target candidate.
struct Direction<'a> {
    anchors: &'a [usize],
    candidates: &'a [usize],
    /// Index into `candidates` of each anchor's target.
    targets: &'a [usize],
}

impl InfoNce {
    /// `emb` holds `rows` embeddings of length `d`; `groups` say which rows
    /// are queries, positives and negatives (each row in at most one role).
    pub fn compute(emb: &[f32], d: usize, groups: &[GroupRows], temperature: f64, symmetric: bool) -> InfoNce {
        assert!(d > 0 && emb.len().is_multiple_of(d) && !groups.is_empty() && temperature > 0.0);
        let rows = emb.len() / d;
        // Unit vectors and norms.
        let mut unit = vec![0.0f64; emb.len()];
        let mut norm = vec![0.0f64; rows];
        for r in 0..rows {
            let e = &emb[r * d..(r + 1) * d];
            let n = e.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(1e-12);
            norm[r] = n;
            for (u, &x) in unit[r * d..(r + 1) * d].iter_mut().zip(e) {
                *u = x as f64 / n;
            }
        }
        let queries: Vec<usize> = groups.iter().map(|g| g.query).collect();
        let positives: Vec<usize> = groups.iter().map(|g| g.positive).collect();
        let mut candidates = positives.clone();
        for g in groups {
            candidates.extend_from_slice(&g.negatives);
        }
        let own: Vec<usize> = (0..groups.len()).collect();
        let mut dirs = vec![Direction { anchors: &queries, candidates: &candidates, targets: &own }];
        if symmetric {
            dirs.push(Direction { anchors: &positives, candidates: &queries, targets: &own });
        }
        // Gradient with respect to the unit vectors.
        let mut dunit = vec![0.0f64; emb.len()];
        let mut loss = 0.0f64;
        let mut correct = 0usize;
        let weight = 1.0 / (dirs.len() * groups.len()) as f64;
        for (i, dir) in dirs.iter().enumerate() {
            let (l, c) = Self::direction(&unit, d, dir, 1.0 / temperature, weight, &mut dunit);
            loss += l * weight;
            // Accuracy is that of the queries (the first direction).
            if i == 0 {
                correct = c;
            }
        }
        // Through the normalisation: de = (du - u (u . du)) / |e|.
        let mut grad = vec![0.0f32; emb.len()];
        for r in 0..rows {
            let (u, du) = (&unit[r * d..(r + 1) * d], &dunit[r * d..(r + 1) * d]);
            let dot: f64 = u.iter().zip(du).map(|(a, b)| a * b).sum();
            for i in 0..d {
                grad[r * d + i] = ((du[i] - u[i] * dot) / norm[r]) as f32;
            }
        }
        InfoNce { loss, accuracy: correct as f64 / groups.len() as f64, grad }
    }

    /// The summed cross entropy of one direction and the number of anchors
    /// whose best candidate is their target; adds `weight` times the
    /// gradient of the summed loss into `dunit`.
    fn direction(unit: &[f64], d: usize, dir: &Direction, inv_t: f64, weight: f64, dunit: &mut [f64]) -> (f64, usize) {
        let (na, nc) = (dir.anchors.len(), dir.candidates.len());
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(na.max(1));
        let row = |r: usize| &unit[r * d..(r + 1) * d];
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        // dlogits[a][c] = weight * (softmax - onehot), per anchor.
        let per = na.div_ceil(threads);
        let parts: Vec<(f64, usize, Vec<f64>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..na)
                .step_by(per)
                .map(|start| {
                    sc.spawn(move || {
                        let end = (start + per).min(na);
                        let mut dl = vec![0.0f64; (end - start) * nc];
                        let (mut loss, mut correct) = (0.0f64, 0usize);
                        for a in start..end {
                            let q = row(dir.anchors[a]);
                            let logits: Vec<f64> = dir.candidates.iter().map(|&c| dot(q, row(c)) * inv_t).collect();
                            let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                            let z: f64 = logits.iter().map(|&x| (x - m).exp()).sum();
                            let lse = m + z.ln();
                            let t = dir.targets[a];
                            loss += lse - logits[t];
                            // Ties count as wrong unless the target is the first best.
                            let best = (0..nc).fold(0, |b, c| if logits[c] > logits[b] { c } else { b });
                            correct += (best == t) as usize;
                            let out = &mut dl[(a - start) * nc..(a - start + 1) * nc];
                            for c in 0..nc {
                                out[c] = weight * ((logits[c] - lse).exp() - (c == t) as usize as f64);
                            }
                        }
                        (loss, correct, dl)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut dl = Vec::with_capacity(na * nc);
        let (mut loss, mut correct) = (0.0f64, 0usize);
        for (l, c, part) in parts {
            loss += l;
            correct += c;
            dl.extend_from_slice(&part);
        }
        // d anchor_a += inv_t * sum_c dl[a][c] u_c; d cand_c += inv_t * sum_a dl[a][c] u_a.
        // Each output row is a sum in a fixed order, computed by one thread.
        let mut targets: Vec<(usize, bool, usize)> = (0..na).map(|a| (dir.anchors[a], true, a)).collect();
        targets.extend((0..nc).map(|c| (dir.candidates[c], false, c)));
        let per = targets.len().div_ceil(threads);
        let rows: Vec<(usize, Vec<f64>)> = std::thread::scope(|sc| {
            let dl = &dl;
            let hs: Vec<_> = targets
                .chunks(per)
                .map(|chunk| {
                    sc.spawn(move || {
                        chunk
                            .iter()
                            .map(|&(r, is_anchor, i)| {
                                let mut g = vec![0.0f64; d];
                                let terms: Box<dyn Iterator<Item = (f64, usize)>> = if is_anchor {
                                    Box::new((0..nc).map(|c| (dl[i * nc + c], dir.candidates[c])))
                                } else {
                                    Box::new((0..na).map(|a| (dl[a * nc + i], dir.anchors[a])))
                                };
                                for (w, other) in terms {
                                    for (gi, &u) in g.iter_mut().zip(row(other)) {
                                        *gi += w * u;
                                    }
                                }
                                (r, g)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        for (r, g) in rows {
            for (dst, v) in dunit[r * d..(r + 1) * d].iter_mut().zip(g) {
                *dst += inv_t * v;
            }
        }
        (loss, correct)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::Rng;

    fn groups(n: usize, negatives: usize) -> (Vec<GroupRows>, usize) {
        let mut r = 0;
        let mut out = Vec::new();
        for _ in 0..n {
            let g = GroupRows { query: r, positive: r + 1, negatives: (r + 2..r + 2 + negatives).collect() };
            r += 2 + negatives;
            out.push(g);
        }
        (out, r)
    }

    /// The loss against a direct transcription of the definition.
    fn reference(emb: &[f32], d: usize, gs: &[GroupRows], t: f64, symmetric: bool) -> f64 {
        let unit = |r: usize| {
            let e: Vec<f64> = emb[r * d..(r + 1) * d].iter().map(|&x| x as f64).collect();
            let n = e.iter().map(|x| x * x).sum::<f64>().sqrt();
            e.into_iter().map(move |x| x / n).collect::<Vec<_>>()
        };
        let cos = |a: usize, b: usize| unit(a).iter().zip(unit(b)).map(|(x, y)| x * y).sum::<f64>();
        let ce = |anchor: usize, cands: &[usize], target: usize| {
            let z: f64 = cands.iter().map(|&c| (cos(anchor, c) / t).exp()).sum();
            -(cos(anchor, target) / t).exp().ln() + z.ln()
        };
        let mut cands: Vec<usize> = gs.iter().map(|g| g.positive).collect();
        cands.extend(gs.iter().flat_map(|g| g.negatives.iter().copied()));
        let queries: Vec<usize> = gs.iter().map(|g| g.query).collect();
        let fwd: f64 = gs.iter().map(|g| ce(g.query, &cands, g.positive)).sum::<f64>() / gs.len() as f64;
        if !symmetric {
            return fwd;
        }
        let bwd: f64 = gs.iter().map(|g| ce(g.positive, &queries, g.query)).sum::<f64>() / gs.len() as f64;
        (fwd + bwd) / 2.0
    }

    #[test]
    fn loss_and_gradient_match_the_definition() {
        let mut rng = Rng::new(5);
        let d = 7;
        for (n, negs, symmetric) in [(3, 0, false), (4, 2, false), (5, 1, true)] {
            let (gs, rows) = groups(n, negs);
            let emb: Vec<f32> = (0..rows * d).map(|_| rng.normal() as f32).collect();
            let t = 0.3;
            let r = InfoNce::compute(&emb, d, &gs, t, symmetric);
            let expect = reference(&emb, d, &gs, t, symmetric);
            assert!((r.loss - expect).abs() < 1e-9, "loss {} vs {}", r.loss, expect);
            // Central differences in f64 through the f32 inputs.
            for i in 0..emb.len() {
                let h = 1e-3f32;
                let mut e = emb.clone();
                e[i] += h;
                let up = reference(&e, d, &gs, t, symmetric);
                e[i] -= 2.0 * h;
                let down = reference(&e, d, &gs, t, symmetric);
                let fd = (up - down) / (2.0 * h as f64);
                assert!(
                    (fd - r.grad[i] as f64).abs() < 1e-4 + 1e-3 * fd.abs(),
                    "element {}: {} vs {}",
                    i,
                    r.grad[i],
                    fd
                );
            }
        }
    }

    #[test]
    fn accuracy_counts_positives_that_score_best() {
        // Two groups: query 0 = positive 1, query 2 = positive 3 (orthogonal).
        let emb = [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0];
        let (gs, _) = groups(2, 0);
        let r = InfoNce::compute(&emb, 2, &gs, 0.1, false);
        assert_eq!(r.accuracy, 1.0);
        // Swapping the positives makes both wrong.
        let emb = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        assert_eq!(InfoNce::compute(&emb, 2, &gs, 0.1, false).accuracy, 0.0);
        // Scale does not change the loss (cosine similarity).
        let a = InfoNce::compute(&emb, 2, &gs, 0.1, true).loss;
        let scaled: Vec<f32> = emb.iter().map(|x| x * 5.0).collect();
        assert!((InfoNce::compute(&scaled, 2, &gs, 0.1, true).loss - a).abs() < 1e-12);
    }
}
