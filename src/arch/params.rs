//! Parameter arenas: every trainable tensor of a model, its shape, and its
//! offset in one contiguous arena. Architectures build their layout with
//! [`ParamBuilder`]; the optimizer and checkpoints only see [`ParamLayout`].

use crate::util::Rng;

/// Index of a tensor in a [`ParamLayout`].
pub type ParamId = usize;

/// How a tensor is initialised and optimised.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamKind {
    /// Normal(0, std); weight decay applies.
    Matrix { std: f32 },
    /// Normal(0, std); no weight decay.
    Embedding { std: f32 },
    /// Ones; no weight decay.
    Norm,
}

#[derive(Clone, Debug)]
pub struct ParamEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub kind: ParamKind,
}

impl ParamEntry {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn decay(&self) -> bool {
        matches!(self.kind, ParamKind::Matrix { .. })
    }
}

/// `batch` matrices of `rows x cols` elements (row-major), one after another
/// from arena element `offset`: one weight matrix, the parts of a fused one
/// (the query, key and value matrices of an attention layer), or a stack of
/// them (the experts of an MoE layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrices {
    pub offset: usize,
    pub batch: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Matrices {
    /// The matrices of tensor `e` of shape `[rows, cols]` or `[n, rows,
    /// cols]`, with the rows of each split into `parts` equal parts.
    pub fn of(e: &ParamEntry, parts: usize) -> Matrices {
        let (batch, rows, cols) = match e.shape[..] {
            [r, c] => (1, r, c),
            [n, r, c] => (n, r, c),
            _ => panic!("{} is not a matrix or a stack of matrices", e.name),
        };
        assert!(parts > 0 && rows.is_multiple_of(parts), "{}: {} rows do not split into {} parts", e.name, rows, parts);
        Matrices { offset: e.offset, batch: batch * parts, rows: rows / parts, cols }
    }

    /// Elements of one matrix.
    pub fn size(&self) -> usize {
        self.rows * self.cols
    }

    /// The arena range `(start, end)` of all the matrices.
    pub fn range(&self) -> (usize, usize) {
        (self.offset, self.offset + self.batch * self.size())
    }
}

/// The tensors of a model in one arena.
#[derive(Clone, Debug)]
pub struct ParamLayout {
    pub entries: Vec<ParamEntry>,
    /// Arena length in elements (with alignment padding).
    pub total: usize,
}

/// Builds a [`ParamLayout`] tensor by tensor.
pub struct ParamBuilder {
    entries: Vec<ParamEntry>,
    total: usize,
    align: usize,
}

impl ParamBuilder {
    /// Every tensor starts at a multiple of `align` elements.
    pub fn new(align: usize) -> ParamBuilder {
        assert!(align > 0);
        ParamBuilder { entries: Vec::new(), total: 0, align }
    }

    pub fn add(&mut self, name: String, shape: Vec<usize>, kind: ParamKind) -> ParamId {
        assert!(self.entries.iter().all(|e| e.name != name), "duplicate parameter {}", name);
        let n: usize = shape.iter().product();
        self.entries.push(ParamEntry { name, shape, offset: self.total, kind });
        self.total += n.div_ceil(self.align) * self.align;
        self.entries.len() - 1
    }

    pub fn finish(self) -> ParamLayout {
        ParamLayout { entries: self.entries, total: self.total }
    }
}

impl ParamLayout {
    pub fn entry(&self, id: ParamId) -> &ParamEntry {
        &self.entries[id]
    }

    /// Number of parameters (without alignment padding).
    pub fn count(&self) -> usize {
        self.entries.iter().map(|e| e.numel()).sum()
    }

    /// Initial values in f32 for the whole arena (padding is zero).
    pub fn init(&self, seed: u64) -> Vec<f32> {
        let mut out = vec![0.0f32; self.total];
        for (i, e) in self.entries.iter().enumerate() {
            // One stream per tensor: adding a tensor does not change the others.
            let mut rng = Rng::new(seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let dst = &mut out[e.offset..e.offset + e.numel()];
            match e.kind {
                ParamKind::Matrix { std } | ParamKind::Embedding { std } => {
                    for v in dst {
                        *v = (rng.normal() * std as f64) as f32;
                    }
                }
                ParamKind::Norm => dst.fill(1.0),
            }
        }
        out
    }

    /// `(start, end)` arena ranges that receive weight decay, in order.
    pub fn decay_ranges(&self) -> Vec<(usize, usize)> {
        self.entries.iter().filter(|e| e.decay()).map(|e| (e.offset, e.offset + e.numel())).collect()
    }

    /// Per-element weight-decay mask.
    pub fn decay_mask(&self) -> Vec<bool> {
        let mut m = vec![false; self.total];
        for (s, e) in self.decay_ranges() {
            m[s..e].fill(true);
        }
        m
    }
}
