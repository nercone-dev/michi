# Optimizer

How the update rules (`src/optim.rs`) work, where they run, what they
cost, and why they are built this way. The settings for users are in
`docs/training.md` ("Optimizer"); the loss comparisons that chose them are
in `michi-1-experiments.md`.

## State and placement

Every parameter has an F32 master weight and two F32 moments `m`, `v` in
one arena (12 bytes per parameter); the model holds BF16 weights and F32
gradients. Checkpoints store the arena as `master`, `m`, `v`
(`optimizer.safetensors`) for every rule, so a checkpoint has one form.

- `placement = "device"` (`DeviceOptimizer`): the arena lives in the
  memory of replica 0 and is updated by fused kernels; nothing crosses
  the bus. Base and Small.
- `placement = "host"` (`AdamW`, `HostMuon`): the arena lives in host
  memory; gradients come down and BF16 weights go up piece by piece,
  overlapped with the host's work. Medium and Large, whose state (12.2
  and 24.4 GB) does not fit next to the model in 16 GB.

Both placements compute every element with the same IEEE operations in
the same order, so their results are bitwise equal (tests
`device_matches_host`, `host_muon_matches_device_muon`, parity test
`adamw_is_exact`). Two consequences:

- Kernels that must match host code use `add_rn` / `mul_rn` / `div_rn`
  and `sqrtf` (`codebase.md`, "Exact arithmetic on GPUs").
- The comparison needs a CPU backend that rounds BF16 like a device
  (`Cpu::rounding()`). The exact `Cpu::new()` keeps weights in f32, while
  the host placement uploads BF16 bits, so on it host and device training
  diverge (42,167 of 51,456 weights differed after 4 steps of Muon); the
  training test therefore uses a tolerance, and bit-equality is tested in
  the unit tests with `Cpu::rounding()`.

## AdamW

β = (0.9, 0.95), ε = 1e-8, decoupled weight decay, gradient clipping by
the global norm. `AdamWStep::apply` is the one definition of an element's
update, used by the host loop and mirrored by the `adamw` kernel.

## Muon

**Which matrices.** Muon updates each 2D matrix of the transformer
blocks separately: q, k and v (split out of the fused `qkv` tensor), the
attention output, the gate and up halves of `w13` and `w2` of dense
feed-forwards, and in MoE layers the router and every expert matrix
(each expert's gate, up and down on its own). AdamW keeps the
embeddings, the head, the norms, the input projections (`in_proj`,
`local_in`, whose rows are patch bytes rather than a hidden space) and
the media projections. `ModelConfig::hidden_matrices` lists the Muon
matrices; a test checks that they cover the block matrices exactly.

**The update.** Nesterov momentum 0.95 (kept in `m`; `v` is unused), the
look-ahead direction normalised by its Frobenius norm (plus `eps` 1e-7),
five Newton–Schulz steps with the quintic coefficients (3.4445, −4.7750,
2.0315) in BF16 products with F32 accumulation, then
`p -= lr·wd·p; p -= lr·0.2·sqrt(max(rows, cols))·O`. The scale gives the
update the RMS of an AdamW update (Liu et al. 2025).

That scale makes the *size* of the updates comparable, not the best
learning rates: on Base, Muon's best rate was 8–16 times AdamW's
(`michi-1-experiments.md`). A configuration that changes `kind` needs its
own rate check.

**What Newton–Schulz computes.** The quintic iteration does not drive
singular values to 1; it maps them into a band. With these coefficients,
singular values in [3e-3, 1] end in about [0.68, 1.13] after five steps
(0.01 → 0.70, 0.3 → 1.08, 0.5 → 0.77), and very small ones are not
orthogonalised (1e-4 → 0.048, 1e-3 → 0.47). The test
`newton_schulz_maps_singular_values` therefore checks `X → U φ⁵(Σ) Vᵀ`
on matrices with known SVDs (6×10 and 12×5) at 1e-4, not an orthogonal
output; the polynomial's steep slope near 0 amplifies f32 error, which
is also why the normalising `eps` matters.

**Kernels** (device path, `kernels/common.h`): `nesterov` (momentum,
writing the look-ahead packed into a BF16 workspace),
`sum_squares_batch` + `normalize` (Frobenius norms), the three batched
products of one step in `NewtonSchulz::run` (A = XXᵀ, or XᵀX when a
matrix has more rows than columns; B = bA + cA²; X' = aX + BX), and
`descend` (decay, update of the F32 master, new BF16 weight).

- The norm is computed on the device: `Backend::sum_squares` reads its
  partial sums back to the host, which would be one synchronisation per
  matrix (hundreds per step). `sum_squares_batch` writes partials per
  chunk and matrix, and `normalize` sums each matrix's partials in a
  fixed order, so runs repeat bitwise.
- The GPU sums the partials in f32 and the CPU reference in f64, so the
  parity tests allow: `nesterov` and `descend` bitwise; `normalize` 1/128
  relative; a whole Newton–Schulz call 2e-2 relative (Frobenius) and
  bitwise repeatable.

**Grouping.** `MuonPlan::pieces` groups all matrices of the same shape,
in layout order, into pieces of up to `optimizer.muon.workspace` elements
(8M by default: Base's 768 × 768 matrices go 14 at a time). Batch size is
what matters for small products on this GPU (below).

**Options considered and not taken:**

- One Muon matrix per fused tensor (`qkv` as one, `w13` as one): it would
  orthogonalise q against k and v (and gate against up), which act as
  separate maps.
- All experts as one matrix: same objection; experts see different tokens.
- Muon for `in_proj` and the head: the Muon papers keep input and output
  layers on AdamW; not tested here.
- Dropping `v` for the Muon matrices (4 bytes per parameter): it would
  change the checkpoint form for one rule, would not bring Medium onto a
  16 GB GPU (its fixed part would still be about 14 GB), and would rule
  out NorMuon.

## NorMuon (`optimizer.muon.row_norm`)

NorMuon (Li et al. 2025, arXiv 2510.05491) normalises each row (output
neuron) of the orthogonalised matrix `O` by a moving average of its mean
square, then scales the whole matrix to an RMS of `rms` (0.2) per unit of
`lr`:

```
v_r  = β·v_r + (1−β)·mean_c(O[r,c]²)        β = row_beta (0.95)
O'   = O[r,·] / (sqrt(v_r) + eps)
O''  = O' / (RMS(O') + eps)                  update = lr·rms·O''
```

This follows the paper's Algorithm 1 (one value per row, averaged over
columns, no bias correction, `eps` after the square root, decoupled
weight decay); the only difference is the `eps` added to the matrix RMS,
which has no practical effect. Weights are stored `[out, in]`, so a row
is an output neuron, as the paper intends. `MuonPlan::scale` drops the
`sqrt(max(rows, cols))` factor when `row_norm` is set, because the matrix
is rescaled anyway.

**Where the statistics live.** In `v`, which plain Muon leaves unused: the
statistics of a matrix sit at the start of that matrix's own range of `v`
(`MuonPiece::row_runs`). They are placed per matrix, not per piece: the
first version placed them per run of a piece, so their position depended
on `workspace`, and changing `workspace` between a save and a resume
would have read another matrix's statistics. The reference test
`normuon_matches_reference_update` runs at two `workspace` sizes.

**Kernels.** `row_stats` (one sum of squares per row and the EMA, grid
rows × batch), `row_total` (the matrix RMS) and `row_scale`. `row_stats`
accumulates `x*x`, which hipcc may contract into FMAs; that is acceptable
because host and device placement run the same GPU kernel, so they stay
bitwise equal, and the CPU reference only needs to agree within the
parity tolerance (`normalize_rows`: `v` 1e-12 absolute / 1e-5 relative,
`O` 1e-6 absolute / 1/128 relative, two passes with `O` reset each time
so BF16 differences do not compound). The grid limit of HIP
(`gridDim.x · blockDim.x < 2^32`) is why `normalize_rows` asserts fewer
than 2^24 rows.

**Validation.** `row_beta` must be in [0, 1) when `row_norm` is set: at
β = 1 the statistics stay 0, every row is divided by `eps`, and the
matrix-wide rescaling hides the error; NaN makes every update NaN.

**Changing the rule on resume is not detected.** Checkpoints do not record
the optimizer settings. Switching `row_norm` on and off between resumes
reuses stale statistics, and switching from NorMuon to AdamW leaves row
statistics in the first entries of each matrix's `v`, which AdamW reads
as second moments (it then takes too small steps on those elements for a
while). `docs/training.md` tells users to switch only at a fresh state;
recording the rule in `state.json` and refusing a mismatch would make
this safe.

## Muon with the optimizer on the host

`HostMuon` keeps the momentum (`m`) and the master weights in host memory
and runs only the orthogonalisation on the GPU. Per piece of matrices of
one shape, per step:

1. the gradients of the piece come down (F32);
2. the host takes the momentum step (`NesterovStep`, the device kernel's
   operations) and writes the F32 look-ahead directions;
3. the first device normalises them and runs Newton–Schulz
   (`MuonWorkspace::orthogonalize`, the same code as the device path),
   and the BF16 result comes back as bits;
4. the host moves the master weights (`DescentStep`).

AdamW then runs over the arena, skipping the Muon matrices
(`AdamW::exclude`), and sends every BF16 weight to the devices. Reading
the next piece and the device's work on one piece overlap with the
host's work on the others. With NorMuon, each matrix's row statistics go
up with its piece and come back with the result (`HostMuon::rows_in`,
`rows_out`).

- The look-ahead goes up as F32 and is normalised on the device. A BF16
  upload would halve that transfer but round before normalisation, and
  the result would no longer equal the device path bit for bit.
- The host loop splits the packed total of a phase into contiguous ranges
  of at least 65,536 elements per thread. The first version split per run
  of matrices and spawned thousands of threads per step.
- Newton–Schulz on the CPU was never an option: it would cost far more
  than the rest of the update.
- Not taken: momentum in BF16 on the device for Medium and Large (Large
  already holds about 12 GB of weights and gradients; lossy), overlapping
  the host step with the next forward pass (stale weights), normalising
  on the host (a second pass over the look-ahead), and the momentum step
  on the device (the same bytes over the bus; it saves host bandwidth only
  if the transfers go straight into the arena).
- Host↔device copies use pageable memory, as the AdamW path does. Pinned
  memory might speed them up; not measured.

## Cost

All on `nercone-desktop` (RX 9060 XT). Plan speeds are those from trained
checkpoints (`performance.md`, "Speeds from trained checkpoints").

**Newton–Schulz products are small, and batch size decides their speed.**
Measured with a standalone harness while another run shared the GPU (so
contended, but comparable among themselves):

| batch × shape | TFLOPS |
|---|---|
| 16 × 768 × 768 | 22.4 |
| 8 × 768 × 768 | 12.9 |
| 3 × 768 × 768 | 10.5 |
| 1 × 768 × 768 | 5.2 |
| 2 × 1536 × 512 (more rows than columns) | 3.6 |
| 1 × 512 × 1536 | 4.0 |

The first version ran one batch per tensor (q, k, v: batch 3): Base's
407 matrices of 768² are about 5.5 TFLOP per step (five steps of three
products), about 70 ms at 80 TFLOPS, but took about 0.35 s. Grouping by shape moved Base from
−6.7% to −5.7% tokens/s against AdamW. Rectangular local matrices remain
the least efficient.

**Device placement** (steps 10–12 of fresh models, after the BLASLt
measurements):

| model, micro_batch × grad_accum | optimizer | tokens/s | `opt` | peak VRAM |
|-------------------------|-----------|----------|-------|-----------|
| Base, 4 × 16 = 64 windows | AdamW     | 159.1K   | 1%    | 13,748 MB |
| Base, 4 × 16 = 64 windows | Muon      | 150.0K (−5.7%) | 3% | 13,873 MB |
| Small, 2 × 32 = 64 windows | Muon   | 114.0K   | 5%    | 15,032 MB |
| Small, 2 × 8 = 16 windows, first version | AdamW | 117.8K | 4% | — |
| Small, 2 × 8 = 16 windows, first version | Muon  | 100.4K | 18% | — |

The Muon step costs a fixed time per optimizer step, so its share falls
with more windows per step. Device memory: about 125 MB of workspace at
the default `workspace`.

The `opt` column undercounts device work. It is `(step time − compute) /
step time`, where `compute` ends with the synchronisation after the
backward passes (`Trainer::log_step`, `train.rs`); the device optimizer's
kernels are launched asynchronously after that and finish inside the
next step's `compute`. That is why Base's `opt` (about 0.1 s) is smaller
than the step-time difference to AdamW (about 0.3 s).

**NorMuon** (steps 7–8 of fresh models, the same build and data for both
arms):

| model, steps | Muon | NorMuon |
|---|---|---|
| Base, 4 × 16 windows, device | 150.5K tokens/s, `opt` 3% | 150.2K (−0.2%), `opt` 4% |
| Large, 2 × 64 windows, host  | 34.9K tokens/s, `opt` 8% | 35.4K (no measurable cost), `opt` 8% |

The per-matrix copies of the row statistics are not visible: on the host
path they overlap with the other pieces, and on the device path they are
a few hundred small copies against about 0.4 s of step time.

**Host placement** (Medium, micro_batch 2, 8 windows per step,
`MICHI_PROFILE=1`):

| version | Muon part of the step | look-ahead | descent | waiting for the device |
|---------|-----------------------|------------|---------|------------------------|
| first (before profiling) | 2.19 s | | | |
| results read as F32            | 1.73 s | 0.64 s | 0.52 s | 0.47 s |
| results read as BF16 bits      | 1.33 s | 0.61 s | 0.41 s | 0.26 s |
| BF16 bits, pieces of 32M elements | 1.58 s | 0.65 s | 0.40 s | 0.28 s |

The first version moved about 48 bytes per Muon parameter through host
memory; reading the results as BF16 bits brought it to about 36, against
about 30 for AdamW, so the step stays bound by host memory bandwidth.
Larger pieces make the overlap coarser and were not kept. Device memory:
one piece's workspace (Medium 15.1 → 15.2 GB).

The host Muon step is a fixed time per optimizer step (Medium about
1.36 s of Muon + 0.41 s of AdamW; Large about 2.62 + 0.70 s). At the real
step (96 and 128 windows), from trained checkpoints: Medium 57.4K
tokens/s with Muon against 58.8K with AdamW, Large 36.3K against 37.0K.
The SFT and long-context speeds of the plan (Medium SFT 49K, Large anneal
34K, Large SFT 28K) are derived from this fixed cost and the measured
per-window time, not measured.

**Short speed runs can blame Muon for the router.** In 3-step runs from
fresh models, Large looked 11% slower with Muon (34.2K against 38.3K),
although its optimizer phase added only about 0.9 s to a 40 s step. The
difference was in the forward and backward passes: AdamW's fresh router
sent up to half of the tokens to one expert (fewer, larger expert
products, faster), Muon's about 41%. Compare optimizers from trained
checkpoints, at the configured step size.
