# Michi 1 experiments

The A/B experiments that set the Michi 1 plan (`michi-1-plan.md`): what was
compared, on which data, the results, and what was adopted. Speeds and
memory are in `performance.md`; optimizer design in `optimizer.md`.

## Method

Each experiment is decided on Base, which is cheap (about 40 minutes per
arm), before Medium and Large, which are most of the time. An experiment is
adopted only if it wins at equal bytes and the gain holds to the end of
its run.

Every arm uses the same setup unless stated: `nercone-desktop`, 1,500
steps of 16 windows of 12,288 bytes (295M tokens), warmup 150 then a
constant rate, weight decay 0.1, seed 1001 and the same data order,
evaluation on 64 held-out sequences every 100 steps (bits per token, which
is bits per byte for text). Arms are made by copying one arm's
configuration and changing only `out_dir` and the setting under test.

**Limits of these results** (read before using any number below):

- **The data is not the training mix.** The A/B corpus
  (`bench/ab/{base,small,val}` on the desktop: 317.6M, 68.7M and 16.1M
  tokens) is text files of the machine itself (documentation, licences,
  headers, Rust sources), shuffled and split by documents. It is much
  more compressible than the planned mix (training loss about 0.7 at step
  1,500), so the results are comparisons between arms, not predictions of
  the real loss. Repeating the key comparisons on a slice of the real
  pretraining mix has not been done.
- **The runs are short.** Short runs favour high learning rates and
  fast-starting rules; the gains are assumed, not shown, to hold over the
  long runs. The first long Base run should be watched against them.
- **Speeds of the A/B arms are not plan speeds.** At 16 windows per step
  the optimizer's fixed cost is a larger share (Base with Muon: 135K
  tokens/s here against 146K at the configured 64 windows); plan speeds are
  in `performance.md`, "Speeds from trained checkpoints".
- The 1,500 steps fit in one pass over `bench/ab/base`. The decay check
  continues to step 1,800, past the end of that pass, so its last ~40M
  tokens are repeated data.

## Planned and rejected experiments

1. **Learning rate**: bracketed for AdamW and Muon; adopted 1.2e-3 for
   Base with Muon ("Learning rate, NorMuon and patch size").
2. **Muon** for the matrices of the blocks: implemented
   (`optimizer.kind = "muon"`, `docs/training.md`, "Optimizer"), measured,
   and adopted for all four language models (with either placement).
   Careful comparisons report about 1.3–1.4x fewer tokens to the same loss
   at 0.1B and about 1.1x at 1.2B against a tuned AdamW (Wen et al. 2025,
   "Fantastic Pretraining Optimizers and Where to Find Them"). NorMuon
   (per-neuron normalisation of the orthogonalised update) is implemented
   (`optimizer.muon.row_norm`) and was measured, but not adopted. A/B:
   "Muon against AdamW" and "Learning rate, NorMuon and patch size".
3. **FP8 matrix products.** RDNA 4 has FP8 WMMA at twice the BF16 rate
   (AMD: 205 against 103 TFLOPS dense), and hipBLASLt supports FP8 on gfx12.
   Measured on `nercone-desktop` at the model's shapes with random data:
   1.3–1.7x faster than BF16 for the large products, 1.28x for the expert
   products of Large. It changes the numerics, so it needs scaling (per row
   or per block, as in DeepSeek-V3) and a loss comparison over a whole Base
   run. Not implemented yet.
4. **Checkpoint averaging (EMA)** at the end of the anneal runs: free at
   training time, reported to help small models (IMU-1, 2026). Not
   implemented yet.

Rejected for Michi 1: multi-token prediction (hurts small models,
Gloeckle et al. 2024; 6-byte patches already predict several bytes),
learned or entropy-based patch boundaries (BLT 2024, H-Net 2025: better
than fixed patches, but a new architecture; for MArch 2), and distillation
from models with restrictive terms (licensing). Patch size 8 was measured
and rejected (below).

## Muon against AdamW

The design of Muon and NorMuon is in `optimizer.md`.

**A/B on Base** (the setup of "Method"; Muon in its first version, one
Newton–Schulz batch per tensor, which changes the speed but not the
result):

| step (tokens) | AdamW 7.5e-5 | AdamW 1.5e-4 | AdamW 3e-4 | AdamW 6e-4 | AdamW 1.2e-3 | AdamW 2.4e-3 | Muon 3e-4 | Muon 6e-4 |
|---|---|---|---|---|---|---|---|---|
| 100 (20M)   | 5.142 | 5.025 | 4.994 | 4.977 | 5.049 | 5.078 | 4.589 | 4.301 |
| 300 (59M)   | 3.898 | 3.853 | 3.753 | 3.831 | 3.926 | 4.035 | 2.714 | 2.406 |
| 500 (98M)   | 3.097 | 2.968 | 2.896 | 3.064 | 3.109 | 3.379 | 1.961 | 1.777 |
| 700 (138M)  | 2.557 | 2.372 | 2.480 | 2.656 | 2.743 | 3.032 | 1.658 | 1.553 |
| 1000 (197M) | 2.132 | 1.962 | 2.087 | 2.301 | 2.486 | 2.704 | 1.446 | 1.303 |
| 1500 (295M) | 1.770 | **1.621** | 1.769 | 1.981 | 2.133 | 2.420 | 1.208 | **1.056** |

- At equal bytes, Muon ends 35% lower than the best AdamW (1.056
  against 1.621). Muon reaches AdamW's final value at about step 620,
  which is 2.4x fewer tokens. It is ahead at every evaluation from the
  first.
- The rates are bracketed for AdamW (best 1.5e-4). Muon's best rate is
  8–16 times higher (later bracket: 1.2e-3–2.4e-3), although its update is
  scaled to the RMS of an AdamW update: the scaling makes the sizes of the
  updates comparable, not the best rates. Changing `optimizer.kind` needs
  its own rate check.
- Muon's gradient norm rises in the first steps after a short warmup
  (2.6 → 9.4 over steps 8–10 in a speed run) while its loss stays below
  AdamW's; it is not a sign of divergence.
- Speed at the real step of 64 windows: 150.0K against 159.1K tokens/s
  (−5.7%), +125 MB of device memory (`optimizer.md`, "Cost").
  In wall-clock time to the same loss, that is still about 2.3x.
- The gap is much larger than the published 1.3–1.4x. Possible reasons,
  not separated: the run is short, at a constant rate and without decay
  (an anneal could close part of the gap); the MoE experts and the router
  may suit Muon unusually well; and AdamW's settings other than the rate
  (β2 0.95, ε 1e-8, warmup 150) were not tuned.

**Decay check** (2026-11-30): the best arm of each rule (AdamW 1.5e-4,
Muon 6e-4) continued from its step-1,500 checkpoint with 300 steps of
decay to 5% of the rate (`sqrt` shape), the same data order and
evaluation:

| step | AdamW 1.5e-4 | Muon 6e-4 |
|------|--------------|-----------|
| 1500 (before decay) | 1.621 | 1.056 |
| 1600 | 1.495 | 0.976 |
| 1700 | 1.439 | 0.928 |
| 1800 (decayed) | **1.401** | **0.904** |

The decay helps both by about the same share (−14%); Muon stays 35% lower.
Muon without any decay (1.056 at step 1,500) is already below decayed
AdamW, and reaches AdamW's decayed value at about step 880 of its constant
phase: at least 2x fewer tokens to the same loss at this scale. Published
comparisons find less (1.3–1.4x at 0.1B, about 1.1x at 1.2B; Wen et al.
2025),
so the plan assumes less than measured (`michi-1-plan.md`, "Compute
budget").

**Growth into Small** (each Base arm at 6e-4 grown with `michi grow`,
then 300 steps of 16 windows on separate data, lr 4e-4, warmup 50; the
grown checkpoint carries weights only, so every arm starts with a fresh
optimizer state):

| arm | Base | Small | step 100 | step 200 | step 300 |
|---|---|---|---|---|---|
| `aa` | AdamW | AdamW | 1.906 | 1.852 | 1.816 |
| `am` | AdamW | Muon  | 1.841 | 1.796 | 1.741 |
| `mm` | Muon  | Muon  | 1.001 | 0.960 | 0.933 |

Switching to Muon after growth costs nothing: `am` is below `aa` from the
first evaluation. The Muon-grown model keeps its lead after growth
(`mm`). These arms used the untuned AdamW Base (6e-4). The opposite
switch (Muon into AdamW) was not measured; it does not arise, because
Muon also runs with the optimizer on the host (`optimizer.md`).

**Decision** (2026-11-30). Muon (`kind = "muon"`) for Base, Small,
Medium and Large, in all three runs of each; the embedding model keeps
AdamW (contrastive fine-tuning of an annealed model, not measured with
Muon). It rests on the gain holding after the decay ("Decay check"), on
Muon running with the optimizer on the host for Medium and Large, and on
its own learning-rate bracket ("Learning rate, NorMuon and patch size");
the other models' rates keep their ratio to Base's.

## Learning rate, NorMuon and patch size (2026-12-01)

The setup of "Method", with the current Muon (grouped Newton–Schulz
batches) and NorMuon (`optimizer.md`). Patch 8 is a model table equal to
Base with `patch = 8`.

| step | Muon 6e-4 | Muon 1.2e-3 | Muon 2.4e-3 | Muon 4.8e-3 | NorMuon 6e-4 | NorMuon 2.4e-3 | NorMuon 4.8e-3 | Muon 6e-4, patch 8 |
|---|---|---|---|---|---|---|---|---|
| 500  | 1.777 | 1.709 | 1.700 | 1.834 | 1.752 | 1.681 | 1.930 | 1.876 |
| 1000 | 1.303 | 1.166 | 1.148 | 1.401 | 1.259 | 1.195 | 1.587 | 1.375 |
| 1500 | 1.056 | 0.951 | **0.943** | 1.173 | 1.009 | 0.973 | 1.443 | 1.156 |

Full curves (every 100 steps, from step 100):

| arm | curve |
|---|---|
| Muon 6e-4 | 4.301 3.093 2.406 1.971 1.777 1.652 1.553 1.447 1.367 1.303 1.244 1.186 1.137 1.073 1.056 |
| Muon 1.2e-3 | 4.056 2.795 2.155 1.859 1.709 1.564 1.446 1.338 1.249 1.166 1.109 1.053 1.025 0.967 0.951 |
| Muon 2.4e-3 | 3.877 2.535 2.100 1.870 1.700 1.551 1.418 1.306 1.220 1.148 1.077 1.033 1.007 0.958 0.943 |
| Muon 4.8e-3 | 4.088 2.518 2.171 1.954 1.834 1.711 1.626 1.564 1.483 1.401 1.339 1.281 1.214 1.151 1.173 |
| NorMuon 6e-4 | 4.270 3.047 2.328 1.952 1.752 1.628 1.508 1.405 1.331 1.259 1.201 1.140 1.083 1.023 1.009 |
| NorMuon 2.4e-3 | 3.983 2.545 2.095 1.876 1.681 1.593 1.464 1.367 1.275 1.195 1.118 1.075 1.039 0.980 0.973 |
| NorMuon 4.8e-3 | 4.161 2.592 2.234 2.064 1.930 1.826 1.764 1.703 1.663 1.587 1.556 1.522 1.498 1.452 1.443 |
| Muon 6e-4, patch 8 | 4.496 3.288 2.577 2.085 1.876 1.699 1.613 1.529 1.458 1.375 1.332 1.270 1.234 1.173 1.156 |

- **Muon's rate is bracketed**: best at 2.4e-3, nearly the same at
  1.2e-3, much worse at 4.8e-3. 1.2e-3 reaches 6e-4's final value at
  about step 1,200 (1.25x fewer tokens). Short runs favour high rates,
  and 2.4e-3 sits next to the unstable 4.8e-3, so the lower-risk 1.2e-3
  is used for Base (other models keep their ratio to Base).
- **Early evaluations mislead.** 4.8e-3 was the best arm at step 200 and
  then fell behind; its loss rose at the end (1.151 → 1.173), the sign of
  a rate at the edge of stability. Choose rates from the end of a run.
- **NorMuon is not adopted.** It beats Muon at 6e-4, but at its own best
  rate (2.4e-3: 0.973) it is worse than Muon at the same rate (0.943); its
  gain at 6e-4 acts like a higher effective rate. The paper reports gains
  at a tuned rate (1.1B: 21.7% fewer steps than AdamW against Muon's
  10.4%; 5.4B: 7.9% fewer than Muon; Li et al. 2025, arXiv 2510.05491), so
  this result is specific to this setup (short runs, compressible data,
  MoE) and may change on real data. It costs no measurable speed
  (`optimizer.md`, "NorMuon") and stays available as
  `optimizer.muon.row_norm`.
- **Patch 8 is not adopted.** It is 19% faster on Base (31.2 against
  37.1 minutes per arm; 18% on Large) but 0.10 bits per byte worse at
  equal bytes. At equal time (patch 6 at about step 1,260: about 1.156,
  interpolated) the two are equal (patch 8: 1.156), so patch 8 saves no
  time for the same loss and needs about 1.2x the bytes, while the data
  pool is already seen almost twice. Whether it holds at equal time over
  long runs, or helps inference speed enough to matter, was not tested.
- The routing of a fresh model is very uneven (step 10 of Muon 6e-4: from
  10 to about 30,000 tokens per expert within a layer) and is balanced by
  step 1,500 (largest share 0.14–0.15; 0.125 is even for 8 experts and
  top-2).
