# Training speed

What makes training fast on one GPU, what was measured, and which options
were tried and dropped. The settings a run chooses are explained for users
in `docs/training.md` ("Memory and speed settings"); this file records the
reasons. The optimizer's cost is in `optimizer.md`; how to measure on the
test machine without fooling yourself is in `development.md`.

All numbers are from an AMD Radeon RX 9060 XT (gfx1200, 16 GB, ROCm 7.2,
32 CUs, about 90 TFLOPS of BF16 WMMA measured with independent chains of
`v_wmma_f32_16x16x16_bf16`, about 320 GB/s), Michi 1 Base unless stated,
sequences of 12288 tokens.

## Result

| change                                      | Base tokens/s (8 windows/step) |
|---------------------------------------------|---------------------------|
| starting point                              | 55.9K |
| optimizer on the device                     | 70.8K |
| both stacks store their activations         | 89.5K |
| global flash attention (padding, transposes, prefetch, select-based `f2bf`) | 111.1K |
| local attention (one 32-thread group per patch and head) | 116.6K |
| embedding backward (counting sort), RoPE tables | 124.0K |
| split-K for long weight-gradient products   | 131.8K |
| flash attention with 8 waves per workgroup  | 143.5K |
| measured choice of the BLASLt algorithm     | 149.5K |

With a real step (64 windows, micro_batch 4, everything stored, optimizer
on the device) Base reaches 159K tokens/s (34 TFLOPS as the log counts
them). Small went from 42.6K to 120.9K tokens/s (8 windows/step). The
losses of the first steps agree with the starting point to the fourth
decimal (exp rounding of the attention differs); with the optimizer and
storage changes alone they are bitwise equal.

The figures in this table and in the sections below come from fresh
models, whose uneven routing makes them about 4–6% faster than trained ones
("Speeds from trained checkpoints"); they compare changes with each
other, not with the plan.

**Where the time goes.** Large per-shape gains shrink end to end: the
BLASLt algorithm choice made some shapes up to 2.5x faster (4096 × 768 ×
768: 25 → 62 TFLOPS) but the step only 4% faster, because those shapes
are a small share of it. Element-wise kernels already run near the
memory bandwidth (Base, per micro-batch: swiglu 0.79 ms, swiglu_bwd 1.26,
rmsnorm 0.29, rmsnorm_bwd 0.59, cross_entropy 0.34, to_bf16 0.27,
rows_heads 0.05, router 0.006 ms), which is why only the embedding
backward and RoPE were rewritten. A larger micro-batch helps little once
everything is stored (Base micro_batch 4 against 2: +3%), so kernel
launch overhead is not the limit.

**Peak of the GPU.** Independent WMMA chains are needed to approach the
peak: 66 TFLOPS with one chain per wave (64 blocks), 92 TFLOPS with 8
chains (1,024 blocks).

## Optimizer on the device (`optimizer.placement`)

The host optimizer moves 6 bytes per parameter over PCIe per step and then
updates 30 bytes per parameter of host memory; for Base that took 0.37 s
of a 1.76 s step (8 windows). The fused kernel (`adamw` in
`kernels/common.h`) reads and writes the same 30 bytes per parameter in
device memory, about 24 ms for Base, and nothing crosses the bus.

- The kernel and the host optimizer compute every element with the same
  IEEE operations in the same order (`AdamWStep::apply`), so their results
  are bitwise equal (`optim::tests::device_matches_host`, parity test
  `adamw_is_exact`). That needed two compiler details of HIP (FMA
  contraction of `__fmul_rn` + `__fadd_rn`, and an inexact `__fsqrt_rn`):
  `codebase.md`, "Exact arithmetic on GPUs".
- With several devices, replica 0 holds the state and the other replicas
  receive the new weights as f32 values (exact for BF16, and also for the
  exact CPU backend, which does not round weights).
- The state costs 12 bytes per parameter of device memory: Base 3.1 GB,
  Small 6.1 GB, Medium 12.2 GB, Large 24.4 GB. Medium and Large do not fit
  a 16 GB GPU with it; they keep `placement = "host"` there.

## Storing activations (`store_activations`)

Recomputing every block in the backward pass costs a forward pass, a
quarter of the training FLOPs. Storing the activations of a stack instead
(`Acts` in `stack.rs`, one set per block) removes that work at a memory
cost per sequence of 12288 tokens of (estimate, checked against the
measured peaks within 2%):

| model  | recompute | store global | store both | weights, gradients, optimizer on the device |
|--------|-----------|--------------|------------|------|
| Base   | 0.82 GB   | 1.70 GB      | 2.10 GB    | 4.7 GB  |
| Small  | 0.85 GB   | 1.92 GB      | 2.52 GB    | 9.2 GB  |
| Medium | 1.15 GB   | 3.08 GB      | 4.09 GB    | 18.3 GB |
| Large  | 1.24 GB   | 3.64 GB      | 4.90 GB    | 36.6 GB |

Plus about 0.6 GB of workspace and scratch. Measured peaks on the RX 9060
XT, optimizer on the device: Base micro_batch 2 recompute 7.1 GB, stored
9.6 GB; micro_batch 4 recompute 8.8 GB, stored 13.7 GB; Small micro_batch
2 stored 14.9 GB.

- Per stack, because the trade differs: the local stack runs per token and
  holds 30-40% of the stored memory for about 30% of the FLOPs (Base:
  storing only global 83K, only local 75K, both 89K tokens/s).
- Both modes give bitwise the same losses and gradients
  (`stored_activations_match_recomputation` in `tests/gradcheck.rs`):
  recomputation is deterministic and runs the same kernels.
- The global stack's blocks share one buffer for q, k, v in rows: its
  backward pass reads them in head layout (`heads`), which is stored.
- `train_flops_per_token` counts 3 forward passes for stored stacks and
  for the parts outside the blocks (projections, head), which are never
  recomputed; the TFLOPS of the log are therefore comparable across modes.

## Global attention (HIP, `kernels.hip`)

2 sequences x 6 heads x 2048 positions x 128 dimensions (Base, micro_batch 2):

| step | forward | dq | dk/dv |
|------|---------|----|-------|
| starting point (4 waves, transposes in LDS) | 1.57 ms | 5.49 ms (whole backward) | |
| padded LDS rows, transposed operands from `heads_t`, longest blocks first | 0.76 | 1.46 | 1.44 |
| select-based `f2bf`, `v_exp_f32` without range reduction | 0.63 | 1.34 | 1.39 |
| next tile fetched into registers during the current one | 0.49 | 1.07 | 1.39 |
| 8 waves per workgroup | 0.35 | 0.50 | 1.05 |

- Unpadded LDS rows of 256 bytes put the 16 rows of a WMMA operand into the
  same banks; a 16-byte pad spreads them. The old kernels also built the
  transposed tiles with 2-byte LDS stores that hit one bank per wave;
  transposing K, V, Q and dO once per call (`heads_t`, about 0.04 ms each)
  turns every LDS fill into 16-byte copies.
- `f2bf` with an early return for NaN compiled into a divergent branch per
  element; a select gives the same bits.
- Causal blocks have unequal work; launching the longest first shortens
  the tail.
- 8 waves per workgroup share each K/V (or Q/dO) tile among twice as many
  rows and halve the per-thread fetch. 16 waves gave the same times and
  fewer workgroups for short sequences.
- Kept although no change was measurable: conditional rescaling of the
  output accumulator (skipped exactly when no lane's maximum grew, since
  the factor would be exactly 1) and masking only on diagonal blocks; both
  remove work.
- Tried and dropped: two partial accumulators for the score product (no
  change: the compiler already overlaps the WMMA chain), the dk/dv
  kernel's V operand in LDS instead of registers (the compiler hoisted the
  loads back into registers and spilled more: 1.39 to 2.03 ms), and
  prefetching all three tiles in dq (spilled; two of three are prefetched).
- The dk/dv kernel uses all 256 VGPRs (its accumulators alone are 128) and
  spills about 60 bytes per lane; it is the largest attention kernel left.
  A 64-row query block would need about 71.7 KB of LDS against the 64 KB
  limit per workgroup, so `FA_QBLOCK` stays 32. Splitting it by head
  dimension was rejected: S = QKᵀ and dP need the whole head dimension, so
  both halves would recompute them (about 1.5x the FLOPs).
- The forward pass was bound by load latency: with the K/V loads removed
  (an experiment, wrong results) it took 0.47 ms instead of 0.77, so about
  0.3 ms was waiting for global memory, which the register prefetch then
  hid. Register use by stage: forward 144 VGPRs at first, 248 (occupancy
  3) with the prefetch; dq with three prefetched tiles spilled 216
  bytes per lane (1.34 → 1.65 ms), with two 16 bytes (1.07 ms).

The CUDA backend still computes global attention with cuBLASLt products
and a materialised score matrix; none of this applies to it.

## Local attention (`kernels/common.h`)

The old kernels used a 128-thread block per (patch, head) with patches of
6 tokens, so most threads idled: 1.41 ms forward, 3.04 ms backward for
Base's local stack (24576 tokens, 4 heads of 128). One group of 32 threads
per (patch, head), each holding 4 dimensions of every row in registers,
reduces dot products with shuffles: 0.36 ms and 0.63 ms, close to the
memory traffic. The kernels are instantiated for every patch size 1..=16 so
that the per-row arrays have constant indices and stay in registers. That
holds for the presets' patches (6); the backward of patches above about 10
keeps `P x P` probabilities and gradients per thread and spills.

## Embedding backward

The old kernel ran one block per vocabulary entry, each scanning all rows:
8.5 ms (local, 24576 rows x 512) and 4.8 ms (global, x 192) per
micro-batch. A counting sort of the rows by id (count per chunk, scan,
stable scatter; integers only) followed by one sum per id over its rows
takes 0.45 ms and 0.29 ms. Frequent ids (spaces) have thousands of rows,
so each sum runs as 8 interleaved partial sums added in a fixed order
(the most frequent id held about 20% of the rows; with one sum per id the
kernel took 1.49 and 0.97 ms). Rejected: atomics (nondeterministic) and a
sort on the host (two synchronisations per micro-batch).

## RoPE

`powf` and `sincosf` per element cost 0.71 ms per local call. A table of
cosines and sines per `(head_dim, theta)`, holding the positions of the
longest sequence seen so far (generation and embedding see many lengths;
one table per length grew without bound), built once on the
host with exactly the CPU reference's f32 operations, takes 0.35 ms and is
closer to the reference than the device's `sincosf`.

## Matrix products

- **Split-K for weight gradients.** `dW += dY^T X` of the local stack has
  an inner dimension of 24576 rows (micro_batch 2) and an output of
  1536 x 512 or 3072 x 512; hipBLASLt ran it at about 22 TFLOPS against
  60-70 for other products. Splitting the inner dimension into parts (one
  batched product into scratch, then an ordered sum: deterministic) helped
  only for outputs with fewer rows than columns (22 to 59 TFLOPS for
  512 x 1536), and slowed products of other layouts. So only this layout
  is split, and when m > n the parts compute the transposed product (the
  same operand layout), whose sum writes the transpose back: 22 to 58-60
  TFLOPS for both local shapes.
- **Measured algorithm choice (`tune_gemm`).** For several shapes the
  library's first heuristic candidate was far from its best one (4096 x
  768 x 768: 25 against 62 TFLOPS). The backend measures up to 16
  candidates once per shape on the real operands (into scratch when the
  product accumulates) and records the choice in `out_dir/gemm-device-N.json`.
  Choosing by timing alone would let timing noise pick different
  algorithms after a restart, whose results differ in rounding, so the
  file keeps resumed runs exact. Base measured 410 shapes in about 7 s in
  its first step; MoE expert products keep producing new shapes (rows per
  expert are data-dependent multiples of `row_align`), each measured once.
  The file records candidate indices, which hold for one GPU model and
  library version; a recorded index that no longer exists is measured
  again with a warning. Recording the device and library identity in the
  file would make such moves explicit; not done yet.
- A product that accumulates is measured on a temporary output (up to a few
  hundred MB for the local stack), which raises the memory peak of the
  first steps slightly.
- A resumed run is still slow in its first step even with the recorded
  choices (about 30K tokens/s for Base): plan creation for about 410
  shapes, scratch growth and the RoPE tables take about 3 s.
- The product of the head's input gradient is slow because its inner
  dimension, the vocabulary (269), is not a multiple of 8; accepted.
- The same products run faster in a standalone hipBLASLt program (57–75
  TFLOPS with random data) than inside training (45–60); not explained
  (layout, alignment and data are candidates).
- Rejected: a timing choice without a file (nondeterministic restarts),
  and re-measuring on every start.

## Chunked local passes (`chunk_tokens`)

The local stack attends only inside a 6-byte patch, so it and the head can
run on any whole patches at a time. When the local stack recomputes its
activations, the model runs it (forward, then in the backward pass head,
blocks and inputs) on `chunk_tokens` tokens at a time, and the stack's
workspace and the token-level gradient buffers hold one chunk instead of
the micro-batch. Large at micro_batch 2: 15.5 to 14.6 GB at the same
speed; the context of Large could be doubled (24,576 bytes, micro_batch 1:
14.6 GB, measured). A storing local stack keeps every block's activations
and runs in one pass. Results are equal up to the summation order of the
weight gradients (`chunked_local_passes_match_one_pass`).
Large's context at 3x (about 15.4 GB, estimated) is too tight and at 4x
(about 16.3 GB) does not fit.

## Host optimizer (Medium and Large on 16 GB)

Large's host step takes 2.4 s: 2.27 s in the update loop and almost
nothing waiting for transfers. The loop moves 30 bytes per parameter
(read gradient, master weight and two moments; write the three and the
BF16 weight), about 27 GB/s on this DDR4 machine, which is its memory
bandwidth. Removing per-element branches (straight loops per updated
segment, select-based `Bf16::from_f32`, bitwise the same results), AVX2
(`-C target-cpu=native`, not made the default because the binary must run
on every supported CPU) changed nothing measurable, and larger pieces were
slightly slower (64M elements: 2.68 s against 2.46 s; the overlap gets
coarser). One thread copies about 4.3 GB/s; the update needs all threads
to reach the bandwidth. Also considered for the host path and not done:
pinned host memory, overlapping the host update with the next forward
pass (which needs the new weights), BF16 moments (changes the numerics),
and offloading gradients per micro-batch for Large (about 8 GB of PCIe
traffic per step).
Only fewer bytes per parameter would help (BF16 moments, or Muon's single
moment), which changes the numerics; the configured step sizes keep the
share near 6% with AdamW (about 8% with Muon, `optimizer.md`).

## Muon and NorMuon

The cost of Muon's Newton–Schulz step, of NorMuon and of Muon with the
optimizer on the host is in `optimizer.md`, "Cost".

## Patch size 8 (measured, not used)

The global stack runs once per patch, so 8-byte patches cut its FLOPs and
its attention length per byte by a quarter against 6. Measured with the
Large shapes (2 × 64 windows of 12,288 bytes, host optimizer, Muon, fresh
models): 41.4K against 35.0K tokens/s (+18%) and 14.5 GB against 14.7 GB
peak memory. Storing activations still does not fit with patch 8 (both
`local` and `global` alone run out of memory), so the gain is only the
smaller global stack.

The loss is worse at equal bytes and only equal at equal time (Base,
1,500 steps: `michi-1-experiments.md`, "Learning rate, NorMuon and patch
size"), so patch 8 saves no time for the same loss and needs more data;
the presets keep patch 6.

## Speeds from trained checkpoints

The router of a fresh model sends many tokens to a few experts in its
first steps (up to half of them to one), and the grouped expert products
are faster on such uneven groups. Speeds measured in the first steps of a
fresh model are therefore too high. Measured again on `nercone-desktop`
(2026-11-30) from trained checkpoints (Base after the decay check, Small
after 300 steps from the grown Base) or from checkpoints grown from them
(Medium, Large); their largest expert share per layer is 0.29–0.47. That
is still above an even share (0.125 for 8 experts and top-2), probably partly
because the experts added by growth start unselected and join over the
first thousands of steps (`march1-growth.md`), so the Medium and Large
speeds may still be slightly optimistic.
Steps 5–8, after the BLASLt measurements, at the configured step size:

| model, micro_batch × grad_accum | AdamW | Muon | fresh model (AdamW, before) |
|---------------------------------|-------|------|-----------------------------|
| Base, 4 × 16, device   | 150K  | 146K  | 159K |
| Small, 2 × 32, device  | —     | 115K  | ~130K (estimated) |
| Medium, 2 × 48, host   | 58.8K | 57.4K | 61K |
| Large, 2 × 64, host    | 37.0K | 36.3K | 38.3K |

The plan's time and cost use the Muon column (`michi-1-plan.md`, "Compute
budget"). The routing of a fresh model is far from even (largest expert
share 0.39–0.50 in the first steps, against 0.14–0.15 for Base after
1,500 steps), and it also differs by optimizer in short runs
(`optimizer.md`, "Cost").

## FP8 matrix products (measured, not used)

hipBLASLt on gfx1200 with E4M3 inputs, BF16 output, F32 accumulation, best
of the top 16 candidates, random data:

| shape (library m, n, k) | BF16 | FP8 |
|-------------------------|------|-----|
| 2304, 4096, 768   | 63.7 TF | 99.7 TF  |
| 3840, 4096, 1280  | 69.3 TF | 117.6 TF |
| 1280, 4096, 3328  | 74.7 TF | 116.7 TF |
| 1792, 292, 1280 (an expert of Large) | 44.8 TF | 57.3 TF |
| 3072, 24576, 512  | 61.0 TF | 88.7 TF  |

The same products with constant inputs ran 10-15% faster, so benchmarks
of this GPU need random data (it is power-limited). Using FP8 needs
scaling kernels and a quality comparison; it is an experiment of the plan
(`michi-1-experiments.md`, "Planned and rejected experiments").

## What remains

At 34 TFLOPS (Base, real steps) the step is mostly BLASLt products of the
global stack (MoE experts of about 1000 rows each, 40-60 TFLOPS) and the
flash backward. Candidates, roughly by size:

- dk/dv kernel without spills (1.05 ms of the 1.55 ms attention backward).
- Attention reading q, k, v in row layout, which would remove the four
  `rows_heads` permutations per layer and pass (about 3%) and the stored
  head-layout copies (4 x d per row per layer).
- Routing on the device: the MoE forward reads the expert indices back to
  build the routing on the host (three synchronisations per layer, about
  1%).
- FP8 products (above), most of all for the expert and global products
  of Large.
- A faster head input-gradient product (vocabulary not a multiple of 8).
