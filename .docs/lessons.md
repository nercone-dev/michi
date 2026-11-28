# Lessons

What developing Michi has taught so far, in one place: the optimisations
that worked, the ones that did not, and the mistakes that cost time. Each
item is short and points to the file with the details and the numbers.
Read this first before changing performance-critical code, running
experiments or planning training.

## Speed

What made training on one RX 9060 XT fast (Base from 55.9K to 149.5K
tokens/s at 8 windows per step; `performance.md`):

1. **Keep the optimizer on the GPU when it fits** (55.9K → 70.8K). The
   host optimizer is bound by host memory bandwidth (30 bytes per
   parameter per step); a fused kernel takes 24 ms for Base.
2. **Store activations instead of recomputing**, per stack (→ 89.5K): the
   global stack's storage buys more FLOPs per byte than the local
   stack's.
3. **Write the attention kernels for the hardware** (→ 143.5K): pad LDS
   rows against bank conflicts, transpose operands once per call, launch
   the longest causal blocks first, prefetch the next tile into registers
   (the forward pass was load-latency bound), 8 waves per workgroup, and
   one 32-thread group per patch and head for the local attention.
4. **Replace scans by sorts and tables**: a counting sort for the
   embedding backward (8.5 → 0.45 ms), cached RoPE tables.
5. **Measure the library's algorithms** (→ 149.5K): hipBLASLt's first
   heuristic was up to 2.5x slower for some shapes; record the choice so
   that resumed runs stay exact. Split-K only for the one layout that
   needed it.
6. **Batch small products**: Muon's Newton–Schulz products run at 5 TFLOPS
   one matrix at a time and 22 TFLOPS sixteen at a time (`optimizer.md`).
7. **Fewer bytes per step beat cleverer loops** on the host: branch
   removal, AVX2 and larger pieces changed nothing; reading Muon's
   results as BF16 bits saved 0.4 s per step.

What did not help or was rejected, and why, is recorded next to each
item (`performance.md`, `optimizer.md`): conditional rescaling and
partial accumulators in attention (no change), a 64-row dk/dv block (LDS
limit), splitting dk/dv by head dimension (1.5x FLOPs), atomics
(nondeterministic), BF16 optimizer moments (numerics), patch 8 (faster
per byte but no better at equal time, and worse at equal bytes), FP8 (measured 1.3–1.7x faster products, not
implemented: needs scaling and a quality run).

## Training efficiency

1. **Muon is the largest gain found** (`michi-1-experiments.md`): on Base,
   the same loss with at least 2x fewer tokens than the best AdamW, also
   after the decay; published results are 1.3–1.4x at 0.1B and about
   1.1x at 1.2B, so the plan
   assumes less.
2. **Tune the learning rate per update rule.** Muon's best rate was 8–16x
   AdamW's despite RMS-matched updates; bracketing it gave another 1.25x.
3. **Pick rates from the end of a run.** The fastest early arm (4.8e-3)
   ended worst, with a rising loss.
4. **Published gains are not guaranteed.** NorMuon helped only at a
   too-low rate; at its best rate it lost to Muon here.
5. **Growth preserves the function**, so each model starts where the
   previous one stopped (`march1-growth.md`); switching to Muon after
   growth costs nothing.
6. **Spend bytes on the specialisation and on learning per byte**:
   rephrased web text (FinePhrase) instead of broad web
   (`michi-1-data.md`).

## Correctness and determinism

1. **Every reduction in a fixed order; no float atomics; record library
   choices** — runs resume bit for bit, and the contrastive objective can
   recompute a forward pass exactly (`codebase.md`).
2. **The GPU compiler changes arithmetic**: hipcc fuses `__fmul_rn` +
   `__fadd_rn` into FMAs, `__fsqrt_rn` is not correctly rounded, and an
   early-return `f2bf` is a divergent branch. Use the `*_rn` helpers and
   `sqrtf` (`codebase.md`).
3. **Compare host and device paths with a rounding CPU backend**
   (`Cpu::rounding()`); the exact one diverges by design (`optimizer.md`).
4. **Place optimizer state by matrix, not by work unit.** NorMuon's
   statistics first depended on how matrices were grouped, which would
   have broken resumes after a `workspace` change (`optimizer.md`).
5. **Validate every setting at its edges** (`row_beta` = 1 or NaN was
   silently wrong), and validate configurations built in code too.
6. **Know what the update rule computes**: Newton–Schulz maps singular
   values into a band, so its test checks the polynomial, not
   orthogonality (`optimizer.md`).
7. **Not detected yet**: a change of update rule between resumes
   (`optimizer.md`). Open items are listed in `codebase.md`.

## Measurement

1. **Fresh models are about 4–6% faster than trained ones** (uneven routing),
   and the skew differs by optimizer in short runs. Measure speed from
   trained or grown checkpoints at the configured step size, on an idle
   GPU, after the first steps (`development.md`).
2. **Small steps exaggerate fixed costs** (the optimizer looked like 50%
   of Large's step at 8 windows; it is 8% at 128).
3. **Per-shape speedups shrink end to end**: 2.5x on some products, 4% on
   the step. Profile the whole step before optimising a part.
4. **This GPU is power-limited**: benchmark products with random data.
5. **A/B results on the benchmark corpus are relative**: it is
   compressible system text, not the training mix, and the runs are
   short (`michi-1-experiments.md`, "Method").
6. **Check that the binary you measure is the one you built**: a failed
   build silently re-ran the old binary (`development.md`).
7. **Device memory peaks from sysfs are device-wide**: a negative peak
   means an out-of-memory failure or a previous process still holding
   memory.

## Planning

1. **One mid-range PC is enough for the series**: about 22 days and
   ¥5,000 of electricity for Base to Large and the embedding model
   (`michi-1-plan.md`). Cloud GPUs were rejected: their cost recurs with
   every experiment, and the project's point is that an ordinary PC is
   enough.
2. **Medium and Large are most of the time**: judge every optimisation by
   its effect on them, with the optimizer on the host.
3. **The goal is set high on purpose, and assessed honestly.** Michi 1's
   training compute is about five orders of magnitude below that of
   current frontier models, so parity in general knowledge is out of
   reach by training alone; narrow tasks (code, mathematics, research)
   can close part of the gap with tools, retrieval and test-time compute
   (`michi-1-plan.md`, "Goals and constraints").
4. **Licences decide the data before quality does**: no outputs of models
   whose terms restrict training others, no Llama outputs, no undisclosed
   generators (`michi-1-data.md`).

## Working method

1. **Benchmark in a scratch copy on the test machine**, one script per
   round, idempotent arms, markers between rounds, frozen binaries; runs
   then survive interruptions of the session that started them
   (`development.md`).
2. **`pgrep -f` matches itself**: use `[n]ame` patterns, and kill by PID.
3. **Review your own code with an independent reviewer**, then verify
   each finding before fixing it: reviews found real bugs (unbounded
   RoPE cache, thread fan-out, unchecked `row_beta`, a NaN panic in
   sampling) and also claims that did not hold.
4. **Check facts at the source**: dataset licences from the Hugging Face
   API and cards; model specifications from several sources (they often
   disagree).
