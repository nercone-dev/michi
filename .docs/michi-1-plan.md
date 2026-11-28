# Michi 1 training plan

How the Michi 1 models are trained: where, with which budget and settings,
and why. The configurations live in `configs/michi-1/`; the procedure for
running them is in `docs/training.md`. The data is in `michi-1-data.md`,
the experiments behind the settings in `michi-1-experiments.md`, and why
the code is as fast as it is in `performance.md` and `optimizer.md`.

Measurements and dataset facts below were checked between 2026-11-29 and
2026-12-01.

## Goals and constraints

Michi aims to show that anyone can build a practical small or large
language model on their own computer. Michi 1 is the first step: a series
that is light but smart and practical, trained entirely on one mid-range
PC (`nercone-desktop`, below), for code, mathematics, science and
research, where accuracy and reliability matter most.

| model  | size (total / active) | role |
|--------|------------------------|------|
| Michi 1 Base   | 259M / 121M  | Continue training from here: the base checkpoint for others' fine-tuning and experiments |
| Michi 1 Small  | 512M / 140M  | A smart SLM for mobile devices |
| Michi 1 Medium | 1016M / 384M | LLM for coding and mathematics |
| Michi 1 Large  | 2033M / 512M | LLM for difficult or long tasks (twice the context: 24,576 bytes) |
| Michi 1 Embedding | 512M (from Small) | sequence embeddings for retrieval |

- A hobby project: money must stay at hobby scale, so every run is on the
  local GPU; the cost is electricity (about ¥5,000 for the whole series).
  Wall-clock time (about three weeks) is the budget that is spent instead.
- Small, Medium and Large start from the previous model (Base → Small →
  Medium → Large), grown so that they compute the same function.
- The released models are licensed CC BY 4.0, so every dataset must allow
  training and redistribution of a model trained on it, and must be
  credited on the model card. No outputs of models whose terms restrict
  derivatives (distillation) are used.

**Performance target.** The stated target is parity with current
open-weight models such as DeepSeek V4.1 Flash (MoE, about 552B total and
16B active parameters, about 763B with its "Engram" memory; sources
differ) and Qwen3.8-27B (dense, 27B), as of 2026-11-30. No model of about
2B parameters has done this, and the target is kept on purpose: "not
possible" usually means "not possible by the easy methods", and new
research or this project's own may find a way. The honest assessment of
the current plan:

- Michi 1's training compute is about 6e19 FLOPs (22 days at the
  logged 32 TFLOPS), against about 6e24 for a 27B model trained on 36T
  tokens (6 · N · D; Qwen3's published token count, used as an
  assumption): about five orders of magnitude less. General knowledge at
  that level cannot be reached by training alone.
- For the narrow tasks Michi is for (code, mathematics, science,
  research), part of the gap can be closed at inference time: tools
  (running code, computing), retrieval with Michi 1 Embedding, and more
  compute per answer (sampling several answers and checking them). These
  are the levers to develop next; data efficiency (rephrased data,
  `michi-1-data.md`) and optimizer efficiency (`michi-1-experiments.md`)
  are the levers on the training side.

## Pipeline

Every language model goes through three runs:

| run      | config              | data              | starts from                         |
|----------|---------------------|-------------------|-------------------------------------|
| pretrain | `N-name.toml`       | `data/pretrain`   | random (Base) or the grown previous |
| anneal   | `N-name-anneal.toml`| `data/anneal`, `data/anneal-codemath` (Medium), `data/anneal-long` (Large) | the final pretrain checkpoint |
| SFT      | `N-name-sft.toml`   | `data/sft`        | the final anneal checkpoint         |

The embedding model (`4-embedding.toml`) starts from the annealed Small.

The next model in the chain grows from the **pretrain** (stable phase)
checkpoint of the previous one, not from the annealed or fine-tuned one:

```
base ──pretrain──┬─ anneal ── sft                (Michi 1 Base)
                 └─ grow ─ small ──pretrain──┬─ anneal ── sft
                                             └─ grow ─ medium ...
```

Why:

- The schedule is warmup-stable-decay (WSD). A stable-phase checkpoint is
  still at the peak learning rate and is the usual point to continue from;
  an annealed checkpoint has been cooled down and has to be heated up again.
- The anneal data then never enters the chain of a later model, so each
  model's decay phase can be shaped for its role (code and mathematics for
  Medium, long documents for Large) without the later models seeing it.

The anneal runs are separate runs (with `init_checkpoint`) instead of the
last part of the pretrain run, because a run reads one data directory and
the decay phase should use higher-quality data. The cost is a fresh
optimizer state (moments start at zero); the 100 warmup steps of every
anneal run cover that.

**Large's long context.** The Large preset has a context of 4096 patches
(24,576 bytes, about 6K BPE tokens); Base to Medium have 2048. Large
pretrains at 12,288 bytes like the others and is extended in its anneal
run, which trains at 24,576 bytes on long documents mixed with short ones
(the anneal of `data/anneal-long`, below), and its SFT run keeps that
length. Extending during the decay phase costs no extra run; continued
training on long code and books mixed with short data is what works best
for extension (Fu et al. 2024, "Data Engineering for Scaling Language
Models to 128K Context"; Gao et al. 2024, ProLong). The RoPE base stays at
10,000, the usual base for 4096 positions. A longer context does not fit
16 GB for Large (it already holds 12.2 GB of weights and gradients).

## Compute budget

Tokens are bytes of text (MArch 1 is byte-level; 269-token vocabulary),
or media tokens (8x8 pixels or 20 ms of audio each). As a rough
guide, English text is about 4 bytes per BPE token and Japanese about
3 bytes per character, so these budgets are about a quarter of the same
number of BPE tokens.

Measured on `nercone-desktop` with the configurations of `configs/michi-1/`
(Muon, tokens/s at the configured step size, from trained checkpoints:
`performance.md`, "Speeds from trained checkpoints"; the SFT and
24,576-byte speeds are derived from the measured per-window time and the
optimizer's fixed cost per step, not measured):

| model  | pretrain | anneal | SFT   | tokens/s | GPU time |
|--------|----------|--------|-------|----------|----------|
| Base   | 12.58B   | 2.95B  | 1.18B | 146K     | 1.4 days |
| Small  | 12.58B   | 2.95B  | 1.18B | 115K     | 1.7 days |
| Medium | 22.65B   | 4.42B  | 1.18B | 57K (49K in SFT) | 6.0 days |
| Large  | 31.46B   | 5.90B  | 1.18B | 36K (34K at 24,576 bytes, 28K in SFT) | 13.0 days |
| Embed. | 0.77M groups |    |       |          | a few hours |
| total  |          |        |       |          | about 22 days |

The times include 3% for evaluations and checkpoints. The SFT steps are a
third of the pretraining steps' tokens (Medium) or a quarter (Large), so the fixed
cost of the host optimizer is a larger share there.

At about 300 W for the whole machine under load, 22 days are about 160 kWh,
roughly ¥5,000 at ¥31/kWh. The experiments that set this plan (A/B runs
on Base, about 40 minutes per arm) are already done.

Because each model grows from the previous one, the data seen along the
chain adds up: Large has seen about 79B pretraining tokens in total.

**How the budget was set** (2026-11-30). The first plan (AdamW; 26B, 26B,
40B and 52B pretraining tokens; 5,000 anneal steps) was 32 days with the
speeds measured then. Those speeds came from the first steps of fresh
models, where the router sends up to half of the tokens to one expert,
which is faster than balanced routing; from trained checkpoints, with
balanced routing, every model is about 4–6% slower, and the first plan would
take about 36 days. Two changes bring it to 26:

- Muon for all four language models (Medium and Large with the optimizer
  on the host, `optimizer.md`, "Muon with the optimizer on the host"). It costs 2–4% of the speed (Base 146K against 150K tokens/s,
  Medium 57.4K against 58.8K, Large 36.3K against 37.0K) and reaches the
  same loss with fewer tokens: at least 2x on Base, also after the decay
  (`michi-1-experiments.md`, "Muon against AdamW").
- Fewer tokens, by less than the measured gain: 0.6x of the first plan for
  Base and Small (measured: at least 2x), 0.7x for Medium and 0.75x for
  Large, where published comparisons find 1.3–1.4x at 0.1B and about
  1.1x at 1.2B (Wen et al. 2025). The anneal runs are 0.75x (3,750 steps);
  SFT is unchanged, because its size is set by the data, not by the
  optimizer.

**Learning rate** (2026-12-01). The bracketed Muon rate
(`michi-1-experiments.md`, "Learning rate, NorMuon and patch size") is 2x the first one for every model and
run (Base 1.2e-3), and reaches the old rate's final loss with about 1.25x
fewer tokens on Base. The pretraining runs are therefore 0.8x as long
(Base and Small 16,000 steps, Medium 19,200, Large 20,000): 26 days
become 22. The anneal and SFT runs keep their length. Levers measured
and not taken: patch 8 (no better at equal time, worse at equal bytes) and NorMuon (no
gain at the best rate). The 1.25x was measured over 1,500 steps on the
benchmark corpus; that it holds for the real data and the long runs is
assumed, so the first long Base run should be compared against its curve.

Large's pretraining is still more than half of the time. With
warmup-stable-decay it can be stopped at any stable checkpoint and
annealed from there, so the decision to shorten it can wait for its
evaluation curve: stopping at step 16,000 saves about 2.1 days.

### Why these sizes

- The configs before the first plan trained 5.1B–27.5B byte tokens, about
  1.3B–7B BPE tokens: below even the Chinchilla point (~20 BPE tokens per
  parameter) for these models. Current small models are trained far past
  that point, because a longer-trained small model is cheaper to use.
- The first plan was roughly 2–4x the Chinchilla point in BPE-equivalent
  tokens (counting active parameters). With Muon's token efficiency the
  budgets above are about the same in AdamW-equivalent tokens for Base and
  Small, and a little below it for Medium and Large.

### Batch size

- Base and Small: 64 windows (786K tokens) per step.
- Medium: 96 windows (1.18M tokens); Large: 128 windows (1.57M tokens).

The optimizer runs once per step; its cost grows with the parameter count,
not with the batch. Base and Small keep it on the GPU (Muon: 3–5% of a
step, mostly the Newton–Schulz products). Medium and Large keep it on the
host, because its state (12 bytes per parameter) does not fit next to the
model in 16 GB; there the GPU waits for it (Large with Muon: about 2.6 s
for Muon's momentum and descent on the host, with the Newton–Schulz
products on the GPU overlapped, mostly bound by host memory bandwidth,
then 0.7 s for the AdamW part), and the larger steps keep its share near 8%. Larger models also
tolerate larger batches.

## Environment

### Chosen: `nercone-desktop`

- AMD Ryzen 9 5900XT (16 cores), 64 GB DDR4, AMD Radeon RX 9060 XT 16 GB
  (RDNA 4, gfx1200), Fedora with ROCm 7.2 (HIP, hipBLASLt). Built with
  `cargo build --release --features hip`.
- What fits in 16 GB and what is fast was measured
  (`docs/training.md`, "Memory and speed settings"), except Large at
  24,576 bytes with Muon, which is estimated (14.6 GB measured with
  AdamW plus Muon's workspace):

  | model  | micro_batch | stored activations | optimizer | peak memory |
  |--------|-------------|--------------------|-----------|-------------|
  | Base   | 4 | global, local | device | 13.9 GB |
  | Small  | 2 | global, local | device | 15.0 GB |
  | Medium | 2 | global, local | host   | 15.2 GB |
  | Large  | 2 (1 at 24,576 bytes) | none | host | 14.7 GB |

  These are with Muon, whose Newton–Schulz workspace adds about 0.1 GB
  to AdamW (`optimizer.md`, "Cost").

  Medium's margin is the smallest; if a run fails on memory, store only
  `global` (12.3 GB, about 9% slower).
- Runs resume exactly from their newest checkpoint (with the
  `gemm-device-0.json` file of the run). A power cut or crash loses at
  most the time since the last checkpoint (every 1000 steps for Base and
  Small, about 1.5 and 1.9 hours; every 500 for Medium, about 2.9 hours;
  every 250 for Large, about 3 hours). Keep the run directories on a disk with room for two
  checkpoints of each run (14 bytes per parameter with the optimizer
  state: Large about 29 GB per checkpoint).
- The machine runs for about three weeks: keep it cool, keep the case
  airflow clear, and check the log (`train.jsonl`) for slowing steps,
  which point to thermal throttling.

### Rejected

- **Cloud GPUs (Runpod Secure Cloud or Community Cloud, Lambda,
  marketplaces, hyperscalers).** One H100 for the series would cost a few
  hundred dollars at the measured efficiency of this code, plus storage,
  and more for every repeated run or experiment. That is beyond a hobby
  budget, and it does not show what the project wants to show: that a
  mid-range PC is enough. The code still supports NVIDIA GPUs (CUDA
  backend) for those who have one.
- **Several GPUs.** `src/train.rs` adds the gradients of the replicas
  through the host, so a second GPU does not double the speed; and the
  goal is one ordinary PC.

## Hyperparameters

- **Learning rate.** Peak 1.2e-3 (Base), 8e-4 (Small), 6e-4 (Medium), 5e-4
  (Large): lower for wider models, as usual. Base's was bracketed with Muon
  (6e-4 to 4.8e-3; "Learning rate, NorMuon and patch size"): 2.4e-3 was
  best by a little, 1.2e-3 was chosen as the lower-risk value next to it,
  and the other models keep their ratio to Base. Grown models start from trained weights and use a
  short warmup (500 steps) instead of 1000.
- **Decay.** Anneal runs decay to 5% of the peak with the default `sqrt`
  shape (1 − √t), which keeps the rate high longer than linear decay. SFT
  uses cosine to 10% of its peak.
- **SFT.** Peak learning rate 1/4 of pretraining and no weight decay, as
  is common for fine-tuning; 3,000 steps of 393K tokens (about two epochs).
- **Embedding.** Symmetric InfoNCE (query→document and document→query) at
  temperature 0.02 with 256 groups per step; learning rate 3e-5, linear
  decay; 3,000 steps.
- **AdamW.** β = (0.9, 0.95), ε = 1e-8, weight decay 0.1, gradient clip
  1.0: the usual values for language-model pretraining.
- **Checkpoints.** Every 1000 steps for Base and Small, 500 for Medium and
  250 for Large: about 1.5 to 3 hours of work at the measured speeds, so
  that a failure loses at most about three hours.

## Growth

Small, Medium and Large start from the previous model grown with `michi
grow`, which writes a checkpoint of the larger model that computes the same
function (`march1-growth.md` explains how and why; the model itself is in
`march1.md`). The presets are
shaped for it: every size is at least the previous one, the head dimension
is 128 in every stack, and patch, top-k and the dense first layer stay the
same.

| preset | global dim | layers | experts x hidden | shared | local dim | local layers | global_embed | total / active |
|--------|------------|--------|------------------|--------|-----------|--------------|--------------|----------------|
| Base   | 768        | 14     | 8 x 768          | 768    | 512       | 3            | 192          | 259M / 121M |
| Small  | 768        | 16     | 16 x 768         | 768    | 512       | 4            | 192          | 512M / 140M |
| Medium | 1152       | 18     | 16 x 768         | 2560   | 640       | 5            | 256          | 1016M / 384M |
| Large  | 1280       | 18     | 28 x 896         | 3328   | 640       | 6            | 256          | 2033M / 512M |

The shapes were found by a search over sizes that never shrink, aiming at
the original targets (256M/128M, 512M/128M, 1024M/384M, 2048M/512M).
Small is Base with more experts and two more layers. Medium needs about a
third of its parameters active, which a larger shared expert gives without
reducing the number of experts (experts cannot be removed without losing
what they learned). Small has 140M active instead of 128M: matching both
targets with sizes that only grow was not possible, and the total was kept.
