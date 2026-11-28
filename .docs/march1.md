# MArch 1

MArch 1 is the architecture of the Michi 1 series (`src/arch/march1/`). This
file describes the whole model; growth and media input have their own
files (`march1-growth.md`, `march1-media.md`).

## Tokens

269 tokens (`tokens.rs`), in three classes:

| ids | class | meaning |
|-----|-------|---------|
| 0..10 | system | turn, content and thought structure |
| 10..266 | data | one byte (text is usually UTF-8) |
| 266..269 | media | an 8x8 block of RGB pixels or 20 ms of audio, with a payload; input only |

There is no learned tokenizer: text is bytes, so every language, every
programming language and any binary data are covered the same way, and
no vocabulary has to be trained or shipped. The cost is length (English is
about 4 bytes per BPE token), which the patches below pay back. Shards
written for one vocabulary cannot be read with another; an earlier
version had 778 tokens (raw audio samples and RGB values as tokens), and
its shards are rejected.

Documents and conversations are encoded by a small grammar (`encode.rs`):
a document is `ContentStart content ContentEnd`; a conversation is turns
of a role (`system`, `self` for the model, `other` for everyone else),
optional thoughts and content blocks. Every token of a turn belongs to its
role, and whether it carries a loss is decided per role
(`--loss-roles`). Tool calls are JSON data blocks, not tokens
(`inference.md`).

## Model

For a sequence of `S` patches of `P` tokens (`model.rs`):

1. **Global input** of patch `i`: the embeddings (`global_embed` wide) of
   the `P` tokens of patch `i − 1` (padding for `i = 0`), concatenated and
   projected to the global width. A media token adds a projection of its
   payload to its embedding.
2. **Global stack**: causal attention over patches, with RoPE (θ = 10,000)
   and head dimension 128. Feed-forwards are a mixture of experts except
   the first layer, which is dense.
3. **Local input** of token `j` of patch `i`: a slice of a projection of
   the global output `h[i]`, plus the embedding of token `j − 1` of the
   same patch (padding for `j = 0`).
4. **Local stack**: a small dense transformer with causal attention only
   inside the patch.
5. **Head**: logits over the 269 tokens; token `i·P + j` is the target.

Blocks are pre-norm (RMS norm, ε = 1e-6), with SwiGLU feed-forwards;
weights are initialised with standard deviation 0.02.

**Why patches.** The global stack, which holds most of the parameters and
the long-range attention, runs once per patch instead of once per byte,
so its cost per byte is divided by `P`, and its attention covers `P`
times more bytes per position. The local stack only has to spell out the
bytes of one patch from the patch's state. With `P = 6` a context of
2,048 patches is 12,288 bytes. Generation reuses this: the global state
of a patch is computed once and the local stack runs per byte
(`inference.md`).

**Mixture of experts** (global stack, `stack.rs`). Each token picks
`top_k = 2` of the routed experts by `sigmoid(logit) + bias`; the gates are
the selected sigmoids normalised to sum 1; a shared expert is always
active. Balance comes from two mechanisms:

- a bias per expert, not trained by gradients, raised for experts that
  received fewer tokens than the mean and lowered for the others, by
  `bias_rate` (1e-3) per step (the loss-free balancing of DeepSeek-V3);
- a small balance loss (`aux_loss` 1e-2, `α · E · Σ f_i · P_i`).

Expert rows are padded to multiples of `row_align` (64), which bounds the
number of distinct product shapes (each is measured once by `tune_gemm`).
The biases are model state, not parameters: they are saved in
`model.safetensors` next to the weights.

A fresh model routes very unevenly (up to half of the tokens to one
expert in the first steps), which also makes it faster than a trained
one; speed must be measured on trained checkpoints (`performance.md`).

## Presets

| preset | global dim × layers | experts × hidden (+shared) | local dim × layers | global_embed | context | total / active |
|--------|---------------------|-----------------------------|--------------------|--------------|---------|----------------|
| Base   | 768 × 14  | 8 × 768 (+768)    | 512 × 3 | 192 | 2,048 | 259M / 121M |
| Small  | 768 × 16  | 16 × 768 (+768)   | 512 × 4 | 192 | 2,048 | 512M / 140M |
| Medium | 1152 × 18 | 16 × 768 (+2560)  | 640 × 5 | 256 | 2,048 | 1016M / 384M |
| Large  | 1280 × 18 | 28 × 896 (+3328)  | 640 × 6 | 256 | 4,096 | 2033M / 512M |

All use patch 6 and head dimension 128 in both stacks. They form a growth
chain: every size is at least the previous one, so each model can start
from the previous one (`march1-growth.md`). `tiny` (patch 3, context 8) is
for tests. A run can also give a full model table instead of a preset
(`[model]` with `arch = "march1"` and `[model.global]`,
`[model.global.moe]`, `[model.local]`), which is how experiments change
one setting.

Limits of the kernels (`Config::validate`): patch at most 16, local head
dimension at most 128, global head dimension 16, 32, 64 or 128.

## Choices and rejected options

- **Patch 6, not 8.** Patch 8 trains 18–19% faster, but reaches no lower
  loss in the same time and needs more bytes for the same loss, which a
  data pool seen almost twice cannot spare (`michi-1-experiments.md`). The local attention kernels keep `P × P`
  values per thread, so patches above about 10 also spill in the
  backward pass (`performance.md`).
- **Fixed patches, not learned or entropy-based boundaries** (BLT 2024,
  H-Net 2025). Those are better in the papers but are a new architecture;
  left for MArch 2.
- **No multi-token prediction.** It hurts small models (Gloeckle et al.
  2024), and a patch already predicts several bytes from one global state.
- **No dedicated tool tokens** (`inference.md`).
- **The crate is not tied to MArch 1.** Everything outside `src/arch/`
  works through the `Arch`, `ModelConfig`, `Encoder` and `LanguageModel`
  interfaces, so a later architecture (MArch 2) is added beside it
  (`src/arch/mod.rs` explains how). The README and the crate description
  say "Michi models", not "MArch 1", for the same reason.
