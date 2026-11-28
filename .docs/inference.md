# Inference

How generation, conversations, tools and benchmark tasks are built
(`src/generate.rs`, `src/chat.rs`, `src/eval.rs`,
`Model::next_logits` in `src/arch/march1/model.rs`), and why. Usage is in
`docs/inference.md`.

## Decoding without a KV cache

`next_logits` gives the logits of the next token, equal to those of a full
forward pass over the same tokens. It uses the patch structure instead of
a KV cache:

- The state of the patch being written depends only on the patches before
  it. It is computed once (a global pass over the prefix) and kept in row
  0 of `h`; each later byte of that patch runs only the local stack and
  the head over one patch. Generating `n` bytes costs about `n / 6` global
  passes instead of `n` passes of the whole model.
- Global passes are padded to a multiple of `DECODE_ROUND` (16) patches,
  so the number of distinct product shapes stays small (each new shape is
  measured once by `tune_gemm`).
- The kept state is reused only if the patch index, the prefix tokens and
  the media payloads before the patch are the same (two images can
  encode to the same token ids), and the weights have not changed: a
  version counter is raised by `set_weights`, `set_weights_bf16` and
  `set_router_biases`. Writing the weight buffer directly needs
  `reset_decode`. Payloads are compared in place, not cloned per byte.

**Rejected for now: a KV cache.** It would remove the repeated global
passes, but needs a decode-attention kernel on all three backends (CPU,
HIP, CUDA). It is the main remaining lever for generation speed.

**Exactness.** On the CPU backends (`Cpu::new`, `Cpu::rounding`),
`next_logits` is bitwise equal to a full forward pass, including chunked
local passes and contexts that cross `DECODE_ROUND`. On a GPU the shapes
differ (one patch instead of a chunk; a rounded global length), so the
library may choose other algorithms and the logits agree up to BF16
rounding. That agreement was not measured on HIP yet.

Speed seen once: Base on the RX 9060 XT generated 120 bytes in about 3 s
including loading the model.

## Sampling

`Generator::sample` applies temperature, top-k and top-p; temperature 0 is
greedy. It returns nothing when no logit is finite, and generation turns
that into an error instead of a panic (a filter of `> −inf` also drops
NaN, so such logits once left nothing to sample). Media tokens are never sampled (`Arch::input_only`): they
would need a payload, and the model is not trained to produce them.

## Conversations and tools

A reply is generated as the model's next turn and parsed back into the
conversation format. Unfinished replies (the token limit or the context
ended first) are marked `finished: false` and must not be stored as
finished turns. Each reply's seed is the given seed plus the number of
turns so far (`Chat::reply`): one seed for every turn repeated the same
random choices in every reply.

**Tools are a JSON convention, not tokens.** The tools are offered as
`{"tools": [...]}` in a `system` turn; a call is a data block
`{"tool_call": {"name", "arguments"}}` of the model's turn; a result is
`{"tool_result": {"name", "content"}}` in an `other` turn. Dedicated tool
tokens were rejected: they would change the vocabulary and every shard,
and a byte-level model writes JSON as easily as anything else. The same
convention is used by the training data (`docs/training.md`), so the
inference code parses exactly what the model was taught.

## Benchmark tasks

`michi tasks` scores multiple-choice tasks by log-likelihood of each
choice as the whole content block (including `ContentEnd`, so that a
choice is not preferred for being the start of another) and generative
tasks with greedy decoding and a `match` rule. Executing generated code
(HumanEval+, MBPP+, LiveCodeBench) needs a sandboxed runner, which is not
part of this software; the `contains` match is only a rough check.
