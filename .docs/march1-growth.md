# MArch 1 model growth

`michi grow` (`src/arch/march1/grow.rs`) turns a trained model into a
larger one that computes the same function, so that the larger model's
training continues from the smaller model's knowledge. Michi 1 Small,
Medium and Large start this way from Base, Small and Medium.

## Rules

Let a stream (the global or local residual) grow from width `d0` to `d1`.

- **New residual dimensions start at zero.** Every weight that *writes*
  into the stream has zero rows for the new dimensions: `global.in_proj`,
  `local.in_proj`, `local.embed`, every attention `out`, every feed-forward
  `w2`. Every weight that only *reads* the stream has random columns for
  them (`qkv`, `w13`, routers, `local.in_proj` columns, `head`): they read
  zeros, so the function does not change, and gradients reach the zero
  writer rows through them, so training can use the new dimensions.
- **RMS norms** over a widened stream see the old values plus zeros. The
  mean square falls by `d0 / d1`, so `x / rms` grows by `sqrt(d1 / d0)`;
  the gains are multiplied by `sqrt(d0 / d1)` to cancel it. With the norm's
  `eps`, the grown norm computes `x / sqrt(ms + eps * d1 / d0)` instead of
  `x / sqrt(ms + eps)`, a relative difference of about `eps / ms` (1e-6
  against typical mean squares of 1e-2 or more). Gains of new dimensions
  are the mean of the old gains, scaled the same way.
- **New heads** (the head dimension is fixed) get random `qkv` rows and zero
  `out` columns. **New hidden units** of a SwiGLU get random gate and up
  rows and zero `w2` columns.
- **New layers** copy an existing layer and zero its attention `out` and
  every feed-forward `w2` (routed experts and shared expert), so the block
  adds nothing to the stream: it is the identity. The copied `qkv`, `w13`
  and router are a useful start once the outputs move. New layers are
  spread evenly between the old ones, and only layers after the dense
  first layers are copied, so that a copy sits where its kind (dense or
  MoE) is required.
- **New experts** copy an old expert (round robin) with a random router row.
  Selection compares `sigmoid(logit) + bias`; a new expert's bias starts
  `NEW_EXPERT_BIAS_GAP` (2) below the lowest old bias of its layer, and the
  sigmoid is in `(0, 1)`, so it is never in the top-k at first and the
  selected set, and thus the normalised gates, are unchanged. The
  load-balancing update raises an unused expert's bias by `bias_rate` per
  step (1e-3), so new experts join over the first one to two thousand
  steps.
- **Embedding width** (`global_embed`): new columns of `global.embed` and
  new rows of the media projections are random; the `global.in_proj`
  columns that read them are zero.

`Growth::new` refuses targets that would break this: a different patch,
head dimension, top-k, number of dense first layers, RoPE base or norm
`eps`, a shrinking size, or a context that gets shorter.

## Verification

- `tests/grow.rs` grows a small model twice (wider, deeper, more heads,
  experts, hidden units and embedding width) and compares per-token losses
  with the original: equal to f32 rounding with `eps` ≈ 0, and within
  `2e-3` relative with `eps = 1e-6`. Original MoE layers route every token
  to the same experts. The zero output projections of new heads, dimensions
  and layers receive gradients.
- With the real presets on the CPU backend, `michi eval` of a Base
  checkpoint and of its grown Small gave identical bits per token (Base to
  Small keeps the widths); Small to Medium (wider) differed by 2e-4
  relative, from `eps` and BF16 rounding of the rescaled gains.

## Choices and rejected options

- **Zero-padding with scaled norms instead of HyperCloning / Net2Net
  duplication.** Duplicating neurons is function-preserving only for
  integer width factors and needs symmetry-breaking noise. Zero-padding
  works for any width (768 → 1152 → 1280), and the random reader weights
  break symmetry by themselves.
- **Identity copies of layers instead of random new layers with zero
  outputs.** Both preserve the function; copies (as in LLaMA Pro's block
  expansion) start with attention and feed-forward inputs that already
  match the features of the stream.
- **New experts start unselected instead of being split from old ones.**
  Splitting an expert into two with the same router row would change the
  top-k set (both copies would be chosen). A low bias keeps the function
  exact and lets the existing load balancing bring the experts in.
- **The optimizer state is not grown.** The grown checkpoint has no
  `optimizer.safetensors` (`Checkpoint::save_model`); the next run starts
  with fresh moments and a short warmup. Mapping the moments would be
  possible for old elements but not meaningful for new ones.
- **Presets shaped for growth.** The presets keep the head dimension at
  128 and never shrink from one model to the next. Presets that change the
  head size or remove layers cannot be grown with these rules, and
  non-integer width factors rule out duplication-based methods.
