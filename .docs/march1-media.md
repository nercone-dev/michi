# MArch 1 audio and visual input

Images and audio are input only (the model reads them, it never generates
them). Each media token carries a payload of many values, so one token
stands for an 8x8 block of pixels or 20 ms of audio instead of one byte.

## How it works

- **Tokens.** Three media tokens (`src/arch/march1/tokens.rs`): `Visual`,
  `VisualRow` (the first block of a row of blocks, so that the model knows
  the image width) and `Audio`. One token per block or frame pair, rather
  than one token per sample or colour value, keeps media short and the
  vocabulary at 269 tokens (a token per sample and per RGB value needed
  778, and a window then held one 64x64 image or 0.4 s of audio).
- **Payloads** (`src/arch/march1/encode.rs`, `MediaEncoding`):
  - visual: the 192 RGB values of an 8x8 block (rows, columns, channels).
    Images must have sizes that are multiples of 8.
  - audio: 16 kHz 16-bit mono PCM; a 64-band power mel spectrogram (HTK
    mel scale, 25 ms periodic Hann windows every 10 ms, 512-point FFT,
    0–8 kHz; `src/dsp.rs`) in dB, mapped linearly from [-100, 50] dB to
    [0, 255]; two frames per token (128 values).
- **Storage** (`src/data/media.rs`): a token shard `x.mtok` keeps its
  payloads in `x.mmed`, in runs of consecutive tokens with payloads of the
  same length. The index holds one entry per run (an image or a clip), not
  per token, so opening a shard costs little memory. `michi prepare` writes
  both; training reads the payloads of each window with its tokens.
- **Model** (`src/arch/march1/model.rs`). The payload `q` of the token at
  position `j` becomes `q / 127.5 - 1`, is projected by
  `global.media.visual` (`[global_embed, 192]`) or `global.media.audio`
  (`[global_embed, 128]`) and added to that token's embedding in the global
  input (row `j + patch`, as the global input of a patch is the previous
  patch's tokens). The token's own embedding acts as a learned bias per
  kind. The local stack and the head treat media tokens like any other
  token without loss. Only existing backend operations are used (GEMM,
  `combine` with a zero row for rows without media, `gather` for the
  gradient), so the GPU backends needed no new kernels. The payload rows of
  each kind are padded to a multiple of `Model::MEDIA_ROW_ALIGN` (64) with
  zero payloads: the GPU backends keep one plan per matrix shape, and the
  number of payloads changes with every batch (as `moe.row_align` does for
  experts). The payload buffers cost memory for every token model, about
  0.4 GB at 16 x 12,288 tokens with `global_embed` 256, also for text-only
  data.
- **Generation** never samples media tokens (`Arch::input_only`): they would
  need a payload, and the model is not trained to produce them. Prompts may
  contain media (`generate --conversation`, `chat`): their payloads are
  uploaded with the tokens.

## Capacity

| input | tokens | share of a 12,288-token window |
|-------|--------|--------------------------------|
| 256x256 image | 1,024 | 8% |
| 384x384 image | 2,304 | 19% |
| 10 s of audio | 500 | 4% |
| whole window of audio | — | about 245 s |

The global stack sees one position per patch of six tokens: about 170
positions for a 256x256 image, or 8.3 per second of audio.

## Choices and rejected options

- **Payload per token, not per patch.** Attaching a payload to a whole patch
  (one global position per 16x16 pixels, as in ViT or Fuyu) would compress
  more, but media would then have to start at patch boundaries, which
  depend on the model's patch size, while shards are shared by every model
  of the architecture. A payload per token works at any position and with
  any patch size, and the patch still groups six media tokens into one
  global position.
- **8x8 blocks (192 values) into a 192- or 256-wide embedding.** Larger
  blocks would project more values into the same embedding width (a lossy
  bottleneck) and make images coarser in token count. `global_embed` is at
  least 192 in every preset, so that a visual payload is not squeezed into
  fewer dimensions than it has.
- **Log-mel instead of raw samples for audio.** A linear projection of raw
  waveform frames is sensitive to phase and needs much more capacity; a
  log-mel spectrogram is the usual input of speech models (as in Whisper)
  and is computed once at preparation time.
- **One sample rate.** Audio at another rate is rejected rather than
  resampled, so that preparation never guesses; resample before writing the
  JSONL.
- **Not in embeddings.** `michi embed` and contrastive groups reject media,
  because embedding models are trained and evaluated on text only. Adding
  payloads to groups is possible later.
- **Disk.** Payloads are raw bytes (a 256x256 image takes ~200 KB, 10 s of
  audio ~64 KB). Compressing them would save disk but cost CPU at every
  training step.
