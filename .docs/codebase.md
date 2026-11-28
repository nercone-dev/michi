# Codebase

How the code is organised, the rules it keeps, and the pitfalls found
while writing it. How to build, test and measure is in `development.md`.

## Layout

| path | what |
|------|------|
| `src/arch/` | architectures: `mod.rs` defines the interfaces (`Arch`, `ModelConfig`, `Encoder`, `LanguageModel`), `march1/` is MArch 1 (`march1.md`) |
| `src/backend/` | the `Backend` trait (`mod.rs`), the exact reference `cpu.rs`, the shared GPU code `gpu.rs` (plans, scratch, BLASLt choices), `hip/`, `cuda/`, and kernels shared by both GPU languages in `kernels/common.h` |
| `src/optim.rs` | AdamW and Muon, on the host or a device (`optimizer.md`) |
| `src/train.rs`, `src/worker.rs` | the training loop over one or more devices, each on its own thread |
| `src/checkpoint.rs` | checkpoints (safetensors, atomic writes) |
| `src/data/` | shards, media payloads, contrastive groups, preparation |
| `src/generate.rs`, `src/chat.rs`, `src/eval.rs`, `src/embed.rs`, `src/contrastive.rs` | inference, evaluation, embeddings (`inference.md`) |
| `src/config.rs` | run configuration (TOML) and its validation |
| `tests/` | `parity.rs` (GPU against CPU), `gradcheck.rs` (gradients), `grow.rs`, `train.rs` (end to end) |

Everything outside `src/arch/` works with any architecture; nothing there
may name MArch 1.

## Rules the code keeps

**Determinism.** A run repeats bit for bit given the same configuration,
data, GPU model, library version and recorded BLASLt choices
(`gemm-device-N.json`). Every reduction has a fixed order (partial sums
per chunk, then an ordered sum), atomics are used only for integer counts
(whose result does not depend on order), and
the BLASLt algorithm of each shape is chosen once and recorded, because
choosing by timing alone would let noise pick a different algorithm after
a restart. Two features rely on it: exact resumption, and the contrastive
objective's second forward pass, which must reproduce the first.

**One definition per element operation.** Where the host and a kernel do
the same work (AdamW, the Muon momentum and descent), one Rust function
(`AdamWStep::apply`, `NesterovStep`, `DescentStep`) defines the
operations and order, and the kernel mirrors it; tests compare them bit
for bit.

**The CPU backend is the reference.** It is simple and exact: it keeps
BF16 buffers in f32. `Cpu::rounding()` rounds them like a device; use it
whenever a test compares a host path with a device path bit for bit.

## Exact arithmetic on GPUs

Measured with ROCm 7.2 on gfx1200:

- HIP's `__fmul_rn(a, b)` and `__fadd_rn` are plain `a * b` and `a + b`,
  and hipcc contracts across statements by default
  (`-ffp-contract=fast`), so a multiply followed by an add became an FMA.
  Use `add_rn` / `mul_rn` / `div_rn` from `kernels/common.h`, whose bodies
  turn contraction off with `#pragma clang fp contract(off)` under clang
  and use the `__f*_rn` intrinsics under nvcc (which never fuses them).
- HIP's `__fsqrt_rn` is not correctly rounded (610K of 4M random inputs
  differed from the host); `sqrtf` is, under both compilers' defaults.
- `f2bf` with an early return for NaN compiled into a divergent branch per
  element; a select gives the same bits and is much faster.
- `exp2f` adds denormal handling (`v_ldexp_f32`);
  `__builtin_amdgcn_exp2f` does not, which the attention kernels use
  where the input range allows.
- Where host and device must agree only within a tolerance (the CPU
  reference sums in f64, the GPU in f32), contraction is allowed; what
  matters is that both placements run the same GPU kernel.

## Kernel pitfalls

- HIP has no `__trap`. Kernels use `DEVICE_TRAP()` (`__builtin_trap`
  under HIP, `__trap` under CUDA) to stop on a launch that does not match
  their compile-time constants.
- Constants live in two places: `FLASH_WAVES` (Rust) and `FA_WAVES`
  (`kernels.hip`), `EMBED_CHUNK` (`gpu.rs` and `common.h`), and the
  vocabulary limit of the embedding backward (1,024 ids, the size of its
  LDS count array). The kernels check the launch and trap; change both
  sides together.
- HIP limits `gridDim.x · blockDim.x` to below 2^32; size asserts in
  `gpu.rs` must keep the grid under it (see `normalize_rows`). Other
  kernels' asserts were not all checked against this limit.
- A `gemm` may use scratch internally (split-K). A caller that holds a
  view of scratch while calling a product that could split would alias
  it. Today only the CUDA attention does this, with batched products that
  never split.
- Embedding ids outside the vocabulary are skipped, not written out of
  bounds.
- Inspect kernels with `hipcc -S --cuda-device-only` (instruction counts,
  branches) and `-Rpass-analysis=kernel-resource-usage` (registers,
  spills, occupancy): that is how the branchy `f2bf`, the `exp2f`
  denormal path and the attention spills were found.

## Testing

- Tests check the specification, not the current behaviour: reference
  implementations in f64 (Muon, NorMuon, the contrastive loss), gradients
  by finite differences (`gradcheck.rs`), GPU against CPU (`parity.rs`),
  growth by comparing losses (`grow.rs`).
- GPU tests need the GPU; run them on the test machine
  (`development.md`).
- Keep CPU reference shapes small: the naive CPU products run at about 1
  GFLOP/s, so a (2, 768, 1536) Newton–Schulz case took about 50 s; the
  parity tests use (2, 256, 512) and (1, 512, 96).
- `TrainConfig` built in code bypasses `TrainConfig::load`, so validation
  (`OptimizerConfig::validate`) also runs in `Trainer::new`.
- The `tiny` preset's context (24 tokens) is too short for conversation
  tests; end-to-end checks of `generate --conversation`, `chat` and
  `tasks` use a model table with a longer context.
- Check that a test can fail: change the code under test (for example
  drop the gradient from the Muon momentum) and see the test fail, then
  restore it with an exact reverse edit, not `git checkout`, which would
  also drop other uncommitted work.
- No test reads `configs/michi-1/*.toml`; `michi info --config FILE`
  loads and validates one.

## Open items

- Changing the optimizer rule on resume is not detected
  (`optimizer.md`, "NorMuon").
- `tune_gemm` is on by default and writes `gemm-device-N.json` into the
  run directory; the file records candidate indices for one GPU model and
  library version, without the device or library identity.
- `GEMM_CANDIDATES`, `GEMM_TUNE_RUNS` and the split-K thresholds are
  constants in `gpu.rs`, not settings.
- Naming of activation storage differs by layer: `store_activations`
  (config), `STACKS`, `stores` (code).
- The CUDA backend is type-checked but has never been compiled or run (no
  nvcc on the test machine); its attention still materialises the score
  matrix.
