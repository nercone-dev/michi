# Development

How to build, test and measure Michi, on a development machine and on the
GPU test machine (`nercone-desktop`), and the mistakes that cost time.

## Build and check

```bash
cargo build --release --features hip
```

```bash
cargo test --release
```

```bash
cargo clippy --release --all-targets
```

- Without `--features hip` or `cuda`, only the CPU backend is built; the
  library and integration tests run on it (GPU tests are skipped).
- Clippy reports 16 warnings that predate the current code (for example
  `type_complexity`, `chunks_exact_to_as_chunks`). A change must not add
  any: compare the count with and without the change.
- Format with `cargo fmt` (`rustfmt.toml`) and check that `git diff
  --stat` only shows the intended files.
- **CUDA.** There is no nvcc on the machines used so far, so the CUDA
  backend is only type-checked, with a stub compiler that creates its
  `-o` file and nothing else:
  `NVCC=<stub> CARGO_TARGET_DIR=<scratch>/target-cuda cargo check --features cuda --all-targets`.
  Its kernels have never been compiled.

## The GPU test machine

`nercone-desktop`: Ryzen 9 5900XT, 64 GB DDR4, Radeon RX 9060 XT 16 GB
(gfx1200), Fedora, ROCm 7.2 (`hipcc` in `/usr/bin`, hipBLASLt in
`/usr/lib64`). It is reached over SSH and is also the machine the Michi 1
series trains on (`michi-1-plan.md`).

**Work in a scratch copy.** Benchmarks and experiments run in
`~/michi-opt`, a plain copy (no git) of the working tree. Do not use other
trees on that machine; old data shards there use the 778-token vocabulary
and are rejected anyway. Copy with tar (there is no rsync), and remove the
macOS AppleDouble files (`._*`) that a copy without `COPYFILE_DISABLE`
leaves behind; they do not break cargo but spoil comparisons:

```bash
git ls-files -co --exclude-standard | grep -v '^target' | COPYFILE_DISABLE=1 tar --no-xattrs -cf - -T - | ssh nercone-desktop 'cd ~/michi-opt && tar xf - && find . -name "._*" -not -path "./target*" -delete'
```

Without `--no-xattrs` the remote tar prints harmless warnings about
`LIBARCHIVE.xattr.com.apple.provenance`. Compare `md5 -q` on the Mac with
`md5sum` on the remote to confirm a copy.

**Disk.** `/tmp` there is a 32 GB tmpfs with a quota; write checkpoints
and runs under `~/michi-opt/bench/runs`.

**Missing tools.** No `rocprof`/`rocprofv3`, no `hipblaslt-bench`, and no
`hipblas-common` header (a stub header with the values from
`src/backend/hip/ffi.rs` is enough for small probes). Standalone HIP
programs link with `-L/usr/lib64 -lamdhip64` (otherwise
`__hipRegisterFatBinary` is undefined).

**Timing one kernel.** Write a small `.hip` file that `#include`s
`kernels.hip` (build with `-I ~/michi-opt/src/backend/hip`), time it with
HIP events, and make variants in a copy of the `hip/` and `kernels/`
directories so the relative include of `../kernels/common.h` still works.
In such host code use `__builtin_bit_cast` instead of `memcpy` (HIP's
device `memcpy` overload gets in the way).

## Running experiments

- **One script per round.** Write each round of runs to a script on the
  remote (`bench/exp1.sh` …) and start it with `nohup … < /dev/null &`.
  Commands with nested quotes passed directly through `ssh '…'` broke
  silently and printed empty results. In remote heredocs, compute
  conditional lines into a variable first: `${INIT:+init_checkpoint =
  \"$INIT\"}` inside an unquoted heredoc left the backslashes in the TOML.
- **Make runs idempotent.** An arm whose `latest` checkpoint already names
  its final step is skipped, so a script can be restarted after an
  interruption.
- **Chain rounds with markers.** A script ends by printing a marker
  (`EXP1 DONE`); the next one waits with `while ! grep -q "EXP1 DONE"
  out; do sleep 30; done`. Start a script only when the GPU is free:
  `pgrep -f "[m]ichi train" || nohup ./exp3.sh …`.
- **`pgrep -f` matches its own command line.** A wait loop `while pgrep
  -f steady.sh` inside a command that contains `steady.sh` never ends (it
  stalled a queue for 3.5 hours). Write the pattern as `[s]teady.sh`. For
  the same reason `pkill -f` with such a pattern can kill the SSH shell
  running it; kill by PID.
- **Freeze the binary of a running experiment.** Build new code into
  another directory (`CARGO_TARGET_DIR=~/michi-opt/target-nm`) or copy
  the binary for the experiment, so a rebuild does not change running or
  queued arms. Label results by the code they ran.
- **A failed build still runs the old binary.** A chain `cargo build …;
  ./target/release/michi train …` benchmarked the previous binary after a
  kernel failed to compile. Join with `&&`, or check the build's exit
  status. Also, `cargo run --example X` does not rebuild
  `target/release/michi`.
- **Make A/B arms differ in one thing.** Copy one arm's configuration and
  change only `out_dir` and the setting under test, so seed, data order
  and evaluation stay identical.

## Measuring without fooling yourself

- **Speed: trained checkpoints, configured step size, idle GPU.** A fresh
  model routes unevenly and runs about 4–6% faster than a trained one, and the
  skew differs by optimizer in short runs (`optimizer.md`, "Cost"). The
  optimizer's fixed cost per step makes small steps look worse: at 8
  windows per step the host optimizer looked like 40–50% of Large's step,
  at the configured 128 windows it is about 8%. Grow realistic Medium and
  Large checkpoints from trained smaller ones (`michi grow` takes seconds
  on the CPU) when no trained checkpoint exists. Any other job on the GPU
  invalidates speed and memory numbers.
- **Skip the first steps.** They measure BLASLt candidates, build plans
  and tables (about 3 s even after a resume). Read steps after about 10.
- **Products: random data, warm up per shape.** This GPU is power-limited:
  constant inputs run 10–15% faster than random ones. The first call of a
  shape includes plan creation; repeat it. Some shapes vary by up to 50%
  between runs (4096 × 2304 × 768: 26–41 TFLOPS).
- **Peak memory.** The scripts poll
  `/sys/class/drm/card*/device/mem_info_vram_used` every 0.3 s and
  subtract the idle value read before the run. The value is for the whole
  device: a negative or tiny peak means the run failed (read its log for
  out-of-memory errors) or the previous process had not released its
  memory yet. Compare peaks only between runs with the same start
  (fresh or from a checkpoint) and the same BLASLt state; one run from a
  checkpoint peaked 2.7 GB lower than the same configuration fresh, for
  no known reason.
- **Loss: not on the benchmark data.** `~/michi-opt/bench/data/train`
  (about 400M tokens of the machine's own text files) is for speed only;
  trained checkpoints reach very low losses on it. The A/B corpus has the
  same character (`michi-1-experiments.md`, "Method").
- **Changing `micro_batch` at equal tokens per step changes results.**
  The MoE balance and routing work per micro-batch, so the losses differ
  slightly (Base step 5: 4.412 at 4 × 2 against 4.406 at 2 × 4).
- **Choose learning rates from the end of a run**, not from early
  evaluations (`michi-1-experiments.md`).

## Checking facts about datasets

The Hugging Face API is faster and more reliable than web search for
licences and gating: `https://huggingface.co/api/datasets/<id>` gives
`gated`, the `license:` tags and size categories, and
`https://huggingface.co/datasets/<id>/raw/main/README.md` the card. For
generated data, the generator must come from the card or the paper
(`michi-1-data.md`).
