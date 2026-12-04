# Training Michi 1

How to train the Michi 1 models with the configurations in
`configs/michi-1/`. The reasons behind the plan, the data and the settings
are in `.docs/michi-1-plan.md`, `.docs/michi-1-data.md` and
`.docs/michi-1-experiments.md`.

## Order of the runs

```
0-base.toml ─┬─ 0-base-anneal.toml ── 0-base-sft.toml            Michi 1 Base
             └─ (grow) 1-small.toml ─┬─ 1-small-anneal.toml ── 1-small-sft.toml
                                     ├─ 4-embedding.toml (after 1-small-anneal)
                                     └─ (grow) 2-medium.toml ─┬─ ...
                                                              └─ (grow) 3-large.toml ─ ...
```

Each `*-anneal.toml` starts from the last checkpoint of its pretraining
run, and each `*-sft.toml` from the last checkpoint of its anneal run, through
`init_checkpoint`.

Small, Medium and Large start from the previous model's pretraining run,
grown into the larger model. Run the growth before each of them:

```bash
michi grow --from runs/michi-1-base --model michi-1-small --out runs/michi-1-small-grown
```

```bash
michi grow --from runs/michi-1-small --model michi-1-medium --out runs/michi-1-medium-grown
```

```bash
michi grow --from runs/michi-1-medium --model michi-1-large --out runs/michi-1-large-grown
```

The grown model computes the same function as the smaller one (up to the
norm `eps` and BF16 rounding, about 2e-4 relative), so its first loss is the
smaller model's last (`.docs/march1-growth.md`).
Growing runs on the CPU and takes seconds to a minute; it needs host memory
for both models in f32 (about 20 GB for Medium to Large).

## 1. The machine

The configurations are sized for one AMD Radeon RX 9060 XT (16 GB, RDNA 4)
with a 16-core CPU and 64 GB of host memory (`nercone-desktop`,
`.docs/michi-1-plan.md`). Other GPUs work too; see "Memory and speed
settings" to size `micro_batch` for them.

- ROCm 7.x with HIP, `hipcc` and hipBLASLt.
- Disk: about 250 GB for data (the pretraining pool is about 90 GB of
  shards plus about 80 GB of media payloads, the anneal pools about 45 GB)
  and checkpoints: 14 bytes per parameter with the optimizer state (Large
  about 29 GB each). Two checkpoints of every run take about 340 GB; keep
  only the last checkpoint of finished runs to need less.
- The series runs for about three weeks in total (22 days), Large alone
  about 13 days: keep the machine cool and on a stable power supply. Every run
  resumes exactly after an interruption.

## 2. Build

```bash
cargo build --release --features hip
```

`MICHI_HIP_ARCH` selects the GPU (default `gfx1200`, the RX 9060 XT; for
example `gfx1201` for the RX 9070 series). For NVIDIA GPUs, build with
`--features cuda` and `MICHI_CUDA_ARCH` (the compute capability, such as
`89` or `90`).

## 3. Prepare the data

`tools/michi-1-data` downloads every source from Hugging Face (and COCO
and DOCCI images from their own servers), converts it to JSONL, mixes it
in the shares of `.docs/michi-1-data.md` and runs `michi prepare`. It
needs Python 3.8 or later and a Hugging Face login that has accepted the
terms of `amphion/Emilia-Dataset`, `Salesforce/xlam-function-calling-60k`
and `Idavidrein/gpqa` (evaluation only).

```bash
cd tools/michi-1-data && python -m venv .venv && .venv/bin/pip install .
```

For each pool (`pretrain`, `anneal`, `anneal-codemath`, `anneal-long`,
`sft`, `pairs`), build the JSONL files, then write the shards into
`data/<pool>/train` and `data/<pool>/val`:

```bash
.venv/bin/python -m michi_data build pretrain --work ../../data-work --jobs 6
```

```bash
.venv/bin/python -m michi_data prepare pretrain --work ../../data-work --data ../../data --michi ../../target/release/michi
```

`status POOL --work DIR` shows how far a build is; a build started again
runs only the parts that did not finish. Each part reads only as much of
its source as it needs, streaming the files over HTTP, so the whole
series transfers a few hundred GB (images and audio are most of it). The
JSONL files can be deleted after `prepare`. The benchmark task files
(below, and `docs/inference.md`, "Benchmark tasks") are written with:

```bash
.venv/bin/python -m michi_data tasks --out ../../data/tasks
```

Two scripts run the same steps from the repository's root.
`tools/michi-1-data/build.sh POOL JOBS` builds a pool after removing the
unfinished parts of a stopped build (it refuses while a build of that pool
is running). `tools/michi-1-data/prepare.sh POOL...` writes the shards and
then marks each pool ready with `data/<pool>/.ready`, the file that
`tools/michi-1-train/series.sh` waits for ("6. Train"). They keep the
JSONL files, the download cache and the Python environment in a work
directory, `~/michi-work` unless `MICHI_WORK` names another (`MICHI_POOLS`,
`MICHI_DATA_CACHE` and `PYTHON` set each one separately; the comments at
the top of each script list them):

```bash
python -m venv ~/michi-work/venv && ~/michi-work/venv/bin/pip install ./tools/michi-1-data
```

```bash
tools/michi-1-data/build.sh pretrain 6 && tools/michi-1-data/prepare.sh pretrain
```

To prepare data of your own instead, convert each source to JSONL
(`{"text": ...}` for documents, `{"turns": [...]}` for conversations),
mix it, and write the shards:

```bash
michi prepare --format jsonl --out data/pretrain/train pretrain/*.jsonl
```

```bash
michi prepare --format jsonl --out data/pretrain/val pretrain-val/*.jsonl
```

```bash
michi prepare --format jsonl --out data/anneal/train anneal/*.jsonl
```

```bash
michi prepare --format jsonl --out data/anneal-codemath/train anneal-codemath/*.jsonl
```

```bash
michi prepare --format jsonl --out data/anneal-long/train anneal-long/*.jsonl
```

```bash
michi prepare --format jsonl --loss-roles self --out data/sft/train sft/*.jsonl
```

```bash
michi prepare --format jsonl --loss-roles self --out data/sft/val sft-val/*.jsonl
```

```bash
michi prepare --format groups --out data/pairs/train pairs/*.jsonl
```

```bash
michi prepare --format groups --out data/pairs/val pairs-val/*.jsonl
```

Each output directory must be empty. Shards take 2 bytes per token, so the
45B-token pretraining pool needs about 90 GB, plus its media payloads.

Hold out a few thousand documents of every source for the validation sets;
never put the same documents in both. (`tools/michi-1-data` holds out one
record in 256 by its hash, in every pool, so no pool trains on another
pool's validation records.)

Conversations: a turn has a `role` (`system`, `self` for the model, `other`
for the user), optional `thoughts` (chain of thought) and `contents`. A
content block is `data` (text in `text`, or bytes in `base64`), `visual` or
`audio`:

```json
{"turns": [
  {"role": "system", "contents": [{"type": "data", "text": "{\"tools\": [...]}"}]},
  {"role": "other", "contents": [{"type": "data", "text": "What is 12 * 13?"}]},
  {"role": "self", "thoughts": [{"type": "data", "text": "12 * 13 = 156."}],
   "contents": [{"type": "data", "text": "156"}]}
]}
```

Images and audio (input only; `.docs/march1-media.md`):

```json
{"type": "visual", "width": 256, "height": 256, "base64": "<raw RGB bytes>"}
{"type": "audio", "sample_rate": 16000, "base64": "<16-bit little-endian mono PCM>"}
```

Images are raw 8-bit RGB, row by row, with width and height multiples of 8
(decode and resize JPEG/PNG files first, for example with Pillow). Audio
must be 16 kHz mono. A 256x256 image becomes 1,024 tokens; a second of
audio 50 tokens. Their payloads are stored next to each shard (`.mmed`
files), about 200 KB per 256x256 image.

There is no tool role. Convert every tool-calling source to the one
convention of `docs/inference.md` ("Tools"): the tools as
`{"tools": [...]}` in a `system` turn, each call as a data block
`{"tool_call": {"name", "arguments"}}` of the model's (`self`) turn, and
each result as `{"tool_result": {"name", "content"}}` in an `other` turn.
The inference code reads tool calls in exactly this form.

Drop conversations longer than 12,288 bytes (24,576 for Large's SFT): the
window would cut their ending off.

## Memory and speed settings

Four settings decide how much device memory a run uses and how fast it
is. The configurations in `configs/michi-1/` use the fastest settings that
fit a 16 GB GPU:

| model  | micro_batch | `store_activations` | `optimizer.placement` | peak memory |
|--------|-------------|---------------------|-----------------------|-------------|
| Base   | 4 | `["global", "local"]` | `"device"` | 13.9 GB |
| Small  | 2 | `["global", "local"]` | `"device"` | 15.0 GB |
| Medium | 2 | `["global", "local"]` | `"host"`   | 15.2 GB |
| Large  | 2 (1 at 24,576 bytes) | `[]` | `"host"` | 14.7 GB |

These peaks are with Muon (about 0.1 GB more than AdamW); Large at 24,576
bytes is an estimate.

- `optimizer.placement`: `"device"` keeps the optimizer state (f32 master
  weights and two moments, 12 bytes per parameter) in device memory and
  updates it with one kernel; `"host"` (the default) keeps it in host
  memory and moves gradients and weights over the bus every step. Device
  is much faster (Base on an RX 9060 XT: 21% of every step spent outside
  the GPU work with host, 2% with device) and gives the same results.
- `store_activations`: the stacks that keep their activations for the
  backward pass instead of recomputing them, `["global", "local"]` for
  both (a quarter fewer FLOPs), `[]` (the default) for the least memory.
  The results are the same either way.
- `tune_gemm` (default `true`): measure the matrix-product algorithms of
  the GPU's BLASLt library once per shape and use the fastest. The choices
  are kept in `out_dir/gemm-device-<index>.json`, so that a resumed run
  uses the same algorithms and continues exactly; keep that file with the
  checkpoints. The choices hold for one GPU model and library version: a
  run resumed on another GPU or ROCm/CUDA version is not bitwise the same
  continuation (a recorded choice the library no longer offers is measured
  again, with a warning). The first step is slower while it measures
  (seconds); the expert products of MoE models get new shapes as the
  routing changes (rows per expert, in multiples of `row_align`), each
  measured once when it first appears, a few milliseconds each.
- `chunk_tokens` (default 8192): a local stack that recomputes its
  activations runs, with the head, on this many tokens at a time, and its
  workspace holds one such pass instead of the whole micro-batch (Large:
  0.9 GB less at micro_batch 2). The results are the same up to the
  summation order of the weight gradients.

Device memory per sequence of 12288 tokens, and the fixed part with the
optimizer on the device (estimates, within a few percent of measured
peaks; add about 0.6 GB of workspace):

| model  | recompute | store global | store both | weights, gradients, optimizer |
|--------|-----------|--------------|------------|------|
| Base   | 0.82 GB   | 1.70 GB      | 2.10 GB    | 4.7 GB  |
| Small  | 0.85 GB   | 1.92 GB      | 2.52 GB    | 9.2 GB  |
| Medium | 1.15 GB   | 3.08 GB      | 4.09 GB    | 18.3 GB |
| Large  | 1.24 GB   | 3.64 GB      | 4.90 GB    | 36.6 GB |

With `placement = "host"`, the last column is a third as large (6 bytes
per parameter on the device) and the optimizer needs 12 bytes per
parameter of host memory instead.

For example, Base with everything on the device and stored at micro_batch
4: 4.7 + 0.6 + 4 x 2.10 = 13.7 GB. On a GPU with more memory, raise
`micro_batch` (and lower `grad_accum` by the same factor) or move the
optimizer to the device: Large with everything on an 80 GB GPU is
36.6 + 0.6 + 4 x 4.90 = 57 GB at micro_batch 4.

If a run fails on memory, halve `micro_batch` and double `grad_accum`
(same tokens per step), or store fewer stacks; storing only `global`
saves the most memory per FLOP recomputed (Medium: 12.3 GB, about 9%
slower). Peaks are highest in the first steps, while `tune_gemm` measures.

## Optimizer (`optimizer.kind`)

`optimizer.kind` chooses the update rule:

- `"adamw"` (the default): AdamW for every parameter.
- `"muon"`: Muon for the matrices of the transformer blocks (attention
  q, k, v and output; feed-forward gate, up and down; the MoE router and
  each expert matrix), AdamW for the rest (embeddings, head, norms, input
  and media projections). It works with either placement: with
  `"host"`, the momentum and master weights stay in host memory and only
  the orthogonalisation runs on the first GPU (bitwise the same results).
  It uses the same `lr`,
  `weight_decay` and `grad_clip` as AdamW (its updates are scaled to the
  size of AdamW's), so a configuration switches by changing `kind`. The
  best learning rate still differs: on Michi 1 Base, Muon's was 8–16
  times AdamW's, so check the rate after a switch ("Learning-rate check").

```toml
[optimizer]
kind = "muon"
placement = "device"   # or "host"
# The defaults; change them only for experiments.
[optimizer.muon]
momentum = 0.95          # Nesterov momentum
ns_steps = 5             # Newton–Schulz steps
ns_coefficients = [3.4445, -4.7750, 2.0315]
rms = 0.2                # update RMS per unit of lr
eps = 1e-7
row_norm = false         # NorMuon (below)
row_beta = 0.95
workspace = 8388608      # elements per batch of matrices (about 125 MB)
```

`row_norm = true` turns Muon into NorMuon (Li et al. 2025): after the
orthogonalisation, every row of a matrix (one output neuron) is divided by
the square root of a moving average of its mean square (decay `row_beta`),
and the whole matrix is scaled to an update RMS of `rms` per unit of `lr`.
Plain Muon gives some neurons much larger updates than others; NorMuon
evens them out. It keeps one number per row in the second moment of the
optimizer state, which Muon leaves unused, so it needs no extra memory and
checkpoints keep their form. Switching it on or off is a change of the
update rule: do it at a fresh optimizer state (a grown or `init_checkpoint`
start), not when resuming a run.

Muon costs 2–4% of the tokens per second at the configured step sizes
(Base 146K against 150K with the optimizer on the device; Medium 57.4K
against 58.8K and Large 36.3K against 37.0K on the host), and needs about
125 MB more device memory; it uses the same memory per parameter as AdamW.
It reaches the same loss with fewer tokens, which is why the Michi 1
configurations use it. Checkpoints have the same form for both. A run resumes exactly
with the same `kind`; a checkpoint loaded with `init_checkpoint` (for
example after `michi grow`) starts a fresh optimizer state either way, so
a grown model can switch. For the measured effect on the loss, see
`.docs/michi-1-experiments.md`.

## 4. Speed check

Before the first long run, check the speed on real data: copy
`0-base.toml` with `steps = 60`, `out_dir` set to a scratch directory and
`checkpoint_every = 0`, `eval_every = 0`, then run `michi train`. Skip the
first ten logged steps (measurements of the matrix products, warmup) and
read `tok/s`, `TFLOPS` and `opt` from the rest. On an RX 9060 XT, Base
with Muon reaches about 150K tokens/s (about 33 TFLOPS as the log counts
them). This is a fresh model; a trained one runs at about 146K, because
its experts are used more evenly. Much less
points to throttling (temperature, power) or another program on the GPU.

`opt` is the share of a step outside the forward and backward passes (the
optimizer, mostly): with Muon about 3–5% for Base and Small with
`placement = "device"` (AdamW: about 1%), and about 8% for Medium and
Large with `"host"` (bound by host memory bandwidth). It is a fixed time
per step, so a larger `grad_accum` lowers its share; judge it only at the
configured step size.

## 5. Learning-rate check

The rates in `configs/michi-1/` were bracketed on Base with Muon
(`.docs/michi-1-experiments.md`, "Learning rate, NorMuon and patch size").
To check them on your data or after changing the model, run 1,500 steps
of `0-base.toml` with the settings of that bracket (`grad_accum = 4` for
16 windows per step, `warmup_steps = 150`, `checkpoint_every = 0`) and
`lr` (and `min_lr`) at half, one and two times the configured value, each
in its own `out_dir`. Each run takes about 40 minutes on an RX 9060 XT. Keep the value whose loss
curve is smooth and lowest at the end; when two are close, keep the lower
one. Scale the other models' rates by the same factor.

## 6. Train

```bash
michi train configs/michi-1/0-base.toml
```

A run resumes from the newest checkpoint in its `out_dir` when started
again with the same configuration and data (and, for an exact
continuation, the same `gemm-device-*.json` files). If a run fails on
memory, see "Memory and speed settings".

`tools/michi-1-train/series.sh` runs every run of the series in the order
above, growth included. It waits for each run's data to be marked ready
(`data/<pool>/.ready`, written by `tools/michi-1-data/prepare.sh`), so it
can be started while the later pools are still being built. A finished run
is skipped and an unfinished one resumes, so the script can be started
again after an interruption or a failure. It stops at the first failure,
writes `runs/michi-1-<model>.finished` when a model's last run is done,
and logs to `runs/series.log` and `runs/<config>.log`:

```bash
setsid nohup tools/michi-1-train/series.sh > /dev/null 2>&1 < /dev/null &
```

## Time and cost

On an RX 9060 XT (measured; `.docs/michi-1-plan.md`, "Compute
budget", with Muon): Base about 1.4 days with anneal and SFT, Small 1.7,
Medium 6.0, Large 13.0 days, about 22 days in total. At about 300 W for
the whole machine that is about 160 kWh, roughly ¥5,000 at ¥31/kWh.
Large's pretraining can be stopped early at any checkpoint and annealed
from there (about 2.1 days less at step 16,000).
