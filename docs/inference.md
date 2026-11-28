# Using Michi models

How to run a trained model: generating text, conversations with images,
audio and tools, measuring accuracy on benchmark tasks, and using the same
functions from Rust. Training is in `docs/training.md`.

All commands take `--checkpoint` (a checkpoint directory written by `michi
train` or `michi grow`), and run on the GPU backend of the build, or on the
CPU with `--cpu` (slow; for tests).

## Generating text

```bash
michi generate --checkpoint runs/michi-1-small-sft/step-00003000 --prompt "fn main() {"
```

`--prompt` continues raw text; `--chat TEXT` asks for a reply to one
message. Sampling: `--temperature` (0 picks the most likely token every
time; default 0.8), `--top-k` (default 50), `--top-p` (default 0.95),
`--seed`, and `--max-tokens` (default 256; tokens are bytes).

Generation runs the global stack of MArch 1 once per patch of 6 bytes, not
once per byte, and the small local stack once per byte over one patch. The
logits are those of a full forward pass (bitwise on the CPU backend; on a
GPU the matrix-product library may choose other algorithms for the shorter
shapes, so they are expected to agree up to BF16 rounding; this has not
been measured on a GPU yet). How and why: `.docs/inference.md`.

## Conversations

A conversation is a JSON record in the training format (`docs/training.md`,
"Prepare the data"): turns of `system`, `other` (the user) and `self` (the
model), each with optional `thoughts` and `contents`. Contents can be
images (`visual`) and audio (`audio`), so a question can be about a picture
or a recording.

```bash
michi generate --checkpoint CK --conversation question.json --max-tokens 4096
```

prints the model's next turn as one JSON object:

```json
{"turn": {"role": "self", "thoughts": [{"type": "data", "text": "..."}],
          "contents": [{"type": "data", "text": "..."}]},
 "tool_calls": [], "finished": true}
```

`turn` can be appended to the conversation's `turns` as it is.
`finished` is `false` when `--max-tokens` or the context ended the turn
before the model did; such a turn has no end and should not be appended.

`michi chat --checkpoint CK [--system TEXT]` is an interactive conversation
on the terminal. Thoughts are shown dimmed; `/reset` starts over, `/save
FILE` writes the conversation as a record, `/quit` ends.

## Tools

Michi models call tools with one convention, used both in the training data
and here (`src/chat.rs`):

- Offer the tools in a `system` turn, as a data block holding
  `{"tools": [{"name": ..., "description": ..., "parameters": {JSON Schema}}]}`.
- The model calls a tool with a data block of its turn holding exactly
  `{"tool_call": {"name": ..., "arguments": {...}}}`. `generate
  --conversation` lists the calls in `tool_calls`.
- Return each result in an `other` turn, as a data block holding
  `{"tool_result": {"name": ..., "content": ...}}`, and ask for the next
  turn again.

## Benchmark tasks

```bash
michi tasks --checkpoint CK --tasks gsm8k.jsonl --out results.jsonl
```

A task file has one task per line. The prompt is a conversation (`turns`)
that the model answers with its next turn:

```json
{"suite": "gsm8k", "turns": [{"role": "other", "contents": [{"type": "data", "text": "Natalia sold ..."}]}],
 "answer": "72", "match": "number"}
{"suite": "mmlu", "turns": [...], "choices": ["A", "B", "C", "D"], "answer": 2}
```

- With `choices`, the model is not asked to write anything: each choice is
  scored by its log-likelihood as the whole content block of the reply
  (its bytes and the end of the block, so that a choice is not preferred
  for being the beginning of another), and the most likely one is the
  model's answer (`answer` is its index).
- Otherwise the model writes its reply with greedy decoding (up to
  `--max-tokens`, default 2048, including its thoughts), and its last
  content block that is not a tool call is compared with `answer` by
  `match`: `exact` (after trimming), `contains`, `number` (the last number
  in the reply equals the answer's; commas are ignored), or `tool` (the
  reply calls the tool `{"name", "arguments"}` of the answer).

The result prints the accuracy of each suite; `--out` writes every task's
reply. A task that cannot be run (longer than the context) counts as wrong
and is reported on stderr. Convert benchmarks to this format once and keep the files; the
benchmarks used for Michi 1 and their licenses are listed in
`.docs/michi-1-data.md` ("Evaluation").

## From Rust

The `michi` crate is the same code as a library:

```rust
use michi::arch::{Output, Passes};
use michi::backend::hip::Hip; // or cpu::Cpu, cuda::Cuda
use michi::backend::Backend;
use michi::chat::Chat;
use michi::checkpoint::Checkpoint;
use michi::generate::Sampling;

let be = Hip::open(0);
let ck = Checkpoint::load(std::path::Path::new("runs/michi-1-small-sft/step-00003000"), false)?;
let cfg = ck.state.model.clone();
let mut model = cfg.build(&be, 1, cfg.context_len(), &Passes::Inference, Output::Tokens)?;
model.set_weights(&be, &ck.weights);
model.set_state(&be, &ck.model_state)?;
let enc = cfg.arch().encoder(None)?;

let mut chat = Chat::new();
chat.say("other", "What is 12 * 13?");
let reply = chat.reply(&be, &mut *model, &*enc, 2048, &Sampling::default(), |_| {})?;
for c in reply.tool_calls() { /* run the tool, then chat.say("other", &ToolCall::result_block(...)) */ }
```

- `LanguageModel::next_logits` gives the logits of the next token of a
  sequence and keeps the global state between calls (`michi::generate`
  builds sampling on it).
- `michi::eval::TaskEval` runs one benchmark task; `Evaluator` measures the
  loss on held-out shards; `michi::embed::EmbedPlan` embeds sequences with
  an embedding model.
