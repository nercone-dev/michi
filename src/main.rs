use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use michi::arch::{Arch, LanguageModel, ModelConfig, ModelSpec, Output, Passes, Pooling};
use michi::backend::Backend;
use michi::backend::cpu::Cpu;
use michi::bench::Bench;
use michi::checkpoint::{Checkpoint, DataIdentity, TrainState};
use michi::config::TrainConfig;
use michi::contrastive::InfoNce;
use michi::data::dataset::Dataset;
use michi::data::groups::GroupDataset;
use michi::data::prepare::{GroupPreparer, InputFormat, Preparer, encode_item};
use michi::embed::EmbedPlan;
use michi::eval::{Evaluator, Task, TaskEval, TaskResult};
use michi::chat::{Chat, ReplyEnd};
use michi::generate::{Generator, Sampling};
use michi::train::{GroupBatch, GroupLoader, Loader, Trainer, eval_batches};

const USAGE: &str = "\
michi: training and evaluation of Michi models

usage:
  michi info [--arch ARCH | --model SPEC | --config TRAIN.toml]
  michi prepare [--arch ARCH] --format raw|jsonl|groups --out DIR [--shard-tokens N] [--loss-roles ROLES] INPUT...
  michi train TRAIN.toml [BACKEND]
  michi grow --from CHECKPOINT --model SPEC --out DIR [--seed N]
  michi eval --checkpoint PATH --data DIR [--seq-len N] [--micro-batch N] [--sequences N]
             [--pooling last|mean] [--groups N] [--temperature T] [--device N] [BACKEND]
  michi embed --checkpoint PATH --input FILE.jsonl [--out FILE.jsonl] [--pooling last|mean]
              [--seq-len N] [--micro-batch N] [--device N] [BACKEND]
  michi generate --checkpoint PATH (--prompt TEXT | --chat TEXT | --conversation FILE.json)
                 [--max-tokens N] [--temperature T] [--top-k K] [--top-p P] [--seed S]
                 [--device N] [BACKEND]
  michi chat --checkpoint PATH [--system TEXT] [--max-tokens N] [--temperature T] [--top-k K]
             [--top-p P] [--seed S] [--device N] [BACKEND]
  michi tasks --checkpoint PATH --tasks FILE.jsonl [--out RESULTS.jsonl] [--max-tokens N]
              [--limit N] [--device N] [BACKEND]
  michi bench [--model SPEC] [--micro-batch N] [--seq-len N] [--device N] [BACKEND]

`generate --conversation` answers a conversation record ({\"turns\": [...]},
with images and audio as in training data) with the model's next turn as
JSON, including its tool calls. `chat` is an interactive conversation.

`tasks` measures accuracy on benchmark tasks (docs/inference.md).

`grow` writes a checkpoint of the larger model SPEC that computes the same
function as CHECKPOINT; use it as `init_checkpoint` of the next run.

ARCH is an architecture name (default march1). SPEC is a preset, written
<arch>/<preset> or just <preset> (for example tiny or march1/tiny).
BACKEND is --backend cpu|hip|cuda, or --cpu for --backend cpu. The CPU
reference backend is slow (for tests and debugging). Without one, the GPU
backend of this build is used (build with --features hip or --features cuda).
";

/// Command-line arguments: positionals, `--key value` options and
/// value-less `--flags`.
struct Args {
    positional: Vec<String>,
    options: HashMap<String, String>,
    flags: Vec<String>,
}

impl Args {
    const FLAGS: [&'static str; 2] = ["cpu", "help"];

    fn parse(raw: &[String]) -> Result<Args, String> {
        let mut a = Args { positional: Vec::new(), options: HashMap::new(), flags: Vec::new() };
        let mut i = 0;
        while i < raw.len() {
            if let Some(key) = raw[i].strip_prefix("--") {
                if Self::FLAGS.contains(&key) {
                    a.flags.push(key.to_string());
                } else {
                    let v = raw.get(i + 1).ok_or_else(|| format!("--{} needs a value", key))?;
                    if a.options.insert(key.to_string(), v.clone()).is_some() {
                        return Err(format!("--{} given twice", key));
                    }
                    i += 1;
                }
            } else {
                a.positional.push(raw[i].clone());
            }
            i += 1;
        }
        Ok(a)
    }

    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }

    fn get(&self, k: &str) -> Option<&str> {
        self.options.get(k).map(String::as_str)
    }

    fn need(&self, k: &str) -> Result<&str, String> {
        self.get(k).ok_or_else(|| format!("--{} is required", k))
    }

    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T, String> {
        match self.get(k) {
            Some(v) => v.parse().map_err(|_| format!("--{}: invalid value {:?}", k, v)),
            None => Ok(default),
        }
    }

    /// Reject options that the command does not know.
    fn only(&self, known: &[&str]) -> Result<(), String> {
        for k in self.options.keys() {
            if !known.contains(&k.as_str()) {
                return Err(format!("unknown option --{}", k));
            }
        }
        Ok(())
    }
}

/// A command that runs on any backend; `device` is the device to open.
trait Command {
    fn run<B: Backend + 'static>(&self, device: i32) -> Result<(), String>;
}

/// The backends of this build.
const BACKENDS: &[&str] = &[
    "cpu",
    #[cfg(feature = "hip")]
    "hip",
    #[cfg(feature = "cuda")]
    "cuda",
];

/// The backend named by `--backend` / `--cpu`, or the GPU backend of this
/// build.
fn backend_name(args: &Args) -> Result<&'static str, String> {
    let named = match (args.flag("cpu"), args.get("backend")) {
        (true, Some(b)) if b != "cpu" => return Err("--cpu contradicts --backend".into()),
        (true, _) => Some("cpu"),
        (false, b) => b,
    };
    match named {
        Some(b) => BACKENDS
            .iter()
            .copied()
            .find(|&x| x == b)
            .ok_or_else(|| format!("backend {:?} is not in this build (available: {})", b, BACKENDS.join(", "))),
        None => match BACKENDS[1..] {
            [gpu] => Ok(gpu),
            [] => Err("this build has no GPU backend; rebuild with --features hip or cuda, or pass --cpu".into()),
            _ => {
                Err(format!("this build has several GPU backends; choose one with --backend ({})", BACKENDS.join(", ")))
            }
        },
    }
}

fn dispatch(cmd: &impl Command, backend: &str, device: i32) -> Result<(), String> {
    match backend {
        #[cfg(feature = "hip")]
        "hip" => cmd.run::<michi::backend::hip::Hip>(device),
        #[cfg(feature = "cuda")]
        "cuda" => cmd.run::<michi::backend::cuda::Cuda>(device),
        _ => cmd.run::<Cpu>(device),
    }
}

/// Build a model for inference from a checkpoint directory or a
/// `model.safetensors` file, for batches of `max_batch` x `max_len` tokens
/// (`max_len` defaults to the model context). Also returns the checkpoint's
/// embedding pooling, if it is an embedding model.
fn load_model<B: Backend + 'static>(
    be: &B,
    path: &str,
    max_batch: usize,
    max_len: Option<usize>,
    output: Output,
) -> Result<(Box<dyn LanguageModel<B>>, Option<Pooling>), String> {
    let ck = Checkpoint::load(Path::new(path), false)?;
    let cfg = ck.state.model.clone();
    let mut model = cfg.build(be, max_batch, max_len.unwrap_or(cfg.context_len()), &Passes::Inference, output)?;
    model.set_weights(be, &ck.weights);
    model.set_state(be, &ck.model_state).map_err(|e| format!("{}: {}", path, e))?;
    Ok((model, ck.state.embedding))
}

/// The pooling to use: `--pooling`, else the checkpoint's, else an error.
fn pooling(given: Option<Pooling>, saved: Option<Pooling>) -> Result<Pooling, String> {
    given.or(saved).ok_or_else(|| "the checkpoint is not an embedding model; give --pooling last|mean".into())
}

/// `--temperature`, `--top-k`, `--top-p` and `--seed`.
fn sampling(args: &Args) -> Result<Sampling, String> {
    let s = Sampling {
        temperature: args.num("temperature", 0.8f32)?,
        top_k: args.num("top-k", 50usize)?,
        top_p: args.num("top-p", 0.95f32)?,
        seed: args.num("seed", 0u64)?,
    };
    if !(s.temperature >= 0.0 && s.top_p > 0.0 && s.top_p <= 1.0) {
        return Err("--temperature must be at least 0 and --top-p in (0, 1]".into());
    }
    Ok(s)
}

fn parse_pooling(v: Option<&str>) -> Result<Option<Pooling>, String> {
    v.map(|p| match p {
        "last" => Ok(Pooling::Last),
        "mean" => Ok(Pooling::Mean),
        _ => Err(format!("--pooling: invalid value {:?} (last, mean)", p)),
    })
    .transpose()
}

struct TrainCmd(TrainConfig);

impl Command for TrainCmd {
    fn run<B: Backend + 'static>(&self, _device: i32) -> Result<(), String> {
        let mut t = Trainer::<B>::new(self.0.clone())?;
        t.run()
    }
}

struct EvalCmd {
    checkpoint: String,
    data: String,
    seq_len: Option<usize>,
    micro_batch: usize,
    sequences: usize,
    pooling: Option<Pooling>,
    groups: usize,
    temperature: f64,
}

impl Command for EvalCmd {
    fn run<B: Backend + 'static>(&self, device: i32) -> Result<(), String> {
        let be = B::open(device);
        let groups = std::fs::read_dir(&self.data)
            .map_err(|e| format!("{}: {}", self.data, e))?
            .filter_map(|e| e.ok())
            .any(|e| e.path().extension().is_some_and(|x| x == "mgrp"));
        if groups {
            return self.contrastive(&be);
        }
        let (mut model, _) = load_model(&be, &self.checkpoint, self.micro_batch, self.seq_len, Output::Tokens)?;
        let len = model.max_len();
        let mut loader = Loader::new(Dataset::open(&self.data, len, model.config().arch())?, None);
        let n = if self.sequences == 0 { loader.ds.windows() as usize } else { self.sequences };
        let report = Evaluator::run(&be, &mut *model, &mut loader, n)?;
        println!("{}", report.summary());
        println!("{}", report.to_json());
        Ok(())
    }
}

impl EvalCmd {
    /// Contrastive loss and retrieval accuracy over group shards, in
    /// batches of `groups` groups.
    fn contrastive<B: Backend + 'static>(&self, be: &B) -> Result<(), String> {
        let (mut model, saved) = load_model(be, &self.checkpoint, self.micro_batch, self.seq_len, Output::Embedding)?;
        let pooling = pooling(self.pooling, saved)?;
        let mut loader = GroupLoader::new(GroupDataset::open(&self.data, model.config().arch())?, None);
        let all = loader.ds.groups();
        let n = if self.sequences == 0 { all } else { (self.sequences as u64).min(all) };
        let max_tokens = Self::max_tokens(&*model)?;
        let (mut loss, mut correct, mut count, mut cut) = (0.0f64, 0.0f64, 0usize, 0usize);
        for (a, z) in eval_batches(n, self.groups) {
            let groups = (a..z).map(|i| loader.group(i)).collect::<Result<Vec<_>, _>>()?;
            let b = GroupBatch::new(groups, max_tokens)?;
            cut += b.truncated;
            if b.rows.len() < 2 {
                continue;
            }
            let emb = EmbedPlan::embed_all(be, &mut *model, &b.seqs, pooling);
            let r = InfoNce::compute(&emb, model.embedding_dim(), &b.rows, self.temperature, false);
            loss += r.loss * b.rows.len() as f64;
            correct += r.accuracy * b.rows.len() as f64;
            count += b.rows.len();
        }
        let (loss, acc) = (loss / count.max(1) as f64, correct / count.max(1) as f64);
        println!(
            "loss {:.4} accuracy {:.4} over {} groups (batches of {}, temperature {}, {:?} pooling{})",
            loss,
            acc,
            count,
            self.groups,
            self.temperature,
            pooling,
            if cut > 0 { format!(", {} sequences cut", cut) } else { String::new() }
        );
        println!("{}", serde_json::json!({ "loss": loss, "accuracy": acc, "groups": count, "truncated": cut }));
        Ok(())
    }
}

impl EvalCmd {
    /// The longest sequence a model can embed, or an error when none fits.
    fn max_tokens<B: Backend>(model: &dyn LanguageModel<B>) -> Result<usize, String> {
        match EmbedPlan::max_tokens(model, model.max_len()) {
            0 => Err(format!("--seq-len {} is too short to embed any sequence", model.max_len())),
            n => Ok(n),
        }
    }
}

struct EmbedCmd {
    checkpoint: String,
    input: String,
    out: Option<String>,
    pooling: Option<Pooling>,
    seq_len: Option<usize>,
    micro_batch: usize,
}

impl Command for EmbedCmd {
    /// One unit-length embedding (a JSON array) per input line.
    fn run<B: Backend + 'static>(&self, device: i32) -> Result<(), String> {
        let be = B::open(device);
        let (mut model, saved) = load_model(&be, &self.checkpoint, self.micro_batch, self.seq_len, Output::Embedding)?;
        let pooling = pooling(self.pooling, saved)?;
        let enc = model.config().arch().encoder(None)?;
        let text = std::fs::read_to_string(&self.input).map_err(|e| format!("{}: {}", self.input, e))?;
        let max_tokens = EvalCmd::max_tokens(&*model)?;
        let mut seqs = Vec::new();
        let mut cut = 0usize;
        for (n, line) in text.lines().enumerate() {
            // Output line i belongs to input line i, so no line may be skipped.
            if line.trim().is_empty() {
                return Err(format!("{}:{}: empty line", self.input, n + 1));
            }
            let v: serde_json::Value =
                serde_json::from_str(line).map_err(|e| format!("{}:{}: {}", self.input, n + 1, e))?;
            let mut s = encode_item(&v, &*enc).map_err(|e| format!("{}:{}: {}", self.input, n + 1, e))?;
            if s.len() > max_tokens {
                s.truncate(max_tokens);
                cut += 1;
            }
            seqs.push(s);
        }
        let d = model.embedding_dim();
        let emb = EmbedPlan::embed_all(&be, &mut *model, &seqs, pooling);
        let mut out: Box<dyn Write> = match &self.out {
            Some(p) => {
                Box::new(std::io::BufWriter::new(std::fs::File::create(p).map_err(|e| format!("{}: {}", p, e))?))
            }
            None => Box::new(std::io::stdout().lock()),
        };
        for row in emb.chunks(d) {
            let norm = row.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(1e-12);
            let unit: Vec<f32> = row.iter().map(|&x| (x as f64 / norm) as f32).collect();
            writeln!(out, "{}", serde_json::to_string(&unit).unwrap()).map_err(|e| e.to_string())?;
        }
        out.flush().map_err(|e| e.to_string())?;
        if cut > 0 {
            eprintln!("{} inputs were cut to {} tokens", cut, max_tokens);
        }
        Ok(())
    }
}

struct GenerateCmd {
    checkpoint: String,
    prompt: Option<String>,
    chat: Option<String>,
    /// A conversation record file (`{"turns": [...]}`), answered as JSON.
    conversation: Option<String>,
    max_new: usize,
    sampling: Sampling,
}

impl Command for GenerateCmd {
    fn run<B: Backend + 'static>(&self, device: i32) -> Result<(), String> {
        let be = &B::open(device);
        let (mut model, _) = load_model(be, &self.checkpoint, 1, None, Output::Tokens)?;
        let arch = model.config().arch();
        let enc = arch.encoder(None)?;
        if let Some(path) = &self.conversation {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
            let record: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {}", path, e))?;
            let mut chat = Chat::from_record(&record)?;
            let reply = chat.reply(be, &mut *model, &*enc, self.max_new, &self.sampling, |_| {})?;
            let calls: Vec<serde_json::Value> = reply
                .tool_calls()
                .iter()
                .map(|c| serde_json::json!({"name": c.name, "arguments": c.arguments}))
                .collect();
            let finished = reply.end != ReplyEnd::Unfinished;
            println!("{}", serde_json::json!({"turn": reply.turn(), "tool_calls": calls, "finished": finished}));
            return Ok(());
        }
        let (mut tokens, stop) = match (&self.prompt, &self.chat) {
            (Some(p), None) => (enc.text_prompt(p.as_bytes()), vec![]),
            (None, Some(c)) => (enc.chat_prompt(c), enc.chat_stop()),
            _ => return Err("give exactly one of --prompt, --chat or --conversation".into()),
        };
        let vocab = arch.vocab();
        let mut out = std::io::stdout().lock();
        Generator::run(be, &mut *model, &mut tokens, &[], self.max_new, &stop, &self.sampling, |t| {
            let _ = match enc.text_byte(t) {
                Some(b) => out.write_all(&[b]),
                None => write!(out, "{}", vocab.display(t)),
            };
            let _ = out.flush();
        })?;
        println!();
        Ok(())
    }
}

/// An interactive conversation on the terminal.
struct ChatCmd {
    checkpoint: String,
    system: Option<String>,
    max_new: usize,
    sampling: Sampling,
}

impl Command for ChatCmd {
    fn run<B: Backend + 'static>(&self, device: i32) -> Result<(), String> {
        let be = &B::open(device);
        let (mut model, _) = load_model(be, &self.checkpoint, 1, None, Output::Tokens)?;
        let arch = model.config().arch();
        let (enc, vocab) = (arch.encoder(None)?, arch.vocab());
        let start = || {
            let mut c = Chat::new();
            if let Some(s) = &self.system {
                c.say("system", s);
            }
            c
        };
        let mut chat = start();
        println!("/reset starts over, /save FILE writes the conversation, /quit ends");
        let stdin = std::io::stdin();
        loop {
            print!("> ");
            let _ = std::io::stdout().flush();
            let mut line = String::new();
            if stdin.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                return Ok(());
            }
            let line = line.trim_end_matches(['\n', '\r']);
            match line.split_once(' ').map_or((line, ""), |(a, b)| (a, b)) {
                ("/quit", _) => return Ok(()),
                ("/reset", _) => {
                    chat = start();
                    continue;
                }
                ("/save", file) => {
                    if file.is_empty() {
                        println!("[usage: /save FILE]");
                    } else if let Err(e) = std::fs::write(file, chat.record().to_string()) {
                        println!("[{}: {}]", file, e);
                    }
                    continue;
                }
                _ => {}
            }
            chat.say("other", line);
            // Thoughts are shown dimmed; text bytes are written as they come.
            let mut out = std::io::stdout().lock();
            let mut thinking = false;
            let reply = chat.reply(be, &mut *model, &*enc, self.max_new, &self.sampling, |t| {
                match enc.text_byte(t) {
                    Some(b) => {
                        let _ = out.write_all(&[b]);
                    }
                    None => {
                        let name = vocab.display(t);
                        if name == "<ThoughtStart>" && !thinking {
                            thinking = true;
                            let _ = write!(out, "\x1b[2m");
                        } else if name == "<ThoughtEnd>" && thinking {
                            thinking = false;
                            let _ = write!(out, "\x1b[0m\n");
                        } else if name == "<ContentEnd>" {
                            let _ = writeln!(out);
                        }
                    }
                }
                let _ = out.flush();
            });
            let _ = write!(out, "\x1b[0m");
            drop(out);
            match reply {
                Ok(r) if r.end == ReplyEnd::Unfinished => {
                    // The unfinished reply is not kept; the message stays.
                    println!("\n[the reply did not end within --max-tokens or the context; /reset if the context is full]");
                    let _ = r;
                }
                Ok(r) => {
                    for c in r.tool_calls() {
                        println!("[tool call {} {}]", c.name, c.arguments);
                    }
                }
                Err(e) => {
                    println!("[{}]", e);
                    chat.turns.pop();
                }
            }
        }
    }
}

/// Accuracy on a task file.
struct TasksCmd {
    checkpoint: String,
    tasks: String,
    out: Option<String>,
    max_new: usize,
    limit: usize,
}

impl Command for TasksCmd {
    fn run<B: Backend + 'static>(&self, device: i32) -> Result<(), String> {
        let be = &B::open(device);
        let (mut model, _) = load_model(be, &self.checkpoint, 1, None, Output::Tokens)?;
        let enc = model.config().arch().encoder(None)?;
        let text = std::fs::read_to_string(&self.tasks).map_err(|e| format!("{}: {}", self.tasks, e))?;
        let mut out = match &self.out {
            Some(p) => Some(std::fs::File::create(p).map_err(|e| format!("{}: {}", p, e))?),
            None => None,
        };
        // (correct, total) per suite, in order of first appearance.
        let mut suites: Vec<(String, usize, usize)> = Vec::new();
        for (n, line) in text.lines().filter(|l| !l.trim().is_empty()).take(self.limit).enumerate() {
            let task: Task = serde_json::from_str(line).map_err(|e| format!("{} task {}: {}", self.tasks, n + 1, e))?;
            // A task that cannot be run (for example longer than the
            // context) counts as wrong and is reported.
            let r = TaskEval::run(be, &mut *model, &*enc, &task, self.max_new).unwrap_or_else(|e| {
                eprintln!("{} task {}: {}", self.tasks, n + 1, e);
                TaskResult { suite: task.suite.clone(), correct: false, output: serde_json::json!({"error": e}) }
            });
            match suites.iter_mut().find(|s| s.0 == r.suite) {
                Some(s) => {
                    s.1 += r.correct as usize;
                    s.2 += 1;
                }
                None => suites.push((r.suite.clone(), r.correct as usize, 1)),
            }
            if let Some(f) = &mut out {
                let v = serde_json::json!({"task": n + 1, "suite": r.suite, "correct": r.correct, "output": r.output});
                writeln!(f, "{}", v).map_err(|e| e.to_string())?;
            }
        }
        for (name, c, t) in &suites {
            let name = if name.is_empty() { "(tasks)" } else { name };
            println!("{}: {}/{} = {:.1}%", name, c, t, 100.0 * *c as f64 / (*t).max(1) as f64);
        }
        Ok(())
    }
}

struct BenchCmd {
    model: ModelConfig,
    micro_batch: usize,
    seq_len: usize,
}

impl Command for BenchCmd {
    fn run<B: Backend + 'static>(&self, device: i32) -> Result<(), String> {
        let be = &B::open(device);
        println!(
            "backend {}; shapes of model {} at {} x {} tokens",
            be.name(),
            self.model.name(),
            self.micro_batch,
            self.seq_len
        );
        let shapes = self.model.bench_shapes(self.micro_batch, self.seq_len);
        Bench::gemm_report(be, &shapes.gemm, 20);
        for (heads, s, hd) in shapes.attention {
            let (fwd, bwd) = Bench::attention(be, heads, s, hd, 10);
            // Causal: half of the square score and value products.
            let flops = 2.0 * 2.0 * (s * s / 2 * hd * heads) as f64;
            println!(
                "attention {}x{}x{}: forward {:.2} ms ({:.1} TF), backward {:.2} ms ({:.1} TF at 2.5x forward FLOPs)",
                heads,
                s,
                hd,
                fwd * 1e3,
                flops / fwd / 1e12,
                bwd * 1e3,
                2.5 * flops / bwd / 1e12
            );
        }
        Ok(())
    }
}

fn info(args: &Args) -> Result<(), String> {
    args.only(&["arch", "model", "config"])?;
    let (cfg, train) = match (args.get("arch"), args.get("model"), args.get("config")) {
        (Some(a), None, None) => {
            let arch =
                Arch::parse(a).ok_or_else(|| format!("unknown architecture {:?} (known: {})", a, Arch::names()))?;
            println!("architecture {}: {} tokens", arch.name(), arch.vocab().size());
            print!("{}", arch.vocab());
            println!("presets: {}", arch.presets().join(", "));
            return Ok(());
        }
        (None, Some(m), None) => (ModelSpec::Preset(m.to_string()).resolve()?, None),
        (None, None, Some(c)) => {
            let t = TrainConfig::load(c)?;
            (t.model_config()?, Some(t))
        }
        _ => return Err("give exactly one of --arch, --model or --config".into()),
    };
    let (total, active) = cfg.parameter_counts();
    let len = train.as_ref().map_or(cfg.context_len(), |t| t.seq_len);
    let passes = train.as_ref().map_or(Passes::train(), |t| t.passes());
    let per_token = cfg.train_flops_per_token(len, &passes);
    println!(
        "model {} ({}, {} tokens of vocabulary, context {} tokens)",
        cfg.name(),
        cfg.arch().name(),
        cfg.arch().vocab().size(),
        cfg.context_len()
    );
    println!("  parameters: {:.1}M total, {:.1}M active per token", total as f64 / 1e6, active as f64 / 1e6);
    println!("  training FLOPs per token: {:.3e} (forward, backward and any recomputation)", per_token);
    println!(
        "  memory per device for weights and gradients: {:.2} GB; for the optimizer: {:.2} GB (on the host, \
         or on the first device with optimizer.placement = \"device\")",
        total as f64 * 6.0 / 1e9,
        total as f64 * 12.0 / 1e9
    );
    for tf in [20.0, 25.0, 30.0] {
        let tps = tf * 1e12 / per_token;
        println!("  at {:.0} TFLOPS: {:.0} tokens/s, {:.1}B tokens in 14 days", tf, tps, tps * 14.0 * 86400.0 / 1e9);
    }
    if let Some(t) = train {
        match &t.contrastive {
            None => {
                let tokens = t.steps as f64 * (t.micro_batch * t.accum() * t.seq_len) as f64;
                println!("  this run: {} steps, {:.2}B tokens on {} device(s)", t.steps, tokens / 1e9, t.devices.len());
            }
            Some(c) => println!(
                "  this run: {} steps of {} groups ({:.2}M groups), contrastive, on {} device(s)",
                t.steps,
                c.groups,
                (t.steps as f64 * c.groups as f64) / 1e6,
                t.devices.len()
            ),
        }
    }
    Ok(())
}

fn prepare(args: &Args) -> Result<(), String> {
    args.only(&["arch", "format", "out", "shard-tokens", "loss-roles"])?;
    let arch_name = args.get("arch").unwrap_or(Arch::ALL[0].name());
    let arch = Arch::parse(arch_name)
        .ok_or_else(|| format!("unknown architecture {:?} (known: {})", arch_name, Arch::names()))?;
    let format = match args.need("format")? {
        "raw" => InputFormat::Raw,
        "jsonl" => InputFormat::Jsonl,
        "groups" => InputFormat::Groups,
        f => return Err(format!("unknown --format {:?} (raw, jsonl, groups)", f)),
    };
    let enc = arch.encoder(args.get("loss-roles"))?;
    if args.positional.is_empty() {
        return Err("no inputs".into());
    }
    if format == InputFormat::Groups {
        if args.get("loss-roles").is_some() {
            return Err("--loss-roles does not apply to groups".into());
        }
        let mut p = GroupPreparer::new(arch, Path::new(args.need("out")?), args.num("shard-tokens", 256u64 << 20)?)?;
        p.run(&args.positional, &*enc)?;
        let p = p.finish()?;
        println!("wrote {} groups, {} tokens, {} shards ({})", p.records, p.tokens, p.written.len(), arch.name());
        return Ok(());
    }
    let mut p = Preparer::new(arch, Path::new(args.need("out")?), args.num("shard-tokens", 256u64 << 20)?)?;
    p.run(&args.positional, format, &*enc)?;
    let p = p.finish()?;
    println!("wrote {} records, {} tokens, {} shards ({})", p.records, p.tokens, p.written.len(), arch.name());
    Ok(())
}

/// `michi grow`: grow a trained model into a larger configuration.
fn grow(args: &Args) -> Result<(), String> {
    args.only(&["from", "model", "out", "seed"])?;
    let from = Path::new(args.need("from")?);
    let to = ModelSpec::Preset(args.need("model")?.to_string()).resolve()?;
    let out = Path::new(args.need("out")?);
    if Checkpoint::latest(out).is_some() {
        return Err(format!("{} already holds a checkpoint; use an empty directory", out.display()));
    }
    // The master weights (F32) when the checkpoint has them, else the BF16
    // weights of the model file.
    let src = Checkpoint::resolve(from)?;
    let mut ck = Checkpoint::load(&src, false)?;
    let total = ck.weights.len();
    if let Some(master) = Checkpoint::master_weights(&src, total)? {
        ck.weights = master;
    }
    if ck.state.embedding.is_some() {
        return Err(format!("{}: an embedding model cannot be grown", src.display()));
    }
    let seed = args.num("seed", 0x4752_4f57u64)?;
    let (weights, state) = ck.state.model.grow(&to, &ck.weights, &ck.model_state, seed)?;
    let layout = to.layout();
    let data = DataIdentity { objective: "language".into(), seq_len: 0, seed: 0, shards: Vec::new() };
    let ts = TrainState { model: to.clone(), step: 0, position: 0, tokens: 0, data, embedding: None };
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {}", out.display(), e))?;
    let path = Checkpoint::save_model(out, &layout, &ts, &weights, &state)?;
    let ((t0, a0), (t1, a1)) = (ck.state.model.parameter_counts(), to.parameter_counts());
    println!(
        "grew {} ({:.1}M total, {:.1}M active) into {} ({:.1}M total, {:.1}M active): {}",
        ck.state.model.name(),
        t0 as f64 / 1e6,
        a0 as f64 / 1e6,
        to.name(),
        t1 as f64 / 1e6,
        a1 as f64 / 1e6,
        path.display()
    );
    Ok(())
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = raw.first().cloned() else {
        eprint!("{}", USAGE);
        std::process::exit(2);
    };
    let result = Args::parse(&raw[1..]).and_then(|args| {
        let seq_len = || -> Result<Option<usize>, String> {
            args.get("seq-len").map(|v| v.parse().map_err(|_| "--seq-len: invalid value".to_string())).transpose()
        };
        match cmd.as_str() {
            "info" => info(&args),
            "prepare" => prepare(&args),
            "grow" => grow(&args),
            "train" => {
                args.only(&["backend"])?;
                let path = args.positional.first().ok_or("train needs a configuration file")?;
                let cfg = TrainConfig::load(path)?;
                dispatch(&TrainCmd(cfg), backend_name(&args)?, 0)
            }
            "eval" => {
                args.only(&[
                    "checkpoint",
                    "data",
                    "seq-len",
                    "micro-batch",
                    "sequences",
                    "pooling",
                    "groups",
                    "temperature",
                    "device",
                    "backend",
                ])?;
                let c = EvalCmd {
                    checkpoint: args.need("checkpoint")?.to_string(),
                    data: args.need("data")?.to_string(),
                    seq_len: seq_len()?,
                    micro_batch: args.num("micro-batch", 1usize)?,
                    sequences: args.num("sequences", 0usize)?,
                    pooling: parse_pooling(args.get("pooling"))?,
                    groups: args.num("groups", 64usize)?,
                    temperature: args.num("temperature", 0.05f64)?,
                };
                if c.micro_batch == 0 || !(c.temperature > 0.0) {
                    return Err("--micro-batch and --temperature must be positive".into());
                }
                dispatch(&c, backend_name(&args)?, args.num("device", 0)?)
            }
            "embed" => {
                args.only(&["checkpoint", "input", "out", "pooling", "seq-len", "micro-batch", "device", "backend"])?;
                let c = EmbedCmd {
                    checkpoint: args.need("checkpoint")?.to_string(),
                    input: args.need("input")?.to_string(),
                    out: args.get("out").map(str::to_string),
                    pooling: parse_pooling(args.get("pooling"))?,
                    seq_len: seq_len()?,
                    micro_batch: args.num("micro-batch", 8usize)?,
                };
                if c.micro_batch == 0 {
                    return Err("--micro-batch must be positive".into());
                }
                dispatch(&c, backend_name(&args)?, args.num("device", 0)?)
            }
            "generate" => {
                args.only(&[
                    "checkpoint",
                    "prompt",
                    "chat",
                    "conversation",
                    "max-tokens",
                    "temperature",
                    "top-k",
                    "top-p",
                    "seed",
                    "device",
                    "backend",
                ])?;
                let c = GenerateCmd {
                    checkpoint: args.need("checkpoint")?.to_string(),
                    prompt: args.get("prompt").map(str::to_string),
                    chat: args.get("chat").map(str::to_string),
                    conversation: args.get("conversation").map(str::to_string),
                    max_new: args.num("max-tokens", 256usize)?,
                    sampling: sampling(&args)?,
                };
                dispatch(&c, backend_name(&args)?, args.num("device", 0)?)
            }
            "chat" => {
                args.only(&[
                    "checkpoint",
                    "system",
                    "max-tokens",
                    "temperature",
                    "top-k",
                    "top-p",
                    "seed",
                    "device",
                    "backend",
                ])?;
                let c = ChatCmd {
                    checkpoint: args.need("checkpoint")?.to_string(),
                    system: args.get("system").map(str::to_string),
                    max_new: args.num("max-tokens", 4096usize)?,
                    sampling: sampling(&args)?,
                };
                dispatch(&c, backend_name(&args)?, args.num("device", 0)?)
            }
            "tasks" => {
                args.only(&["checkpoint", "tasks", "out", "max-tokens", "limit", "device", "backend"])?;
                let c = TasksCmd {
                    checkpoint: args.need("checkpoint")?.to_string(),
                    tasks: args.need("tasks")?.to_string(),
                    out: args.get("out").map(str::to_string),
                    max_new: args.num("max-tokens", 2048usize)?,
                    limit: args.num("limit", usize::MAX)?,
                };
                dispatch(&c, backend_name(&args)?, args.num("device", 0)?)
            }
            "bench" => {
                args.only(&["model", "micro-batch", "seq-len", "device", "backend"])?;
                let model =
                    ModelSpec::Preset(args.get("model").unwrap_or("march1/michi-1-base").to_string()).resolve()?;
                let seq_len = args.num("seq-len", model.context_len())?;
                model.check_seq_len(seq_len)?;
                let c = BenchCmd { model, micro_batch: args.num("micro-batch", 2usize)?, seq_len };
                dispatch(&c, backend_name(&args)?, args.num("device", 0)?)
            }
            "help" | "--help" => {
                print!("{}", USAGE);
                Ok(())
            }
            other => Err(format!("unknown command {:?}\n\n{}", other, USAGE)),
        }
    });
    if let Err(e) = result {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}
