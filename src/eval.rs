//! Validation: loss over held-out windows, overall and by the token class of
//! the predicted token.

use crate::arch::LanguageModel;
use crate::arch::vocab::Vocab;
use crate::backend::Backend;
use crate::train::Loader;

/// Summed loss (nats) and token count per token class.
#[derive(Clone, Debug)]
pub struct EvalReport {
    /// Class names, in vocabulary order.
    pub classes: Vec<&'static str>,
    pub loss: Vec<f64>,
    pub tokens: Vec<u64>,
    pub sequences: usize,
}

impl EvalReport {
    pub fn new(vocab: &Vocab) -> EvalReport {
        let n = vocab.classes().len();
        EvalReport {
            classes: vocab.classes().iter().map(|c| c.name).collect(),
            loss: vec![0.0; n],
            tokens: vec![0; n],
            sequences: 0,
        }
    }

    pub fn add(&mut self, class: usize, loss: f32) {
        self.loss[class] += loss as f64;
        self.tokens[class] += 1;
    }

    /// Mean loss in bits per token over all trained tokens.
    pub fn bits_per_token(&self) -> f64 {
        let n: u64 = self.tokens.iter().sum();
        self.loss.iter().sum::<f64>() / n.max(1) as f64 / std::f64::consts::LN_2
    }

    pub fn bits_per_token_of(&self, class: usize) -> Option<f64> {
        (self.tokens[class] > 0).then(|| self.loss[class] / self.tokens[class] as f64 / std::f64::consts::LN_2)
    }

    pub fn summary(&self) -> String {
        let mut s = format!(
            "{:.4} bits/token over {} tokens ({} sequences)",
            self.bits_per_token(),
            self.tokens.iter().sum::<u64>(),
            self.sequences
        );
        for (i, name) in self.classes.iter().enumerate() {
            if let Some(b) = self.bits_per_token_of(i) {
                s += &format!("; {} {:.4}", name, b);
            }
        }
        s
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mut by_class = serde_json::Map::new();
        for (i, name) in self.classes.iter().enumerate() {
            by_class.insert(
                name.to_string(),
                serde_json::json!({ "tokens": self.tokens[i], "bits_per_token": self.bits_per_token_of(i) }),
            );
        }
        serde_json::json!({
            "bits_per_token": self.bits_per_token(),
            "tokens": self.tokens.iter().sum::<u64>(),
            "sequences": self.sequences,
            "by_class": by_class,
        })
    }
}

pub struct Evaluator;

impl Evaluator {
    /// Evaluate the first `sequences` windows of `data` (storage order).
    /// Only tokens marked for training count.
    pub fn run<B: Backend>(
        be: &B,
        model: &mut dyn LanguageModel<B>,
        data: &mut Loader,
        sequences: usize,
    ) -> Result<EvalReport, String> {
        let vocab = model.config().arch().vocab();
        let mut report = EvalReport::new(vocab);
        let sequences = sequences.min(data.ds.windows() as usize);
        let mut done = 0usize;
        while done < sequences {
            let b = (sequences - done).min(model.max_batch());
            let batch = data.batch(done as u64, b)?;
            model.forward(be, &batch, false);
            let losses = model.losses(be);
            for ((&t, &w), &l) in batch.tokens.iter().zip(&batch.weights).zip(&losses) {
                if w > 0.0 {
                    let token = vocab.token(t).ok_or("token outside the vocabulary")?;
                    report.add(vocab.class_of(token), l);
                }
            }
            done += b;
        }
        report.sequences = done;
        Ok(report)
    }
}

/// How a generated answer is compared with the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Match {
    /// The last content block, trimmed, equals the answer.
    Exact,
    /// The last content block contains the answer.
    Contains,
    /// The last number in the last content block equals the answer's number
    /// (commas ignored; `1/2` and `0.5` differ).
    Number,
    /// The reply calls the tool of the answer (`{"name", "arguments"}`)
    /// with equal arguments.
    Tool,
}

/// One task of a task file (JSONL, one per line). The prompt is a
/// conversation record (`turns`) that the model answers with its next turn.
/// Either `choices` (scored by the log-likelihood of each choice as the
/// content of the reply; `answer` is the index of the correct one) or a
/// generated reply checked with `match` against `answer`.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    /// Name of the benchmark the task belongs to (results are grouped by it).
    #[serde(default)]
    pub suite: String,
    pub turns: Vec<serde_json::Value>,
    #[serde(default)]
    pub choices: Option<Vec<String>>,
    pub answer: serde_json::Value,
    #[serde(default = "Task::default_match", rename = "match")]
    pub matching: Match,
}

impl Task {
    fn default_match() -> Match {
        Match::Exact
    }
}

/// The outcome of one task.
#[derive(Clone, Debug)]
pub struct TaskResult {
    pub suite: String,
    pub correct: bool,
    /// The generated reply (turn record) or the chosen index.
    pub output: serde_json::Value,
}

/// Accuracy on tasks: the measure of what a model can do, beside the loss.
pub struct TaskEval;

impl TaskEval {
    /// The last number written in `s`, if any (commas between digits are
    /// ignored).
    pub fn last_number(s: &str) -> Option<f64> {
        let cleaned: String = s.chars().filter(|&c| c != ',').collect();
        let mut best = None;
        let b = cleaned.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let start = i;
            if b[i] == b'-' && i + 1 < b.len() && b[i + 1].is_ascii_digit() {
                i += 1;
            }
            if i < b.len() && b[i].is_ascii_digit() {
                while i < b.len() && (b[i].is_ascii_digit() || (b[i] == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit())) {
                    i += 1;
                }
                best = cleaned[start..i].parse::<f64>().ok().or(best);
            } else {
                i = start + 1;
            }
        }
        best
    }

    /// Whether a reply answers the task.
    pub fn check(task: &Task, reply: &crate::chat::Reply) -> bool {
        let last = reply.contents.iter().rev().find(|c| crate::chat::ToolCall::parse(c).is_none());
        let text = last.map(|c| String::from_utf8_lossy(c).trim().to_string()).unwrap_or_default();
        let answer = match &task.answer {
            serde_json::Value::String(s) => s.trim().to_string(),
            v => v.to_string(),
        };
        match task.matching {
            Match::Exact => text == answer,
            Match::Contains => !answer.is_empty() && text.contains(&answer),
            Match::Number => match (Self::last_number(&text), Self::last_number(&answer)) {
                (Some(a), Some(b)) => (a - b).abs() <= 1e-9 * b.abs().max(1.0),
                _ => false,
            },
            Match::Tool => reply.tool_calls().iter().any(|c| {
                Some(c.name.as_str()) == task.answer.get("name").and_then(|n| n.as_str())
                    && task.answer.get("arguments").is_none_or(|a| *a == c.arguments)
            }),
        }
    }

    /// Run one task: greedy generation of at most `max_new` tokens, or the
    /// most likely choice.
    pub fn run<B: Backend>(
        be: &B,
        model: &mut dyn LanguageModel<B>,
        enc: &dyn crate::arch::Encoder,
        task: &Task,
        max_new: usize,
    ) -> Result<TaskResult, String> {
        let record = serde_json::json!({ "turns": task.turns });
        match &task.choices {
            Some(choices) => {
                let want = task.answer.as_u64().ok_or("a choice task needs the index of the answer")? as usize;
                if want >= choices.len() {
                    return Err(format!("answer {} of {} choices", want, choices.len()));
                }
                let mut scores = Vec::with_capacity(choices.len());
                for c in choices {
                    scores.push(Self::choice_logprob(be, model, enc, &record, c)?);
                }
                let best = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a))).unwrap();
                Ok(TaskResult {
                    suite: task.suite.clone(),
                    correct: best == want,
                    output: serde_json::json!({ "choice": best, "logprobs": scores }),
                })
            }
            None => {
                let mut chat = crate::chat::Chat::from_record(&record)?;
                let s = crate::generate::Sampling::default();
                let reply = chat.reply(be, model, enc, max_new, &s, |_| {})?;
                Ok(TaskResult { suite: task.suite.clone(), correct: Self::check(task, &reply), output: reply.turn() })
            }
        }
    }

    /// Log-likelihood (nats) of `choice` as the only content block of the
    /// model's reply to `record`, summed over its bytes.
    fn choice_logprob<B: Backend>(
        be: &B,
        model: &mut dyn LanguageModel<B>,
        enc: &dyn crate::arch::Encoder,
        record: &serde_json::Value,
        choice: &str,
    ) -> Result<f64, String> {
        let mut prompt = crate::data::media::Encoded::default();
        enc.reply_prompt(&record.to_string(), &mut prompt)?;
        let start = prompt.entries.len();
        let mut full = crate::data::media::Encoded::default();
        let mut with = record.clone();
        with["turns"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"role": "self", "contents": [{"type": "data", "text": choice}]}));
        enc.record(&with.to_string(), &mut full)?;
        // The reply's tokens after the turn opening: the content block of the
        // choice. The choice's bytes and the end of the block are scored, so
        // that a choice is not preferred for being a prefix of another.
        let ids: Vec<u16> = full.entries.iter().map(|e| e.id()).collect();
        let (from, to) = (start + 1, start + 2 + choice.len());
        let unit = model.config().seq_multiple();
        let len = ids.len().div_ceil(unit) * unit;
        if len > model.max_len() {
            return Err(format!("a choice needs {} tokens; the model context is {}", len, model.max_len()));
        }
        let mut tokens = ids;
        tokens.resize(len, 0);
        let mut weights = vec![0.0f32; len];
        weights[from..to].fill(1.0);
        let batch = crate::arch::Batch { b: 1, len, tokens, weights, media: full.media };
        model.forward(be, &batch, false);
        let losses = model.losses(be);
        Ok(-losses[from..to].iter().map(|&l| l as f64).sum::<f64>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{Reply, ReplyEnd};

    fn reply(text: &str) -> Reply {
        Reply { thoughts: vec![b"work".to_vec()], contents: vec![text.as_bytes().to_vec()], end: ReplyEnd::Normal }
    }

    fn task(answer: serde_json::Value, m: Match) -> Task {
        Task { suite: "t".into(), turns: vec![], choices: None, answer, matching: m }
    }

    #[test]
    fn answers_are_compared_as_asked() {
        assert_eq!(TaskEval::last_number("so 3 apples cost $1,234.50."), Some(1234.5));
        assert_eq!(TaskEval::last_number("x = -7"), Some(-7.0));
        assert_eq!(TaskEval::last_number("none"), None);
        assert!(TaskEval::check(&task(serde_json::json!("72"), Match::Number), &reply("The answer is 72.")));
        assert!(!TaskEval::check(&task(serde_json::json!("72"), Match::Number), &reply("72 or 73")));
        assert!(TaskEval::check(&task(serde_json::json!(" B "), Match::Exact), &reply("B")));
        assert!(TaskEval::check(&task(serde_json::json!("def f"), Match::Contains), &reply("```\ndef f():\n```")));
        let call = crate::chat::ToolCall { name: "add".into(), arguments: serde_json::json!({"a": 1}) };
        let r = Reply { thoughts: vec![], contents: vec![call.block().into_bytes()], end: ReplyEnd::Normal };
        assert!(TaskEval::check(&task(serde_json::json!({"name": "add", "arguments": {"a": 1}}), Match::Tool), &r));
        assert!(!TaskEval::check(&task(serde_json::json!({"name": "add", "arguments": {"a": 2}}), Match::Tool), &r));
    }
}
