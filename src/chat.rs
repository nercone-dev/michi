//! Conversations with a model: prompting it to reply, reading the reply,
//! and the tool-calling convention of Michi models.
//!
//! A conversation is the record format of the encoders (`{"turns": [...]}`,
//! `docs/training.md`): turns of the roles `system`, `self` (the model) and
//! `other`, each with optional thoughts and content blocks of data, images
//! or audio. [`Chat`] holds one, asks the model for the next `self` turn
//! and appends it.
//!
//! Tools (the convention every tool-calling source is converted to, so that
//! training data and inference agree):
//!
//! - The tools are offered in a `system` turn, in a data block holding the
//!   JSON object `{"tools": [...]}` (one entry per tool, JSON Schema for its
//!   parameters: `{"name", "description", "parameters"}`).
//! - The model calls a tool with a data block of its own turn holding
//!   exactly the JSON object `{"tool_call": {"name": ..., "arguments":
//!   {...}}}`; a turn may hold several such blocks, and other blocks too.
//! - Each result comes back in an `other` turn, as a data block holding
//!   `{"tool_result": {"name": ..., "content": ...}}`, in the order of the
//!   calls.

use serde_json::{Value, json};

use crate::arch::vocab::Token;
use crate::arch::{Encoder, LanguageModel};
use crate::backend::Backend;
use crate::data::media::Encoded;
use crate::generate::{Generator, Sampling, Stop};

/// How a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyEnd {
    /// The model ended its turn.
    Normal,
    /// The model ended its turn as interrupted.
    Interrupt,
    /// Generation stopped before the end of the turn (length or context).
    Unfinished,
}

/// A reply read back from generated tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    /// Thought blocks (chain of thought), as bytes.
    pub thoughts: Vec<Vec<u8>>,
    /// Content blocks, as bytes.
    pub contents: Vec<Vec<u8>>,
    pub end: ReplyEnd,
}

/// A tool call made by the model (see the module documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

impl ToolCall {
    /// The call written in a content block, if the block is one.
    pub fn parse(block: &[u8]) -> Option<ToolCall> {
        let v: Value = serde_json::from_slice(block).ok()?;
        let call = v.as_object().filter(|o| o.len() == 1)?.get("tool_call")?;
        let name = call.get("name")?.as_str()?.to_string();
        let arguments = call.get("arguments").cloned().unwrap_or(json!({}));
        Some(ToolCall { name, arguments })
    }

    /// The content block that calls this tool.
    pub fn block(&self) -> String {
        json!({"tool_call": {"name": self.name, "arguments": self.arguments}}).to_string()
    }

    /// The content block that returns `content` as the result of tool `name`.
    pub fn result_block(name: &str, content: &Value) -> String {
        json!({"tool_result": {"name": name, "content": content}}).to_string()
    }

    /// The content block that offers `tools` (JSON objects with `name`,
    /// `description` and `parameters`).
    pub fn tools_block(tools: &[Value]) -> String {
        json!({ "tools": tools }).to_string()
    }
}

impl Reply {
    /// The tool calls among the content blocks, in order.
    pub fn tool_calls(&self) -> Vec<ToolCall> {
        self.contents.iter().filter_map(|c| ToolCall::parse(c)).collect()
    }

    /// The reply as a turn of the record format (data blocks; bytes that are
    /// not UTF-8 go into `base64`).
    pub fn turn(&self) -> Value {
        let block = |b: &[u8]| match std::str::from_utf8(b) {
            Ok(t) => json!({"type": "data", "text": t}),
            Err(_) => json!({"type": "data", "base64": crate::util::Base64::encode(b)}),
        };
        let mut t = json!({
            "role": "self",
            "thoughts": self.thoughts.iter().map(|b| block(b)).collect::<Vec<_>>(),
            "contents": self.contents.iter().map(|b| block(b)).collect::<Vec<_>>(),
        });
        if self.end == ReplyEnd::Interrupt {
            t["end"] = json!("interrupt");
        }
        t
    }
}

/// A conversation with a model.
pub struct Chat {
    /// The turns so far, in the record format.
    pub turns: Vec<Value>,
}

impl Chat {
    pub fn new() -> Chat {
        Chat { turns: Vec::new() }
    }

    /// A conversation from a record (`{"turns": [...]}`).
    pub fn from_record(record: &Value) -> Result<Chat, String> {
        let turns = record.get("turns").and_then(|t| t.as_array()).ok_or("a conversation needs \"turns\"")?;
        Ok(Chat { turns: turns.clone() })
    }

    pub fn record(&self) -> Value {
        json!({ "turns": self.turns })
    }

    /// Append a turn of `role` with one data block of `text`.
    pub fn say(&mut self, role: &str, text: &str) {
        self.turns.push(json!({"role": role, "contents": [{"type": "data", "text": text}]}));
    }

    /// Append a turn (record format).
    pub fn push(&mut self, turn: Value) {
        self.turns.push(turn);
    }

    /// Generate the next `self` turn with at most `max_new` tokens, calling
    /// `emit` for every token. A finished reply is appended to the
    /// conversation; an unfinished one ([`ReplyEnd::Unfinished`]) is not,
    /// since its turn has no end. The random seed is `s.seed` plus the
    /// number of turns, so that each turn draws differently.
    pub fn reply<B: Backend>(
        &mut self,
        be: &B,
        model: &mut dyn LanguageModel<B>,
        enc: &dyn Encoder,
        max_new: usize,
        s: &Sampling,
        emit: impl FnMut(Token),
    ) -> Result<Reply, String> {
        let mut prompt = Encoded::default();
        enc.reply_prompt(&self.record().to_string(), &mut prompt)?;
        let vocab = model.config().arch().vocab();
        let mut tokens: Vec<Token> =
            prompt.entries.iter().map(|e| vocab.token(e.id()).ok_or("token outside the vocabulary")).collect::<Result<_, _>>()?;
        let start = tokens.len();
        let s = Sampling { seed: s.seed.wrapping_add(self.turns.len() as u64), ..s.clone() };
        let stop = Generator::run(be, model, &mut tokens, &prompt.media, max_new, &enc.chat_stop(), &s, emit)?;
        let mut reply = enc.parse_reply(&tokens[start..]);
        if !matches!(stop, Stop::Token(_)) {
            reply.end = ReplyEnd::Unfinished;
        } else {
            self.turns.push(reply.turn());
        }
        Ok(reply)
    }
}

impl Default for Chat {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_calls_round_trip() {
        let call = ToolCall { name: "add".into(), arguments: json!({"a": 1, "b": 2}) };
        assert_eq!(ToolCall::parse(call.block().as_bytes()), Some(call.clone()));
        // Only a block that is exactly one call counts.
        assert_eq!(ToolCall::parse(br#"{"tool_call": {"name": "x"}, "other": 1}"#), None);
        assert_eq!(ToolCall::parse(b"The answer is 3."), None);
        let reply = Reply {
            thoughts: vec![b"use the tool".to_vec()],
            contents: vec![b"Let me add.".to_vec(), call.block().into_bytes()],
            end: ReplyEnd::Normal,
        };
        assert_eq!(reply.tool_calls(), vec![call]);
        let t = reply.turn();
        assert_eq!(t["role"], "self");
        assert_eq!(t["thoughts"][0]["text"], "use the tool");
        assert!(t.get("end").is_none());
    }
}
