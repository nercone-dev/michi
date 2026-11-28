//! `michi prepare`: build shards from text files or JSONL records.

use std::io::BufRead;
use std::path::{Path, PathBuf};

use super::groups::{GroupWriter, MAX_SEQUENCES};
use super::media::{Encoded, MediaWriter};
use super::shard::ShardWriter;
use crate::arch::{Arch, Encoder};

/// Input format of `prepare`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFormat {
    /// Every file is one document of raw bytes.
    Raw,
    /// Every line is a JSON record (`{"text": ...}` or `{"turns": [...]}`).
    Jsonl,
    /// Every line is a group for contrastive training:
    /// `{"query": X, "positive": Y, "negatives": [Z, ...]}`, where each item
    /// is a string (a document) or a JSONL record object.
    Groups,
}

/// Encode one item of a group (or of `michi embed` input): a JSON string
/// is a document, a JSON object is a record of the `jsonl` format. Media
/// (tokens with payloads) are not supported in sequence embeddings.
pub fn encode_item(v: &serde_json::Value, enc: &dyn Encoder) -> Result<Vec<u16>, String> {
    let mut out = Vec::new();
    match v {
        serde_json::Value::String(s) => enc.document(s.as_bytes(), &mut out),
        serde_json::Value::Object(_) => {
            let mut e = Encoded::default();
            enc.record(&v.to_string(), &mut e)?;
            if !e.media.is_empty() {
                return Err("audio and visual content are not supported in embedding items".into());
            }
            out = e.entries;
        }
        _ => return Err("an item must be a string or a record object".into()),
    }
    if out.is_empty() {
        return Err("an item encodes to no tokens".into());
    }
    Ok(out.iter().map(|e| e.id()).collect())
}

/// Encode one line of [`InputFormat::Groups`] into its token sequences
/// (query, positive, negatives). Loss flags do not apply and are dropped.
pub fn encode_group(line: &str, enc: &dyn Encoder) -> Result<Vec<Vec<u16>>, String> {
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let obj = v.as_object().ok_or("a group must be a JSON object")?;
    for k in obj.keys() {
        if !matches!(k.as_str(), "query" | "positive" | "negatives") {
            return Err(format!("unknown field {:?} (query, positive, negatives)", k));
        }
    }
    let item = |v: &serde_json::Value| encode_item(v, enc);
    let need = |k: &str| obj.get(k).ok_or_else(|| format!("missing field {:?}", k));
    let mut group = vec![item(need("query")?)?, item(need("positive")?)?];
    if let Some(n) = obj.get("negatives") {
        let list = n.as_array().ok_or("negatives must be a list")?;
        for x in list {
            group.push(item(x)?);
        }
    }
    if group.len() > MAX_SEQUENCES {
        return Err(format!("a group has at most {} items", MAX_SEQUENCES));
    }
    Ok(group)
}

/// Writes groups into numbered shards of at most about `shard_tokens`
/// tokens. A group never straddles two shards.
pub struct GroupPreparer {
    arch: Arch,
    out_dir: PathBuf,
    shard_tokens: u64,
    next_index: usize,
    current: Option<(GroupWriter, u64)>,
    pub written: Vec<PathBuf>,
    pub tokens: u64,
    pub records: u64,
}

impl GroupPreparer {
    pub fn new(arch: Arch, out_dir: &Path, shard_tokens: u64) -> Result<GroupPreparer, String> {
        Preparer::check_empty(out_dir)?;
        Ok(GroupPreparer {
            arch,
            out_dir: out_dir.to_path_buf(),
            shard_tokens,
            next_index: 0,
            current: None,
            written: Vec::new(),
            tokens: 0,
            records: 0,
        })
    }

    pub fn push(&mut self, group: &[Vec<u16>]) -> Result<(), String> {
        let n: u64 = group.iter().map(|s| s.len() as u64).sum();
        let full = self.current.as_ref().is_none_or(|(w, t)| w.count() > 0 && t + n > self.shard_tokens);
        if full {
            if let Some((w, _)) = self.current.take() {
                self.written.push(w.finish().map_err(|e| e.to_string())?);
            }
            let path = self.out_dir.join(format!("groups-{:05}.mgrp", self.next_index));
            self.next_index += 1;
            let w = GroupWriter::create(&path, self.arch).map_err(|e| format!("{}: {}", path.display(), e))?;
            self.current = Some((w, 0));
        }
        let (w, t) = self.current.as_mut().unwrap();
        w.push(group).map_err(|e| e.to_string())?;
        *t += n;
        self.tokens += n;
        self.records += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<GroupPreparer, String> {
        if let Some((w, _)) = self.current.take() {
            self.written.push(w.finish().map_err(|e| e.to_string())?);
        }
        Ok(self)
    }

    /// Encode every line of every input path (see [`Preparer::run`]).
    pub fn run(&mut self, inputs: &[String], enc: &dyn Encoder) -> Result<(), String> {
        let mut files = Vec::new();
        for i in inputs {
            Preparer::collect(Path::new(i), &mut files)?;
        }
        for f in files {
            let file = std::fs::File::open(&f).map_err(|e| format!("{}: {}", f.display(), e))?;
            for (n, line) in std::io::BufReader::new(file).lines().enumerate() {
                let line = line.map_err(|e| format!("{}:{}: {}", f.display(), n + 1, e))?;
                if line.trim().is_empty() {
                    continue;
                }
                let g = encode_group(&line, enc).map_err(|e| format!("{}:{}: {}", f.display(), n + 1, e))?;
                self.push(&g)?;
            }
        }
        Ok(())
    }
}

/// Writes entries into numbered shards of at most `shard_tokens` tokens,
/// and the payloads of media tokens into each shard's media file. A record
/// never straddles two shards (a record larger than a shard gets a shard of
/// its own).
pub struct Preparer {
    arch: Arch,
    out_dir: PathBuf,
    shard_tokens: u64,
    next_index: usize,
    current: Option<ShardWriter>,
    /// The media file of the current shard, created at its first payload.
    media: Option<MediaWriter>,
    pub written: Vec<PathBuf>,
    pub tokens: u64,
    pub records: u64,
}

impl Preparer {
    /// Create `out_dir` if needed and check that it holds no shards.
    fn check_empty(out_dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {}", out_dir.display(), e))?;
        let existing = std::fs::read_dir(out_dir)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok())
            .any(|e| e.path().extension().is_some_and(|x| x == "mtok" || x == "mgrp" || x == "mmed"));
        if existing {
            return Err(format!("{} already contains shards; use an empty directory", out_dir.display()));
        }
        Ok(())
    }

    pub fn new(arch: Arch, out_dir: &Path, shard_tokens: u64) -> Result<Preparer, String> {
        Self::check_empty(out_dir)?;
        Ok(Preparer {
            arch,
            out_dir: out_dir.to_path_buf(),
            shard_tokens,
            next_index: 0,
            current: None,
            media: None,
            written: Vec::new(),
            tokens: 0,
            records: 0,
        })
    }

    /// Finish the current shard and its media file.
    fn close(&mut self) -> Result<(), String> {
        if let Some(w) = self.current.take() {
            self.written.push(w.finish().map_err(|e| e.to_string())?);
        }
        if let Some(m) = self.media.take() {
            m.finish().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn rotate(&mut self) -> Result<(), String> {
        self.close()?;
        let path = self.out_dir.join(format!("shard-{:05}.mtok", self.next_index));
        self.next_index += 1;
        self.current = Some(ShardWriter::create(&path, self.arch).map_err(|e| format!("{}: {}", path.display(), e))?);
        Ok(())
    }

    /// Append one encoded record.
    pub fn push(&mut self, rec: &Encoded) -> Result<(), String> {
        let entries = &rec.entries;
        let full =
            self.current.as_ref().is_none_or(|w| w.count() > 0 && w.count() + entries.len() as u64 > self.shard_tokens);
        if full {
            self.rotate()?;
        }
        let w = self.current.as_mut().unwrap();
        let base = w.count();
        if !rec.media.is_empty() && self.media.is_none() {
            let path = MediaWriter::path_of(w.path());
            self.media = Some(MediaWriter::create(&path).map_err(|e| format!("{}: {}", path.display(), e))?);
        }
        for &e in entries {
            w.push(e).map_err(|e| e.to_string())?;
        }
        if let Some(m) = &mut self.media {
            for item in &rec.media {
                assert!(item.index < entries.len(), "payload of an entry outside the record");
                m.push(base + item.index as u64, &item.values).map_err(|e| e.to_string())?;
            }
        }
        self.tokens += entries.len() as u64;
        self.records += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Preparer, String> {
        self.close()?;
        Ok(self)
    }

    /// Encode every input path (files, or directories walked recursively in
    /// name order).
    pub fn run(&mut self, inputs: &[String], format: InputFormat, enc: &dyn Encoder) -> Result<(), String> {
        let mut files = Vec::new();
        for i in inputs {
            Self::collect(Path::new(i), &mut files)?;
        }
        let mut buf = Encoded::default();
        for f in files {
            match format {
                InputFormat::Raw => {
                    let bytes = std::fs::read(&f).map_err(|e| format!("{}: {}", f.display(), e))?;
                    buf.clear();
                    enc.document(&bytes, &mut buf.entries);
                    self.push(&buf)?;
                }
                InputFormat::Groups => {
                    return Err("group records are written by GroupPreparer".into());
                }
                InputFormat::Jsonl => {
                    let file = std::fs::File::open(&f).map_err(|e| format!("{}: {}", f.display(), e))?;
                    for (n, line) in std::io::BufReader::new(file).lines().enumerate() {
                        let line = line.map_err(|e| format!("{}:{}: {}", f.display(), n + 1, e))?;
                        if line.trim().is_empty() {
                            continue;
                        }
                        buf.clear();
                        enc.record(&line, &mut buf).map_err(|e| format!("{}:{}: {}", f.display(), n + 1, e))?;
                        self.push(&buf)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn collect(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
        if path.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
                .map_err(|e| format!("{}: {}", path.display(), e))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .collect();
            entries.sort();
            for e in entries {
                Self::collect(&e, out)?;
            }
        } else {
            out.push(path.to_path_buf());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_items_reject_media() {
        let enc = Arch::MArch1.encoder(None).unwrap();
        let text = serde_json::json!({"turns": [{"role": "other", "contents": [{"type": "data", "text": "hi"}]}]});
        assert!(encode_item(&text, &*enc).is_ok());
        let pcm = crate::util::Base64::encode(&[0u8; 64]);
        let audio = serde_json::json!({"turns": [{"role": "other", "contents": [
            {"type": "audio", "sample_rate": 16000, "base64": pcm}]}]});
        let e = encode_item(&audio, &*enc).unwrap_err();
        assert!(e.contains("not supported"), "{}", e);
    }
}
