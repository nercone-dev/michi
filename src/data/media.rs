//! Media payloads: values carried by tokens besides their id.
//!
//! An architecture may give some tokens a payload (for MArch 1, a block of
//! image pixels or a slice of an audio spectrogram), so that one token
//! stands for many input values. Payloads are bytes; what they mean is up
//! to the architecture.
//!
//! A token shard `<name>.mtok` stores the payloads of its tokens in
//! `<name>.mmed` (absent when no token has one), in runs of consecutive
//! tokens whose payloads have the same length. Layout (little-endian):
//!
//! | bytes        | content                                                   |
//! |--------------|-----------------------------------------------------------|
//! | 0..8         | magic `MICHIMD1`                                          |
//! | 8..16        | run count `r` (u64)                                       |
//! | 16..32       | reserved, zero                                            |
//! | 32..         | payloads, run after run, token after token                |
//! | last 32 r    | index: per run `position`, `tokens`, `length`, `offset` (u64 each) |
//!
//! `position` is the shard entry of the run's first token, `length` the
//! bytes per payload and `offset` the file offset of the run's payloads.
//! Runs are in position order and do not overlap.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use super::shard::Entry;

/// The payload of the token at `index` (of an encoded record, a window or a
/// batch, whichever holds it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaItem {
    pub index: usize,
    pub values: Vec<u8>,
}

/// Encoder output: shard entries and the payloads of some of them, in
/// index order.
#[derive(Clone, Debug, Default)]
pub struct Encoded {
    pub entries: Vec<Entry>,
    pub media: Vec<MediaItem>,
}

impl Encoded {
    pub fn clear(&mut self) {
        self.entries.clear();
        self.media.clear();
    }

    /// Append a token with a payload.
    pub fn push_media(&mut self, e: Entry, values: Vec<u8>) {
        self.media.push(MediaItem { index: self.entries.len(), values });
        self.entries.push(e);
    }
}

pub const MAGIC: &[u8; 8] = b"MICHIMD1";
const HEADER: u64 = 32;
const INDEX_ENTRY: u64 = 32;

/// One run of the index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    position: u64,
    tokens: u64,
    length: u64,
    offset: u64,
}

impl Run {
    fn end(&self) -> u64 {
        self.position + self.tokens
    }
}

/// Writes the payload file of one shard.
pub struct MediaWriter {
    file: BufWriter<File>,
    path: PathBuf,
    runs: Vec<Run>,
    pos: u64,
}

impl MediaWriter {
    /// The payload file of the shard at `shard`.
    pub fn path_of(shard: &Path) -> PathBuf {
        shard.with_extension("mmed")
    }

    pub fn create(path: &Path) -> std::io::Result<MediaWriter> {
        let mut file = BufWriter::with_capacity(1 << 20, File::create(path)?);
        let mut head = [0u8; HEADER as usize];
        head[..8].copy_from_slice(MAGIC);
        file.write_all(&head)?;
        Ok(MediaWriter { file, path: path.to_path_buf(), runs: Vec::new(), pos: HEADER })
    }

    /// Append the payload of shard entry `position`, after every earlier one.
    pub fn push(&mut self, position: u64, values: &[u8]) -> std::io::Result<()> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidInput, m.to_string());
        if values.is_empty() {
            return Err(bad("an empty payload"));
        }
        let len = values.len() as u64;
        match self.runs.last_mut() {
            Some(r) if position < r.end() => return Err(bad("payloads out of position order")),
            Some(r) if position == r.end() && r.length == len => r.tokens += 1,
            _ => self.runs.push(Run { position, tokens: 1, length: len, offset: self.pos }),
        }
        self.file.write_all(values)?;
        self.pos += len;
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    pub fn finish(mut self) -> std::io::Result<PathBuf> {
        for r in &self.runs {
            for v in [r.position, r.tokens, r.length, r.offset] {
                self.file.write_all(&v.to_le_bytes())?;
            }
        }
        self.file.flush()?;
        let mut f = self.file.into_inner().map_err(|e| e.into_error())?;
        f.seek(SeekFrom::Start(8))?;
        f.write_all(&(self.runs.len() as u64).to_le_bytes())?;
        f.sync_all()?;
        Ok(self.path)
    }
}

/// Read access to the payload file of one shard.
pub struct MediaFile {
    file: File,
    pub path: PathBuf,
    runs: Vec<Run>,
}

impl MediaFile {
    /// Open the payload file at `path`, checking it against a shard of
    /// `entries` entries.
    pub fn open(path: &Path, entries: u64) -> Result<MediaFile, String> {
        let err = |m: String| format!("{}: {}", path.display(), m);
        let mut file = File::open(path).map_err(|e| err(e.to_string()))?;
        let mut head = [0u8; HEADER as usize];
        file.read_exact(&mut head).map_err(|e| err(e.to_string()))?;
        if &head[..8] != MAGIC {
            return Err(err("not a Michi media file of this version (rebuild it with `michi prepare`)".into()));
        }
        if head[16..].iter().any(|&b| b != 0) {
            return Err(err("unknown header flags (written by a newer version?)".into()));
        }
        let count = u64::from_le_bytes(head[8..16].try_into().unwrap());
        let len = file.metadata().map_err(|e| err(e.to_string()))?.len();
        let index = count.checked_mul(INDEX_ENTRY).filter(|&b| b <= len.saturating_sub(HEADER));
        let Some(index) = index else { return Err(err(format!("{} runs do not fit the file", count))) };
        let mut bytes = vec![0u8; index as usize];
        file.read_exact_at(&mut bytes, len - index).map_err(|e| err(e.to_string()))?;
        let mut runs = Vec::with_capacity(count as usize);
        let mut next_pos = 0u64;
        let mut next_off = HEADER;
        for c in bytes.chunks_exact(INDEX_ENTRY as usize) {
            let v = |i: usize| u64::from_le_bytes(c[8 * i..8 * i + 8].try_into().unwrap());
            let r = Run { position: v(0), tokens: v(1), length: v(2), offset: v(3) };
            let size = r.tokens.checked_mul(r.length);
            let ok = r.tokens > 0
                && r.length > 0
                && r.position >= next_pos
                && r.position.checked_add(r.tokens).is_some_and(|e| e <= entries)
                && r.offset == next_off
                && size.is_some();
            if !ok {
                return Err(err(format!("malformed run {}", runs.len())));
            }
            next_pos = r.end();
            next_off = r.offset + size.unwrap();
            runs.push(r);
        }
        if next_off != len - index {
            return Err(err("payload size does not match the index".into()));
        }
        Ok(MediaFile { file, path: path.to_path_buf(), runs })
    }

    /// Payloads of entries `start..start + len`, with `index` relative to
    /// `start`, in order.
    pub fn read(&self, start: u64, len: usize) -> Result<Vec<MediaItem>, String> {
        let end = start + len as u64;
        let first = self.runs.partition_point(|r| r.end() <= start);
        let mut out = Vec::new();
        for r in self.runs[first..].iter().take_while(|r| r.position < end) {
            let (a, b) = (r.position.max(start), r.end().min(end));
            let mut bytes = vec![0u8; ((b - a) * r.length) as usize];
            self.file
                .read_exact_at(&mut bytes, r.offset + (a - r.position) * r.length)
                .map_err(|e| format!("{}: {}", self.path.display(), e))?;
            for (i, chunk) in bytes.chunks_exact(r.length as usize).enumerate() {
                out.push(MediaItem { index: (a - start) as usize + i, values: chunk.to_vec() });
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_round_trip_and_ranges_cut_them() {
        let dir = std::env::temp_dir().join(format!("michi-media-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.mmed");
        let mut w = MediaWriter::create(&path).unwrap();
        // Two runs of length 2 (positions 3..6), then a run of length 3 at 6
        // (another length), then one at 10.
        for (p, v) in [(3, vec![1, 2]), (4, vec![3, 4]), (5, vec![5, 6]), (6, vec![7, 8, 9]), (10, vec![10, 11])] {
            w.push(p, &v).unwrap();
        }
        assert!(w.push(10, &[1, 1]).is_err(), "positions must increase");
        w.finish().unwrap();
        let f = MediaFile::open(&path, 12).unwrap();
        assert_eq!(f.runs.len(), 3);
        let all = f.read(0, 12).unwrap();
        assert_eq!(all.iter().map(|m| m.index).collect::<Vec<_>>(), vec![3, 4, 5, 6, 10]);
        assert_eq!(all[3].values, vec![7, 8, 9]);
        let part = f.read(4, 3).unwrap();
        assert_eq!(
            part,
            vec![
                MediaItem { index: 0, values: vec![3, 4] },
                MediaItem { index: 1, values: vec![5, 6] },
                MediaItem { index: 2, values: vec![7, 8, 9] }
            ]
        );
        assert!(f.read(7, 3).unwrap().is_empty());
        // The index must fit the shard.
        assert!(MediaFile::open(&path, 10).is_err());
        // Corruption is detected.
        let good = std::fs::read(&path).unwrap();
        let mut bad = good.clone();
        bad[20] = 1;
        std::fs::write(&path, &bad).unwrap();
        assert!(MediaFile::open(&path, 12).is_err());
        let mut bad = good.clone();
        let n = bad.len();
        bad[n - 8] ^= 1; // offset of the last run
        std::fs::write(&path, &bad).unwrap();
        assert!(MediaFile::open(&path, 12).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
