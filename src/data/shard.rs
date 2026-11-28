//! Token shard files (`*.mtok`).
//!
//! Layout (little-endian), 32-byte header then the entries:
//!
//! | bytes  | content                                              |
//! |--------|------------------------------------------------------|
//! | 0..8   | magic `MICHITK2`                                     |
//! | 8..16  | entry count `n` (u64)                                |
//! | 16..20 | vocabulary size (u32)                                |
//! | 20..24 | reserved, zero                                       |
//! | 24..32 | architecture name (ASCII, zero-padded, e.g. `march1`) |
//! | 32..   | `n` u16 entries                                      |
//!
//! Each entry is a token id (bits 0..15, below the vocabulary size) plus a
//! flag: bit 15 set means "do not train on this token" (no loss).

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::arch::Arch;
use crate::arch::vocab::Token;

/// One shard entry: a token id and whether it is trained on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry(u16);

impl Entry {
    pub const NO_LOSS: u16 = 1 << 15;
    const ID_MASK: u16 = 0x7fff;

    pub fn new(token: Token, loss: bool) -> Entry {
        Entry(token.id() | if loss { 0 } else { Self::NO_LOSS })
    }

    /// Decode a raw entry of a vocabulary of `vocab` tokens.
    pub fn from_raw(raw: u16, vocab: usize) -> Option<Entry> {
        (((raw & Self::ID_MASK) as usize) < vocab).then_some(Entry(raw))
    }

    pub fn raw(self) -> u16 {
        self.0
    }

    pub fn id(self) -> u16 {
        self.0 & Self::ID_MASK
    }

    pub fn loss(self) -> bool {
        self.0 & Self::NO_LOSS == 0
    }
}

pub const MAGIC: &[u8; 8] = b"MICHITK2";
const HEADER: u64 = 32;
const ARCH_BYTES: usize = 8;

/// Writes one shard; the entry count is filled in by [`ShardWriter::finish`].
pub struct ShardWriter {
    file: BufWriter<File>,
    count: u64,
    path: PathBuf,
}

impl ShardWriter {
    pub fn create(path: &Path, arch: Arch) -> std::io::Result<ShardWriter> {
        let name = arch.name().as_bytes();
        assert!(name.len() <= ARCH_BYTES && !name.contains(&0), "architecture name unfit for the shard header");
        let mut head = [0u8; HEADER as usize];
        head[..8].copy_from_slice(MAGIC);
        head[16..20].copy_from_slice(&(arch.vocab().size() as u32).to_le_bytes());
        head[24..24 + name.len()].copy_from_slice(name);
        let mut file = BufWriter::with_capacity(1 << 20, File::create(path)?);
        file.write_all(&head)?;
        Ok(ShardWriter { file, count: 0, path: path.to_path_buf() })
    }

    pub fn push(&mut self, e: Entry) -> std::io::Result<()> {
        self.count += 1;
        self.file.write_all(&e.raw().to_le_bytes())
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn finish(mut self) -> std::io::Result<PathBuf> {
        self.file.flush()?;
        let mut f = self.file.into_inner().map_err(|e| e.into_error())?;
        f.seek(SeekFrom::Start(8))?;
        f.write_all(&self.count.to_le_bytes())?;
        f.sync_all()?;
        Ok(self.path)
    }
}

/// Read access to one shard.
pub struct Shard {
    file: File,
    pub path: PathBuf,
    pub count: u64,
    vocab: usize,
}

impl Shard {
    /// Open a shard and check that it was written for `arch`.
    pub fn open(path: &Path, arch: Arch) -> Result<Shard, String> {
        let err = |m: String| format!("{}: {}", path.display(), m);
        let mut file = File::open(path).map_err(|e| err(e.to_string()))?;
        let mut head = [0u8; HEADER as usize];
        file.read_exact(&mut head).map_err(|e| err(e.to_string()))?;
        if &head[..8] != MAGIC {
            return Err(err("not a Michi token shard of this version (rebuild it with `michi prepare`)".into()));
        }
        let count = u64::from_le_bytes(head[8..16].try_into().unwrap());
        let vocab = u32::from_le_bytes(head[16..20].try_into().unwrap()) as usize;
        if head[20..24] != [0; 4] {
            return Err(err("unknown header flags (written by a newer version?)".into()));
        }
        let name: Vec<u8> = head[24..32].iter().copied().take_while(|&b| b != 0).collect();
        if head[24 + name.len()..32].iter().any(|&b| b != 0) {
            return Err(err("malformed architecture name in the header".into()));
        }
        let name = String::from_utf8_lossy(&name).into_owned();
        if Arch::parse(&name) != Some(arch) || vocab != arch.vocab().size() {
            return Err(err(format!(
                "written for {:?} with {} tokens, but the model is {} with {} tokens",
                name,
                vocab,
                arch.name(),
                arch.vocab().size()
            )));
        }
        let len = file.metadata().map_err(|e| err(e.to_string()))?.len();
        if count.checked_mul(2).and_then(|b| b.checked_add(HEADER)) != Some(len) {
            return Err(err(format!("size {} does not match {} entries", len, count)));
        }
        Ok(Shard { file, path: path.to_path_buf(), count, vocab })
    }

    /// Read `len` entries starting at entry `start`.
    pub fn read(&self, start: u64, len: usize) -> Result<Vec<Entry>, String> {
        if start.checked_add(len as u64).is_none_or(|end| end > self.count) {
            return Err(format!("{}: read past the end", self.path.display()));
        }
        let mut bytes = vec![0u8; 2 * len];
        self.file
            .read_exact_at(&mut bytes, HEADER + 2 * start)
            .map_err(|e| format!("{}: {}", self.path.display(), e))?;
        bytes
            .chunks_exact(2)
            .enumerate()
            .map(|(i, c)| {
                let raw = u16::from_le_bytes([c[0], c[1]]);
                Entry::from_raw(raw, self.vocab).ok_or_else(|| {
                    format!("{}: invalid entry {:#06x} at {}", self.path.display(), raw, start + i as u64)
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_read_and_reject_other_vocabularies() {
        let dir = std::env::temp_dir().join(format!("michi-shard-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.mtok");
        let arch = Arch::MArch1;
        let v = arch.vocab();
        let mut w = ShardWriter::create(&path, arch).unwrap();
        let entries = [Entry::new(v.token(0).unwrap(), true), Entry::new(v.token(v.size() as u16 - 1).unwrap(), false)];
        for e in entries {
            w.push(e).unwrap();
        }
        w.finish().unwrap();
        let s = Shard::open(&path, arch).unwrap();
        assert_eq!(s.count, 2);
        assert_eq!(s.read(0, 2).unwrap(), entries);
        assert!(!s.read(1, 1).unwrap()[0].loss());
        // Header corruption is rejected: vocabulary size, reserved bytes,
        // trailing name bytes, and a count that overflows the size check.
        let good = std::fs::read(&path).unwrap();
        for (at, value) in [(16, good[16] ^ 1), (21, 1), (31, b'x')] {
            let mut bytes = good.clone();
            bytes[at] = value;
            std::fs::write(&path, &bytes).unwrap();
            assert!(Shard::open(&path, arch).is_err(), "byte {} not checked", at);
        }
        let mut bytes = good.clone();
        bytes[8..16].copy_from_slice(&((1u64 << 63) + 2).to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        assert!(Shard::open(&path, arch).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
