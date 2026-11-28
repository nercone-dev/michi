//! Group shard files (`*.mgrp`) for contrastive training.
//!
//! A group is a list of token sequences: a query, its positive, and any
//! number of hard negatives, in that order (at least two sequences).
//!
//! Layout (little-endian), 32-byte header, the groups, then an index:
//!
//! | bytes      | content                                               |
//! |------------|-------------------------------------------------------|
//! | 0..8       | magic `MICHIGR1`                                      |
//! | 8..16      | group count `g` (u64)                                 |
//! | 16..20     | vocabulary size (u32)                                 |
//! | 20..24     | reserved, zero                                        |
//! | 24..32     | architecture name (ASCII, zero-padded, e.g. `march1`) |
//! | 32..       | `g` groups                                            |
//! | last 8(g+1)| index: file offset of every group, then of the index  |
//!
//! A group is `u32` sequence count `c`, `c` `u32` sequence lengths, then
//! the tokens of the sequences as `u16` ids (below the vocabulary size).
//! Every sequence holds at least one token.
//! Readers read the index entries they need from the file, so opening a
//! shard costs no memory per group.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::arch::Arch;

pub const MAGIC: &[u8; 8] = b"MICHIGR1";
const HEADER: u64 = 32;
const ARCH_BYTES: usize = 8;
/// Sequences per group are limited so that a corrupt count cannot ask for
/// a huge allocation.
pub const MAX_SEQUENCES: usize = 1 << 16;

/// One group: the query, the positive, then hard negatives.
pub type Group = Vec<Vec<u16>>;

/// Writes one group shard; the count and the index are written by
/// [`GroupWriter::finish`].
pub struct GroupWriter {
    file: BufWriter<File>,
    path: PathBuf,
    offsets: Vec<u64>,
    pos: u64,
    vocab: usize,
}

impl GroupWriter {
    pub fn create(path: &Path, arch: Arch) -> std::io::Result<GroupWriter> {
        let name = arch.name().as_bytes();
        assert!(name.len() <= ARCH_BYTES && !name.contains(&0), "architecture name unfit for the shard header");
        let mut head = [0u8; HEADER as usize];
        head[..8].copy_from_slice(MAGIC);
        head[16..20].copy_from_slice(&(arch.vocab().size() as u32).to_le_bytes());
        head[24..24 + name.len()].copy_from_slice(name);
        let mut file = BufWriter::with_capacity(1 << 20, File::create(path)?);
        file.write_all(&head)?;
        Ok(GroupWriter { file, path: path.to_path_buf(), offsets: Vec::new(), pos: HEADER, vocab: arch.vocab().size() })
    }

    /// Bytes written so far.
    pub fn bytes(&self) -> u64 {
        self.pos
    }

    pub fn count(&self) -> u64 {
        self.offsets.len() as u64
    }

    pub fn push(&mut self, group: &[Vec<u16>]) -> std::io::Result<()> {
        assert!((2..=MAX_SEQUENCES).contains(&group.len()), "a group has 2 to {} sequences", MAX_SEQUENCES);
        assert!(group.iter().all(|s| !s.is_empty()), "a group holds an empty sequence");
        self.offsets.push(self.pos);
        self.file.write_all(&(group.len() as u32).to_le_bytes())?;
        for seq in group {
            let n = u32::try_from(seq.len()).expect("sequence too long");
            self.file.write_all(&n.to_le_bytes())?;
        }
        let mut bytes = 4 + 4 * group.len() as u64;
        for seq in group {
            for &t in seq {
                assert!((t as usize) < self.vocab, "token {} outside the vocabulary", t);
                self.file.write_all(&t.to_le_bytes())?;
            }
            bytes += 2 * seq.len() as u64;
        }
        self.pos += bytes;
        Ok(())
    }

    pub fn finish(mut self) -> std::io::Result<PathBuf> {
        for &o in &self.offsets {
            self.file.write_all(&o.to_le_bytes())?;
        }
        self.file.write_all(&self.pos.to_le_bytes())?;
        self.file.flush()?;
        let mut f = self.file.into_inner().map_err(|e| e.into_error())?;
        f.seek(SeekFrom::Start(8))?;
        f.write_all(&(self.offsets.len() as u64).to_le_bytes())?;
        f.sync_all()?;
        Ok(self.path)
    }
}

/// Read access to one group shard.
pub struct GroupShard {
    file: File,
    pub path: PathBuf,
    pub count: u64,
    vocab: usize,
    /// File offset of the index.
    index: u64,
}

impl GroupShard {
    /// Open a shard and check that it was written for `arch`.
    pub fn open(path: &Path, arch: Arch) -> Result<GroupShard, String> {
        let err = |m: String| format!("{}: {}", path.display(), m);
        let mut file = File::open(path).map_err(|e| err(e.to_string()))?;
        let mut head = [0u8; HEADER as usize];
        file.read_exact(&mut head).map_err(|e| err(e.to_string()))?;
        if &head[..8] != MAGIC {
            return Err(err("not a Michi group shard of this version (rebuild it with `michi prepare`)".into()));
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
        let index_bytes = count.checked_add(1).and_then(|c| c.checked_mul(8));
        let index = match index_bytes.and_then(|b| len.checked_sub(b)) {
            Some(i) if i >= HEADER => i,
            _ => return Err(err(format!("size {} does not hold the index of {} groups", len, count))),
        };
        let s = GroupShard { file, path: path.to_path_buf(), count, vocab, index };
        // The index must start at the first group and end at itself.
        if s.offset(0)? != HEADER || s.offset(count)? != index {
            return Err(err("corrupt index".into()));
        }
        Ok(s)
    }

    /// Index entry `i` (`i == count` is the end of the groups).
    fn offset(&self, i: u64) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.file.read_exact_at(&mut b, self.index + 8 * i).map_err(|e| format!("{}: {}", self.path.display(), e))?;
        Ok(u64::from_le_bytes(b))
    }

    /// Group `i` of this shard.
    pub fn read(&self, i: u64) -> Result<Group, String> {
        let err = |m: String| format!("{}: group {}: {}", self.path.display(), i, m);
        if i >= self.count {
            return Err(err("past the end".into()));
        }
        let (start, end) = (self.offset(i)?, self.offset(i + 1)?);
        if start < HEADER || end > self.index || end < start + 4 {
            return Err(err("corrupt index".into()));
        }
        let mut bytes = vec![0u8; (end - start) as usize];
        self.file.read_exact_at(&mut bytes, start).map_err(|e| err(e.to_string()))?;
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let c = u32_at(0);
        if !(2..=MAX_SEQUENCES).contains(&c) || bytes.len() < 4 + 4 * c {
            return Err(err(format!("invalid sequence count {}", c)));
        }
        let lens: Vec<usize> = (0..c).map(|j| u32_at(4 + 4 * j)).collect();
        if lens.contains(&0) {
            return Err(err("empty sequence".into()));
        }
        let total: usize = lens.iter().sum();
        if bytes.len() != 4 + 4 * c + 2 * total {
            return Err(err("sequence lengths do not match the group size".into()));
        }
        let mut at = 4 + 4 * c;
        let mut group = Vec::with_capacity(c);
        for n in lens {
            let mut seq = Vec::with_capacity(n);
            for k in 0..n {
                let t = u16::from_le_bytes([bytes[at + 2 * k], bytes[at + 2 * k + 1]]);
                if t as usize >= self.vocab {
                    return Err(err(format!("invalid token {}", t)));
                }
                seq.push(t);
            }
            at += 2 * n;
            group.push(seq);
        }
        Ok(group)
    }
}

/// The groups of a directory of group shards.
pub struct GroupDataset {
    shards: Vec<GroupShard>,
    /// First global group index of every shard, and the total at the end.
    starts: Vec<u64>,
}

impl GroupDataset {
    /// Open every `*.mgrp` file in `dir` (sorted by name).
    pub fn open(dir: &str, arch: Arch) -> Result<GroupDataset, String> {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {}", dir, e))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "mgrp"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(format!("{}: no .mgrp shards", dir));
        }
        let shards: Vec<GroupShard> = paths.iter().map(|p| GroupShard::open(p, arch)).collect::<Result<_, _>>()?;
        let mut starts = vec![0u64];
        for s in &shards {
            starts.push(starts.last().unwrap() + s.count);
        }
        if *starts.last().unwrap() == 0 {
            return Err(format!("{}: the shards hold no groups", dir));
        }
        Ok(GroupDataset { shards, starts })
    }

    pub fn groups(&self) -> u64 {
        *self.starts.last().unwrap()
    }

    /// `(file name, group count)` of every shard, in order.
    pub fn shard_list(&self) -> Vec<(String, u64)> {
        self.shards
            .iter()
            .map(|s| (s.path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()), s.count))
            .collect()
    }

    /// Group `i` in storage order.
    pub fn group_at(&self, i: u64) -> Result<Group, String> {
        let s = self.starts.partition_point(|&st| st <= i) - 1;
        self.shards[s].read(i - self.starts[s])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_read_and_reject_corruption() {
        let dir = std::env::temp_dir().join(format!("michi-groups-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let arch = Arch::MArch1;
        let v = arch.vocab().size() as u16;
        let groups: Vec<Group> = vec![
            vec![vec![1, 2, 3], vec![4]],
            vec![vec![v - 1; 5], vec![3], vec![7, 8], vec![9]],
            vec![vec![0], vec![0]],
        ];
        for (name, part) in [("a.mgrp", &groups[..2]), ("b.mgrp", &groups[2..])] {
            let mut w = GroupWriter::create(&dir.join(name), arch).unwrap();
            for g in part {
                w.push(g).unwrap();
            }
            w.finish().unwrap();
        }
        let ds = GroupDataset::open(dir.to_str().unwrap(), arch).unwrap();
        assert_eq!(ds.groups(), 3);
        assert_eq!(ds.shard_list(), vec![("a.mgrp".to_string(), 2), ("b.mgrp".to_string(), 1)]);
        for (i, g) in groups.iter().enumerate() {
            assert_eq!(&ds.group_at(i as u64).unwrap(), g);
        }
        // Corruptions are rejected: magic, vocabulary size, index, a token.
        let path = dir.join("a.mgrp");
        let good = std::fs::read(&path).unwrap();
        let open_and_read = |bytes: &[u8]| -> Result<(), String> {
            std::fs::write(&path, bytes).unwrap();
            let s = GroupShard::open(&path, arch)?;
            for i in 0..s.count {
                s.read(i)?;
            }
            Ok(())
        };
        assert!(open_and_read(&good).is_ok());
        for at in [0usize, 16, good.len() - 1, good.len() - 9] {
            let mut b = good.clone();
            b[at] ^= 0x40;
            assert!(open_and_read(&b).is_err(), "byte {} not checked", at);
        }
        // A token id at or above the vocabulary size: group 0's first token.
        let mut b = good.clone();
        b[32 + 12..32 + 14].copy_from_slice(&v.to_le_bytes());
        assert!(open_and_read(&b).is_err());
        // An empty sequence: group 0's second length set to 0.
        let mut b = good.clone();
        b[32 + 8..32 + 12].copy_from_slice(&0u32.to_le_bytes());
        assert!(open_and_read(&b).is_err());
        // A truncated file.
        assert!(open_and_read(&good[..good.len() - 3]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
