//! Fixed-length windows over a directory of shards.
//!
//! Each shard is cut into non-overlapping windows of `window` tokens (the
//! tail that does not fill a window is unused). Training visits windows in a
//! random order that is fixed by the seed and reshuffled every epoch, so a
//! run can be resumed exactly from a window counter.

use std::path::Path;

use super::media::{MediaFile, MediaItem, MediaWriter};
use super::shard::{Entry, Shard};
use crate::arch::Arch;
use crate::util::Rng;

pub struct Dataset {
    shards: Vec<Shard>,
    /// The payload file of each shard, if it has one.
    media: Vec<Option<MediaFile>>,
    /// `(shard, first token)` of every window.
    windows: Vec<(u32, u64)>,
    pub window: usize,
}

impl Dataset {
    /// Open every `*.mtok` file in `dir` (sorted by name); each must have
    /// been written for `arch`.
    pub fn open(dir: &str, window: usize, arch: Arch) -> Result<Dataset, String> {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {}", dir, e))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "mtok"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(format!("{}: no .mtok shards", dir));
        }
        let shards: Vec<Shard> = paths.iter().map(|p| Shard::open(Path::new(p), arch)).collect::<Result<_, _>>()?;
        let media = shards
            .iter()
            .map(|s| {
                let m = MediaWriter::path_of(&s.path);
                m.exists().then(|| MediaFile::open(&m, s.count)).transpose()
            })
            .collect::<Result<_, _>>()?;
        let mut windows = Vec::new();
        for (i, s) in shards.iter().enumerate() {
            for w in 0..s.count / window as u64 {
                windows.push((i as u32, w * window as u64));
            }
        }
        if windows.is_empty() {
            return Err(format!("{}: no shard holds a whole window of {} tokens", dir, window));
        }
        Ok(Dataset { shards, media, windows, window })
    }

    pub fn windows(&self) -> u64 {
        self.windows.len() as u64
    }

    /// `(file name, token count)` of every shard, in order.
    pub fn shard_list(&self) -> Vec<(String, u64)> {
        self.shards
            .iter()
            .map(|s| (s.path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()), s.count))
            .collect()
    }

    pub fn tokens(&self) -> u64 {
        self.shards.iter().map(|s| s.count).sum()
    }

    /// Window `i` in storage order.
    pub fn window_at(&self, i: u64) -> Result<Vec<Entry>, String> {
        let (s, start) = self.windows[i as usize];
        self.shards[s as usize].read(start, self.window)
    }

    /// Payloads of the tokens of window `i` (indices within the window).
    pub fn media_at(&self, i: u64) -> Result<Vec<MediaItem>, String> {
        let (s, start) = self.windows[i as usize];
        match &self.media[s as usize] {
            Some(m) => m.read(start, self.window),
            None => Ok(Vec::new()),
        }
    }
}

/// The training order: window counter -> window index.
pub struct Order {
    seed: u64,
    epoch: Option<u64>,
    perm: Vec<u32>,
}

impl Order {
    pub fn new(seed: u64) -> Order {
        Order { seed, epoch: None, perm: Vec::new() }
    }

    /// The item visited at position `counter` of the training order over
    /// `n` items (windows or groups); `n` must stay the same for one order.
    pub fn index(&mut self, n: u64, counter: u64) -> u64 {
        let epoch = counter / n;
        if self.epoch != Some(epoch) {
            assert!(n > 0 && n <= u32::MAX as u64, "too many items to order");
            self.perm = (0..n as u32).collect();
            Rng::new(self.seed ^ epoch.wrapping_mul(0xa076_1d64_78bd_642f)).shuffle(&mut self.perm);
            self.epoch = Some(epoch);
        }
        self.perm[(counter % n) as usize] as u64
    }
}
