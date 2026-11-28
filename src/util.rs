//! Small shared utilities.

/// Deterministic pseudo-random numbers (SplitMix64). Not for cryptography.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    pub fn state(&self) -> u64 {
        self.state
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `0..n` (`n > 0`), without modulo bias.
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0);
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let v = self.next_u64();
            if v < zone {
                return v % n;
            }
        }
    }

    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.next_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            v.swap(i, j);
        }
    }
}

/// BF16 conversions (round to nearest even, NaN preserved).
pub struct Bf16;

impl Bf16 {
    pub fn from_f32(f: f32) -> u16 {
        let u = f.to_bits();
        // A select rather than an early return, so that loops over slices
        // vectorise.
        let rounded = (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16;
        let nan = ((u >> 16) | 0x40) as u16;
        if (u & 0x7fff_ffff) > 0x7f80_0000 { nan } else { rounded }
    }

    pub fn to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }
}

/// Wall-clock time per named section, enabled by `MICHI_PROFILE=1`.
///
/// A section synchronises the backend on entry and exit, so the times are
/// those of the device work issued inside it. Profiling therefore slows
/// training down; it is off by default. Times of all threads (one per
/// device) are added together.
pub struct Profiler;

type ProfileMap = std::collections::BTreeMap<&'static str, (f64, u64)>;

static PROFILE: std::sync::Mutex<Option<ProfileMap>> = std::sync::Mutex::new(None);
static PROFILE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// An open section; it is recorded when dropped.
pub struct Section<'a, B: crate::backend::Backend> {
    be: &'a B,
    name: &'static str,
    start: Option<std::time::Instant>,
}

impl Profiler {
    pub fn enabled() -> bool {
        *PROFILE_ON.get_or_init(|| std::env::var("MICHI_PROFILE").is_ok_and(|v| v == "1"))
    }

    pub fn section<'a, B: crate::backend::Backend>(be: &'a B, name: &'static str) -> Section<'a, B> {
        let start = Self::enabled().then(|| {
            be.sync();
            std::time::Instant::now()
        });
        Section { be, name, start }
    }

    /// A section around host work: timed without synchronising a device.
    pub fn host(name: &'static str) -> HostSection {
        HostSection { name, start: Self::enabled().then(std::time::Instant::now) }
    }

    fn record(name: &'static str, t: f64) {
        let mut p = PROFILE.lock().unwrap_or_else(|e| e.into_inner());
        let e = p.get_or_insert_with(Default::default).entry(name).or_insert((0.0, 0));
        e.0 += t;
        e.1 += 1;
    }

    /// Times recorded so far, largest first, and reset.
    pub fn take() -> Vec<(&'static str, f64, u64)> {
        let mut p = PROFILE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = p.as_mut() else { return Vec::new() };
        let mut v: Vec<_> = map.iter().map(|(k, (t, n))| (*k, *t, *n)).collect();
        map.clear();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }
}

impl<B: crate::backend::Backend> Drop for Section<'_, B> {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            self.be.sync();
            Profiler::record(self.name, start.elapsed().as_secs_f64());
        }
    }
}

/// An open host section ([`Profiler::host`]); recorded when dropped.
pub struct HostSection {
    name: &'static str,
    start: Option<std::time::Instant>,
}

impl Drop for HostSection {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            Profiler::record(self.name, start.elapsed().as_secs_f64());
        }
    }
}

/// Standard base64 (RFC 4648 section 4): encoding with padding, decoding
/// with padding optional.
pub struct Base64;

impl Base64 {
    const ALPHABET: &'static [u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub fn encode(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let mut b = [0u8; 3];
            b[..chunk.len()].copy_from_slice(chunk);
            let acc = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
            for i in 0..4 {
                if i <= chunk.len() {
                    out.push(Self::ALPHABET[(acc >> (18 - 6 * i) & 63) as usize] as char);
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    pub fn decode(s: &str) -> Result<Vec<u8>, String> {
        let val = |c: u8| -> Result<u32, String> {
            Ok(match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return Err(format!("invalid base64 character {:?}", c as char)),
            } as u32)
        };
        let body = s.trim_end_matches('=').as_bytes();
        let pad = s.len() - body.len();
        if body.len() % 4 == 1 || pad > 2 || (pad > 0 && !s.len().is_multiple_of(4)) {
            return Err("invalid base64 length or padding".into());
        }
        let mut out = Vec::with_capacity(body.len() * 3 / 4);
        for chunk in body.chunks(4) {
            let mut acc = 0u32;
            for (i, &c) in chunk.iter().enumerate() {
                acc |= val(c)? << (18 - 6 * i);
            }
            let bytes = acc.to_be_bytes();
            // Bits below the last whole byte must be zero (canonical encoding).
            if bytes[chunk.len()..].iter().any(|&b| b != 0) {
                return Err("invalid base64: non-zero trailing bits".into());
            }
            out.extend_from_slice(&bytes[1..chunk.len()]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_vectors() {
        // RFC 4648 section 10
        for (enc, dec) in [
            ("", ""),
            ("Zg==", "f"),
            ("Zm8=", "fo"),
            ("Zm9v", "foo"),
            ("Zm9vYg==", "foob"),
            ("Zm9vYmE=", "fooba"),
            ("Zm9vYmFy", "foobar"),
        ] {
            assert_eq!(Base64::decode(enc).unwrap(), dec.as_bytes());
            assert_eq!(Base64::encode(dec.as_bytes()), enc);
        }
        assert!(Base64::decode("Z").is_err());
        assert!(Base64::decode("Zm9v!").is_err());
        assert!(Base64::decode("Zh==").is_err()); // trailing bits set
        assert!(Base64::decode("Zg=").is_err()); // incomplete padding
        assert!(Base64::decode("Zg===").is_err());
    }

    #[test]
    fn bf16_rounding() {
        assert_eq!(Bf16::from_f32(1.0), 0x3f80);
        assert_eq!(Bf16::to_f32(Bf16::from_f32(1.0)), 1.0);
        // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: ties to even (1.0).
        assert_eq!(Bf16::from_f32(1.0 + 1.0 / 256.0), 0x3f80);
        assert_eq!(Bf16::from_f32(1.0 + 3.0 / 256.0), 0x3f82);
        assert!(Bf16::to_f32(Bf16::from_f32(f32::NAN)).is_nan());
        assert_eq!(Bf16::to_f32(Bf16::from_f32(f32::INFINITY)), f32::INFINITY);
    }

    #[test]
    fn rng_below_is_in_range() {
        let mut r = Rng::new(1);
        for n in 1..50 {
            assert!(r.below(n) < n);
        }
    }
}
