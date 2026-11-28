//! Signal processing: a radix-2 FFT and mel spectrograms.

/// In-place radix-2 FFT of a fixed size (a power of two).
pub struct Fft {
    n: usize,
    /// `exp(-2 pi i k / n)` for `k < n / 2`, as `(re, im)`.
    twiddles: Vec<(f64, f64)>,
}

impl Fft {
    pub fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two(), "FFT size {} is not a power of two", n);
        let twiddles = (0..n / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
                (a.cos(), a.sin())
            })
            .collect();
        Fft { n, twiddles }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Forward transform `X[k] = sum_t x[t] exp(-2 pi i k t / n)` of `re`
    /// and `im` (each `n` long), in place.
    pub fn forward(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.n;
        assert!(re.len() == n && im.len() == n, "FFT input of the wrong size");
        // Bit-reversal permutation.
        let mut j = 0;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = self.twiddles[k * step];
                    let (a, b) = (start + k, start + k + len / 2);
                    let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
            len <<= 1;
        }
    }
}

/// Power mel spectrogram: frames of `window` samples every `hop` samples,
/// weighted by a periodic Hann window, zero-padded to `n_fft`, and their
/// power spectra summed by triangular filters equally spaced on the mel
/// scale (HTK formula `2595 log10(1 + f / 700)`, filter peaks of 1).
pub struct MelSpectrogram {
    pub sample_rate: usize,
    pub window: usize,
    pub hop: usize,
    pub mels: usize,
    fft: Fft,
    hann: Vec<f64>,
    /// `[mels][n_fft / 2 + 1]`
    filters: Vec<Vec<f64>>,
}

impl MelSpectrogram {
    pub fn new(
        sample_rate: usize,
        n_fft: usize,
        window: usize,
        hop: usize,
        mels: usize,
        f_min: f64,
        f_max: f64,
    ) -> MelSpectrogram {
        assert!(window > 0 && window <= n_fft && hop > 0 && mels > 0, "invalid spectrogram settings");
        assert!(0.0 <= f_min && f_min < f_max && f_max <= sample_rate as f64 / 2.0, "invalid mel range");
        let hann =
            (0..window).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / window as f64).cos()).collect();
        let bins = n_fft / 2 + 1;
        let (lo, hi) = (Self::hz_to_mel(f_min), Self::hz_to_mel(f_max));
        let edges: Vec<f64> =
            (0..mels + 2).map(|i| Self::mel_to_hz(lo + (hi - lo) * i as f64 / (mels + 1) as f64)).collect();
        let filters = (0..mels)
            .map(|m| {
                let (l, c, r) = (edges[m], edges[m + 1], edges[m + 2]);
                (0..bins)
                    .map(|b| {
                        let f = b as f64 * sample_rate as f64 / n_fft as f64;
                        if f <= l || f >= r {
                            0.0
                        } else if f <= c {
                            (f - l) / (c - l)
                        } else {
                            (r - f) / (r - c)
                        }
                    })
                    .collect()
            })
            .collect();
        MelSpectrogram { sample_rate, window, hop, mels, fft: Fft::new(n_fft), hann, filters }
    }

    pub fn hz_to_mel(f: f64) -> f64 {
        2595.0 * (1.0 + f / 700.0).log10()
    }

    pub fn mel_to_hz(m: f64) -> f64 {
        700.0 * (10f64.powf(m / 2595.0) - 1.0)
    }

    /// Frames for `samples` samples: one per `hop`, the last ones reaching
    /// past the end (zeros).
    pub fn frames(&self, samples: usize) -> usize {
        samples.div_ceil(self.hop)
    }

    /// The power mel spectrogram of `x`, `[frames(x.len())][mels]` row-major.
    /// Frame `f` covers samples `f * hop .. f * hop + window`.
    pub fn compute(&self, x: &[f32]) -> Vec<f64> {
        let n = self.fft.len();
        let frames = self.frames(x.len());
        let mut out = Vec::with_capacity(frames * self.mels);
        let (mut re, mut im) = (vec![0.0f64; n], vec![0.0f64; n]);
        let mut power = vec![0.0f64; n / 2 + 1];
        for f in 0..frames {
            re.fill(0.0);
            im.fill(0.0);
            let start = f * self.hop;
            for (i, w) in self.hann.iter().enumerate() {
                re[i] = x.get(start + i).map_or(0.0, |&v| v as f64) * w;
            }
            self.fft.forward(&mut re, &mut im);
            for (b, p) in power.iter_mut().enumerate() {
                *p = re[b] * re[b] + im[b] * im[b];
            }
            for filt in &self.filters {
                out.push(filt.iter().zip(&power).map(|(a, b)| a * b).sum());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_the_dft() {
        let n = 16;
        let x: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
        let y: Vec<f64> = (0..n).map(|i| ((i * 5 + 1) % 7) as f64 - 3.0).collect();
        let (mut re, mut im) = (x.clone(), y.clone());
        Fft::new(n).forward(&mut re, &mut im);
        for k in 0..n {
            let (mut sr, mut si) = (0.0, 0.0);
            for t in 0..n {
                let a = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
                sr += x[t] * a.cos() - y[t] * a.sin();
                si += x[t] * a.sin() + y[t] * a.cos();
            }
            assert!((re[k] - sr).abs() < 1e-9 && (im[k] - si).abs() < 1e-9, "bin {}", k);
        }
    }

    #[test]
    fn mel_scale_round_trips_and_is_htk() {
        assert!((MelSpectrogram::hz_to_mel(700.0) - 2595.0 * 2f64.log10()).abs() < 1e-9);
        for f in [0.0, 100.0, 1000.0, 8000.0] {
            assert!((MelSpectrogram::mel_to_hz(MelSpectrogram::hz_to_mel(f)) - f).abs() < 1e-6);
        }
    }

    #[test]
    fn a_tone_peaks_in_the_filter_around_its_frequency() {
        let m = MelSpectrogram::new(16000, 512, 400, 160, 64, 0.0, 8000.0);
        let tone = 1000.0;
        let x: Vec<f32> =
            (0..1600).map(|i| (2.0 * std::f64::consts::PI * tone * i as f64 / 16000.0).sin() as f32).collect();
        assert_eq!(m.frames(x.len()), 10);
        let s = m.compute(&x);
        assert_eq!(s.len(), 10 * 64);
        let frame = &s[3 * 64..4 * 64];
        let peak = (0..64).max_by(|&a, &b| frame[a].total_cmp(&frame[b])).unwrap();
        // The filter whose band holds 1 kHz.
        let (lo, hi) = (MelSpectrogram::hz_to_mel(0.0), MelSpectrogram::hz_to_mel(8000.0));
        let centre = |i: usize| MelSpectrogram::mel_to_hz(lo + (hi - lo) * (i + 1) as f64 / 65.0);
        assert!(centre(peak.saturating_sub(1)) < tone && tone < centre(peak + 1), "peak filter {}", peak);
        // Silence has no energy.
        assert!(m.compute(&[0.0; 320]).iter().all(|&v| v == 0.0));
    }
}
