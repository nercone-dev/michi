//! How MArch 1 turns documents and conversations into tokens.
//!
//! Token grammar:
//!
//! ```text
//! document     = ContentStart content ContentEnd
//! conversation = turn*
//! turn         = TurnStart role thought* block* (TurnEnd | TurnEndInterrupt)
//! thought      = ThoughtStart content ThoughtEnd
//! block        = ContentStart content ContentEnd
//! role         = TurnRoleSystem | TurnRoleSelf | TurnRoleOther
//! content      = Data* | image | Audio*
//! image        = (VisualRow Visual*)*
//! ```
//!
//! Every token of a turn, including its structure and thought tokens,
//! belongs to that turn's role; whether it carries a loss is decided per
//! role. Media tokens never carry a loss: they are input only.
//!
//! Media content ([`MediaEncoding`]):
//!
//! - `visual`: raw 8-bit RGB pixels, row-major, of an image whose width and
//!   height are multiples of 8. Each 8x8 block becomes one token (`VisualRow`
//!   for the first block of each row of blocks, `Visual` for the others)
//!   whose payload is the block's 192 values (rows, then columns, then R, G,
//!   B).
//! - `audio`: 16-bit little-endian mono PCM at 16 kHz. Its 64-band log-mel
//!   spectrogram (25 ms windows every 10 ms) is cut into tokens of two
//!   frames; a payload is the 2 x 64 values, each the band's power in dB
//!   mapped linearly from `[-100, 50]` to `[0, 255]`.

use serde::Deserialize;

use super::tokens::{Media, System, TokenType, Tokens, vocab};
use crate::arch::vocab::Token;
use crate::chat::{Reply, ReplyEnd};
use crate::data::media::Encoded;
use crate::data::shard::Entry;
use crate::dsp::MelSpectrogram;
use crate::util::Base64;

/// Who speaks in a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    #[serde(rename = "self")]
    Myself,
    Other,
}

impl Role {
    pub fn token(self) -> Token {
        Tokens::system(match self {
            Role::System => System::TurnRoleSystem,
            Role::Myself => System::TurnRoleSelf,
            Role::Other => System::TurnRoleOther,
        })
    }

    pub fn parse(s: &str) -> Option<Role> {
        match s {
            "system" => Some(Role::System),
            "self" => Some(Role::Myself),
            "other" => Some(Role::Other),
            _ => None,
        }
    }
}

/// How a turn ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TurnEnd {
    #[default]
    Normal,
    Interrupt,
}

/// One content block: `data` (text, or raw bytes in `base64`), `visual`
/// (an image: `width`, `height` and RGB pixels in `base64`) or `audio`
/// (`sample_rate` and PCM in `base64`). See the module documentation.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Content {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub base64: Option<String>,
    #[serde(default)]
    pub width: Option<usize>,
    #[serde(default)]
    pub height: Option<usize>,
    #[serde(default)]
    pub sample_rate: Option<usize>,
}

/// How images and audio become media tokens.
pub struct MediaEncoding;

impl MediaEncoding {
    /// Side of the square pixel block of a visual token.
    pub const BLOCK: usize = 8;
    pub const SAMPLE_RATE: usize = 16000;
    pub const MELS: usize = 64;
    /// Spectrogram frames per audio token.
    pub const FRAMES: usize = 2;
    pub const DB_MIN: f64 = -100.0;
    pub const DB_MAX: f64 = 50.0;

    /// The spectrogram of audio tokens: 25 ms windows every 10 ms.
    pub fn spectrogram() -> &'static MelSpectrogram {
        static S: std::sync::LazyLock<MelSpectrogram> = std::sync::LazyLock::new(|| {
            MelSpectrogram::new(MediaEncoding::SAMPLE_RATE, 512, 400, 160, MediaEncoding::MELS, 0.0, 8000.0)
        });
        &S
    }

    /// Visual tokens of an image of `w` x `h` pixels (`rgb` row-major).
    pub fn image(rgb: &[u8], w: usize, h: usize, out: &mut Encoded) -> Result<(), String> {
        let b = Self::BLOCK;
        if w == 0 || h == 0 || !w.is_multiple_of(b) || !h.is_multiple_of(b) {
            return Err(format!("image size {}x{} must be positive multiples of {}", w, h, b));
        }
        if rgb.len() != w * h * 3 {
            return Err(format!("image of {}x{} needs {} RGB bytes, got {}", w, h, w * h * 3, rgb.len()));
        }
        for by in 0..h / b {
            for bx in 0..w / b {
                let mut v = Vec::with_capacity(b * b * 3);
                for y in 0..b {
                    let row = ((by * b + y) * w + bx * b) * 3;
                    v.extend_from_slice(&rgb[row..row + b * 3]);
                }
                let kind = if bx == 0 { Media::VisualRow } else { Media::Visual };
                out.push_media(Entry::new(Tokens::media(kind), false), v);
            }
        }
        Ok(())
    }

    /// Audio tokens of 16-bit little-endian PCM at `rate` Hz.
    pub fn audio(pcm: &[u8], rate: usize, out: &mut Encoded) -> Result<(), String> {
        if rate != Self::SAMPLE_RATE {
            return Err(format!("audio must be at {} Hz, not {} (resample it first)", Self::SAMPLE_RATE, rate));
        }
        if pcm.is_empty() || !pcm.len().is_multiple_of(2) {
            return Err("audio needs a positive, even number of PCM bytes (16-bit samples)".into());
        }
        let x: Vec<f32> = pcm.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect();
        let s = Self::spectrogram();
        let mut frames = s.compute(&x);
        // Whole tokens: pad with silent frames.
        let per_token = Self::FRAMES * Self::MELS;
        frames.resize(frames.len().div_ceil(per_token) * per_token, 0.0);
        for chunk in frames.chunks_exact(per_token) {
            let v = chunk.iter().map(|&p| Self::quantize_db(10.0 * p.max(1e-10).log10())).collect();
            out.push_media(Entry::new(Tokens::media(Media::Audio), false), v);
        }
        Ok(())
    }

    /// A level in dB as a byte: `[DB_MIN, DB_MAX]` linearly onto `[0, 255]`.
    pub fn quantize_db(db: f64) -> u8 {
        let t = (db - Self::DB_MIN) / (Self::DB_MAX - Self::DB_MIN);
        (t * 255.0).round().clamp(0.0, 255.0) as u8
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    pub role: Role,
    #[serde(default)]
    pub end: TurnEnd,
    /// Thought blocks (chain of thought), placed before the contents.
    #[serde(default)]
    pub thoughts: Vec<Content>,
    #[serde(default)]
    pub contents: Vec<Content>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Conversation {
    turns: Vec<Turn>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    text: String,
}

/// Encodes inputs into shard entries.
pub struct Encoder {
    /// Roles whose tokens carry a loss.
    pub loss_roles: Vec<Role>,
}

impl Encoder {
    /// `loss_roles`: comma-separated role names (`system`, `self`,
    /// `other`); `None` trains on every role.
    pub fn new(loss_roles: Option<&str>) -> Result<Encoder, String> {
        let roles = loss_roles.unwrap_or("system,self,other");
        let loss_roles = roles
            .split(',')
            .map(|r| Role::parse(r.trim()).ok_or_else(|| format!("unknown role {:?} (system, self, other)", r)))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Encoder { loss_roles })
    }

    /// The tokens (and payloads) of one content block, without its
    /// delimiters.
    pub fn content(c: &Content, loss: bool, out: &mut Encoded) -> Result<(), String> {
        let bytes = match (&c.text, &c.base64) {
            (Some(t), None) if c.kind == "data" => t.as_bytes().to_vec(),
            (None, Some(b)) => Base64::decode(b)?,
            (Some(_), None) => return Err(format!("{} content needs \"base64\", not \"text\"", c.kind)),
            _ => return Err("content needs exactly one of \"text\" (data only) or \"base64\"".into()),
        };
        let fields = (c.width, c.height, c.sample_rate);
        match c.kind.as_str() {
            "data" if fields == (None, None, None) => {
                out.entries.extend(bytes.iter().map(|&b| Entry::new(Tokens::data(b), loss)));
                Ok(())
            }
            "visual" => match fields {
                (Some(w), Some(h), None) => MediaEncoding::image(&bytes, w, h, out),
                _ => Err("visual content needs \"width\" and \"height\" (and no \"sample_rate\")".into()),
            },
            "audio" => match fields {
                (None, None, Some(r)) => MediaEncoding::audio(&bytes, r, out),
                _ => Err("audio content needs \"sample_rate\" (and no \"width\" or \"height\")".into()),
            },
            "data" => Err("data content takes no \"width\", \"height\" or \"sample_rate\"".into()),
            k => Err(format!("unknown content type {:?} (data, visual, audio)", k)),
        }
    }

    /// `start content end` for one content block.
    fn block(c: &Content, start: System, end: System, loss: bool, out: &mut Encoded) -> Result<(), String> {
        out.entries.push(Entry::new(Tokens::system(start), loss));
        Self::content(c, loss, out)?;
        out.entries.push(Entry::new(Tokens::system(end), loss));
        Ok(())
    }

    pub fn conversation(&self, turns: &[Turn], out: &mut Encoded) -> Result<(), String> {
        for turn in turns {
            let loss = self.loss_roles.contains(&turn.role);
            out.entries.push(Entry::new(Tokens::system(System::TurnStart), loss));
            out.entries.push(Entry::new(turn.role.token(), loss));
            for c in &turn.thoughts {
                Self::block(c, System::ThoughtStart, System::ThoughtEnd, loss, out)?;
            }
            for c in &turn.contents {
                Self::block(c, System::ContentStart, System::ContentEnd, loss, out)?;
            }
            let end = match turn.end {
                TurnEnd::Normal => System::TurnEnd,
                TurnEnd::Interrupt => System::TurnEndInterrupt,
            };
            out.entries.push(Entry::new(Tokens::system(end), loss));
        }
        Ok(())
    }
}

impl crate::arch::Encoder for Encoder {
    fn document(&self, bytes: &[u8], out: &mut Vec<Entry>) {
        out.push(Entry::new(Tokens::system(System::ContentStart), true));
        out.extend(bytes.iter().map(|&b| Entry::new(Tokens::data(b), true)));
        out.push(Entry::new(Tokens::system(System::ContentEnd), true));
    }

    fn record(&self, line: &str, out: &mut Encoded) -> Result<(), String> {
        // The kind of record is decided by its key, so that errors inside a
        // record are reported precisely.
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        if v.get("turns").is_some() {
            let c: Conversation = serde_json::from_value(v).map_err(|e| format!("conversation: {}", e))?;
            self.conversation(&c.turns, out)
        } else if v.get("text").is_some() {
            let d: Document = serde_json::from_value(v).map_err(|e| format!("document: {}", e))?;
            self.document(d.text.as_bytes(), &mut out.entries);
            Ok(())
        } else {
            Err("a record needs a \"turns\" (conversation) or \"text\" (document) field".into())
        }
    }

    fn text_prompt(&self, bytes: &[u8]) -> Vec<Token> {
        // An open content block: the model continues the bytes.
        let mut t = vec![Tokens::system(System::ContentStart)];
        t.extend(bytes.iter().map(|&b| Tokens::data(b)));
        t
    }

    fn chat_prompt(&self, text: &str) -> Vec<Token> {
        let s = Tokens::system;
        let mut t = vec![s(System::TurnStart), s(System::TurnRoleOther), s(System::ContentStart)];
        t.extend(text.bytes().map(Tokens::data));
        t.extend([s(System::ContentEnd), s(System::TurnEnd), s(System::TurnStart), s(System::TurnRoleSelf)]);
        t
    }

    fn reply_prompt(&self, record: &str, out: &mut Encoded) -> Result<(), String> {
        let v: serde_json::Value = serde_json::from_str(record).map_err(|e| e.to_string())?;
        if v.get("turns").is_none() {
            return Err("a conversation needs a \"turns\" field".into());
        }
        self.record(record, out)?;
        out.entries.push(Entry::new(Tokens::system(System::TurnStart), false));
        out.entries.push(Entry::new(Role::Myself.token(), false));
        Ok(())
    }

    fn parse_reply(&self, tokens: &[Token]) -> Reply {
        let mut reply = Reply { thoughts: Vec::new(), contents: Vec::new(), end: ReplyEnd::Unfinished };
        // The block being read: thought or content, and its bytes.
        let mut open: Option<(bool, Vec<u8>)> = None;
        for &t in tokens {
            match TokenType::of(t) {
                TokenType::Data => {
                    if let Some((_, b)) = &mut open {
                        b.push(vocab().value(t) as u8);
                    }
                }
                TokenType::System => match Tokens::as_system(t) {
                    Some(System::ThoughtStart) => open = Some((true, Vec::new())),
                    Some(System::ContentStart) => open = Some((false, Vec::new())),
                    Some(System::ThoughtEnd | System::ContentEnd) => {
                        if let Some((thought, b)) = open.take() {
                            if thought { reply.thoughts.push(b) } else { reply.contents.push(b) }
                        }
                    }
                    Some(System::TurnEnd) => {
                        reply.end = ReplyEnd::Normal;
                        break;
                    }
                    Some(System::TurnEndInterrupt) => {
                        reply.end = ReplyEnd::Interrupt;
                        break;
                    }
                    _ => {}
                },
                TokenType::Media => {}
            }
        }
        // A block cut off by the end of generation is kept as it is.
        if let Some((thought, b)) = open {
            if thought { reply.thoughts.push(b) } else { reply.contents.push(b) }
        }
        reply
    }

    fn chat_stop(&self) -> Vec<Token> {
        vec![Tokens::system(System::TurnEnd), Tokens::system(System::TurnEndInterrupt)]
    }

    fn text_byte(&self, t: Token) -> Option<u8> {
        (TokenType::of(t) == TokenType::Data).then(|| vocab().value(t) as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Encoder as _;
    use crate::util::Base64;

    fn tokens(out: &Encoded) -> Vec<Token> {
        out.entries.iter().map(|e| vocab().token(e.id()).unwrap()).collect()
    }

    fn record(enc: &Encoder, line: &str) -> Result<Encoded, String> {
        let mut out = Encoded::default();
        enc.record(line, &mut out).map(|_| out)
    }

    #[test]
    fn conversation_grammar_and_loss() {
        let enc = Encoder::new(Some("self")).unwrap();
        let out = record(
            &enc,
            r#"{"turns":[{"role":"other","contents":[{"type":"data","text":"hi"}]},{"role":"self","end":"interrupt","contents":[{"type":"data","base64":"AP8="}]}]}"#,
        )
        .unwrap();
        let s = Tokens::system;
        assert_eq!(
            tokens(&out),
            vec![
                s(System::TurnStart),
                s(System::TurnRoleOther),
                s(System::ContentStart),
                Tokens::data(b'h'),
                Tokens::data(b'i'),
                s(System::ContentEnd),
                s(System::TurnEnd),
                s(System::TurnStart),
                s(System::TurnRoleSelf),
                s(System::ContentStart),
                Tokens::data(0),
                Tokens::data(255),
                s(System::ContentEnd),
                s(System::TurnEndInterrupt),
            ]
        );
        assert!(out.entries[..7].iter().all(|e| !e.loss()));
        assert!(out.entries[7..].iter().all(|e| e.loss()));
        assert!(out.media.is_empty());
    }

    #[test]
    fn thoughts_come_before_contents() {
        let enc = Encoder::new(None).unwrap();
        let out = record(
            &enc,
            r#"{"turns":[{"role":"self","thoughts":[{"type":"data","text":"a"}],"contents":[{"type":"data","text":"b"}]}]}"#,
        )
        .unwrap();
        let s = Tokens::system;
        assert_eq!(
            tokens(&out),
            vec![
                s(System::TurnStart),
                s(System::TurnRoleSelf),
                s(System::ThoughtStart),
                Tokens::data(b'a'),
                s(System::ThoughtEnd),
                s(System::ContentStart),
                Tokens::data(b'b'),
                s(System::ContentEnd),
                s(System::TurnEnd),
            ]
        );
        assert!(out.entries.iter().all(|e| e.loss()));
    }

    #[test]
    fn images_become_blocks_in_raster_order() {
        let enc = Encoder::new(None).unwrap();
        let (w, h) = (16, 8);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        let line = format!(
            r#"{{"turns":[{{"role":"other","contents":[{{"type":"visual","width":{},"height":{},"base64":"{}"}}]}}]}}"#,
            w,
            h,
            Base64::encode(&rgb)
        );
        let out = record(&enc, &line).unwrap();
        let t = tokens(&out);
        assert_eq!(t[3], Tokens::media(Media::VisualRow));
        assert_eq!(t[4], Tokens::media(Media::Visual));
        assert_eq!(t[5], Tokens::system(System::ContentEnd));
        // Media tokens are input only, whatever the role's loss.
        assert!(!out.entries[3].loss() && !out.entries[4].loss() && out.entries[2].loss());
        assert_eq!(out.media.iter().map(|m| m.index).collect::<Vec<_>>(), vec![3, 4]);
        // The second block: pixels x 8..16 of every row.
        let second = &out.media[1].values;
        assert_eq!(second.len(), Media::Visual.payload());
        for y in 0..8 {
            for x in 0..8 {
                for c in 0..3 {
                    assert_eq!(second[(y * 8 + x) * 3 + c], rgb[(y * w + 8 + x) * 3 + c]);
                }
            }
        }
        // A second row of blocks starts with VisualRow again.
        let tall = format!(
            r#"{{"turns":[{{"role":"other","contents":[{{"type":"visual","width":8,"height":16,"base64":"{}"}}]}}]}}"#,
            Base64::encode(&vec![0u8; 8 * 16 * 3])
        );
        let t = tokens(&record(&enc, &tall).unwrap());
        assert_eq!(t[3..5], [Tokens::media(Media::VisualRow), Tokens::media(Media::VisualRow)]);
    }

    #[test]
    fn audio_becomes_tokens_of_two_spectrogram_frames() {
        let enc = Encoder::new(None).unwrap();
        // 0.1 s of a 1 kHz tone: 10 frames, 5 tokens.
        let pcm: Vec<u8> = (0..1600)
            .flat_map(|i| {
                let v = (0.5 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 16000.0).sin() * 32767.0) as i16;
                v.to_le_bytes()
            })
            .collect();
        let line = format!(
            r#"{{"turns":[{{"role":"other","contents":[{{"type":"audio","sample_rate":16000,"base64":"{}"}}]}}]}}"#,
            Base64::encode(&pcm)
        );
        let out = record(&enc, &line).unwrap();
        assert_eq!(out.media.len(), 5);
        assert!(out.media.iter().all(|m| m.values.len() == Media::Audio.payload()));
        let t = tokens(&out);
        assert!(t[3..8].iter().all(|&x| x == Tokens::media(Media::Audio)));
        // The tone is loud in some band, silence would be 0.
        assert!(out.media[2].values.iter().any(|&v| v > 200));
        assert_eq!(MediaEncoding::quantize_db(-100.0), 0);
        assert_eq!(MediaEncoding::quantize_db(50.0), 255);
        assert_eq!(MediaEncoding::quantize_db(-1000.0), 0);
        // One sample still makes one token (padded with silence).
        let short = r#"{"turns":[{"role":"other","contents":[{"type":"audio","sample_rate":16000,"base64":"AAA="}]}]}"#;
        let out = record(&enc, short).unwrap();
        assert_eq!(out.media.len(), 1);
        assert!(out.media[0].values.iter().all(|&v| v == 0));
    }

    #[test]
    fn document_record() {
        let enc = Encoder::new(Some("other")).unwrap();
        let out = record(&enc, r#"{"text":"é"}"#).unwrap();
        assert_eq!(
            tokens(&out),
            vec![
                Tokens::system(System::ContentStart),
                Tokens::data(0xc3),
                Tokens::data(0xa9),
                Tokens::system(System::ContentEnd)
            ]
        );
        assert!(out.entries.iter().all(|e| e.loss()));
    }

    #[test]
    fn rejects_bad_content() {
        let enc = Encoder::new(None).unwrap();
        let bad = |c: &str| {
            let line = format!(r#"{{"turns":[{{"role":"self","contents":[{}]}}]}}"#, c);
            record(&enc, &line).is_err()
        };
        assert!(bad(r#"{"type":"audio","text":"x"}"#));
        assert!(bad(r#"{"type":"system","base64":""}"#));
        assert!(bad(r#"{"type":"visual","width":8,"base64":""}"#));
        assert!(bad(r#"{"type":"visual","width":4,"height":4,"base64":"AAAA"}"#), "not a multiple of 8");
        assert!(bad(r#"{"type":"visual","width":8,"height":8,"base64":"AAAA"}"#), "too few pixels");
        assert!(bad(r#"{"type":"audio","sample_rate":44100,"base64":"AAA="}"#), "other sample rates");
        assert!(bad(r#"{"type":"audio","sample_rate":16000,"base64":"AA=="}"#), "odd byte count");
        assert!(bad(r#"{"type":"data","text":"x","width":8}"#));
        assert!(record(&enc, r#"{"turns":[{"role":"me","contents":[]}]}"#).is_err());
        assert!(record(&enc, r#"{"turns":[{"role":"self","thought":[]}]}"#).is_err());
        assert!(Encoder::new(Some("self,nobody")).is_err());
        // Errors name the problem instead of a generic "no variant matched".
        let e = record(&enc, r#"{"turns":[{"role":"me","contents":[]}]}"#).unwrap_err();
        assert!(e.contains("me"), "{}", e);
        assert!(record(&enc, r#"{"other":1}"#).is_err());
    }

    #[test]
    fn chat_prompt_ends_at_the_reply() {
        let enc = Encoder::new(None).unwrap();
        let p = enc.chat_prompt("x");
        assert_eq!(p.last(), Some(&Tokens::system(System::TurnRoleSelf)));
        assert_eq!(enc.text_byte(Tokens::data(b'x')), Some(b'x'));
        assert_eq!(enc.text_byte(Tokens::media(Media::Audio)), None);
    }
}
