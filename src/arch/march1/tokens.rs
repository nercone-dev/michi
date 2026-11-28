//! MArch 1 tokens.
//!
//! 269 tokens in three classes, numbered in this order:
//!
//! | ids      | class  | meaning                                     |
//! |----------|--------|---------------------------------------------|
//! | 0..10    | system | turn, content and thought structure ([`System`]) |
//! | 10..266  | data   | one byte of data (text is usually UTF-8)    |
//! | 266..269 | media  | a block of image pixels or of audio ([`Media`]); input only |
//!
//! A media token carries a payload ([`crate::data::media`]) of
//! [`Media::payload`] values, which the model projects into its input. One
//! token therefore stands for an 8x8 block of RGB pixels or 20 ms of audio,
//! instead of one byte.

use std::sync::LazyLock;

use crate::arch::vocab::{ClassDef, Token, Vocab};

/// System tokens, in id order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum System {
    TurnStart = 0,
    TurnEnd = 1,
    TurnEndInterrupt = 2,
    TurnRoleSystem = 3,
    TurnRoleSelf = 4,
    TurnRoleOther = 5,
    ContentStart = 6,
    ContentEnd = 7,
    ThoughtStart = 8,
    ThoughtEnd = 9,
}

impl System {
    pub const ALL: [System; 10] = [
        System::TurnStart,
        System::TurnEnd,
        System::TurnEndInterrupt,
        System::TurnRoleSystem,
        System::TurnRoleSelf,
        System::TurnRoleOther,
        System::ContentStart,
        System::ContentEnd,
        System::ThoughtStart,
        System::ThoughtEnd,
    ];

    /// Names in id order (the names of the `system` class).
    pub const NAMES: [&'static str; 10] = [
        "TurnStart",
        "TurnEnd",
        "TurnEndInterrupt",
        "TurnRoleSystem",
        "TurnRoleSelf",
        "TurnRoleOther",
        "ContentStart",
        "ContentEnd",
        "ThoughtStart",
        "ThoughtEnd",
    ];

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// Media tokens, in id order. Their payloads are described in
/// [`super::encode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Media {
    /// An 8x8 block of RGB pixels.
    Visual = 0,
    /// An 8x8 block of RGB pixels that starts a row of blocks.
    VisualRow = 1,
    /// 20 ms of audio: two frames of a 64-band log-mel spectrogram.
    Audio = 2,
}

impl Media {
    pub const ALL: [Media; 3] = [Media::Visual, Media::VisualRow, Media::Audio];

    pub const NAMES: [&'static str; 3] = ["Visual", "VisualRow", "Audio"];

    /// Payload values (bytes) of a token of this kind.
    pub fn payload(self) -> usize {
        match self {
            Media::Visual | Media::VisualRow => 8 * 8 * 3,
            Media::Audio => 2 * 64,
        }
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// The token classes of MArch 1, in id order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TokenType {
    System = 0,
    Data = 1,
    Media = 2,
}

impl TokenType {
    pub const ALL: [TokenType; 3] = [TokenType::System, TokenType::Data, TokenType::Media];

    pub fn name(self) -> &'static str {
        vocab().classes()[self as usize].name
    }

    pub fn parse(s: &str) -> Option<TokenType> {
        Self::ALL.into_iter().find(|t| t.name() == s)
    }

    pub fn of(t: Token) -> TokenType {
        Self::ALL[vocab().class_of(t)]
    }
}

static VOCAB: LazyLock<Vocab> = LazyLock::new(|| {
    Vocab::new(&[
        ClassDef::Named("system", &System::NAMES),
        ClassDef::Bytes("data"),
        ClassDef::Named("media", &Media::NAMES),
    ])
});

/// The MArch 1 vocabulary.
pub fn vocab() -> &'static Vocab {
    &VOCAB
}

/// Constructors of MArch 1 tokens.
pub struct Tokens;

impl Tokens {
    /// Token `value` of type `ty`, or `None` when out of range (as in
    /// `Tokens::typed(byte as i64, TokenType::Data)`).
    pub fn typed(value: i64, ty: TokenType) -> Option<Token> {
        vocab().typed(ty as usize, value)
    }

    pub fn system(s: System) -> Token {
        vocab().typed(TokenType::System as usize, s as i64).unwrap()
    }

    pub fn data(byte: u8) -> Token {
        vocab().typed(TokenType::Data as usize, byte as i64).unwrap()
    }

    pub fn media(m: Media) -> Token {
        vocab().typed(TokenType::Media as usize, m as i64).unwrap()
    }

    pub fn as_system(t: Token) -> Option<System> {
        (TokenType::of(t) == TokenType::System).then(|| System::ALL[vocab().value(t) as usize])
    }

    pub fn as_media(t: Token) -> Option<Media> {
        (TokenType::of(t) == TokenType::Media).then(|| Media::ALL[vocab().value(t) as usize])
    }

    /// Payload length of the token with id `id`, if it is a media token.
    pub fn payload_of(id: u16) -> Option<usize> {
        vocab().token(id).and_then(Self::as_media).map(Media::payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout() {
        let v = vocab();
        assert_eq!(v.size(), 269);
        let bases: Vec<(u16, u16)> = v.classes().iter().map(|c| (c.base, c.count)).collect();
        assert_eq!(bases, vec![(0, 10), (10, 256), (266, 3)]);
        for s in System::ALL {
            assert_eq!(Tokens::system(s).id(), s as u16);
            assert_eq!(Tokens::as_system(Tokens::system(s)), Some(s));
            assert_eq!(v.named(s.name()), Some(Tokens::system(s)));
        }
        assert_eq!(Tokens::system(System::ThoughtStart).id(), 8);
        assert_eq!(Tokens::system(System::ThoughtEnd).id(), 9);
        assert_eq!(Tokens::data(0).id(), 10);
        for m in Media::ALL {
            assert_eq!(Tokens::media(m).id(), 266 + m as u16);
            assert_eq!(Tokens::as_media(Tokens::media(m)), Some(m));
            assert_eq!(v.named(m.name()), Some(Tokens::media(m)));
            assert_eq!(Tokens::payload_of(266 + m as u16), Some(m.payload()));
        }
        assert_eq!(Tokens::payload_of(Tokens::data(0).id()), None);
        assert_eq!(Tokens::payload_of(269), None);
    }

    #[test]
    fn typed_round_trips() {
        for t in TokenType::ALL {
            let count = vocab().classes()[t as usize].count as i64;
            for v in 0..count {
                let tok = Tokens::typed(v, t).unwrap();
                assert_eq!(TokenType::of(tok), t);
                assert_eq!(vocab().value(tok) as i64, v);
            }
            assert!(Tokens::typed(-1, t).is_none());
            assert!(Tokens::typed(count, t).is_none());
        }
    }
}
