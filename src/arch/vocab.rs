//! Token vocabularies, defined as a sequence of token classes.
//!
//! An architecture lists its classes in id order; each class is either a
//! set of named tokens (control tokens) or 256 byte-valued tokens. Ids are
//! assigned consecutively, so a vocabulary is fully described by its class
//! list.

use std::fmt;

/// A token id of some vocabulary. Obtain tokens through [`Vocab`], which
/// checks the range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Token(u16);

impl Token {
    pub const fn id(self) -> u16 {
        self.0
    }
}

/// How a class is defined.
#[derive(Clone, Copy, Debug)]
pub enum ClassDef {
    /// Named tokens, in id order.
    Named(&'static str, &'static [&'static str]),
    /// 256 tokens whose values are the byte values 0..=255.
    Bytes(&'static str),
}

/// One class of a vocabulary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenClass {
    pub name: &'static str,
    /// First id of the class.
    pub base: u16,
    pub count: u16,
    /// Token names for a named class; empty for a byte class.
    pub names: &'static [&'static str],
}

impl TokenClass {
    pub fn is_bytes(&self) -> bool {
        self.names.is_empty()
    }
}

/// A vocabulary: classes with consecutive id ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vocab {
    classes: Vec<TokenClass>,
    size: usize,
}

impl Vocab {
    /// Largest supported vocabulary (ids must fit in 15 bits; see the shard
    /// format).
    pub const MAX_SIZE: usize = 1 << 15;

    pub fn new(defs: &[ClassDef]) -> Vocab {
        let mut classes = Vec::with_capacity(defs.len());
        let mut base = 0usize;
        for d in defs {
            let (name, count, names) = match *d {
                ClassDef::Named(name, names) => (name, names.len(), names),
                ClassDef::Bytes(name) => (name, 256, &[][..]),
            };
            assert!(count > 0, "token class {} is empty", name);
            assert!(classes.iter().all(|c: &TokenClass| c.name != name), "duplicate token class {}", name);
            classes.push(TokenClass { name, base: base as u16, count: count as u16, names });
            base += count;
        }
        assert!(base <= Self::MAX_SIZE, "vocabulary of {} tokens is too large", base);
        Vocab { classes, size: base }
    }

    /// Number of tokens.
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn classes(&self) -> &[TokenClass] {
        &self.classes
    }

    /// The token with id `id`, if it is in range.
    pub fn token(&self, id: u16) -> Option<Token> {
        ((id as usize) < self.size).then_some(Token(id))
    }

    /// Index of the class named `name`.
    pub fn class_index(&self, name: &str) -> Option<usize> {
        self.classes.iter().position(|c| c.name == name)
    }

    /// Token `value` of class `class` (an index into [`Self::classes`]).
    pub fn typed(&self, class: usize, value: i64) -> Option<Token> {
        let c = self.classes.get(class)?;
        (0..c.count as i64).contains(&value).then(|| Token(c.base + value as u16))
    }

    /// The named token `name` (searching all named classes).
    pub fn named(&self, name: &str) -> Option<Token> {
        self.classes.iter().find_map(|c| c.names.iter().position(|n| *n == name).map(|i| Token(c.base + i as u16)))
    }

    /// Index of the class of `t`.
    pub fn class_of(&self, t: Token) -> usize {
        self.classes.iter().rposition(|c| c.base <= t.0).expect("token outside the vocabulary")
    }

    /// Value of `t` within its class.
    pub fn value(&self, t: Token) -> u16 {
        t.0 - self.classes[self.class_of(t)].base
    }

    /// `<Name>` for named tokens, `<class:value>` for byte tokens.
    pub fn display(&self, t: Token) -> String {
        let c = &self.classes[self.class_of(t)];
        let v = t.0 - c.base;
        if c.is_bytes() { format!("<{}:{}>", c.name, v) } else { format!("<{}>", c.names[v as usize]) }
    }
}

impl fmt::Display for Vocab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for c in &self.classes {
            writeln!(f, "{:>5}..{:<5} {} ({} tokens)", c.base, c.base as usize + c.count as usize, c.name, c.count)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_consecutive_and_round_trip() {
        let v = Vocab::new(&[ClassDef::Named("ctl", &["A", "B", "C"]), ClassDef::Bytes("x"), ClassDef::Bytes("y")]);
        assert_eq!(v.size(), 3 + 256 + 256);
        assert_eq!(v.named("C").unwrap().id(), 2);
        assert_eq!(v.typed(1, 0).unwrap().id(), 3);
        assert_eq!(v.typed(2, 255).unwrap().id(), 3 + 256 + 255);
        assert!(v.typed(1, 256).is_none() && v.typed(1, -1).is_none() && v.typed(3, 0).is_none());
        for id in 0..v.size() as u16 {
            let t = v.token(id).unwrap();
            let c = v.class_of(t);
            assert_eq!(v.typed(c, v.value(t) as i64), Some(t));
        }
        assert!(v.token(v.size() as u16).is_none());
        assert_eq!(v.display(v.named("B").unwrap()), "<B>");
        assert_eq!(v.display(v.typed(2, 7).unwrap()), "<y:7>");
    }
}
