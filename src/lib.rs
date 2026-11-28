//! Michi: training, evaluation and inference of Michi models.
//!
//! Architectures (vocabulary, encoding, model) live in [`arch`]; everything
//! else works with any of them.

pub mod arch;
pub mod backend;
pub mod bench;
pub mod chat;
pub mod checkpoint;
pub mod config;
pub mod contrastive;
pub mod data;
pub mod dsp;
pub mod embed;
pub mod eval;
pub mod generate;
pub mod optim;
pub mod train;
pub mod util;
pub mod worker;
