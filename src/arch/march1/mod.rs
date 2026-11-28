//! MArch 1, the architecture of the Michi 1 series.
//!
//! - [`tokens`]: the 269-token vocabulary.
//! - [`encode`]: how documents and conversations become tokens.
//! - [`config`]: model configuration and presets.
//! - [`grow`]: growing a trained model into a larger configuration.
//! - [`model`], [`stack`], [`params`]: the patch-hierarchy model with a
//!   mixture of experts in the global stack.

pub mod config;
pub mod encode;
pub mod grow;
pub mod model;
pub mod params;
pub mod stack;
pub mod tokens;

pub use config::{Config, MoeConfig, StackConfig};
pub use model::Model;
pub use tokens::{System, TokenType, Tokens};
