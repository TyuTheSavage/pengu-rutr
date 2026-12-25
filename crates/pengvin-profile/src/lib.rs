#![warn(clippy::undocumented_unsafe_blocks)]

#[cfg(any(feature = "read", feature = "record"))]
pub mod format;
pub mod lines;
#[cfg(any(feature = "read", feature = "record"))]
pub mod names;
#[cfg(feature = "read")]
pub mod read;
#[cfg(feature = "record")]
pub mod record;
#[cfg(any(feature = "read", feature = "record"))]
pub mod schema;
pub mod symbols;
pub mod unwind;

pub const EXTENSION: &str = "pvprof";
