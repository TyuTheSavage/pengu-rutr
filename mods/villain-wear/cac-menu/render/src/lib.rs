//! Renderer foundation. Everything here is plain Rust with no Windows or title calls, so the parts that must
//! never go wrong (who may write a buffer, what the GPU may still read, when the title's input is ours) are
//! tested on the host. The DLL wires these to Direct3D 12 and to the title's input imports.
//!
//! ```text
//!   UI thread                         Present thread (any thread the title presents on)
//!   App::frame -> Canvas              Reader::acquire -> Frame (premultiplied, exact size, dirty set)
//!        |  premultiply + tile diff        |  upload dirty rects -> texture -> one quad
//!        v                                 v
//!   Writer::publish  ---- triple buffer (lock-free, never blocks either side) ----> Reader
//!        ^                                 |
//!        '---- Shared.target size (backbuffer) <---- renderer reports size on Present / ResizeBuffers
//!
//!   Focus (Game | Studio) decides, per intercepted input call, pass-through or swallow; Game owns by default.
//! ```

pub mod cursor;
pub mod dirty;
pub mod focus;
pub mod premul;
pub mod triple;

pub use dirty::{DirtySet, Rect, TileDiff, MAX_RECTS};
pub use focus::{Call, Focus, Owner, Verdict};
pub use triple::{channel, Frame, Reader, Shared, Writer};
