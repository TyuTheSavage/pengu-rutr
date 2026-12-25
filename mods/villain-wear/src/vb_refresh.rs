//! Vertex-buffer refresh shim for PengVIn.
//!
//! PengVIn is told of every Villain Wear write by `mem::write_bytes` (the host's title-write notice,
//! which stages the bytes for the card's copy of placed chunks), so no separate refresh is needed.

pub fn refresh(_addr: usize, _len: usize) -> bool {
    true
}
