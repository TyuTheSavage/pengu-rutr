use super::checks;
use super::{CallSite, Function};

#[derive(Debug, Clone, Copy)]
pub struct Bvh {
    /// Call at `0x5b1a71a` (rcx = size, rax = block, never null).
    pub backing_call: CallSite,
    /// Call at `0x5b1a79d` on a resize (rcx = old block).
    pub free_call: CallSite,
    /// Call at `0x2483991` in teardown `0x2482c70` (rcx = block from global `0x75a47e8`).
    pub teardown_call: CallSite,
    /// `0x56abf90` `xmem_alloc_wc_256_or_break`; other callers exist, so ours calls it by address.
    pub backing: Function,
    /// `0xbfafa0`, a jump to `0xbfafb0`.
    pub free: Function,
}

checks! { Bvh { backing_call, free_call, teardown_call, backing, free } }
