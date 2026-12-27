//! The calls table (ABI v1.9): one mod's calls on the in-game phone, served by [`crate::phone`].

use std::sync::Arc;

use pengvin_mod::calls::{
    CALL_ANSWERED, CALL_DECLINED, CALL_HUNG_UP, CALL_MISSED, CALL_OVER, CALL_REFUSED, CALL_RINGS, CallDesc, CallsApi,
};

use super::callbacks::{Callbacks, HookKind};
use super::phone::{face, name};
use super::{mod_ctx, natives};
use crate::phone::{self, Asked, CallNews};

// A grown struct needs a read of only the fields a mod's `size` covers.
const _: () = assert!(size_of::<CallDesc>() == CallDesc::SIZE_V1_9 as usize);

/// Who a mod's call is with: its callback, copied out of its description.
struct Ffi {
    calls: Arc<Callbacks>,
    on_news: Option<unsafe extern "C" fn(usize, u32, u32)>,
    user: usize,
}

impl phone::Caller for Ffi {
    fn news(&self, id: u32, news: CallNews) {
        let news = match news {
            CallNews::Rings => CALL_RINGS,
            CallNews::Answered => CALL_ANSWERED,
            CallNews::HungUp => CALL_HUNG_UP,
            CallNews::Declined => CALL_DECLINED,
            CallNews::Missed => CALL_MISSED,
            CallNews::Over => CALL_OVER,
            CallNews::Refused => CALL_REFUSED,
        };
        // A call ends once, whoever is first to say so.
        if news >= CALL_HUNG_UP && !self.calls.remove(HookKind::Call, id.into()) {
            return;
        }
        let Some(on_news) = self.on_news else { return };
        if let Some(_call) = self.calls.enter() {
            // SAFETY: the mod's callback, with its own `user`.
            natives::as_script_thread(|| unsafe { on_news(self.user, id, news) });
        }
    }
}

pub(super) fn api(ctx: usize) -> CallsApi {
    CallsApi { ctx, start, end }
}

/// Ends every call of the mod's, and refuses it new ones.
pub(super) fn close_owner(calls: &Callbacks) {
    for id in calls.close(HookKind::Call) {
        phone::drop_call(id as u32);
    }
}

unsafe extern "C" fn start(ctx: usize, call: *const CallDesc) -> u32 {
    // SAFETY: the table's `ctx`.
    let Some(c) = (unsafe { mod_ctx(ctx) }) else { return 0 };
    // SAFETY: the mod lends a table that starts with its `size`, for this call only.
    if call.is_null() || unsafe { call.cast::<u32>().read_unaligned() } < CallDesc::SIZE_V1_9 {
        return 0;
    }
    // SAFETY: `size` says the v1.9 fields are there; they are copied before returning.
    let call = unsafe { call.read_unaligned() };
    if call.flags & !CallDesc::DIALS != 0 {
        return 0;
    }
    // SAFETY: as above.
    let Some(name) = (unsafe { name(call.name) }) else { return 0 };
    // SAFETY: as above.
    let face = unsafe { face(call.title_picture, call.picture, (call.picture_width, call.picture_height)) };
    let Some(face) = face else { return 0 };
    let asked = Asked { name, face, dials: call.flags & CallDesc::DIALS != 0 };
    let caller = Arc::new(Ffi { calls: c.calls.clone(), on_news: call.on_news, user: call.user });
    let start = || phone::call(asked, caller).map_or(0, u64::from);
    c.calls.register(HookKind::Call, start) as u32
}

unsafe extern "C" fn end(ctx: usize, id: u32) -> bool {
    // SAFETY: the table's `ctx`.
    unsafe { mod_ctx(ctx) }.is_some_and(|c| c.calls.owns(HookKind::Call, id.into())) && phone::end_call(id)
}
