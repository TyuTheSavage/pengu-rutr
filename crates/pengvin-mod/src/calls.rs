//! ABI v1.9 `calls`: calls to and from the player on the in-game phone.
//!
//! A call is the title's own: its ringtone, its screen and its buttons, with the mod's name and
//! picture. One is on the phone at a time and the others wait, the title's first; all wait while the
//! player has the phone out. The line of an answered call stays open and silent until the player hangs
//! up or the mod ends it: what is said is for the mod to play.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crate::Utf8;

/// The phone rings, or dials.
pub const CALL_RINGS: u32 = 1;
/// It was answered. A call the player's phone dials is, by itself, after a few seconds.
pub const CALL_ANSWERED: u32 = 2;
/// The player hung up. This and every one below is the end of the call, and the last it hears.
pub const CALL_HUNG_UP: u32 = 3;
/// The player declined it.
pub const CALL_DECLINED: u32 = 4;
/// The player let it ring until the title gave up, after about 17 seconds.
pub const CALL_MISSED: u32 = 5;
/// The mod ended it, or the title did: with another save it forgets its calls.
pub const CALL_OVER: u32 = 6;
/// The title takes no calls from mods.
pub const CALL_REFUSED: u32 = 7;

/// A call as `start` takes it; laid out as `pengvin_call_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CallDesc {
    /// `size_of::<CallDesc>()`.
    pub size: u32,
    /// [`CallDesc::DIALS`].
    pub flags: u32,
    /// Who it is with, 1 to 128 bytes.
    pub name: Utf8,
    /// `picture_width * picture_height` RGBA pixels, each side at most [`crate::phone::ICON_MOST`];
    /// or null. A round part of it is shown, as of the title's own contacts; best is a square one.
    pub picture: *const u8,
    pub picture_width: u32,
    pub picture_height: u32,
    /// The key of a picture in the title's store to show in place of `picture`, or 0. Without either
    /// it is the title's for somebody unknown.
    pub title_picture: u64,
    /// One `CALL_*`, on the title's script thread; it must return at once.
    pub on_news: Option<unsafe extern "C" fn(user: usize, id: u32, news: u32)>,
    pub user: usize,
}

impl CallDesc {
    /// The `size` of a v1.9 call: the smallest a host accepts, whatever this struct grows to.
    pub const SIZE_V1_9: u32 = 64;
    /// The player's phone dials instead of ringing.
    pub const DIALS: u32 = 1;
}

/// Raw C-ABI v1.9 table; laid out as `pengvin_calls_api_t`. Any thread.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CallsApi {
    pub ctx: usize,
    /// Has the phone ring or dial. Everything is copied. The call's id, never another's in this run;
    /// or 0 if refused: a bad `size`, flag, name or picture, 8 calls already, 65536 names in this
    /// run or 128 pictures no app has from every mod together, or a phone not made ready with
    /// `phone.prepare` or an app while the mod loaded.
    pub start: unsafe extern "C" fn(ctx: usize, call: *const CallDesc) -> u32,
    /// Hangs up one of this mod's calls, or takes it back before it is answered; `on_news` tells
    /// when it is over. False when it is over or ends already. All end when the mod shuts down.
    pub end: unsafe extern "C" fn(ctx: usize, id: u32) -> bool,
}

impl CallsApi {
    /// A table whose calls all refuse; hosts fill the real one.
    pub fn unsupported(ctx: usize) -> Self {
        unsafe extern "C" fn start(_: usize, _: *const CallDesc) -> u32 {
            0
        }
        unsafe extern "C" fn end(_: usize, _: u32) -> bool {
            false
        }
        Self { ctx, start, end }
    }
}

/// Who a call of a Rust mod is with. Called on the title's script thread; it must return at once.
pub trait Caller: Send + Sync + 'static {
    /// One `CALL_*`.
    fn news(&self, _id: u32, _news: u32) {}
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Call<'a> {
    pub name: &'a str,
    /// The picture's width, height and RGBA pixels.
    pub picture: Option<(u32, u32, &'a [u8])>,
    /// See [`CallDesc::title_picture`].
    pub title_picture: u64,
    /// [`CallDesc::DIALS`].
    pub flags: u32,
}

/// Safe handle over [`CallsApi`].
#[derive(Clone, Copy)]
pub struct Calls<'a> {
    pub(crate) api: &'a CallsApi,
}

unsafe extern "C" fn news<C: Caller>(user: usize, id: u32, news: u32) {
    // SAFETY: `Calls::start` leaked a `C` there.
    let caller = unsafe { &*(user as *const C) };
    let _ = catch_unwind(AssertUnwindSafe(|| caller.news(id, news)));
}

impl Calls<'_> {
    /// Has the phone ring or dial; the call's id. `caller` is kept until the title closes. See
    /// [`CallsApi::start`].
    pub fn start<C: Caller>(&self, call: &Call<'_>, caller: Arc<C>) -> Option<u32> {
        let (picture_width, picture_height, picture) = call.picture.unwrap_or_default();
        if picture.len() as u64 != u64::from(picture_width) * u64::from(picture_height) * 4 {
            return None;
        }
        let user = Arc::into_raw(caller);
        let desc = CallDesc {
            size: size_of::<CallDesc>() as u32,
            flags: call.flags,
            name: Utf8::new(call.name),
            picture: if picture.is_empty() { std::ptr::null() } else { picture.as_ptr() },
            picture_width,
            picture_height,
            title_picture: call.title_picture,
            on_news: Some(news::<C>),
            user: user as usize,
        };
        // SAFETY: `desc` and what it lends live across the call; the host copies them.
        let id = unsafe { (self.api.start)(self.api.ctx, &desc) };
        if id == 0 {
            // SAFETY: from `into_raw` above, and the host kept nothing of it.
            drop(unsafe { Arc::from_raw(user) });
        }
        (id != 0).then_some(id)
    }

    /// See [`CallsApi::end`].
    pub fn end(&self, id: u32) -> bool {
        // SAFETY: plain values.
        unsafe { (self.api.end)(self.api.ctx, id) }
    }
}
