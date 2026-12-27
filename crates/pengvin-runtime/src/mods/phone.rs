//! The phone table (ABI v1.7): one mod's apps on the in-game phone, served by [`crate::phone`].

use std::mem::MaybeUninit;
use std::sync::Arc;

use pengvin_mod::phone::{
    CLOSED_AWAY, CLOSED_BACK, CLOSED_CALL, CLOSED_MENU, CLOSED_UNDRAWN, ICON_MOST, PhoneApi, PhoneApp, PhoneState,
    PhoneTile,
};
use pengvin_mod::Utf8;

use super::{ModContext, mod_ctx, natives};
use super::callbacks::{Callbacks, HookKind};
use crate::phone::{self, Does, Face, Icon, Kind, Listing, Why};

const MOST_KEY: usize = 64;
const MOST_NAME: usize = 128;
const STATE_SIZE: usize = 24;
const FLAGS: u32 = PhoneApp::LOCKED | PhoneApp::MARK | PhoneApp::OVERLAY | PhoneApp::LANDSCAPE | PhoneApp::ROTATES;

const _: () = assert!(size_of::<PhoneState>() == STATE_SIZE);
const _: () = assert!(ICON_MOST == phone::ICON_MAX_SIDE);

/// A mod's app: its callbacks, copied out of its description.
struct Ffi {
    calls: Arc<Callbacks>,
    app: PhoneApp,
}

// SAFETY: the callbacks' thread safety is the mod's side of the table's contract; what `app` points at
// is not read after `add`.
unsafe impl Send for Ffi {}
unsafe impl Sync for Ffi {}

impl Ffi {
    /// The callback can call natives, whether a watched native or the tick brings the news.
    fn call<R: Default>(&self, call: impl FnOnce(&PhoneApp) -> R) -> R {
        let call = || call(&self.app);
        self.calls.enter().map(|_call| natives::as_script_thread(call)).unwrap_or_default()
    }
}

impl phone::App for Ffi {
    fn chosen(&self) {
        // SAFETY: the mod's callback, with its own `user`; the same below.
        self.call(|a| a.on_chosen.map(|f| unsafe { f(a.user) }));
    }

    fn opened(&self) {
        self.call(|a| a.on_opened.map(|f| unsafe { f(a.user) }));
    }

    fn press(&self, press: u8, again: bool) -> bool {
        self.call(|a| a.on_press.is_some_and(|f| unsafe { f(a.user, press.into(), again) }))
    }

    fn wheel(&self, notches: i32) {
        self.call(|a| a.on_wheel.map(|f| unsafe { f(a.user, notches) }));
    }

    fn rotated(&self, landscape: bool) {
        self.call(|a| a.on_rotated.map(|f| unsafe { f(a.user, landscape) }));
    }

    fn closed(&self, why: Why) {
        let why = match why {
            Why::Back => CLOSED_BACK,
            Why::Away => CLOSED_AWAY,
            Why::Undrawn => CLOSED_UNDRAWN,
            Why::Menu => CLOSED_MENU,
            Why::Call => CLOSED_CALL,
        };
        self.call(|a| a.on_closed.map(|f| unsafe { f(a.user, why) }));
    }
}

pub(super) fn api(ctx: usize) -> PhoneApi {
    PhoneApi { ctx, prepare, add, remove, mark, paint, open, close, state, tiles }
}

/// Takes every app the mod has off the phone, and refuses it new ones.
pub(super) fn close_owner(calls: &Callbacks) {
    for id in calls.close(HookKind::Phone) {
        phone::remove_app(id as u32);
    }
}

/// The mod `ctx` names, if app `id` is its own.
///
/// # Safety
/// `ctx` is a table's.
unsafe fn owner<'a>(ctx: usize, id: u32) -> Option<&'a ModContext> {
    // SAFETY: as the caller promises.
    unsafe { mod_ctx(ctx) }.filter(|c| c.calls.owns(HookKind::Phone, id.into()))
}

unsafe extern "C" fn prepare(ctx: usize) -> bool {
    // SAFETY: the table's `ctx`.
    unsafe { mod_ctx(ctx) }.is_some_and(|c| !c.calls.closed()) && phone::prepare()
}

/// A name the phone can show.
///
/// # Safety
/// What `name` lends can be read.
pub(super) unsafe fn name(name: Utf8) -> Option<String> {
    // SAFETY: as the caller promises.
    let name = unsafe { name.text(MOST_NAME) }.filter(|n| !n.is_empty() && !n.contains(char::is_control));
    name.map(str::to_owned)
}

/// The picture of the title's of `key`, or of the RGBA `pixels`; none when their sizes cannot be.
///
/// # Safety
/// `pixels` is null or as many as `width` and `height` say.
pub(super) unsafe fn face(key: u64, pixels: *const u8, (width, height): (u32, u32)) -> Option<Face> {
    let icon = if pixels.is_null() {
        None
    } else {
        if !(1..=ICON_MOST).contains(&width) || !(1..=ICON_MOST).contains(&height) {
            return None;
        }
        let len = width as usize * height as usize * 4;
        // SAFETY: as the caller promises.
        let rgba = unsafe { std::slice::from_raw_parts(pixels, len) }.to_vec();
        Some(Icon { width, height, rgba })
    };
    Some(match (key, icon) {
        (0, None) => Face::Stock,
        (0, Some(icon)) => Face::Own(icon),
        (key, icon) => Face::Title(key, icon),
    })
}

/// What `app` says of its tile; none when something of it cannot be.
///
/// # Safety
/// What `app` lends can be read.
unsafe fn listing(app: &PhoneApp) -> Option<Listing> {
    let rotates = app.flags & PhoneApp::ROTATES != 0;
    if app.flags & !FLAGS != 0 || app.reserved != 0 || rotates && app.on_rotated.is_none() {
        return None;
    }
    // SAFETY: as the caller promises.
    let name = unsafe { name(app.name) }?;
    // SAFETY: as the caller promises.
    let face = unsafe { face(app.title_icon, app.icon, (app.icon_width, app.icon_height)) }?;
    let does = match app.title_app {
        0 if app.flags & PhoneApp::OVERLAY != 0 => Does::Overlays,
        0 => Does::Opens,
        id => Does::Title(id),
    };
    Some(Listing {
        name,
        face,
        locked: app.flags & PhoneApp::LOCKED != 0,
        mark: app.flags & PhoneApp::MARK != 0,
        landscape: app.flags & PhoneApp::LANDSCAPE != 0,
        rotates,
        does,
    })
}

unsafe extern "C" fn add(ctx: usize, app: *const PhoneApp) -> u32 {
    // SAFETY: the table's `ctx`.
    let Some(c) = (unsafe { mod_ctx(ctx) }) else { return 0 };
    // SAFETY: the mod lends a table that starts with its `size`, for this call only.
    let size = if app.is_null() { 0 } else { unsafe { app.cast::<u32>().read_unaligned() } };
    if size < PhoneApp::SIZE_V1_7 {
        return 0;
    }
    let mut whole = MaybeUninit::<PhoneApp>::zeroed();
    // Whole versions of it only: a size between two would leave a part of a callback.
    let len = match size as usize {
        size if size >= size_of::<PhoneApp>() => size_of::<PhoneApp>(),
        _ => PhoneApp::SIZE_V1_7 as usize,
    };
    // SAFETY: `size` says that much of it is there, copied before returning; a field that is not is
    // null, none or 0, which each can be.
    let app = unsafe {
        std::ptr::copy_nonoverlapping(app.cast::<u8>(), whole.as_mut_ptr().cast(), len);
        whole.assume_init()
    };
    // SAFETY: as above.
    let key = unsafe { app.key.text(MOST_KEY) }.filter(|k| !k.is_empty() && !k.contains(char::is_control));
    let (Some(key), Some(listing)) = (key, unsafe { listing(&app) }) else { return 0 };
    let key = format!("{}/{key}", c.identity.id);
    let told = Arc::new(Ffi { calls: c.calls.clone(), app });
    if let Some(id) = phone::app_of(&key) {
        let changed = c.calls.owns(HookKind::Phone, id.into()) && phone::change_app(id, listing, told);
        return if changed { id } else { 0 };
    }
    let add = || phone::add_app(&key, listing, told).map_or(0, u64::from);
    c.calls.register(HookKind::Phone, add) as u32
}

unsafe extern "C" fn remove(ctx: usize, id: u32) -> bool {
    // SAFETY: the table's `ctx`.
    unsafe { mod_ctx(ctx) }.is_some_and(|c| c.calls.remove(HookKind::Phone, id.into())) && phone::remove_app(id)
}

unsafe extern "C" fn mark(ctx: usize, id: u32, flags: u32) -> bool {
    let has = |flag| flags & flag != 0;
    // SAFETY: the table's `ctx`.
    unsafe { owner(ctx, id) }.is_some()
        && !has(!FLAGS)
        && phone::mark_app(id, has(PhoneApp::LOCKED), has(PhoneApp::MARK))
}

unsafe extern "C" fn paint(ctx: usize, id: u32, rgba: *const u8, len: usize) -> bool {
    let full = phone::SCREEN.0 as usize * phone::SCREEN.1 as usize * 4;
    // SAFETY: the table's `ctx`.
    if rgba.is_null() || len != full || unsafe { owner(ctx, id) }.is_none() {
        return false;
    }
    // SAFETY: the mod lends `len` bytes for this call.
    phone::paint(id, unsafe { std::slice::from_raw_parts(rgba, len) })
}

unsafe extern "C" fn open(ctx: usize, id: u32) -> bool {
    // SAFETY: the table's `ctx`.
    unsafe { owner(ctx, id) }.is_some() && phone::open_app(id)
}

unsafe extern "C" fn close(ctx: usize, id: u32) -> bool {
    // SAFETY: the table's `ctx`.
    unsafe { owner(ctx, id) }.is_some() && phone::close_app(id)
}

/// Those of `flags` that are on.
fn all(flags: &[(bool, u32)]) -> u32 {
    flags.iter().filter(|(on, _)| *on).fold(0, |all, (_, flag)| all | flag)
}

unsafe extern "C" fn state(_: usize, out: *mut PhoneState) -> bool {
    // SAFETY: the mod's struct, which starts with its `size`.
    if out.is_null() || (unsafe { out.cast::<u32>().read_unaligned() } as usize) < STATE_SIZE {
        return false;
    }
    let doing = phone::doing();
    let flags = [
        (doing.home, PhoneState::HOME),
        (doing.free, PhoneState::FREE),
        (doing.side, PhoneState::LANDSCAPE),
    ];
    // SAFETY: `size` says so many bytes are there.
    unsafe {
        let size = out.cast::<u32>().read_unaligned();
        out.write_unaligned(PhoneState {
            size,
            flags: all(&flags),
            selected: doing.selected.map_or(0, |(id, _)| id),
            slot: doing.selected.map_or(-1, |(_, slot)| slot as i32),
            open: doing.open.unwrap_or(0),
            reserved: 0,
        });
    }
    true
}

unsafe extern "C" fn tiles(_: usize, out: *mut PhoneTile, stride: u32, cap: u32) -> u32 {
    if (stride as usize) < size_of::<PhoneTile>() {
        return 0;
    }
    let listed = phone::listed();
    let room = if out.is_null() { 0 } else { cap as usize };
    for (at, tile) in listed.iter().take(room).enumerate() {
        let flags = [
            (tile.kind != Kind::Title, PhoneTile::MOD),
            (tile.kind == Kind::Folder, PhoneTile::FOLDER),
            (!tile.enabled, PhoneTile::LOCKED),
            (tile.mark, PhoneTile::MARK),
            (tile.shown, PhoneTile::SHOWN),
            (tile.landscape, PhoneTile::LANDSCAPE),
        ];
        let mut name = [0; 96];
        let end = tile.name.floor_char_boundary(name.len() - 1);
        name[..end].copy_from_slice(&tile.name.as_bytes()[..end]);
        let told = PhoneTile {
            id: tile.id,
            flags: all(&flags),
            label: tile.label,
            folder: tile.folder.unwrap_or(0),
            icon: tile.icon,
            name,
        };
        // SAFETY: the mod has room for `cap` of them, `stride` bytes apart.
        unsafe { out.byte_add(at * stride as usize).write_unaligned(told) };
    }
    listed.len() as u32
}
