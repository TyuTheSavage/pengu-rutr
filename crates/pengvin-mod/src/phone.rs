//! ABI v1.7 `phone`: apps on the in-game phone's home screen.
//!
//! An app is a tile among the title's own, which the player can put in folders. Choosing one gives it
//! the phone's screen and the player's presses until Back; one with [`PhoneApp::OVERLAY`] only hears
//! that it was chosen, and one with a `title_app` opens that app of the title's. Every callback comes
//! on the title's script thread and must return at once. It can call natives, as whichever script
//! runs then: what has to belong to one script is for the mod's tick. Everything else is for any
//! thread.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crate::Utf8;

/// The phone's screen, in pixels.
pub const SCREEN_WIDTH: u32 = 512;
pub const SCREEN_HEIGHT: u32 = 1024;
/// The largest side of an icon.
pub const ICON_MOST: u32 = 512;

/// What was pressed, whatever it was pressed on: a pad's arrows, A, B, X and Y; the arrow keys, Enter,
/// Escape or Backspace, Space and Tab; a mouse's left and right button. A pad's left stick and WASD are
/// arrows too unless the player walks with them.
pub const PRESS_UP: u32 = 1;
pub const PRESS_DOWN: u32 = 2;
pub const PRESS_LEFT: u32 = 4;
pub const PRESS_RIGHT: u32 = 8;
pub const PRESS_ACCEPT: u32 = 16;
pub const PRESS_BACK: u32 = 32;
pub const PRESS_FIRST: u32 = 64;
pub const PRESS_SECOND: u32 = 128;

/// Why an app closed: Back or `close`, the phone was put away, its screen is no longer drawn, a menu
/// came up, or a call came in.
pub const CLOSED_BACK: u32 = 0;
pub const CLOSED_AWAY: u32 = 1;
pub const CLOSED_UNDRAWN: u32 = 2;
pub const CLOSED_MENU: u32 = 3;
pub const CLOSED_CALL: u32 = 4;

/// An app as `add` takes it; laid out as `pengvin_phone_app_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhoneApp {
    /// `size_of::<PhoneApp>()`.
    pub size: u32,
    /// [`PhoneApp::LOCKED`], [`PhoneApp::MARK`], [`PhoneApp::OVERLAY`], [`PhoneApp::LANDSCAPE`],
    /// [`PhoneApp::ROTATES`].
    pub flags: u32,
    /// The app's own among this mod's, the same from run to run: its place is kept by it. 1 to 64
    /// bytes.
    pub key: Utf8,
    /// 1 to 128 bytes.
    pub name: Utf8,
    /// `icon_width * icon_height` RGBA pixels, each side at most [`ICON_MOST`]; or null.
    pub icon: *const u8,
    pub icon_width: u32,
    pub icon_height: u32,
    /// The key of a picture in the title's store for the tile to show, which stays empty when there
    /// is none of that key; 0 for `icon`, or a stock one without it. With both, `icon` is for where
    /// PengVIn draws it, such as in a folder: a picture a mod made shows there only so.
    pub title_icon: u64,
    /// The id of the title's app the tile opens, or 0.
    pub title_app: u32,
    /// 0.
    pub reserved: u32,
    /// The player chose the tile, before anything comes of it; also while it is locked.
    pub on_chosen: Option<unsafe extern "C" fn(user: usize)>,
    /// It has the phone's screen, which is dark until it paints.
    pub on_opened: Option<unsafe extern "C" fn(user: usize)>,
    /// One `PRESS_*`; `again` when a held arrow repeats. A Back it returns false for closes it.
    pub on_press: Option<unsafe extern "C" fn(user: usize, press: u32, again: bool) -> bool>,
    /// The mouse wheel turned, up is positive.
    pub on_wheel: Option<unsafe extern "C" fn(user: usize, notches: i32)>,
    /// One `CLOSED_*`.
    pub on_closed: Option<unsafe extern "C" fn(user: usize, why: u32)>,
    pub user: usize,
    /// The phone is on its side for `landscape`, or upright, and the screen is that way round from now
    /// on: the player turned it, and it shows the last picture turned with it until the app paints; or
    /// they hold it another way than the app last had it, which comes before `on_opened`, or after
    /// `on_chosen` with [`PhoneApp::OVERLAY`]. Only with [`PhoneApp::ROTATES`], which needs it.
    pub on_rotated: Option<unsafe extern "C" fn(user: usize, landscape: bool)>,
}

impl PhoneApp {
    /// The `size` of a v1.7 app: the smallest a host accepts, whatever this struct grows to.
    pub const SIZE_V1_7: u32 = 120;
    /// It cannot be opened now, and its name says so.
    pub const LOCKED: u32 = 1;
    /// The mark of something new.
    pub const MARK: u32 = 2;
    /// It draws and reads its input itself. The home screen stays as it is until `close`, or until
    /// the player's input reaches the home again.
    pub const OVERLAY: u32 = 4;
    /// The phone is on its side while the app is open: the screen is [`SCREEN_HEIGHT`] wide and
    /// [`SCREEN_WIDTH`] high. With neither this nor [`PhoneApp::ROTATES`] it is upright. Once the app
    /// is closed it is as the player held it before.
    pub const LANDSCAPE: u32 = 8;
    /// The player can turn the phone while the app is open, with the key they set for it or a pad's
    /// right stick pressed, and it stays so once the app is closed. The app opens the way they hold the
    /// phone, or on its side with [`PhoneApp::LANDSCAPE`].
    pub const ROTATES: u32 = 16;
}

/// What the phone is doing; laid out as `pengvin_phone_state_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhoneState {
    /// `size_of::<PhoneState>()`, set by the caller.
    pub size: u32,
    /// [`PhoneState::HOME`], [`PhoneState::FREE`], [`PhoneState::LANDSCAPE`].
    pub flags: u32,
    /// The id of the tile that has the focus, or 0.
    pub selected: u32,
    /// Its place on the grid from 0, or -1.
    pub slot: i32,
    /// The id of the app a mod added that is open, or of PengVIn's own window; 0 for none.
    pub open: u32,
    pub reserved: u32,
}

impl PhoneState {
    /// The home screen is up, maybe under an app.
    pub const HOME: u32 = 1;
    /// The home screen takes the player's input.
    pub const FREE: u32 = 2;
    /// The phone is on its side, or on its way there.
    pub const LANDSCAPE: u32 = 4;
}

/// A tile of the phone; laid out as `pengvin_phone_tile_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhoneTile {
    pub id: u32,
    /// [`PhoneTile::MOD`] and the others.
    pub flags: u32,
    /// The hash of its name among the title's texts, or 0.
    pub label: u32,
    /// The id of the folder it is in, or 0 on the home.
    pub folder: u32,
    /// The key of its picture in the title's store, or 0.
    pub icon: u64,
    /// UTF-8 ending in a NUL, cut short when longer.
    pub name: [u8; 96],
}

impl PhoneTile {
    /// A mod or PengVIn added it.
    pub const MOD: u32 = 1;
    pub const FOLDER: u32 = 2;
    /// It cannot be opened now.
    pub const LOCKED: u32 = 4;
    pub const MARK: u32 = 8;
    /// It is on one of the rows that show.
    pub const SHOWN: u32 = 16;
    /// It has a layout for the phone on its side, as the title's apps and folders do. The phone is
    /// upright while an app without one is open, and then as the player held it.
    pub const LANDSCAPE: u32 = 32;

    pub fn name(&self) -> &str {
        let end = self.name.iter().position(|&b| b == 0);
        std::str::from_utf8(&self.name[..end.unwrap_or(self.name.len())]).unwrap_or("")
    }
}

impl Default for PhoneTile {
    fn default() -> Self {
        Self { id: 0, flags: 0, label: 0, folder: 0, icon: 0, name: [0; 96] }
    }
}

/// Raw C-ABI v1.7 table; laid out as `pengvin_phone_api_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhoneApi {
    pub ctx: usize,
    /// Makes the phone ready for apps added while the title runs. Only while the mod loads, and only
    /// needed when it adds none then. False when the phone takes no apps in this title.
    pub prepare: unsafe extern "C" fn(ctx: usize) -> bool,
    /// Adds an app, or changes this mod's app of the same key. Everything is copied. Its id, never
    /// another app's in this run; or 0 if refused: a bad `size`, flag, key, name or icon, something
    /// reserved, 65536 names in this run or 128 icons no app has any more from every mod together, or a
    /// phone not made ready while the mod loaded. A call under way on the script thread as an app
    /// changes can still end with what it was.
    pub add: unsafe extern "C" fn(ctx: usize, app: *const PhoneApp) -> u32,
    /// Takes one of this mod's apps off the phone. Returns once none of its callbacks runs, or at
    /// once from inside one; none starts from then on. Not under a lock its callbacks wait for. All
    /// go when the mod shuts down.
    pub remove: unsafe extern "C" fn(ctx: usize, id: u32) -> bool,
    /// Sets [`PhoneApp::LOCKED`] and [`PhoneApp::MARK`] of one of this mod's apps: each it leaves out
    /// is off. The other flags are ignored: `add` with the same key changes those. While the app is
    /// open that turns the phone at once as they say, but with [`PhoneApp::ROTATES`] leaves it as it is.
    /// False for a flag that is none.
    pub mark: unsafe extern "C" fn(ctx: usize, id: u32, flags: u32) -> bool,
    /// Shows [`SCREEN_WIDTH`] by [`SCREEN_HEIGHT`] RGBA pixels, or the other way round while the phone
    /// is on its side for the app, rows packed, while this mod's app `id` has the screen. Copied.
    /// False when it has not, or `len` is another.
    pub paint: unsafe extern "C" fn(ctx: usize, id: u32, rgba: *const u8, len: usize) -> bool,
    /// Opens this mod's app `id` as if the player chose it, at the home's next frame. False unless
    /// the home takes input, or for one that is locked or opens the title's.
    pub open: unsafe extern "C" fn(ctx: usize, id: u32) -> bool,
    /// Closes this mod's app `id`, or says that its overlay is done. False when it is not open.
    pub close: unsafe extern "C" fn(ctx: usize, id: u32) -> bool,
    /// False when `out` is null or its `size` is below `size_of::<PhoneState>()`.
    pub state: unsafe extern "C" fn(ctx: usize, out: *mut PhoneState) -> bool,
    /// Writes at most `cap` tiles, `stride` bytes apart: the home's in order, then those in each
    /// folder. How many there are; 0 while the home is away or for a `stride` below
    /// `size_of::<PhoneTile>()`.
    pub tiles: unsafe extern "C" fn(ctx: usize, out: *mut PhoneTile, stride: u32, cap: u32) -> u32,
}

impl PhoneApi {
    /// A table whose calls all refuse; hosts fill the real one.
    pub fn unsupported(ctx: usize) -> Self {
        unsafe extern "C" fn prepare(_: usize) -> bool {
            false
        }
        unsafe extern "C" fn add(_: usize, _: *const PhoneApp) -> u32 {
            0
        }
        unsafe extern "C" fn one(_: usize, _: u32) -> bool {
            false
        }
        unsafe extern "C" fn mark(_: usize, _: u32, _: u32) -> bool {
            false
        }
        unsafe extern "C" fn paint(_: usize, _: u32, _: *const u8, _: usize) -> bool {
            false
        }
        unsafe extern "C" fn state(_: usize, _: *mut PhoneState) -> bool {
            false
        }
        unsafe extern "C" fn tiles(_: usize, _: *mut PhoneTile, _: u32, _: u32) -> u32 {
            0
        }
        Self { ctx, prepare, add, remove: one, mark, paint, open: one, close: one, state, tiles }
    }
}

/// An app of a Rust mod. Called on the title's script thread; each must return at once.
pub trait App: Send + Sync + 'static {
    /// See [`PhoneApp::on_chosen`].
    fn chosen(&self) {}
    fn opened(&self) {}
    /// One `PRESS_*`; whether the app used it. A Back it did not use closes it.
    fn press(&self, _press: u32, _again: bool) -> bool {
        false
    }
    fn wheel(&self, _notches: i32) {}
    /// See [`PhoneApp::on_rotated`].
    fn rotated(&self, _landscape: bool) {}
    /// One `CLOSED_*`.
    fn closed(&self, _why: u32) {}
}

/// What an app's tile shows and does.
#[derive(Clone, Copy, Debug, Default)]
pub struct Listing<'a> {
    /// See [`PhoneApp::key`].
    pub key: &'a str,
    pub name: &'a str,
    /// The icon's width, height and RGBA pixels; none for a stock one.
    pub icon: Option<(u32, u32, &'a [u8])>,
    /// See [`PhoneApp::title_icon`].
    pub title_icon: u64,
    /// See [`PhoneApp::title_app`].
    pub title_app: u32,
    /// [`PhoneApp::LOCKED`], [`PhoneApp::MARK`], [`PhoneApp::OVERLAY`], [`PhoneApp::LANDSCAPE`],
    /// [`PhoneApp::ROTATES`].
    pub flags: u32,
}

/// Safe handle over [`PhoneApi`].
#[derive(Clone, Copy)]
pub struct Phone<'a> {
    pub(crate) api: &'a PhoneApi,
}

unsafe extern "C" fn chosen<A: App>(user: usize) {
    // SAFETY: `Phone::add` leaked an `A` there.
    let app = unsafe { &*(user as *const A) };
    let _ = catch_unwind(AssertUnwindSafe(|| app.chosen()));
}
unsafe extern "C" fn opened<A: App>(user: usize) {
    // SAFETY: as above.
    let app = unsafe { &*(user as *const A) };
    let _ = catch_unwind(AssertUnwindSafe(|| app.opened()));
}
unsafe extern "C" fn press<A: App>(user: usize, press: u32, again: bool) -> bool {
    // SAFETY: as above.
    let app = unsafe { &*(user as *const A) };
    catch_unwind(AssertUnwindSafe(|| app.press(press, again))).unwrap_or(false)
}
unsafe extern "C" fn wheel<A: App>(user: usize, notches: i32) {
    // SAFETY: as above.
    let app = unsafe { &*(user as *const A) };
    let _ = catch_unwind(AssertUnwindSafe(|| app.wheel(notches)));
}
unsafe extern "C" fn rotated<A: App>(user: usize, landscape: bool) {
    // SAFETY: as above.
    let app = unsafe { &*(user as *const A) };
    let _ = catch_unwind(AssertUnwindSafe(|| app.rotated(landscape)));
}
unsafe extern "C" fn closed<A: App>(user: usize, why: u32) {
    // SAFETY: as above.
    let app = unsafe { &*(user as *const A) };
    let _ = catch_unwind(AssertUnwindSafe(|| app.closed(why)));
}

impl Phone<'_> {
    /// See [`PhoneApi::prepare`].
    pub fn prepare(&self) -> bool {
        // SAFETY: plain values.
        unsafe { (self.api.prepare)(self.api.ctx) }
    }

    /// Adds `app` or changes the one of the same key; its id. `app` is kept until the title closes.
    /// See [`PhoneApi::add`].
    pub fn add<A: App>(&self, listing: &Listing<'_>, app: Arc<A>) -> Option<u32> {
        let (icon_width, icon_height, icon) = listing.icon.unwrap_or_default();
        if icon.len() as u64 != u64::from(icon_width) * u64::from(icon_height) * 4 {
            return None;
        }
        let user = Arc::into_raw(app);
        let desc = PhoneApp {
            size: size_of::<PhoneApp>() as u32,
            flags: listing.flags,
            key: Utf8::new(listing.key),
            name: Utf8::new(listing.name),
            icon: if icon.is_empty() { std::ptr::null() } else { icon.as_ptr() },
            icon_width,
            icon_height,
            title_icon: listing.title_icon,
            title_app: listing.title_app,
            reserved: 0,
            on_chosen: Some(chosen::<A>),
            on_opened: Some(opened::<A>),
            on_press: Some(press::<A>),
            on_wheel: Some(wheel::<A>),
            on_closed: Some(closed::<A>),
            user: user as usize,
            on_rotated: Some(rotated::<A>),
        };
        // SAFETY: `desc` and what it lends live across the call; the host copies them.
        let id = unsafe { (self.api.add)(self.api.ctx, &desc) };
        if id == 0 {
            // SAFETY: from `into_raw` above, and the host kept nothing of it.
            drop(unsafe { Arc::from_raw(user) });
        }
        (id != 0).then_some(id)
    }

    pub fn remove(&self, id: u32) -> bool {
        // SAFETY: plain values.
        unsafe { (self.api.remove)(self.api.ctx, id) }
    }

    /// See [`PhoneApi::mark`].
    pub fn mark(&self, id: u32, flags: u32) -> bool {
        // SAFETY: plain values.
        unsafe { (self.api.mark)(self.api.ctx, id, flags) }
    }

    /// See [`PhoneApi::paint`].
    pub fn paint(&self, id: u32, rgba: &[u8]) -> bool {
        // SAFETY: the pixels are lent for the call.
        unsafe { (self.api.paint)(self.api.ctx, id, rgba.as_ptr(), rgba.len()) }
    }

    /// See [`PhoneApi::open`].
    pub fn open(&self, id: u32) -> bool {
        // SAFETY: plain values.
        unsafe { (self.api.open)(self.api.ctx, id) }
    }

    /// See [`PhoneApi::close`].
    pub fn close(&self, id: u32) -> bool {
        // SAFETY: plain values.
        unsafe { (self.api.close)(self.api.ctx, id) }
    }

    pub fn state(&self) -> PhoneState {
        let mut state = PhoneState {
            size: size_of::<PhoneState>() as u32,
            slot: -1,
            ..PhoneState::default()
        };
        // SAFETY: `state` is live for the call.
        unsafe { (self.api.state)(self.api.ctx, &mut state) };
        state
    }

    /// See [`PhoneApi::tiles`].
    pub fn tiles(&self) -> Vec<PhoneTile> {
        let mut tiles = vec![PhoneTile::default(); 128];
        let stride = size_of::<PhoneTile>() as u32;
        // SAFETY: room for as many as it says.
        let count = unsafe {
            (self.api.tiles)(self.api.ctx, tiles.as_mut_ptr(), stride, tiles.len() as u32)
        };
        tiles.truncate(count as usize);
        tiles
    }
}
