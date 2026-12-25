//! libxcb is thread-safe: [`Display::wait_event`] blocks on one thread while
//! others send requests, and Mesa's WSI takes its Present events through
//! its own special queue, never through [`Display::wait_event`] (other
//! drivers not checked).

use pengvin_probe::Mutex;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use x11_dl::{xlib, xlib_xcb};
use x11rb::{
    connection::Connection,
    protocol::{
        Event as XcbEvent, randr, screensaver,
        xproto::{self as x, AtomEnum, ConnectionExt, EventMask, PropMode},
    },
    wrapper::ConnectionExt as _,
    xcb_ffi::{XCBConnection, load_libxcb},
};

fn normal_hints_at(x: i32, y: i32, width: u16, height: u16) -> [u32; 18] {
    let mut hints = [0u32; 18];
    hints[0] = 1 | 2;
    hints[1] = x as u32;
    hints[2] = y as u32;
    hints[3] = u32::from(width);
    hints[4] = u32::from(height);
    hints
}

fn choose_monitor<'a>(
    monitors: &'a [(Monitor, String)],
    wanted: Option<&str>,
    pointer: Option<(i16, i16)>,
) -> Option<&'a (Monitor, String)> {
    wanted
        .and_then(|w| monitors.iter().find(|(_, name)| name == w))
        .or_else(|| {
            let (px, py) = pointer?;
            let (px, py) = (i32::from(px), i32::from(py));
            monitors
                .iter()
                .find(|(m, _)| px >= m.x && px < m.x + m.width && py >= m.y && py < m.y + m.height)
        })
        .or_else(|| monitors.iter().find(|(m, _)| m.primary))
        .or(monitors.first())
}

fn place_on(monitor: &Monitor, width: u16, height: u16) -> (i16, i16) {
    let centre = |at: i32, room: i32, size: u16| at + (room - i32::from(size)).max(0) / 2;
    (
        centre(monitor.x, monitor.width, width) as i16,
        centre(monitor.y, monitor.height, height) as i16,
    )
}

struct XlibDisplay {
    api: &'static xlib::Xlib,
    display: *mut xlib::Display,
}

impl Drop for XlibDisplay {
    fn drop(&mut self) {
        unsafe {
            (self.api.XCloseDisplay)(self.display);
        }
    }
}

fn libraries() -> Option<&'static (xlib::Xlib, xlib_xcb::Xlib_xcb)> {
    static LIBS: OnceLock<Option<(xlib::Xlib, xlib_xcb::Xlib_xcb)>> = OnceLock::new();
    LIBS.get_or_init(|| {
        xlib::Xlib::open().and_then(|api| Ok((api,xlib_xcb::Xlib_xcb::open()?)))
            .inspect_err(|error| tracing::info!(%error, "X11 events read through libxcb: the Steam overlay will not see the keyboard")).ok()
    }).as_ref()
}

unsafe extern "C" fn refused(_: *mut xlib::Display, error: *mut xlib::XErrorEvent) -> c_int {
    let error = unsafe { &*error };
    tracing::warn!(
        code = error.error_code,
        request = error.request_code,
        serial = error.serial,
        "X request refused"
    );
    0
}

unsafe extern "C" fn lost(_: *mut xlib::Display) -> c_int {
    crate::psm::end_title("lost the X connection");
    loop {
        std::thread::park();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Monitor {
    pub name: u32,
    pub primary: bool,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

struct Screensaver {
    connection: XCBConnection,
    held: bool,
}

pub(crate) fn keep_display_on(on: bool) {
    static INHIBITOR: OnceLock<Option<Mutex<Screensaver>>> = OnceLock::new();
    let Some(state) = INHIBITOR.get_or_init(|| {
        load_libxcb().ok()?;
        let (connection, _) = XCBConnection::connect(None).ok()?;
        let version = screensaver::query_version(&connection, 1, 1)
            .ok()?
            .reply()
            .ok()?;
        if (version.server_major_version, version.server_minor_version) < (1, 1) {
            return None;
        }
        Some(Mutex::new(Screensaver {
            connection,
            held: false,
        }))
    }) else {
        return;
    };
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    if state.held == on {
        return;
    }
    let connection = &state.connection;
    if screensaver::suspend(connection, u32::from(on)).is_ok_and(|cookie| cookie.check().is_ok()) {
        state.held = on;
        tracing::info!(
            on,
            "display stays on: the X11 screensaver inhibitor changed"
        );
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    Close(u32),
    KeyPress {
        window: u32,
        keycode: u8,
        state: u16,
        time: u32,
    },
    KeyRelease {
        window: u32,
        keycode: u8,
        time: u32,
    },
    Button {
        window: u32,
        button: u8,
        pressed: bool,
    },
    Focus {
        window: u32,
        focused: bool,
    },
    Error {
        code: u8,
        sequence: u16,
    },
    Other(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pointer {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub buttons: [bool; 3],
    pub side: [bool; 2],
    /// The pointer is on the window's screen (`x` and `y` mean nothing otherwise).
    pub same_screen: bool,
}

pub(crate) const MOD1_MASK: u16 = 1 << 3;
pub(crate) const KEYCODE_RETURN: u8 = 36;

x11rb::atom_manager! { Atoms: AtomCookies {
    wm_protocols: b"WM_PROTOCOLS".as_slice(),
    wm_delete_window: b"WM_DELETE_WINDOW".as_slice(),
    net_wm_name: b"_NET_WM_NAME".as_slice(),
    net_wm_pid: b"_NET_WM_PID".as_slice(),
    net_wm_icon: b"_NET_WM_ICON".as_slice(),
    net_wm_state: b"_NET_WM_STATE".as_slice(),
    net_wm_state_fullscreen: b"_NET_WM_STATE_FULLSCREEN".as_slice(),
    utf8_string: b"UTF8_STRING".as_slice(),
    net_workarea: b"_NET_WORKAREA".as_slice(),
    net_current_desktop: b"_NET_CURRENT_DESKTOP".as_slice(),
    net_supported: b"_NET_SUPPORTED".as_slice(),
    net_wm_fullscreen_monitors: b"_NET_WM_FULLSCREEN_MONITORS".as_slice(),
}}

#[derive(Default)]
struct Keyboard {
    sample: Option<([u8; 32], std::time::Instant)>,
    held_at_focus: [u8; 32],
}

pub struct Display {
    xcb: XCBConnection,
    xlib: Option<XlibDisplay>,
    root: u32,
    screen: usize,
    atoms: Atoms,
    target: Option<(Monitor, u32)>,
    fullscreen_window: std::sync::atomic::AtomicU32,
    blank: pengvin_probe::Mutex<u32>,
    keyboard: Mutex<Keyboard>,
}

// SAFETY: libxcb connections are thread-safe; everything else is plain data.
unsafe impl Send for Display {}
// SAFETY: as above.
unsafe impl Sync for Display {}

fn disconnected() -> String {
    format!(
        "cannot connect to the X server ({:?})",
        std::env::var_os("DISPLAY")
    )
}

impl Display {
    pub fn open() -> Result<Self, String> {
        let mut display = match libraries() {
            Some((api, bridge)) => unsafe {
                load_libxcb().map_err(|e| e.to_string())?;
                (api.XInitThreads)();
                (api.XSetErrorHandler)(Some(refused));
                (api.XSetIOErrorHandler)(Some(lost));
                let display = (api.XOpenDisplay)(std::ptr::null());
                if display.is_null() {
                    return Err(disconnected());
                }
                let owner = XlibDisplay { api, display };
                let connection = (bridge.XGetXCBConnection)(display);
                if connection.is_null() {
                    return Err(disconnected());
                }
                let xcb = XCBConnection::from_raw_xcb_connection(connection, false)
                    .map_err(|_| disconnected())?;
                let mut opened = Self::on(xcb, (api.XDefaultScreen)(display) as usize)?;
                opened.xlib = Some(owner);
                opened
            },
            None => Self::connect()?,
        };
        display.target = display.choose_target();
        Ok(display)
    }

    pub fn connect() -> Result<Self, String> {
        load_libxcb().map_err(|e| e.to_string())?;
        let (xcb, screen) = XCBConnection::connect(None).map_err(|_| disconnected())?;
        Self::on(xcb, screen)
    }

    fn on(xcb: XCBConnection, screen: usize) -> Result<Self, String> {
        let root = xcb
            .setup()
            .roots
            .get(screen)
            .ok_or_else(|| format!("the X server has no screen {screen}"))?
            .root;
        let atoms = Atoms::new(&xcb)
            .map_err(|e| e.to_string())?
            .reply()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            xcb,
            xlib: None,
            root,
            screen,
            atoms,
            target: None,
            fullscreen_window: std::sync::atomic::AtomicU32::new(0),
            blank: pengvin_probe::Mutex::new(0),
            keyboard: Mutex::new(Keyboard::default()),
        })
    }

    fn choose_target(&self) -> Option<(Monitor, u32)> {
        let wanted = crate::window::fullscreen_output();
        let monitors: Vec<(Monitor, String)> = self
            .monitors()
            .unwrap_or_default()
            .into_iter()
            .map(|m| {
                (
                    m,
                    self.atom_name(m.name)
                        .unwrap_or_else(|| format!("atom {}", m.name)),
                )
            })
            .collect();
        let all = monitors
            .iter()
            .map(|(m, name)| {
                let primary = if m.primary { " primary" } else { "" };
                format!(
                    "{name} {}x{} at {},{}{primary}",
                    m.width, m.height, m.x, m.y
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let pointer = if wanted.is_none() {
            self.xcb
                .query_pointer(self.root)
                .ok()
                .and_then(|r| r.reply().ok())
                .map(|r| (r.root_x, r.root_y))
        } else {
            None
        };
        let chosen = choose_monitor(&monitors, wanted.as_deref(), pointer);
        let missed = wanted
            .as_deref()
            .filter(|w| !monitors.iter().any(|(_, name)| name == w));
        match (chosen, missed) {
            (_, Some(missed)) => tracing::warn!(
                monitors = all,
                fullscreen_on = chosen.map_or("the whole screen", |(_, name)| name.as_str()),
                "native X11 monitors: display.monitor = {missed} is not one of them"
            ),
            (Some((_, name)), None) => {
                tracing::info!(
                    monitors = all,
                    fullscreen_on = name.as_str(),
                    "native X11 monitors"
                );
            }
            (None, None) => tracing::info!(
                fullscreen_on = "the whole screen",
                "native X11 monitors: the X server lists none (RandR 1.5)"
            ),
        }
        let index = chosen.and_then(|c| monitors.iter().position(|m| std::ptr::eq(m, c)));
        chosen.zip(index).map(|((m, _), at)| (*m, at as u32))
    }

    fn wm_supports(&self, atom: u32) -> bool {
        self.xcb
            .get_property(
                false,
                self.root,
                self.atoms.net_supported,
                AtomEnum::ATOM,
                0,
                4096,
            )
            .ok()
            .and_then(|r| r.reply().ok())
            .is_some_and(|r| r.value32().is_some_and(|mut it| it.any(|v| v == atom)))
    }

    fn wm_request(&self, window: u32, kind: u32, data: [u32; 5]) {
        let mask = EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY;
        let _ = self.xcb.send_event(
            false,
            self.root,
            mask,
            x::ClientMessageEvent::new(32, window, kind, data),
        );
        let _ = self.xcb.flush();
    }

    fn fullscreen_on_target(&self, window: u32) {
        let Some((_, index)) = self.target else {
            return;
        };
        let kind = self.atoms.net_wm_fullscreen_monitors;
        if !self.wm_supports(kind) {
            tracing::info!(
                "native X11 window: the window manager has no _NET_WM_FULLSCREEN_MONITORS; full \
                 screen stays where the window was placed"
            );
            return;
        }
        self.wm_request(window, kind, [index, index, index, index, 1]);
        tracing::info!(
            index,
            "native X11 window: full screen kept on the target monitor"
        );
    }

    fn atom_name(&self, atom: u32) -> Option<String> {
        let name = self.xcb.get_atom_name(atom).ok()?.reply().ok()?.name;
        Some(String::from_utf8_lossy(&name).into_owned())
    }

    pub fn connection(&self) -> *mut c_void {
        self.xcb.get_raw_xcb_connection()
    }

    fn screen(&self) -> &x::Screen {
        &self.xcb.setup().roots[self.screen]
    }

    pub fn screen_size(&self) -> (u16, u16) {
        let s = self.screen();
        self.target
            .map_or((s.width_in_pixels, s.height_in_pixels), |(m, _)| {
                (
                    m.width.clamp(1, u16::MAX.into()) as u16,
                    m.height.clamp(1, u16::MAX.into()) as u16,
                )
            })
    }

    fn window(
        &self,
        position: (i16, i16),
        size: (u16, u16),
        class: x::WindowClass,
        props: &x::CreateWindowAux,
    ) -> Result<u32, String> {
        let id = self.xcb.generate_id().map_err(|e| e.to_string())?;
        let visual = if class == x::WindowClass::INPUT_ONLY {
            0
        } else {
            self.screen().root_visual
        };
        self.xcb
            .create_window(
                0, id, self.root, position.0, position.1, size.0, size.1, 0, class, visual, props,
            )
            .map_err(|e| e.to_string())?
            .check()
            .map_err(|e| format!("the X server refused the window ({e})"))?;
        Ok(id)
    }

    fn identify(&self, id: u32) {
        let _ = self.xcb.change_property8(
            PropMode::REPLACE,
            id,
            AtomEnum::WM_CLASS,
            AtomEnum::STRING,
            b"pengvin-title\0pengvin-title\0",
        );
        let _ = self.xcb.change_property32(
            PropMode::REPLACE,
            id,
            self.atoms.net_wm_pid,
            AtomEnum::CARDINAL,
            &[std::process::id()],
        );
    }

    pub fn with_bare_window<R>(&self, f: impl FnOnce(u32) -> R) -> Result<R, String> {
        let id = self.window(
            (0, 0),
            (1, 1),
            x::WindowClass::INPUT_OUTPUT,
            &x::CreateWindowAux::new(),
        )?;
        let result = f(id);
        let _ = self.xcb.destroy_window(id);
        let _ = self.xcb.flush();
        Ok(result)
    }

    pub fn create_window(
        &self,
        width: u16,
        height: u16,
        name: &str,
        fullscreen: bool,
    ) -> Result<u32, String> {
        let screen = self.screen();
        let (x, y) = match &self.target {
            Some((m, _)) => place_on(m, width, height),
            None => (
                (screen.width_in_pixels.saturating_sub(width) / 2) as i16,
                (screen.height_in_pixels.saturating_sub(height) / 2) as i16,
            ),
        };
        let events = EventMask::KEY_PRESS
            | EventMask::KEY_RELEASE
            | EventMask::BUTTON_PRESS
            | EventMask::BUTTON_RELEASE
            | EventMask::FOCUS_CHANGE;
        let attrs = x::CreateWindowAux::new()
            .background_pixel(screen.black_pixel)
            .event_mask(events);
        let id = self.window(
            (x, y),
            (width, height),
            x::WindowClass::INPUT_OUTPUT,
            &attrs,
        )?;
        let c = &self.xcb;
        let a = &self.atoms;
        let _ = c.change_property8(
            PropMode::REPLACE,
            id,
            AtomEnum::WM_NAME,
            AtomEnum::STRING,
            name.as_bytes(),
        );
        let _ = c.change_property8(
            PropMode::REPLACE,
            id,
            a.net_wm_name,
            a.utf8_string,
            name.as_bytes(),
        );
        self.identify(id);
        let icon = crate::window::icon_cardinals();
        if !icon.is_empty() {
            let _ = c.change_property32(
                PropMode::REPLACE,
                id,
                a.net_wm_icon,
                AtomEnum::CARDINAL,
                &icon,
            );
        }
        let _ = c.change_property32(
            PropMode::REPLACE,
            id,
            a.wm_protocols,
            AtomEnum::ATOM,
            &[a.wm_delete_window],
        );
        if fullscreen {
            if self.target.is_some() {
                let hints = normal_hints_at(x.into(), y.into(), width, height);
                let _ = c.change_property32(
                    PropMode::REPLACE,
                    id,
                    AtomEnum::WM_NORMAL_HINTS,
                    AtomEnum::WM_SIZE_HINTS,
                    &hints,
                );
            }
            self.fullscreen_window.store(id, Ordering::Relaxed);
            let _ = c.change_property32(
                PropMode::REPLACE,
                id,
                a.net_wm_state,
                AtomEnum::ATOM,
                &[a.net_wm_state_fullscreen],
            );
        }
        c.flush().map_err(|e| e.to_string())?;
        Ok(id)
    }

    pub fn map(&self, window: u32) {
        let _ = self.xcb.map_window(window);
        let _ = self.xcb.flush();
        if window != 0 && window == self.fullscreen_window.load(Ordering::Relaxed) {
            self.fullscreen_on_target(window);
        }
    }

    pub fn request_close(&self, window: u32) {
        let event = x::ClientMessageEvent::new(
            32,
            window,
            self.atoms.wm_protocols,
            [self.atoms.wm_delete_window, 0, 0, 0, 0],
        );
        let _ = self
            .xcb
            .send_event(false, window, EventMask::NO_EVENT, event);
        let _ = self.xcb.flush();
    }

    pub fn set_fullscreen(&self, window: u32, fullscreen: bool) {
        self.wm_request(
            window,
            self.atoms.net_wm_state,
            [
                u32::from(fullscreen),
                self.atoms.net_wm_state_fullscreen,
                0,
                1,
                0,
            ],
        );
    }

    pub fn size(&self, window: u32) -> Option<(u16, u16)> {
        let g = self.xcb.get_geometry(window).ok()?.reply().ok()?;
        Some((g.width, g.height))
    }

    pub fn to_root(&self, window: u32, x: i16, y: i16) -> Option<(i32, i32)> {
        let r = self
            .xcb
            .translate_coordinates(window, self.root, x, y)
            .ok()?
            .reply()
            .ok()?;
        r.same_screen.then(|| (r.dst_x.into(), r.dst_y.into()))
    }

    pub fn monitors(&self) -> Option<Vec<Monitor>> {
        let v = randr::query_version(&self.xcb, 1, 5).ok()?.reply().ok()?;
        if (v.major_version, v.minor_version) < (1, 5) {
            return None;
        }
        let monitors = randr::get_monitors(&self.xcb, self.root, true)
            .ok()?
            .reply()
            .ok()?
            .monitors;
        Some(
            monitors
                .into_iter()
                .map(|m| Monitor {
                    name: m.name,
                    primary: m.primary,
                    x: m.x.into(),
                    y: m.y.into(),
                    width: m.width.into(),
                    height: m.height.into(),
                })
                .collect(),
        )
    }

    pub fn work_area(&self) -> Option<[i32; 4]> {
        let read = |atom: u32, offset: u32, len: u32| {
            let reply = self
                .xcb
                .get_property(false, self.root, atom, AtomEnum::CARDINAL, offset, len)
                .ok()?
                .reply()
                .ok()?;
            (reply.value_len == len && reply.format == 32).then_some(reply)
        };
        let desktop = read(self.atoms.net_current_desktop, 0, 1)?
            .value32()?
            .next()?;
        let result = read(self.atoms.net_workarea, desktop.checked_mul(4)?, 4)?;
        let mut values = result.value32()?;
        Some([
            values.next()? as i32,
            values.next()? as i32,
            values.next()? as i32,
            values.next()? as i32,
        ])
    }

    pub fn key_character(&self, vk: u8) -> Option<u32> {
        // SAFETY: this display owns a live, thread-safe XCB connection.
        unsafe { crate::keyboard_layout::x11_character(self.connection(), vk) }
    }

    /// `None` without XKB on the server or xkbcommon-x11 here.
    pub fn key_text(&self, vk: u8, shift: bool, ctrl: bool, alt: bool) -> Option<String> {
        // SAFETY: this display owns a live, thread-safe XCB connection.
        unsafe {
            crate::keyboard_layout::x11_layout(self.connection(), |layout| layout.text(vk, shift, ctrl, alt))
        }
    }

    /// The keyboard: bit `k % 8` of byte `k / 8` is set while key code `k` is down
    /// (`xcb_query_keymap`). Xwayland knows keys only while one of its windows
    /// has the compositor's keyboard focus.
    pub fn keymap(&self) -> Option<[u8; 32]> {
        let mut keyboard = self.keyboard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((keys, at)) = keyboard.sample
            && at.elapsed() < std::time::Duration::from_millis(1)
        {
            return Some(keys);
        }
        let mut keys = self.raw_keymap()?;
        for (key, held) in keys.iter_mut().zip(&mut keyboard.held_at_focus) {
            *held &= *key;
            *key &= !*held;
        }
        keyboard.sample = Some((keys, std::time::Instant::now()));
        Some(keys)
    }

    pub fn ignore_held_keys(&self) {
        let mut keyboard = self.keyboard.lock().unwrap_or_else(|e| e.into_inner());
        keyboard.sample = None;
        if let Some(keys) = self.raw_keymap() {
            keyboard.held_at_focus = keys;
        }
    }

    fn raw_keymap(&self) -> Option<[u8; 32]> {
        Some(self.xcb.query_keymap().ok()?.reply().ok()?.keys)
    }

    pub fn focus(&self) -> Option<u32> {
        Some(self.xcb.get_input_focus().ok()?.reply().ok()?.focus)
    }

    /// An invisible window that only takes the X11 input focus: 1x1 off screen, input-only and
    /// override-redirect, so the window manager neither shows nor manages it, with the title's
    /// `WM_CLASS` and this process's `_NET_WM_PID`. Steam reads the game it routes Steam Input to
    /// from the focused X11 window's process; see [`crate::steam_focus`].
    pub fn create_focus_target(&self) -> Result<u32, String> {
        let attrs = x::CreateWindowAux::new().override_redirect(1);
        let window = self.window((-1, -1), (1, 1), x::WindowClass::INPUT_ONLY, &attrs)?;
        self.identify(window);
        self.map(window);
        Ok(window)
    }

    pub fn set_focus(&self, window: u32) -> bool {
        self.xcb
            .set_input_focus(x::InputFocus::POINTER_ROOT, window, x11rb::CURRENT_TIME)
            .is_ok_and(|c| c.check().is_ok())
    }

    pub fn has_error(&self) -> bool {
        self.xcb.has_error().is_some()
    }

    pub fn release_focus(&self) {
        self.set_focus(x::InputFocus::POINTER_ROOT.into());
    }

    /// Whether `focus` is a window some X11 client shows, such as the Steam client, as opposed
    /// to no window or the override-redirect window Xwayland and compositors park the focus on
    /// while a Wayland window has the keyboard. A window that vanished counts as shown, so a
    /// race never takes the focus from a real one.
    pub fn focus_is_on_app(&self, focus: u32) -> bool {
        if focus == 0 || focus == u32::from(x::InputFocus::POINTER_ROOT) || focus == self.root {
            return false;
        }
        let mut top = focus;
        for _ in 0..64 {
            let Some(tree) = self.xcb.query_tree(top).ok().and_then(|r| r.reply().ok()) else {
                return true;
            };
            if tree.parent == self.root || tree.parent == 0 {
                break;
            }
            top = tree.parent;
        }
        self.xcb
            .get_window_attributes(top)
            .ok()
            .and_then(|r| r.reply().ok())
            .is_none_or(|a| !a.override_redirect)
    }

    pub fn pointer(&self, window: u32) -> Option<Pointer> {
        let geometry = self.xcb.get_geometry(window).ok()?;
        let pointer = self.xcb.query_pointer(window).ok()?;
        let geometry = geometry.reply().ok()?;
        let pointer = pointer.reply().ok()?;
        use x::KeyButMask as Button;
        Some(Pointer {
            x: pointer.win_x.into(),
            y: pointer.win_y.into(),
            width: geometry.width.into(),
            height: geometry.height.into(),
            buttons: [Button::BUTTON1, Button::BUTTON3, Button::BUTTON2]
                .map(|b| pointer.mask.contains(b)),
            side: [false; 2],
            same_screen: pointer.same_screen,
        })
    }

    pub fn warp_pointer(&self, window: u32, x: i16, y: i16) {
        let _ = self.xcb.warp_pointer(x11rb::NONE, window, 0, 0, 0, 0, x, y);
        let _ = self.xcb.flush();
    }

    pub fn hide_cursor(&self, window: u32, hidden: bool) {
        let cursor = if hidden {
            self.blank_cursor().unwrap_or(0)
        } else {
            0
        };
        let _ = self
            .xcb
            .change_window_attributes(window, &x::ChangeWindowAttributesAux::new().cursor(cursor));
        let _ = self.xcb.flush();
    }

    fn blank_cursor(&self) -> Option<u32> {
        let mut blank = self.blank.lock().unwrap_or_else(|e| e.into_inner());
        if *blank == 0 {
            let c = &self.xcb;
            let pixmap = c.generate_id().ok()?;
            let gc = c.generate_id().ok()?;
            let cursor = c.generate_id().ok()?;
            c.create_pixmap(1, pixmap, self.root, 1, 1).ok()?;
            c.create_gc(gc, pixmap, &x::CreateGCAux::new().foreground(0))
                .ok()?;
            c.poly_fill_rectangle(
                pixmap,
                gc,
                &[x::Rectangle {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                }],
            )
            .ok()?;
            c.free_gc(gc).ok()?;
            c.create_cursor(cursor, pixmap, pixmap, 0, 0, 0, 0, 0, 0, 0, 0)
                .ok()?;
            c.free_pixmap(pixmap).ok()?;
            *blank = cursor;
        }
        Some(*blank)
    }

    fn close_event(&self, window: u32, format: u8, kind: u32, first: u32) -> Event {
        if format == 32 && kind == self.atoms.wm_protocols && first == self.atoms.wm_delete_window {
            Event::Close(window)
        } else {
            Event::Other(x::CLIENT_MESSAGE_EVENT)
        }
    }

    pub fn wait_event(&self) -> Option<Event> {
        let event = self.next_event()?;
        if matches!(event, Event::KeyPress { .. } | Event::KeyRelease { .. } | Event::Focus { .. }) {
            self.keyboard.lock().unwrap_or_else(|e| e.into_inner()).sample = None;
        }
        Some(event)
    }

    fn next_event(&self) -> Option<Event> {
        if let Some(owner) = &self.xlib {
            let mut e = xlib::XEvent { pad: [0; 24] };
            unsafe {
                (owner.api.XNextEvent)(owner.display, &mut e);
            }
            let kind = e.get_type();
            let window = unsafe { e.any.window as u32 };
            return Some(unsafe {
                match kind {
                    xlib::KeyPress => Event::KeyPress {
                        window,
                        keycode: e.key.keycode as u8,
                        state: e.key.state as u16,
                        time: e.key.time as u32,
                    },
                    xlib::KeyRelease => Event::KeyRelease {
                        window,
                        keycode: e.key.keycode as u8,
                        time: e.key.time as u32,
                    },
                    xlib::ButtonPress | xlib::ButtonRelease => Event::Button {
                        window,
                        button: e.button.button as u8,
                        pressed: kind == xlib::ButtonPress,
                    },
                    xlib::FocusIn | xlib::FocusOut
                        if e.focus_change.detail != xlib::NotifyPointer =>
                    {
                        Event::Focus {
                            window,
                            focused: kind == xlib::FocusIn,
                        }
                    }
                    xlib::ClientMessage => {
                        let m = e.client_message;
                        self.close_event(
                            window,
                            m.format as u8,
                            m.message_type as u32,
                            m.data.get_long(0) as u32,
                        )
                    }
                    _ => Event::Other(kind.try_into().unwrap_or(u8::MAX)),
                }
            });
        }
        let event = self.xcb.wait_for_event().ok()?;
        let kind = event.response_type();
        Some(match event {
            XcbEvent::Error(e) => Event::Error {
                code: e.error_code,
                sequence: e.sequence,
            },
            XcbEvent::KeyPress(e) => Event::KeyPress {
                window: e.event,
                keycode: e.detail,
                state: e.state.into(),
                time: e.time,
            },
            XcbEvent::KeyRelease(e) => Event::KeyRelease {
                window: e.event,
                keycode: e.detail,
                time: e.time,
            },
            XcbEvent::ButtonPress(e) | XcbEvent::ButtonRelease(e) => Event::Button {
                window: e.event,
                button: e.detail,
                pressed: kind == x::BUTTON_PRESS_EVENT,
            },
            XcbEvent::FocusIn(e) | XcbEvent::FocusOut(e)
                if e.detail != x::NotifyDetail::POINTER =>
            {
                Event::Focus {
                    window: e.event,
                    focused: kind == x::FOCUS_IN_EVENT,
                }
            }
            XcbEvent::ClientMessage(e) => {
                self.close_event(e.window, e.format, e.type_, e.data.as_data32()[0])
            }
            _ => Event::Other(kind),
        })
    }
}
