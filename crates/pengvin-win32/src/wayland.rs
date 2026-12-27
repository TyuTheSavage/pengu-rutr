//! All Wayland proxies live on a dedicated `wl_event_queue` (via a `wl_display`
//! wrapper), keeping our event thread isolated from Vulkan WSI's own queue.
//! Once the event loop starts, all proxy mutations are marshalled on that single
//! thread via an `eventfd`-woken command queue, while input queries (`focused`,
//! `keys_down`, `pointer`, `take_pointer_delta`, `client_size`) read local state
//! without blocking on the compositor.

use pengvin_probe::{Condvar, Mutex, MutexGuard};
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::OnceLock;
use pengvin_core::console_overlay;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use wayland_client::backend::protocol::{
    wl_argument as WlArgument, wl_interface as WlInterface, wl_message as WlMessage,
};
use wayland_client::protocol::{
    wl_compositor, wl_display, wl_keyboard, wl_output, wl_pointer, wl_registry, wl_seat, wl_surface,
};
use wayland_protocols::wp::content_type::v1::client::{
    wp_content_type_manager_v1, wp_content_type_v1,
};
use wayland_protocols::wp::cursor_shape::v1::client::{
    wp_cursor_shape_device_v1, wp_cursor_shape_manager_v1,
};
use wayland_protocols::wp::fractional_scale::v1::client::{
    wp_fractional_scale_manager_v1, wp_fractional_scale_v1,
};
use wayland_protocols::wp::idle_inhibit::zv1::client::{
    zwp_idle_inhibit_manager_v1, zwp_idle_inhibitor_v1,
};
use wayland_protocols::wp::pointer_constraints::zv1::client::{
    zwp_confined_pointer_v1, zwp_locked_pointer_v1, zwp_pointer_constraints_v1,
};
use wayland_protocols::wp::relative_pointer::zv1::client::{
    zwp_relative_pointer_manager_v1, zwp_relative_pointer_v1,
};
use wayland_protocols::wp::viewporter::client::{wp_viewport, wp_viewporter};
use wayland_protocols::xdg::decoration::zv1::client::{
    zxdg_decoration_manager_v1, zxdg_toplevel_decoration_v1,
};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

use crate::x11::Pointer;

mod answer;
mod color;
pub use answer::Question;
pub use color::Luminance;

type WlDisplay = c_void;
type WlEventQueue = c_void;
type WlProxy = c_void;

fn interface<P: wayland_client::Proxy>() -> &'static WlInterface {
    P::interface().c_ptr.expect("Wayland C protocol descriptor")
}

type WlDispatcherFunc = unsafe extern "C" fn(
    user_data: *const c_void,
    target: *mut c_void,
    opcode: u32,
    msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int;

const WL_MARSHAL_FLAG_DESTROY: u32 = 1 << 0;

const BTN_LEFT: u32 = 0x110;
const BTN_RIGHT: u32 = 0x111;
const BTN_MIDDLE: u32 = 0x112;
const BTN_SIDE: u32 = 0x113;
const BTN_EXTRA: u32 = 0x114;
const BTN_FORWARD: u32 = 0x115;
const BTN_BACK: u32 = 0x116;
/// `wl_pointer.axis`'s vertical scroll, and how far one wheel notch scrolls where the compositor
/// sends no `axis_discrete` (libinput's 15 degrees per notch).
const SCROLL_PER_NOTCH: f64 = 15.0;

struct Wayland {
    display_connect: unsafe extern "C" fn(*const c_char) -> *mut WlDisplay,
    display_disconnect: unsafe extern "C" fn(*mut WlDisplay),
    display_get_fd: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    display_flush: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    display_roundtrip_queue: unsafe extern "C" fn(*mut WlDisplay, *mut WlEventQueue) -> c_int,
    display_dispatch_queue_pending:
        unsafe extern "C" fn(*mut WlDisplay, *mut WlEventQueue) -> c_int,
    display_prepare_read_queue: unsafe extern "C" fn(*mut WlDisplay, *mut WlEventQueue) -> c_int,
    display_read_events: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    display_cancel_read: unsafe extern "C" fn(*mut WlDisplay),
    display_get_error: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    display_create_queue: unsafe extern "C" fn(*mut WlDisplay) -> *mut WlEventQueue,
    event_queue_destroy: unsafe extern "C" fn(*mut WlEventQueue),
    proxy_create_wrapper: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    proxy_wrapper_destroy: unsafe extern "C" fn(*mut c_void),
    proxy_set_queue: unsafe extern "C" fn(*mut WlProxy, *mut WlEventQueue),
    proxy_get_version: unsafe extern "C" fn(*mut WlProxy) -> u32,
    proxy_destroy: unsafe extern "C" fn(*mut WlProxy),
    proxy_add_dispatcher:
        unsafe extern "C" fn(*mut WlProxy, WlDispatcherFunc, *const c_void, *mut c_void) -> c_int,
    proxy_marshal_array_flags: unsafe extern "C" fn(
        *mut WlProxy,
        u32,
        *const WlInterface,
        u32,
        u32,
        *mut WlArgument,
    ) -> *mut WlProxy,

    wl_output_interface: *const WlInterface,
}

// SAFETY: `Wayland` holds only immutable function pointers and `'static`
// protocol descriptors created once during `load()`.
unsafe impl Send for Wayland {}
// SAFETY: as above.
unsafe impl Sync for Wayland {}

impl Wayland {
    unsafe fn bind(
        &self,
        registry: *mut WlProxy,
        name: u32,
        interface: *const WlInterface,
        version: u32,
    ) -> *mut WlProxy {
        unsafe {
            let mut args = [
                WlArgument { u: name },
                WlArgument {
                    s: (*interface).name,
                },
                WlArgument { u: version },
                WlArgument { o: ptr::null() },
            ];
            (self.proxy_marshal_array_flags)(
                registry,
                wl_registry::REQ_BIND_OPCODE.into(),
                interface,
                version,
                0,
                args.as_mut_ptr(),
            )
        }
    }

    unsafe fn send(
        &self,
        proxy: *mut WlProxy,
        opcode: u16,
        object: *const WlInterface,
        args: &mut [WlArgument],
    ) -> *mut WlProxy {
        unsafe {
            (self.proxy_marshal_array_flags)(
                proxy,
                opcode.into(),
                object,
                (self.proxy_get_version)(proxy),
                0,
                args.as_mut_ptr(),
            )
        }
    }
}

const NOT_FOUND: &str = "libwayland-client.so.0 not found";

fn wayland() -> Result<&'static Wayland, String> {
    static WL: OnceLock<Result<Wayland, String>> = OnceLock::new();
    WL.get_or_init(load).as_ref().map_err(Clone::clone)
}

fn load() -> Result<Wayland, String> {
    // SAFETY: loading a system library by soname; it stays loaded for the
    // life of the process.
    let lib = unsafe {
        libc::dlopen(
            c"libwayland-client.so.0".as_ptr(),
            libc::RTLD_NOW | libc::RTLD_LOCAL,
        )
    };
    if lib.is_null() {
        return Err(NOT_FOUND.into());
    }
    let sym = |name: &CStr| {
        // SAFETY: `lib` is a live handle; `name` is NUL-terminated.
        let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
        if p.is_null() {
            Err(format!(
                "libwayland-client.so.0 has no {}",
                name.to_string_lossy()
            ))
        } else {
            Ok(p)
        }
    };
    unsafe fn function<F>(p: *mut c_void) -> F {
        assert_eq!(size_of::<F>(), size_of::<*mut c_void>());
        // SAFETY: the caller's contract: `p` is a function of type `F`.
        unsafe { std::mem::transmute_copy(&p) }
    }

    let wl_output_interface = sym(c"wl_output_interface")?.cast::<WlInterface>();

    // SAFETY: each symbol is libwayland-client's function of that name,
    // verified against wayland-client-core.h.
    unsafe {
        Ok(Wayland {
            display_connect: function(sym(c"wl_display_connect")?),
            display_disconnect: function(sym(c"wl_display_disconnect")?),
            display_get_fd: function(sym(c"wl_display_get_fd")?),
            display_flush: function(sym(c"wl_display_flush")?),
            display_roundtrip_queue: function(sym(c"wl_display_roundtrip_queue")?),
            display_dispatch_queue_pending: function(sym(c"wl_display_dispatch_queue_pending")?),
            display_prepare_read_queue: function(sym(c"wl_display_prepare_read_queue")?),
            display_read_events: function(sym(c"wl_display_read_events")?),
            display_cancel_read: function(sym(c"wl_display_cancel_read")?),
            display_get_error: function(sym(c"wl_display_get_error")?),
            display_create_queue: function(sym(c"wl_display_create_queue")?),
            event_queue_destroy: function(sym(c"wl_event_queue_destroy")?),
            proxy_create_wrapper: function(sym(c"wl_proxy_create_wrapper")?),
            proxy_wrapper_destroy: function(sym(c"wl_proxy_wrapper_destroy")?),
            proxy_set_queue: function(sym(c"wl_proxy_set_queue")?),
            proxy_get_version: function(sym(c"wl_proxy_get_version")?),
            proxy_destroy: function(sym(c"wl_proxy_destroy")?),
            proxy_add_dispatcher: function(sym(c"wl_proxy_add_dispatcher")?),
            proxy_marshal_array_flags: function(sym(c"wl_proxy_marshal_array_flags")?),
            wl_output_interface,
        })
    }
}

fn fixed_to_f64(f: i32) -> f64 {
    f64::from(f) / 256.0
}

fn fixed_to_i32(f: i32) -> i32 {
    f / 256
}

#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    Close,
    ToggleFullscreen,
}

/// Commands queued from other threads and executed on the Wayland event thread
/// so all Wayland proxies stay owned by one thread.
enum PendingOp {
    Map,
    HideCursor(bool),
    SetPointerLocked(bool),
    CursorHint(i32, i32),
    SetPointerConfined(bool),
    SetFullscreen(bool),
    SetPicture((u32, u32)),
    RequestClose,
}

fn fit_within((w, h): (u32, u32), (bw, bh): (u32, u32)) -> (u32, u32) {
    let scale = f64::min(
        f64::from(bw) / f64::from(w.max(1)),
        f64::from(bh) / f64::from(h.max(1)),
    );
    (
        ((f64::from(w) * scale).round() as u32).clamp(1, bw.max(1)),
        ((f64::from(h) * scale).round() as u32).clamp(1, bh.max(1)),
    )
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Output {
    id: usize,
    name: Option<String>,
    mode: Option<(u32, u32)>,
    transform: i32,
    scale: i32,
}

impl Output {
    /// The output's size in pixels as the desktop shows it: the mode, turned for 90 and 270
    /// degrees (a portrait monitor is driven at 1920x1080 and shows 1080x1920).
    fn pixels(&self) -> Option<(u32, u32)> {
        self.mode.map(|(w, h)| {
            if self.transform & 1 == 1 {
                (h, w)
            } else {
                (w, h)
            }
        })
    }
}

fn shows_at_scale((pw, ph): (u32, u32), (lw, lh): (u32, u32)) -> bool {
    let cross = (u64::from(pw) * u64::from(lh)).abs_diff(u64::from(ph) * u64::from(lw));
    pw >= lw && ph >= lh && cross <= u64::from(pw.max(ph))
}

struct WindowState {
    outputs: Vec<Output>,
    wanted_output: Option<String>,
    entered: Option<usize>,
    logical: Option<(u32, u32)>,
    client_width: u32,
    client_height: u32,
    pending_width: i32,
    pending_height: i32,
    configured: bool,
    asked_size: (u32, u32),
    fixed_output: Option<(u32, u32)>,
    picture: Option<(u32, u32)>,
    compositor_size: Option<(u32, u32)>,
    fullscreen: bool,
    has_viewport: bool,
    preferred_scale: Option<u32>,
    destination: Option<(u32, u32)>,
    destination_sent: Option<(u32, u32)>,
    hidden: bool,
    keyboard_focus: bool,
    keys_down: Vec<u32>,
    keyboard_layout: Option<crate::keyboard_layout::Layout>,
    pointer_entered: bool,
    pointer_enter_serial: u32,
    pointer_x: i32,
    pointer_y: i32,
    pointer_last_f: Option<(f64, f64)>,
    buttons: [bool; 3],
    side: [bool; 2],
    wheel: i32,
    scroll: f64,
    frame_discrete: Option<i32>,
    frame_distance: f64,
    cursor_hidden: bool,
    pointer_locked: bool,
    has_relative_pointer: bool,
    rel_dx: f64,
    rel_dy: f64,
    events: VecDeque<Event>,
}

impl WindowState {
    fn new() -> Self {
        Self {
            outputs: Vec::new(),
            wanted_output: None,
            entered: None,
            logical: None,
            client_width: 0,
            client_height: 0,
            pending_width: 0,
            pending_height: 0,
            configured: false,
            asked_size: (0, 0),
            fixed_output: None,
            picture: None,
            compositor_size: None,
            fullscreen: false,
            has_viewport: false,
            preferred_scale: None,
            destination: None,
            destination_sent: None,
            hidden: false,
            keyboard_focus: false,
            keys_down: Vec::new(),
            keyboard_layout: None,
            pointer_entered: false,
            pointer_enter_serial: 0,
            pointer_x: 0,
            pointer_y: 0,
            pointer_last_f: None,
            buttons: [false; 3],
            side: [false; 2],
            wheel: 0,
            scroll: 0.0,
            frame_discrete: None,
            frame_distance: 0.0,
            cursor_hidden: false,
            pointer_locked: false,
            has_relative_pointer: false,
            rel_dx: 0.0,
            rel_dy: 0.0,
            events: VecDeque::new(),
        }
    }

    fn set_initial_size(&mut self, width: u16, height: u16) {
        self.asked_size = (u32::from(width.max(1)), u32::from(height.max(1)));
        (self.client_width, self.client_height) = self.fixed_output.unwrap_or(self.asked_size);
        self.pending_width = 0;
        self.pending_height = 0;
        self.configured = false;
    }

    fn size_line(&self) -> String {
        fn size(size: Option<(u32, u32)>) -> String {
            size.map_or_else(|| "none".to_string(), |(w, h)| format!("{w}x{h}"))
        }
        format!(
            "asked={}x{} compositor={} screen={}",
            self.asked_size.0,
            self.asked_size.1,
            size(self.compositor_size),
            size(self.screen_output().and_then(Output::pixels)),
        )
    }

    fn output_mut(&mut self, id: usize) -> &mut Output {
        if let Some(at) = self.outputs.iter().position(|o| o.id == id) {
            return &mut self.outputs[at];
        }
        self.outputs.push(Output {
            id,
            scale: 1,
            ..Output::default()
        });
        self.outputs.last_mut().expect("just pushed")
    }

    fn on_output_geometry(&mut self, id: usize, transform: i32) {
        self.output_mut(id).transform = transform;
    }

    fn on_output_mode(&mut self, id: usize, flags: u32, width: i32, height: i32) {
        if flags & wl_output::Mode::Current.bits() == 0 || width <= 0 || height <= 0 {
            return;
        }
        self.output_mut(id).mode = Some((width as u32, height as u32));
    }

    fn on_output_scale(&mut self, id: usize, scale: i32) {
        self.output_mut(id).scale = scale;
    }

    fn on_output_name(&mut self, id: usize, name: String) {
        self.output_mut(id).name = Some(name);
    }

    fn entered_output(&self) -> Option<&Output> {
        let id = self.entered?;
        self.outputs.iter().find(|o| o.id == id)
    }

    /// The output the title is sized for: the one `display.monitor` names, else the output the
    /// surface has entered (for Automatic / compositor-placed fullscreen), else the first output.
    fn screen_output(&self) -> Option<&Output> {
        self.named_output()
            .or_else(|| self.entered_output())
            .or(self.outputs.first())
    }

    fn named_output(&self) -> Option<&Output> {
        let wanted = self.wanted_output.as_deref()?;
        self.outputs
            .iter()
            .find(|o| o.name.as_deref() == Some(wanted))
    }

    /// The outputs the title's window may be shown on: the one its surface has entered; before that, the one
    /// `display.monitor` names if the window opens fullscreen (the compositor is asked for that one). Otherwise all
    /// of them: the compositor places the window, and which output it takes is not known until the surface enters
    /// one.
    fn possible_outputs(&self, opens_fullscreen: bool) -> Vec<usize> {
        match self.entered.or(self
            .named_output()
            .filter(|_| opens_fullscreen)
            .map(|o| o.id))
        {
            Some(id) => vec![id],
            None => self.outputs.iter().map(|o| o.id).collect(),
        }
    }

    fn screen_size(&self) -> Option<(u16, u16)> {
        self.screen_output().and_then(Output::pixels).map(|(w, h)| {
            (
                w.min(u32::from(u16::MAX)) as u16,
                h.min(u32::from(u16::MAX)) as u16,
            )
        })
    }

    fn fullscreen_pixels(&self, logical: (u32, u32)) -> Option<(u32, u32)> {
        if let Some(named) = self.named_output() {
            return named.pixels();
        }
        if let Some(entered) = self
            .entered
            .and_then(|id| self.outputs.iter().find(|o| o.id == id))
        {
            return entered.pixels();
        }
        let mut fits = self
            .outputs
            .iter()
            .filter_map(Output::pixels)
            .filter(|&p| shows_at_scale(p, logical));
        let first = fits.next()?;
        fits.all(|p| p == first).then_some(first)
    }

    fn size_for(&mut self, configured: (u32, u32)) {
        if let Some(output) = self.fixed_output {
            self.destination = Some(fit_within(output, configured));
            return;
        }
        let scale = self.windowed_scale();
        if scale > 120 {
            let pixels = |l: u32| ((u64::from(l) * u64::from(scale) + 60) / 120) as u32;
            self.client_width = pixels(configured.0);
            self.client_height = pixels(configured.1);
            self.destination = Some(configured);
            return;
        }
        let scaled_ok = self.fullscreen && self.has_viewport;
        let bound = if scaled_ok {
            self.logical = Some(configured);
            self.fullscreen_pixels(configured).unwrap_or(configured)
        } else {
            configured
        };
        let (w, h) = self
            .picture
            .filter(|&picture| {
                scaled_ok
                    && picture.0 <= bound.0
                    && picture.1 <= bound.1
                    && fit_within(picture, configured) == configured
            })
            .unwrap_or(bound);
        self.client_width = w;
        self.client_height = h;
        let scaled = scaled_ok && (w, h) != configured;
        self.destination = scaled.then(|| fit_within((w, h), configured));
    }

    fn screen_scale(&self) -> u32 {
        self.screen_output().map_or(1, |o| o.scale.max(1) as u32)
    }

    fn windowed_scale(&self) -> u32 {
        if self.has_viewport && !self.fullscreen {
            self.preferred_scale
                .unwrap_or_else(|| self.screen_scale() * 120)
        } else {
            120
        }
    }

    fn on_preferred_scale(&mut self, scale: u32) -> bool {
        self.preferred_scale = (scale > 0).then_some(scale);
        if self.fullscreen || !self.configured {
            return false;
        }
        let before = (self.client_width, self.client_height, self.destination);
        match self.compositor_size {
            Some(configured) => self.size_for(configured),
            None => self.destination = self.windowed_destination(),
        }
        before != (self.client_width, self.client_height, self.destination)
            || self.destination != self.destination_sent
    }

    /// down, so the surface never shows larger than the buffer's pixels (a size of 1 stays 1).
    fn windowed_destination(&self) -> Option<(u32, u32)> {
        let scale = u64::from(self.windowed_scale());
        let logical = |p: u32| ((u64::from(p) * 120 / scale) as u32).max(1);
        if let Some(output) = self.fixed_output {
            let (w, h) = self.asked_size;
            return Some(fit_within(output, (logical(w), logical(h))));
        }
        (scale > 120).then(|| (logical(self.client_width), logical(self.client_height)))
    }

    fn on_picture(&mut self, picture: (u32, u32)) -> bool {
        self.picture = Some(picture);
        self.refit()
    }

    fn on_surface_enter(&mut self, id: usize) -> bool {
        self.entered = Some(id);
        self.refit()
    }

    fn refit(&mut self) -> bool {
        let Some(logical) = self.logical.filter(|_| self.fullscreen && self.configured) else {
            return false;
        };
        let before = (self.client_width, self.client_height, self.destination);
        self.size_for(logical);
        before != (self.client_width, self.client_height, self.destination)
    }

    fn describe_output(&self, id: usize) -> String {
        let Some(o) = self.outputs.iter().find(|o| o.id == id) else {
            return "?".into();
        };
        let (w, h) = o.pixels().unwrap_or((0, 0));
        format!(
            "{} {w}x{h} scale {}",
            o.name.as_deref().unwrap_or("?"),
            o.scale
        )
    }

    fn describe_outputs(&self) -> (String, String) {
        let all = self
            .outputs
            .iter()
            .map(|o| self.describe_output(o.id))
            .collect::<Vec<_>>()
            .join(", ");
        let chosen = match (
            self.wanted_output.as_deref(),
            self.named_output(),
            self.screen_output(),
        ) {
            (Some(_), Some(o), _) => self.describe_output(o.id),
            (_, _, None) => "the compositor chooses (no outputs yet)".into(),
            (Some(wanted), None, Some(o)) => {
                format!(
                    "{wanted} is not one of them: the first, {}",
                    self.describe_output(o.id)
                )
            }
            (None, _, _) => "compositor chooses output (display.monitor not set)".into(),
        };
        (all, chosen)
    }

    fn on_surface_leave(&mut self, id: usize) {
        if self.entered == Some(id) {
            self.entered = None;
        }
    }

    fn on_toplevel_configure(&mut self, width: i32, height: i32, hidden: bool) {
        self.pending_width = width;
        self.pending_height = height;
        self.hidden = hidden;
    }

    fn on_surface_configure(&mut self) -> (u32, u32) {
        if self.pending_width > 0 && self.pending_height > 0 {
            let configured = (self.pending_width as u32, self.pending_height as u32);
            self.compositor_size = Some(configured);
            self.size_for(configured);
        } else if !self.fullscreen {
            self.destination = self.windowed_destination();
        }
        self.pending_width = 0;
        self.pending_height = 0;
        self.configured = true;
        (self.client_width, self.client_height)
    }

    fn take_destination_change(&mut self) -> Option<Option<(u32, u32)>> {
        (self.destination != self.destination_sent).then(|| {
            self.destination_sent = self.destination;
            self.destination
        })
    }

    fn on_toplevel_close(&mut self) {
        self.events.push_back(Event::Close);
    }

    fn on_keyboard_enter(&mut self) {
        self.keyboard_focus = true;
        crate::steam_focus::keyboard_focus(true);
        self.keys_down.clear();
    }

    fn on_keyboard_leave(&mut self) {
        self.keyboard_focus = false;
        crate::steam_focus::keyboard_focus(false);
        self.keys_down.clear();
    }

    fn display_awake(&self) -> bool {
        self.keyboard_focus
    }

    fn on_keyboard_key(&mut self, evdev: u32, state: u32) {
        if state == wl_keyboard::KeyState::Released as u32 {
            self.keys_down.retain(|&k| k != evdev);
        } else if !self.keys_down.contains(&evdev) {
            self.keys_down.push(evdev);
            if evdev == 28 && (self.keys_down.contains(&56) || self.keys_down.contains(&100)) {
                self.events.push_back(Event::ToggleFullscreen);
            } else if let Some(vk) = crate::keys::virtual_key_evdev(evdev) {
                // Already holding the display state lock, so read its layout directly.
                let shift = self.keys_down.contains(&42) || self.keys_down.contains(&54);
                console_overlay::press(
                    vk,
                    || match &self.keyboard_layout {
                        Some(layout) => char::from_u32(layout.character(vk)),
                        None => crate::window::char_for(vk, shift),
                    },
                    || self.keys_down.clear(),
                );
            }
        }
    }

    fn on_pointer_enter(&mut self, serial: u32, sx: i32, sy: i32) {
        self.pointer_entered = true;
        self.pointer_enter_serial = serial;
        self.pointer_x = fixed_to_i32(sx);
        self.pointer_y = fixed_to_i32(sy);
        self.pointer_last_f = Some((fixed_to_f64(sx), fixed_to_f64(sy)));
    }

    fn on_pointer_leave(&mut self) {
        self.pointer_entered = false;
        self.pointer_last_f = None;
        if !self.pointer_locked {
            self.buttons = [false; 3];
            self.side = [false; 2];
        }
    }

    fn on_pointer_motion(&mut self, sx: i32, sy: i32) {
        let fx = fixed_to_f64(sx);
        let fy = fixed_to_f64(sy);
        if self.pointer_locked
            && !self.has_relative_pointer
            && let Some((lx, ly)) = self.pointer_last_f
        {
            self.rel_dx += fx - lx;
            self.rel_dy += fy - ly;
        }
        self.pointer_last_f = Some((fx, fy));
        self.pointer_x = fixed_to_i32(sx);
        self.pointer_y = fixed_to_i32(sy);
    }

    fn on_pointer_button(&mut self, button: u32, state: u32) {
        let pressed = state == wl_pointer::ButtonState::Pressed as u32;
        match button {
            BTN_LEFT => self.buttons[0] = pressed,
            BTN_RIGHT => self.buttons[1] = pressed,
            BTN_MIDDLE => self.buttons[2] = pressed,
            BTN_SIDE | BTN_BACK => self.side[0] = pressed,
            BTN_EXTRA | BTN_FORWARD => self.side[1] = pressed,
            _ => {}
        }
    }

    fn on_pointer_axis_discrete(&mut self, axis: u32, discrete: i32) {
        if axis == wl_pointer::Axis::VerticalScroll as u32 {
            self.frame_discrete = Some(self.frame_discrete.unwrap_or(0).saturating_add(discrete));
        }
    }

    fn on_pointer_axis(&mut self, axis: u32, value: i32, framed: bool) {
        if axis == wl_pointer::Axis::VerticalScroll as u32 {
            self.frame_distance += fixed_to_f64(value);
            // Pointers before version 5 have no frame event.
            if !framed {
                self.on_pointer_frame();
            }
        }
    }

    // Hyprland can send distance before the matching discrete count.
    // Wait for both before publishing any scroll to the input poller.
    fn on_pointer_frame(&mut self) {
        let distance = std::mem::take(&mut self.frame_distance);
        if let Some(ticks) = self.frame_discrete.take() {
            self.wheel = self.wheel.saturating_sub(ticks);
        } else if distance != 0.0 {
            self.scroll += distance;
            let notches = (self.scroll / SCROLL_PER_NOTCH).trunc();
            self.scroll -= notches * SCROLL_PER_NOTCH;
            self.wheel = self.wheel.saturating_sub(notches as i32);
        }
    }

    fn take_wheel(&mut self) -> i32 {
        std::mem::take(&mut self.wheel)
    }

    fn on_relative_motion(&mut self, dx_unaccel: i32, dy_unaccel: i32) {
        if self.pointer_locked {
            self.rel_dx += fixed_to_f64(dx_unaccel);
            self.rel_dy += fixed_to_f64(dy_unaccel);
        }
    }

    fn set_pointer_locked(&mut self, locked: bool) {
        self.pointer_locked = locked;
        self.cursor_hidden = locked;
        self.rel_dx = 0.0;
        self.rel_dy = 0.0;
    }

    fn take_pointer_delta(&mut self) -> (i32, i32) {
        let ix = self.rel_dx.trunc() as i32;
        let iy = self.rel_dy.trunc() as i32;
        self.rel_dx -= f64::from(ix);
        self.rel_dy -= f64::from(iy);
        (ix, iy)
    }

    fn pointer_snapshot(&self) -> Option<Pointer> {
        if self.client_width == 0 || self.client_height == 0 {
            return None;
        }
        // The pointer is in surface coordinates: with a viewport destination, the surface is that
        // size, not the client's.
        let (width, height) = self
            .destination_sent
            .unwrap_or((self.client_width, self.client_height));
        Some(Pointer {
            x: self.pointer_x,
            y: self.pointer_y,
            width: width as i32,
            height: height as i32,
            buttons: self.buttons,
            side: self.side,
            same_screen: self.pointer_entered,
        })
    }
}

/// Wayland proxies owned by the connection (mutated only during `open`/
/// `create_window` before the event thread starts, and solely by the event
/// thread afterwards).
struct Proxies {
    registry: *mut WlProxy,
    compositor: *mut WlProxy,
    xdg_wm_base: *mut WlProxy,
    decoration_manager: *mut WlProxy,
    relative_pointer_manager: *mut WlProxy,
    pointer_constraints: *mut WlProxy,
    cursor_shape_manager: *mut WlProxy,
    idle_inhibit_manager: *mut WlProxy,
    viewporter: *mut WlProxy,
    fractional_scale_manager: *mut WlProxy,
    content_type_manager: *mut WlProxy,
    seat: *mut WlProxy,
    outputs: Vec<*mut WlProxy>,
    keyboard: *mut WlProxy,
    pointer: *mut WlProxy,
    relative_pointer: *mut WlProxy,
    cursor_shape_device: *mut WlProxy,
    idle_inhibitor: *mut WlProxy,
    locked_pointer: *mut WlProxy,
    confined_pointer: *mut WlProxy,
    surface: *mut WlProxy,
    xdg_surface: *mut WlProxy,
    xdg_toplevel: *mut WlProxy,
    decoration: *mut WlProxy,
    viewport: *mut WlProxy,
    fractional_scale: *mut WlProxy,
    content_type: *mut WlProxy,
}

impl Proxies {
    fn new() -> Self {
        Self {
            registry: ptr::null_mut(),
            compositor: ptr::null_mut(),
            xdg_wm_base: ptr::null_mut(),
            decoration_manager: ptr::null_mut(),
            relative_pointer_manager: ptr::null_mut(),
            pointer_constraints: ptr::null_mut(),
            cursor_shape_manager: ptr::null_mut(),
            idle_inhibit_manager: ptr::null_mut(),
            viewporter: ptr::null_mut(),
            fractional_scale_manager: ptr::null_mut(),
            content_type_manager: ptr::null_mut(),
            seat: ptr::null_mut(),
            outputs: Vec::new(),
            keyboard: ptr::null_mut(),
            pointer: ptr::null_mut(),
            relative_pointer: ptr::null_mut(),
            cursor_shape_device: ptr::null_mut(),
            idle_inhibitor: ptr::null_mut(),
            locked_pointer: ptr::null_mut(),
            confined_pointer: ptr::null_mut(),
            surface: ptr::null_mut(),
            xdg_surface: ptr::null_mut(),
            xdg_toplevel: ptr::null_mut(),
            decoration: ptr::null_mut(),
            viewport: ptr::null_mut(),
            fractional_scale: ptr::null_mut(),
            content_type: ptr::null_mut(),
        }
    }
}

/// Heap-pinned shared data whose address is passed as `dispatcher_data` to
/// `libwayland-client`. Never moved while `Display` is alive.
struct Inner {
    wl: &'static Wayland,
    proxies: Mutex<Proxies>,
    state: Mutex<WindowState>,
    configured_cv: Condvar,
    client_size_packed: AtomicU64,
    pending_ops: Mutex<Option<Vec<PendingOp>>>,
    wake_fd: c_int,
}

impl Inner {
    fn state(&self) -> MutexGuard<'_, WindowState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn proxies(&self) -> MutexGuard<'_, Proxies> {
        self.proxies.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pending(&self) -> MutexGuard<'_, Option<Vec<PendingOp>>> {
        self.pending_ops.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pack_size(w: u32, h: u32) -> u64 {
        (u64::from(w) << 32) | u64::from(h)
    }

    fn fullscreen_output(&self) -> *mut WlProxy {
        let state = self.state();
        if state.wanted_output.is_none() {
            ptr::null_mut()
        } else {
            state
                .screen_output()
                .map_or(ptr::null_mut(), |o| o.id as *mut WlProxy)
        }
    }

    fn store_client_size(&self, w: u32, h: u32) {
        self.client_size_packed
            .store(Self::pack_size(w, h), Ordering::Release);
    }

    fn wake(&self) {
        let one = 1u64;
        // SAFETY: `wake_fd` is a valid non-blocking eventfd.
        let _ = unsafe { libc::write(self.wake_fd, (&raw const one).cast(), size_of::<u64>()) };
    }

    /// Destroys a proxy via a destructor request (`opcode`) if its version is
    /// at least `since`, otherwise via `wl_proxy_destroy`.
    unsafe fn destroy_proxy(&self, proxy: *mut WlProxy, release_opcode: Option<(u32, u32)>) {
        if proxy.is_null() {
            return;
        }
        // SAFETY: `proxy` is a live wl_proxy owned by `self`.
        unsafe {
            let version = (self.wl.proxy_get_version)(proxy);
            if let Some((opcode, since)) = release_opcode
                && version >= since
            {
                (self.wl.proxy_marshal_array_flags)(
                    proxy,
                    opcode,
                    ptr::null(),
                    version,
                    WL_MARSHAL_FLAG_DESTROY,
                    ptr::null_mut(),
                );
            } else {
                (self.wl.proxy_destroy)(proxy);
            }
        }
    }

    unsafe fn attach_pointer_extensions(&self, proxies: &mut Proxies) {
        let self_ptr = ptr::from_ref(self).cast::<c_void>();
        if proxies.pointer.is_null() {
            return;
        }
        // SAFETY: all non-null proxies are live and bound on our queue.
        unsafe {
            if proxies.relative_pointer.is_null() && !proxies.relative_pointer_manager.is_null() {
                let mut args = [
                    WlArgument { o: ptr::null() },
                    WlArgument { o: proxies.pointer },
                ];
                let rp = self.wl.send(
                    proxies.relative_pointer_manager,
                    zwp_relative_pointer_manager_v1::REQ_GET_RELATIVE_POINTER_OPCODE,
                    interface::<zwp_relative_pointer_v1::ZwpRelativePointerV1>(),
                    &mut args,
                );
                if !rp.is_null() {
                    (self.wl.proxy_add_dispatcher)(
                        rp,
                        dispatch_relative_pointer,
                        self_ptr,
                        self_ptr.cast_mut(),
                    );
                    proxies.relative_pointer = rp;
                    self.state().has_relative_pointer = true;
                }
            }
            if proxies.cursor_shape_device.is_null() && !proxies.cursor_shape_manager.is_null() {
                let mut args = [
                    WlArgument { o: ptr::null() },
                    WlArgument { o: proxies.pointer },
                ];
                let dev = self.wl.send(
                    proxies.cursor_shape_manager,
                    wp_cursor_shape_manager_v1::REQ_GET_POINTER_OPCODE,
                    interface::<wp_cursor_shape_device_v1::WpCursorShapeDeviceV1>(),
                    &mut args,
                );
                if !dev.is_null() {
                    proxies.cursor_shape_device = dev;
                }
            }
        }
    }

    unsafe fn apply_cursor_visibility(&self, hidden: bool) {
        let (entered, serial) = {
            let st = self.state();
            (st.pointer_entered, st.pointer_enter_serial)
        };
        if !entered {
            return;
        }
        let (pointer, cursor_shape_device) = {
            let p = self.proxies();
            (p.pointer, p.cursor_shape_device)
        };
        if pointer.is_null() {
            return;
        }
        // SAFETY: `pointer` (and optional `cursor_shape_device`) are live proxies
        // called on the event thread.
        unsafe {
            if hidden {
                let mut args = [
                    WlArgument { u: serial },
                    WlArgument { o: ptr::null() },
                    WlArgument { i: 0 },
                    WlArgument { i: 0 },
                ];
                self.wl.send(
                    pointer,
                    wl_pointer::REQ_SET_CURSOR_OPCODE,
                    ptr::null(),
                    &mut args,
                );
            } else if !cursor_shape_device.is_null() {
                let mut args = [
                    WlArgument { u: serial },
                    WlArgument {
                        u: wp_cursor_shape_device_v1::Shape::Default as u32,
                    },
                ];
                self.wl.send(
                    cursor_shape_device,
                    wp_cursor_shape_device_v1::REQ_SET_SHAPE_OPCODE,
                    ptr::null(),
                    &mut args,
                );
            }
        }
    }

    /// (`zwp_locked_pointer_v1.set_cursor_position_hint`): double-buffered, it takes effect at the
    /// surface's next commit (the next present), so a release must come after one. Nothing
    /// without a lock.
    unsafe fn apply_cursor_hint(&self, x: i32, y: i32) {
        let proxies = self.proxies();
        if proxies.locked_pointer.is_null() {
            return;
        }
        let mut args = [WlArgument { f: x }, WlArgument { f: y }];
        // SAFETY: the lock proxy is owned by this (the event) thread.
        unsafe {
            self.wl.send(
                proxies.locked_pointer,
                zwp_locked_pointer_v1::REQ_SET_CURSOR_POSITION_HINT_OPCODE,
                ptr::null(),
                &mut args,
            );
        }
    }

    /// the whole surface), or ends that. A pointer takes one constraint at a time: a lock is let go
    /// first. On the event thread.
    unsafe fn apply_pointer_confine(&self, confined: bool) {
        let self_ptr = ptr::from_ref(self).cast::<c_void>();
        // SAFETY: proxies are mutated only on the event thread.
        unsafe {
            let mut proxies = self.proxies();
            if confined {
                if !proxies.locked_pointer.is_null() {
                    let lp = std::mem::replace(&mut proxies.locked_pointer, ptr::null_mut());
                    self.destroy_proxy(
                        lp,
                        Some((zwp_locked_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
                    );
                }
                if proxies.confined_pointer.is_null()
                    && !proxies.pointer_constraints.is_null()
                    && !proxies.surface.is_null()
                    && !proxies.pointer.is_null()
                {
                    let mut args = [
                        WlArgument { o: ptr::null() },
                        WlArgument { o: proxies.surface },
                        WlArgument { o: proxies.pointer },
                        WlArgument { o: ptr::null() },
                        WlArgument {
                            u: zwp_pointer_constraints_v1::Lifetime::Persistent as u32,
                        },
                    ];
                    let cp = self.wl.send(
                        proxies.pointer_constraints,
                        zwp_pointer_constraints_v1::REQ_CONFINE_POINTER_OPCODE,
                        interface::<zwp_confined_pointer_v1::ZwpConfinedPointerV1>(),
                        &mut args,
                    );
                    if !cp.is_null() {
                        (self.wl.proxy_add_dispatcher)(
                            cp,
                            dispatch_confined_pointer,
                            self_ptr,
                            self_ptr.cast_mut(),
                        );
                        proxies.confined_pointer = cp;
                    }
                }
                drop(proxies);
                self.apply_cursor_visibility(false);
            } else if !proxies.confined_pointer.is_null() {
                let cp = std::mem::replace(&mut proxies.confined_pointer, ptr::null_mut());
                self.destroy_proxy(
                    cp,
                    Some((zwp_confined_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
                );
            }
        }
    }

    /// visibility on the event thread. A confinement is ended first (one constraint at a time).
    unsafe fn apply_pointer_lock(&self, locked: bool) {
        let self_ptr = ptr::from_ref(self).cast::<c_void>();
        // SAFETY: proxies are mutated only on the event thread.
        unsafe {
            let mut proxies = self.proxies();
            if locked && !proxies.confined_pointer.is_null() {
                let cp = std::mem::replace(&mut proxies.confined_pointer, ptr::null_mut());
                self.destroy_proxy(
                    cp,
                    Some((zwp_confined_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
                );
            }
            if locked {
                if proxies.locked_pointer.is_null()
                    && !proxies.pointer_constraints.is_null()
                    && !proxies.surface.is_null()
                    && !proxies.pointer.is_null()
                {
                    let mut args = [
                        WlArgument { o: ptr::null() },
                        WlArgument { o: proxies.surface },
                        WlArgument { o: proxies.pointer },
                        WlArgument { o: ptr::null() },
                        WlArgument {
                            u: zwp_pointer_constraints_v1::Lifetime::Persistent as u32,
                        },
                    ];
                    let lp = self.wl.send(
                        proxies.pointer_constraints,
                        zwp_pointer_constraints_v1::REQ_LOCK_POINTER_OPCODE,
                        interface::<zwp_locked_pointer_v1::ZwpLockedPointerV1>(),
                        &mut args,
                    );
                    if !lp.is_null() {
                        (self.wl.proxy_add_dispatcher)(
                            lp,
                            dispatch_locked_pointer,
                            self_ptr,
                            self_ptr.cast_mut(),
                        );
                        proxies.locked_pointer = lp;
                    }
                }
            } else if !proxies.locked_pointer.is_null() {
                let lp = std::mem::replace(&mut proxies.locked_pointer, ptr::null_mut());
                self.destroy_proxy(
                    lp,
                    Some((zwp_locked_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
                );
            }
            drop(proxies);
            self.apply_cursor_visibility(locked);
        }
    }

    /// # Safety
    /// On the event thread (or the standalone map), with the viewport live.
    unsafe fn commit_configure(&self) {
        let destination = {
            let mut state = self.state();
            let (w, h) = state.on_surface_configure();
            self.store_client_size(w, h);
            self.configured_cv.notify_all();
            state.take_destination_change()
        };
        if let Some(destination) = destination {
            // SAFETY: the caller's.
            unsafe { self.set_destination(destination) };
        }
    }

    /// Sets the surface's `wp_viewport` destination, or unsets it (-1, -1): the compositor scales
    /// the client-size buffer to it from the next commit (the next present).
    unsafe fn set_destination(&self, destination: Option<(u32, u32)>) {
        let viewport = self.proxies().viewport;
        if viewport.is_null() {
            return;
        }
        let (w, h) = destination.map_or((-1, -1), |(w, h)| (w as i32, h as i32));
        // SAFETY: `viewport` is a live `wp_viewport`.
        unsafe {
            let mut args = [WlArgument { i: w }, WlArgument { i: h }];
            self.wl.send(
                viewport,
                wp_viewport::REQ_SET_DESTINATION_OPCODE,
                ptr::null(),
                &mut args,
            );
        }
        tracing::info!(
            destination = ?destination,
            "native Wayland window: the picture is scaled to the surface size (wp_viewport)"
        );
    }

    /// # Safety
    /// On the event thread (or the standalone map), with the viewport live.
    unsafe fn apply_picture(&self, size: (u32, u32)) {
        let changed = {
            let mut state = self.state();
            state
                .on_picture(size)
                .then(|| ((state.client_width, state.client_height), state.take_destination_change()))
        };
        if let Some(((w, h), destination)) = changed {
            if let Some(destination) = destination {
                // SAFETY: the caller's.
                unsafe { self.set_destination(destination) };
            }
            self.store_client_size(w, h);
        }
    }

    unsafe fn apply_fullscreen(&self, fullscreen: bool) {
        self.state().fullscreen = fullscreen;
        let toplevel = self.proxies().xdg_toplevel;
        if toplevel.is_null() {
            return;
        }
        // SAFETY: `toplevel` is a live `xdg_toplevel` on the event thread.
        unsafe {
            if fullscreen {
                let mut args = [WlArgument {
                    o: self.fullscreen_output(),
                }];
                self.wl.send(
                    toplevel,
                    xdg_toplevel::REQ_SET_FULLSCREEN_OPCODE,
                    ptr::null(),
                    &mut args,
                );
            } else {
                self.wl.send(
                    toplevel,
                    xdg_toplevel::REQ_UNSET_FULLSCREEN_OPCODE,
                    ptr::null(),
                    &mut [],
                );
            }
        }
    }

    unsafe fn apply_idle_inhibit(&self, active: bool) {
        let mut proxies = self.proxies();
        if !active {
            let inhibitor = std::mem::replace(&mut proxies.idle_inhibitor, ptr::null_mut());
            if !inhibitor.is_null() {
                // SAFETY: the inhibitor was created here and lives on this thread.
                unsafe {
                    self.destroy_proxy(
                        inhibitor,
                        Some((zwp_idle_inhibitor_v1::REQ_DESTROY_OPCODE as u32, 1)),
                    )
                };
                tracing::info!("display stays on: released (idle inhibitor destroyed)");
            }
            return;
        }
        if !proxies.idle_inhibitor.is_null()
            || proxies.idle_inhibit_manager.is_null()
            || proxies.surface.is_null()
        {
            return;
        }
        // SAFETY: the manager and the title's surface are live proxies here.
        unsafe {
            let mut args = [
                WlArgument { o: ptr::null() },
                WlArgument { o: proxies.surface },
            ];
            let inhibitor = self.wl.send(
                proxies.idle_inhibit_manager,
                zwp_idle_inhibit_manager_v1::REQ_CREATE_INHIBITOR_OPCODE,
                interface::<zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1>(),
                &mut args,
            );
            if !inhibitor.is_null() {
                proxies.idle_inhibitor = inhibitor;
                tracing::info!("display stays on: held (idle inhibitor armed)");
            }
        }
    }

    unsafe fn commit_surface(&self) {
        let surface = self.proxies().surface;
        if surface.is_null() {
            return;
        }
        // SAFETY: `surface` is a live `wl_surface`.
        unsafe {
            self.wl
                .send(surface, wl_surface::REQ_COMMIT_OPCODE, ptr::null(), &mut []);
        }
    }

    fn apply(&self, op: PendingOp) {
        unsafe {
            match op {
                PendingOp::Map => self.commit_surface(),
                PendingOp::HideCursor(hidden) => self.apply_cursor_visibility(hidden),
                PendingOp::SetPointerLocked(locked) => self.apply_pointer_lock(locked),
                PendingOp::CursorHint(x, y) => self.apply_cursor_hint(x, y),
                PendingOp::SetPointerConfined(confined) => self.apply_pointer_confine(confined),
                PendingOp::SetFullscreen(fullscreen) => self.apply_fullscreen(fullscreen),
                PendingOp::SetPicture(size) => self.apply_picture(size),
                PendingOp::RequestClose => self.state().on_toplevel_close(),
            }
        }
    }
}

unsafe fn inner_from_data<'a>(user_data: *const c_void) -> &'a Inner {
    // SAFETY: `dispatcher_data` is always `&Inner` pinned inside `Display`.
    unsafe { &*user_data.cast::<Inner>() }
}

unsafe extern "C" fn dispatch_registry(
    user_data: *const c_void,
    target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    if opcode != wl_registry::EVT_GLOBAL_OPCODE as u32 {
        return 0;
    }
    let inner = unsafe { inner_from_data(user_data) };
    let (name, iface_ptr, version) = unsafe { ((*args).u, (*args.add(1)).s, (*args.add(2)).u) };
    if iface_ptr.is_null() {
        return 0;
    }
    let iface = unsafe { CStr::from_ptr(iface_ptr) }.to_bytes();
    let wl = inner.wl;

    let bind = |interface, version| unsafe { wl.bind(target, name, interface, version) };
    let mut proxies = inner.proxies();
    unsafe {
        match iface {
            b"wl_compositor" if proxies.compositor.is_null() => {
                proxies.compositor =
                    bind(interface::<wl_compositor::WlCompositor>(), version.min(4));
            }
            b"xdg_wm_base" if proxies.xdg_wm_base.is_null() => {
                let p = bind(interface::<xdg_wm_base::XdgWmBase>(), version.min(6));
                if !p.is_null() {
                    (wl.proxy_add_dispatcher)(
                        p,
                        dispatch_xdg_wm_base,
                        user_data,
                        user_data.cast_mut(),
                    );
                    proxies.xdg_wm_base = p;
                }
            }
            b"zxdg_decoration_manager_v1" if proxies.decoration_manager.is_null() => {
                proxies.decoration_manager = bind(
                    interface::<zxdg_decoration_manager_v1::ZxdgDecorationManagerV1>(),
                    version.min(1),
                );
            }
            b"zwp_relative_pointer_manager_v1" if proxies.relative_pointer_manager.is_null() => {
                proxies.relative_pointer_manager = bind(
                    interface::<zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1>(),
                    version.min(1),
                );
                inner.attach_pointer_extensions(&mut proxies);
            }
            b"zwp_pointer_constraints_v1" if proxies.pointer_constraints.is_null() => {
                proxies.pointer_constraints = bind(
                    interface::<zwp_pointer_constraints_v1::ZwpPointerConstraintsV1>(),
                    version.min(1),
                );
            }
            b"wp_cursor_shape_manager_v1" if proxies.cursor_shape_manager.is_null() => {
                proxies.cursor_shape_manager = bind(
                    interface::<wp_cursor_shape_manager_v1::WpCursorShapeManagerV1>(),
                    version.min(1),
                );
                inner.attach_pointer_extensions(&mut proxies);
            }
            b"zwp_idle_inhibit_manager_v1" if proxies.idle_inhibit_manager.is_null() => {
                proxies.idle_inhibit_manager = bind(
                    interface::<zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1>(),
                    version.min(1),
                );
            }
            b"wp_viewporter" if proxies.viewporter.is_null() => {
                proxies.viewporter =
                    bind(interface::<wp_viewporter::WpViewporter>(), version.min(1));
            }
            b"wp_fractional_scale_manager_v1" if proxies.fractional_scale_manager.is_null() => {
                proxies.fractional_scale_manager = bind(
                    interface::<wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1>(),
                    version.min(1),
                );
            }
            b"wp_content_type_manager_v1" if proxies.content_type_manager.is_null() => {
                proxies.content_type_manager = bind(
                    interface::<wp_content_type_manager_v1::WpContentTypeManagerV1>(),
                    version.min(1),
                );
            }
            b"wl_seat" if proxies.seat.is_null() => {
                let p = bind(interface::<wl_seat::WlSeat>(), version.min(5));
                if !p.is_null() {
                    (wl.proxy_add_dispatcher)(p, dispatch_seat, user_data, user_data.cast_mut());
                    proxies.seat = p;
                }
            }
            b"wl_output" => {
                let known = (*wl.wl_output_interface).version.max(1) as u32;
                let p = bind(
                    wl.wl_output_interface,
                    version.min(wl_output::EVT_NAME_SINCE).min(known),
                );
                if !p.is_null() {
                    (wl.proxy_add_dispatcher)(p, dispatch_output, user_data, user_data.cast_mut());
                    proxies.outputs.push(p);
                }
            }
            _ => {}
        }
    }
    0
}

unsafe extern "C" fn dispatch_output(
    user_data: *const c_void,
    target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    let inner = unsafe { inner_from_data(user_data) };
    let id = target as usize;
    let mut state = inner.state();
    // SAFETY: libwayland-client passes the event's arguments as the protocol types them.
    unsafe {
        match opcode as u16 {
            wl_output::EVT_GEOMETRY_OPCODE => state.on_output_geometry(id, (*args.add(7)).i),
            wl_output::EVT_MODE_OPCODE => {
                state.on_output_mode(id, (*args).u, (*args.add(1)).i, (*args.add(2)).i);
            }
            wl_output::EVT_SCALE_OPCODE => state.on_output_scale(id, (*args).i),
            wl_output::EVT_NAME_OPCODE if !(*args).s.is_null() => {
                let name = CStr::from_ptr((*args).s).to_string_lossy().into_owned();
                state.on_output_name(id, name);
            }
            _ => {}
        }
    }
    0
}

unsafe extern "C" fn dispatch_fractional_scale(
    user_data: *const c_void,
    _target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    if opcode != wp_fractional_scale_v1::EVT_PREFERRED_SCALE_OPCODE as u32 {
        return 0;
    }
    let inner = unsafe { inner_from_data(user_data) };
    let scale = unsafe { (*args).u };
    let changed = {
        let mut state = inner.state();
        if state.preferred_scale == Some(scale) {
            return 0;
        }
        state.on_preferred_scale(scale).then(|| {
            (
                (state.client_width, state.client_height),
                state.take_destination_change(),
            )
        })
    };
    tracing::info!(
        scale = f64::from(scale) / 120.0,
        "native Wayland window: the compositor's preferred scale (wp_fractional_scale_v1)"
    );
    if let Some(((w, h), destination)) = changed {
        if let Some(destination) = destination {
            // SAFETY: on the event thread, the viewport live.
            unsafe { inner.set_destination(destination) };
        }
        inner.store_client_size(w, h);
    }
    0
}

unsafe extern "C" fn dispatch_surface(
    user_data: *const c_void,
    _target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    let inner = unsafe { inner_from_data(user_data) };
    let output = unsafe { (*args).o } as usize;
    if output == 0 {
        return 0;
    }
    let changed = {
        let mut state = inner.state();
        match opcode as u16 {
            wl_surface::EVT_ENTER_OPCODE => state.on_surface_enter(output).then(|| {
                let size = (state.client_width, state.client_height);
                (
                    size,
                    state.take_destination_change(),
                    state.describe_output(output),
                )
            }),
            wl_surface::EVT_LEAVE_OPCODE => {
                state.on_surface_leave(output);
                None
            }
            _ => None,
        }
    };
    if let Some(((w, h), destination, output)) = changed {
        if let Some(destination) = destination {
            // SAFETY: on the event thread, the viewport live.
            unsafe { inner.set_destination(destination) };
        }
        inner.store_client_size(w, h);
        tracing::info!(
            output,
            client = ?(w, h),
            "native Wayland window: full screen on another output, sized to it"
        );
    }
    0
}

unsafe extern "C" fn dispatch_xdg_wm_base(
    user_data: *const c_void,
    target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    if opcode != xdg_wm_base::EVT_PING_OPCODE as u32 {
        return 0;
    }
    let inner = unsafe { inner_from_data(user_data) };
    let serial = unsafe { (*args).u };
    // SAFETY: respond immediately with `pong(serial)` on the live xdg_wm_base.
    unsafe {
        let mut pong_args = [WlArgument { u: serial }];
        inner.wl.send(
            target,
            xdg_wm_base::REQ_PONG_OPCODE,
            ptr::null(),
            &mut pong_args,
        );
    }
    0
}

unsafe extern "C" fn dispatch_xdg_surface(
    user_data: *const c_void,
    target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    if opcode != xdg_surface::EVT_CONFIGURE_OPCODE as u32 {
        return 0;
    }
    let inner = unsafe { inner_from_data(user_data) };
    let serial = unsafe { (*args).u };
    // SAFETY: `target` is the live `xdg_surface`.
    unsafe {
        let mut ack_args = [WlArgument { u: serial }];
        inner.wl.send(
            target,
            xdg_surface::REQ_ACK_CONFIGURE_OPCODE,
            ptr::null(),
            &mut ack_args,
        );
    }
    // SAFETY: on the event thread (or the standalone map), the viewport live.
    unsafe { inner.commit_configure() };
    0
}

unsafe extern "C" fn dispatch_xdg_toplevel(
    user_data: *const c_void,
    _target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    let inner = unsafe { inner_from_data(user_data) };
    match opcode as u16 {
        xdg_toplevel::EVT_CONFIGURE_OPCODE => {
            let (w, h) = unsafe { ((*args).i, (*args.add(1)).i) };
            let states = match unsafe { (*args.add(2)).a.as_ref() } {
                Some(array) if !array.data.is_null() => unsafe {
                    std::slice::from_raw_parts(array.data.cast::<u32>(), array.size / size_of::<u32>())
                },
                _ => &[],
            };
            let hidden = states.contains(&xdg_toplevel::State::Suspended.into());
            inner.state().on_toplevel_configure(w, h, hidden);
        }
        xdg_toplevel::EVT_CLOSE_OPCODE => {
            inner.state().on_toplevel_close();
        }
        _ => {}
    }
    0
}

unsafe extern "C" fn dispatch_seat(
    user_data: *const c_void,
    target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    if opcode != wl_seat::EVT_CAPABILITIES_OPCODE as u32 {
        return 0;
    }
    let inner = unsafe { inner_from_data(user_data) };
    let caps = unsafe { (*args).u };
    let wl = inner.wl;
    let mut proxies = inner.proxies();

    unsafe {
        if caps & wl_seat::Capability::Keyboard.bits() != 0 {
            if proxies.keyboard.is_null() {
                let mut a = [WlArgument { o: ptr::null() }];
                let kb = wl.send(
                    target,
                    wl_seat::REQ_GET_KEYBOARD_OPCODE,
                    interface::<wl_keyboard::WlKeyboard>(),
                    &mut a,
                );
                if !kb.is_null() {
                    (wl.proxy_add_dispatcher)(
                        kb,
                        dispatch_keyboard,
                        user_data,
                        user_data.cast_mut(),
                    );
                    proxies.keyboard = kb;
                }
            }
        } else if !proxies.keyboard.is_null() {
            let kb = std::mem::replace(&mut proxies.keyboard, ptr::null_mut());
            inner.destroy_proxy(
                kb,
                Some((
                    wl_keyboard::REQ_RELEASE_OPCODE as u32,
                    wl_keyboard::REQ_RELEASE_SINCE,
                )),
            );
            inner.state().on_keyboard_leave();
        }

        if caps & wl_seat::Capability::Pointer.bits() != 0 {
            if proxies.pointer.is_null() {
                let mut a = [WlArgument { o: ptr::null() }];
                let ptr_proxy = wl.send(
                    target,
                    wl_seat::REQ_GET_POINTER_OPCODE,
                    interface::<wl_pointer::WlPointer>(),
                    &mut a,
                );
                if !ptr_proxy.is_null() {
                    (wl.proxy_add_dispatcher)(
                        ptr_proxy,
                        dispatch_pointer,
                        user_data,
                        user_data.cast_mut(),
                    );
                    proxies.pointer = ptr_proxy;
                    inner.attach_pointer_extensions(&mut proxies);
                }
            }
        } else if !proxies.pointer.is_null() {
            let lp = std::mem::replace(&mut proxies.locked_pointer, ptr::null_mut());
            inner.destroy_proxy(
                lp,
                Some((zwp_locked_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            let cp = std::mem::replace(&mut proxies.confined_pointer, ptr::null_mut());
            inner.destroy_proxy(
                cp,
                Some((zwp_confined_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            let csd = std::mem::replace(&mut proxies.cursor_shape_device, ptr::null_mut());
            inner.destroy_proxy(
                csd,
                Some((wp_cursor_shape_device_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            let rp = std::mem::replace(&mut proxies.relative_pointer, ptr::null_mut());
            inner.destroy_proxy(
                rp,
                Some((zwp_relative_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            let ptr_proxy = std::mem::replace(&mut proxies.pointer, ptr::null_mut());
            inner.destroy_proxy(
                ptr_proxy,
                Some((
                    wl_pointer::REQ_RELEASE_OPCODE as u32,
                    wl_pointer::REQ_RELEASE_SINCE,
                )),
            );
            let mut st = inner.state();
            st.has_relative_pointer = false;
            st.frame_distance = 0.0;
            st.frame_discrete = None;
            st.scroll = 0.0;
            st.on_pointer_leave();
        }
    }
    0
}

unsafe extern "C" fn dispatch_keyboard(
    user_data: *const c_void,
    _target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    let inner = unsafe { inner_from_data(user_data) };
    match opcode as u16 {
        // keymap(format: u, fd: h, size: u). Keep physical gameplay keys,
        // and retain the compositor's layout separately for typing.
        wl_keyboard::EVT_KEYMAP_OPCODE => {
            use std::os::fd::FromRawFd;
            let format = unsafe { (*args).u };
            let fd = unsafe { (*args.add(1)).h };
            let size = unsafe { (*args.add(2)).u };
            let layout = if fd < 0 {
                Err("no file descriptor".to_owned())
            } else {
                // SAFETY: wl_keyboard transfers ownership of this descriptor.
                let file = unsafe { std::fs::File::from_raw_fd(fd) };
                crate::keyboard_layout::Layout::from_file(&file, format, size)
            };
            if let Err(why) = &layout {
                tracing::warn!(format, size, "the compositor's keyboard layout could not be read, typing as US QWERTY: {why}");
            }
            inner.state().keyboard_layout = layout.ok();
        }
        wl_keyboard::EVT_ENTER_OPCODE => {
            let surface = unsafe { (*args.add(1)).o };
            let our_surface = inner.proxies().surface;
            if surface == our_surface.cast_const() && !our_surface.is_null() {
                let awake = {
                    let mut state = inner.state();
                    state.on_keyboard_enter();
                    state.display_awake()
                };
                if awake {
                    // SAFETY: runs on the event thread owning the proxies.
                    unsafe { inner.apply_idle_inhibit(true) };
                }
            }
        }
        wl_keyboard::EVT_LEAVE_OPCODE => {
            let awake = {
                let mut state = inner.state();
                state.on_keyboard_leave();
                state.display_awake()
            };
            // SAFETY: runs on the event thread owning the proxies.
            unsafe { inner.apply_idle_inhibit(awake) };
        }
        wl_keyboard::EVT_KEY_OPCODE => {
            let (key, state) = unsafe { ((*args.add(2)).u, (*args.add(3)).u) };
            inner.state().on_keyboard_key(key, state);
        }
        wl_keyboard::EVT_MODIFIERS_OPCODE => {
            let mut state = inner.state();
            if let Some(layout) = &mut state.keyboard_layout {
                let (depressed, latched, locked, group) = unsafe {
                    (
                        (*args.add(1)).u,
                        (*args.add(2)).u,
                        (*args.add(3)).u,
                        (*args.add(4)).u,
                    )
                };
                layout.modifiers(depressed, latched, locked, group);
            }
        }
        _ => {}
    }
    0
}

unsafe extern "C" fn dispatch_pointer(
    user_data: *const c_void,
    target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    let inner = unsafe { inner_from_data(user_data) };
    match opcode as u16 {
        wl_pointer::EVT_ENTER_OPCODE => {
            let (serial, surface, sx, sy) = unsafe {
                (
                    (*args).u,
                    (*args.add(1)).o,
                    (*args.add(2)).f,
                    (*args.add(3)).f,
                )
            };
            let our_surface = inner.proxies().surface;
            if surface == our_surface.cast_const() && !our_surface.is_null() {
                let hidden = {
                    let mut st = inner.state();
                    st.on_pointer_enter(serial, sx, sy);
                    st.cursor_hidden
                };
                if hidden {
                    unsafe { inner.apply_cursor_visibility(true) };
                }
            }
        }
        wl_pointer::EVT_LEAVE_OPCODE => {
            inner.state().on_pointer_leave();
        }
        wl_pointer::EVT_MOTION_OPCODE => {
            let (sx, sy) = unsafe { ((*args.add(1)).f, (*args.add(2)).f) };
            inner.state().on_pointer_motion(sx, sy);
        }
        wl_pointer::EVT_BUTTON_OPCODE => {
            let (button, state) = unsafe { ((*args.add(2)).u, (*args.add(3)).u) };
            inner.state().on_pointer_button(button, state);
        }
        wl_pointer::EVT_AXIS_OPCODE => {
            let (axis, value) = unsafe { ((*args.add(1)).u, (*args.add(2)).f) };
            // SAFETY: the dispatcher receives the live wl_pointer proxy.
            let framed = unsafe { (inner.wl.proxy_get_version)(target) } >= 5;
            inner.state().on_pointer_axis(axis, value, framed);
        }
        wl_pointer::EVT_FRAME_OPCODE => {
            inner.state().on_pointer_frame();
        }
        wl_pointer::EVT_AXIS_DISCRETE_OPCODE => {
            let (axis, discrete) = unsafe { ((*args).u, (*args.add(1)).i) };
            inner.state().on_pointer_axis_discrete(axis, discrete);
        }
        _ => {}
    }
    0
}

unsafe extern "C" fn dispatch_relative_pointer(
    user_data: *const c_void,
    _target: *mut c_void,
    opcode: u32,
    _msg: *const WlMessage,
    args: *mut WlArgument,
) -> c_int {
    if opcode != zwp_relative_pointer_v1::EVT_RELATIVE_MOTION_OPCODE as u32 {
        return 0;
    }
    let inner = unsafe { inner_from_data(user_data) };
    let (dx_unaccel, dy_unaccel) = unsafe { ((*args.add(4)).f, (*args.add(5)).f) };
    inner.state().on_relative_motion(dx_unaccel, dy_unaccel);
    0
}

unsafe extern "C" fn dispatch_confined_pointer(
    _user_data: *const c_void,
    _target: *mut c_void,
    _opcode: u32,
    _msg: *const WlMessage,
    _args: *mut WlArgument,
) -> c_int {
    0
}

unsafe extern "C" fn dispatch_locked_pointer(
    _user_data: *const c_void,
    _target: *mut c_void,
    _opcode: u32,
    _msg: *const WlMessage,
    _args: *mut WlArgument,
) -> c_int {
    // `locked` (0) and `unlocked` (1) notifications; persistent locks reactivate
    // automatically when focus returns.
    0
}

pub struct Display {
    wl: &'static Wayland,
    display: *mut WlDisplay,
    display_wrapper: *mut c_void,
    queue: *mut WlEventQueue,
    inner: Box<Inner>,
}

// SAFETY: `Display` synchronizes shared state through `Mutex`/`Atomic*`, and
// Wayland proxy operations after `wait_event` starts are funneled onto the
// event thread via `pending_ops` + `wake_fd`.
unsafe impl Send for Display {}
// SAFETY: as above.
unsafe impl Sync for Display {}

impl Display {
    pub fn open() -> Result<Self, String> {
        let wl = wayland()?;
        // SAFETY: `NULL` uses `$WAYLAND_SOCKET` / `$WAYLAND_DISPLAY`.
        let display = unsafe { (wl.display_connect)(ptr::null()) };
        if display.is_null() {
            return Err(format!(
                "cannot connect to the Wayland compositor ({:?})",
                std::env::var_os("WAYLAND_DISPLAY")
            ));
        }

        let wake_fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if wake_fd < 0 {
            unsafe { (wl.display_disconnect)(display) };
            return Err("failed to create Wayland wake eventfd".into());
        }

        let queue = unsafe { (wl.display_create_queue)(display) };
        if queue.is_null() {
            unsafe {
                libc::close(wake_fd);
                (wl.display_disconnect)(display);
            }
            return Err("wl_display_create_queue failed".into());
        }

        let display_wrapper = unsafe { (wl.proxy_create_wrapper)(display) };
        if display_wrapper.is_null() {
            unsafe {
                (wl.event_queue_destroy)(queue);
                libc::close(wake_fd);
                (wl.display_disconnect)(display);
            }
            return Err("wl_proxy_create_wrapper failed".into());
        }
        unsafe { (wl.proxy_set_queue)(display_wrapper, queue) };

        let d = Self {
            wl,
            display,
            display_wrapper,
            queue,
            inner: Box::new(Inner {
                wl,
                proxies: Mutex::new(Proxies::new()),
                state: Mutex::new(WindowState::new()),
                configured_cv: Condvar::new(),
                client_size_packed: AtomicU64::new(0),
                pending_ops: Mutex::new(None),
                wake_fd,
            }),
        };

        d.inner.state().wanted_output = crate::window::fullscreen_output();
        let inner_ptr = ptr::from_ref(&*d.inner).cast::<c_void>();
        // SAFETY: `display_wrapper` is live and attached to `queue`; `inner` is
        // heap-pinned and outlives all proxies (see `Drop`).
        unsafe {
            let mut args = [WlArgument { o: ptr::null() }];
            let registry = wl.send(
                d.display_wrapper,
                wl_display::REQ_GET_REGISTRY_OPCODE,
                interface::<wl_registry::WlRegistry>(),
                &mut args,
            );
            if registry.is_null() {
                return Err("wl_display_get_registry failed".into());
            }
            (wl.proxy_add_dispatcher)(registry, dispatch_registry, inner_ptr, inner_ptr.cast_mut());
            d.inner.proxies().registry = registry;

            if (wl.display_roundtrip_queue)(d.display, d.queue) < 0 {
                return Err("Wayland initial roundtrip failed".into());
            }
            if (wl.display_roundtrip_queue)(d.display, d.queue) < 0 {
                return Err("Wayland globals roundtrip failed".into());
            }
        }

        let (has_compositor, has_xdg) = {
            let p = d.inner.proxies();
            (!p.compositor.is_null(), !p.xdg_wm_base.is_null())
        };
        if !has_compositor {
            return Err("Wayland compositor did not advertise wl_compositor".into());
        }
        if !has_xdg {
            return Err("Wayland compositor did not advertise xdg_wm_base".into());
        }
        {
            let state = d.inner.state();
            let (outputs, fullscreen_on) = state.describe_outputs();
            if state.wanted_output.is_some() && state.named_output().is_none() {
                tracing::warn!(outputs, fullscreen_on, "native Wayland outputs");
            } else {
                tracing::info!(outputs, fullscreen_on, "native Wayland outputs");
            }
        }

        Ok(d)
    }

    pub fn raw_display(&self) -> *mut c_void {
        self.display
    }

    pub fn screen_size(&self) -> Option<(u16, u16)> {
        self.inner.state().screen_size()
    }

    /// Runs `f` on a bare `wl_surface *` of this connection: no role, never committed, so the
    /// compositor shows nothing; destroyed when `f` returns. A Vulkan surface made on it asks
    /// what any surface here would offer, before the title's window exists.
    pub fn with_bare_surface<R>(&self, f: impl FnOnce(*mut c_void) -> R) -> Result<R, String> {
        let wl = self.wl;
        let compositor = self.inner.proxies().compositor;
        // SAFETY: `compositor` is verified non-null in `open()` and lives as long as `self`.
        let surface = unsafe {
            let mut a = [WlArgument { o: ptr::null() }];
            wl.send(
                compositor,
                wl_compositor::REQ_CREATE_SURFACE_OPCODE,
                interface::<wl_surface::WlSurface>(),
                &mut a,
            )
        };
        if surface.is_null() {
            return Err("wl_compositor_create_surface failed".into());
        }
        let result = f(surface.cast());
        // SAFETY: `surface` was made above and nothing else holds it once `f` has returned.
        unsafe {
            self.inner
                .destroy_proxy(surface, Some((wl_surface::REQ_DESTROY_OPCODE as u32, 1)))
        };
        Ok(result)
    }

    pub fn create_window(
        &self,
        width: u16,
        height: u16,
        name: &str,
        fullscreen: bool,
    ) -> Result<*mut c_void, String> {
        let wl = self.wl;
        let inner_ptr = ptr::from_ref(&*self.inner).cast::<c_void>();
        let mut proxies = self.inner.proxies();
        if !proxies.surface.is_null() {
            return Err("Wayland window already created".into());
        }

        // SAFETY: `compositor` and `xdg_wm_base` are verified non-null in `open()`.
        unsafe {
            let mut a = [WlArgument { o: ptr::null() }];
            let surface = wl.send(
                proxies.compositor,
                wl_compositor::REQ_CREATE_SURFACE_OPCODE,
                interface::<wl_surface::WlSurface>(),
                &mut a,
            );
            if surface.is_null() {
                return Err("wl_compositor_create_surface failed".into());
            }
            (wl.proxy_add_dispatcher)(surface, dispatch_surface, inner_ptr, inner_ptr.cast_mut());

            let mut xdg_args = [WlArgument { o: ptr::null() }, WlArgument { o: surface }];
            let xdg_surface = wl.send(
                proxies.xdg_wm_base,
                xdg_wm_base::REQ_GET_XDG_SURFACE_OPCODE,
                interface::<xdg_surface::XdgSurface>(),
                &mut xdg_args,
            );
            if xdg_surface.is_null() {
                self.inner
                    .destroy_proxy(surface, Some((wl_surface::REQ_DESTROY_OPCODE as u32, 1)));
                return Err("xdg_wm_base_get_xdg_surface failed".into());
            }
            (wl.proxy_add_dispatcher)(
                xdg_surface,
                dispatch_xdg_surface,
                inner_ptr,
                inner_ptr.cast_mut(),
            );

            let mut tl_args = [WlArgument { o: ptr::null() }];
            let xdg_toplevel = wl.send(
                xdg_surface,
                xdg_surface::REQ_GET_TOPLEVEL_OPCODE,
                interface::<xdg_toplevel::XdgToplevel>(),
                &mut tl_args,
            );
            if xdg_toplevel.is_null() {
                self.inner.destroy_proxy(
                    xdg_surface,
                    Some((xdg_surface::REQ_DESTROY_OPCODE as u32, 1)),
                );
                self.inner
                    .destroy_proxy(surface, Some((wl_surface::REQ_DESTROY_OPCODE as u32, 1)));
                return Err("xdg_surface_get_toplevel failed".into());
            }
            (wl.proxy_add_dispatcher)(
                xdg_toplevel,
                dispatch_xdg_toplevel,
                inner_ptr,
                inner_ptr.cast_mut(),
            );

            let title = CString::new(name).unwrap_or_else(|_| c"PengVIn Title".to_owned());
            let mut title_args = [WlArgument { s: title.as_ptr() }];
            wl.send(
                xdg_toplevel,
                xdg_toplevel::REQ_SET_TITLE_OPCODE,
                ptr::null(),
                &mut title_args,
            );

            let mut app_id_args = [WlArgument {
                s: c"pengvin-title".as_ptr(),
            }];
            wl.send(
                xdg_toplevel,
                xdg_toplevel::REQ_SET_APP_ID_OPCODE,
                ptr::null(),
                &mut app_id_args,
            );

            if !proxies.decoration_manager.is_null() {
                let mut dec_args = [
                    WlArgument { o: ptr::null() },
                    WlArgument { o: xdg_toplevel },
                ];
                let dec = wl.send(
                    proxies.decoration_manager,
                    zxdg_decoration_manager_v1::REQ_GET_TOPLEVEL_DECORATION_OPCODE,
                    interface::<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1>(),
                    &mut dec_args,
                );
                if !dec.is_null() {
                    let mut mode_args = [WlArgument {
                        u: zxdg_toplevel_decoration_v1::Mode::ServerSide as u32,
                    }];
                    wl.send(
                        dec,
                        zxdg_toplevel_decoration_v1::REQ_SET_MODE_OPCODE,
                        ptr::null(),
                        &mut mode_args,
                    );
                    proxies.decoration = dec;
                }
            }

            if !proxies.viewporter.is_null() {
                let mut vp_args = [WlArgument { o: ptr::null() }, WlArgument { o: surface }];
                proxies.viewport = wl.send(
                    proxies.viewporter,
                    wp_viewporter::REQ_GET_VIEWPORT_OPCODE,
                    interface::<wp_viewport::WpViewport>(),
                    &mut vp_args,
                );
            }
            if !proxies.viewport.is_null() && !proxies.fractional_scale_manager.is_null() {
                let mut fs_args = [WlArgument { o: ptr::null() }, WlArgument { o: surface }];
                let p = wl.send(
                    proxies.fractional_scale_manager,
                    wp_fractional_scale_manager_v1::REQ_GET_FRACTIONAL_SCALE_OPCODE,
                    interface::<wp_fractional_scale_v1::WpFractionalScaleV1>(),
                    &mut fs_args,
                );
                if !p.is_null() {
                    (wl.proxy_add_dispatcher)(
                        p,
                        dispatch_fractional_scale,
                        inner_ptr,
                        inner_ptr.cast_mut(),
                    );
                    proxies.fractional_scale = p;
                }
            }

            if !proxies.content_type_manager.is_null() {
                let mut ct_args = [WlArgument { o: ptr::null() }, WlArgument { o: surface }];
                let ct = wl.send(
                    proxies.content_type_manager,
                    wp_content_type_manager_v1::REQ_GET_SURFACE_CONTENT_TYPE_OPCODE,
                    interface::<wp_content_type_v1::WpContentTypeV1>(),
                    &mut ct_args,
                );
                if !ct.is_null() {
                    let mut type_args = [WlArgument {
                        u: wp_content_type_v1::Type::Game as u32,
                    }];
                    wl.send(
                        ct,
                        wp_content_type_v1::REQ_SET_CONTENT_TYPE_OPCODE,
                        ptr::null(),
                        &mut type_args,
                    );
                    proxies.content_type = ct;
                    tracing::info!(
                        "native Wayland window: content type set to game (wp_content_type_v1)"
                    );
                }
            }

            if fullscreen {
                let mut fs_args = [WlArgument {
                    o: self.inner.fullscreen_output(),
                }];
                wl.send(
                    xdg_toplevel,
                    xdg_toplevel::REQ_SET_FULLSCREEN_OPCODE,
                    ptr::null(),
                    &mut fs_args,
                );
            }

            proxies.surface = surface;
            proxies.xdg_surface = xdg_surface;
            proxies.xdg_toplevel = xdg_toplevel;
            {
                let mut state = self.inner.state();
                state.fullscreen = fullscreen;
                state.has_viewport = !proxies.viewport.is_null();
                if state.has_viewport {
                    let settings = crate::settings::settings();
                    state.fixed_output = settings.fixed_output;
                    state.picture = settings.output;
                }
                state.set_initial_size(width, height);
                self.inner
                    .store_client_size(state.client_width, state.client_height);
            }
            (wl.display_flush)(self.display);
            Ok(surface)
        }
    }

    fn submit(&self, op: PendingOp) {
        let mut pending = self.inner.pending();
        match op {
            PendingOp::HideCursor(hidden) => self.inner.state().cursor_hidden = hidden,
            PendingOp::SetPointerLocked(locked) => self.inner.state().set_pointer_locked(locked),
            PendingOp::SetPointerConfined(true) => self.inner.state().set_pointer_locked(false),
            _ => {}
        }
        if let Some(queue) = pending.as_mut() {
            queue.push(op);
            if queue.len() == 1 {
                self.inner.wake();
            }
            return;
        }
        let map = matches!(op, PendingOp::Map);
        self.inner.apply(op);
        if map {
            self.pump(Some(Instant::now() + Duration::from_secs(2)), || {
                self.inner.state().configured.then_some(())
            });
        }
        unsafe { (self.wl.display_flush)(self.display) };
    }

    pub fn map(&self) {
        let deadline = Instant::now() + Duration::from_secs(2);
        self.submit(PendingOp::Map);
        let _ = self.inner.configured_cv.wait_timeout_while(
            self.inner.state(),
            deadline.saturating_duration_since(Instant::now()),
            |s| !s.configured,
        );
    }

    pub fn request_close(&self) {
        self.submit(PendingOp::RequestClose);
    }

    pub fn size_line(&self) -> String {
        self.inner.state().size_line()
    }

    pub fn client_size(&self) -> Option<(u32, u32)> {
        let packed = self.inner.client_size_packed.load(Ordering::Acquire);
        let w = (packed >> 32) as u32;
        let h = packed as u32;
        (w > 0 && h > 0).then_some((w, h))
    }

    pub fn focused(&self) -> bool {
        self.inner.state().keyboard_focus
    }

    pub fn hidden(&self) -> bool {
        self.inner.state().hidden
    }

    pub fn keys_down(&self) -> Vec<u8> {
        let state = self.inner.state();
        if !state.keyboard_focus {
            return Vec::new();
        }
        crate::keys::held_evdev(state.keys_down.iter().copied())
    }

    pub fn key_character(&self, vk: u8) -> Option<u32> {
        let state = self.inner.state();
        state
            .keyboard_layout
            .as_ref()
            .map(|layout| layout.character(vk))
    }

    /// `None` until the compositor sent a keymap.
    pub fn key_text(&self, vk: u8, shift: bool, ctrl: bool, alt: bool) -> Option<String> {
        let state = self.inner.state();
        state
            .keyboard_layout
            .as_ref()
            .map(|layout| layout.text(vk, shift, ctrl, alt))
    }

    pub fn key_down(&self, vk: u8) -> bool {
        let state = self.inner.state();
        state.keyboard_focus
            && state
                .keys_down
                .iter()
                .any(|&code| crate::keys::virtual_key_evdev(code) == Some(vk))
    }

    pub fn pointer(&self) -> Option<Pointer> {
        self.inner.state().pointer_snapshot()
    }

    pub fn take_wheel(&self) -> i32 {
        self.inner.state().take_wheel()
    }

    pub fn hide_cursor(&self, hidden: bool) {
        self.submit(PendingOp::HideCursor(hidden));
    }

    pub fn set_cursor_position_hint(&self, x: f64, y: f64) {
        self.submit(PendingOp::CursorHint(
            (x * 256.0) as i32,
            (y * 256.0) as i32,
        ));
    }

    pub fn set_pointer_confined(&self, confined: bool) {
        self.submit(PendingOp::SetPointerConfined(confined));
    }

    pub fn set_pointer_locked(&self, locked: bool) {
        self.submit(PendingOp::SetPointerLocked(locked));
    }

    pub fn set_picture(&self, width: u32, height: u32) {
        self.submit(PendingOp::SetPicture((width, height)));
    }

    pub fn set_fullscreen(&self, fullscreen: bool) {
        self.submit(PendingOp::SetFullscreen(fullscreen));
    }

    pub(crate) fn pending_pointer_delta(&self) -> Option<[f64; 2]> {
        let state = self.inner.state();
        (state.pointer_locked && state.keyboard_focus).then(|| [state.rel_dx.trunc(), state.rel_dy.trunc()])
    }

    pub fn take_pointer_delta(&self) -> (i32, i32) {
        self.inner.state().take_pointer_delta()
    }

    /// Adds motion Steam Input sent through XTest while the title has the pointer locked.
    pub(crate) fn inject_pointer_motion(&self, dx: f64, dy: f64) {
        let mut state = self.inner.state();
        if state.keyboard_focus && state.pointer_locked {
            state.rel_dx += dx;
            state.rel_dy += dy;
        }
    }

    pub fn wait_event(&self) -> Option<Event> {
        self.inner.pending().get_or_insert_with(Vec::new);
        self.pump(None, || {
            let ops = self
                .inner
                .pending()
                .as_mut()
                .map(std::mem::take)
                .unwrap_or_default();
            for op in ops {
                self.inner.apply(op);
            }
            self.inner.state().events.pop_front()
        })
    }

    fn pump<T>(
        &self,
        deadline: Option<Instant>,
        mut ready: impl FnMut() -> Option<T>,
    ) -> Option<T> {
        let wl = self.wl;
        let wl_fd = unsafe { (wl.display_get_fd)(self.display) };
        let wake_fd = self.inner.wake_fd;
        loop {
            if let Some(value) = ready() {
                return Some(value);
            }
            let timeout = match deadline {
                Some(end) => end
                    .checked_duration_since(Instant::now())?
                    .as_millis()
                    .min(i32::MAX as u128) as c_int,
                None => -1,
            };
            // SAFETY: canonical libwayland-client thread-safe read sequence on
            // our private `wl_event_queue`. Every `prepare_read_queue == 0` is
            // paired with either `read_events` or `cancel_read`.
            unsafe {
                if (wl.display_get_error)(self.display) != 0 {
                    return None;
                }
                if (wl.display_prepare_read_queue)(self.display, self.queue) != 0 {
                    if (wl.display_dispatch_queue_pending)(self.display, self.queue) < 0 {
                        return None;
                    }
                    continue;
                }
                let mut need_pollout = false;
                if (wl.display_flush)(self.display) < 0 {
                    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                    if err == libc::EAGAIN {
                        need_pollout = true;
                    } else {
                        (wl.display_cancel_read)(self.display);
                        return None;
                    }
                }

                let mut fds = [
                    libc::pollfd {
                        fd: wl_fd,
                        events: libc::POLLIN | if need_pollout { libc::POLLOUT } else { 0 },
                        revents: 0,
                    },
                    libc::pollfd {
                        fd: wake_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    },
                ];
                let rc = libc::poll(fds.as_mut_ptr(), 2, timeout);
                if rc == 0 {
                    (wl.display_cancel_read)(self.display);
                    return None;
                }
                if rc < 0 {
                    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                    (wl.display_cancel_read)(self.display);
                    if err == libc::EINTR {
                        continue;
                    }
                    return None;
                }

                if fds[1].revents & libc::POLLIN != 0 {
                    let mut counter = 0u64;
                    let _ = libc::read(wake_fd, (&raw mut counter).cast(), size_of::<u64>());
                }

                if fds[0].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                    if (wl.display_read_events)(self.display) < 0 {
                        return None;
                    }
                    if (wl.display_dispatch_queue_pending)(self.display, self.queue) < 0 {
                        return None;
                    }
                } else {
                    (wl.display_cancel_read)(self.display);
                }
            }
        }
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        // Destroy all proxies, wrapper, queue, and display BEFORE `self.inner`
        // drops so no dispatcher callback can fire after `Inner` is freed.
        let mut p = self.inner.proxies();
        unsafe {
            self.inner.destroy_proxy(
                p.idle_inhibitor,
                Some((zwp_idle_inhibitor_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.idle_inhibit_manager,
                Some((zwp_idle_inhibit_manager_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.locked_pointer,
                Some((zwp_locked_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.confined_pointer,
                Some((zwp_confined_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.cursor_shape_device,
                Some((wp_cursor_shape_device_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.relative_pointer,
                Some((zwp_relative_pointer_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.keyboard,
                Some((
                    wl_keyboard::REQ_RELEASE_OPCODE as u32,
                    wl_keyboard::REQ_RELEASE_SINCE,
                )),
            );
            self.inner.destroy_proxy(
                p.pointer,
                Some((
                    wl_pointer::REQ_RELEASE_OPCODE as u32,
                    wl_pointer::REQ_RELEASE_SINCE,
                )),
            );
            self.inner.destroy_proxy(
                p.content_type,
                Some((wp_content_type_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.fractional_scale,
                Some((wp_fractional_scale_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.viewport,
                Some((wp_viewport::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.decoration,
                Some((zxdg_toplevel_decoration_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.xdg_toplevel,
                Some((xdg_toplevel::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.xdg_surface,
                Some((xdg_surface::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner
                .destroy_proxy(p.surface, Some((wl_surface::REQ_DESTROY_OPCODE as u32, 1)));
            for out in p.outputs.drain(..) {
                self.inner.destroy_proxy(
                    out,
                    Some((
                        wl_output::REQ_RELEASE_OPCODE as u32,
                        wl_output::REQ_RELEASE_SINCE,
                    )),
                );
            }
            self.inner.destroy_proxy(
                p.seat,
                Some((
                    wl_seat::REQ_RELEASE_OPCODE as u32,
                    wl_seat::REQ_RELEASE_SINCE,
                )),
            );
            self.inner.destroy_proxy(
                p.viewporter,
                Some((wp_viewporter::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.fractional_scale_manager,
                Some((wp_fractional_scale_manager_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.content_type_manager,
                Some((wp_content_type_manager_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.cursor_shape_manager,
                Some((wp_cursor_shape_manager_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.pointer_constraints,
                Some((zwp_pointer_constraints_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.relative_pointer_manager,
                Some((
                    zwp_relative_pointer_manager_v1::REQ_DESTROY_OPCODE as u32,
                    1,
                )),
            );
            self.inner.destroy_proxy(
                p.decoration_manager,
                Some((zxdg_decoration_manager_v1::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(
                p.xdg_wm_base,
                Some((xdg_wm_base::REQ_DESTROY_OPCODE as u32, 1)),
            );
            self.inner.destroy_proxy(p.compositor, None);
            self.inner.destroy_proxy(p.registry, None);
            drop(p);

            (self.wl.proxy_wrapper_destroy)(self.display_wrapper);
            (self.wl.event_queue_destroy)(self.queue);
            (self.wl.display_disconnect)(self.display);
            libc::close(self.inner.wake_fd);
        }
    }
}
