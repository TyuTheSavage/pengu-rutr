//! Steam Input pointer motion for a native Wayland window.
//!
//! Steam Input translates the gyro and mouse-like macros to XTest pointer events in Xwayland.
//! A native Wayland title never receives those events. This module listens through XCB and
//! XInput2 for RawMotion from the XTEST pointer device and adds its motion to the title's
//! relative pointer state while the title has keyboard focus and the pointer locked.
//!
//! Absolute XTest moves (`XTestFakeMotionEvent`) also arrive as RawMotion, carrying target
//! coordinates rather than a delta. Selecting `XI_Motion` on the master pointers alongside
//! `XI_RawMotion` on the XTEST device (with a `QueryPointer` fallback when no `XI_Motion`
//! follows) lets us drop raw events whose values match the resulting root position.
//!
//! `libxcb` and `libxcb-xinput` are loaded at runtime, so this adds no link-time dependency,
//! installs no process-global Xlib error handlers, and returns cleanly if the X server goes
//! away.

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::size_of;
use std::ptr;
use std::sync::Once;

static START: Once = Once::new();

const GENERIC_EVENT: u8 = 35;
const XI_MOTION: u16 = 6;
const XI_RAW_MOTION: u16 = 17;
const XI_ALL_DEVICES: u16 = 0;
const XI_ALL_MASTER_DEVICES: u16 = 1;
const XI_EVENT_MASK_MOTION: u32 = 1 << 6;
const XI_EVENT_MASK_RAW_MOTION: u32 = 1 << 17;
const XTEST_POINTER: &[u8] = b"Virtual core XTEST pointer";

pub(crate) fn start() {
    START.call_once(|| {
        let set = |name: &str| std::env::var_os(name).is_some_and(|value| !value.is_empty());
        if !(set("DISPLAY") && set("SteamGameId")) {
            return;
        }
        if let Err(error) = pengvin_linux::thread::spawn(
            pengvin_linux::thread::Class::Io,
            "steam input pointer",
            0,
            run,
        ) {
            tracing::warn!(error = %error, "no Steam Input pointer thread");
        }
    });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Cookie {
    sequence: u32,
}

#[repr(C)]
struct Screen {
    root: u32,
    _rest: [u8; 36],
}

#[repr(C)]
struct ScreenIterator {
    data: *const Screen,
    rem: c_int,
    index: c_int,
}

#[repr(C)]
struct QueryExtensionReply {
    response_type: u8,
    _pad0: u8,
    _sequence: u16,
    _length: u32,
    present: u8,
    major_opcode: u8,
    _first_event: u8,
    _first_error: u8,
}

#[repr(C)]
struct QueryPointerReply {
    response_type: u8,
    _same_screen: u8,
    _sequence: u16,
    _length: u32,
    _root: u32,
    _child: u32,
    root_x: i16,
    root_y: i16,
    _win_x: i16,
    _win_y: i16,
    _mask: u16,
    _pad0: [u8; 2],
}

#[repr(C)]
struct XiQueryVersionReply {
    response_type: u8,
    _pad0: u8,
    _sequence: u16,
    _length: u32,
    major_version: u16,
    minor_version: u16,
    _pad1: [u8; 20],
}

#[repr(C)]
struct XiDeviceInfo {
    deviceid: u16,
    _type: u16,
    _attachment: u16,
    _num_classes: u16,
    name_len: u16,
    _enabled: u8,
    _pad0: u8,
}

#[repr(C)]
struct XiDeviceInfoIterator {
    data: *mut XiDeviceInfo,
    rem: c_int,
    index: c_int,
}

/// Wire layout of `xcb_input_event_mask_t` followed by one 32-bit event mask word.
#[repr(C)]
struct EventMask {
    deviceid: u16,
    mask_len: u16,
    mask: u32,
}

/// `xcb_ge_generic_event_t` as returned by `xcb_wait_for_event`.
#[repr(C)]
struct GeGenericEvent {
    response_type: u8,
    extension: u8,
    _sequence: u16,
    length: u32,
    event_type: u16,
    _pad0: [u8; 22],
    _full_sequence: u32,
}

/// `xcb_input_raw_motion_event_t` (`xcb_input_raw_button_press_event_t`).
#[repr(C)]
struct RawMotionEvent {
    response_type: u8,
    extension: u8,
    _sequence: u16,
    length: u32,
    event_type: u16,
    deviceid: u16,
    _time: u32,
    _detail: u32,
    sourceid: u16,
    valuators_len: u16,
    _flags: u32,
    _pad0: [u8; 4],
    _full_sequence: u32,
}

/// `xcb_input_motion_event_t` (`xcb_input_button_press_event_t`).
#[repr(C)]
struct MotionEvent {
    response_type: u8,
    extension: u8,
    _sequence: u16,
    length: u32,
    event_type: u16,
    deviceid: u16,
    _time: u32,
    _detail: u32,
    _root: u32,
    _event: u32,
    _child: u32,
    _full_sequence: u32,
    root_x: i32,
    root_y: i32,
    _event_x: i32,
    _event_y: i32,
    _buttons_len: u16,
    _valuators_len: u16,
    sourceid: u16,
    _pad0: [u8; 2],
    _flags: u32,
    _mods: [u32; 4],
    _group: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp3232 {
    integral: i32,
    frac: u32,
}

struct Api {
    connect: unsafe extern "C" fn(*const c_char, *mut c_int) -> *mut c_void,
    connection_has_error: unsafe extern "C" fn(*mut c_void) -> c_int,
    disconnect: unsafe extern "C" fn(*mut c_void),
    get_setup: unsafe extern "C" fn(*mut c_void) -> *const c_void,
    setup_roots_iterator: unsafe extern "C" fn(*const c_void) -> ScreenIterator,
    screen_next: unsafe extern "C" fn(*mut ScreenIterator),
    get_extension_data:
        unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const QueryExtensionReply,
    wait_for_event: unsafe extern "C" fn(*mut c_void) -> *mut GeGenericEvent,
    poll_for_queued_event: unsafe extern "C" fn(*mut c_void) -> *mut GeGenericEvent,
    query_pointer: unsafe extern "C" fn(*mut c_void, u32) -> Cookie,
    query_pointer_reply:
        unsafe extern "C" fn(*mut c_void, Cookie, *mut *mut c_void) -> *mut QueryPointerReply,
    request_check: unsafe extern "C" fn(*mut c_void, Cookie) -> *mut c_void,
    flush: unsafe extern "C" fn(*mut c_void) -> c_int,
    xi_id: *mut c_void,
    xi_query_version: unsafe extern "C" fn(*mut c_void, u16, u16) -> Cookie,
    xi_query_version_reply:
        unsafe extern "C" fn(*mut c_void, Cookie, *mut *mut c_void) -> *mut XiQueryVersionReply,
    xi_query_device: unsafe extern "C" fn(*mut c_void, u16) -> Cookie,
    xi_query_device_reply:
        unsafe extern "C" fn(*mut c_void, Cookie, *mut *mut c_void) -> *mut c_void,
    xi_query_device_infos_iterator: unsafe extern "C" fn(*const c_void) -> XiDeviceInfoIterator,
    xi_device_info_next: unsafe extern "C" fn(*mut XiDeviceInfoIterator),
    xi_device_info_name: unsafe extern "C" fn(*const XiDeviceInfo) -> *const c_char,
    xi_device_info_name_length: unsafe extern "C" fn(*const XiDeviceInfo) -> c_int,
    xi_select_events_checked:
        unsafe extern "C" fn(*mut c_void, u32, u16, *const EventMask) -> Cookie,
}

struct Connection<'a> {
    api: &'a Api,
    raw: *mut c_void,
}

impl Drop for Connection<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.raw` came from `xcb_connect` and has not been disconnected yet.
        unsafe { (self.api.disconnect)(self.raw) };
    }
}

unsafe fn load<T: Copy>(library: *mut c_void, symbol: &CStr) -> Option<T> {
    // SAFETY: `library` is an open dlopen handle and `symbol` is NUL-terminated.
    let pointer = unsafe { libc::dlsym(library, symbol.as_ptr()) };
    if pointer.is_null() {
        return None;
    }
    assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
    // SAFETY: the caller asks for the symbol's C ABI type, which is pointer-sized.
    Some(unsafe { std::mem::transmute_copy(&pointer) })
}

unsafe fn load_api() -> Option<Api> {
    // SAFETY: both libraries stay loaded for the process lifetime and only their symbols are read.
    let xcb = unsafe { libc::dlopen(c"libxcb.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if xcb.is_null() {
        return None;
    }
    // SAFETY: as above.
    let xi = unsafe {
        libc::dlopen(
            c"libxcb-xinput.so.0".as_ptr(),
            libc::RTLD_NOW | libc::RTLD_LOCAL,
        )
    };
    if xi.is_null() {
        return None;
    }
    let xi_id = unsafe { libc::dlsym(xi, c"xcb_input_id".as_ptr()) };
    if xi_id.is_null() {
        return None;
    }
    Some(Api {
        connect: unsafe { load(xcb, c"xcb_connect")? },
        connection_has_error: unsafe { load(xcb, c"xcb_connection_has_error")? },
        disconnect: unsafe { load(xcb, c"xcb_disconnect")? },
        get_setup: unsafe { load(xcb, c"xcb_get_setup")? },
        setup_roots_iterator: unsafe { load(xcb, c"xcb_setup_roots_iterator")? },
        screen_next: unsafe { load(xcb, c"xcb_screen_next")? },
        get_extension_data: unsafe { load(xcb, c"xcb_get_extension_data")? },
        wait_for_event: unsafe { load(xcb, c"xcb_wait_for_event")? },
        poll_for_queued_event: unsafe { load(xcb, c"xcb_poll_for_queued_event")? },
        query_pointer: unsafe { load(xcb, c"xcb_query_pointer")? },
        query_pointer_reply: unsafe { load(xcb, c"xcb_query_pointer_reply")? },
        request_check: unsafe { load(xcb, c"xcb_request_check")? },
        flush: unsafe { load(xcb, c"xcb_flush")? },
        xi_id,
        xi_query_version: unsafe { load(xi, c"xcb_input_xi_query_version")? },
        xi_query_version_reply: unsafe { load(xi, c"xcb_input_xi_query_version_reply")? },
        xi_query_device: unsafe { load(xi, c"xcb_input_xi_query_device")? },
        xi_query_device_reply: unsafe { load(xi, c"xcb_input_xi_query_device_reply")? },
        xi_query_device_infos_iterator: unsafe {
            load(xi, c"xcb_input_xi_query_device_infos_iterator")?
        },
        xi_device_info_next: unsafe { load(xi, c"xcb_input_xi_device_info_next")? },
        xi_device_info_name: unsafe { load(xi, c"xcb_input_xi_device_info_name")? },
        xi_device_info_name_length: unsafe { load(xi, c"xcb_input_xi_device_info_name_length")? },
        xi_select_events_checked: unsafe { load(xi, c"xcb_input_xi_select_events_checked")? },
    })
}

fn fp3232_to_f64(value: Fp3232) -> f64 {
    f64::from(value.integral) + f64::from(value.frac) / 4_294_967_296.0
}

fn fp1616_to_f64(value: i32) -> f64 {
    f64::from(value) / 65_536.0
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RawMove {
    has_x: bool,
    has_y: bool,
    dx: f64,
    dy: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BridgeEvent {
    Raw(RawMove),
    Motion(f64, f64),
}

/// Parses an `xcb_input_raw_motion_event_t` buffer (including its trailing valuator mask and
/// `fp3232` axis values) into the first two axes.
fn parse_raw_motion(bytes: &[u8]) -> Option<RawMove> {
    if bytes.len() < size_of::<RawMotionEvent>() {
        return None;
    }
    let valuators_len = u16::from_ne_bytes(bytes[22..24].try_into().ok()?);
    let mask_bytes = usize::from(valuators_len).checked_mul(4)?;
    if mask_bytes == 0 {
        return None;
    }
    let mask_start = size_of::<RawMotionEvent>();
    let values_start = mask_start.checked_add(mask_bytes)?;
    if values_start > bytes.len() {
        return None;
    }
    let bits = bytes[mask_start];
    let has_x = bits & 1 != 0;
    let has_y = bits & 2 != 0;
    let count = usize::from(has_x) + usize::from(has_y);
    if count == 0 {
        return None;
    }
    let values_end = values_start.checked_add(count * size_of::<Fp3232>())?;
    if values_end > bytes.len() {
        return None;
    }
    let read_axis = |index: usize| -> Fp3232 {
        let at = values_start + index * size_of::<Fp3232>();
        Fp3232 {
            integral: i32::from_ne_bytes(bytes[at..at + 4].try_into().unwrap()),
            frac: u32::from_ne_bytes(bytes[at + 4..at + 8].try_into().unwrap()),
        }
    };
    let mut index = 0;
    let dx = if has_x {
        let value = fp3232_to_f64(read_axis(index));
        index += 1;
        value
    } else {
        0.0
    };
    let dy = if has_y {
        fp3232_to_f64(read_axis(index))
    } else {
        0.0
    };
    Some(RawMove {
        has_x,
        has_y,
        dx,
        dy,
    })
}

/// Drops absolute XTest moves (`XTestFakeMotionEvent`), whose RawMotion carries the target
/// root coordinates instead of a relative delta.
fn is_absolute_move(raw: RawMove, root: (f64, f64)) -> bool {
    if !raw.has_x && !raw.has_y {
        return false;
    }
    const EPS: f64 = 1e-3;
    let x_matches = !raw.has_x || (raw.dx - root.0).abs() < EPS;
    let y_matches = !raw.has_y || (raw.dy - root.1).abs() < EPS;
    x_matches && y_matches
}

/// Resolves one `RawMove` against the immediately following `XI_Motion` if one is queued,
/// otherwise calls `query_pointer` (which also pulls any split-packet `XI_Motion` into `queue`).
/// Returns `Some((dx, dy))` for a relative move, or `None` if it was absolute or zero.
fn resolve_raw_move<F>(
    raw: RawMove,
    queue: &mut VecDeque<BridgeEvent>,
    mut query_pointer: F,
) -> Option<(f64, f64)>
where
    F: FnMut(&mut VecDeque<BridgeEvent>) -> Option<(f64, f64)>,
{
    let root = if let Some(BridgeEvent::Motion(rx, ry)) = queue.front().copied() {
        queue.pop_front();
        Some((rx, ry))
    } else {
        let queried = query_pointer(queue);
        if let Some(BridgeEvent::Motion(rx, ry)) = queue.front().copied() {
            queue.pop_front();
            Some((rx, ry))
        } else {
            queried
        }
    };
    if let Some(root) = root
        && is_absolute_move(raw, root)
    {
        return None;
    }
    if raw.dx == 0.0 && raw.dy == 0.0 {
        return None;
    }
    Some((raw.dx, raw.dy))
}

unsafe fn decode_event(
    event: *const GeGenericEvent,
    opcode: u8,
    xtest: u16,
) -> Option<BridgeEvent> {
    // SAFETY: `event` came from `xcb_wait_for_event` / `xcb_poll_for_queued_event` and is non-null.
    let header = unsafe { &*event };
    if (header.response_type & 0x7f) != GENERIC_EVENT || header.extension != opcode {
        return None;
    }
    let extra = (header.length as usize).checked_mul(4)?;
    let total_bytes = size_of::<GeGenericEvent>().checked_add(extra)?;
    match header.event_type {
        XI_RAW_MOTION => {
            if total_bytes < size_of::<RawMotionEvent>() {
                return None;
            }
            // SAFETY: `total_bytes >= size_of::<RawMotionEvent>()` and `event` is an XGE RawMotion.
            let raw = unsafe { &*event.cast::<RawMotionEvent>() };
            if raw.deviceid != xtest && raw.sourceid != xtest {
                return None;
            }
            // SAFETY: libxcb allocated `36 + length * 4` bytes for this generic event.
            let bytes = unsafe { std::slice::from_raw_parts(event.cast::<u8>(), total_bytes) };
            parse_raw_motion(bytes).map(BridgeEvent::Raw)
        }
        XI_MOTION => {
            if total_bytes < size_of::<MotionEvent>() {
                return None;
            }
            // SAFETY: `total_bytes >= size_of::<MotionEvent>()` and `event` is an XGE Motion event.
            let motion = unsafe { &*event.cast::<MotionEvent>() };
            if motion.deviceid != xtest && motion.sourceid != xtest {
                return None;
            }
            Some(BridgeEvent::Motion(
                fp1616_to_f64(motion.root_x),
                fp1616_to_f64(motion.root_y),
            ))
        }
        _ => None,
    }
}

unsafe fn drain_queued(
    api: &Api,
    conn: *mut c_void,
    opcode: u8,
    xtest: u16,
    queue: &mut VecDeque<BridgeEvent>,
) {
    loop {
        // SAFETY: `conn` is an open XCB connection.
        let event = unsafe { (api.poll_for_queued_event)(conn) };
        if event.is_null() {
            break;
        }
        // SAFETY: `event` is non-null and owned by us until freed below.
        if let Some(parsed) = unsafe { decode_event(event, opcode, xtest) } {
            queue.push_back(parsed);
        }
        // SAFETY: events returned by libxcb are heap-allocated with libc malloc.
        unsafe { libc::free(event.cast()) };
    }
}

unsafe fn root_window(api: &Api, conn: *mut c_void, screen_num: c_int) -> Option<u32> {
    // SAFETY: `conn` is an open XCB connection.
    let setup = unsafe { (api.get_setup)(conn) };
    if setup.is_null() {
        return None;
    }
    // SAFETY: `setup` is valid for the lifetime of `conn`.
    let mut iter = unsafe { (api.setup_roots_iterator)(setup) };
    for _ in 0..screen_num.max(0) {
        if iter.rem <= 0 {
            return None;
        }
        // SAFETY: `iter` is a live iterator over the connection's setup screens.
        unsafe { (api.screen_next)(&mut iter) };
    }
    if iter.rem <= 0 || iter.data.is_null() {
        return None;
    }
    // SAFETY: `iter.rem > 0` guarantees `iter.data` points to a valid `Screen`.
    Some(unsafe { (*iter.data).root })
}

unsafe fn xtest_device(api: &Api, conn: *mut c_void) -> Option<u16> {
    // SAFETY: `conn` is an open XCB connection.
    let cookie = unsafe { (api.xi_query_device)(conn, XI_ALL_DEVICES) };
    // SAFETY: `cookie` matches `xcb_input_xi_query_device`.
    let reply = unsafe { (api.xi_query_device_reply)(conn, cookie, ptr::null_mut()) };
    if reply.is_null() {
        return None;
    }
    // SAFETY: `reply` is a non-null `xcb_input_xi_query_device_reply_t`.
    let mut iter = unsafe { (api.xi_query_device_infos_iterator)(reply) };
    let mut found = None;
    while iter.rem > 0 && !iter.data.is_null() {
        // SAFETY: `iter.rem > 0` guarantees `iter.data` points to a valid device info entry.
        let info = unsafe { &*iter.data };
        // SAFETY: `info` lives inside `reply`.
        let name_ptr = unsafe { (api.xi_device_info_name)(info) };
        let name_len = unsafe { (api.xi_device_info_name_length)(info) };
        if !name_ptr.is_null() && name_len >= 0 {
            // SAFETY: `name_ptr` points to `name_len` bytes inside `reply`.
            let name =
                unsafe { std::slice::from_raw_parts(name_ptr.cast::<u8>(), name_len as usize) };
            if name == XTEST_POINTER {
                found = Some(info.deviceid);
                break;
            }
        }
        // SAFETY: advances the live iterator within `reply`.
        unsafe { (api.xi_device_info_next)(&mut iter) };
    }
    // SAFETY: `reply` came from `xcb_input_xi_query_device_reply`.
    unsafe { libc::free(reply) };
    found
}

unsafe fn select_events(api: &Api, conn: *mut c_void, root: u32, device: u16) -> bool {
    // `XI_Motion` from the XTEST device itself carries the pointer position from before the
    // move, so it is taken from the master pointers; `decode_event` matches it on `sourceid`.
    let masks = [
        EventMask {
            deviceid: device,
            mask_len: 1,
            mask: XI_EVENT_MASK_RAW_MOTION,
        },
        EventMask {
            deviceid: XI_ALL_MASTER_DEVICES,
            mask_len: 1,
            mask: XI_EVENT_MASK_MOTION,
        },
    ];
    // SAFETY: `conn` and `root` are valid and each of the two masks has `mask_len = 1` trailing
    // u32 word.
    let cookie = unsafe { (api.xi_select_events_checked)(conn, root, 2, masks.as_ptr()) };
    // SAFETY: `cookie` came from `xcb_input_xi_select_events_checked`.
    let error = unsafe { (api.request_check)(conn, cookie) };
    if !error.is_null() {
        // SAFETY: errors returned by `xcb_request_check` are freed with `libc::free`.
        unsafe { libc::free(error) };
        return false;
    }
    // SAFETY: `conn` is an open XCB connection.
    unsafe { (api.flush)(conn) };
    unsafe { (api.connection_has_error)(conn) == 0 }
}

unsafe fn query_pointer(api: &Api, conn: *mut c_void, root: u32) -> Option<(f64, f64)> {
    // SAFETY: `conn` and `root` are valid.
    let cookie = unsafe { (api.query_pointer)(conn, root) };
    // SAFETY: `cookie` came from `xcb_query_pointer`.
    let reply = unsafe { (api.query_pointer_reply)(conn, cookie, ptr::null_mut()) };
    if reply.is_null() {
        return None;
    }
    // SAFETY: `reply` is a non-null `xcb_query_pointer_reply_t`.
    let pos = unsafe { (f64::from((*reply).root_x), f64::from((*reply).root_y)) };
    // SAFETY: `reply` came from `xcb_query_pointer_reply`.
    unsafe { libc::free(reply.cast()) };
    Some(pos)
}

fn run() {
    pengvin_linux::thread::prefer_latency();
    // SAFETY: only symbol addresses and XCB calls with valid handles are involved below.
    let Some(api) = (unsafe { load_api() }) else {
        tracing::warn!("Steam Input pointer bridge: libxcb/libxcb-xinput not available");
        return;
    };
    let mut screen_num = 0;
    // SAFETY: null selects the display named by $DISPLAY.
    let raw_conn = unsafe { (api.connect)(ptr::null(), &mut screen_num) };
    if raw_conn.is_null() {
        tracing::warn!("Steam Input pointer bridge: no X display");
        return;
    }
    let conn = Connection {
        api: &api,
        raw: raw_conn,
    };
    // SAFETY: `conn.raw` came from `xcb_connect`.
    if unsafe { (api.connection_has_error)(conn.raw) } != 0 {
        tracing::warn!("Steam Input pointer bridge: no X display");
        return;
    }
    // SAFETY: `conn.raw` is open and `api.xi_id` is `xcb_input_id`.
    let ext = unsafe { (api.get_extension_data)(conn.raw, api.xi_id) };
    // SAFETY: `ext` is owned by libxcb for the lifetime of `conn`.
    let Some(opcode) = (!ext.is_null())
        .then(|| unsafe { &*ext })
        .filter(|reply| reply.present != 0)
        .map(|reply| reply.major_opcode)
    else {
        tracing::warn!("Steam Input pointer bridge: XInputExtension unavailable");
        return;
    };
    // Ask for XInput 2.2 so raw events still arrive when another client grabs the device.
    // SAFETY: `conn.raw` is open.
    let ver_cookie = unsafe { (api.xi_query_version)(conn.raw, 2, 2) };
    // SAFETY: `ver_cookie` matches `xcb_input_xi_query_version`.
    let ver_reply = unsafe { (api.xi_query_version_reply)(conn.raw, ver_cookie, ptr::null_mut()) };
    if ver_reply.is_null() {
        tracing::warn!("Steam Input pointer bridge: XIQueryVersion failed");
        return;
    }
    // SAFETY: `ver_reply` is non-null.
    let (major, minor) = unsafe { ((*ver_reply).major_version, (*ver_reply).minor_version) };
    // SAFETY: `ver_reply` came from `xcb_input_xi_query_version_reply`.
    unsafe { libc::free(ver_reply.cast()) };
    if major < 2 {
        tracing::warn!(
            major,
            minor,
            "Steam Input pointer bridge: XInput 2.0 required"
        );
        return;
    }
    // SAFETY: `conn.raw` is open.
    let Some(root) = (unsafe { root_window(&api, conn.raw, screen_num) }) else {
        tracing::warn!("Steam Input pointer bridge: no X root window");
        return;
    };
    // SAFETY: `conn.raw` is open.
    let Some(xtest) = (unsafe { xtest_device(&api, conn.raw) }) else {
        tracing::warn!("Steam Input pointer bridge: XTEST pointer not found");
        return;
    };
    // SAFETY: `conn.raw` and `root` are valid.
    if !unsafe { select_events(&api, conn.raw, root, xtest) } {
        tracing::warn!(
            device = xtest,
            "Steam Input pointer bridge: failed to select XInput2 events"
        );
        return;
    }
    tracing::info!(device = xtest, "Steam Input pointer bridge active");

    let mut queue = VecDeque::new();
    let mut announced = false;
    loop {
        let next = if let Some(ev) = queue.pop_front() {
            ev
        } else {
            // SAFETY: `conn.raw` is an open XCB connection.
            let event = unsafe { (api.wait_for_event)(conn.raw) };
            if event.is_null() {
                tracing::warn!("Steam Input pointer bridge: lost the X server");
                return;
            }
            // SAFETY: `event` is non-null and owned by us until freed below.
            let parsed = unsafe { decode_event(event, opcode, xtest) };
            // SAFETY: events returned by libxcb are heap-allocated with libc malloc.
            unsafe { libc::free(event.cast()) };
            let Some(ev) = parsed else {
                continue;
            };
            ev
        };

        let BridgeEvent::Raw(raw) = next else {
            continue;
        };

        // Drain any paired `XI_Motion` that arrived in the same socket read before falling back
        // to `xcb_query_pointer`.
        // SAFETY: `conn.raw` is an open XCB connection.
        unsafe { drain_queued(&api, conn.raw, opcode, xtest, &mut queue) };

        let delta = resolve_raw_move(raw, &mut queue, |pending| {
            // SAFETY: `conn.raw` and `root` are valid.
            let pos = unsafe { query_pointer(&api, conn.raw, root) };
            // SAFETY: `conn.raw` is open; drain any `XI_Motion` that arrived before the reply.
            unsafe { drain_queued(&api, conn.raw, opcode, xtest, pending) };
            pos
        });

        // SAFETY: `conn.raw` is open; stop cleanly if the server dropped during `query_pointer`.
        if unsafe { (api.connection_has_error)(conn.raw) } != 0 {
            tracing::warn!("Steam Input pointer bridge: lost the X server");
            return;
        }

        let Some((dx, dy)) = delta else {
            continue;
        };
        if !announced {
            announced = true;
            tracing::info!(dx, dy, "Steam Input pointer bridge: first XTEST RawMotion");
        }
        crate::window::inject_pointer_motion(dx, dy);
    }
}
