
use std::cell::Cell;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::report::{self, Output, Trigger};

const VALVE: u16 = 0x28de;
const SONY: u16 = 0x054c;
const DUALSENSE: u16 = 0x0ce6;
const DUALSENSE_EDGE: u16 = 0x0df2;
const DUALSHOCK4: [u16; 2] = [0x05c4, 0x09cc];
/// 8BitDo's vendor id. The Ultimate 2 Wireless / Bluetooth controller and its 2.4G receiver speak
/// 8BitDo's D-Input HID protocol: rumble is Output Report ID 0x05 written to hidraw.
const EIGHTBITDO: u16 = 0x2dc8;
const ULTIMATE2: [u16; 2] = [0x6011, 0x6012];

pub const KEYCHRON: u16 = 0x3434;

const HID_GROUP_STEAM: u16 = 0x0103;

const BUS_USB: u16 = 0x0003;
const BUS_BLUETOOTH: u16 = 0x0005;

const BTN_JOYSTICK: u16 = 0x120;
const BTN_GAMEPAD: u16 = 0x130;
/// A touchpad's click (hid-playstation's touchpad node reports it as a left button).
const BTN_LEFT: u16 = 0x110;
/// A, Z and Space: keys every keyboard has and no pad reports.
const KEYBOARD_KEYS: [u16; 3] = [30, 44, 57];
const EV_FF: u16 = 0x15;
const FF_RUMBLE: u16 = 0x50;

/// Bitmap sizes for evdev `EVIOCGBIT` / `EVIOCGKEY`: `KEY_MAX` 0x2ff, `ABS_MAX` 0x3f, `EV_MAX` 0x1f.
pub const KEY_BYTES: usize = 0x300 / 8;
pub const ABS_BYTES: usize = 0x40 / 8;
pub const EV_BYTES: usize = 0x20 / 8;

const ANCESTORS: usize = 8;

fn is_device(event: &File) -> bool {
    use std::os::unix::fs::FileTypeExt;
    event.metadata().is_ok_and(|node| node.file_type().is_char_device())
}

const fn ev_ioc(dir: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | ((b'E' as u64) << 8) | nr
}
const IOC_READ: u64 = 2;
const IOC_WRITE: u64 = 1;

const EVIOCGKEY: u64 = ev_ioc(IOC_READ, 0x18, KEY_BYTES);
const fn eviocgbit(ev: u16, len: usize) -> u64 {
    ev_ioc(IOC_READ, 0x20 + ev as u64, len)
}
const fn eviocgabs(abs: u16) -> u64 {
    ev_ioc(IOC_READ, 0x40 + abs as u64, std::mem::size_of::<AbsInfo>())
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AbsInfo {
    pub value: i32,
    pub minimum: i32,
    pub maximum: i32,
    pub fuzz: i32,
    pub flat: i32,
    pub resolution: i32,
}

const _: () = assert!(std::mem::size_of::<AbsInfo>() == 24);

/// `_IOW('E', 0x80, struct ff_effect)` on Linux (x86-64 and arm64).
const EVIOCSFF: u64 = ev_ioc(IOC_WRITE, 0x80, std::mem::size_of::<FfEffect>());

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct FfEffect {
    kind: u16,
    id: i16,
    direction: u16,
    trigger_button: u16,
    trigger_interval: u16,
    replay_length: u16,
    replay_delay: u16,
    hole: u16,
    strong_magnitude: u16,
    weak_magnitude: u16,
    pad: [u16; 2],
    rest: [u64; 3],
}

const _: () = assert!(std::mem::size_of::<FfEffect>() == 48);
const _: () = assert!(std::mem::offset_of!(FfEffect, strong_magnitude) == 16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    DualSense,
    DualSenseEdge,
    DualShock4,
    SteamController2015,
    SteamController2026,
    Ultimate2,
    Other,
}

impl Kind {
    fn of(vendor: u16, product: u16) -> Kind {
        match (vendor, product) {
            (SONY, DUALSENSE) => Kind::DualSense,
            (SONY, DUALSENSE_EDGE) => Kind::DualSenseEdge,
            (SONY, p) if DUALSHOCK4.contains(&p) => Kind::DualShock4,
            (VALVE, 0x1102 | 0x1142) => Kind::SteamController2015,
            (VALVE, 0x1302..=0x1305) => Kind::SteamController2026,
            (EIGHTBITDO, p) if ULTIMATE2.contains(&p) => Kind::Ultimate2,
            _ => Kind::Other,
        }
    }

    fn has_sony_outputs(self) -> bool {
        matches!(
            self,
            Kind::DualSense | Kind::DualSenseEdge | Kind::DualShock4
        )
    }

    /// Whether the pad takes rumble as a raw HID output report written to its hidraw node when its
    /// evdev interface exposes no `EV_FF`.
    pub fn has_hid_rumble(self) -> bool {
        matches!(self, Kind::Ultimate2)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub event: PathBuf,
    pub name: String,
    pub kind: Kind,
    pub bus: u16,
    pub vendor: u16,
    pub product: u16,
    /// The input device's version (its firmware, for some pads).
    pub version: u16,
    pub driver: String,
    pub hidraw: Option<PathBuf>,
    /// A Sony pad's touchpad: hid-playstation puts it on an input node of its own under the same HID device.
    pub touchpad: Option<PathBuf>,
    pub rumble: bool,
    /// A joystick, not a gamepad, on a device that is also a keyboard: the analog joystick interface of a
    /// Hall-effect keyboard (a Keychron Q1 HE, or its Link receiver) is one, with every axis at rest in the middle.
    pub keyboard_joystick: bool,
}

impl Found {
    pub fn steam_client(&self) -> Option<&Path> {
        self.hidraw
            .as_deref()
            .filter(|_| self.kind == Kind::SteamController2026 && self.driver == "hid-steam")
    }

    pub fn idle_joystick(&self) -> bool {
        self.keyboard_joystick && self.vendor != KEYCHRON
    }

    pub fn is_usb(&self) -> bool {
        self.bus == BUS_USB
    }

    pub fn same_device(&self, other: &Found) -> bool {
        (&self.event, &self.name, self.bus, self.vendor, self.product, self.version)
            == (&other.event, &other.name, other.bus, other.vendor, other.product, other.version)
    }

    pub fn has_hid_rumble(&self) -> bool {
        self.kind.has_hid_rumble() && self.hidraw.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteamClient {
    pub node: PathBuf,
    pub bus: u16,
    pub vendor: u16,
    pub product: u16,
}

pub fn steam_clients(dev: &Path, sys: &Path) -> Vec<SteamClient> {
    steam_interfaces(dev, sys, false).0
}

pub(super) fn steam_grip_clients(dev: &Path, sys: &Path) -> Vec<SteamClient> {
    steam_interfaces(dev, sys, true).0
}

// Steam Input can leave the physical controller on hid-generic. Notice it
// during the normal scan without opening a device or reading its descriptor.
pub(super) fn steam_interfaces(dev: &Path, sys: &Path, grips: bool) -> (Vec<SteamClient>, bool) {
    let mut has_grips = false;
    let mut clients: Vec<SteamClient> = fs::read_dir(sys.join("class/hidraw"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let hid = entry.path().join("device");
            let uevent = fs::read_to_string(hid.join("uevent")).ok()?;
            let group = uevent
                .lines()
                .find_map(|line| line.strip_prefix("MODALIAS=hid:b"))
                .and_then(|alias| alias.get(5..9))
                .and_then(|group| u16::from_str_radix(group, 16).ok());
            let (bus, vendor, product) = parse_hid_id(&uevent)?;
            if Kind::of(vendor, product) != Kind::SteamController2026 {
                return None;
            }
            let supported = bus == BUS_USB && matches!(product, 0x1302 | 0x1304 | 0x1305);
            has_grips |= supported;
            if grips {
                // A Puck also has a management interface. Only the controller slots
                // advertise the PCM output report. Leave Steam's input driver alone.
                if !supported
                    || !(group == Some(HID_GROUP_STEAM) || uevent.lines().any(|s| s == "DRIVER=hid-generic"))
                    || !fs::read(hid.join("report_descriptor")).ok()?.windows(2).any(|w| w == [0x85, 0x88])
                {
                    return None;
                }
            } else if group != Some(HID_GROUP_STEAM) {
                return None;
            }
            Some(SteamClient {
                node: dev.join(entry.file_name()),
                bus,
                vendor,
                product,
            })
        })
        .collect();
    clients.sort_by(|a, b| a.node.cmp(&b.node));
    (clients, has_grips)
}

pub fn scan(dev: &Path, sys: &Path) -> Vec<Found> {
    let nodes: Vec<(String, String)> = event_nodes(sys)
        .into_iter()
        .map(|name| {
            let caps = sys
                .join("class/input")
                .join(&name)
                .join("device/capabilities/key");
            (name, fs::read_to_string(caps).unwrap_or_default())
        })
        .collect();
    // Only a plain joystick is ever left out, so keyboards are looked for only when one is there.
    let keyboards: Vec<PathBuf> = if nodes.iter().any(|(_, keys)| joystick_only(keys)) {
        nodes
            .iter()
            .filter(|(_, keys)| KEYBOARD_KEYS.iter().all(|&key| has_bit(keys, key)))
            .filter_map(|(name, _)| {
                physical_device(&sys.join("class/input").join(name).join("device"))
            })
            .collect()
    } else {
        Vec::new()
    };
    nodes
        .iter()
        .filter_map(|(name, keys)| probe(dev, sys, name, keys, &keyboards))
        .collect()
}

fn joystick_only(keys: &str) -> bool {
    has_bit(keys, BTN_JOYSTICK) && !has_bit(keys, BTN_GAMEPAD)
}

fn event_nodes(sys: &Path) -> Vec<String> {
    let mut nodes: Vec<(u32, String)> = fs::read_dir(sys.join("class/input"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let index = name.strip_prefix("event")?.parse::<u32>().ok()?;
            Some((index, name))
        })
        .collect();
    nodes.sort();
    nodes.into_iter().map(|(_, name)| name).collect()
}

/// The device an input node belongs to: for USB HID the USB device, which all its interfaces share;
/// for other HID the HID device itself, since every Bluetooth device hangs under its adapter's USB device.
fn physical_device(device: &Path) -> Option<PathBuf> {
    let hid = hid_device(device);
    let bus = hid.as_ref().and_then(|h| hid_id(h)).map(|(bus, _, _)| bus);
    if hid.is_some() && bus != Some(BUS_USB) {
        return hid;
    }
    let start = fs::canonicalize(device).ok()?;
    start
        .ancestors()
        .take(ANCESTORS)
        .find(|dir| {
            fs::read_to_string(dir.join("uevent"))
                .is_ok_and(|uevent| uevent.lines().any(|line| line == "DEVTYPE=usb_device"))
        })
        .map(Path::to_path_buf)
        .or(hid)
}

fn probe(dev: &Path, sys: &Path, name: &str, keys: &str, keyboards: &[PathBuf]) -> Option<Found> {
    let class = sys.join("class/input").join(name);
    let device = class.join("device");
    if !has_bit(keys, BTN_GAMEPAD) && !has_bit(keys, BTN_JOYSTICK) {
        return None;
    }

    let hid = hid_device(&device);
    let (bus, vendor, product) = match hid.as_ref().and_then(|h| hid_id(h)) {
        Some(ids) => ids,
        None => (
            sysfs_id(&device, "bustype").unwrap_or(0),
            sysfs_id(&device, "vendor").unwrap_or(0),
            sysfs_id(&device, "product").unwrap_or(0),
        ),
    };
    let version = sysfs_id(&device, "version").unwrap_or(0);
    let kind = Kind::of(vendor, product);
    let driver = fs::read_link(device.join("device/driver"))
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();

    let touchpad = hid
        .as_deref()
        .filter(|_| kind.has_sony_outputs())
        .and_then(|hid| touchpad_node(hid, dev));
    let hidraw = hid.as_deref().and_then(|hid| match kind {
        Kind::SteamController2026 if driver == "hid-steam" => steam_client(hid, dev),
        kind if kind.has_sony_outputs() || kind.has_hid_rumble() => hidraw_node(hid, dev),
        _ => None,
    });
    let ff = fs::read_to_string(device.join("capabilities/ff")).unwrap_or_default();
    let label = fs::read_to_string(device.join("name")).unwrap_or_default();
    let keyboard_joystick = joystick_only(keys)
        && physical_device(&device).is_some_and(|physical| keyboards.contains(&physical));
    Some(Found {
        event: dev.join("input").join(name),
        name: label.trim().to_owned(),
        kind,
        bus,
        vendor,
        product,
        version,
        driver,
        hidraw,
        touchpad,
        rumble: has_bit(&ff, FF_RUMBLE),
        keyboard_joystick,
    })
}

fn hid_device(device: &Path) -> Option<PathBuf> {
    let start = fs::canonicalize(device).ok()?;
    start.ancestors().take(ANCESTORS).find_map(|dir| {
        let uevent = fs::read_to_string(dir.join("uevent")).ok()?;
        uevent
            .lines()
            .any(|line| line.starts_with("HID_ID="))
            .then(|| dir.to_path_buf())
    })
}

fn sysfs_id(device: &Path, field: &str) -> Option<u16> {
    let text = fs::read_to_string(device.join("id").join(field)).ok()?;
    u16::from_str_radix(text.trim().strip_prefix("0x").unwrap_or(text.trim()), 16).ok()
}

fn hid_id(hid: &Path) -> Option<(u16, u16, u16)> {
    parse_hid_id(&fs::read_to_string(hid.join("uevent")).ok()?)
}

fn parse_hid_id(uevent: &str) -> Option<(u16, u16, u16)> {
    let value = uevent.lines().find_map(|l| l.strip_prefix("HID_ID="))?;
    let mut parts = value.split(':').map(|p| u32::from_str_radix(p, 16).ok());
    let bus = parts.next()??;
    let vendor = parts.next()??;
    let product = parts.next()??;
    Some((bus as u16, vendor as u16, product as u16))
}

/// The event node of the input under HID device `hid` that clicks like a touchpad: a left button and
/// no pad buttons.
fn touchpad_node(hid: &Path, dev: &Path) -> Option<PathBuf> {
    fs::read_dir(hid.join("input")).ok()?.flatten().find_map(|input| {
        let keys = fs::read_to_string(input.path().join("capabilities/key")).unwrap_or_default();
        if !has_bit(&keys, BTN_LEFT) || has_bit(&keys, BTN_GAMEPAD) {
            return None;
        }
        fs::read_dir(input.path())
            .ok()?
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .find(|n| n.starts_with("event"))
            .map(|n| dev.join("input").join(n))
    })
}

fn steam_client(hid: &Path, dev: &Path) -> Option<PathBuf> {
    let uevent = fs::read_to_string(hid.join("uevent")).ok()?;
    let id = uevent.lines().find(|s| s.starts_with("HID_ID="))?;
    let phys = uevent.lines().find(|s| s.starts_with("HID_PHYS="))?;
    let mut clients = fs::read_dir(hid.parent()?)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path == hid {
                return None;
            }
            let client = fs::read_to_string(path.join("uevent")).ok()?;
            client.lines().any(|line| line == id).then_some(())?;
            client.lines().any(|line| line == phys).then_some(())?;
            hidraw_node(&path, dev)
        });
    let node = clients.next()?;
    clients.next().is_none().then_some(node)
}

/// The touchpad click in a Sony pad's input report (as hid-playstation reads them): the second bit of the
/// third button byte, which follows the four stick bytes on a DualShock 4 and on a DualSense's short report,
/// and the sticks, triggers and a sequence byte on a DualSense's full report. Bluetooth reports carry one
/// (DualSense 0x31) or two (DualShock 4 0x11) bytes more before them. None for any other report.
fn touchpad_click(kind: Kind, report: &[u8]) -> Option<bool> {
    let at = match (kind, report.first()?) {
        (Kind::DualSense | Kind::DualSenseEdge, 0x01) if report.len() >= 64 => 10,
        (Kind::DualSense | Kind::DualSenseEdge, 0x31) => 11,
        (Kind::DualSense | Kind::DualSenseEdge | Kind::DualShock4, 0x01) => 7,
        (Kind::DualShock4, 0x11) => 9,
        _ => return None,
    };
    report.get(at).map(|buttons| buttons & 0x02 != 0)
}

fn hidraw_node(hid: &Path, dev: &Path) -> Option<PathBuf> {
    fs::read_dir(hid.join("hidraw"))
        .ok()?
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("hidraw"))
        .min()
        .map(|n| dev.join(n))
}

/// Whether bit `code` is set in a sysfs capability bitmap: space-separated hex words, the
/// most significant first.
fn has_bit(bits: &str, code: u16) -> bool {
    const WORD: usize = usize::BITS as usize;
    let words: Vec<&str> = bits.split_whitespace().collect();
    let index = usize::from(code) / WORD;
    let Some(word) = words.len().checked_sub(index + 1).map(|i| words[i]) else {
        return false;
    };
    usize::from_str_radix(word, 16).is_ok_and(|w| w & (1 << (usize::from(code) % WORD)) != 0)
}

pub fn access_problem(found: &Found) -> Option<String> {
    if found.kind == Kind::SteamController2026 && found.driver == "hid-steam" {
        let available = found.hidraw.as_ref().is_some_and(|node| {
            let Ok(path) = std::ffi::CString::new(node.as_os_str().as_encoded_bytes()) else {
                return false;
            };
            // SAFETY: `path` is NUL-terminated and outlives the call.
            unsafe { libc::access(path.as_ptr(), libc::R_OK | libc::W_OK) == 0 }
        });
        return (!available).then(|| {
            "Automatic gamepad mode unavailable. Hold Menu for half a second to switch modes."
                .into()
        });
    }
    if found.kind.has_hid_rumble() && !found.rumble {
        let node = found.hidraw.as_ref()?;
        return match OpenOptions::new().write(true).open(node) {
            Ok(_) => None,
            Err(error) => Some(format!(
                "cannot write {}: {error} (install the 8BitDo udev rule, udev/70-8bitdo.rules)",
                node.display()
            )),
        };
    }
    let node = found
        .hidraw
        .as_ref()
        .filter(|_| found.kind.has_sony_outputs())?;
    match OpenOptions::new().write(true).open(node) {
        Ok(_) => None,
        Err(error) => Some(format!(
            "cannot write {}: {error} (install the DualSense udev rule, 70-dualsense.rules)",
            node.display()
        )),
    }
}

/// How long rumble waits after a timed-out upload, on a pad that took uploads before, before trying
/// again.
const RUMBLE_RETRY: std::time::Duration = std::time::Duration::from_secs(2);

/// Motor levels on their way to a pad, handed from the caller to the pad's rumble thread.
#[derive(Debug, Default)]
struct Wanted {
    /// The newest levels asked and not yet taken; older ones still waiting are dropped for it.
    levels: Option<(u16, u16)>,
    /// The levels the motors are known to hold (`None`: unknown, or an upload is under way).
    held: Option<(u16, u16)>,
    /// An upload is under way. It holds the pad's evdev lock, which every ioctl on the pad waits
    /// for: up to the kernel's 30 s on a uinput pad whose maker does not answer.
    uploading: bool,
    /// The pad was let go: the thread ends.
    closed: bool,
}

#[derive(Debug, Default)]
struct RumbleShared {
    wanted: std::sync::Mutex<Wanted>,
    /// Woken for new levels, for the pad let go, and for the rumble thread's end.
    ready: std::sync::Condvar,
    /// The rumble thread has ended (the pad has no usable force feedback, is gone, or was let go):
    /// nothing more is sent to it.
    dead: std::sync::atomic::AtomicBool,
}

/// Marks the rumble thread's end however it ends, a panic included, and wakes whoever waits for it.
struct Ended<'a>(&'a RumbleShared);

impl Drop for Ended<'_> {
    fn drop(&mut self) {
        self.0.dead.store(true, std::sync::atomic::Ordering::Relaxed);
        // Notified under the lock: a waiter that saw the thread still running is already waiting.
        let _wanted = self.0.wanted.lock().unwrap_or_else(|e| e.into_inner());
        self.0.ready.notify_all();
    }
}

/// A pad's rumble, uploaded on a thread of its own. An upload can block for as long as the pad's
/// driver takes to answer: a virtual pad (uinput) whose maker never answers force feedback holds
/// `EVIOCSFF` for the kernel's 30 s, and the caller is a title thread whose stall the title's hang
/// watchdog ends the process for. The upload also holds the pad's evdev lock, so the pad's state is
/// not read by ioctl while one is under way (`Rumbler::quiet`).
#[derive(Debug)]
struct Rumbler {
    shared: std::sync::Arc<RumbleShared>,
}

impl Rumbler {
    /// `motors`: the levels the motors are known to hold now (`None`: unknown, so the first levels
    /// asked are always sent). `upload` runs only on the rumble thread and returns the levels sent.
    fn spawn(
        path: PathBuf,
        xbox_ble: bool,
        motors: Option<(u16, u16)>,
        upload: impl FnMut(&RumbleShared, (u16, u16)) -> io::Result<(u16, u16)> + Send + 'static,
    ) -> io::Result<Rumbler> {
        let shared = std::sync::Arc::new(RumbleShared {
            wanted: std::sync::Mutex::new(Wanted {
                held: motors,
                ..Wanted::default()
            }),
            ..RumbleShared::default()
        });
        let thread_shared = shared.clone();
        std::thread::Builder::new()
            .name("pad rumble".into())
            .spawn(move || {
                let _ended = Ended(&thread_shared);
                run_rumble(&thread_shared, &path, xbox_ble, upload);
            })?;
        Ok(Rumbler { shared })
    }

    /// Asks for these levels without waiting for the pad.
    fn post(&self, levels: (u16, u16)) {
        let mut wanted = self.shared.wanted.lock().unwrap_or_else(|e| e.into_inner());
        if wanted.held == Some(levels) {
            // The motors hold them already: nothing to send, and older levels still waiting are
            // dropped for them.
            wanted.levels = None;
            return;
        }
        wanted.levels = Some(levels);
        self.shared.ready.notify_all();
    }

    /// Keeps uploads from starting while held, so an ioctl on the pad does not wait for one; `None`
    /// while an upload is under way.
    fn quiet(&self) -> Option<std::sync::MutexGuard<'_, Wanted>> {
        let wanted = self.shared.wanted.lock().unwrap_or_else(|e| e.into_inner());
        (!wanted.uploading).then_some(wanted)
    }

    fn dead(&self) -> bool {
        self.shared.dead.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for Rumbler {
    fn drop(&mut self) {
        let mut wanted = self.shared.wanted.lock().unwrap_or_else(|e| e.into_inner());
        wanted.closed = true;
        self.shared.ready.notify_all();
    }
}

/// Bluetooth can lose a stop after evdev accepted the write. Repeat only stops, on
/// the same effect, and cancel the repeats as soon as another level is taken.
#[derive(Default)]
struct BluetoothPace {
    next_change: Option<std::time::Instant>,
    stop: Option<(std::time::Instant, u8)>,
}

impl BluetoothPace {
    fn sent(&mut self, levels: (u16, u16), now: std::time::Instant) {
        if levels == (0, 0) {
            self.next_change = None;
            let left = self.stop.map_or(4, |(_, left)| left - 1);
            self.stop = (left != 0).then_some((now + std::time::Duration::from_millis(250), left));
        } else {
            self.next_change = Some(now + std::time::Duration::from_millis(50));
            self.stop = None;
        }
    }

    fn deadline(&self, requested: Option<(u16, u16)>) -> Option<std::time::Instant> {
        match requested {
            Some((0, 0)) => None,
            Some(_) => self.next_change,
            None => self.stop.map(|(at, _)| at),
        }
    }
}

/// The rumble thread: sends the newest levels asked, one upload at a time, until the pad is let go,
/// is gone, or shows it has no force feedback.
fn run_rumble(
    shared: &RumbleShared,
    path: &Path,
    xbox_ble: bool,
    mut upload: impl FnMut(&RumbleShared, (u16, u16)) -> io::Result<(u16, u16)>,
) {
    let mut pace = BluetoothPace::default();
    let mut retry: Option<(u16, u16)> = None;
    // After a timed-out upload: until then only a stop is sent, which takes no upload.
    let mut pause: Option<std::time::Instant> = None;
    let mut answered = false;
    let mut last_error: Option<i32> = None;
    loop {
        let levels = {
            let mut wanted = shared.wanted.lock().unwrap_or_else(|e| e.into_inner());
            let levels = loop {
                if wanted.closed {
                    return;
                }
                let now = std::time::Instant::now();
                pause = pause.filter(|&until| now < until);
                let Some(until) = pause else {
                    if let Some(at) = pace.deadline(wanted.levels.or(retry)) {
                        if now < at {
                            wanted = shared
                                .ready
                                .wait_timeout(wanted, at - now)
                                .unwrap_or_else(|e| e.into_inner())
                                .0;
                            continue;
                        }
                        if wanted.levels.is_none() && retry.is_none() {
                            break (0, 0);
                        }
                    }
                    // Newer levels asked replace the ones a timed-out upload left to try again.
                    if let Some(levels) = wanted.levels.take() {
                        retry = None;
                        break levels;
                    }
                    if let Some(levels) = retry.take() {
                        break levels;
                    }
                    wanted = shared.ready.wait(wanted).unwrap_or_else(|e| e.into_inner());
                    continue;
                };
                // The effect the timed-out upload meant to replace is still playing: a stop asked
                // during the pause reaches it at once.
                if wanted.levels == Some((0, 0)) {
                    wanted.levels = None;
                    retry = None;
                    break (0, 0);
                }
                // Woken early by a stop asked or the pad let go.
                wanted = shared
                    .ready
                    .wait_timeout(wanted, until - now)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            };
            wanted.uploading = true;
            wanted.held = None;
            levels
        };
        // A failed write must not leave an expired timer spinning or restart an old effect.
        if levels != (0, 0) {
            pace.stop = None;
        }
        let result = upload(shared, levels);
        if xbox_ble {
            // A rejected stop leaves the old effect playing. Count the attempt against
            // the same bounded retry budget, without marking the motors as stopped.
            if levels == (0, 0) {
                pace.sent(levels, std::time::Instant::now());
            } else if let Ok(sent) = result {
                pace.sent(sent, std::time::Instant::now());
            }
        }
        {
            let mut wanted = shared.wanted.lock().unwrap_or_else(|e| e.into_inner());
            wanted.uploading = false;
            // Only levels the pad took count as held: a failed upload is sent again when asked again.
            if let Ok(levels) = result {
                wanted.held = Some(levels);
                if wanted.levels == Some(levels) {
                    wanted.levels = None;
                }
            }
            shared.ready.notify_all();
        }
        let Err(error) = result else {
            answered = true;
            last_error = None;
            continue;
        };
        let code = error.raw_os_error();
        if code != last_error {
            tracing::warn!(path = %path.display(), %error, "evdev pad refused rumble");
            last_error = code;
        }
        match code {
            // The pad has no usable force feedback, or is gone: never asked again (the thread's end
            // marks the pad dead).
            Some(libc::EINVAL | libc::ENOSYS | libc::ENODEV) => return,
            // A Bluetooth stop is a write, not an upload. Its retries are already scheduled.
            Some(libc::ETIMEDOUT) if xbox_ble && levels == (0, 0) => {}
            // A uinput pad whose maker never answers force feedback (a remapper's virtual pad) times
            // out every upload after the kernel's 30 s, holding the pad's evdev lock throughout: a
            // pad that never took an upload is not asked again.
            Some(libc::ETIMEDOUT) if !answered => return,
            // One that did is asked again with the newest levels after a pause, which the pad let
            // go ends early.
            Some(libc::ETIMEDOUT) => {
                retry = Some(levels);
                pause = Some(std::time::Instant::now() + RUMBLE_RETRY);
            }
            _ => {}
        }
    }
}

/// 8BitDo's D-Input rumble packet (Output Report ID 0x05), matching SDL's `SDL_hidapi_8bitdo.c`.
fn ultimate2_rumble_report(strong: u16, weak: u16) -> [u8; 5] {
    [0x05, (strong >> 8) as u8, (weak >> 8) as u8, 0, 0]
}

/// Open hidraw rumble descriptors with motors currently running.
/// Cleared before closing the file in `HidRumble::drop`, and stopped from `sys::flush_before_exit()`
/// because the live `Controllers` sits in a leaked static `Hub` and `end_title` exits via
/// `exit_now()` without running destructors.
static ACTIVE_HID_RUMBLE: Mutex<Vec<RawFd>> = Mutex::new(Vec::new());

fn track_hid_rumble(fd: RawFd, active: bool) {
    let mut fds = ACTIVE_HID_RUMBLE.lock().unwrap_or_else(|e| e.into_inner());
    if active {
        if !fds.contains(&fd) {
            fds.push(fd);
        }
        drop(fds);
        crate::sys::ensure_exit_flush();
    } else {
        fds.retain(|&open| open != fd);
    }
}

fn take_tracked_hid_rumble(fd: RawFd) -> bool {
    let mut fds = ACTIVE_HID_RUMBLE.lock().unwrap_or_else(|e| e.into_inner());
    let before = fds.len();
    fds.retain(|&open| open != fd);
    fds.len() != before
}

/// Sends a zero rumble report to every hidraw-rumble pad whose motors are still running.
pub(crate) fn stop_active_hid_rumble() {
    let mut fds = ACTIVE_HID_RUMBLE.lock().unwrap_or_else(|e| e.into_inner());
    let stop = ultimate2_rumble_report(0, 0);
    for fd in fds.drain(..) {
        // SAFETY: `fd` belongs to a live `HidRumble` whose `Drop` cannot close it while
        // `ACTIVE_HID_RUMBLE` is locked; `stop` is a valid 5-byte buffer.
        unsafe {
            libc::write(fd, stop.as_ptr().cast(), stop.len());
        }
    }
}

struct HidRumble {
    file: File,
    last: Option<[u8; 5]>,
}

impl HidRumble {
    fn upload(&mut self, strong: u16, weak: u16) -> io::Result<()> {
        let report = ultimate2_rumble_report(strong, weak);
        if self.last == Some(report) {
            return Ok(());
        }
        let stop = report == ultimate2_rumble_report(0, 0);
        let fd = self.file.as_raw_fd();
        self.last = None;
        match self.file.write(&report) {
            Ok(n) if n == report.len() => {
                self.last = Some(report);
                track_hid_rumble(fd, !stop);
                Ok(())
            }
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "short write on hidraw rumble report",
            )),
            Err(error) => Err(error),
        }
    }
}

impl Drop for HidRumble {
    fn drop(&mut self) {
        if take_tracked_hid_rumble(self.file.as_raw_fd()) {
            let _ = self.file.write(&ultimate2_rumble_report(0, 0));
        }
    }
}

fn is_inhibited(attribute: &File) -> bool {
    use std::os::unix::fs::FileExt;
    let mut value = [0u8; 1];
    attribute.read_exact_at(&mut value, 0).is_ok() && value == *b"1"
}

fn open_raw_touchpad(found: &Found) -> Option<File> {
    found
        .hidraw
        .as_ref()
        .filter(|_| found.kind.has_sony_outputs())
        .and_then(|node| {
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(node)
                .ok()
        })
}

fn open_hid_rumble(found: &Found) -> Option<File> {
    found
        .hidraw
        .as_ref()
        .filter(|_| found.kind.has_hid_rumble() && !found.rumble)
        .and_then(|node| {
            OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(node)
                .ok()
        })
}

/// Sends `strong`/`weak` to the pad's one rumble effect and plays it. Levels above rest are
/// uploaded (the effect is made on the first upload, changed after). Rest stops the effect by its
/// id, which takes no upload; before the first upload there is nothing to stop.
fn upload_rumble(
    event: &File,
    effect_id: &mut Option<i16>,
    shared: &RumbleShared,
    (strong, weak): (u16, u16),
) -> io::Result<(u16, u16)> {
    if (strong, weak) == (0, 0) {
        return match *effect_id {
            Some(id) => play_effect(event, id, false).map(|()| (0, 0)),
            None => Ok((0, 0)),
        };
    }
    let mut effect = FfEffect {
        kind: FF_RUMBLE,
        id: effect_id.unwrap_or(-1),
        // Until changed: a length-0 effect never stops on its own.
        replay_length: 0,
        strong_magnitude: strong,
        weak_magnitude: weak,
        ..Default::default()
    };
    // SAFETY: `effect` is a `struct ff_effect`; the kernel writes the id back into it.
    if unsafe { libc::ioctl(event.as_raw_fd(), EVIOCSFF, &raw mut effect) } < 0 {
        return Err(io::Error::last_os_error());
    }
    *effect_id = Some(effect.id);
    finish_upload(event, effect.id, shared, (strong, weak))
}

fn finish_upload(event: &File, id: i16, shared: &RumbleShared, levels: (u16, u16)) -> io::Result<(u16, u16)> {
    // A stop can arrive while EVIOCSFF waits for the driver. Do not restart the effect in
    // that case. Release the queue lock before writing and report what was actually sent.
    let stop = {
        let wanted = shared.wanted.lock().unwrap_or_else(|e| e.into_inner());
        wanted.closed || wanted.levels == Some((0, 0))
    };
    // Played after each upload otherwise: the kernel copies a new effect in only after the driver's
    // upload returns, so a playing effect could keep its old levels.
    play_effect(event, id, !stop)?;
    Ok(if stop { (0, 0) } else { levels })
}

/// Starts or stops the effect `id` with an `EV_FF` event.
fn play_effect(mut event: &File, id: i16, start: bool) -> io::Result<()> {
    let mut play = [0u8; 24];
    play[16..18].copy_from_slice(&EV_FF.to_ne_bytes());
    play[18..20].copy_from_slice(&(id as u16).to_ne_bytes());
    play[20..24].copy_from_slice(&i32::from(start).to_ne_bytes());
    event.write_all(&play)
}

fn output_report(kind: Kind, bus: u16, seq: u8, out: &Output) -> io::Result<Vec<u8>> {
    Ok(match (kind, bus) {
        (Kind::DualSense | Kind::DualSenseEdge, BUS_USB) => report::usb_report(out).to_vec(),
        (Kind::DualSense | Kind::DualSenseEdge, BUS_BLUETOOTH) => report::bluetooth_report(out, seq).to_vec(),
        (Kind::DualShock4, BUS_USB) => report::dualshock4_usb_report(out).to_vec(),
        (Kind::DualShock4, BUS_BLUETOOTH) => report::dualshock4_bluetooth_report(out).to_vec(),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "no output report for this pad's kind and bus",
            ));
        }
    })
}

static HELD_TRIGGERS: Mutex<Vec<(RawFd, Kind, u16, u8)>> = Mutex::new(Vec::new());

fn hold_triggers(fd: RawFd, effect: Option<(Kind, u16, u8)>) {
    let mut held = HELD_TRIGGERS.lock().unwrap_or_else(|e| e.into_inner());
    held.retain(|&(open, ..)| open != fd);
    if let Some((kind, bus, seq)) = effect {
        held.push((fd, kind, bus, seq));
        drop(held);
        crate::sys::ensure_exit_flush();
    }
}

pub(crate) fn free_held_triggers() {
    let mut held = HELD_TRIGGERS.lock().unwrap_or_else(|e| e.into_inner());
    let free = Output { triggers: [Some(Trigger::Off); 2], ..Output::default() };
    for (fd, kind, bus, seq) in held.drain(..) {
        if let Ok(report) = output_report(kind, bus, seq, &free) {
            // SAFETY: `Pad::drop` takes `fd` out of the locked list before its file closes, so it is open here.
            unsafe { libc::write(fd, report.as_ptr().cast(), report.len()) };
        }
    }
}

impl Drop for Pad {
    fn drop(&mut self) {
        if let Some(hid) = &self.hid {
            hold_triggers(hid.as_raw_fd(), None);
        }
    }
}

const EV_SYN: u16 = 0x00;
const EV_KEY: u16 = 0x01;
const EV_ABS: u16 = 0x03;
const SYN_REPORT: u16 = 0;
const SYN_DROPPED: u16 = 3;
const ABS_COUNT: usize = ABS_BYTES * 8;
/// `struct input_event` on a 64-bit kernel: a `timeval`, then type, code and value.
const EVENT_BYTES: usize = 24;

/// A pad's buttons and axes as last read: by ioctl, or from its event stream while an upload holds
/// the pad's evdev lock (reading events does not take it).
#[derive(Debug, Clone)]
struct Input {
    keys: [u8; KEY_BYTES],
    /// Each axis the pad has, with its range.
    abs: [Option<AbsInfo>; ABS_COUNT],
    /// Events since the last `SYN_REPORT`, applied together at the next.
    packet: Vec<(u16, u16, i32)>,
    /// Events were lost (`SYN_DROPPED`): the stream is not followed again until the next ioctl read.
    dropped: bool,
}

impl Default for Input {
    fn default() -> Input {
        Input {
            keys: [0; KEY_BYTES],
            abs: [None; ABS_COUNT],
            packet: Vec::new(),
            dropped: false,
        }
    }
}

impl Input {
    fn same_state(&self, other: &Input) -> bool {
        self.keys == other.keys
            && self.abs.iter().zip(&other.abs).all(|(a, b)| a.map(|info| info.value) == b.map(|info| info.value))
    }

    fn event(&mut self, kind: u16, code: u16, value: i32) {
        match (kind, code) {
            (EV_SYN, SYN_REPORT) => {
                let mut packet = std::mem::take(&mut self.packet);
                if !self.dropped {
                    for &(kind, code, value) in &packet {
                        self.apply(kind, code, value);
                    }
                }
                packet.clear();
                self.packet = packet;
            }
            (EV_SYN, SYN_DROPPED) => {
                self.dropped = true;
                self.packet.clear();
            }
            (EV_KEY | EV_ABS, _) if !self.dropped => self.packet.push((kind, code, value)),
            _ => {}
        }
    }

    fn apply(&mut self, kind: u16, code: u16, value: i32) {
        let code = usize::from(code);
        match kind {
            EV_KEY => {
                if let Some(byte) = self.keys.get_mut(code / 8) {
                    let bit = 1 << (code % 8);
                    // 1 is a press and 2 a repeat of one; 0 a release.
                    if value != 0 { *byte |= bit } else { *byte &= !bit }
                }
            }
            EV_ABS => {
                if let Some(Some(info)) = self.abs.get_mut(code) {
                    info.value = value;
                }
            }
            _ => {}
        }
    }

    /// Reads the pad's whole state by ioctl, the authority the event stream is followed from.
    fn read(&mut self, event: &File) -> io::Result<()> {
        let fd = event.as_raw_fd();
        // SAFETY: `keys` has room for `KEY_BYTES`, matching `EVIOCGKEY`.
        if unsafe { libc::ioctl(fd, EVIOCGKEY, self.keys.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut axes = [0u8; ABS_BYTES];
        // SAFETY: `axes` has room for `ABS_BYTES`, the length `eviocgbit` tells the kernel.
        if unsafe { libc::ioctl(fd, eviocgbit(EV_ABS, ABS_BYTES), axes.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        for (code, slot) in self.abs.iter_mut().enumerate() {
            *slot = None;
            if axes[code / 8] & (1 << (code % 8)) == 0 {
                continue;
            }
            let mut info = AbsInfo::default();
            // SAFETY: `info` is `struct input_absinfo`, matching `eviocgabs(code)`.
            if unsafe { libc::ioctl(fd, eviocgabs(code as u16), &raw mut info) } < 0 {
                return Err(io::Error::last_os_error());
            }
            *slot = Some(info);
        }
        self.dropped = false;
        self.packet.clear();
        Ok(())
    }
}

/// Reads every event waiting on a pad's non-blocking event node, handing each to `each`.
fn drain_events(event: &File, mut each: impl FnMut(u16, u16, i32)) -> io::Result<()> {
    let mut buffer = [0u8; EVENT_BYTES * 64];
    loop {
        match (&*event).read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                for e in buffer[..n].as_chunks::<EVENT_BYTES>().0 {
                    let kind = u16::from_ne_bytes([e[16], e[17]]);
                    let code = u16::from_ne_bytes([e[18], e[19]]);
                    let value = i32::from_ne_bytes([e[20], e[21], e[22], e[23]]);
                    each(kind, code, value);
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// EVIOCGKEY gives the final level. Keep a press from the queued events too,
/// unless the stream lost events and only the snapshot can be trusted.
fn touchpad_tap(event: &File) -> io::Result<bool> {
    let mut pressed = false;
    let mut dropped = false;
    drain_events(event, |kind, code, value| match (kind, code, value) {
        (EV_KEY, BTN_LEFT, 1) => pressed = true,
        (EV_SYN, SYN_DROPPED, _) => dropped = true,
        _ => {}
    })?;
    Ok(pressed && !dropped)
}

#[derive(Debug)]
pub struct Pad {
    pub found: Found,
    event: File,
    hid: Option<File>,
    hid_rumble: Option<File>,
    touchpad: Option<File>,
    touchpad_inhibited: Option<File>,
    /// The pad's hidraw node, read for the touchpad click when the touchpad's own node cannot be opened.
    raw_touchpad: Option<File>,
    raw_clicked: Cell<Option<bool>>,
    sent: Option<Output>,
    seq: u8,
    /// The levels the motors are known to hold before the first rumble (`None`: unknown).
    motors: Option<(u16, u16)>,
    /// Started on the first rumble asked.
    rumbler: Option<Rumbler>,
    /// The buttons and axes `refresh` last read.
    input: Input,
    unannounced: Option<u8>,
    grabbable: bool,
}

const TAKEN_AFTER: u8 = 2;

impl Pad {
    pub fn open(found: Found) -> io::Result<Pad> {
        let event = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&found.event)?;
        let hid = found
            .hidraw
            .as_ref()
            .filter(|_| found.kind.has_sony_outputs())
            .and_then(|node| OpenOptions::new().write(true).open(node).ok());
        let hid_rumble = open_hid_rumble(&found);
        let grabbable = is_device(&event);
        Ok(Pad {
            found,
            event,
            hid,
            hid_rumble,
            touchpad: None,
            touchpad_inhibited: None,
            raw_touchpad: None,
            raw_clicked: Cell::new(None),
            sent: None,
            seq: 0,
            motors: None,
            rumbler: None,
            input: Input::default(),
            unannounced: None,
            grabbable,
        })
    }

    pub fn open_input(mut found: Found) -> io::Result<Pad> {
        let open = |write| {
            OpenOptions::new()
                .read(true)
                .write(write)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(&found.event)
        };
        let event = match open(true) {
            Ok(f) => f,
            Err(_) => {
                found.rumble = false;
                open(false)?
            }
        };
        let touchpad = found.touchpad.as_ref().and_then(|node| {
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(node)
                .ok()
        });
        let touchpad_inhibited = found
            .touchpad
            .as_ref()
            .filter(|_| touchpad.is_some())
            .and_then(|node| File::open(Path::new("/sys/class/input").join(node.file_name()?).join("device/inhibited")).ok());
        // Without read access to the touchpad's node, the hidraw node (the one the pad's outputs go to,
        // which udev rules for these pads commonly open to the user) carries the click in its reports.
        let raw_touchpad = if touchpad.is_none() { open_raw_touchpad(&found) } else { None };
        let hid_rumble = open_hid_rumble(&found);
        let grabbable = is_device(&event);
        Ok(Pad {
            found,
            event,
            hid: None,
            hid_rumble,
            touchpad,
            touchpad_inhibited,
            raw_touchpad,
            raw_clicked: Cell::new(None),
            sent: None,
            seq: 0,
            motors: Some((0, 0)),
            rumbler: None,
            input: Input::default(),
            unannounced: None,
            grabbable,
        })
    }

    pub fn can_rumble(&self) -> bool {
        (self.found.rumble || self.hid_rumble.is_some() || self.rumbler.is_some())
            && !self.rumbler.as_ref().is_some_and(Rumbler::dead)
    }

    pub fn event_bits(&self) -> io::Result<[u8; EV_BYTES]> {
        self.bits(0)
    }

    pub fn key_bits(&self) -> io::Result<[u8; KEY_BYTES]> {
        self.bits(0x01)
    }

    pub fn abs_bits(&self) -> io::Result<[u8; ABS_BYTES]> {
        self.bits(0x03)
    }

    fn bits<const N: usize>(&self, ev: u16) -> io::Result<[u8; N]> {
        let mut bits = [0u8; N];
        // SAFETY: `bits` has room for `N` bytes, the length `eviocgbit(ev, N)` tells the kernel.
        if unsafe { libc::ioctl(self.event.as_raw_fd(), eviocgbit(ev, N), bits.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(bits)
    }

    /// Whether the touchpad's click can be read, from its own node or from the pad's hidraw reports, so it
    /// can stand for View beside Create.
    pub fn has_touchpad(&self) -> bool {
        self.touchpad.is_some() || self.raw_touchpad.is_some()
    }

    /// A held click or a tap in the queued reports. A missing or failed read is not a release.
    pub fn touchpad_state(&mut self) -> Option<bool> {
        let inhibited = self.touchpad_inhibited.as_ref().is_some_and(is_inhibited);
        if self.touchpad.is_some() && inhibited != self.raw_touchpad.is_some() {
            self.raw_touchpad = if inhibited { open_raw_touchpad(&self.found) } else { None };
            self.raw_clicked.set(None);
        }
        let Some(touchpad) = self.touchpad.as_ref().filter(|_| !inhibited) else {
            return self.raw_touchpad_state();
        };
        let pressed = touchpad_tap(touchpad).ok()?;
        let mut keys = [0u8; KEY_BYTES];
        // SAFETY: `keys` has room for `KEY_BYTES`, matching `EVIOCGKEY`.
        if unsafe { libc::ioctl(touchpad.as_raw_fd(), EVIOCGKEY, keys.as_mut_ptr()) } < 0 {
            return None;
        }
        Some(pressed || keys.get(usize::from(BTN_LEFT / 8)).is_some_and(|b| b & (1 << (BTN_LEFT % 8)) != 0))
    }

    /// Keep Create available until a recognised report arrives. A quiet node keeps
    /// the last sample, but a failed read invalidates it until the next report.
    fn raw_touchpad_state(&self) -> Option<bool> {
        let mut raw = self.raw_touchpad.as_ref()?;
        let mut pressed = false;
        let mut report = [0u8; 128];
        loop {
            match raw.read(&mut report) {
                Ok(0) => break,
                Ok(n) => {
                    if let Some(clicked) = touchpad_click(self.found.kind, &report[..n]) {
                        let previous = self.raw_clicked.replace(Some(clicked));
                        pressed |= clicked && previous != Some(true);
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    // A whole tap can fit in this batch. Keep the final level for the next poll.
                    return self.raw_clicked.get().map(|held| held || pressed);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        self.raw_clicked.set(None);
        None
    }

    /// Reads the pad's buttons and axes (a pad from `open_input`) without waiting for its rumble: by
    /// ioctl, or, while a rumble upload holds the pad's evdev lock that every ioctl waits for, from
    /// the events since the last read.
    pub fn refresh(&mut self) -> io::Result<()> {
        // Held through the ioctls, so no upload starts under them.
        let quiet = self.rumbler.as_ref().map(Rumbler::quiet);
        if let Some(None) = quiet {
            let input = &mut self.input;
            return drain_events(&self.event, |kind, code, value| input.event(kind, code, value));
        }
        // The ioctls first: a virtual pad's bridge can answer them from the events waiting here, which it never
        // sees once they are read. Those events, replayed in order, end at the pad's newest state.
        let before = self.input.clone();
        self.input.read(&self.event)?;
        let mut announced = before.dropped;
        let input = &mut self.input;
        drain_events(&self.event, |kind, code, value| {
            announced = true;
            input.event(kind, code, value);
        })?;
        // Events were lost, so the rest were not followed.
        if input.dropped {
            input.read(&self.event)?;
        }
        let silent = self.grabbable && !announced && (self.taken() || !self.input.same_state(&before));
        self.unannounced = match self.unannounced {
            Some(reads) if silent => {
                self.input = before;
                Some(reads.saturating_add(1))
            }
            _ => Some(0),
        };
        Ok(())
    }

    pub fn taken(&self) -> bool {
        self.unannounced >= Some(TAKEN_AFTER)
    }

    /// The pad's buttons as `refresh` last read them (`EVIOCGKEY`'s bitmap).
    pub fn keys(&self) -> &[u8; KEY_BYTES] {
        &self.input.keys
    }

    /// An axis as `refresh` last read it; `None` for one the pad lacks.
    pub fn abs(&self, code: u16) -> Option<AbsInfo> {
        self.input.abs.get(usize::from(code)).copied().flatten()
    }

    pub fn has_outputs(&self) -> bool {
        self.hid.is_some()
    }

    pub fn set_outputs(&mut self, out: &Output) -> io::Result<bool> {
        if self.sent.as_ref() == Some(out) {
            return Ok(false);
        }
        let Some(hid) = self.hid.as_mut() else {
            return Ok(false);
        };
        let bytes = output_report(self.found.kind, self.found.bus, self.seq, out)?;
        self.seq = (self.seq + 1) & 0x0f;
        hid.write_all(&bytes)?;
        self.sent = Some(*out);
        let held = out.triggers.iter().flatten().any(|effect| *effect != Trigger::Off);
        hold_triggers(hid.as_raw_fd(), held.then_some((self.found.kind, self.found.bus, self.seq)));
        Ok(true)
    }

    /// Asks the pad for these motor levels and returns at once: the upload runs on the pad's rumble
    /// thread, which also logs what the pad refuses.
    pub fn rumble(&mut self, strong: u16, weak: u16) -> io::Result<()> {
        if !self.can_rumble() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the pad offers no force feedback",
            ));
        }
        if self.rumbler.is_none() {
            // Nothing is playing before the first upload, so rest needs no stop.
            if (strong, weak) == (0, 0) {
                self.motors = Some((0, 0));
            }
            // The levels the motors already hold need no thread (a pad that is only ever asked to
            // stay at rest).
            if self.motors == Some((strong, weak)) {
                return Ok(());
            }
            if !self.found.rumble && self.hid_rumble.is_some() {
                let last = self.motors.map(|(s, w)| ultimate2_rumble_report(s, w));
                if last == Some(ultimate2_rumble_report(strong, weak)) {
                    return Ok(());
                }
                let file = self.hid_rumble.take().unwrap();
                let mut hid_rumble = HidRumble { file, last };
                let path = self
                    .found
                    .hidraw
                    .clone()
                    .unwrap_or_else(|| self.found.event.clone());
                self.rumbler = Some(Rumbler::spawn(
                    path,
                    false,
                    self.motors,
                    move |_, levels| hid_rumble.upload(levels.0, levels.1).map(|()| levels),
                )?);
            } else {
                let event = self.event.try_clone()?;
                let mut effect_id = None;
                self.rumbler = Some(Rumbler::spawn(
                    self.found.event.clone(),
                    (self.found.bus, self.found.vendor, self.found.product)
                        == (BUS_BLUETOOTH, 0x045e, 0x0b13),
                    self.motors,
                    move |shared, levels| upload_rumble(&event, &mut effect_id, shared, levels),
                )?);
            }
        }
        if let Some(rumbler) = &self.rumbler {
            rumbler.post((strong, weak));
        }
        Ok(())
    }
}
