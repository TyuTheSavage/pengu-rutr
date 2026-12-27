use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use pengvin_probe::Mutex;

use super::context::VkContext;
use super::ffi::*;

mod tell;
mod write;

use tell::{Look, Warp};
use write::{At, BYTES, LANES, PER_SM, SLOT, SMS, Slots, Table};

pengvin_core::switch!(
    TRAIL = "dev.gpu.trail", Never, Launch,
    "When the card stops, the log names the shaders still running and where each one is.",
    tool
);

pengvin_core::switch!(
    MEMORY = "dev.gpu.trail_memory", Never, Launch,
    "Records the last physical buffer access per lane on the GPU trail.",
    tool
);

pub const GLOBAL: usize = 48;
static SUSPECTS: OnceLock<Vec<u32>> = OnceLock::new();

pub fn watch(mut ids: Vec<u32>) {
    ids.retain(|id| *id != 0);
    ids.sort_unstable();
    ids.dedup();
    let _ = SUSPECTS.set(ids);
}

pub fn layout(out: &mut Vec<u8>) {
    out.extend_from_slice(b"trail-v4");
    out.push(u8::from(MEMORY.on()));
    if MEMORY.on() && let Some(ids) = SUSPECTS.get() {
        for id in ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
    }
}

fn minimum(program: u32) -> Option<u32> {
    if !MEMORY.on() {
        return None;
    }
    Some(match SUSPECTS.get() {
        None => 1,
        Some(ids) if ids.binary_search(&program).is_ok() => 1,
        Some(ids) if ids.is_empty() => 8,
        Some(_) => 16,
    })
}

const LOOK: Duration = Duration::from_millis(500);
const STOOD: u32 = 3;
const STILL: u32 = 6;
const TOLD_AT: [u32; 3] = [0, 10, 40];

#[derive(Clone, Copy, Debug)]
pub(super) struct Card {
    pub sms: u32,
    pub warps: u32,
}

struct Kept {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
}

struct Live {
    device: VkDevice,
    address: u64,
    slots: Slots,
    sms: usize,
    per_sm: usize,
    eyes: Mutex<Option<Eyes>>,
}

struct Eyes {
    table: *const u8,
    kept: Kept,
    before: Vec<Warp>,
    at: Instant,
    stood: HashMap<(u16, u16), u32>,
    frame: u64,
    still: u32,
    due: Option<u32>,
}

unsafe impl Send for Eyes {}

static LIVE: OnceLock<Live> = OnceLock::new();
static NAMES: Mutex<Option<HashMap<u32, String>>> = Mutex::new(None);
static ON_TOLD: OnceLock<fn(&str)> = OnceLock::new();

pub fn on_told(tell: fn(&str)) {
    let _ = ON_TOLD.set(tell);
}

pub fn queue_report(text: &str) {
    if let Some(tell) = ON_TOLD.get() {
        tell(text);
    } else {
        tracing::warn!("{text}");
    }
}

pub fn asked() -> bool {
    TRAIL.on()
}

pub fn global() -> u64 {
    LIVE.get().map_or(0, |live| live.address)
}

pub fn name(words: &[u32], label: &str) {
    if asked() {
        let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
        names.get_or_insert_default().insert(write::id_of(words), label.to_owned());
    }
}

pub fn of_title(device: VkDevice, words: &[u32], program: u32) -> Option<Vec<u32>> {
    let live = LIVE.get().filter(|live| live.device == device)?;
    written(words, program, Table::Globals { offset: GLOBAL as u32 }, live.slots)
}

pub fn of_ours(device: VkDevice, words: &[u32]) -> Option<Vec<u32>> {
    let live = LIVE.get().filter(|live| live.device == device)?;
    written(words, write::id_of(words), Table::At(live.address), live.slots)
}

fn written(words: &[u32], program: u32, table: Table, slots: Slots) -> Option<Vec<u32>> {
    write::instrument(words, program, table, slots, minimum(program))
        .inspect_err(|why| tracing::warn!(program = format_args!("{program:08x}"), why, "gpu trail: a shader is not followed"))
        .ok()
}

pub(super) fn start(ctx: &VkContext, card: Option<Card>) {
    if !asked() {
        return;
    }
    if !ctx.extensions.shader_clock {
        tracing::warn!("gpu trail: this driver gives shaders no clock, off");
        return;
    }
    let (slots, card) = match card {
        Some(card) => (Slots::Warps, card),
        None if ctx.device_name.contains("llvmpipe") => (Slots::Groups, Card { sms: SMS as u32, warps: PER_SM as u32 }),
        None => {
            tracing::warn!("gpu trail: this driver does not say which warp a shader runs in, off");
            return;
        }
    };
    const SEEN: VkFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let kinds = [SEEN | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, SEEN | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, SEEN];
    let made = kinds.iter().find_map(|&kind| {
        let buffer = ctx.create_shared_buffer(BYTES as u64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kind, true).ok()?;
        (!buffer.mapped.is_null() && buffer.device_address.is_multiple_of(SLOT as u64)).then_some((buffer, kind))
    });
    let Some((buffer, kind)) = made else {
        tracing::error!("gpu trail: no memory both the card and the CPU see, off");
        return;
    };
    let buffer = std::mem::ManuallyDrop::new(buffer);
    unsafe { std::ptr::write_bytes(buffer.mapped, 0, BYTES) };
    let live = Live {
        device: ctx.device,
        address: buffer.device_address,
        slots,
        sms: (card.sms as usize).clamp(1, SMS),
        per_sm: (card.warps as usize).clamp(1, PER_SM),
        eyes: Mutex::new(Some(Eyes {
            table: buffer.mapped,
            kept: Kept { buffer: buffer.buffer, memory: buffer.memory },
            before: Vec::new(),
            at: Instant::now(),
            stood: HashMap::new(),
            frame: 0,
            still: 0,
            due: None,
        })),
    };
    if LIVE.set(live).is_err() {
        drop(std::mem::ManuallyDrop::into_inner(buffer));
        return;
    }
    tracing::warn!(
        sms = card.sms,
        warps = card.warps,
        on_card = kind & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0,
        "gpu trail: on (dev.gpu.trail), every shader writes down where it is"
    );
    let watch = || {
        while LIVE.get().is_some_and(Live::look) {
            std::thread::park_timeout(LOOK);
        }
    };
    if let Err(why) = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "gpu-trail", 0, watch) {
        tracing::error!(%why, "gpu trail: no thread to look at it, told only when the device is lost");
    }
}

pub(super) fn end(ctx: &VkContext) {
    let Some(live) = LIVE.get().filter(|live| live.device == ctx.device) else { return };
    if let Some(eyes) = live.eyes.lock().unwrap_or_else(|e| e.into_inner()).take() {
        super::memory::forget_held(live.address);
        unsafe {
            (ctx.dev.unmap_memory)(ctx.device, eyes.kept.memory);
            (ctx.dev.destroy_buffer)(ctx.device, eyes.kept.buffer, std::ptr::null());
            (ctx.dev.free_memory)(ctx.device, eyes.kept.memory, std::ptr::null());
        }
    }
}

pub fn stands(seconds: u32, call: [u32; 4]) {
    if matches!(seconds, 1 | 3 | 10)
        && let Some(live) = LIVE.get()
        && let Some(eyes) = live.eyes.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        live.tell(eyes, &format!("a call has stood for {seconds} s"), call);
    }
}

pub fn lost(call: [u32; 4]) {
    if let Some(live) = LIVE.get()
        && let Some(eyes) = live.eyes.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        live.tell(eyes, "device lost", call);
    }
}

pub fn matching(faults: &[u64]) -> Vec<String> {
    let windows: Vec<_> = faults.iter().map(|&at| (at, 1)).collect();
    matching_windows(&windows)
}

pub(super) fn matching_windows(faults: &[(u64, u64)]) -> Vec<String> {
    if !MEMORY.on() || faults.is_empty() {
        return Vec::new();
    }
    let Some(live) = LIVE.get() else { return Vec::new() };
    let guard = live.eyes.lock().unwrap_or_else(|e| e.into_inner());
    let Some(eyes) = guard.as_ref() else { return Vec::new() };
    let (all, readable) = eyes.all();
    let warps = if readable { all.as_slice() } else { eyes.before.as_slice() };
    tell::accesses(warps, [0; 4], faults)
}

impl Live {
    fn look(&self) -> bool {
        let mut eyes = self.eyes.lock().unwrap_or_else(|e| e.into_inner());
        let Some(eyes) = eyes.as_mut() else { return false };
        let now = eyes.running(self.sms, self.per_sm);
        let mut stood = HashMap::new();
        for warp in &now {
            if eyes.before.iter().any(|before| before.is(warp)) {
                let key = (warp.sm, warp.slot);
                stood.insert(key, eyes.stood.get(&key).map_or(1, |stood| stood + 1));
            }
        }
        let longest = stood.values().copied().max().unwrap_or(0);
        let frame = crate::frame::current();
        eyes.still = if frame == eyes.frame && !now.is_empty() { eyes.still + 1 } else { 0 };
        (eyes.stood, eyes.frame) = (stood, frame);
        eyes.due = (longest >= STOOD || eyes.still >= STILL).then(|| eyes.due.map_or(0, |due| due + 1));
        if eyes.due.is_some_and(|due| TOLD_AT.contains(&due)) {
            let when = if longest >= STOOD {
                format!("a warp has stood for {:.1} s", longest as f32 * LOOK.as_secs_f32())
            } else {
                format!("no new frame for {:.1} s", eyes.still as f32 * LOOK.as_secs_f32())
            };
            self.tell(eyes, &when, [0; 4]);
        }
        (eyes.before, eyes.at) = (now, Instant::now());
        true
    }

    fn tell(&self, eyes: &Eyes, when: &str, call: [u32; 4]) {
        let (all, readable) = eyes.all();
        let kept = NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
        let name = |id: u32| kept.get(&id).cloned();
        let ago = eyes.at.elapsed().as_secs_f32();
        let when = if readable { when.to_owned() } else { format!("{when}, card memory gone, as it was {ago:.1} s before") };
        let look = Look {
            when: &when,
            warps: if readable { &all } else { &eyes.before },
            call,
            before: (readable && !eyes.before.is_empty()).then_some((eyes.before.as_slice(), ago)),
            name: &name,
        };
        let mut report = tell::tell(&look);
        if MEMORY.on() {
            report.extend(tell::accesses(look.warps, call, &[]));
        }
        let lines: Vec<String> = report.into_iter().map(|line| format!("gpu trail: {line}")).collect();
        for line in &lines {
            tracing::error!("{line}");
        }
        if let Some(tell) = ON_TOLD.get() {
            tell(&lines.join("\n"));
        }
    }
}

#[repr(C, align(64))]
struct Row([u32; SLOT / 4]);

impl Eyes {
    fn copy(&self, slot: usize, from: usize, bytes: usize, row: &mut Row) {
        debug_assert!(slot * SLOT + from + bytes <= BYTES && from + bytes <= SLOT);
        let at = unsafe { self.table.add(slot * SLOT + from) };
        let to = unsafe { row.0.as_mut_ptr().cast::<u8>().add(from) };
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { stream(at, to, bytes) };
        } else {
            unsafe { std::ptr::copy_nonoverlapping(at, to, bytes) };
        }
    }

    fn running(&self, sms: usize, per_sm: usize) -> Vec<Warp> {
        let mut found = Vec::new();
        let mut row = Row([0; SLOT / 4]);
        for sm in 0..sms {
            for slot in 0..per_sm {
                self.copy(sm * PER_SM + slot, 0, 4 * LANES, &mut row);
                if row.0[..LANES].iter().all(|&word| !At::of(word).runs()) {
                    continue;
                }
                self.copy(sm * PER_SM + slot, 4 * LANES, SLOT - 4 * LANES, &mut row);
                found.extend(Warp::read(sm, slot, &row.0));
            }
        }
        found
    }

    fn all(&self) -> (Vec<Warp>, bool) {
        let mut found = Vec::new();
        let mut gone = 0;
        let mut row = Row([0; SLOT / 4]);
        for at in 0..SMS * PER_SM {
            self.copy(at, 0, SLOT, &mut row);
            if row.0.iter().all(|&word| word == u32::MAX) {
                gone += 1;
                continue;
            }
            found.extend(Warp::read(at / PER_SM, at % PER_SM, &row.0));
        }
        (found, gone == 0)
    }
}

#[target_feature(enable = "sse4.1")]
unsafe fn stream(from: *const u8, to: *mut u8, bytes: usize) {
    use std::arch::x86_64::{_mm_mfence, _mm_store_si128, _mm_stream_load_si128};
    _mm_mfence();
    for at in (0..bytes).step_by(16) {
        unsafe { _mm_store_si128(to.add(at).cast(), _mm_stream_load_si128(from.add(at).cast())) };
    }
}
