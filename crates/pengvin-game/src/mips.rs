//! The mip functions run on the stream tick's thread under `g_tex_mip_lock`; the address getter and view writers on any thread.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use pengvin_probe::{Mutex, MutexGuard};

use crate::hooks::{CallSite, Function, Mips};
use pengvin_core::gpu::streamed::{self, Content, Kind, Loaded, MipStream, Note, Plain, Range, Reader};
use pengvin_loader::replace::{Call, Entry as Replacement, ReplaceError};

mod ahead;
mod hold;
mod imposters;
mod loaded;
mod lod_scale;
mod pace;
mod readback;
mod readers;
mod residency;
mod views;

#[cfg(test)]
mod fake;

pub(crate) struct State {
    small: Mutex<HashMap<u64, u32>>,
    cpu_read: Mutex<HashSet<u64>>,
    view_images: Mutex<Vec<Box<[u8]>>>,
    ramp: Mutex<HashMap<u64, Arc<[u8]>>>,
    slot_drop: Box<[AtomicU8]>,
    texinfo_drop: Mutex<HashMap<usize, u8>>,
    texinfo_drop_len: AtomicUsize,
    pace: pace::Pace,
    hold: Mutex<hold::Hold>,
    ahead: Mutex<ahead::Ahead>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            small: Mutex::default(),
            cpu_read: Mutex::default(),
            view_images: Mutex::default(),
            ramp: Mutex::default(),
            slot_drop: (0..=usize::from(u16::MAX))
                .map(|_| AtomicU8::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            texinfo_drop: Mutex::default(),
            texinfo_drop_len: AtomicUsize::new(0),
            pace: pace::Pace::default(),
            hold: Mutex::default(),
            ahead: Mutex::default(),
        }
    }
}

pub(crate) struct At {
    m: Mips,
    base: usize,
    layer: &'static dyn MipStream,
    tls_block: fn() -> Option<usize>,
    launch_lod: fn() -> Option<f32>,
    world_mip_bias: fn() -> f32,
    render_room: fn(Duration) -> Option<Duration>,
    state: State,
}

static AT: OnceLock<At> = OnceLock::new();

thread_local! {
    static READING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn reading_levels() -> bool {
    READING.get()
}

pub fn travelling() -> bool {
    AT.get().is_some_and(|t| locked(&t.state.ahead).travelling())
}

pub fn moving() -> f32 {
    ahead::moving()
}

/// The top levels every streamed texture goes without: 0 full detail, 1 half its size, 2 a quarter.
static DETAIL_DROP: AtomicU8 = AtomicU8::new(0);

/// `display.texture_detail`: requests the title makes from now on ask for `drop` fewer top levels.
pub fn set_texture_detail(drop: u8) {
    DETAIL_DROP.store(drop.min(2), Ordering::Relaxed);
}

pub fn texture_detail() -> u8 {
    DETAIL_DROP.load(Ordering::Relaxed)
}

fn at() -> &'static At {
    AT.get()
        .expect("mips::install sets the group's state before the replacements are placed")
}

const TEXINFO: u64 = 0x1FFF_FFFF_FFFF_FFF8;

/// # Safety
/// `at` is readable for `T`.
unsafe fn get<T: Copy>(at: usize) -> T {
    // SAFETY: by the caller.
    unsafe { (at as *const T).read_unaligned() }
}

/// # Safety
/// `at` is writable for `T`.
unsafe fn put<T>(at: usize, value: T) {
    // SAFETY: by the caller.
    unsafe { (at as *mut T).write_unaligned(value) }
}

fn locked<X>(lock: &Mutex<X>) -> MutexGuard<'_, X> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

#[repr(C, align(16))]
struct Block<const N: usize>([u8; N]);

impl<const N: usize> Block<N> {
    fn new() -> Self {
        Self([0; N])
    }
    fn at(&self) -> usize {
        self.0.as_ptr() as usize
    }
    fn at_mut(&mut self) -> usize {
        self.0.as_mut_ptr() as usize
    }
    fn u16(&mut self, offset: usize, value: u16) {
        self.0[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn u32(&mut self, offset: usize, value: u32) {
        self.0[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn u64(&mut self, offset: usize, value: u64) {
        self.0[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn f32(&mut self, offset: usize, value: f32) {
        self.u32(offset, value.to_bits());
    }
    fn get_u16(&self, offset: usize) -> u16 {
        u16::from_le_bytes(self.0[offset..offset + 2].try_into().expect("two bytes"))
    }
    fn get32(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.0[offset..offset + 4].try_into().expect("four bytes"))
    }
    fn get64(&self, offset: usize) -> u64 {
        u64::from_le_bytes(self.0[offset..offset + 8].try_into().expect("eight bytes"))
    }
    /// # Safety
    /// `from` is readable for 16 bytes.
    unsafe fn copy16(&mut self, offset: usize, from: usize) {
        // SAFETY: by the caller.
        let bytes: [u8; 16] = unsafe { get(from) };
        self.0[offset..offset + 16].copy_from_slice(&bytes);
    }
    fn desc(&self) -> streamed::Desc {
        std::array::from_fn(|i| self.get32(4 * i))
    }
}

impl At {
    fn addr(&self, rva: usize) -> usize {
        self.base + rva
    }
    /// # Safety
    /// `rva` is a title function of no argument.
    unsafe fn call0(&self, rva: usize) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(self.addr(rva)) };
        f()
    }
    /// # Safety
    /// `rva` is a title function of these arguments.
    unsafe fn call1(&self, rva: usize, a: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(self.addr(rva)) };
        f(a)
    }
    /// # Safety
    /// As [`At::call1`].
    unsafe fn call2(&self, rva: usize, a: u64, b: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(self.addr(rva)) };
        f(a, b)
    }
    /// # Safety
    /// As [`At::call1`].
    unsafe fn call3(&self, rva: usize, a: u64, b: u64, c: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn(u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(self.addr(rva)) };
        f(a, b, c)
    }
    /// # Safety
    /// As [`At::call1`].
    unsafe fn call4(&self, rva: usize, a: u64, b: u64, c: u64, d: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn(u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(self.addr(rva)) };
        f(a, b, c, d)
    }
    /// # Safety
    /// `object` is a title object whose vtable's `slot` is such a method.
    unsafe fn method0(&self, object: usize, slot: usize) -> u64 {
        // SAFETY: by the caller.
        unsafe {
            let f: extern "win64" fn(usize) -> u64 =
                std::mem::transmute(get::<usize>(get::<usize>(object) + slot));
            f(object)
        }
    }

    fn pool_release(&self, bytes: u64) {
        // SAFETY: `xmem_stream_pool_release(bytes)`.
        unsafe { self.call1(self.m.calls.pool_release, bytes) };
    }
    fn round_size(&self, bytes: u32) -> u32 {
        // SAFETY: `xmem_mip_round_alloc_size(bytes) -> bytes`.
        unsafe { self.call1(self.m.calls.round_size, u64::from(bytes)) as u32 }
    }
    fn name_hash(&self, texinfo: usize) -> u64 {
        // SAFETY: `tex_mip_texinfo_name_hash(texinfo)`.
        unsafe { self.call1(self.m.calls.name_hash, texinfo as u64) }
    }
    fn read(
        &self,
        handle: u64,
        texinfo: usize,
        entry: u32,
        extra: u32,
        offset: u32,
        size: u32,
    ) {
        if !self.layer.wants_reads(handle) {
            return;
        }
        let c = &self.m.calls;
        let destination = self.layer.read_into(handle, u64::from(offset), u64::from(size));
        // SAFETY: the title's texinfo; `tex_mip_file_offset_q(texinfo, entry)`,
        // `tex_mip_file_object_q(file index)` (byte +4), then the read of (file, offset,
        // destination, destination offset, size).
        unsafe {
            let file_offset = self
                .call2(c.file_offset, texinfo as u64, u64::from(entry))
                .wrapping_add(u64::from(extra));
            let file = self.call1(c.file_object, u64::from(get::<u8>(texinfo + 4)));
            let f: extern "win64" fn(u64, u64, u64, u64, u64) -> u64 =
                std::mem::transmute(self.addr(c.read));
            let was_reading = READING.replace(true);
            f(file, file_offset, destination as u64, 0, u64::from(size));
            READING.set(was_reading);
        }
    }
    fn take_storage(&self, texture: u64, from: u64) {
        // SAFETY: `tex_take_storage_or_release_deferred_q(texture, from)`.
        unsafe { self.call2(self.m.calls.take_storage, texture, from) };
    }
    fn release_ref(&self, texture: u64) {
        // SAFETY: `tex_release_ref(texture)`.
        unsafe { self.call1(self.m.calls.release_ref, texture) };
    }
    fn set_min_mip(&self, texture: u64, first: u32) {
        // SAFETY: `desc_texture_srv_set_min_mip(texture, 2, first)`.
        unsafe { self.call3(self.m.calls.set_min_mip, texture, 2, u64::from(first)) };
    }
    fn slot_set_min_mip(&self, texinfo: usize, first: u32) {
        // SAFETY: `tex_mip_slot_srv_set_min_mip(slot index, first)`.
        unsafe {
            self.call2(
                self.m.calls.slot_set_min_mip,
                u64::from(slot_index(texinfo)),
                u64::from(first),
            )
        };
    }
    fn create_texture(&self, owner: u64, class: Class, address: u64, view_size: u64) -> u64 {
        let mut placement = Block::<48>::new();
        placement.u64(0x10, address);
        placement.u64(0x18, view_size);
        let clear = Block::<16>::new();
        // SAFETY: the title's function of ten arguments; the blocks live through the call.
        unsafe {
            let f: extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 =
                std::mem::transmute(self.addr(self.m.calls.create_texture));
            f(
                owner,
                class.desc() as u64,
                1,
                2,
                placement.at() as u64,
                8,
                0,
                clear.at() as u64,
                0,
                0,
            )
        }
    }
    fn d3d_desc(&self, out: &mut Block<56>, desc: usize, bind: u16) {
        // SAFETY: the title's description at `desc`; `out` 56 bytes.
        unsafe {
            self.call4(
                self.m.calls.d3d_desc,
                out.at_mut() as u64,
                desc as u64,
                u64::from(bind),
                1,
            )
        };
    }
    fn tracked(&self, texture: usize) -> bool {
        // SAFETY: the title's texture and its global.
        unsafe {
            get::<u16>(texture + 0x12).wrapping_sub(1)
                < get::<u16>(self.addr(self.m.globals.tracked))
        }
    }
    fn class(&self, texinfo: usize) -> Class {
        // SAFETY: the title's texinfo.
        let key = unsafe { get::<u32>(texinfo) };
        self.class_of(key)
    }
    fn class_of(&self, key: u32) -> Class {
        Class(self.addr(self.m.globals.classes) + 56 * (key as usize & 0xFFF))
    }
    fn slot(&self, texinfo: usize) -> Slot {
        self.slot_at(slot_index(texinfo))
    }
    fn slot_at(&self, index: u16) -> Slot {
        // SAFETY: the title's slot array (a pointer to it).
        unsafe { Slot(get::<usize>(self.addr(self.m.globals.slots)) + 16 * usize::from(index)) }
    }

    fn is_loaded(&self, value: u64) -> bool {
        streamed::is_handle(value) && self.layer.kind(value) == Some(Kind::Loaded)
    }

    fn note_not_loaded(&self, handle: u64, reader: Reader) {
        self.layer.note(match self.layer.kind(handle) {
            None => Note::StaleAtReader(reader),
            Some(_) => Note::MipAtReader(reader),
        });
    }

    fn loaded_at(
        &self,
        value: u64,
        reader: Reader,
        at: u64,
        what: &'static str,
    ) -> Done<Option<u64>> {
        if !streamed::is_handle(value) {
            return Ok(None);
        }
        if self.layer.kind(value) == Some(Kind::Loaded) {
            return Ok(Some(value));
        }
        self.note_not_loaded(value, reader);
        Err(Unreached {
            at,
            what,
            refused: None,
        })
    }

    fn note_format(&self, desc: &streamed::Desc) {
        let dxgi = desc[8];
        if (121..=124).contains(&dxgi) {
            self.layer.note(Note::Format121To124 { dxgi });
        }
    }
}

#[derive(Clone, Copy)]
struct Class(usize);

impl Class {
    fn word(self, offset: usize) -> u16 {
        // SAFETY: inside the title's class entry.
        unsafe { get(self.0 + offset) }
    }
    fn key(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0) }
    }
    fn qword(self) -> u64 {
        // SAFETY: as above.
        unsafe { get(self.0) }
    }
    fn d1(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 4) }
    }
    fn n(self) -> u32 {
        (self.d1() >> 24) & 7
    }
    fn late_view(self) -> bool {
        self.d1() & 0x800_0000 != 0
    }
    fn entries(self) -> u32 {
        (self.d1() & 7) + u32::from(self.key() >= 0x1000_0000)
    }
    fn first(self, k: u32) -> u32 {
        self.entries().wrapping_sub(k)
    }
    fn offset(self, entry: u32) -> u16 {
        self.word(24 + 2 * entry as usize)
    }
    fn pages(self, entry: u32) -> u16 {
        self.word(32 + 2 * entry as usize)
    }
    fn slices(self) -> u16 {
        self.word(40)
    }
    fn stride(self) -> u16 {
        self.word(42)
    }
    fn size(self) -> u32 {
        // SAFETY: inside the class entry.
        unsafe { get(self.0 + 44) }
    }
    fn base(self) -> u16 {
        self.word(48)
    }
    fn desc(self) -> usize {
        self.0 + 8
    }
}

#[derive(Clone, Copy)]
struct Slot(usize);

impl Slot {
    fn texture(self) -> u64 {
        // SAFETY: the title's slot.
        unsafe { get(self.0) }
    }
    fn set_texture(self, texture: u64) {
        // SAFETY: as above.
        unsafe { put(self.0, texture) }
    }
    fn dword8(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    fn pending(self) -> &'static AtomicU8 {
        // SAFETY: the title's byte, which it changes with locked instructions.
        unsafe { &*((self.0 + 11) as *const AtomicU8) }
    }
    fn requested(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 12) }
    }
    fn set_requested(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 12, levels as u8) }
    }
    fn resident(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 14) }
    }
    fn set_resident(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 14, levels as u8) }
    }
    fn shown(self, class: Class) -> u32 {
        let levels = self.requested().min(self.resident());
        if levels != 0 {
            class.first(u32::from(levels))
        } else {
            15
        }
    }
}

#[derive(Clone, Copy)]
struct Entry(usize);

impl Entry {
    fn levels(self) -> u64 {
        // SAFETY: the title's job entry.
        unsafe { get(self.0) }
    }
    fn texinfo(self) -> usize {
        (self.levels() & TEXINFO) as usize
    }
    fn cur(self) -> u32 {
        (self.levels() & 7) as u32
    }
    fn wanted(self) -> u32 {
        (self.levels() >> 61) as u32
    }
    fn memory(self) -> u64 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    fn set_memory(self, memory: u64) {
        // SAFETY: as above.
        unsafe { put(self.0 + 8, memory) }
    }
}

fn slot_index(texinfo: usize) -> u16 {
    // SAFETY: the title's texinfo has its u16 slot index at +6.
    unsafe { get(texinfo + 6) }
}

fn placeholder(handle: u64) -> bool {
    handle == streamed::HANDLE
}

fn memory(texture: u64) -> u64 {
    // SAFETY: the title's texture.
    unsafe { get(texture as usize + 0x18) }
}

fn set_memory(texture: u64, value: u64) {
    // SAFETY: the title's texture.
    unsafe { put(texture as usize + 0x18, value) }
}

#[derive(Clone, Copy)]
enum Warn {
    NotHandle,
    SmallCount,
    AddressOfHandle,
    ViewOfHandle,
    Reader,
    ReaderImage,
    LoadedMemory,
    LoadedImage,
    LoadedCopy,
    ViewLayout,
    RampTexture,
}

static WARNED: [AtomicBool; 11] = [const { AtomicBool::new(false) }; 11];

fn warn(kind: Warn, what: impl FnOnce() -> String) {
    let warned = &WARNED[kind as usize];
    if !warned.load(Ordering::Relaxed) && !warned.swap(true, Ordering::Relaxed) {
        tracing::warn!("mips: {}", what());
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Unreached {
    at: u64,
    what: &'static str,
    refused: Option<Refused>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Refused {
    handle: u64,
    level: u32,
    slice: u32,
    why: String,
}

impl std::fmt::Display for Unreached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.refused {
            None => write!(
                f,
                "the title's branch at title+{:#x} was reached ({}), which is not transcribed",
                self.at, self.what
            ),
            Some(r) => write!(
                f,
                "a reader's premise at title+{:#x} does not hold (that {}): the layer refused \
                 handle {:#x} level {} slice {}: {}",
                self.at, self.what, r.handle, r.level, r.slice, r.why
            ),
        }
    }
}

type Done<T> = Result<T, Unreached>;

fn stop<T>(done: Done<T>) -> T {
    done.unwrap_or_else(|u| {
        tracing::error!("mips: {u}; stopping");
        if let Some(t) = AT.get() {
            t.layer.log_stats();
        }
        pengvin_linux::sys::abort_now()
    })
}

struct Group {
    entries: Vec<Replacement<'static>>,
    calls: Vec<Call<'static>>,
}

fn refusal(tls_index: Option<u32>) -> Option<String> {
    match tls_index {
        Some(0) => None,
        Some(i) => Some(format!(
            "the title's static TLS index is {i}, not 0: the title's code reads its block at slot \
             0 (0x1237B2) and the group's reader at slot {i}"
        )),
        None => Some("the title's static TLS index is not known".into()),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum NotPlaced {
    Refused(String),
    LeftIn(String),
}

impl std::fmt::Display for NotPlaced {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotPlaced::Refused(why) | NotPlaced::LeftIn(why) => f.write_str(why),
        }
    }
}

/// # Safety
/// `base` is the mapped retail image `m` was checked against (`pengvin_game::hooks::for_build`),
/// no patcher has written those bytes, and no title thread has run yet.
pub unsafe fn install(
    base: usize,
    m: &'static Mips,
    start: fn() -> Result<&'static dyn MipStream, String>,
    launch_lod: fn() -> Option<f32>,
    world_mip_bias: fn() -> f32,
    render_room: fn(Duration) -> Option<Duration>,
) -> Result<usize, NotPlaced> {
    if let Some(why) = refusal(pengvin_loader::title_tls_index()) {
        return Err(NotPlaced::Refused(why));
    }
    if AT.get().is_some() {
        return Err(NotPlaced::Refused("mip streaming already installed".into()));
    }
    let g = group_of(base, m);
    place(
        // SAFETY: as this function's contract: the image is mapped and nothing writes it.
        || unsafe { pengvin_loader::replace::check_all(&g.entries, &g.calls) },
        start,
        // SAFETY: as this function's contract; ours have the title functions' signatures and
        // live for the process.
        |layer| {
            let result = unsafe { pengvin_loader::replace::replace_all(&g.entries, &g.calls) };
            if matches!(result, Ok(_) | Err(ReplaceError::NotPutBack { .. })) {
                let _ = AT.set(At {
                    m: *m,
                    base,
                    layer,
                    tls_block: pengvin_loader::title_tls_block,
                    launch_lod,
                    world_mip_bias,
                    render_room,
                    state: State::default(),
                });
            }
            result.map(|p| p.len())
        },
    )
}

fn place<S>(
    check: impl FnOnce() -> Result<(), ReplaceError>,
    start: impl FnOnce() -> Result<S, String>,
    write: impl FnOnce(S) -> Result<usize, ReplaceError>,
) -> Result<usize, NotPlaced> {
    let nothing = |e: ReplaceError| NotPlaced::Refused(format!("{e}: nothing of the group was written"));
    check().map_err(nothing)?;
    let service = start().map_err(|why| NotPlaced::Refused(format!("the streamed facade refused: {why}")))?;
    write(service).map_err(|e| match e {
        ReplaceError::NotPutBack { .. } => NotPlaced::LeftIn(e.to_string()),
        _ => nothing(e),
    })
}

fn group_of(base: usize, m: &Mips) -> Group {
    let entries = residency::replaced(m)
        .into_iter()
        .chain(views::replaced(m))
        .chain(loaded::replaced(m))
        .chain(readback::replaced(m))
        .chain(readers::replaced(m))
        .chain(imposters::replaced(m))
        .map(|(name, f, with)| Replacement {
            name,
            at: base + f.rva,
            expected: f.entry,
            with,
        })
        .collect();
    let calls = readers::calls(m)
        .into_iter()
        .chain(pace::calls(m))
        .chain(hold::calls(m))
        .chain(ahead::calls(m))
        .map(|(name, site, with)| Call {
            name,
            at: base + site.rva,
            expected: *site.bytes,
            with,
        })
        .collect();
    Group { entries, calls }
}

#[cfg(test)]
mod tests;
