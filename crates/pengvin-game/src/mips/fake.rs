use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::hooks::{HOOKS, Mips, MipsCalls, MipsGlobals, ViewTexture};
use pengvin_core::gpu::streamed::{Content, HANDLE, Kind, Loaded, Note, Plain, PlainLayout, Range, ReadError};

use super::{At, MipStream, State};

type Answer = Box<dyn FnMut(&[u64]) -> u64>;

thread_local! {
    static CALLS: RefCell<Vec<(&'static str, Vec<u64>)>> = const { RefCell::new(Vec::new()) };
    static ANSWERS: RefCell<HashMap<&'static str, Answer>> = RefCell::new(HashMap::new());
    static LAYER: RefCell<Model> = RefCell::new(Model::default());
}

pub(super) fn answer(name: &'static str, f: impl FnMut(&[u64]) -> u64 + 'static) {
    ANSWERS.with(|a| a.borrow_mut().insert(name, Box::new(f)));
}

pub(super) fn calls_of(name: &str) -> Vec<Vec<u64>> {
    CALLS.with(|c| {
        c.borrow()
            .iter()
            .filter(|(n, _)| *n == name)
            .map(|(_, a)| a.clone())
            .collect()
    })
}

pub(super) fn reset() {
    CALLS.with(|c| c.borrow_mut().clear());
    layer(|l| l.said.clear());
}

pub(super) fn clear() {
    reset();
    ANSWERS.with(|a| a.borrow_mut().clear());
    layer(|l| *l = Model::default());
}

fn record(name: &'static str, args: &[u64]) -> u64 {
    CALLS.with(|c| c.borrow_mut().push((name, args.to_vec())));
    let f = ANSWERS.with(|a| a.borrow_mut().remove(name));
    match f {
        Some(mut f) => {
            // The answer is taken out while it runs: it may write title memory, never call a stand-in.
            let value = f(args);
            ANSWERS.with(|a| {
                a.borrow_mut().entry(name).or_insert(f);
            });
            value
        }
        None => 0,
    }
}

macro_rules! virtuals {
    ($($name:ident($($a:ident),*);)*) => {
        $(
            extern "win64" fn $name($($a: u64),*) -> u64 {
                record(stringify!($name), &[$($a),*])
            }
        )*
    };
}

macro_rules! stand_ins {
    ($($name:ident($($a:ident),*);)*) => {
        fn stand_ins() -> MipsCalls {
            MipsCalls {
                $($name: $name as *const () as usize,)*
                publish_record: 0,
            }
        }
        virtuals! { $($name($($a),*);)* }
    };
}

stand_ins! {
    pool_release(a);
    round_size(a);
    file_offset(a, b);
    file_object(a);
    read(a, b, c, d, e);
    issued_seq();
    create_texture(a, b, c, d, e, f, g, h, i, j);
    name_hash(a);
    take_storage(a, b);
    release_ref(a);
    set_min_mip(a, b, c);
    slot_set_min_mip(a, b);
    level_bytes(a, b);
    requested_bytes(a, b);
    push_free(a);
    d3d_desc(a, b, c, d);
    view_alloc(a);
    create_srv(a, b, c);
    view_desc(a, b);
    create_placed_srv(a, b, c);
    dict_ready(a);
    texture_by_hash(a, b);
    readback_item(a);
    item_free_dest(a);
    item_free(a);
    bits_per_element(a);
    linear_offset(a, b, c, d);
    tls_init();
    place_base(a, b);
    needs_state_track(a);
    alloc_state_track(a, b, c, d);
    plain_size(a);
    create_resource(a, b);
    view_init(a);
    view_params_clamp(a, b, c);
    cpu_address_of(a, b);
    release_parts(a);
    readback_sync_level(a, b, c);
    new16(a);
    item_free_source(a);
    array_reserve(a, b);
    row_pitch(a, b, c);
    slice_pitch(a, b);
    level_extent(a, b, c);
    level_depth(a, b, c);
    archetype_drawable(a);
    alloc_aligned(a, b);
    free(a);
}

virtuals! {
    getter();
    resource_address(a);
}

pub(super) struct Memory {
    arena: Box<[u128]>,
    next: usize,
}

impl Memory {
    pub(super) fn new() -> Self {
        Self {
            arena: vec![0u128; 1 << 14].into_boxed_slice(),
            next: 0,
        }
    }
    pub(super) fn alloc(&mut self, bytes: usize) -> usize {
        let at = self.arena.as_mut_ptr() as usize + self.next;
        self.next += bytes.div_ceil(16).max(1) * 16;
        assert!(
            self.next <= self.arena.len() * 16,
            "the tests' title memory is full"
        );
        at
    }
}

fn mips(memory: &mut Memory) -> Mips {
    let mut m = HOOKS.iter().find_map(|h| h.mips).unwrap();
    let globals = MipsGlobals {
        imposter_level_offset: memory.alloc(4),
        imposter_level_offsets: memory.alloc(16),
        imposter_unseen_offset: memory.alloc(4),
        imposter_unseen_offsets: memory.alloc(16),
        classes: memory.alloc(56 * 16),
        slots: memory.alloc(8),
        jobs_pending: memory.alloc(8),
        tick: memory.alloc(4),
        groups: memory.alloc(8),
        pool_used: memory.alloc(8),
        pool_budget: memory.alloc(8),
        viewer: memory.alloc(8),
        zoom_per_reach: memory.alloc(4),
        detail_per_zoom: memory.alloc(4),
        jobs_reading: memory.alloc(8),
        jobs_reading_tail: memory.alloc(8),
        tracked: memory.alloc(2),
        readback_done: memory.alloc(1),
        readback_dict: memory.alloc(4),
        readback_texture: memory.alloc(8),
        readback_item: memory.alloc(8),
        readback_table: memory.alloc(16 * 64),
        readback_hash: 0xC4A9_C59F_29BB_24DD,
        tls_index: 0,
        loaded_vtable: memory.alloc(8),
        view_params_all: memory.alloc(16),
        virtual_free: memory.alloc(8),
        view_layouts: memory.alloc(8 * 20),
        layout_vtable: memory.alloc(64),
        default_view: memory.alloc(8),
        files: 0,
        request_rows: memory.alloc(8 * 256),
    };
    for fill in &mut m.fills {
        fill.view = memory.alloc(32);
        match &mut fill.texture {
            ViewTexture::Global(at) => *at = memory.alloc(8),
            ViewTexture::Getter { call, .. } => *call = getter as *const () as usize,
        }
    }
    Mips { calls: stand_ins(), globals, ..m }
}

pub(super) fn object(memory: &mut Memory, slot: usize, f: usize) -> usize {
    let vtable = memory.alloc(slot + 8);
    let object = memory.alloc(0x80);
    // SAFETY: both in the tests' title memory.
    unsafe {
        super::put::<usize>(vtable + slot, f);
        super::put::<usize>(object, vtable);
    }
    object
}

pub(super) fn resource_address_fn() -> usize {
    resource_address as *const () as usize
}

fn tls_block() -> Option<usize> {
    TLS.with(|t| *t.borrow())
}

thread_local! {
    static TLS: RefCell<Option<usize>> = const { RefCell::new(None) };
}

pub(super) fn title() -> (Memory, At) {
    let mut memory = Memory::new();
    let m = mips(&mut memory);
    let t = At {
        m,
        base: 0,
        layer: &Fake,
        tls_block,
        launch_lod: || None,
        world_mip_bias: || 0.0,
        render_room: |_| None,
        state: State::default(),
    };
    (memory, t)
}

#[derive(Clone, Debug)]
pub(super) enum Said {
    HandOut(Range),
    SetLevels(u64, u32),
    ReadInto(u64, u64, u64),
    Issued(u64),
    ReadsPending(u64),
    Release(u64),
    HandOutLoaded {
        texture: usize,
        desc: [u32; 14],
        bytes: Vec<u8>,
        row_prefix: usize,
    },
    Level(u64, u32, u32),
    TryLevel,
    CachedLevel0,
    RowPrefix(u64, usize),
    Note,
}

#[derive(Default)]
pub(super) struct Model {
    pub(super) said: Vec<Said>,
    pub(super) count: u64,
    pub(super) next: Option<u64>,
    pub(super) refuse_shape: bool,
    pub(super) kinds: HashMap<u64, Kind>,
    pub(super) pending: HashSet<u64>,
    pub(super) shown: HashMap<u64, u32>,
    pub(super) levels: HashMap<(u64, u32), Plain>,
    pub(super) slices: HashMap<(u64, u32, u32), Plain>,
    pub(super) prefixes: HashMap<u64, Arc<[u8]>>,
    pub(super) contents: HashMap<u64, u64>,
    pub(super) answered: HashSet<u64>,
    pub(super) buffers: Vec<Box<[u8]>>,
}

pub(super) fn layer<R>(f: impl FnOnce(&mut Model) -> R) -> R {
    LAYER.with(|l| f(&mut l.borrow_mut()))
}

pub(super) fn said() -> Vec<Said> {
    layer(|l| l.said.clone())
}

fn say(what: Said) {
    layer(|l| l.said.push(what));
}

fn new_handle(l: &mut Model, kind: Kind) -> u64 {
    if let Some(next) = l.next.take() {
        return next;
    }
    l.count += 1;
    let handle = HANDLE | l.count;
    l.kinds.insert(handle, kind);
    handle
}

struct Fake;

impl MipStream for Fake {
    fn crowding(&self) -> f32 {
        0.0
    }
    fn reads_in_flight(&self) -> u64 {
        0
    }
    fn hand_out(&self, range: &Range, content: Content) -> u64 {
        say(Said::HandOut(*range));
        layer(|l| {
            let handle = new_handle(l, range.kind);
            if content.name_hash != 0 {
                l.contents.insert(handle, content.name_hash);
            }
            handle
        })
    }
    fn wants_reads(&self, handle: u64) -> bool {
        layer(|l| !l.answered.contains(&handle))
    }
    fn set_levels(&self, handle: u64, first: u32) {
        say(Said::SetLevels(handle, first));
    }
    fn read_into(&self, handle: u64, offset: u64, len: u64) -> *mut u8 {
        say(Said::ReadInto(handle, offset, len));
        layer(|l| {
            let mut buffer = vec![0u8; len.max(1) as usize].into_boxed_slice();
            let at = buffer.as_mut_ptr();
            l.buffers.push(buffer);
            at
        })
    }
    fn issued(&self, handle: u64) {
        say(Said::Issued(handle));
    }
    fn make_now(&self, _: u64) {}
    fn reads_pending(&self, handle: u64) -> bool {
        say(Said::ReadsPending(handle));
        layer(|l| l.pending.contains(&handle))
    }
    fn shown(&self, handle: u64) -> Option<u32> {
        layer(|l| l.shown.get(&handle).copied())
    }
    fn kind(&self, handle: u64) -> Option<Kind> {
        layer(|l| l.kinds.get(&handle).copied())
    }
    fn release(&self, handles: &[u64]) {
        for &handle in handles {
            say(Said::Release(handle));
            layer(|l| l.kinds.remove(&handle));
        }
    }
    fn log_stats(&self) {}
    fn hand_out_loaded(&self, loaded: Loaded<'_>) -> Option<u64> {
        if layer(|l| l.refuse_shape) {
            return None;
        }
        say(Said::HandOutLoaded {
            texture: loaded.texture,
            desc: loaded.desc,
            bytes: (loaded.bytes)().to_vec(),
            row_prefix: loaded.row_prefix,
        });
        Some(layer(|l| new_handle(l, Kind::Loaded)))
    }
    fn level(&self, handle: u64, level: u32, slice: u32) -> Result<Plain, ReadError> {
        say(Said::Level(handle, level, slice));
        layer(|l| {
            l.slices
                .get(&(handle, level, slice))
                .or_else(|| l.levels.get(&(handle, level)))
                .cloned()
        })
        .ok_or(ReadError::NotShown { handle })
    }
    fn try_level(&self, handle: u64, _level: u32, _slice: u32) -> Result<Option<Plain>, ReadError> {
        say(Said::TryLevel);
        Err(ReadError::NotShown { handle })
    }
    fn cached_level0(&self, handle: u64) -> Result<Arc<Plain>, ReadError> {
        say(Said::CachedLevel0);
        layer(|l| l.levels.get(&(handle, 0)).cloned())
            .map(Arc::new)
            .ok_or(ReadError::NotShown { handle })
    }
    fn row_prefix(&self, handle: u64, len: usize) -> Option<Arc<[u8]>> {
        say(Said::RowPrefix(handle, len));
        layer(|l| l.prefixes.get(&handle).cloned())
    }
    fn note(&self, _what: Note) {
        say(Said::Note);
    }
}

pub(super) fn plain(width: u32, height: u32, element: u32, first: u8) -> Plain {
    let row = u64::from(width * element);
    let size = row * u64::from(height);
    Plain {
        layout: PlainLayout {
            mip: 0,
            slice: 0,
            width,
            height,
            depth: 1,
            element_bytes: element,
            block: 1,
            row_pitch: row,
            rows: height,
            slice_pitch: size,
            size,
        },
        bytes: (0..size).map(|i| first.wrapping_add(i as u8)).collect(),
    }
}
