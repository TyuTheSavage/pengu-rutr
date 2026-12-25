use std::fmt;
use std::sync::Arc;

/// The console description of a texture, 56 bytes (a D3D12 resource description).
pub type Desc = [u32; 14];

pub const HANDLE: u64 = 1 << 62;

pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Whole,
    InPlace,
    Loaded,
}

#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    pub texinfo: usize,
    pub class: u64,
    pub desc: Desc,
    pub first: u32,
    pub size: u64,
    pub levels: u32,
    pub slices: u32,
    pub shifted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub name_hash: u64,
}

pub struct Loaded<'a> {
    pub texture: usize,
    pub desc: Desc,
    pub bytes: &'a dyn Fn() -> &'a [u8],
    pub row_prefix: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plain {
    pub layout: PlainLayout,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlainLayout {
    pub mip: u32,
    pub slice: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub element_bytes: u32,
    pub block: u32,
    pub row_pitch: u64,
    pub rows: u32,
    pub slice_pitch: u64,
    pub size: u64,
}

#[derive(Debug)]
pub enum ReadError {
    NotShown { handle: u64 },
    Unsent { texture: u64 },
    NotHeld { level: u32, first: u32, levels: u32 },
    NoSlice { slice: u32, slices: u32 },
    Format { dxgi: u32, why: &'static str },
    Card(String),
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::NotShown { handle } => write!(f, "handle {handle:#x} shows no texture"),
            ReadError::Unsent { texture } => {
                write!(f, "texture {texture}: its show is not recorded")
            }
            ReadError::NotHeld {
                level,
                first,
                levels,
            } => write!(
                f,
                "title level {level} is not held: the texture holds {levels} levels from {first}"
            ),
            ReadError::NoSlice { slice, slices } => {
                write!(f, "slice {slice} of a texture of {slices}")
            }
            ReadError::Format { dxgi, why } => write!(f, "format {dxgi}: {why}"),
            ReadError::Card(why) => write!(f, "the card: {why}"),
        }
    }
}

impl std::error::Error for ReadError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reader {
    Fill,
    BcLevel0,
    WindLevels,
    RowsFromMemory,
    Ramp,
    ReadbackOnce,
    GpuAddress,
}

impl Reader {
    pub const ALL: [Reader; 7] = [
        Reader::Fill,
        Reader::BcLevel0,
        Reader::WindLevels,
        Reader::RowsFromMemory,
        Reader::Ramp,
        Reader::ReadbackOnce,
        Reader::GpuAddress,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Reader::Fill => "fill",
            Reader::BcLevel0 => "bc_level0",
            Reader::WindLevels => "wind_levels",
            Reader::RowsFromMemory => "rows",
            Reader::Ramp => "ramp",
            Reader::ReadbackOnce => "readback_once",
            Reader::GpuAddress => "gpu_address",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Note {
    MipAtReader(Reader),
    StaleAtReader(Reader),
    LevelMeasures { reader: Reader },
    NotForReader(Reader),
    TrackedLoadedOnStore,
    LoadedNoShapeOnStore,
    Format121To124 { dxgi: u32 },
    /// A resource object asked at a mip handle (class description byte 0xC bit 0x10 set): given none.
    ObjectAtMip,
}

pub trait MipStream: Send + Sync {
    fn hand_out(&self, range: &Range, content: Content) -> u64;
    fn hand_out_loaded(&self, loaded: Loaded<'_>) -> Option<u64>;
    fn wants_reads(&self, handle: u64) -> bool;
    fn set_levels(&self, handle: u64, first: u32);
    fn read_into(&self, handle: u64, offset: u64, len: u64) -> *mut u8;
    fn issued(&self, handle: u64);
    /// Makes what another thread was still to make of `handle`, before the title draws with it.
    fn make_now(&self, handle: u64);
    fn reads_pending(&self, handle: u64) -> bool;
    fn shown(&self, handle: u64) -> Option<u32>;
    fn kind(&self, handle: u64) -> Option<Kind>;
    fn release(&self, handles: &[u64]);
    fn crowding(&self) -> f32;
    fn reads_in_flight(&self) -> u64;
    fn level(&self, handle: u64, level: u32, slice: u32) -> Result<Plain, ReadError>;
    fn try_level(&self, handle: u64, level: u32, slice: u32) -> Result<Option<Plain>, ReadError>;
    fn cached_level0(&self, handle: u64) -> Result<Arc<Plain>, ReadError>;
    fn row_prefix(&self, handle: u64, len: usize) -> Option<Arc<[u8]>>;
    fn note(&self, what: Note);
    fn log_stats(&self);
}
