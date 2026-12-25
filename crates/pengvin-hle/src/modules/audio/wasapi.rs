#![allow(non_snake_case)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use pengvin_probe::Mutex;

use pengvin_win32::com::{
    E_NOTIMPL, E_POINTER, Guid, register_activate_audio_interface_async, register_class_factory,
};

use super::lock;
use super::sink::{AudioSink, AudioSpec, SinkBackend, SampleFormat};
use super::xaudio2::{title_in, title_out};
use crate::modules::xgameruntime::{HRESULT, S_OK};

pub const S_FALSE: HRESULT = 1;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
pub const E_NOTFOUND: HRESULT = 0x8007_0490_u32 as i32;
pub const STG_E_ACCESSDENIED: HRESULT = 0x8003_0005_u32 as i32;

pub const AUDCLNT_E_NOT_INITIALIZED: HRESULT = 0x8889_0001_u32 as i32;
pub const AUDCLNT_E_ALREADY_INITIALIZED: HRESULT = 0x8889_0002_u32 as i32;
pub const AUDCLNT_E_NOT_STOPPED: HRESULT = 0x8889_0005_u32 as i32;
pub const AUDCLNT_E_BUFFER_TOO_LARGE: HRESULT = 0x8889_0006_u32 as i32;
pub const AUDCLNT_E_OUT_OF_ORDER: HRESULT = 0x8889_0007_u32 as i32;
pub const AUDCLNT_E_UNSUPPORTED_FORMAT: HRESULT = 0x8889_0008_u32 as i32;
pub const AUDCLNT_E_INVALID_SIZE: HRESULT = 0x8889_0009_u32 as i32;
pub const AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED: HRESULT = 0x8889_0011_u32 as i32;
pub const AUDCLNT_E_EVENTHANDLE_NOT_SET: HRESULT = 0x8889_0014_u32 as i32;

pub const IID_IUNKNOWN: Guid = Guid::from_fields(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
pub const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid::from_fields(
    0xBCDE_0395,
    0xE52F,
    0x467C,
    [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
);
pub const IID_IMMDEVICE_ENUMERATOR: Guid = Guid::from_fields(
    0xA956_64D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
pub const IID_IMMDEVICE_COLLECTION: Guid = Guid::from_fields(
    0x0BD7_A1BE,
    0x7A1A,
    0x44DB,
    [0x83, 0x97, 0xCC, 0x53, 0x92, 0x38, 0x7B, 0x5E],
);
pub const IID_IMMDEVICE: Guid = Guid::from_fields(
    0xD666_063F,
    0x1587,
    0x4E43,
    [0x81, 0xF1, 0xB9, 0x48, 0xE8, 0x07, 0x36, 0x3F],
);
pub const IID_IPROPERTY_STORE: Guid = Guid::from_fields(
    0x886D_8EEB,
    0x8CF2,
    0x4446,
    [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
);
pub const IID_IAUDIO_CLIENT: Guid = Guid::from_fields(
    0x1CB9_AD4C,
    0xDBFA,
    0x4C32,
    [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
);
pub const IID_IAUDIO_CLIENT2: Guid = Guid::from_fields(
    0x7267_78CD,
    0xF60A,
    0x4EDA,
    [0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA],
);
pub const IID_IAUDIO_CLIENT3: Guid = Guid::from_fields(
    0x7ED4_EE07,
    0x8E67,
    0x4CD4,
    [0x8C, 0x1A, 0x2B, 0x7A, 0x59, 0x87, 0xAD, 0x42],
);
pub const IID_IAUDIO_RENDER_CLIENT: Guid = Guid::from_fields(
    0xF294_ACFC,
    0x3146,
    0x4483,
    [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
);
pub const IID_IAUDIO_CLOCK: Guid = Guid::from_fields(
    0xCD63_314F,
    0x3FBA,
    0x4A1B,
    [0x81, 0x2C, 0xEF, 0x96, 0x35, 0x87, 0x28, 0xE7],
);
pub const IID_IAUDIO_CLOCK2: Guid = Guid::from_fields(
    0x6F49_FF73,
    0x6727,
    0x49AC,
    [0xA0, 0x08, 0xD9, 0x8C, 0xF5, 0xE7, 0x00, 0x48],
);
pub const IID_ISIMPLE_AUDIO_VOLUME: Guid = Guid::from_fields(
    0x87CE_5498,
    0x68D6,
    0x44E5,
    [0x92, 0x15, 0x6D, 0xA4, 0x7E, 0xF8, 0x83, 0xD8],
);
pub const IID_IACTIVATE_AUDIO_INTERFACE_ASYNC_OPERATION: Guid = Guid::from_fields(
    0x72A2_2D78,
    0xCDE4,
    0x431D,
    [0xB8, 0xCC, 0x84, 0x3A, 0x71, 0x19, 0x9B, 0x6D],
);

pub const KSDATAFORMAT_SUBTYPE_PCM: Guid = Guid::from_fields(
    0x0000_0001,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);
pub const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid::from_fields(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

pub const E_RENDER: u32 = 0;
pub const E_CAPTURE: u32 = 1;
pub const E_ALL: u32 = 2;

pub const DEVICE_STATE_ACTIVE: u32 = 0x0000_0001;

pub const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
pub const AUDCLNT_SHAREMODE_EXCLUSIVE: u32 = 1;

pub const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
pub const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x0000_0002;
pub const AUDIOCLOCK_CHARACTERISTIC_FIXED_FREQ: u32 = 0x0000_0001;

pub const WAVE_FORMAT_PCM: u16 = 0x0001;
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

pub const VT_EMPTY: u16 = 0;
pub const VT_UI4: u16 = 19;
pub const VT_LPWSTR: u16 = 31;
pub const VT_BLOB: u16 = 65;

const DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// 10 ms in 100 ns reference-time units.
const DEFAULT_DEVICE_PERIOD_HNS: i64 = 100_000;
/// 3 ms in 100 ns reference-time units.
const MIN_DEVICE_PERIOD_HNS: i64 = 30_000;
/// 200 ms maximum buffer duration in 100 ns units.
const MAX_BUFFER_DURATION_HNS: i64 = 2_000_000;
/// 100 ns units per second.
const HNS_PER_SEC: i64 = 10_000_000;

const DEFAULT_DEVICE_ID: &str = "{0.0.0.00000000}.{pengvin-native-render}";
const DEFAULT_FRIENDLY_NAME: &str = "PengVIn Native Audio";

#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveFormatEx {
    pub wFormatTag: u16,
    pub nChannels: u16,
    pub nSamplesPerSec: u32,
    pub nAvgBytesPerSec: u32,
    pub nBlockAlign: u16,
    pub wBitsPerSample: u16,
    pub cbSize: u16,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveFormatExtensible {
    pub format: WaveFormatEx,
    pub wValidBitsPerSample: u16,
    pub dwChannelMask: u32,
    pub sub_format: Guid,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropertyKey {
    pub fmtid: Guid,
    pub pid: u32,
}

pub const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: Guid::from_fields(
        0xA45C_254E,
        0xDF1C,
        0x4EFD,
        [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
    ),
    pid: 14,
};

pub const PKEY_DEVICE_INTERFACE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: Guid::from_fields(
        0x026E_516E,
        0xB814,
        0x414B,
        [0x83, 0xCD, 0x85, 0x6D, 0x6F, 0xEF, 0x48, 0x22],
    ),
    pid: 2,
};

pub const PKEY_AUDIO_ENGINE_DEVICE_FORMAT: PropertyKey = PropertyKey {
    fmtid: Guid::from_fields(
        0xF19F_064D,
        0x082C,
        0x4E27,
        [0xBC, 0x73, 0x68, 0x82, 0xA1, 0xBB, 0x8E, 0x4C],
    ),
    pid: 0,
};

/// `PKEY_AudioEndpoint_FormFactor`: what kind of device the endpoint is, an `EndpointFormFactor`.
pub const PKEY_AUDIO_ENDPOINT_FORM_FACTOR: PropertyKey = PropertyKey {
    fmtid: Guid::from_fields(
        0x1DA5_D803,
        0xD492,
        0x4EDD,
        [0x8C, 0x23, 0xE0, 0xC0, 0xFF, 0xEE, 0x7F, 0x0E],
    ),
    pid: 0,
};

const FORM_FACTOR_SPEAKERS: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PropVariant {
    pub vt: u16,
    pub reserved1: u16,
    pub reserved2: u16,
    pub reserved3: u16,
    pub data0: u64,
    pub data1: u64,
}

fn co_task_mem_alloc(size: usize) -> *mut u8 {
    // SAFETY: `calloc` returns a valid zeroed allocation or null on OOM.
    unsafe { libc::calloc(1, size.max(1)).cast::<u8>() }
}

fn alloc_co_task_utf16(s: &str) -> *mut u16 {
    let units: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
    let bytes = units.len() * std::mem::size_of::<u16>();
    let ptr = co_task_mem_alloc(bytes).cast::<u16>();
    if !ptr.is_null() {
        // SAFETY: `ptr` has space for `units.len()` `u16` elements.
        unsafe { ptr::copy_nonoverlapping(units.as_ptr(), ptr, units.len()) };
    }
    ptr
}

/// The device's mix format: 48 kHz float, in the speaker layout the title mixes for
/// ([`super::speakers::layout`]: stereo, 5.1 or 7.1).
fn build_mix_format() -> WaveFormatExtensible {
    let layout = super::speakers::layout();
    let channels = layout.channels;
    let sample_rate = DEFAULT_SAMPLE_RATE;
    let bits_per_sample = 32u16;
    let block_align = channels * (bits_per_sample / 8);
    WaveFormatExtensible {
        format: WaveFormatEx {
            wFormatTag: WAVE_FORMAT_EXTENSIBLE,
            nChannels: channels,
            nSamplesPerSec: sample_rate,
            nAvgBytesPerSec: sample_rate * u32::from(block_align),
            nBlockAlign: block_align,
            wBitsPerSample: bits_per_sample,
            cbSize: 22,
        },
        wValidBitsPerSample: bits_per_sample,
        dwChannelMask: layout.mask,
        sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    }
}

fn alloc_mix_format() -> *mut WaveFormatEx {
    let ptr = co_task_mem_alloc(std::mem::size_of::<WaveFormatExtensible>())
        .cast::<WaveFormatExtensible>();
    if !ptr.is_null() {
        // SAFETY: `ptr` has room for `WaveFormatExtensible`.
        unsafe { ptr::write_unaligned(ptr, build_mix_format()) };
    }
    ptr.cast::<WaveFormatEx>()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClientSampleEncoding {
    F32,
    I16,
    I24,
    I32,
}

impl ClientSampleEncoding {
    const fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::I24 => 3,
            Self::I16 => 2,
        }
    }

    const fn sink_format(self) -> SampleFormat {
        match self {
            Self::I16 => SampleFormat::I16,
            Self::F32 | Self::I24 | Self::I32 => SampleFormat::F32,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ParsedFormat {
    sample_rate: u32,
    channels: u16,
    channel_mask: u32,
    block_align: usize,
    encoding: ClientSampleEncoding,
}

fn parse_wave_format(p_format: *const WaveFormatEx) -> Result<ParsedFormat, HRESULT> {
    if p_format.is_null() {
        return Err(E_POINTER);
    }
    // SAFETY: caller provides a valid `WAVEFORMATEX` pointer.
    let wfx = unsafe { ptr::read_unaligned(p_format) };
    let tag = wfx.wFormatTag;
    let channels = wfx.nChannels;
    let sample_rate = wfx.nSamplesPerSec;
    let bits = wfx.wBitsPerSample;

    if !(8_000..=192_000).contains(&sample_rate) || !(1..=8).contains(&channels) {
        return Err(AUDCLNT_E_UNSUPPORTED_FORMAT);
    }

    let mut channel_mask = 0;
    let encoding = match tag {
        WAVE_FORMAT_IEEE_FLOAT if bits == 32 => ClientSampleEncoding::F32,
        WAVE_FORMAT_PCM if bits == 16 => ClientSampleEncoding::I16,
        WAVE_FORMAT_PCM if bits == 24 => ClientSampleEncoding::I24,
        WAVE_FORMAT_PCM if bits == 32 => ClientSampleEncoding::I32,
        WAVE_FORMAT_EXTENSIBLE => {
            if wfx.cbSize < 22 {
                return Err(AUDCLNT_E_UNSUPPORTED_FORMAT);
            }
            // SAFETY: `cbSize >= 22` guarantees a full `WAVEFORMATEXTENSIBLE`.
            let ext = unsafe { ptr::read_unaligned(p_format.cast::<WaveFormatExtensible>()) };
            channel_mask = ext.dwChannelMask;
            if channel_mask != 0 && !super::speakers::supports(channels, channel_mask) {
                return Err(AUDCLNT_E_UNSUPPORTED_FORMAT);
            }
            let sub = ext.sub_format;
            if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 {
                ClientSampleEncoding::F32
            } else if sub == KSDATAFORMAT_SUBTYPE_PCM && bits == 16 {
                ClientSampleEncoding::I16
            } else if sub == KSDATAFORMAT_SUBTYPE_PCM && bits == 24 {
                ClientSampleEncoding::I24
            } else if sub == KSDATAFORMAT_SUBTYPE_PCM && bits == 32 {
                ClientSampleEncoding::I32
            } else {
                return Err(AUDCLNT_E_UNSUPPORTED_FORMAT);
            }
        }
        _ => return Err(AUDCLNT_E_UNSUPPORTED_FORMAT),
    };

    let expected_block_align = usize::from(channels) * encoding.bytes_per_sample();
    let block_align = if wfx.nBlockAlign != 0 {
        usize::from(wfx.nBlockAlign)
    } else {
        expected_block_align
    };
    if block_align != expected_block_align {
        return Err(AUDCLNT_E_UNSUPPORTED_FORMAT);
    }

    Ok(ParsedFormat {
        sample_rate,
        channels,
        channel_mask: if channel_mask == 0 {
            super::speakers::mask_for(channels)
        } else {
            channel_mask
        },
        block_align,
        encoding,
    })
}

fn hns_to_frames(hns: i64, sample_rate: u32) -> u32 {
    if hns <= 0 {
        return 0;
    }
    let frames = (hns as u128 * u128::from(sample_rate)).div_ceil(HNS_PER_SEC as u128);
    u32::try_from(frames).unwrap_or(u32::MAX)
}

fn frames_to_hns(frames: u32, sample_rate: u32) -> i64 {
    ((u128::from(frames) * HNS_PER_SEC as u128) / u128::from(sample_rate.max(1))) as i64
}

fn monotonic_qpc_100ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid `timespec` out pointer.
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as u64)
        .saturating_mul(10_000_000)
        .saturating_add((ts.tv_nsec as u64) / 100)
}

unsafe fn read_utf16_lossy(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: caller passes a NUL-terminated UTF-16 string.
    let len = unsafe { (0..).take_while(|&i| *ptr.add(i) != 0).count() };
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    String::from_utf16_lossy(slice)
}

pub(crate) fn guid_text(g: &Guid) -> String {
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7]
    )
}

fn cleared<T>(out: *mut *mut T) -> bool {
    title_out(out, ptr::null_mut()) == S_OK
}

pub(crate) fn refused(at: &'static str, iid: &Guid) {
    static SEEN: Mutex<Vec<(&'static str, Guid)>> = Mutex::new(Vec::new());
    {
        let mut seen = lock(&SEEN);
        if seen.iter().any(|(a, g)| *a == at && g == iid) {
            return;
        }
        seen.push((at, *iid));
    }
    tracing::warn!(
        at,
        iid = %guid_text(iid),
        "audio: an interface asked for is refused with E_NOINTERFACE (once per place and interface)"
    );
}

pub(super) fn query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
    iids: &[Guid],
    at: &'static str,
    add_ref: impl FnOnce() -> u32,
) -> HRESULT {
    if !cleared(ppv) {
        return E_POINTER;
    }
    let Some(iid) = title_in(riid) else {
        return E_POINTER;
    };
    if iid != IID_IUNKNOWN && !iids.contains(&iid) {
        refused(at, &iid);
        return E_NOINTERFACE;
    }
    if add_ref() == 0 {
        return E_POINTER;
    }
    title_out(ppv, this)
}

trait Vtable: 'static {
    const TABLE: &'static Self;
    const QUERY: &'static str;
    const IDS: &'static [Guid];
}

#[repr(C)]
pub struct Object<V: 'static, T> {
    pub vtable: &'static V,
    refs: AtomicU32,
    inner: T,
}

impl<V: 'static, T> Object<V, T> {
    fn publish(inner: T) -> *mut Self where V: Vtable {
        Box::into_raw(Box::new(Self {
            vtable: V::TABLE,
            refs: AtomicU32::new(1),
            inner,
        }))
    }

    extern "win64" fn query_interface(
        this: *mut Self,
        riid: *const Guid,
        out: *mut *mut c_void,
    ) -> HRESULT where V: Vtable {
        query_interface(this.cast(), riid, out, V::IDS, V::QUERY, || Self::add_ref(this))
    }

    extern "win64" fn add_ref(this: *mut Self) -> u32 {
        unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    extern "win64" fn release(this: *mut Self) -> u32 {
        let prev = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            drop(unsafe { Box::from_raw(this) });
        }
        prev - 1
    }
}

/// The COM objects of one kind the title holds, by address, each with its reference count.
///
/// A call on one of our objects is answered from a table, never by reading the title's pointer.
/// Begins: when the object is published to the title. During a call: the call holds the object
/// (`Arc`) from its one lookup to its return, so a concurrent destroy or release cannot free it
/// or let another object take its address mid-call. Ends: when the object is destroyed or its
/// last reference released; from then until the allocator reuses the address, the pointer is
/// refused (`E_POINTER`, `XAUDIO2_E_INVALID_CALL`, a count of 0).
///
/// Not covered: COM objects the title calls through must have their address as handle; once a
/// later object of the same kind is allocated there, a stale pointer is that object's pointer
/// and is answered as it, as on the console; we never read freed memory but cannot tell the two
/// apart. Same for a voice passed as an argument and for task-queue port handles. APU
/// connections and task-queue handles are opaque, so they are generated numbers never reused: a
/// disconnected or closed handle is refused for the rest of the process. A task-queue handle
/// also resolves, borrowed, while the runtime itself still owns the queue (pending delayed
/// callback, in-flight XAsync work, process queue): usable and duplicable, closing it does
/// nothing.
pub(super) struct Live<T>(Mutex<BTreeMap<usize, (Arc<T>, u32)>>);

impl<T> Live<T> {
    pub(super) const fn new() -> Self {
        Live(Mutex::new(BTreeMap::new()))
    }

    /// Hands `object` out with one reference; the title calls through the address returned.
    pub(super) fn add(&self, object: T) -> *mut T {
        let object = Arc::new(object);
        let at = Arc::as_ptr(&object).cast_mut();
        lock(&self.0).insert(at as usize, (object, 1));
        at
    }

    pub(super) fn get(&self, this: *const T) -> Option<Arc<T>> {
        lock(&self.0)
            .get(&(this as usize))
            .map(|(object, _)| Arc::clone(object))
    }

    /// The count after one more reference; 0 for an object that is not live.
    pub(super) fn add_ref(&self, this: *const T) -> u32 {
        lock(&self.0)
            .get_mut(&(this as usize))
            .map_or(0, |(_, refs)| {
                *refs += 1;
                *refs
            })
    }

    /// The count after one reference fewer, with the object once none is left: it is dropped,
    /// with its [`Drop`], when the caller lets go of it, outside this lock.
    pub(super) fn release(&self, this: *const T) -> (u32, Option<Arc<T>>) {
        let mut live = lock(&self.0);
        let Some((_, refs)) = live.get_mut(&(this as usize)) else {
            return (0, None);
        };
        *refs -= 1;
        if *refs > 0 {
            return (*refs, None);
        }
        (0, live.remove(&(this as usize)).map(|(object, _)| object))
    }
}

macro_rules! interface {
    ($object:ident: $vtbl:ident = $table:ident $(($inner:ty; $($id:ident),+))? {
        $($slot:ident($($arg:ty),*) $(-> $ret:ty)? = $method:expr;)*
    }) => {
        $(
            pub type $object = Object<$vtbl, $inner>;

            impl Vtable for $vtbl {
                const TABLE: &'static Self = &$table;
                const QUERY: &'static str = concat!(stringify!($object), "::QueryInterface");
                const IDS: &'static [Guid] = &[$($id),+];
            }
        )?

        #[repr(C)]
        pub struct $vtbl {
            pub QueryInterface: extern "win64" fn(*mut $object, *const Guid, *mut *mut c_void) -> HRESULT,
            pub AddRef: extern "win64" fn(*mut $object) -> u32,
            pub Release: extern "win64" fn(*mut $object) -> u32,
            $(pub $slot: extern "win64" fn(*mut $object $(, $arg)*) $(-> $ret)?,)*
        }

        static $table: $vtbl = $vtbl {
            QueryInterface: $object::query_interface,
            AddRef: $object::add_ref,
            Release: $object::release,
            $($slot: $method,)*
        };
    };
}

pub mod spatial;

fn new_device(forced_backend: Option<SinkBackend>) -> *mut c_void {
    IMMDevice::publish(forced_backend).cast()
}

#[repr(C)]
struct UnknownVtbl {
    _query_interface: usize,
    add_ref: extern "win64" fn(*mut c_void) -> u32,
    release: extern "win64" fn(*mut c_void) -> u32,
}

fn com_add_ref(object: *mut c_void) {
    let methods = unsafe { &**object.cast::<*const UnknownVtbl>() };
    (methods.add_ref)(object);
}

fn com_release(object: *mut c_void) {
    let methods = unsafe { &**object.cast::<*const UnknownVtbl>() };
    (methods.release)(object);
}

fn activate(iid: Guid, backend: Option<SinkBackend>, at: &'static str) -> Result<*mut c_void, HRESULT> {
    if IAudioClient3Vtbl::IDS.contains(&iid) {
        Ok(new_audio_client(backend).cast())
    } else if spatial::supports_client(iid) {
        Ok(spatial::new_client(backend))
    } else {
        refused(at, &iid);
        Err(E_NOINTERFACE)
    }
}

interface! {
    IMMDeviceEnumerator: IMMDeviceEnumeratorVtbl = DEVICE_ENUMERATOR_VTBL
        (Option<SinkBackend>; IID_IMMDEVICE_ENUMERATOR) {
        EnumAudioEndpoints(u32, u32, *mut *mut c_void) -> HRESULT = enumerator_enum_audio_endpoints;
        GetDefaultAudioEndpoint(u32, u32, *mut *mut c_void) -> HRESULT
            = enumerator_get_default_audio_endpoint;
        GetDevice(*const u16, *mut *mut c_void) -> HRESULT = enumerator_get_device;
        RegisterEndpointNotificationCallback(*mut c_void) -> HRESULT = enumerator_notification;
        UnregisterEndpointNotificationCallback(*mut c_void) -> HRESULT = enumerator_notification;
    }
}

extern "win64" fn enumerator_enum_audio_endpoints(
    this: *mut IMMDeviceEnumerator,
    data_flow: u32,
    dw_state_mask: u32,
    pp_devices: *mut *mut c_void,
) -> HRESULT {
    if !cleared(pp_devices) {
        return E_POINTER;
    }
    if data_flow > E_ALL {
        return E_INVALIDARG;
    }
    let endpoints = Endpoints {
        count: u32::from(
            (data_flow == E_RENDER || data_flow == E_ALL)
                && (dw_state_mask & DEVICE_STATE_ACTIVE) != 0,
        ),
        forced_backend: unsafe { (*this).inner },
    };
    title_out(
        pp_devices,
        IMMDeviceCollection::publish(endpoints).cast(),
    )
}

extern "win64" fn enumerator_get_default_audio_endpoint(
    this: *mut IMMDeviceEnumerator,
    data_flow: u32,
    role: u32,
    pp_endpoint: *mut *mut c_void,
) -> HRESULT {
    if !cleared(pp_endpoint) {
        return E_POINTER;
    }
    // ERole: eConsole (0), eMultimedia (1), eCommunications (2).
    if role > 2 || data_flow > E_CAPTURE {
        return E_INVALIDARG;
    }
    if data_flow == E_CAPTURE {
        return E_NOTFOUND;
    }
    title_out(pp_endpoint, new_device(unsafe { (*this).inner }))
}

extern "win64" fn enumerator_get_device(
    this: *mut IMMDeviceEnumerator,
    pwstr_id: *const u16,
    pp_device: *mut *mut c_void,
) -> HRESULT {
    if !cleared(pp_device) || pwstr_id.is_null() {
        return E_POINTER;
    }
    if unsafe { read_utf16_lossy(pwstr_id) } != DEFAULT_DEVICE_ID {
        return E_NOTFOUND;
    }
    title_out(pp_device, new_device(unsafe { (*this).inner }))
}

extern "win64" fn enumerator_notification(
    _this: *mut IMMDeviceEnumerator,
    p_client: *mut c_void,
) -> HRESULT {
    if p_client.is_null() {
        E_POINTER
    } else {
        S_OK
    }
}

interface! {
    IMMDeviceCollection: IMMDeviceCollectionVtbl = DEVICE_COLLECTION_VTBL
        (Endpoints; IID_IMMDEVICE_COLLECTION) {
        GetCount(*mut u32) -> HRESULT = collection_get_count;
        Item(u32, *mut *mut c_void) -> HRESULT = collection_item;
    }
}

pub struct Endpoints {
    count: u32,
    forced_backend: Option<SinkBackend>,
}

extern "win64" fn collection_get_count(
    this: *mut IMMDeviceCollection,
    pc_devices: *mut u32,
) -> HRESULT {
    title_out(pc_devices, unsafe { (*this).inner.count })
}

extern "win64" fn collection_item(
    this: *mut IMMDeviceCollection,
    n_device: u32,
    pp_device: *mut *mut c_void,
) -> HRESULT {
    if !cleared(pp_device) {
        return E_POINTER;
    }
    let endpoints = unsafe { &(*this).inner };
    if n_device >= endpoints.count {
        return E_INVALIDARG;
    }
    title_out(pp_device, new_device(endpoints.forced_backend))
}

interface! {
    IMMDevice: IMMDeviceVtbl = DEVICE_VTBL(Option<SinkBackend>; IID_IMMDEVICE) {
        Activate(*const Guid, u32, *mut c_void, *mut *mut c_void) -> HRESULT = device_activate;
        OpenPropertyStore(u32, *mut *mut c_void) -> HRESULT = device_open_property_store;
        GetId(*mut *mut u16) -> HRESULT = device_get_id;
        GetState(*mut u32) -> HRESULT = device_get_state;
    }
}

extern "win64" fn device_activate(
    this: *mut IMMDevice,
    iid: *const Guid,
    _dw_cls_ctx: u32,
    _p_activation_params: *mut c_void,
    pp_interface: *mut *mut c_void,
) -> HRESULT {
    if !cleared(pp_interface) {
        return E_POINTER;
    }
    let Some(requested) = title_in(iid) else {
        return E_POINTER;
    };
    match activate(requested, unsafe { (*this).inner }, "IMMDevice::Activate") {
        Ok(client) => title_out(pp_interface, client),
        Err(hr) => hr,
    }
}

extern "win64" fn device_open_property_store(
    _this: *mut IMMDevice,
    _stgm_access: u32,
    pp_properties: *mut *mut c_void,
) -> HRESULT {
    if pp_properties.is_null() {
        return E_POINTER;
    }
    title_out(
        pp_properties,
        IPropertyStore::publish(()).cast(),
    )
}

extern "win64" fn device_get_id(_this: *mut IMMDevice, ppstr_id: *mut *mut u16) -> HRESULT {
    if ppstr_id.is_null() {
        return E_POINTER;
    }
    let id = alloc_co_task_utf16(DEFAULT_DEVICE_ID);
    if id.is_null() {
        return E_OUTOFMEMORY;
    }
    title_out(ppstr_id, id)
}

extern "win64" fn device_get_state(_this: *mut IMMDevice, pdw_state: *mut u32) -> HRESULT {
    title_out(pdw_state, DEVICE_STATE_ACTIVE)
}

interface! {
    IPropertyStore: IPropertyStoreVtbl = PROPERTY_STORE_VTBL((); IID_IPROPERTY_STORE) {
        GetCount(*mut u32) -> HRESULT = propstore_get_count;
        GetAt(u32, *mut PropertyKey) -> HRESULT = propstore_get_at;
        GetValue(*const PropertyKey, *mut PropVariant) -> HRESULT = propstore_get_value;
        SetValue(*const PropertyKey, *const PropVariant) -> HRESULT = propstore_set_value;
        Commit() -> HRESULT = propstore_commit;
    }
}

const STORE_KEYS: &[PropertyKey] = &[
    PKEY_DEVICE_FRIENDLY_NAME,
    PKEY_DEVICE_INTERFACE_FRIENDLY_NAME,
    PKEY_AUDIO_ENGINE_DEVICE_FORMAT,
    PKEY_AUDIO_ENDPOINT_FORM_FACTOR,
];

extern "win64" fn propstore_get_count(_this: *mut IPropertyStore, c_props: *mut u32) -> HRESULT {
    title_out(c_props, STORE_KEYS.len() as u32)
}

extern "win64" fn propstore_get_at(
    _this: *mut IPropertyStore,
    i_prop: u32,
    p_key: *mut PropertyKey,
) -> HRESULT {
    if p_key.is_null() {
        return E_POINTER;
    }
    let Some(&key) = STORE_KEYS.get(i_prop as usize) else {
        return E_INVALIDARG;
    };
    title_out(p_key, key)
}

extern "win64" fn propstore_get_value(
    _this: *mut IPropertyStore,
    key: *const PropertyKey,
    pv: *mut PropVariant,
) -> HRESULT {
    if key.is_null() || pv.is_null() {
        return E_POINTER;
    }
    let k = unsafe { *key };
    let empty = PropVariant {
        vt: VT_EMPTY,
        reserved1: 0,
        reserved2: 0,
        reserved3: 0,
        data0: 0,
        data1: 0,
    };
    let value = if k == PKEY_DEVICE_FRIENDLY_NAME || k == PKEY_DEVICE_INTERFACE_FRIENDLY_NAME {
        let wide = alloc_co_task_utf16(DEFAULT_FRIENDLY_NAME);
        if wide.is_null() {
            return E_OUTOFMEMORY;
        }
        PropVariant {
            vt: VT_LPWSTR,
            data0: wide as usize as u64,
            ..empty
        }
    } else if k == PKEY_AUDIO_ENGINE_DEVICE_FORMAT {
        let fmt_ptr = alloc_mix_format();
        if fmt_ptr.is_null() {
            return E_OUTOFMEMORY;
        }
        // Windows x64 BLOB layout: `cbSize: u32` (+ 4 bytes pad) in data0,
        // `pBlobData: *mut u8` in data1.
        PropVariant {
            vt: VT_BLOB,
            data0: std::mem::size_of::<WaveFormatExtensible>() as u64,
            data1: fmt_ptr as usize as u64,
            ..empty
        }
    } else if k == PKEY_AUDIO_ENDPOINT_FORM_FACTOR {
        PropVariant { vt: VT_UI4, data0: u64::from(FORM_FACTOR_SPEAKERS), ..empty }
    } else {
        empty
    };
    title_out(pv, value)
}

extern "win64" fn propstore_set_value(
    _this: *mut IPropertyStore,
    _key: *const PropertyKey,
    _propvar: *const PropVariant,
) -> HRESULT {
    STG_E_ACCESSDENIED
}

extern "win64" fn propstore_commit(_this: *mut IPropertyStore) -> HRESULT {
    STG_E_ACCESSDENIED
}

struct ActiveStream {
    sink: AudioSink,
    format: ParsedFormat,
    event_callback: bool,
    event_handle: Option<usize>,
    staging: Vec<u8>,
    pending_frames: u32,
}

pub struct AudioClientCore {
    forced_backend: Option<SinkBackend>,
    stream: Mutex<Option<ActiveStream>>,
}

type Served<V> = Object<V, Arc<AudioClientCore>>;

fn with_stream<V: 'static>(
    this: *mut Served<V>,
    f: impl FnOnce(&mut ActiveStream) -> HRESULT,
) -> HRESULT {
    lock(&unsafe { &*this }.inner.stream)
        .as_mut()
        .map_or(AUDCLNT_E_NOT_INITIALIZED, f)
}

fn answer<V: 'static, A>(
    this: *mut Served<V>,
    out: *mut A,
    f: impl FnOnce(&ActiveStream) -> A,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    with_stream(this, |stream| title_out(out, f(stream)))
}

interface! {
    IAudioClient: IAudioClient3Vtbl = AUDIO_CLIENT_VTBL
        (Arc<AudioClientCore>; IID_IAUDIO_CLIENT, IID_IAUDIO_CLIENT2, IID_IAUDIO_CLIENT3) {
        // IAudioClient (3..14)
        Initialize(u32, u32, i64, i64, *const WaveFormatEx, *const Guid) -> HRESULT = client_initialize;
        GetBufferSize(*mut u32) -> HRESULT = client_get_buffer_size;
        GetStreamLatency(*mut i64) -> HRESULT = client_get_stream_latency;
        GetCurrentPadding(*mut u32) -> HRESULT = client_get_current_padding;
        IsFormatSupported(u32, *const WaveFormatEx, *mut *mut WaveFormatEx) -> HRESULT
            = client_is_format_supported;
        GetMixFormat(*mut *mut WaveFormatEx) -> HRESULT = client_get_mix_format;
        GetDevicePeriod(*mut i64, *mut i64) -> HRESULT = client_get_device_period;
        Start() -> HRESULT = client_start;
        Stop() -> HRESULT = client_stop;
        Reset() -> HRESULT = client_reset;
        SetEventHandle(*mut c_void) -> HRESULT = client_set_event_handle;
        GetService(*const Guid, *mut *mut c_void) -> HRESULT = client_get_service;
        // IAudioClient2 (15..17)
        IsOffloadCapable(u32, *mut i32) -> HRESULT = client_is_offload_capable;
        SetClientProperties(*const c_void) -> HRESULT = client_set_client_properties;
        GetBufferSizeLimits(*const WaveFormatEx, i32, *mut i64, *mut i64) -> HRESULT
            = client_get_buffer_size_limits;
        // IAudioClient3 (18..20)
        GetSharedModeEnginePeriod(*const WaveFormatEx, *mut u32, *mut u32, *mut u32, *mut u32) -> HRESULT
            = client_get_shared_mode_engine_period;
        GetCurrentSharedModeEnginePeriod(*mut *mut WaveFormatEx, *mut u32) -> HRESULT
            = client_get_current_shared_mode_engine_period;
        InitializeSharedAudioStream(u32, u32, *const WaveFormatEx, *const Guid) -> HRESULT
            = client_initialize_shared_audio_stream;
    }
}

fn new_audio_client(forced_backend: Option<SinkBackend>) -> *mut IAudioClient {
    IAudioClient::publish(Arc::new(AudioClientCore {
        forced_backend,
        stream: Mutex::new(None),
    }))
}

fn default_period_frames(sample_rate: u32) -> u32 {
    hns_to_frames(DEFAULT_DEVICE_PERIOD_HNS, sample_rate).max(64)
}

fn min_period_frames(sample_rate: u32) -> u32 {
    hns_to_frames(MIN_DEVICE_PERIOD_HNS, sample_rate).max(32)
}

fn accepted_format(p_format: *const WaveFormatEx) -> Result<ParsedFormat, HRESULT> {
    parse_wave_format(p_format).inspect_err(|_| super::census::wasapi_refused())
}

extern "win64" fn client_initialize(
    this: *mut IAudioClient,
    share_mode: u32,
    stream_flags: u32,
    hns_buffer_duration: i64,
    hns_periodicity: i64,
    p_format: *const WaveFormatEx,
    _audio_session_guid: *const Guid,
) -> HRESULT {
    initialize_with_source(
        this,
        share_mode,
        stream_flags,
        hns_buffer_duration,
        hns_periodicity,
        p_format,
        "wasapi",
    )
}

pub(super) fn initialize_with_source(
    this: *mut IAudioClient,
    share_mode: u32,
    stream_flags: u32,
    hns_buffer_duration: i64,
    hns_periodicity: i64,
    p_format: *const WaveFormatEx,
    source: &'static str,
) -> HRESULT {
    if share_mode != AUDCLNT_SHAREMODE_SHARED && share_mode != AUDCLNT_SHAREMODE_EXCLUSIVE {
        return E_INVALIDARG;
    }
    match accepted_format(p_format) {
        Ok(format) => initialize(
            this,
            share_mode,
            stream_flags,
            hns_buffer_duration,
            hns_periodicity,
            format,
            source,
        ),
        Err(hr) => hr,
    }
}

fn initialize(
    this: *mut IAudioClient,
    share_mode: u32,
    stream_flags: u32,
    hns_buffer_duration: i64,
    hns_periodicity: i64,
    format: ParsedFormat,
    source: &'static str,
) -> HRESULT {
    let core = unsafe { &(*this).inner };
    let mut guard = lock(&core.stream);
    if guard.is_some() {
        return AUDCLNT_E_ALREADY_INITIALIZED;
    }

    let period_frames = if hns_periodicity > 0 {
        hns_to_frames(hns_periodicity, format.sample_rate)
            .max(min_period_frames(format.sample_rate))
    } else {
        default_period_frames(format.sample_rate)
    };
    let requested_buffer = if hns_buffer_duration > 0 {
        hns_to_frames(hns_buffer_duration, format.sample_rate)
    } else {
        period_frames.saturating_mul(4)
    };
    let buffer_frames = requested_buffer.max(period_frames.saturating_mul(2));

    let spec = AudioSpec {
        sample_rate: format.sample_rate,
        channels: format.channels,
        channel_mask: format.channel_mask,
        format: format.encoding.sink_format(),
        period_frames,
        buffer_frames,
        reserve_frames: super::sink::reserve_frames(format.sample_rate) as u32,
    };

    let sink = match AudioSink::open_with(spec, core.forced_backend, source) {
        Ok(s) => s,
        Err(err) => {
            tracing::error!(
                source = %source,
                callers = %super::sink::sink_callers(),
                "wasapi: failed to open audio sink: {err}"
            );
            return E_FAIL;
        }
    };

    super::census::wasapi_open(super::census::wasapi_format(
        format.encoding as u64 + 1,
        format.channels,
        format.sample_rate,
        share_mode == AUDCLNT_SHAREMODE_EXCLUSIVE,
    ));
    let event_callback = (stream_flags & AUDCLNT_STREAMFLAGS_EVENTCALLBACK) != 0;
    *guard = Some(ActiveStream {
        sink,
        format,
        event_callback,
        event_handle: None,
        staging: Vec::new(),
        pending_frames: 0,
    });
    S_OK
}

extern "win64" fn client_get_buffer_size(
    this: *mut IAudioClient,
    p_num_buffer_frames: *mut u32,
) -> HRESULT {
    answer(this, p_num_buffer_frames, |stream| {
        stream.sink.spec().buffer_frames
    })
}

extern "win64" fn client_get_stream_latency(
    this: *mut IAudioClient,
    phns_latency: *mut i64,
) -> HRESULT {
    answer(this, phns_latency, |stream| {
        let spec = stream.sink.spec();
        frames_to_hns(spec.period_frames, spec.sample_rate)
    })
}

extern "win64" fn client_get_current_padding(
    this: *mut IAudioClient,
    p_num_padding_frames: *mut u32,
) -> HRESULT {
    answer(this, p_num_padding_frames, |stream| {
        stream.sink.padding_frames()
    })
}

extern "win64" fn client_is_format_supported(
    _this: *mut IAudioClient,
    share_mode: u32,
    p_format: *const WaveFormatEx,
    pp_closest_match: *mut *mut WaveFormatEx,
) -> HRESULT {
    title_out(pp_closest_match, ptr::null_mut());
    if share_mode != AUDCLNT_SHAREMODE_SHARED && share_mode != AUDCLNT_SHAREMODE_EXCLUSIVE {
        return E_INVALIDARG;
    }
    if p_format.is_null() {
        return E_POINTER;
    }
    if share_mode == AUDCLNT_SHAREMODE_SHARED && pp_closest_match.is_null() {
        return E_POINTER;
    }
    match parse_wave_format(p_format) {
        Ok(_) => S_OK,
        Err(_) if share_mode == AUDCLNT_SHAREMODE_SHARED => {
            let closest = alloc_mix_format();
            if closest.is_null() {
                return E_OUTOFMEMORY;
            }
            title_out(pp_closest_match, closest);
            S_FALSE
        }
        Err(hr) => hr,
    }
}

extern "win64" fn client_get_mix_format(
    _this: *mut IAudioClient,
    pp_device_format: *mut *mut WaveFormatEx,
) -> HRESULT {
    if pp_device_format.is_null() {
        return E_POINTER;
    }
    let fmt = alloc_mix_format();
    if fmt.is_null() {
        return E_OUTOFMEMORY;
    }
    title_out(pp_device_format, fmt)
}

extern "win64" fn client_get_device_period(
    _this: *mut IAudioClient,
    phns_default_device_period: *mut i64,
    phns_minimum_device_period: *mut i64,
) -> HRESULT {
    if phns_default_device_period.is_null() && phns_minimum_device_period.is_null() {
        return E_POINTER;
    }
    title_out(phns_default_device_period, DEFAULT_DEVICE_PERIOD_HNS);
    title_out(phns_minimum_device_period, MIN_DEVICE_PERIOD_HNS);
    S_OK
}

extern "win64" fn client_start(this: *mut IAudioClient) -> HRESULT {
    with_stream(this, |stream| {
        if stream.sink.is_running() {
            return AUDCLNT_E_NOT_STOPPED;
        }
        if stream.event_callback && stream.event_handle.is_none() {
            return AUDCLNT_E_EVENTHANDLE_NOT_SET;
        }
        stream.sink.start();
        S_OK
    })
}

extern "win64" fn client_stop(this: *mut IAudioClient) -> HRESULT {
    with_stream(this, |stream| {
        stream.sink.stop();
        S_OK
    })
}

extern "win64" fn client_reset(this: *mut IAudioClient) -> HRESULT {
    with_stream(this, |stream| {
        if stream.sink.is_running() {
            return AUDCLNT_E_NOT_STOPPED;
        }
        stream.pending_frames = 0;
        stream.sink.reset();
        S_OK
    })
}

extern "win64" fn client_set_event_handle(
    this: *mut IAudioClient,
    event_handle: *mut c_void,
) -> HRESULT {
    if event_handle.is_null() {
        return E_INVALIDARG;
    }
    let raw_handle = event_handle as usize;
    with_stream(this, |stream| {
        if !stream.event_callback {
            return AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED;
        }
        stream.event_handle = Some(raw_handle);
        stream.sink.set_period_callback(Some(Arc::new(move || {
            let _ = pengvin_win32::sync::SetEvent(raw_handle as *mut c_void);
        })));
        S_OK
    })
}

extern "win64" fn client_get_service(
    this: *mut IAudioClient,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !cleared(ppv) {
        return E_POINTER;
    }
    let Some(iid) = title_in(riid) else {
        return E_POINTER;
    };
    let core = unsafe { &(*this).inner };
    if lock(&core.stream).is_none() {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    let core = Arc::clone(core);
    let service: *mut c_void = if iid == IID_IAUDIO_RENDER_CLIENT {
        IAudioRenderClient::publish(core).cast()
    } else if iid == IID_IAUDIO_CLOCK || iid == IID_IAUDIO_CLOCK2 {
        IAudioClock::publish_for(core, iid)
    } else if iid == IID_ISIMPLE_AUDIO_VOLUME {
        ISimpleAudioVolume::publish(core).cast()
    } else {
        refused("IAudioClient::GetService", &iid);
        return E_NOINTERFACE;
    };
    title_out(ppv, service)
}

extern "win64" fn client_is_offload_capable(
    _this: *mut IAudioClient,
    _category: u32,
    pb_offload_capable: *mut i32,
) -> HRESULT {
    title_out(pb_offload_capable, 0)
}

extern "win64" fn client_set_client_properties(
    _this: *mut IAudioClient,
    p_properties: *const c_void,
) -> HRESULT {
    if p_properties.is_null() {
        return E_POINTER;
    }
    S_OK
}

extern "win64" fn client_get_buffer_size_limits(
    _this: *mut IAudioClient,
    p_format: *const WaveFormatEx,
    _b_event_driven: i32,
    phns_min: *mut i64,
    phns_max: *mut i64,
) -> HRESULT {
    if phns_min.is_null() || phns_max.is_null() {
        return E_POINTER;
    }
    if let Err(hr) = parse_wave_format(p_format) {
        return hr;
    }
    title_out(phns_min, MIN_DEVICE_PERIOD_HNS);
    title_out(phns_max, MAX_BUFFER_DURATION_HNS)
}

extern "win64" fn client_get_shared_mode_engine_period(
    _this: *mut IAudioClient,
    p_format: *const WaveFormatEx,
    p_default: *mut u32,
    p_fundamental: *mut u32,
    p_min: *mut u32,
    p_max: *mut u32,
) -> HRESULT {
    if p_default.is_null() || p_fundamental.is_null() || p_min.is_null() || p_max.is_null() {
        return E_POINTER;
    }
    let rate = match parse_wave_format(p_format) {
        Ok(f) => f.sample_rate,
        Err(hr) => return hr,
    };
    title_out(p_default, default_period_frames(rate));
    title_out(p_fundamental, min_period_frames(rate));
    title_out(p_min, min_period_frames(rate));
    title_out(p_max, hns_to_frames(MAX_BUFFER_DURATION_HNS, rate))
}

extern "win64" fn client_get_current_shared_mode_engine_period(
    this: *mut IAudioClient,
    pp_format: *mut *mut WaveFormatEx,
    p_current_period_in_frames: *mut u32,
) -> HRESULT {
    if pp_format.is_null() || p_current_period_in_frames.is_null() {
        return E_POINTER;
    }
    let fmt = alloc_mix_format();
    if fmt.is_null() {
        return E_OUTOFMEMORY;
    }
    let period = lock(&unsafe { &*this }.inner.stream).as_ref().map_or_else(
        || hns_to_frames(DEFAULT_DEVICE_PERIOD_HNS, DEFAULT_SAMPLE_RATE),
        |s| s.sink.spec().period_frames,
    );
    title_out(pp_format, fmt);
    title_out(p_current_period_in_frames, period)
}

extern "win64" fn client_initialize_shared_audio_stream(
    this: *mut IAudioClient,
    stream_flags: u32,
    period_in_frames: u32,
    p_format: *const WaveFormatEx,
    _audio_session_guid: *const Guid,
) -> HRESULT {
    let format = match accepted_format(p_format) {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    let hns_period = if period_in_frames > 0 {
        frames_to_hns(period_in_frames, format.sample_rate)
    } else {
        DEFAULT_DEVICE_PERIOD_HNS
    };
    initialize(
        this,
        AUDCLNT_SHAREMODE_SHARED,
        stream_flags,
        hns_period.saturating_mul(2),
        hns_period,
        format,
        "wasapi-shared",
    )
}

interface! {
    IAudioRenderClient: IAudioRenderClientVtbl = RENDER_CLIENT_VTBL
        (Arc<AudioClientCore>; IID_IAUDIO_RENDER_CLIENT) {
        GetBuffer(u32, *mut *mut u8) -> HRESULT = render_get_buffer;
        ReleaseBuffer(u32, u32) -> HRESULT = render_release_buffer;
    }
}

/// Nice value for the thread that answers `GetBuffer` (the title's audio pump) while the native
/// PipeWire stream is active. Its answers are the producer's timing, so it runs ahead of the game.
const PUMP_NICE: i32 = -10;

thread_local! {
    static PUMP_NICE_SET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn pump_priority() {
    if !super::sink::pw_native::native_active() {
        return;
    }
    PUMP_NICE_SET.with(|set| {
        if set.get() {
            return;
        }
        set.set(true);
        let tid = pengvin_linux::sys::tid();
        pengvin_linux::thread::prefer_latency();
        // Above the game's other threads, so a busy frame (20 fps and under) does not leave the
        // device short. Most sessions may not raise a nice value themselves (`RLIMIT_NICE`):
        // RealtimeKit is asked then, from a thread of its own, since the system bus can take up to
        // a second to answer and the pump is the title's audio timing; rtkit takes the pump's tid.
        if let Err(error) = pengvin_linux::sys::set_priority(tid, PUMP_NICE) {
            let ask = move || match super::rtkit::make_thread_high_priority(tid, PUMP_NICE) {
                Ok(()) => tracing::info!(nice = PUMP_NICE, tid, "audio pump: priority raised through RealtimeKit"),
                Err(rtkit) => tracing::warn!(
                    nice = PUMP_NICE,
                    %error,
                    %rtkit,
                    "audio pump: could not raise its priority, itself or through RealtimeKit"
                ),
            };
            if let Err(spawn) = std::thread::Builder::new().name("pengvin-rtkit".into()).spawn(ask) {
                tracing::warn!(nice = PUMP_NICE, %spawn, "audio pump: could not ask RealtimeKit for its priority");
            }
        }
        pengvin_win32::time::mark_pump_thread();
    });
}

extern "win64" fn render_get_buffer(
    this: *mut IAudioRenderClient,
    num_frames_requested: u32,
    pp_data: *mut *mut u8,
) -> HRESULT {
    pump_priority();
    if !cleared(pp_data) {
        return E_POINTER;
    }
    with_stream(this, |stream| {
        if stream.pending_frames != 0 {
            return AUDCLNT_E_OUT_OF_ORDER;
        }
        if num_frames_requested == 0 {
            return S_OK;
        }
        if num_frames_requested > stream.sink.available_write_frames() {
            return AUDCLNT_E_BUFFER_TOO_LARGE;
        }
        stream.staging.clear();
        stream
            .staging
            .resize(num_frames_requested as usize * stream.format.block_align, 0);
        stream.pending_frames = num_frames_requested;
        title_out(pp_data, stream.staging.as_mut_ptr())
    })
}

fn decoded<const N: usize, S>(raw: &[u8], sample: impl Fn([u8; N]) -> S) -> Vec<S> {
    raw.as_chunks::<N>()
        .0
        .iter()
        .map(|&bytes| sample(bytes))
        .collect()
}

extern "win64" fn render_release_buffer(
    this: *mut IAudioRenderClient,
    num_frames_written: u32,
    dw_flags: u32,
) -> HRESULT {
    with_stream(this, |stream| {
        if num_frames_written == 0 {
            stream.pending_frames = 0;
            return S_OK;
        }
        if stream.pending_frames == 0 {
            return AUDCLNT_E_OUT_OF_ORDER;
        }
        if num_frames_written > stream.pending_frames {
            return AUDCLNT_E_INVALID_SIZE;
        }
        let frames = num_frames_written as usize;
        let raw = &stream.staging[..frames * stream.format.block_align];
        let sink = &stream.sink;
        let _ = match stream.format.encoding {
            _ if dw_flags & AUDCLNT_BUFFERFLAGS_SILENT != 0 => {
                sink.write_f32(&vec![0.0; frames * usize::from(stream.format.channels)])
            }
            ClientSampleEncoding::I16 => sink.write_i16(&decoded(raw, i16::from_le_bytes)),
            ClientSampleEncoding::F32 => sink.write_f32(&decoded(raw, f32::from_le_bytes)),
            ClientSampleEncoding::I24 => sink.write_f32(&decoded(raw, |[a, b, c]: [u8; 3]| {
                ((i32::from_le_bytes([0, a, b, c]) >> 8) as f32 / 8_388_608.0).clamp(-1.0, 1.0)
            })),
            ClientSampleEncoding::I32 => sink.write_f32(&decoded(raw, |bytes: [u8; 4]| {
                (f64::from(i32::from_le_bytes(bytes)) / 2_147_483_648.0).clamp(-1.0, 1.0) as f32
            })),
        };
        stream.pending_frames = 0;
        S_OK
    })
}

#[repr(C)]
pub struct IAudioClockVtbl {
    pub QueryInterface:
        extern "win64" fn(*mut IAudioClock, *const Guid, *mut *mut c_void) -> HRESULT,
    pub AddRef: extern "win64" fn(*mut IAudioClock) -> u32,
    pub Release: extern "win64" fn(*mut IAudioClock) -> u32,
    pub GetFrequency: extern "win64" fn(*mut IAudioClock, *mut u64) -> HRESULT,
    pub GetPosition: extern "win64" fn(*mut IAudioClock, *mut u64, *mut u64) -> HRESULT,
    pub GetCharacteristics: extern "win64" fn(*mut IAudioClock, *mut u32) -> HRESULT,
}

#[repr(C)]
pub struct IAudioClock2Vtbl {
    pub QueryInterface:
        extern "win64" fn(*mut IAudioClock2, *const Guid, *mut *mut c_void) -> HRESULT,
    pub AddRef: extern "win64" fn(*mut IAudioClock2) -> u32,
    pub Release: extern "win64" fn(*mut IAudioClock2) -> u32,
    pub GetDevicePosition: extern "win64" fn(*mut IAudioClock2, *mut u64, *mut u64) -> HRESULT,
}

#[repr(C)]
pub struct IAudioClock2 {
    pub vtable: &'static IAudioClock2Vtbl,
}

#[repr(C)]
pub struct IAudioClock {
    pub vtable: &'static IAudioClockVtbl,
    pub clock2: IAudioClock2,
    refs: AtomicU32,
    inner: Arc<AudioClientCore>,
}

static AUDIO_CLOCK_VTBL: IAudioClockVtbl = IAudioClockVtbl {
    QueryInterface: clock_query_interface,
    AddRef: clock_add_ref,
    Release: clock_release,
    GetFrequency: clock_get_frequency,
    GetPosition: clock_get_position,
    GetCharacteristics: clock_get_characteristics,
};

static AUDIO_CLOCK2_VTBL: IAudioClock2Vtbl = IAudioClock2Vtbl {
    QueryInterface: clock2_query_interface,
    AddRef: clock2_add_ref,
    Release: clock2_release,
    GetDevicePosition: clock2_get_device_position,
};

impl IAudioClock {
    fn publish_for(inner: Arc<AudioClientCore>, iid: Guid) -> *mut c_void {
        let obj = Box::into_raw(Box::new(Self {
            vtable: &AUDIO_CLOCK_VTBL,
            clock2: IAudioClock2 {
                vtable: &AUDIO_CLOCK2_VTBL,
            },
            refs: AtomicU32::new(1),
            inner,
        }));
        if iid == IID_IAUDIO_CLOCK2 {
            // SAFETY: `obj` was just allocated as a live `IAudioClock`.
            unsafe { clock2_from_clock(obj) }.cast()
        } else {
            obj.cast()
        }
    }
}

#[inline]
unsafe fn clock2_from_clock(this: *mut IAudioClock) -> *mut IAudioClock2 {
    // SAFETY: `clock2` is a field of `IAudioClock`; byte offset preserves allocation provenance.
    unsafe {
        this.cast::<u8>()
            .add(std::mem::offset_of!(IAudioClock, clock2))
            .cast()
    }
}

#[inline]
unsafe fn clock_from_clock2(this: *mut IAudioClock2) -> *mut IAudioClock {
    // SAFETY: `this` points to the embedded `clock2` subobject of a live `IAudioClock`.
    unsafe {
        this.cast::<u8>()
            .sub(std::mem::offset_of!(IAudioClock, clock2))
            .cast()
    }
}

extern "win64" fn clock_query_interface(
    this: *mut IAudioClock,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !cleared(ppv) {
        return E_POINTER;
    }
    let Some(iid) = title_in(riid) else {
        return E_POINTER;
    };
    if iid == IID_IUNKNOWN || iid == IID_IAUDIO_CLOCK {
        clock_add_ref(this);
        title_out(ppv, this.cast())
    } else if iid == IID_IAUDIO_CLOCK2 {
        clock_add_ref(this);
        // SAFETY: `this` is a live `IAudioClock`.
        title_out(ppv, unsafe { clock2_from_clock(this) }.cast())
    } else {
        refused("IAudioClock::QueryInterface", &iid);
        E_NOINTERFACE
    }
}

extern "win64" fn clock_add_ref(this: *mut IAudioClock) -> u32 {
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "win64" fn clock_release(this: *mut IAudioClock) -> u32 {
    let prev = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(unsafe { Box::from_raw(this) });
    }
    prev - 1
}

extern "win64" fn clock2_query_interface(
    this: *mut IAudioClock2,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    clock_query_interface(unsafe { clock_from_clock2(this) }, riid, ppv)
}

extern "win64" fn clock2_add_ref(this: *mut IAudioClock2) -> u32 {
    clock_add_ref(unsafe { clock_from_clock2(this) })
}

extern "win64" fn clock2_release(this: *mut IAudioClock2) -> u32 {
    clock_release(unsafe { clock_from_clock2(this) })
}

extern "win64" fn clock2_get_device_position(
    this: *mut IAudioClock2,
    pu64_device_position: *mut u64,
    pu64_qpc_position: *mut u64,
) -> HRESULT {
    clock_get_position(
        unsafe { clock_from_clock2(this) },
        pu64_device_position,
        pu64_qpc_position,
    )
}

extern "win64" fn clock_get_frequency(this: *mut IAudioClock, pu64_frequency: *mut u64) -> HRESULT {
    if pu64_frequency.is_null() {
        return E_POINTER;
    }
    lock(&unsafe { &*this }.inner.stream)
        .as_ref()
        .map_or(AUDCLNT_E_NOT_INITIALIZED, |stream| {
            title_out(pu64_frequency, u64::from(stream.sink.spec().sample_rate))
        })
}

extern "win64" fn clock_get_position(
    this: *mut IAudioClock,
    pu64_position: *mut u64,
    pu64_qpc_position: *mut u64,
) -> HRESULT {
    if pu64_position.is_null() {
        return E_POINTER;
    }
    lock(&unsafe { &*this }.inner.stream)
        .as_ref()
        .map_or(AUDCLNT_E_NOT_INITIALIZED, |stream| {
            let played = stream.sink.stats().frames_played;
            if !pu64_qpc_position.is_null() {
                title_out(pu64_qpc_position, monotonic_qpc_100ns());
            }
            title_out(pu64_position, played)
        })
}

extern "win64" fn clock_get_characteristics(
    _this: *mut IAudioClock,
    pdw_characteristics: *mut u32,
) -> HRESULT {
    title_out(pdw_characteristics, AUDIOCLOCK_CHARACTERISTIC_FIXED_FREQ)
}

interface! {
    ISimpleAudioVolume: ISimpleAudioVolumeVtbl = SIMPLE_VOLUME_VTBL
        (Arc<AudioClientCore>; IID_ISIMPLE_AUDIO_VOLUME) {
        SetMasterVolume(f32, *const Guid) -> HRESULT = volume_set_master;
        GetMasterVolume(*mut f32) -> HRESULT = volume_get_master;
        SetMute(i32, *const Guid) -> HRESULT = volume_set_mute;
        GetMute(*mut i32) -> HRESULT = volume_get_mute;
    }
}

extern "win64" fn volume_set_master(
    this: *mut ISimpleAudioVolume,
    f_level: f32,
    _event_context: *const Guid,
) -> HRESULT {
    if !f_level.is_finite() || !(0.0..=1.0).contains(&f_level) {
        return E_INVALIDARG;
    }
    with_stream(this, |stream| {
        stream.sink.set_volume(f_level);
        S_OK
    })
}

extern "win64" fn volume_get_master(this: *mut ISimpleAudioVolume, pf_level: *mut f32) -> HRESULT {
    answer(this, pf_level, |stream| stream.sink.volume())
}

extern "win64" fn volume_set_mute(
    this: *mut ISimpleAudioVolume,
    b_mute: i32,
    _event_context: *const Guid,
) -> HRESULT {
    with_stream(this, |stream| {
        stream.sink.set_muted(b_mute != 0);
        S_OK
    })
}

extern "win64" fn volume_get_mute(this: *mut ISimpleAudioVolume, pb_mute: *mut i32) -> HRESULT {
    answer(this, pb_mute, |stream| i32::from(stream.sink.is_muted()))
}

interface! {
    IActivateAudioInterfaceAsyncOperation: IActivateAudioInterfaceAsyncOperationVtbl = ACTIVATE_OP_VTBL
        (Activation; IID_IACTIVATE_AUDIO_INTERFACE_ASYNC_OPERATION) {
        GetActivateResult(*mut HRESULT, *mut *mut c_void) -> HRESULT = activate_op_get_result;
    }
}

pub struct Activation(Result<*mut c_void, HRESULT>);

impl Drop for Activation {
    fn drop(&mut self) {
        if let Ok(client) = self.0 {
            com_release(client);
        }
    }
}

extern "win64" fn activate_op_get_result(
    this: *mut IActivateAudioInterfaceAsyncOperation,
    activate_result: *mut HRESULT,
    activated_interface: *mut *mut c_void,
) -> HRESULT {
    if activate_result.is_null() || activated_interface.is_null() {
        return E_POINTER;
    }
    let (result, interface) = match unsafe { (*this).inner.0 } {
        Ok(client) => {
            com_add_ref(client);
            (S_OK, client)
        }
        Err(hr) => (hr, ptr::null_mut()),
    };
    title_out(activate_result, result);
    title_out(activated_interface, interface)
}

#[repr(C)]
struct IActivateAudioInterfaceCompletionHandlerVtbl {
    _query_interface: usize,
    _add_ref: usize,
    _release: usize,
    activate_completed: extern "win64" fn(*mut c_void, *mut IActivateAudioInterfaceAsyncOperation) -> HRESULT,
}

#[repr(C)]
struct IActivateAudioInterfaceCompletionHandler {
    vtable: *const IActivateAudioInterfaceCompletionHandlerVtbl,
}

/// # Safety
///
/// `riid` is null or a readable `Guid`; `completion_handler` is null or a live
/// `IActivateAudioInterfaceCompletionHandler`; `activation_operation` is null or valid to write
/// a pointer.
unsafe fn activate_audio_interface_async_impl(
    forced_backend: Option<SinkBackend>,
    _device_interface_path: *const u16,
    riid: *const Guid,
    _activation_params: *mut c_void,
    completion_handler: *mut c_void,
    activation_operation: *mut *mut c_void,
) -> HRESULT {
    if !cleared(activation_operation) || completion_handler.is_null() {
        return E_POINTER;
    }
    let Some(requested) = title_in(riid) else {
        return E_POINTER;
    };
    let result = activate(requested, forced_backend, "ActivateAudioInterfaceAsync");
    let op = IActivateAudioInterfaceAsyncOperation::publish(Activation(result));
    title_out(activation_operation, op.cast());

    let handler = completion_handler.cast::<IActivateAudioInterfaceCompletionHandler>();
    // SAFETY: valid COM completion handler with `ActivateCompleted` at slot 3.
    let vtbl = unsafe { (*handler).vtable };
    if !vtbl.is_null() {
        let _ = unsafe { ((*vtbl).activate_completed)(completion_handler, op) };
    }
    S_OK
}

/// # Safety
///
/// `riid` is null or a readable `Guid`; `completion_handler` is null or a live
/// `IActivateAudioInterfaceCompletionHandler`; `activation_operation` is null or valid to write
/// a pointer.
pub unsafe extern "win64" fn activate_audio_interface_async(
    device_interface_path: *const u16,
    riid: *const Guid,
    activation_params: *mut c_void,
    completion_handler: *mut c_void,
    activation_operation: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the caller's pointers, passed on unchanged.
    unsafe {
        activate_audio_interface_async_impl(
            None,
            device_interface_path,
            riid,
            activation_params,
            completion_handler,
            activation_operation,
        )
    }
}

/// # Safety
///
/// `riid` is null or a readable `Guid`; `ppv` is null or valid to write a pointer.
pub unsafe fn create_mm_device_enumerator_with_backend(
    forced_backend: Option<SinkBackend>,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !cleared(ppv) {
        return E_POINTER;
    }
    let Some(iid) = title_in(riid) else {
        return E_POINTER;
    };
    if iid != IID_IUNKNOWN && !IMMDeviceEnumeratorVtbl::IDS.contains(&iid) {
        refused("CoCreateInstance(MMDeviceEnumerator)", &iid);
        return E_NOINTERFACE;
    }
    title_out(
        ppv,
        IMMDeviceEnumerator::publish(forced_backend).cast(),
    )
}

/// # Safety
///
/// `rclsid` and `riid` are each null or a readable `Guid`; `ppv` is null or valid to write a
/// pointer.
pub unsafe extern "win64" fn create_mm_device_enumerator(
    rclsid: *const Guid,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if rclsid.is_null() {
        return E_POINTER;
    }
    if unsafe { *rclsid } != CLSID_MMDEVICE_ENUMERATOR {
        return E_NOTIMPL;
    }
    // SAFETY: the caller's pointers, passed on unchanged.
    unsafe { create_mm_device_enumerator_with_backend(None, riid, ppv) }
}

pub fn register() {
    unsafe {
        register_class_factory(CLSID_MMDEVICE_ENUMERATOR, create_mm_device_enumerator);
        register_activate_audio_interface_async(activate_audio_interface_async);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_null_enumerator() -> *mut IMMDeviceEnumerator {
        let mut raw = ptr::null_mut();
        // SAFETY: static ids, a local out slot and, where taken, a live local handler.
        assert_eq!(
            unsafe {
                create_mm_device_enumerator_with_backend(
                    Some(SinkBackend::Null),
                    &IID_IMMDEVICE_ENUMERATOR,
                    &mut raw
                )
            },
            S_OK
        );
        assert!(!raw.is_null());
        raw.cast()
    }

    fn activate_null_client() -> (*mut IMMDeviceEnumerator, *mut IMMDevice, *mut IAudioClient) {
        let enumerator = create_null_enumerator();
        let mut dev_raw = ptr::null_mut();
        unsafe {
            assert_eq!(
                ((*enumerator).vtable.GetDefaultAudioEndpoint)(
                    enumerator,
                    E_RENDER,
                    0,
                    &mut dev_raw
                ),
                S_OK
            );
        }
        let dev = dev_raw.cast::<IMMDevice>();
        let mut client_raw = ptr::null_mut();
        unsafe {
            assert_eq!(
                ((*dev).vtable.Activate)(
                    dev,
                    &IID_IAUDIO_CLIENT,
                    0x17,
                    ptr::null_mut(),
                    &mut client_raw
                ),
                S_OK
            );
        }
        (enumerator, dev, client_raw.cast())
    }

    #[test]
    fn event_driven_wasapi_render_loop_with_n04_event_handle() {
        let (enumerator, dev, client) = activate_null_client();
        unsafe {
            let vtbl = (*client).vtable;
            let mut mix_ptr = ptr::null_mut();
            assert_eq!((vtbl.GetMixFormat)(client, &mut mix_ptr), S_OK);
            assert!(!mix_ptr.is_null());
            let mix = ptr::read_unaligned(mix_ptr);
            assert_eq!({ mix.nSamplesPerSec }, 48_000);
            assert_eq!({ mix.nChannels }, 2);
            assert_eq!({ mix.wBitsPerSample }, 32);

            let mut closest = ptr::null_mut();
            assert_eq!(
                (vtbl.IsFormatSupported)(
                    client,
                    AUDCLNT_SHAREMODE_SHARED,
                    mix_ptr,
                    &mut closest
                ),
                S_OK
            );
            assert!(closest.is_null());

            assert_eq!(
                (vtbl.Initialize)(
                    client,
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    400_000,
                    100_000,
                    mix_ptr,
                    ptr::null()
                ),
                S_OK
            );
            assert_eq!(
                (vtbl.Initialize)(
                    client,
                    AUDCLNT_SHAREMODE_SHARED,
                    0,
                    400_000,
                    0,
                    mix_ptr,
                    ptr::null()
                ),
                AUDCLNT_E_ALREADY_INITIALIZED
            );
            libc::free(mix_ptr.cast());

            let mut buf_frames = 0;
            assert_eq!((vtbl.GetBufferSize)(client, &mut buf_frames), S_OK);
            assert_eq!(buf_frames, 1920);

            assert_eq!((vtbl.Start)(client), AUDCLNT_E_EVENTHANDLE_NOT_SET);

            let event = pengvin_win32::sync::CreateEventW(ptr::null_mut(), 0, 0, ptr::null());
            assert!(!event.is_null());
            assert_eq!((vtbl.SetEventHandle)(client, event), S_OK);

            let mut render_raw = ptr::null_mut();
            assert_eq!(
                (vtbl.GetService)(client, &IID_IAUDIO_RENDER_CLIENT, &mut render_raw),
                S_OK
            );
            let render = render_raw.cast::<IAudioRenderClient>();

            let mut clock_raw = ptr::null_mut();
            assert_eq!(
                (vtbl.GetService)(client, &IID_IAUDIO_CLOCK, &mut clock_raw),
                S_OK
            );
            let clock = clock_raw.cast::<IAudioClock>();

            let mut vol_raw = ptr::null_mut();
            assert_eq!(
                (vtbl.GetService)(client, &IID_ISIMPLE_AUDIO_VOLUME, &mut vol_raw),
                S_OK
            );
            let vol = vol_raw.cast::<ISimpleAudioVolume>();

            assert_eq!(
                ((*vol).vtable.SetMasterVolume)(vol, 1.5, ptr::null()),
                E_INVALIDARG
            );
            assert_eq!(
                ((*vol).vtable.SetMasterVolume)(vol, 0.5, ptr::null()),
                S_OK
            );
            let mut level = 0.0;
            assert_eq!(((*vol).vtable.GetMasterVolume)(vol, &mut level), S_OK);
            assert!((level - 0.5).abs() < 1e-6);

            assert_eq!((vtbl.Start)(client), S_OK);
            assert_eq!((vtbl.Start)(client), AUDCLNT_E_NOT_STOPPED);

            for period in 0..3 {
                let wait = pengvin_win32::sync::WaitForSingleObject(event, 500);
                assert_eq!(wait, 0, "N04 event should signal on period {period}");

                let mut padding = 0;
                assert_eq!((vtbl.GetCurrentPadding)(client, &mut padding), S_OK);
                let avail = buf_frames - padding;
                let to_write = avail.min(480);
                assert!(to_write > 0);

                let mut data = ptr::null_mut();
                assert_eq!(
                    ((*render).vtable.GetBuffer)(render, to_write, &mut data),
                    S_OK
                );
                assert!(!data.is_null());

                let mut data2 = ptr::null_mut();
                assert_eq!(
                    ((*render).vtable.GetBuffer)(render, 1, &mut data2),
                    AUDCLNT_E_OUT_OF_ORDER
                );

                if period < 2 {
                    let samples = std::slice::from_raw_parts_mut(
                        data.cast::<f32>(),
                        to_write as usize * 2,
                    );
                    for i in 0..to_write as usize {
                        let s = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin();
                        samples[i * 2] = s;
                        samples[i * 2 + 1] = s;
                    }
                    assert_eq!(((*render).vtable.ReleaseBuffer)(render, to_write, 0), S_OK);
                } else {
                    assert_eq!(
                        ((*render).vtable.ReleaseBuffer)(
                            render,
                            to_write,
                            AUDCLNT_BUFFERFLAGS_SILENT
                        ),
                        S_OK
                    );
                }
            }

            let mut freq = 0;
            let mut pos = 0;
            let mut qpc = 0;
            assert_eq!(((*clock).vtable.GetFrequency)(clock, &mut freq), S_OK);
            assert_eq!(freq, 48_000);
            assert_eq!(
                ((*clock).vtable.GetPosition)(clock, &mut pos, &mut qpc),
                S_OK
            );
            assert!(pos >= 480, "expected >= 480 frames played, got {pos}");
            assert!(qpc > 0);

            assert_eq!((vtbl.Reset)(client), AUDCLNT_E_NOT_STOPPED);
            assert_eq!((vtbl.Stop)(client), S_OK);
            assert_eq!((vtbl.Reset)(client), S_OK);
            assert_eq!(
                ((*clock).vtable.GetPosition)(clock, &mut pos, ptr::null_mut()),
                S_OK
            );
            assert_eq!(pos, 0);

            assert_eq!(((*vol).vtable.Release)(vol), 0);
            assert_eq!(((*clock).vtable.Release)(clock), 0);
            assert_eq!(((*render).vtable.Release)(render), 0);
            assert_eq!((vtbl.Release)(client), 0);
            assert_eq!(((*dev).vtable.Release)(dev), 0);
            assert_eq!(((*enumerator).vtable.Release)(enumerator), 0);
            assert_ne!(pengvin_win32::sync::CloseHandle(event), 0);
        }
    }
}
