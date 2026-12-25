use std::mem::offset_of;

use pengvin_win32::sync::{
    CURRENT_PROCESS_HANDLE, CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle,
};

use super::super::speakers::{
    SPEAKER_BACK_CENTER, SPEAKER_BACK_LEFT, SPEAKER_BACK_RIGHT, SPEAKER_FRONT_CENTER,
    SPEAKER_FRONT_LEFT, SPEAKER_FRONT_RIGHT, SPEAKER_LOW_FREQUENCY, SPEAKER_SIDE_LEFT,
    SPEAKER_SIDE_RIGHT, speakers,
};
use super::*;

pub const IID_ISPATIAL_AUDIO_CLIENT: Guid = Guid::from_fields(
    0xBBF8_E066,
    0xAAAA,
    0x49BE,
    [0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F],
);
pub const IID_ISPATIAL_AUDIO_CLIENT2: Guid = Guid::from_fields(
    0xCAAB_E452,
    0xA66A,
    0x4BEE,
    [0xA9, 0x3E, 0xE3, 0x20, 0x46, 0x3F, 0x6A, 0x53],
);
pub const IID_IAUDIO_FORMAT_ENUMERATOR: Guid = Guid::from_fields(
    0xDCDA_A858,
    0x895A,
    0x4A22,
    [0xA5, 0xEB, 0x67, 0xBD, 0xA5, 0x06, 0x09, 0x6D],
);
pub const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE: Guid = Guid::from_fields(
    0xFEAA_F403,
    0xC1D8,
    0x450D,
    [0xAA, 0x05, 0xE0, 0xCC, 0xEE, 0x75, 0x02, 0xA8],
);
pub const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: Guid = Guid::from_fields(
    0xBAB5_F473,
    0xB423,
    0x477B,
    [0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53],
);
pub const IID_ISPATIAL_AUDIO_OBJECT_BASE: Guid = Guid::from_fields(
    0xCCE0_B8F2,
    0x8D4D,
    0x4EFB,
    [0xA8, 0xCF, 0x3D, 0x6E, 0xCF, 0x1C, 0x30, 0xE0],
);
pub const IID_ISPATIAL_AUDIO_OBJECT: Guid = Guid::from_fields(
    0xDDE2_8967,
    0x521B,
    0x46E5,
    [0x8F, 0x00, 0xBD, 0x6F, 0x2B, 0xC8, 0xAB, 0x1D],
);

pub const SPTLAUDCLNT_E_OUT_OF_ORDER: HRESULT = 0x8889_0101_u32 as i32;
pub const SPTLAUDCLNT_E_RESOURCES_INVALIDATED: HRESULT = 0x8889_0102_u32 as i32;
pub const SPTLAUDCLNT_E_NO_MORE_OBJECTS: HRESULT = 0x8889_0103_u32 as i32;
pub const SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED: HRESULT = 0x8889_0104_u32 as i32;
pub const SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE: HRESULT = 0x8889_0107_u32 as i32;
pub const SPTLAUDCLNT_E_STREAM_NOT_STOPPED: HRESULT = 0x8889_010A_u32 as i32;
pub const SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE: HRESULT = 0x8889_010B_u32 as i32;
pub const SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE: HRESULT = 0x8889_010C_u32 as i32;

pub const AUDIO_OBJECT_TYPE_NONE: u32 = 0;
pub const AUDIO_OBJECT_TYPE_DYNAMIC: u32 = 0x1;
pub const AUDIO_OBJECT_TYPE_FRONT_LEFT: u32 = 0x2;
pub const AUDIO_OBJECT_TYPE_FRONT_RIGHT: u32 = 0x4;
pub const AUDIO_OBJECT_TYPE_FRONT_CENTER: u32 = 0x8;
pub const AUDIO_OBJECT_TYPE_LOW_FREQUENCY: u32 = 0x10;
pub const AUDIO_OBJECT_TYPE_SIDE_LEFT: u32 = 0x20;
pub const AUDIO_OBJECT_TYPE_SIDE_RIGHT: u32 = 0x40;
pub const AUDIO_OBJECT_TYPE_BACK_LEFT: u32 = 0x80;
pub const AUDIO_OBJECT_TYPE_BACK_RIGHT: u32 = 0x100;
pub const AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT: u32 = 0x200;
pub const AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT: u32 = 0x400;
pub const AUDIO_OBJECT_TYPE_TOP_BACK_LEFT: u32 = 0x800;
pub const AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT: u32 = 0x1000;
pub const AUDIO_OBJECT_TYPE_BOTTOM_FRONT_LEFT: u32 = 0x2000;
pub const AUDIO_OBJECT_TYPE_BOTTOM_FRONT_RIGHT: u32 = 0x4000;
pub const AUDIO_OBJECT_TYPE_BOTTOM_BACK_LEFT: u32 = 0x8000;
pub const AUDIO_OBJECT_TYPE_BOTTOM_BACK_RIGHT: u32 = 0x1_0000;
pub const AUDIO_OBJECT_TYPE_BACK_CENTER: u32 = 0x2_0000;

const SPEAKER_TOP_FRONT_LEFT: u32 = 0x1000;
const SPEAKER_TOP_FRONT_RIGHT: u32 = 0x4000;
const SPEAKER_TOP_BACK_LEFT: u32 = 0x8000;
const SPEAKER_TOP_BACK_RIGHT: u32 = 0x2_0000;

const BUFFER_HNS: i64 = 400_000;
const HALF_PASSES_PER_SECOND: u32 = 375;
const HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
    Center,
}

struct Static {
    kind: u32,
    speaker: u32,
    side: Side,
    position: [f32; 3],
}

const STATIC: [Static; 17] = [
    Static {
        kind: AUDIO_OBJECT_TYPE_FRONT_LEFT,
        speaker: SPEAKER_FRONT_LEFT,
        side: Side::Left,
        position: [-0.5, 0.0, -0.866_025_4],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_FRONT_RIGHT,
        speaker: SPEAKER_FRONT_RIGHT,
        side: Side::Right,
        position: [0.5, 0.0, -0.866_025_4],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_FRONT_CENTER,
        speaker: SPEAKER_FRONT_CENTER,
        side: Side::Center,
        position: [0.0, 0.0, -1.0],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_LOW_FREQUENCY,
        speaker: SPEAKER_LOW_FREQUENCY,
        side: Side::Center,
        position: [0.0, 0.0, -1.0],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_SIDE_LEFT,
        speaker: SPEAKER_SIDE_LEFT,
        side: Side::Left,
        position: [-1.0, 0.0, 0.0],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_SIDE_RIGHT,
        speaker: SPEAKER_SIDE_RIGHT,
        side: Side::Right,
        position: [1.0, 0.0, 0.0],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_BACK_LEFT,
        speaker: SPEAKER_BACK_LEFT,
        side: Side::Left,
        position: [-HALF, 0.0, HALF],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_BACK_RIGHT,
        speaker: SPEAKER_BACK_RIGHT,
        side: Side::Right,
        position: [HALF, 0.0, HALF],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT,
        speaker: SPEAKER_TOP_FRONT_LEFT,
        side: Side::Left,
        position: [-0.5, HALF, -0.5],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT,
        speaker: SPEAKER_TOP_FRONT_RIGHT,
        side: Side::Right,
        position: [0.5, HALF, -0.5],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_TOP_BACK_LEFT,
        speaker: SPEAKER_TOP_BACK_LEFT,
        side: Side::Left,
        position: [-0.5, HALF, 0.5],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT,
        speaker: SPEAKER_TOP_BACK_RIGHT,
        side: Side::Right,
        position: [0.5, HALF, 0.5],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_BOTTOM_FRONT_LEFT,
        speaker: 0,
        side: Side::Left,
        position: [-0.5, -HALF, -0.5],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_BOTTOM_FRONT_RIGHT,
        speaker: 0,
        side: Side::Right,
        position: [0.5, -HALF, -0.5],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_BOTTOM_BACK_LEFT,
        speaker: 0,
        side: Side::Left,
        position: [-0.5, -HALF, 0.5],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_BOTTOM_BACK_RIGHT,
        speaker: 0,
        side: Side::Right,
        position: [0.5, -HALF, 0.5],
    },
    Static {
        kind: AUDIO_OBJECT_TYPE_BACK_CENTER,
        speaker: SPEAKER_BACK_CENTER,
        side: Side::Center,
        position: [0.0, 0.0, 1.0],
    },
];

fn static_object(kind: u32) -> Option<&'static Static> {
    STATIC.iter().find(|s| s.kind == kind)
}

fn layout_of(channels: u16, mask: u32) -> Vec<u32> {
    let mut layout: Vec<u32> = speakers(mask).take(usize::from(channels)).collect();
    layout.resize(usize::from(channels), 0);
    layout
}

fn gains(kind: u32, layout: &[u32]) -> Vec<f32> {
    let mut gains = vec![0.0; layout.len()];
    let Some(object) = static_object(kind) else {
        return gains;
    };
    let at = |speaker: u32| layout.iter().position(|&l| speaker != 0 && l == speaker);
    if let Some(channel) = at(object.speaker) {
        gains[channel] = 1.0;
        return gains;
    }
    // A surround pair the output does not have plays on the one it has: the title's 5.1 mixes its
    // surround on the side objects, and a 5.1 output (KSAUDIO_SPEAKER_5POINT1) has its pair at the
    // back; 7.1 has both and takes each as itself above.
    let other = match object.speaker {
        SPEAKER_SIDE_LEFT => SPEAKER_BACK_LEFT,
        SPEAKER_SIDE_RIGHT => SPEAKER_BACK_RIGHT,
        SPEAKER_BACK_LEFT => SPEAKER_SIDE_LEFT,
        SPEAKER_BACK_RIGHT => SPEAKER_SIDE_RIGHT,
        _ => 0,
    };
    if let Some(channel) = at(other) {
        gains[channel] = 1.0;
        return gains;
    }
    // A rear height speaker the output lacks plays on the surround speaker under it, at the level
    // a fold-down gives it; a front one folds into the front pair with the rest, further down.
    let below = match object.kind {
        AUDIO_OBJECT_TYPE_TOP_BACK_LEFT | AUDIO_OBJECT_TYPE_BOTTOM_BACK_LEFT => {
            [SPEAKER_BACK_LEFT, SPEAKER_SIDE_LEFT]
        }
        AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT | AUDIO_OBJECT_TYPE_BOTTOM_BACK_RIGHT => {
            [SPEAKER_BACK_RIGHT, SPEAKER_SIDE_RIGHT]
        }
        _ => [0, 0],
    };
    if let Some(channel) = below.into_iter().find_map(at) {
        gains[channel] = HALF;
        return gains;
    }
    let (left, right, center) = (
        at(SPEAKER_FRONT_LEFT),
        at(SPEAKER_FRONT_RIGHT),
        at(SPEAKER_FRONT_CENTER),
    );
    match (object.side, left, right, center) {
        (Side::Left, Some(l), _, _) => gains[l] = HALF,
        (Side::Right, _, Some(r), _) => gains[r] = HALF,
        (Side::Center, _, _, Some(c)) => gains[c] = 1.0,
        (Side::Center, Some(l), Some(r), None) => {
            gains[l] = HALF;
            gains[r] = HALF;
        }
        _ => {
            if let Some(first) = gains.first_mut() {
                *first = HALF;
            }
        }
    }
    gains
}

fn output_layout() -> (WaveFormatExtensible, Vec<u32>) {
    let mix = build_mix_format();
    let layout = layout_of(mix.format.nChannels, mix.dwChannelMask);
    (mix, layout)
}

fn object_format() -> WaveFormatEx {
    WaveFormatEx {
        wFormatTag: WAVE_FORMAT_IEEE_FLOAT,
        nChannels: 1,
        nSamplesPerSec: DEFAULT_SAMPLE_RATE,
        nAvgBytesPerSec: DEFAULT_SAMPLE_RATE * 4,
        nBlockAlign: 4,
        wBitsPerSample: 32,
        cbSize: 0,
    }
}

fn same_format(format: *const WaveFormatEx, ours: &WaveFormatEx) -> bool {
    title_in(format).is_some_and(|format| format == *ours)
}

fn period_frames(sample_rate: u32) -> u32 {
    sample_rate.div_ceil(HALF_PASSES_PER_SECOND) * 2
}

static CLIENTS: Live<SpatialAudioClient> = Live::new();
static STREAMS: Live<RenderStream> = Live::new();
static OBJECTS: Live<SpatialAudioObject> = Live::new();

trait Tracked: Sized + 'static {
    const QUERY: &'static str;
    const IDS: &'static [Guid];
    fn live() -> &'static Live<Self>;

    extern "win64" fn query_interface(
        this: *mut Self,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        query_interface(this.cast(), riid, ppv, Self::IDS, Self::QUERY, || {
            Self::add_ref(this)
        })
    }

    extern "win64" fn add_ref(this: *mut Self) -> u32 {
        Self::live().add_ref(this)
    }

    extern "win64" fn release(this: *mut Self) -> u32 {
        Self::live().release(this).0
    }
}

impl Tracked for SpatialAudioClient {
    const QUERY: &'static str = "ISpatialAudioClient::QueryInterface";
    const IDS: &'static [Guid] = &[
        IID_ISPATIAL_AUDIO_CLIENT,
        IID_ISPATIAL_AUDIO_CLIENT2,
    ];
    fn live() -> &'static Live<Self> {
        &CLIENTS
    }
}

pub(super) fn supports_client(iid: Guid) -> bool {
    SpatialAudioClient::IDS.contains(&iid)
}

impl Tracked for RenderStream {
    const QUERY: &'static str = "ISpatialAudioObjectRenderStream::QueryInterface";
    const IDS: &'static [Guid] = &[
        IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE,
        IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
    ];
    fn live() -> &'static Live<Self> {
        &STREAMS
    }
}

impl Tracked for SpatialAudioObject {
    const QUERY: &'static str = "ISpatialAudioObject::QueryInterface";
    const IDS: &'static [Guid] = &[
        IID_ISPATIAL_AUDIO_OBJECT_BASE,
        IID_ISPATIAL_AUDIO_OBJECT,
    ];
    fn live() -> &'static Live<Self> {
        &OBJECTS
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ActivationParams {
    object_format: *const WaveFormatEx,
    static_mask: u32,
    min_dynamic: u32,
    max_dynamic: u32,
    category: u32,
    event: *mut c_void,
    notify: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<ActivationParams>() == 0x28);

fn activation_params(blob: *const PropVariant) -> Option<ActivationParams> {
    let blob = title_in(blob)?;
    let size = blob.data0 as u32 as usize;
    let data = blob.data1 as *const ActivationParams;
    let sized = size == std::mem::size_of::<ActivationParams>() || size == 0x30;
    // A `VT_BLOB` of at least 0x28 bytes (`sized`): the title's
    // `SpatialAudioObjectRenderStreamActivationParams`.
    if blob.vt == VT_BLOB && sized {
        title_in(data)
    } else {
        None
    }
}

interface! {
    SpatialAudioClient: SpatialAudioClientVtbl = CLIENT_VTBL {
        GetStaticObjectPosition(u32, *mut f32, *mut f32, *mut f32) -> HRESULT
            = client_get_static_object_position;
        GetNativeStaticObjectTypeMask(*mut u32) -> HRESULT = client_get_native_static_object_type_mask;
        GetMaxDynamicObjectCount(*mut u32) -> HRESULT = client_get_max_dynamic_object_count;
        GetSupportedAudioObjectFormatEnumerator(*mut *mut FormatEnumerator) -> HRESULT
            = client_get_supported_audio_object_format_enumerator;
        GetMaxFrameCount(*const WaveFormatEx, *mut u32) -> HRESULT = client_get_max_frame_count;
        IsAudioObjectFormatSupported(*const WaveFormatEx) -> HRESULT
            = client_is_audio_object_format_supported;
        IsSpatialAudioStreamAvailable(*const Guid, *const PropVariant) -> HRESULT
            = client_is_spatial_audio_stream_available;
        ActivateSpatialAudioStream(*const PropVariant, *const Guid, *mut *mut c_void) -> HRESULT
            = client_activate_spatial_audio_stream;
        IsOffloadCapable(u32, *mut i32) -> HRESULT = client_is_offload_capable;
        GetMaxFrameCountForCategory(u32, i32, *const WaveFormatEx, *mut u32) -> HRESULT
            = client_get_max_frame_count_for_category;
    }
}

interface! {
    FormatEnumerator: FormatEnumeratorVtbl = FORMATS_VTBL {
        GetCount(*mut u32) -> HRESULT = formats_get_count;
        GetFormat(u32, *mut *mut WaveFormatEx) -> HRESULT = formats_get_format;
    }
}

#[repr(C)]
pub struct FormatEnumerator {
    pub vtable: &'static FormatEnumeratorVtbl,
}

/// What the title's client pointer points at: the vtable, then the format enumerator's
/// interface, then the one object format, which `GetFormat` hands out.
#[repr(C)]
pub struct SpatialAudioClient {
    pub vtable: &'static SpatialAudioClientVtbl,
    formats: FormatEnumerator,
    format: WaveFormatEx,
    forced_backend: Option<SinkBackend>,
}

pub fn new_client(forced_backend: Option<SinkBackend>) -> *mut c_void {
    CLIENTS
        .add(SpatialAudioClient {
            vtable: &CLIENT_VTBL,
            formats: FormatEnumerator {
                vtable: &FORMATS_VTBL,
            },
            format: object_format(),
            forced_backend,
        })
        .cast()
}

fn client_of(formats: *mut FormatEnumerator) -> *mut SpatialAudioClient {
    formats
        .wrapping_byte_sub(offset_of!(SpatialAudioClient, formats))
        .cast()
}

extern "win64" fn client_get_static_object_position(
    _this: *mut SpatialAudioClient,
    kind: u32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> HRESULT {
    if x.is_null() || y.is_null() || z.is_null() {
        return E_POINTER;
    }
    let Some(object) = static_object(kind) else {
        return E_INVALIDARG;
    };
    let [px, py, pz] = object.position;
    title_out(x, px);
    title_out(y, py);
    title_out(z, pz)
}

extern "win64" fn client_get_native_static_object_type_mask(
    _this: *mut SpatialAudioClient,
    mask: *mut u32,
) -> HRESULT {
    if mask.is_null() {
        return E_POINTER;
    }
    let (_, layout) = output_layout();
    let native = STATIC
        .iter()
        .filter(|s| s.speaker != 0 && layout.contains(&s.speaker))
        .fold(0, |mask, s| mask | s.kind);
    title_out(mask, native)
}

extern "win64" fn client_get_max_dynamic_object_count(
    _this: *mut SpatialAudioClient,
    count: *mut u32,
) -> HRESULT {
    title_out(count, 0)
}

extern "win64" fn client_get_supported_audio_object_format_enumerator(
    this: *mut SpatialAudioClient,
    enumerator: *mut *mut FormatEnumerator,
) -> HRESULT {
    if enumerator.is_null() {
        return E_POINTER;
    }
    if SpatialAudioClient::add_ref(this) == 0 {
        title_out(enumerator, ptr::null_mut());
        return E_POINTER;
    }
    // The embedded enumerator lives as long as the client, which the reference just taken keeps.
    title_out(
        enumerator,
        this.wrapping_byte_add(offset_of!(SpatialAudioClient, formats))
            .cast(),
    )
}

extern "win64" fn client_get_max_frame_count(
    _this: *mut SpatialAudioClient,
    format: *const WaveFormatEx,
    count: *mut u32,
) -> HRESULT {
    if format.is_null() || count.is_null() {
        return E_POINTER;
    }
    let Some(format) = title_in(format) else {
        return E_POINTER;
    };
    title_out(count, period_frames(format.nSamplesPerSec))
}

extern "win64" fn client_is_audio_object_format_supported(
    _this: *mut SpatialAudioClient,
    format: *const WaveFormatEx,
) -> HRESULT {
    if format.is_null() {
        return E_POINTER;
    }
    if same_format(format, &object_format()) {
        S_OK
    } else {
        E_INVALIDARG
    }
}

extern "win64" fn client_is_spatial_audio_stream_available(
    _this: *mut SpatialAudioClient,
    stream: *const Guid,
    _info: *const PropVariant,
) -> HRESULT {
    match title_in(stream) {
        None => E_POINTER,
        Some(iid) if iid == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM => S_OK,
        Some(_) => SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE,
    }
}

extern "win64" fn client_activate_spatial_audio_stream(
    this: *mut SpatialAudioClient,
    params: *const PropVariant,
    riid: *const Guid,
    stream: *mut *mut c_void,
) -> HRESULT {
    if stream.is_null() || riid.is_null() {
        return E_POINTER;
    }
    title_out(stream, ptr::null_mut());
    let Some(iid) = title_in(riid) else {
        return E_POINTER;
    };
    if iid != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM {
        refused("ISpatialAudioClient::ActivateSpatialAudioStream", &iid);
        return E_NOTIMPL;
    }
    let Some(params) = activation_params(params) else {
        return E_INVALIDARG;
    };
    if params.static_mask & AUDIO_OBJECT_TYPE_DYNAMIC != 0
        || params.event.is_null()
        || params.event as isize == -1
    {
        return E_INVALIDARG;
    }
    let Some(client) = CLIENTS.get(this) else {
        return E_POINTER;
    };
    if !same_format(params.object_format, &client.format) {
        return AUDCLNT_E_UNSUPPORTED_FORMAT;
    }
    // The stream's reference on its client, taken before the stream is published.
    if SpatialAudioClient::add_ref(this) == 0 {
        return E_POINTER;
    }
    match open_stream(this, &client, &params) {
        Ok(opened) => title_out(stream, opened.cast()),
        Err(hr) => {
            SpatialAudioClient::release(this);
            hr
        }
    }
}

extern "win64" fn client_is_offload_capable(
    _this: *mut SpatialAudioClient,
    _category: u32,
    capable: *mut i32,
) -> HRESULT {
    title_out(capable, 0)
}

extern "win64" fn client_get_max_frame_count_for_category(
    this: *mut SpatialAudioClient,
    _category: u32,
    _offload: i32,
    format: *const WaveFormatEx,
    count: *mut u32,
) -> HRESULT {
    client_get_max_frame_count(this, format, count)
}

impl FormatEnumerator {
    extern "win64" fn query_interface(
        this: *mut FormatEnumerator,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        match title_in(riid) {
            Some(iid) if iid == IID_IAUDIO_FORMAT_ENUMERATOR => {
                let at = "IAudioFormatEnumerator::QueryInterface";
                query_interface(this.cast(), riid, ppv, &[iid], at, || Self::add_ref(this))
            }
            _ => SpatialAudioClient::query_interface(client_of(this), riid, ppv),
        }
    }

    extern "win64" fn add_ref(this: *mut FormatEnumerator) -> u32 {
        SpatialAudioClient::add_ref(client_of(this))
    }

    extern "win64" fn release(this: *mut FormatEnumerator) -> u32 {
        SpatialAudioClient::release(client_of(this))
    }
}

extern "win64" fn formats_get_count(_this: *mut FormatEnumerator, count: *mut u32) -> HRESULT {
    title_out(count, 1)
}

extern "win64" fn formats_get_format(
    this: *mut FormatEnumerator,
    index: u32,
    format: *mut *mut WaveFormatEx,
) -> HRESULT {
    if format.is_null() {
        return E_POINTER;
    }
    if index > 0 {
        return E_INVALIDARG;
    }
    let Some(client) = CLIENTS.get(client_of(this)) else {
        return E_POINTER;
    };
    // Borrowed storage: the client's own format, valid while the title holds a reference on
    // the client.
    title_out(format, ptr::from_ref(&client.format).cast_mut())
}

interface! {
    RenderStream: RenderStreamVtbl = STREAM_VTBL {
        GetAvailableDynamicObjectCount(*mut u32) -> HRESULT = stream_get_available_dynamic_object_count;
        GetService(*const Guid, *mut *mut c_void) -> HRESULT = stream_get_service;
        Start() -> HRESULT = stream_start;
        Stop() -> HRESULT = stream_stop;
        Reset() -> HRESULT = stream_reset;
        BeginUpdatingAudioObjects(*mut u32, *mut u32) -> HRESULT = stream_begin_updating_audio_objects;
        EndUpdatingAudioObjects() -> HRESULT = stream_end_updating_audio_objects;
        ActivateSpatialAudioObject(u32, *mut *mut SpatialAudioObject) -> HRESULT
            = stream_activate_spatial_audio_object;
    }
}

struct Voice {
    kind: u32,
    samples: Vec<f32>,
    gains: Vec<f32>,
    volume: f32,
    end_at: Option<u32>,
    active: bool,
}

struct Update {
    frames: u32,
    out: usize,
}

struct StreamState {
    update: Option<Update>,
    voices: Vec<Arc<Mutex<Voice>>>,
    mix: Vec<f32>,
}

/// What the title's stream pointer points at; `audio`, `render`, `event` and `notify` are held
/// as the addresses they are, of objects and a handle any thread may use.
#[repr(C)]
pub struct RenderStream {
    pub vtable: &'static RenderStreamVtbl,
    client: usize,
    audio: usize,
    render: usize,
    event: usize,
    notify: usize,
    static_mask: u32,
    period_frames: u32,
    layout: Vec<u32>,
    state: Mutex<StreamState>,
}

impl RenderStream {
    fn audio(&self) -> *mut IAudioClient {
        self.audio as *mut IAudioClient
    }

    fn render(&self) -> *mut IAudioRenderClient {
        self.render as *mut IAudioRenderClient
    }
}

/// The last reference is gone: the stream gives back what it holds, its client's reference last.
impl Drop for RenderStream {
    fn drop(&mut self) {
        client_stop(self.audio());
        if let Some(update) = lock(&self.state).update.take() {
            render_release_buffer(self.render(), update.frames, AUDCLNT_BUFFERFLAGS_SILENT);
        }
        super::IAudioRenderClient::release(self.render());
        super::IAudioClient::release(self.audio());
        if self.notify != 0 {
            com_release(self.notify as *mut c_void);
        }
        CloseHandle(self.event as *mut c_void);
        SpatialAudioClient::release(self.client as *mut SpatialAudioClient);
    }
}

/// A stream on `this`, with the reference on it the caller has taken for the stream.
fn open_stream(
    this: *mut SpatialAudioClient,
    client: &SpatialAudioClient,
    params: &ActivationParams,
) -> Result<*mut RenderStream, HRESULT> {
    let (mix, layout) = output_layout();
    let rate = client.format.nSamplesPerSec;
    let block = mix.format.nChannels * 4;
    let format = WaveFormatExtensible {
        format: WaveFormatEx {
            nSamplesPerSec: rate,
            nAvgBytesPerSec: rate * u32::from(block),
            nBlockAlign: block,
            ..mix.format
        },
        ..mix
    };
    let audio = new_audio_client(client.forced_backend);
    let hr = super::initialize_with_source(
        audio,
        AUDCLNT_SHAREMODE_SHARED,
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
        BUFFER_HNS,
        frames_to_hns(period_frames(rate), rate),
        ptr::addr_of!(format).cast(),
        "spatial",
    );
    if hr < 0 {
        super::IAudioClient::release(audio);
        return Err(hr);
    }
    let mut event = ptr::null_mut();
    // SAFETY: `event` is a writable `HANDLE` on this stack, as `DuplicateHandle` requires.
    let duplicated = unsafe {
        DuplicateHandle(
            CURRENT_PROCESS_HANDLE,
            params.event,
            CURRENT_PROCESS_HANDLE,
            &mut event,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if duplicated == 0 {
        super::IAudioClient::release(audio);
        return Err(E_INVALIDARG);
    }
    let mut render = ptr::null_mut();
    let mut hr = client_set_event_handle(audio, event);
    if hr >= 0 {
        hr = client_get_service(audio, &IID_IAUDIO_RENDER_CLIENT, &mut render);
    }
    if hr < 0 {
        super::IAudioClient::release(audio);
        CloseHandle(event);
        return Err(hr);
    }
    if !params.notify.is_null() {
        com_add_ref(params.notify);
    }
    tracing::info!(
        static_mask = format_args!("{:#x}", params.static_mask),
        max_dynamic = params.max_dynamic,
        category = params.category,
        channels = layout.len(),
        rate,
        "ISpatialAudioClient: a render stream of static objects mixed into the output"
    );
    Ok(STREAMS.add(RenderStream {
        vtable: &STREAM_VTBL,
        client: this as usize,
        audio: audio as usize,
        render: render as usize,
        event: event as usize,
        notify: params.notify as usize,
        static_mask: params.static_mask,
        period_frames: period_frames(rate),
        layout,
        state: Mutex::new(StreamState {
            update: None,
            voices: Vec::new(),
            mix: Vec::new(),
        }),
    }))
}

extern "win64" fn stream_get_available_dynamic_object_count(
    _this: *mut RenderStream,
    count: *mut u32,
) -> HRESULT {
    title_out(count, 0)
}

extern "win64" fn stream_get_service(
    this: *mut RenderStream,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    title_out(ppv, ptr::null_mut());
    let Some(iid) = title_in(riid) else {
        return E_POINTER;
    };
    if iid == IID_IAUDIO_CLOCK || iid == IID_IAUDIO_CLOCK2 {
        let Some(stream) = STREAMS.get(this) else {
            return E_POINTER;
        };
        return client_get_service(stream.audio(), riid, ppv);
    }
    refused("ISpatialAudioObjectRenderStream::GetService", &iid);
    E_NOINTERFACE
}

extern "win64" fn stream_start(this: *mut RenderStream) -> HRESULT {
    STREAMS
        .get(this)
        .map_or(E_POINTER, |stream| client_start(stream.audio()))
}

extern "win64" fn stream_stop(this: *mut RenderStream) -> HRESULT {
    STREAMS
        .get(this)
        .map_or(E_POINTER, |stream| client_stop(stream.audio()))
}

extern "win64" fn stream_reset(this: *mut RenderStream) -> HRESULT {
    let Some(stream) = STREAMS.get(this) else {
        return E_POINTER;
    };
    match client_reset(stream.audio()) {
        AUDCLNT_E_NOT_STOPPED => SPTLAUDCLNT_E_STREAM_NOT_STOPPED,
        hr => hr,
    }
}

extern "win64" fn stream_begin_updating_audio_objects(
    this: *mut RenderStream,
    dynamic: *mut u32,
    frames: *mut u32,
) -> HRESULT {
    if dynamic.is_null() || frames.is_null() {
        return E_POINTER;
    }
    let Some(stream) = STREAMS.get(this) else {
        return E_POINTER;
    };
    let mut state = lock(&stream.state);
    if state.update.is_some() {
        return SPTLAUDCLNT_E_OUT_OF_ORDER;
    }
    let mut out = ptr::null_mut();
    let hr = render_get_buffer(stream.render(), stream.period_frames, &mut out);
    if hr < 0 {
        return hr;
    }
    state.update = Some(Update {
        frames: stream.period_frames,
        out: out as usize,
    });
    for voice in &state.voices {
        lock(voice).samples.fill(0.0);
    }
    title_out(dynamic, 0);
    title_out(frames, stream.period_frames)
}

fn mix_voice(mix: &mut [f32], channels: usize, voice: &Voice, frames: usize) {
    for (frame, &sample) in mix.chunks_exact_mut(channels).zip(&voice.samples[..frames]) {
        for (out, &gain) in frame.iter_mut().zip(&voice.gains) {
            *out += sample * gain * voice.volume;
        }
    }
}

extern "win64" fn stream_end_updating_audio_objects(this: *mut RenderStream) -> HRESULT {
    let Some(stream) = STREAMS.get(this) else {
        return E_POINTER;
    };
    let mut state = lock(&stream.state);
    let Some(update) = state.update.take() else {
        return SPTLAUDCLNT_E_OUT_OF_ORDER;
    };
    let frames = update.frames as usize;
    let channels = stream.layout.len();
    let StreamState { voices, mix, .. } = &mut *state;
    mix.clear();
    mix.resize(frames * channels, 0.0);
    for voice in voices.iter() {
        let mut voice = lock(voice);
        if !voice.active {
            continue;
        }
        let played = voice
            .end_at
            .map_or(frames, |end| (end as usize).min(frames));
        mix_voice(mix, channels, &voice, played);
        if voice.end_at.is_some() {
            voice.active = false;
        }
    }
    // SAFETY: `update.out` is the render buffer `render_get_buffer` lent for `frames` frames of
    // `layout.len()` floats each, unreleased until below; `mix` is exactly that many floats.
    unsafe {
        ptr::copy_nonoverlapping(
            mix.as_ptr().cast::<u8>(),
            update.out as *mut u8,
            std::mem::size_of_val(mix.as_slice()),
        )
    };
    let hr = render_release_buffer(stream.render(), update.frames, 0);
    if hr < 0 {
        tracing::warn!(
            hr = format_args!("{hr:#x}"),
            "ISpatialAudioObjectRenderStream: the mixed pass did not reach the output"
        );
    }
    S_OK
}

extern "win64" fn stream_activate_spatial_audio_object(
    this: *mut RenderStream,
    kind: u32,
    object: *mut *mut SpatialAudioObject,
) -> HRESULT {
    if !cleared(object) {
        return E_POINTER;
    }
    let Some(stream) = STREAMS.get(this) else {
        return E_POINTER;
    };
    if kind == AUDIO_OBJECT_TYPE_DYNAMIC {
        return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
    }
    if kind != AUDIO_OBJECT_TYPE_NONE && static_object(kind).is_none() {
        return E_INVALIDARG;
    }
    if kind & !stream.static_mask != 0 {
        return SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE;
    }
    let voice = {
        let mut state = lock(&stream.state);
        if kind != AUDIO_OBJECT_TYPE_NONE && state.voices.iter().any(|v| lock(v).kind == kind) {
            return SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE;
        }
        // The object's reference on its stream, before anything is published.
        if RenderStream::add_ref(this) == 0 {
            return E_POINTER;
        }
        let voice = Arc::new(Mutex::new(Voice {
            kind,
            samples: vec![0.0; stream.period_frames as usize],
            gains: gains(kind, &stream.layout),
            volume: 1.0,
            end_at: None,
            active: true,
        }));
        state.voices.push(Arc::clone(&voice));
        voice
    };
    let made = OBJECTS.add(SpatialAudioObject {
        vtable: &OBJECT_VTBL,
        stream,
        voice,
    });
    title_out(object, made)
}

interface! {
    SpatialAudioObject: SpatialAudioObjectVtbl = OBJECT_VTBL {
        GetBuffer(*mut *mut u8, *mut u32) -> HRESULT = object_get_buffer;
        SetEndOfStream(u32) -> HRESULT = object_set_end_of_stream;
        IsActive(*mut i32) -> HRESULT = object_is_active;
        GetAudioObjectType(*mut u32) -> HRESULT = object_get_audio_object_type;
        SetPosition(f32, f32, f32) -> HRESULT = object_set_position;
        SetVolume(f32) -> HRESULT = object_set_volume;
    }
}

/// What the title's object pointer points at. The object holds a reference on its stream.
#[repr(C)]
pub struct SpatialAudioObject {
    pub vtable: &'static SpatialAudioObjectVtbl,
    stream: Arc<RenderStream>,
    voice: Arc<Mutex<Voice>>,
}

/// The last reference is gone: the voice leaves the stream's mix, and the stream's reference goes.
impl Drop for SpatialAudioObject {
    fn drop(&mut self) {
        lock(&self.stream.state)
            .voices
            .retain(|v| !Arc::ptr_eq(v, &self.voice));
        RenderStream::release(Arc::as_ptr(&self.stream).cast_mut());
    }
}

extern "win64" fn object_get_buffer(
    this: *mut SpatialAudioObject,
    buffer: *mut *mut u8,
    bytes: *mut u32,
) -> HRESULT {
    if buffer.is_null() || bytes.is_null() {
        return E_POINTER;
    }
    let Some(object) = OBJECTS.get(this) else {
        return E_POINTER;
    };
    let state = lock(&object.stream.state);
    let Some(update) = state.update.as_ref() else {
        return SPTLAUDCLNT_E_OUT_OF_ORDER;
    };
    let mut voice = lock(&object.voice);
    if !voice.active {
        return SPTLAUDCLNT_E_RESOURCES_INVALIDATED;
    }
    // The voice's `period_frames` samples, `update.frames` (= `period_frames`) * 4 bytes.
    title_out(buffer, voice.samples.as_mut_ptr().cast());
    title_out(bytes, update.frames * 4)
}

/// `f` on the voice of the live object `this`; `E_POINTER` if it is not one.
fn with_voice(this: *mut SpatialAudioObject, f: impl FnOnce(&mut Voice) -> HRESULT) -> HRESULT {
    OBJECTS
        .get(this)
        .map_or(E_POINTER, |object| f(&mut lock(&object.voice)))
}

extern "win64" fn object_set_end_of_stream(this: *mut SpatialAudioObject, frames: u32) -> HRESULT {
    with_voice(this, |voice| {
        if !voice.active {
            return SPTLAUDCLNT_E_RESOURCES_INVALIDATED;
        }
        voice.end_at = Some(frames);
        S_OK
    })
}

extern "win64" fn object_is_active(this: *mut SpatialAudioObject, active: *mut i32) -> HRESULT {
    if active.is_null() {
        return E_POINTER;
    }
    with_voice(this, |voice| title_out(active, i32::from(voice.active)))
}

extern "win64" fn object_get_audio_object_type(
    this: *mut SpatialAudioObject,
    kind: *mut u32,
) -> HRESULT {
    if kind.is_null() {
        return E_POINTER;
    }
    with_voice(this, |voice| title_out(kind, voice.kind))
}

extern "win64" fn object_set_position(
    _this: *mut SpatialAudioObject,
    _x: f32,
    _y: f32,
    _z: f32,
) -> HRESULT {
    SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED
}

extern "win64" fn object_set_volume(this: *mut SpatialAudioObject, volume: f32) -> HRESULT {
    if !(0.0..=1.0).contains(&volume) {
        return E_INVALIDARG;
    }
    with_voice(this, |voice| {
        voice.volume = volume;
        S_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FL: u32 = AUDIO_OBJECT_TYPE_FRONT_LEFT;
    const FR: u32 = AUDIO_OBJECT_TYPE_FRONT_RIGHT;

    fn spatial_client() -> (*mut IMMDevice, *mut SpatialAudioClient) {
        let mut enumerator = ptr::null_mut();
        // SAFETY: a static id and a local out slot.
        assert_eq!(
            unsafe {
                create_mm_device_enumerator_with_backend(
                    Some(SinkBackend::Null),
                    &IID_IMMDEVICE_ENUMERATOR,
                    &mut enumerator
                )
            },
            S_OK
        );
        let enumerator = enumerator.cast::<IMMDeviceEnumerator>();
        let mut device = ptr::null_mut();
        // SAFETY: `enumerator` is the live enumerator just created; `device` is room for its
        // answer.
        unsafe {
            assert_eq!(
                ((*enumerator).vtable.GetDefaultAudioEndpoint)(
                    enumerator,
                    E_RENDER,
                    0,
                    &mut device
                ),
                S_OK
            );
            ((*enumerator).vtable.Release)(enumerator);
        }
        let device = device.cast::<IMMDevice>();
        let mut client = ptr::null_mut();
        // SAFETY: `device` is the live endpoint `GetDefaultAudioEndpoint` gave; `client` is room
        // for it.
        let hr = unsafe {
            ((*device).vtable.Activate)(
                device,
                &IID_ISPATIAL_AUDIO_CLIENT,
                0x17,
                ptr::null_mut(),
                &mut client,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!client.is_null());
        (device, client.cast())
    }

    fn vt(client: *mut SpatialAudioClient) -> &'static SpatialAudioClientVtbl {
        CLIENTS.get(client).expect("a live client").vtable
    }

    fn stream_params(
        format: *const WaveFormatEx,
        mask: u32,
        event: *mut c_void,
    ) -> ActivationParams {
        ActivationParams {
            object_format: format,
            static_mask: mask,
            min_dynamic: 0,
            max_dynamic: 0,
            category: 6,
            event,
            notify: ptr::null_mut(),
        }
    }

    fn blob(params: &ActivationParams) -> PropVariant {
        PropVariant {
            vt: VT_BLOB,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            data0: std::mem::size_of::<ActivationParams>() as u64,
            data1: params as *const ActivationParams as u64,
        }
    }

    fn event() -> *mut c_void {
        // SAFETY: `lpName` is null, which `CreateEventW` allows (an unnamed event).
        let event = unsafe { pengvin_win32::sync::CreateEventW(ptr::null(), 0, 0, ptr::null()) };
        assert!(!event.is_null());
        event
    }

    #[test]
    fn the_titles_spatial_chain_answers_as_wine_mmdevapi_does() {
        let (device, client) = spatial_client();
        let calls = vt(client);

        let mut formats = ptr::null_mut();
        assert_eq!(
            (calls.GetSupportedAudioObjectFormatEnumerator)(client, &mut formats),
            S_OK
        );
        let fcalls = &FORMATS_VTBL;
        let mut count = 0;
        assert_eq!((fcalls.GetCount)(formats, &mut count), S_OK);
        assert_eq!(count, 1);
        let mut format = ptr::null_mut();
        assert_eq!((fcalls.GetFormat)(formats, 0, &mut format), S_OK);
        assert_eq!((fcalls.GetFormat)(formats, 1, &mut format), E_INVALIDARG);
        assert_eq!((fcalls.GetFormat)(formats, 0, &mut format), S_OK);
        let wanted = title_in(format).expect("the client's own format");
        assert_eq!(
            (
                wanted.wFormatTag,
                wanted.nChannels,
                wanted.nSamplesPerSec,
                wanted.nBlockAlign,
                wanted.wBitsPerSample,
                wanted.cbSize
            ),
            (WAVE_FORMAT_IEEE_FLOAT, 1, 48_000, 4, 32, 0)
        );
        assert_eq!((calls.IsAudioObjectFormatSupported)(client, format), S_OK);
        let stereo = WaveFormatEx {
            nChannels: 2,
            nBlockAlign: 8,
            nAvgBytesPerSec: 384_000,
            ..wanted
        };
        assert_eq!(
            (calls.IsAudioObjectFormatSupported)(client, &stereo),
            E_INVALIDARG
        );
        let mut frames = 0;
        assert_eq!((calls.GetMaxFrameCount)(client, format, &mut frames), S_OK);
        assert_eq!(frames, 256);
        let mut dynamic = 7;
        assert_eq!((calls.GetMaxDynamicObjectCount)(client, &mut dynamic), S_OK);
        assert_eq!(dynamic, 0);

        let event = event();
        let mut stream = ptr::null_mut();
        let params = stream_params(format, FL | FR, event);
        assert_eq!(
            (calls.ActivateSpatialAudioStream)(
                client,
                &blob(&params),
                &IID_IAUDIO_CLIENT,
                &mut stream
            ),
            E_NOTIMPL
        );
        let bad = stream_params(format, FL | AUDIO_OBJECT_TYPE_DYNAMIC, event);
        assert_eq!(
            (calls.ActivateSpatialAudioStream)(
                client,
                &blob(&bad),
                &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                &mut stream
            ),
            E_INVALIDARG
        );
        let no_event = stream_params(format, FL | FR, ptr::null_mut());
        assert_eq!(
            (calls.ActivateSpatialAudioStream)(
                client,
                &blob(&no_event),
                &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                &mut stream
            ),
            E_INVALIDARG
        );
        let wrong = stream_params(&stereo, FL | FR, event);
        assert_eq!(
            (calls.ActivateSpatialAudioStream)(
                client,
                &blob(&wrong),
                &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                &mut stream
            ),
            AUDCLNT_E_UNSUPPORTED_FORMAT
        );
        assert_eq!(
            (calls.ActivateSpatialAudioStream)(
                client,
                &blob(&params),
                &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                &mut stream
            ),
            S_OK
        );
        let stream = stream.cast::<RenderStream>();
        let scalls = STREAMS.get(stream).expect("a live stream").vtable;

        let mut object = ptr::null_mut();
        assert_eq!(
            (scalls.ActivateSpatialAudioObject)(stream, AUDIO_OBJECT_TYPE_DYNAMIC, &mut object),
            SPTLAUDCLNT_E_NO_MORE_OBJECTS
        );
        assert_eq!(
            (scalls.ActivateSpatialAudioObject)(
                stream,
                AUDIO_OBJECT_TYPE_FRONT_CENTER,
                &mut object
            ),
            SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE
        );
        let mut left = ptr::null_mut();
        let mut right = ptr::null_mut();
        assert_eq!(
            (scalls.ActivateSpatialAudioObject)(stream, FL, &mut left),
            S_OK
        );
        assert_eq!(
            (scalls.ActivateSpatialAudioObject)(stream, FR, &mut right),
            S_OK
        );
        assert_eq!(
            (scalls.ActivateSpatialAudioObject)(stream, FL, &mut object),
            SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE
        );
        let ocalls = OBJECTS.get(left).expect("a live object").vtable;
        let mut kind = 0;
        assert_eq!((ocalls.GetAudioObjectType)(right, &mut kind), S_OK);
        assert_eq!(kind, FR);

        let (mut buffer, mut bytes) = (ptr::null_mut(), 0);
        assert_eq!(
            (ocalls.GetBuffer)(left, &mut buffer, &mut bytes),
            SPTLAUDCLNT_E_OUT_OF_ORDER
        );
        assert_eq!(
            (scalls.EndUpdatingAudioObjects)(stream),
            SPTLAUDCLNT_E_OUT_OF_ORDER
        );
        assert_eq!((scalls.Start)(stream), S_OK);

        let written = |stream: *mut RenderStream| {
            let audio = STREAMS.get(stream).expect("a live stream").audio();
            // SAFETY: the live stream's `audio` is the `IAudioClient` `open_stream` made, which
            // the stream holds a reference on.
            let core = unsafe { &(*audio).inner };
            lock(&core.stream)
                .as_ref()
                .map(|s| s.sink.stats().frames_written)
                .unwrap()
        };
        let begin = |stream: *mut RenderStream| {
            assert_eq!(pengvin_win32::sync::WaitForSingleObject(event, 1000), 0);
            let (mut available, mut frames) = (9, 0);
            let hr = (scalls.BeginUpdatingAudioObjects)(stream, &mut available, &mut frames);
            (hr, available, frames)
        };
        let before = written(stream);
        for _ in 0..3 {
            let (hr, available, frames) = begin(stream);
            assert_eq!(hr, S_OK);
            assert_eq!((available, frames), (0, 256));
            let (mut available, mut frames) = (9, 0);
            assert_eq!(
                (scalls.BeginUpdatingAudioObjects)(stream, &mut available, &mut frames),
                SPTLAUDCLNT_E_OUT_OF_ORDER
            );
            for object in [left, right] {
                assert_eq!((ocalls.GetBuffer)(object, &mut buffer, &mut bytes), S_OK);
                assert_eq!(bytes, 256 * 4);
                // SAFETY: `GetBuffer` lent `buffer` for `bytes` = 256 * 4 bytes, until
                // `EndUpdatingAudioObjects`.
                let samples = unsafe { std::slice::from_raw_parts_mut(buffer.cast::<f32>(), 256) };
                samples.fill(if object == left { 0.25 } else { -0.5 });
            }
            assert_eq!((scalls.EndUpdatingAudioObjects)(stream), S_OK);
        }
        assert_eq!(written(stream) - before, 3 * 256);

        assert_eq!(
            (ocalls.SetPosition)(left, 0.0, 0.0, -1.0),
            SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED
        );
        assert_eq!((ocalls.SetVolume)(left, 0.5), S_OK);
        assert_eq!((ocalls.SetEndOfStream)(left, 0), S_OK);
        assert_eq!(begin(stream).0, S_OK);
        assert_eq!((scalls.EndUpdatingAudioObjects)(stream), S_OK);
        let mut active = 1;
        assert_eq!((ocalls.IsActive)(left, &mut active), S_OK);
        assert_eq!(active, 0);
        assert_eq!(begin(stream).0, S_OK);
        assert_eq!(
            (ocalls.GetBuffer)(left, &mut buffer, &mut bytes),
            SPTLAUDCLNT_E_RESOURCES_INVALIDATED
        );
        assert_eq!((scalls.EndUpdatingAudioObjects)(stream), S_OK);

        let mut clock = ptr::null_mut();
        assert_eq!(
            (scalls.GetService)(stream, &IID_IAUDIO_CLOCK, &mut clock),
            S_OK
        );
        assert!(!clock.is_null());
        let mut clock2 = ptr::null_mut();
        assert_eq!(
            (scalls.GetService)(stream, &IID_IAUDIO_CLOCK2, &mut clock2),
            S_OK
        );
        assert!(!clock2.is_null());
        // SAFETY: `clock2` is a live `IAudioClock2` returned by `GetService`.
        unsafe {
            let c2 = clock2.cast::<super::IAudioClock2>();
            let mut dev_pos = u64::MAX;
            let mut qpc = 0u64;
            assert_eq!(
                ((*c2).vtable.GetDevicePosition)(c2, &mut dev_pos, &mut qpc),
                S_OK
            );
            assert!(qpc > 0);
            assert_eq!(((*c2).vtable.Release)(c2), 0);
        }
        assert_eq!((scalls.Reset)(stream), SPTLAUDCLNT_E_STREAM_NOT_STOPPED);
        assert_eq!((scalls.Stop)(stream), S_OK);
        assert_eq!((scalls.Reset)(stream), S_OK);
        // SAFETY: `clock` is the live `IAudioClock` `GetService` just gave; released once.
        unsafe {
            ((*clock.cast::<IAudioClock>()).vtable.Release)(clock.cast());
        }
        assert_eq!((ocalls.Release)(left), 0);
        assert_eq!((ocalls.Release)(right), 0);
        assert_eq!((scalls.Release)(stream), 0);
        assert_eq!((fcalls.Release)(formats), 1);
        assert_eq!((calls.Release)(client), 0);
        assert_eq!(pengvin_win32::sync::CloseHandle(event), 1);
        // SAFETY: `device` is the live endpoint from `spatial_client`; released once.
        unsafe { ((*device).vtable.Release)(device) };
    }

}
