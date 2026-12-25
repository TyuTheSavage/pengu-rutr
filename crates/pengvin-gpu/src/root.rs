//! Console-only flags (bits 24..31) are serialized as given: they decide where a stage finds its
//! root arguments (`d3d12x::root_layout`).

use bytemuck::{Pod, Zeroable};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use crate::object::{
    self, E_INVALIDARG, HRESULT, Iid, Object, ROOT_SIGNATURE, S_OK, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;
pub use crate::root_signature::{
    DescriptorRange, DescriptorRange1, RootConstants, RootDescriptor1, StaticSamplerDesc,
    StaticSamplerDesc1,
};
use crate::root_signature::{
    PARAM_32BIT_CONSTANTS, PARAM_CBV, PARAM_DESCRIPTOR_TABLE, PARAM_SRV, PARAM_UAV, ParsedParam,
    ParsedRootSignature, RANGE_CBV, RANGE_SAMPLER, RANGE_SRV, RANGE_UAV, VERSION_1_0, VERSION_1_1,
    VERSION_1_2, parse_dxbc_rts0, read_u32, version_supported,
};

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// `ID3DBlob` / `ID3D10Blob` (`8ba5fb08-5195-40e2-ac58-0d989c3a0102`).
const BLOB_IID: Iid = guid(
    0x8ba5fb08,
    0x5195,
    0x40e2,
    [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
);

/// `ID3D12RootSignatureDeserializer` (`34ab647b-3cc8-46ac-841b-c0965645c046`).
const DESERIALIZER_IID: Iid = guid(
    0x34ab647b,
    0x3cc8,
    0x46ac,
    [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
);

/// `ID3D12VersionedRootSignatureDeserializer` (`7f91ce67-090c-4bb7-b78e-ed8ff2e31da0`).
const VERSIONED_DESERIALIZER_IID: Iid = guid(
    0x7f91ce67,
    0x090c,
    0x4bb7,
    [0xb7, 0x8e, 0xed, 0x8f, 0xf2, 0xe3, 0x1d, 0xa0],
);

#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootDescriptor {
    pub shader_register: u32,
    pub register_space: u32,
}

impl From<RootDescriptor1> for RootDescriptor {
    fn from(d: RootDescriptor1) -> Self {
        Self {
            shader_register: d.shader_register,
            register_space: d.register_space,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RangeTable<R> {
    pub num_descriptor_ranges: u32,
    pub descriptor_ranges: *const R,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Payload<R: Copy, D: Copy> {
    pub descriptor_table: RangeTable<R>,
    pub constants: RootConstants,
    pub descriptor: D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Parameter<R: Copy, D: Copy> {
    pub parameter_type: u32,
    pub payload: Payload<R, D>,
    pub shader_visibility: u32,
}

pub type RootDescriptorTable = RangeTable<DescriptorRange>;
pub type RootDescriptorTable1 = RangeTable<DescriptorRange1>;
pub type RootParameterPayload = Payload<DescriptorRange, RootDescriptor>;
pub type RootParameter1Payload = Payload<DescriptorRange1, RootDescriptor1>;
pub type RootParameter = Parameter<DescriptorRange, RootDescriptor>;
pub type RootParameter1 = Parameter<DescriptorRange1, RootDescriptor1>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    pub parameter_count: u32,
    pub parameters: *const c_void,
    pub sampler_count: u32,
    pub samplers: *const c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    version: u32,
    desc: Desc,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<DescriptorRange>() == 20);
    assert!(size_of::<DescriptorRange1>() == 24);
    assert!(size_of::<RootDescriptorTable>() == 16);
    assert!(size_of::<RootDescriptorTable1>() == 16);
    assert!(size_of::<RootConstants>() == 12);
    assert!(size_of::<RootDescriptor>() == 8);
    assert!(size_of::<RootDescriptor1>() == 12);
    assert!(size_of::<RootParameter>() == 32);
    assert!(std::mem::offset_of!(RootParameter, payload) == 8);
    assert!(std::mem::offset_of!(RootParameter, shader_visibility) == 24);
    assert!(size_of::<RootParameter1>() == 32);
    assert!(std::mem::offset_of!(RootParameter1, payload) == 8);
    assert!(std::mem::offset_of!(RootParameter1, shader_visibility) == 24);
    assert!(size_of::<StaticSamplerDesc>() == 52);
    assert!(size_of::<StaticSamplerDesc1>() == 56);
    assert!(size_of::<Desc>() == 40);
    assert!(size_of::<VersionedDesc>() == 48);
    assert!(std::mem::offset_of!(Desc, parameter_count) == 0);
    assert!(std::mem::offset_of!(Desc, parameters) == 8);
    assert!(std::mem::offset_of!(Desc, sampler_count) == 16);
    assert!(std::mem::offset_of!(Desc, samplers) == 24);
    assert!(std::mem::offset_of!(Desc, flags) == 32);
    assert!(std::mem::offset_of!(VersionedDesc, version) == 0);
    assert!(std::mem::offset_of!(VersionedDesc, desc) == 8);
};

fn dxbc_checksum(dxbc: &[u8]) -> [u8; 16] {
    debug_assert!(dxbc.len() > 20);
    let payload = &dxbc[20..];
    let length = payload.len();
    let num_bits = (length as u32).wrapping_mul(8);
    let num_bits2 = (num_bits >> 2) | 1;
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

    let leftover = length % 64;
    let full = length - leftover;
    md5::block_api::compress(&mut state, payload[..full].as_chunks::<64>().0);

    let tail = &payload[full..];
    if leftover >= 56 {
        let mut b1 = [0u8; 64];
        b1[..leftover].copy_from_slice(tail);
        b1[leftover] = 0x80;
        md5::block_api::compress(&mut state, &[b1]);

        let mut b2 = [0u8; 64];
        b2[0..4].copy_from_slice(&num_bits.to_le_bytes());
        b2[60..64].copy_from_slice(&num_bits2.to_le_bytes());
        md5::block_api::compress(&mut state, &[b2]);
    } else {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&num_bits.to_le_bytes());
        b[4..4 + leftover].copy_from_slice(tail);
        b[4 + leftover] = 0x80;
        b[60..64].copy_from_slice(&num_bits2.to_le_bytes());
        md5::block_api::compress(&mut state, &[b]);
    }

    let mut out = [0u8; 16];
    for (i, w) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn validate_range_types(types: impl Iterator<Item = u32>) -> Result<(), &'static str> {
    let mut have_view = false;
    let mut have_sampler = false;
    for rt in types {
        match rt {
            RANGE_SRV | RANGE_UAV | RANGE_CBV => have_view = true,
            RANGE_SAMPLER => have_sampler = true,
            _ => return Err("invalid descriptor range type"),
        }
    }
    if have_view && have_sampler {
        return Err("samplers cannot be mixed with CBVs/SRVs/UAVs in a descriptor table");
    }
    Ok(())
}

unsafe fn array<'a, T>(ptr: *const T, count: usize) -> &'a [T] {
    if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, count) }
    }
}

unsafe fn serialize_versioned_bytes(desc: &VersionedDesc) -> Result<Vec<u8>, &'static str> {
    let root = &desc.desc;
    if !version_supported(desc.version) {
        return Err("unsupported root signature version");
    }
    if root.parameter_count != 0 && root.parameters.is_null() {
        return Err("null root parameter array with non-zero count");
    }
    if root.sampler_count != 0 && root.samplers.is_null() {
        return Err("null static sampler array with non-zero count");
    }

    let mut data = Vec::with_capacity(
        24 + root.parameter_count as usize * 32 + root.sampler_count as usize * 56,
    );
    let mut header = [
        desc.version,
        root.parameter_count,
        24,
        root.sampler_count,
        0,
        root.flags,
    ];
    data.resize(size_of_val(&header) + 12 * root.parameter_count as usize, 0);
    if desc.version == VERSION_1_0 {
        let params = unsafe {
            array(
                root.parameters.cast::<RootParameter>(),
                root.parameter_count as usize,
            )
        };
        unsafe { encode_parameters(params, &mut data)? };
    } else {
        let params = unsafe {
            array(
                root.parameters.cast::<RootParameter1>(),
                root.parameter_count as usize,
            )
        };
        unsafe { encode_parameters(params, &mut data)? };
    }
    header[4] = data.len() as u32;
    data[..size_of_val(&header)].copy_from_slice(bytemuck::bytes_of(&header));
    let size = if desc.version == VERSION_1_2 {
        size_of::<StaticSamplerDesc1>()
    } else {
        size_of::<StaticSamplerDesc>()
    };
    let samplers = unsafe {
        array(
            root.samplers.cast::<u8>(),
            root.sampler_count as usize * size,
        )
    };
    data.extend_from_slice(samplers);
    let mut out = pengvin_shader::dxbc::build(&[(pengvin_shader::dxbc::FourCC(*b"RTS0"), &data)]);
    let checksum = dxbc_checksum(&out);
    out[4..20].copy_from_slice(&checksum);
    Ok(out)
}

unsafe fn encode_parameters<R: Pod + Into<DescriptorRange1>, D: Pod>(
    params: &[Parameter<R, D>],
    data: &mut Vec<u8>,
) -> Result<(), &'static str> {
    for (i, p) in params.iter().enumerate() {
        let at = 24 + 12 * i;
        let header = [p.parameter_type, p.shader_visibility, data.len() as u32];
        data[at..at + 12].copy_from_slice(bytemuck::bytes_of(&header));
        match p.parameter_type {
            PARAM_DESCRIPTOR_TABLE => {
                let table = unsafe { p.payload.descriptor_table };
                let n = table.num_descriptor_ranges;
                if n != 0 && table.descriptor_ranges.is_null() {
                    return Err("null descriptor range array with non-zero count");
                }
                let ranges = unsafe { array(table.descriptor_ranges, n as usize) };
                validate_range_types(ranges.iter().map(|r| (*r).into().range_type))?;
                data.extend_from_slice(bytemuck::bytes_of(&[n, data.len() as u32 + 8]));
                data.extend_from_slice(bytemuck::cast_slice(ranges));
            }
            PARAM_32BIT_CONSTANTS => {
                data.extend_from_slice(bytemuck::bytes_of(unsafe { &p.payload.constants }))
            }
            PARAM_CBV | PARAM_SRV | PARAM_UAV => {
                data.extend_from_slice(bytemuck::bytes_of(unsafe { &p.payload.descriptor }))
            }
            _ => return Err("unknown root parameter type"),
        }
    }
    Ok(())
}

struct View<R: Copy, D: Copy, S> {
    desc: VersionedDesc,
    _params: Box<[Parameter<R, D>]>,
    _ranges: Vec<Box<[R]>>,
    _samplers: Box<[S]>,
}

fn pointer<T>(values: &[T]) -> *const T {
    if values.is_empty() {
        std::ptr::null()
    } else {
        values.as_ptr()
    }
}

impl<R, D, S> View<R, D, S>
where
    R: Copy + From<DescriptorRange1>,
    D: Copy + From<RootDescriptor1>,
    S: From<StaticSamplerDesc1>,
{
    fn new(root: &ParsedRootSignature, version: u32) -> Self {
        let mut tables = Vec::new();
        let params: Box<[_]> = root
            .parameters
            .iter()
            .map(|p| {
                let (parameter_type, payload) = match &p.body {
                    ParsedParam::Table(ranges) => {
                        let values: Box<[R]> = ranges.iter().copied().map(R::from).collect();
                        let descriptor_table = RangeTable {
                            num_descriptor_ranges: values.len() as u32,
                            descriptor_ranges: pointer(&values),
                        };
                        tables.push(values);
                        (PARAM_DESCRIPTOR_TABLE, Payload { descriptor_table })
                    }
                    ParsedParam::Constants(c) => (PARAM_32BIT_CONSTANTS, Payload { constants: *c }),
                    ParsedParam::Descriptor { kind, desc } => (
                        *kind,
                        Payload {
                            descriptor: D::from(*desc),
                        },
                    ),
                };
                Parameter {
                    parameter_type,
                    payload,
                    shader_visibility: p.visibility,
                }
            })
            .collect();
        let samplers: Box<[_]> = root.samplers.iter().copied().map(S::from).collect();
        let desc = Desc {
            parameter_count: params.len() as u32,
            parameters: pointer(&params).cast(),
            sampler_count: samplers.len() as u32,
            samplers: pointer(&samplers).cast(),
            flags: root.flags,
        };
        Self {
            desc: VersionedDesc { version, desc },
            _params: params,
            _ranges: tables,
            _samplers: samplers,
        }
    }
}

#[repr(C)]
struct Blob {
    object: Object,
    data: Box<[u8]>,
}

fn new_blob(bytes: Vec<u8>) -> *mut c_void {
    let blob = Box::new(Blob {
        object: Object::new(&BLOB_FUNCTIONS),
        data: bytes.into_boxed_slice(),
    });
    let raw = Box::into_raw(blob);
    object::add_ref(raw.cast());
    raw.cast()
}

extern "win64" fn blob_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &[BLOB_IID]).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}

extern "win64" fn blob_release(this: This) -> u32 {
    object::release_boxed::<Blob>(this)
}

extern "win64" fn blob_buffer_pointer(this: This) -> *mut c_void {
    let blob = unsafe { &*this.cast::<Blob>() };
    blob.data.as_ptr().cast_mut().cast()
}

extern "win64" fn blob_buffer_size(this: This) -> usize {
    let blob = unsafe { &*this.cast::<Blob>() };
    blob.data.len()
}

pub(crate) static BLOB_FUNCTIONS: Table<8> = {
    let mut f = object::missing_table::<ROOT_SIGNATURE, 8>();
    f[0] = blob_query as *const ();
    f[2] = blob_release as *const ();
    f[3] = blob_buffer_pointer as *const (); // 0x18
    f[4] = blob_buffer_size as *const (); // 0x20
    Table(f)
};

type V10 = View<DescriptorRange, RootDescriptor, StaticSamplerDesc>;
type V11 = View<DescriptorRange1, RootDescriptor1, StaticSamplerDesc>;
type V12 = View<DescriptorRange1, RootDescriptor1, StaticSamplerDesc1>;

#[repr(C)]
struct Deserializer {
    object: Object,
    parsed: ParsedRootSignature,
    v10: OnceLock<Box<V10>>,
    v11: OnceLock<Box<V11>>,
    v12: OnceLock<Box<V12>>,
}

impl Deserializer {
    fn view(&self, version: u32) -> Option<&VersionedDesc> {
        let source = &self.parsed;
        Some(match version {
            VERSION_1_0 => {
                &self
                    .v10
                    .get_or_init(|| Box::new(V10::new(source, version)))
                    .desc
            }
            VERSION_1_1 => {
                &self
                    .v11
                    .get_or_init(|| Box::new(V11::new(source, version)))
                    .desc
            }
            VERSION_1_2 => {
                &self
                    .v12
                    .get_or_init(|| Box::new(V12::new(source, version)))
                    .desc
            }
            _ => return None,
        })
    }
}

extern "win64" fn deserializer_query<const VERSIONED: bool>(
    this: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let interface = if VERSIONED {
        VERSIONED_DESERIALIZER_IID
    } else {
        DESERIALIZER_IID
    };
    object::answer(
        ROOT_SIGNATURE,
        iid,
        object::is(iid, &[interface]).then_some(this),
        out,
    )
}

extern "win64" fn deserializer_release(this: This) -> u32 {
    object::release_boxed::<Deserializer>(this)
}

extern "win64" fn get_desc(this: This) -> *const Desc {
    let d = unsafe { &*this.cast::<Deserializer>() };
    &d.view(VERSION_1_0).unwrap().desc
}

extern "win64" fn get_desc_at_version(
    this: This,
    version: u32,
    out: *mut *const VersionedDesc,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let d = unsafe { &*this.cast::<Deserializer>() };
    let value = d.view(version);
    unsafe { out.write(value.map_or(std::ptr::null(), std::ptr::from_ref)) };
    if value.is_some() { S_OK } else { E_INVALIDARG }
}

extern "win64" fn get_unconverted_desc(this: This) -> *const VersionedDesc {
    let d = unsafe { &*this.cast::<Deserializer>() };
    d.view(d.parsed.version).unwrap()
}

const fn deserializer_table<const VERSIONED: bool>() -> Table<8> {
    let mut f = object::missing_table::<ROOT_SIGNATURE, 8>();
    f[0] = deserializer_query::<VERSIONED> as *const ();
    f[2] = deserializer_release as *const ();
    if VERSIONED {
        f[3] = get_desc_at_version as *const ();
        f[4] = get_unconverted_desc as *const ();
    } else {
        f[3] = get_desc as *const ();
    }
    Table(f)
}

pub(crate) static DESERIALIZER_FUNCTIONS: Table<8> = deserializer_table::<false>();
pub(crate) static VERSIONED_DESERIALIZER_FUNCTIONS: Table<8> = deserializer_table::<true>();

fn write_error_blob(error: *mut *mut c_void, message: &str) {
    if !error.is_null() {
        let mut bytes = message.as_bytes().to_vec();
        bytes.push(0);
        unsafe { error.write(new_blob(bytes)) };
    }
}

/// # Safety
///
/// `desc` is null or a readable [`Desc`] whose parameter and sampler arrays, and every range
/// array they name, hold the counts it states. `blob` and `error` are each null or valid to write
/// a pointer.
/// Each parameter's `payload` must have the initialized union variant selected by `param_type`.
pub unsafe extern "win64" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    let desc = unsafe { desc.as_ref() }
        .filter(|_| version == VERSION_1_0)
        .map(|&desc| VersionedDesc { version, desc });
    let ptr = desc.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    unsafe { serialize_versioned(ptr, blob, error) }
}

/// # Safety
///
/// `desc` is null or a readable [`VersionedDesc`] whose arrays, of the layout its version
/// names, hold the counts it states. `blob` and `error` are each null or valid to write a pointer.
/// Each parameter's `payload` must have the initialized union variant selected by `param_type`.
pub unsafe extern "win64" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    if !error.is_null() {
        unsafe { error.write(std::ptr::null_mut()) };
    }
    if !blob.is_null() {
        unsafe { blob.write(std::ptr::null_mut()) };
    }
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if blob.is_null() {
        return E_INVALIDARG;
    }
    match unsafe { serialize_versioned_bytes(&desc) } {
        Ok(bytes) => {
            unsafe { blob.write(new_blob(bytes)) };
            S_OK
        }
        Err(why) => {
            tracing::warn!(
                why,
                version = desc.version,
                "D3D12SerializeVersionedRootSignature failed"
            );
            write_error_blob(error, why);
            E_INVALIDARG
        }
    }
}

/// # Safety
///
/// `blob` is null or valid to read `size` bytes; `iid` is null or readable; `out` is null or
/// valid to write a pointer.
pub unsafe extern "win64" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    unsafe { deserialize(blob, size, iid, out, false) }
}

/// # Safety
///
/// `blob` is null or valid to read `size` bytes; `iid` is null or readable; `out` is null or
/// valid to write a pointer.
pub unsafe extern "win64" fn create_versioned_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    unsafe { deserialize(blob, size, iid, out, true) }
}

unsafe fn deserialize(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
    versioned: bool,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { out.write(std::ptr::null_mut()) };
    if blob.is_null() || size == 0 || iid.is_null() {
        return E_INVALIDARG;
    }
    let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
    let Some(parsed) = parse_dxbc_rts0(bytes) else {
        return E_INVALIDARG;
    };
    let (table, interface) = if versioned || unsafe { *iid } == VERSIONED_DESERIALIZER_IID {
        (
            &VERSIONED_DESERIALIZER_FUNCTIONS,
            VERSIONED_DESERIALIZER_IID,
        )
    } else {
        (&DESERIALIZER_FUNCTIONS, DESERIALIZER_IID)
    };
    let reader = Box::new(Deserializer {
        object: Object::new(table),
        parsed,
        v10: OnceLock::new(),
        v11: OnceLock::new(),
        v12: OnceLock::new(),
    });
    object::hand_out(ROOT_SIGNATURE, reader, iid, &[interface], out.cast())
}

#[repr(C)]
struct RootSignature {
    object: Object,
    signature: Box<[u8]>,
    flags: Option<u32>,
    graphics_layout: OnceLock<Option<Arc<crate::d3d12x::RootLayout>>>,
    compute_layout: OnceLock<Option<Arc<crate::d3d12x::RootLayout>>>,
}

pub(crate) fn flags(this: This) -> Option<u32> {
    unsafe { this.cast::<RootSignature>().as_ref() }?.flags
}

pub(crate) fn cached_layout(
    this: This,
    compute: bool,
) -> (Option<Arc<crate::d3d12x::RootLayout>>, u32) {
    if this.is_null() {
        return (None, 0);
    }
    let root = unsafe { &*(this as *const RootSignature) };
    let slot = if compute {
        &root.compute_layout
    } else {
        &root.graphics_layout
    };
    let layout = slot
        .get_or_init(|| crate::d3d12x::root_layout(&root.signature, compute).map(Arc::new))
        .clone();
    (layout, root.flags.unwrap_or_default())
}

fn rts0(blob: &[u8]) -> Option<&[u8]> {
    if !blob.starts_with(b"DXBC") {
        return Some(blob);
    }
    let parts = read_u32(blob, 28)? as usize;
    for k in 0..parts.min(64) {
        let off = read_u32(blob, 32 + 4 * k)? as usize;
        if blob.get(off..off + 4) == Some(b"RTS0") {
            let size = read_u32(blob, off + 4)? as usize;
            return blob.get(off + 8..off + 8 + size);
        }
    }
    None
}

pub(crate) fn blob_flags(blob: &[u8]) -> Option<u32> {
    read_u32(rts0(blob)?, 20)
}

pub(crate) extern "win64" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) };
    let signature = rts0(blob).unwrap_or_default();
    let flags = read_u32(signature, 20);
    tracing::debug!(size, flags = ?flags.map(|f| format!("{f:#x}")), "root signature");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        signature: signature.into(),
        flags,
        graphics_layout: OnceLock::new(),
        compute_layout: OnceLock::new(),
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
pub(crate) static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = crate::device::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{slot, E_NOINTERFACE};
    use crate::root_signature::{V10_DEFAULT_DESCRIPTOR_FLAGS, V10_DEFAULT_RANGE_FLAGS};

    const OTHER_IID: Iid = guid(0x5a5a_5a5a, 0x5a5a, 0x5a5a, [0x5a; 8]);

    fn blob_slice<'a>(blob: This) -> &'a [u8] {
        let data = slot::<extern "win64" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "win64" fn(This) -> usize>(blob, 0x20)(blob);
        assert!(!data.is_null() && size > 0);
        unsafe { std::slice::from_raw_parts(data, size) }
    }

    fn release_com(obj: This) -> u32 {
        slot::<extern "win64" fn(This) -> u32>(obj, 0x10)(obj)
    }

    #[test]
    fn v1_0_serialize_deserialize_and_root_layout_round_trip() {
        let ranges = [
            DescriptorRange {
                range_type: RANGE_SRV,
                num_descriptors: 4,
                base_shader_register: 0,
                register_space: 0,
                offset_in_descriptors_from_table_start: 0,
            },
            DescriptorRange {
                range_type: RANGE_UAV,
                num_descriptors: 2,
                base_shader_register: 1,
                register_space: 3,
                offset_in_descriptors_from_table_start: u32::MAX,
            },
        ];
        let descriptor = |parameter_type, shader_register, register_space, shader_visibility| RootParameter {
            parameter_type,
            payload: RootParameterPayload { descriptor: RootDescriptor { shader_register, register_space } },
            shader_visibility,
        };
        let params = [
            RootParameter {
                parameter_type: PARAM_DESCRIPTOR_TABLE,
                payload: RootParameterPayload {
                    descriptor_table: RootDescriptorTable {
                        num_descriptor_ranges: ranges.len() as u32,
                        descriptor_ranges: ranges.as_ptr(),
                    },
                },
                shader_visibility: 5,
            },
            RootParameter {
                parameter_type: PARAM_32BIT_CONSTANTS,
                payload: RootParameterPayload {
                    constants: RootConstants {
                        shader_register: 2,
                        register_space: 1,
                        num_32bit_values: 4,
                    },
                },
                shader_visibility: 0,
            },
            descriptor(PARAM_CBV, 0, 0, 1),
            descriptor(PARAM_SRV, 5, 2, 0),
            descriptor(PARAM_UAV, 7, 4, 0),
        ];
        let samplers = [StaticSamplerDesc {
            filter: 0x15,
            address_u: 1,
            address_v: 2,
            address_w: 3,
            mip_lod_bias: -0.5,
            max_anisotropy: 8,
            comparison_func: 4,
            border_color: 2,
            min_lod: 0.0,
            max_lod: 13.0,
            shader_register: 3,
            register_space: 1,
            shader_visibility: 5,
        }];
        let desc = Desc {
            parameter_count: params.len() as u32,
            parameters: params.as_ptr().cast(),
            sampler_count: samplers.len() as u32,
            samplers: samplers.as_ptr().cast(),
            flags: 0x0100_0c01,
        };
        let (mut blob_ptr, mut err) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: local inputs and out slots, with the lengths they state.
        assert_eq!(unsafe { serialize(&desc, VERSION_1_0, &mut blob_ptr, &mut err) }, S_OK);
        assert!(err.is_null());
        let blob_obj = blob_ptr.cast_const().cast::<Object>();

        let qi = slot::<extern "win64" fn(This, *const Iid, *mut This) -> HRESULT>(blob_obj, 0);
        let mut queried = std::ptr::null();
        assert_eq!(qi(blob_obj, &BLOB_IID, &mut queried), S_OK);
        assert!(std::ptr::eq(queried, blob_obj));
        assert_eq!(release_com(queried), 1);
        assert_eq!(qi(blob_obj, &OTHER_IID, &mut queried), E_NOINTERFACE);
        assert!(queried.is_null());

        let bytes = blob_slice(blob_obj);
        let parsed_dxbc = pengvin_shader::Container::parse(bytes).unwrap();
        assert!(parsed_dxbc.part(pengvin_shader::FourCC(*b"RTS0")).is_some());

        let mut root_obj = std::ptr::null();
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                bytes.as_ptr(),
                bytes.len(),
                &ROOT_SIGNATURE_IIDS[0],
                &mut root_obj,
            ),
            S_OK
        );
        assert_eq!(flags(root_obj), Some(0x0100_0c01));
        let (layout, bound_flags) = cached_layout(root_obj, true);
        assert_eq!(bound_flags, 0x0100_0c01);
        let layout = layout.unwrap();
        assert_eq!(layout.uav_tables, [crate::d3d12x::UavTableRange { param: 0, offset: 4, count: 2 }]);
        assert_eq!(layout.params.len(), 5);
        assert!(layout.memory);
        assert_eq!(layout.end, crate::d3d12x::COMPUTE_USER_LIMIT);
        assert_eq!(layout.spill_dwords, 11);
        assert_eq!(layout.params[0].location, crate::d3d12x::RootLocation::Spill(0));
        assert_eq!(layout.params[4].location, crate::d3d12x::RootLocation::Spill(9));

        let mut deser_ptr = std::ptr::null_mut();
        // SAFETY: local inputs and out slots, with the lengths they state.
        assert_eq!(
            unsafe {
                create_deserializer(bytes.as_ptr(), bytes.len(), &DESERIALIZER_IID, &mut deser_ptr)
            },
            S_OK
        );
        let deser = deser_ptr.cast_const().cast::<Object>();
        let get_desc = slot::<extern "win64" fn(This) -> *const Desc>(deser, 0x18);
        let read = unsafe { &*get_desc(deser) };
        assert_eq!(read.parameter_count, 5);
        assert_eq!(read.sampler_count, 1);
        assert_eq!(read.flags, 0x0100_0c01);

        let read_params =
            unsafe { std::slice::from_raw_parts(read.parameters.cast::<RootParameter>(), 5) };
        assert_eq!(read_params[0].parameter_type, PARAM_DESCRIPTOR_TABLE);
        assert_eq!(read_params[0].shader_visibility, 5);
        let tbl = unsafe { read_params[0].payload.descriptor_table };
        assert_eq!(tbl.num_descriptor_ranges, 2);
        let read_ranges = unsafe { std::slice::from_raw_parts(tbl.descriptor_ranges, 2) };
        assert_eq!(read_ranges, &ranges);

        assert_eq!(read_params[1].parameter_type, PARAM_32BIT_CONSTANTS);
        assert_eq!(unsafe { read_params[1].payload.constants }, unsafe { params[1].payload.constants });
        for (actual, input) in read_params[2..].iter().zip(&params[2..]) {
            assert_eq!(actual.parameter_type, input.parameter_type);
            assert_eq!(actual.shader_visibility, input.shader_visibility);
            assert_eq!(unsafe { actual.payload.descriptor }, unsafe { input.payload.descriptor });
        }

        let read_samplers =
            unsafe { std::slice::from_raw_parts(read.samplers.cast::<StaticSamplerDesc>(), 1) };
        assert_eq!(read_samplers[0], samplers[0]);

        let mut vdeser_ptr = std::ptr::null_mut();
        // SAFETY: local inputs and out slots, with the lengths they state.
        assert_eq!(
            unsafe {
                create_versioned_deserializer(
                    bytes.as_ptr(),
                    bytes.len(),
                    &VERSIONED_DESERIALIZER_IID,
                    &mut vdeser_ptr
                )
            },
            S_OK
        );
        let vdeser = vdeser_ptr.cast_const().cast::<Object>();
        let get_at = slot::<
            extern "win64" fn(This, u32, *mut *const VersionedDesc) -> HRESULT,
        >(vdeser, 0x18);
        let get_unconverted =
            slot::<extern "win64" fn(This) -> *const VersionedDesc>(vdeser, 0x20);
        assert_eq!(unsafe { &*get_unconverted(vdeser) }.version, VERSION_1_0);

        let mut v11_ptr = std::ptr::null();
        assert_eq!(get_at(vdeser, VERSION_1_1, &mut v11_ptr), S_OK);
        let v11 = unsafe { &*v11_ptr };
        assert_eq!(v11.version, VERSION_1_1);
        let v11_params =
            unsafe { std::slice::from_raw_parts(v11.desc.parameters.cast::<RootParameter1>(), 5) };
        let v11_tbl = unsafe { v11_params[0].payload.descriptor_table };
        let v11_ranges = unsafe { std::slice::from_raw_parts(v11_tbl.descriptor_ranges, 2) };
        assert_eq!(v11_ranges[0].flags, V10_DEFAULT_RANGE_FLAGS);
        assert_eq!(v11_ranges[1].flags, V10_DEFAULT_RANGE_FLAGS);
        assert_eq!(
            unsafe { v11_params[2].payload.descriptor }.flags,
            V10_DEFAULT_DESCRIPTOR_FLAGS
        );
        assert_eq!(get_at(vdeser, 99, &mut v11_ptr), E_INVALIDARG);
        assert!(v11_ptr.is_null());

        assert_eq!(release_com(vdeser), 0);
        assert_eq!(release_com(deser), 0);
        assert_eq!(release_com(root_obj), 0);
        assert_eq!(release_com(blob_obj), 0);
    }
}
