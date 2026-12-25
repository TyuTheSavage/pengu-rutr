use bytemuck::{Pod, Zeroable};

pub const VERSION_1_0: u32 = 1;
pub const VERSION_1_1: u32 = 2;
pub const VERSION_1_2: u32 = 3;

pub const PARAM_DESCRIPTOR_TABLE: u32 = 0;
pub const PARAM_32BIT_CONSTANTS: u32 = 1;
pub const PARAM_CBV: u32 = 2;
pub const PARAM_SRV: u32 = 3;
pub const PARAM_UAV: u32 = 4;

pub const RANGE_SRV: u32 = 0;
pub const RANGE_UAV: u32 = 1;
pub const RANGE_CBV: u32 = 2;
pub const RANGE_SAMPLER: u32 = 3;

/// Default v1.1 flags implied by v1.0 descriptor ranges (`DESCRIPTORS_VOLATILE | DATA_VOLATILE`).
pub const V10_DEFAULT_RANGE_FLAGS: u32 = 0x1 | 0x2;
/// Default v1.1 flags implied by v1.0 root descriptors (`DATA_VOLATILE`).
pub const V10_DEFAULT_DESCRIPTOR_FLAGS: u32 = 0x2;

#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorRange {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorRange1 {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootConstants {
    pub shader_register: u32,
    pub register_space: u32,
    pub num_32bit_values: u32,
}

#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootDescriptor1 {
    pub shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy, Debug, PartialEq)]
pub struct StaticSamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy, Debug, PartialEq)]
pub struct StaticSamplerDesc1 {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
    pub flags: u32,
}

pub const fn version_supported(version: u32) -> bool {
    matches!(version, VERSION_1_0 | VERSION_1_1 | VERSION_1_2)
}

#[derive(Clone)]
pub enum ParsedParam {
    Table(Vec<DescriptorRange1>),
    Constants(RootConstants),
    Descriptor { kind: u32, desc: RootDescriptor1 },
}

#[derive(Clone)]
pub struct ParsedParameter {
    pub visibility: u32,
    pub body: ParsedParam,
}

#[derive(Clone)]
pub struct ParsedRootSignature {
    pub version: u32,
    pub parameters: Vec<ParsedParameter>,
    pub samplers: Vec<StaticSamplerDesc1>,
    pub flags: u32,
}

pub fn read_u32(data: &[u8], at: usize) -> Option<u32> {
    record(data, at)
}

fn extract_rts0_strict(data: &[u8]) -> Option<&[u8]> {
    if data.len() < 32 || !data.starts_with(b"DXBC") {
        return None;
    }
    if read_u32(data, 20)? != 1 {
        return None;
    }
    let total = read_u32(data, 24)? as usize;
    if total < 32 || total > data.len() {
        return None;
    }
    let data = &data[..total];
    let chunks = read_u32(data, 28)? as usize;
    if chunks > 256 || 32usize.checked_add(chunks.checked_mul(4)?)? > total {
        return None;
    }
    for i in 0..chunks {
        let off = read_u32(data, 32 + 4 * i)? as usize;
        let tag = data.get(off..off + 4)?;
        let size = read_u32(data, off + 4)? as usize;
        let end = off.checked_add(8)?.checked_add(size)?;
        let body = data.get(off + 8..end)?;
        if tag == b"RTS0" {
            return Some(body);
        }
    }
    None
}

fn record<T: Pod>(data: &[u8], at: usize) -> Option<T> {
    Some(bytemuck::pod_read_unaligned(
        data.get(at..at.checked_add(size_of::<T>())?)?,
    ))
}

fn records<T: Pod>(
    data: &[u8],
    at: u32,
    count: u32,
) -> Option<impl ExactSizeIterator<Item = T> + '_> {
    let start = if count == 0 { 0 } else { at as usize };
    let bytes = (count as usize).checked_mul(size_of::<T>())?;
    let data = data.get(start..start.checked_add(bytes)?)?;
    Some(
        data.chunks_exact(size_of::<T>())
            .map(bytemuck::pod_read_unaligned),
    )
}

impl From<DescriptorRange> for DescriptorRange1 {
    fn from(r: DescriptorRange) -> Self {
        Self {
            range_type: r.range_type,
            num_descriptors: r.num_descriptors,
            base_shader_register: r.base_shader_register,
            register_space: r.register_space,
            flags: V10_DEFAULT_RANGE_FLAGS,
            offset_in_descriptors_from_table_start: r.offset_in_descriptors_from_table_start,
        }
    }
}

impl From<DescriptorRange1> for DescriptorRange {
    fn from(r: DescriptorRange1) -> Self {
        Self {
            range_type: r.range_type,
            num_descriptors: r.num_descriptors,
            base_shader_register: r.base_shader_register,
            register_space: r.register_space,
            offset_in_descriptors_from_table_start: r.offset_in_descriptors_from_table_start,
        }
    }
}

pub fn table_ranges(
    data: &[u8],
    at: usize,
    version: u32,
) -> Option<impl Iterator<Item = Option<DescriptorRange1>> + '_> {
    let [count, offset] = record::<[u32; 2]>(data, at)?;
    let start = offset as usize;
    Some((0..count as usize).map(move |index| {
        if version == VERSION_1_0 {
            record::<DescriptorRange>(data, start + index * size_of::<DescriptorRange>())
                .map(Into::into)
        } else {
            record(data, start + index * size_of::<DescriptorRange1>())
        }
    }))
}

pub fn parse_dxbc_rts0(blob: &[u8]) -> Option<ParsedRootSignature> {
    let data = extract_rts0_strict(blob)?;
    let [version, count, params, sampler_count, sampler_at, flags] = record::<[u32; 6]>(data, 0)?;
    if !version_supported(version) {
        return None;
    }
    let params = records::<[u32; 3]>(data, params, count)?;
    let mut parameters = Vec::with_capacity(params.len());
    for [kind, visibility, offset] in params {
        let at = offset as usize;
        let body = match kind {
            PARAM_DESCRIPTOR_TABLE => {
                let ranges = table_ranges(data, at, version)?
                    .map(|r| r.filter(|r| r.range_type <= RANGE_SAMPLER))
                    .collect::<Option<_>>()?;
                ParsedParam::Table(ranges)
            }
            PARAM_32BIT_CONSTANTS => ParsedParam::Constants(record(data, at)?),
            PARAM_CBV | PARAM_SRV | PARAM_UAV => {
                let desc = if version == VERSION_1_0 {
                    let [shader_register, register_space] = record::<[u32; 2]>(data, at)?;
                    RootDescriptor1 {
                        shader_register,
                        register_space,
                        flags: V10_DEFAULT_DESCRIPTOR_FLAGS,
                    }
                } else {
                    record(data, at)?
                };
                ParsedParam::Descriptor { kind, desc }
            }
            _ => return None,
        };
        parameters.push(ParsedParameter { visibility, body });
    }
    let samplers = if version == VERSION_1_2 {
        records(data, sampler_at, sampler_count)?.collect()
    } else {
        records::<StaticSamplerDesc>(data, sampler_at, sampler_count)?
            .map(StaticSamplerDesc1::from)
            .collect()
    };
    Some(ParsedRootSignature {
        version,
        parameters,
        samplers,
        flags,
    })
}

const _: () =
    assert!(std::mem::offset_of!(StaticSamplerDesc1, flags) == size_of::<StaticSamplerDesc>());

impl From<StaticSamplerDesc> for StaticSamplerDesc1 {
    fn from(desc: StaticSamplerDesc) -> Self {
        let mut value = Self::zeroed();
        bytemuck::bytes_of_mut(&mut value)[..size_of::<StaticSamplerDesc>()]
            .copy_from_slice(bytemuck::bytes_of(&desc));
        value
    }
}

impl From<StaticSamplerDesc1> for StaticSamplerDesc {
    fn from(desc: StaticSamplerDesc1) -> Self {
        bytemuck::pod_read_unaligned(&bytemuck::bytes_of(&desc)[..size_of::<Self>()])
    }
}
