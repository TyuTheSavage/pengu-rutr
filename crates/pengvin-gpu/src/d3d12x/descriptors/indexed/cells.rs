use std::collections::HashMap;
use std::ptr::null;

use pengvin_probe::Mutex;
use pengvin_shader::indexed_abi::{BINDING_CELLS, BINDING_STORED_CELLS, CELL_READY, MAX_CELLS};

use crate::um::CardView;
use crate::vk::context::TexelOffsets;
use crate::vk::{VkContext, VkError, ffi::*};

pengvin_core::switch!(pub(super) CARD_CELLS = "dev.gpu.card_cells", Never, Launch, "The card's texel units read and write the title's formatted buffers, instead of the shader decoding each element.");

const LOG_ELEMENTS: u32 = 27;
const MOST_ELEMENTS: u32 = 1 << (LOG_ELEMENTS - 1);

pub(crate) struct Cells {
    ctx: &'static VkContext,
    from: Origin,
    places: Mutex<HashMap<(VkFormat, u64), Option<(u32, u32)>>>,
}

enum Origin {
    Sets(Sets),
    Driver(PFN_vkGetDescriptorEXT),
}

struct Sets {
    sets: [VkDescriptorSet; 2],
    create: PFN_vkCreateBufferView,
    destroy: PFN_vkDestroyBufferView,
    held: Mutex<Held>,
}

struct Held {
    memory: CardView,
    views: Vec<VkBufferView>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Place {
    start: u64,
    first: u32,
}

fn place(at: u64, bytes: u64) -> Place {
    let span = bytes * u64::from(MOST_ELEMENTS);
    let base = (at / span * span).max(crate::um::SPACE.0 as u64);
    let into = at.saturating_sub(base);
    Place { start: base + into % bytes, first: (into / bytes) as u32 }
}

fn aligned(offset: u64, bytes: u64, offsets: TexelOffsets) -> bool {
    offset.is_multiple_of(if offsets.by_texel { offsets.bytes.min(texel(bytes)) } else { offsets.bytes })
}

fn texel(bytes: u64) -> u64 {
    if bytes.is_multiple_of(3) { bytes / 3 } else { bytes }
}

impl Cells {
    pub(super) fn new(ctx: &'static VkContext, stored: VkDescriptorSet) -> Result<Self, VkError> {
        if ctx.properties.limits.max_texel_buffer_elements < 1 << LOG_ELEMENTS {
            return Err(VkError::Unsupported(format!("texel buffers of {} elements", ctx.properties.limits.max_texel_buffer_elements)));
        }
        let missing = |name: &str| VkError::Unsupported(name.to_owned());
        let (proc, device) = (ctx.inst.get_device_proc_addr, ctx.device);
        // SAFETY: both names are core functions of this device, and the types are theirs.
        let create = unsafe { load_device_fn(proc, device, c"vkCreateBufferView") }.ok_or_else(|| missing("vkCreateBufferView"))?;
        // SAFETY: as above.
        let destroy = unsafe { load_device_fn(proc, device, c"vkDestroyBufferView") }.ok_or_else(|| missing("vkDestroyBufferView"))?;
        let memory = CardView::now().ok_or_else(|| missing("a buffer over the title's memory"))?;
        let held = Mutex::new(Held { memory, views: Vec::new() });
        let from = Origin::Sets(Sets { sets: [stored; 2], create, destroy, held });
        let cells = Self { ctx, from, places: Mutex::default() };
        let empty = cells.slot(VK_FORMAT_R32G32B32A32_UINT, 16, crate::um::SPACE.0 as u64);
        if empty != Some((0, 0)) {
            return Err(missing("a texel buffer over the title's memory"));
        }
        Ok(cells)
    }

    /// Texel buffers by the card's own number, of the ones NVK keeps over the whole address space.
    pub(super) fn numbered(ctx: &'static VkContext) -> Option<Self> {
        let get = ctx.dev.get_descriptor_ext.filter(|_| ctx.extensions.descriptor_buffer)?;
        Some(Self { ctx, from: Origin::Driver(get), places: Mutex::default() })
    }

    pub(crate) fn in_sets(&self) -> bool {
        matches!(self.from, Origin::Sets(_))
    }

    fn slot(&self, format: VkFormat, bytes: u64, at: u64) -> Option<(u32, u32)> {
        let Place { start, first } = place(at, bytes);
        let mut places = self.places.lock().unwrap_or_else(|e| e.into_inner());
        let slot = *places.entry((format, start)).or_insert_with(|| {
            let made = self.made(format, bytes, start, at);
            if let Err(why) = &made {
                tracing::error!(format, at = format_args!("{at:#x}"), %why, "formatted buffers here are read as empty");
            }
            made.ok()
        });
        slot.map(|(slot, before)| (slot, before + first))
    }

    fn made(&self, format: VkFormat, bytes: u64, start: u64, at: u64) -> Result<(u32, u32), VkError> {
        let mut properties = VkFormatProperties::default();
        // SAFETY: the physical device is the context's and `properties` is written whole.
        unsafe { (self.ctx.inst.get_physical_device_format_properties)(self.ctx.physical_device, format, &mut properties) };
        let features = properties.bufferFeatures;
        if features & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT == 0 {
            return Err(VkError::Unsupported("texel buffers of this format".into()));
        }
        match &self.from {
            Origin::Sets(sets) => Ok((self.view(sets, features, format, bytes, start, at)?, 0)),
            Origin::Driver(get) => self.number(*get, format, bytes, start),
        }
    }

    fn number(&self, get: PFN_vkGetDescriptorEXT, format: VkFormat, bytes: u64, start: u64) -> Result<(u32, u32), VkError> {
        if !start.is_multiple_of(texel(bytes)) {
            return Err(VkError::Unsupported(format!("texel buffers at an address of {}", start % 16)));
        }
        let place = VkDescriptorAddressInfoEXT {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
            pNext: std::ptr::null_mut(),
            address: start,
            range: bytes << LOG_ELEMENTS,
            format,
        };
        let ask = VkDescriptorGetInfoEXT {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            pNext: null(),
            r#type: VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            data: VkDescriptorDataEXT { pUniformTexelBuffer: &place },
        };
        let mut words = [0u32; 4];
        // SAFETY: NVK writes four words of a texel buffer: its number, its first element, how many, and an alpha.
        unsafe { get(self.ctx.device, &ask, size_of_val(&words), words.as_mut_ptr().cast()) };
        match words {
            [0, ..] => Err(VkError::Unsupported("no texel buffer over this address".into())),
            [number, first, ..] => Ok((number, first)),
        }
    }

    fn view(&self, sets: &Sets, features: VkFlags, format: VkFormat, bytes: u64, start: u64, at: u64) -> Result<u32, VkError> {
        let mut held = sets.held.lock().unwrap_or_else(|e| e.into_inner());
        let slot = held.views.len() as u32;
        if slot == MAX_CELLS {
            return Err(VkError::Unsupported(format!("more than {MAX_CELLS} texel buffers")));
        }
        let reach = |memory: &CardView| {
            let (buffer, offset, range) = memory.reach(start, bytes << LOG_ELEMENTS)?;
            (at - start < range).then_some((buffer, offset, range / bytes * bytes))
        };
        if reach(&held.memory).is_none()
            && let Some(memory) = CardView::now()
        {
            held.memory = memory;
        }
        let (buffer, offset, range) = reach(&held.memory).ok_or_else(|| VkError::Unsupported("no buffer over this memory".into()))?;
        let [read, stored] = self.ctx.descriptor_indexing.texel_offsets;
        if !aligned(offset, bytes, read) {
            return Err(VkError::Unsupported(format!("texel buffers at an offset of {}", offset % 256)));
        }
        let info = VkBufferViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            pNext: null(),
            flags: 0,
            buffer,
            format,
            offset,
            range,
        };
        let mut view = VK_NULL_HANDLE;
        // SAFETY: the buffer is the arena's own, made for texel buffers, and outlives every view of it.
        VkError::check("vkCreateBufferView", unsafe { (sets.create)(self.ctx.device, &info, null(), &mut view) })?;
        held.views.push(view);
        let stores = features & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT != 0 && aligned(offset, bytes, stored);
        let kinds = [
            (sets.sets[0], BINDING_CELLS, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER),
            (sets.sets[1], BINDING_STORED_CELLS, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER),
        ];
        for (set, binding, kind) in kinds.into_iter().take(1 + usize::from(stores)) {
            let write = VkWriteDescriptorSet { pTexelBufferView: &view, ..super::descriptor(set, binding, slot, kind, null(), null()) };
            super::write(self.ctx, &[write]);
        }
        Ok(slot)
    }

    pub(crate) fn words(&self, dxgi: u32, bytes: u32, step: u32, at: u64, count: u32) -> Option<[u32; 4]> {
        let format = crate::vk::image::dxgi_to_vk_format(dxgi)?;
        if step != bytes || count > MOST_ELEMENTS {
            return None;
        }
        let (slot, first) = self.slot(format, u64::from(bytes), at)?;
        Some([slot, first, count, CELL_READY])
    }
}

impl Drop for Cells {
    fn drop(&mut self) {
        let Origin::Sets(sets) = &mut self.from else { return };
        let held = sets.held.get_mut().unwrap_or_else(|e| e.into_inner());
        for view in held.views.drain(..) {
            // SAFETY: the descriptors go with the device, which no longer runs anything that names them.
            unsafe { (sets.destroy)(self.ctx.device, view, null()) };
        }
    }
}
