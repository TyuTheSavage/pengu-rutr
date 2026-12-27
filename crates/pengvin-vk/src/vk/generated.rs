use super::ffi::*;
use super::{VkBufferAlloc, VkContext};
use std::ffi::c_void;
use std::ptr::null;

pengvin_core::switch!(pub PLAIN_INDIRECT = "dev.gpu.plain_indirect", NvidiaAndNvk, Launch, "Records each indirect dispatch on its own instead of generating a batch of them on the card.", fix);

pub const INDIRECT_BINDABLE: u32 = 0x80;
pub(super) const PREPROCESS_BUFFER: u32 = 0x8000_0000;
pub const CAPACITY: usize = 256;
pub const ROOT_WORDS: usize = 40;
const COMPUTE: u32 = VK_SHADER_STAGE_COMPUTE_BIT;
const SHADERS: u32 = 1;
const STRIDE: u32 = DISPATCH + 16;
const ROOT: u32 = 16;
const DISPATCH: u32 = ROOT + 256;
const HEADER: u64 = 16;

#[repr(C)]
#[derive(Default)]
pub(super) struct Properties {
    ty: u32,
    pub p_next: *mut c_void,
    pipelines: u32,
    shaders: u32,
    sequences: u32,
    tokens: u32,
    offset: u32,
    stride: u32,
    modes: u32,
    stages: u32,
    pipeline_binding: u32,
    shader_binding: u32,
    feedback: u32,
    multi: u32,
}

impl Properties {
    pub fn new() -> Self {
        Self { ty: 1_000_572_001, ..Self::default() }
    }

    pub fn supports_compute(&self) -> bool {
        self.stages & self.shader_binding & COMPUTE != 0
            && self.shaders >= CAPACITY as u32
            && self.sequences >= CAPACITY as u32
            && self.tokens >= 3
            && self.offset >= DISPATCH
            && self.stride >= STRIDE
    }
}

#[repr(C)]
struct Token {
    ty: u32,
    next: *const c_void,
    kind: u32,
    data: *const c_void,
    offset: u32,
}

#[repr(C)]
struct Layout {
    ty: u32,
    next: *const c_void,
    flags: u32,
    stages: u32,
    stride: u32,
    pipeline: VkPipelineLayout,
    count: u32,
    tokens: *const Token,
}

#[repr(C)]
struct SetLayout {
    ty: u32,
    next: *const c_void,
    count: u32,
    sets: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct Shaders {
    ty: u32,
    next: *const c_void,
    count: u32,
    initial: *const VkShaderEXT,
    layouts: *const SetLayout,
    max: u32,
    ranges: u32,
    push: *const VkPushConstantRange,
}

#[repr(C)]
struct ExecutionSet {
    ty: u32,
    next: *const c_void,
    kind: u32,
    shaders: *const Shaders,
}

#[repr(C)]
struct Requirements {
    ty: u32,
    next: *const c_void,
    set: u64,
    layout: u64,
    max: u32,
    draws: u32,
}

#[repr(C)]
struct Write {
    ty: u32,
    next: *const c_void,
    index: u32,
    shader: VkShaderEXT,
}

#[repr(C)]
struct Commands {
    ty: u32,
    next: *const c_void,
    stages: u32,
    set: u64,
    layout: u64,
    address: u64,
    size: u64,
    preprocess: u64,
    bytes: u64,
    max: u32,
    count: u64,
    draws: u32,
}

type Create<T> = unsafe extern "system" fn(VkDevice, *const T, *const c_void, *mut u64) -> VkResult;
type Destroy = unsafe extern "system" fn(VkDevice, u64, *const c_void);

/// What every [`ComputePass`] of a device shares: the driver's functions, and the layout of the
/// commands. It is the same for all of them, and NVK compiles a shader to create one.
pub struct ComputeCommands {
    ctx: &'static VkContext,
    layout: u64,
    destroy_layout: Destroy,
    create_set: Create<ExecutionSet>,
    destroy_set: Destroy,
    requirements: unsafe extern "system" fn(VkDevice, *const Requirements, *mut ash::vk::MemoryRequirements2<'_>),
    update: unsafe extern "system" fn(VkDevice, u64, u32, *const Write),
    execute: unsafe extern "system" fn(VkCommandBuffer, u32, *const Commands),
}

impl ComputeCommands {
    /// `None` on a device without generated compute commands.
    pub unsafe fn new(ctx: &'static VkContext, pipeline: VkPipelineLayout) -> Option<Self> {
        if !ctx.extensions.generated_compute {
            return None;
        }
        let get = ctx.inst.get_device_proc_addr;
        let device = ctx.device;
        let create_layout: Create<Layout> = unsafe { load_device_fn(get, device, c"vkCreateIndirectCommandsLayoutEXT")? };
        let mut commands = unsafe {
            Self {
                ctx,
                layout: 0,
                destroy_layout: load_device_fn(get, device, c"vkDestroyIndirectCommandsLayoutEXT")?,
                create_set: load_device_fn(get, device, c"vkCreateIndirectExecutionSetEXT")?,
                destroy_set: load_device_fn(get, device, c"vkDestroyIndirectExecutionSetEXT")?,
                requirements: load_device_fn(get, device, c"vkGetGeneratedCommandsMemoryRequirementsEXT")?,
                update: load_device_fn(get, device, c"vkUpdateIndirectExecutionSetShaderEXT")?,
                execute: load_device_fn(get, device, c"vkCmdExecuteGeneratedCommandsEXT")?,
            }
        };
        let select = [SHADERS, COMPUTE];
        let range = VkPushConstantRange { stageFlags: COMPUTE, offset: 0, size: DISPATCH - ROOT };
        let token = |kind, data, offset| Token { ty: 1_000_572_007, next: null(), kind, data, offset };
        let tokens = [token(0, select.as_ptr().cast(), 0), token(1, (&raw const range).cast(), ROOT), token(9, null(), DISPATCH)];
        let layout = Layout {
            ty: 1_000_572_006, next: null(), flags: 0, stages: COMPUTE, stride: STRIDE, pipeline,
            count: tokens.len() as u32, tokens: tokens.as_ptr(),
        };
        let made = unsafe { create_layout(device, &layout, null(), &mut commands.layout) };
        if made != VK_SUCCESS {
            tracing::warn!(made, "no layout for grouped compute passes; recording individual dispatches");
            return None;
        }
        Some(commands)
    }
}

impl Drop for ComputeCommands {
    fn drop(&mut self) {
        unsafe { (self.destroy_layout)(self.ctx.device, self.layout, null()) };
    }
}

struct Programs {
    commands: &'static ComputeCommands,
    set: u64,
}

impl Drop for Programs {
    fn drop(&mut self) {
        unsafe { (self.commands.destroy_set)(self.commands.ctx.device, self.set, null()) };
    }
}

pub struct ComputePass {
    programs: Programs,
    memory: VkBufferAlloc,
    stream: u64,
    capacity: usize,
}

impl ComputePass {
    pub unsafe fn new(
        commands: &'static ComputeCommands,
        sets: &[VkDescriptorSetLayout],
        push: VkPushConstantRange,
        initial: VkShaderEXT,
        capacity: usize,
    ) -> Option<Self> {
        assert!((1..=CAPACITY).contains(&capacity));
        if push.offset != 0 || push.size < DISPATCH - ROOT {
            return None;
        }
        let ctx = commands.ctx;
        let mut programs = Programs { commands, set: 0 };
        let layouts = SetLayout { ty: 1_000_572_012, next: null(), count: sets.len() as u32, sets: sets.as_ptr() };
        let shaders = Shaders {
            ty: 1_000_572_011, next: null(), count: 1, initial: &initial, layouts: &layouts,
            max: capacity as u32, ranges: 1, push: &push,
        };
        let set = ExecutionSet { ty: 1_000_572_003, next: null(), kind: SHADERS, shaders: &shaders };
        if unsafe { (commands.create_set)(ctx.device, &set, null(), &mut programs.set) } != VK_SUCCESS {
            return None;
        }
        let info = Requirements {
            ty: 1_000_572_002, next: null(), set: programs.set, layout: commands.layout, max: capacity as u32, draws: 0,
        };
        let mut mem = ash::vk::MemoryRequirements2::default();
        unsafe { (commands.requirements)(ctx.device, &info, &mut mem) };
        let req = mem.memory_requirements;
        let stream = req.size.next_multiple_of(HEADER);
        let memory = ctx.create_shared_buffer_in(
            stream + HEADER + u64::from(STRIDE) * capacity as u64,
            PREPROCESS_BUFFER | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true, req.memory_type_bits,
        ).ok()?;
        if req.alignment == 0 || !memory.device_address.is_multiple_of(req.alignment) {
            return None;
        }
        Some(Self { programs, memory, stream, capacity })
    }

    pub fn stream_address(&self) -> u64 {
        self.memory.device_address + self.stream
    }

    pub unsafe fn record(&self, cmd: VkCommandBuffer, sequences: usize, shaders: impl ExactSizeIterator<Item = VkShaderEXT>) {
        assert!((1..=self.capacity).contains(&sequences));
        assert!((1..=sequences).contains(&shaders.len()));
        let &Programs { commands, set } = &self.programs;
        let writes: smallvec::SmallVec<[Write; 16]> = shaders.enumerate().map(|(i, shader)| Write {
            ty: 1_000_572_009, next: null(), index: i as u32, shader,
        }).collect();
        unsafe { (commands.update)(commands.ctx.device, set, writes.len() as u32, writes.as_ptr()) };
        let info = Commands {
            ty: 1_000_572_004, next: null(), stages: COMPUTE, set, layout: commands.layout,
            address: self.stream_address() + HEADER, size: u64::from(STRIDE) * self.capacity as u64,
            preprocess: self.memory.device_address, bytes: self.stream,
            max: sequences as u32, count: self.stream_address(), draws: 0,
        };
        unsafe { (commands.execute)(super::tape::driver(cmd), 0, &info) };
    }
}
