use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const ADDRESSES: usize = 8;
pub const INSTRUCTIONS: usize = 128;
pub const OVERLAPS: usize = 32;
pub const BINDS: usize = 64;
pub const LANES: usize = 16;
pub const KERNEL_EVENTS: usize = 8;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct GpuFault {
    pub finding: Finding,
    pub device_lost: bool,
    pub title_finished: bool,
    pub vulkan: Option<Vulkan>,
    pub amd: Option<Amd>,
    pub nvidia: Option<Nvidia>,
    pub memory: Memory,
    pub execution: Option<Execution>,
    pub shaders: Vec<Bind>,
    pub resources: Option<Resources>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Finding {
    #[default]
    Unknown,
    SubmissionRefused,
    SubmissionRefusedRebarOff,
    FreedResourceAccess,
    LiveResourceAccess,
    UnownedAddressAccess,
    PageFault,
    RingTimeout,
    FellOffBus,
    DriverError,
    Reset,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Title {
    pub finished: bool,
    pub vulkan: Vulkan,
    pub memory: Option<CardMemory>,
    pub execution: Option<Execution>,
    pub shaders: Vec<Bind>,
    pub resources: Option<Resources>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Vulkan {
    pub operation: Operation,
    pub device_fault: DeviceFault,
    pub addresses: Vec<FaultAddress>,
    pub addresses_reported: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub instruction_offsets: Vec<u64>,
    pub vendor_records: u32,
    pub vendor_binary: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    #[default]
    Other,
    QueueSubmit,
    ExecuteCommandLists,
    QueueSignal,
    SemaphoreCounter,
    SemaphoreSignal,
    SemaphoreWait,
    FenceWait,
    ArenaWait,
    CardMemoryWait,
    Present,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DeviceFault {
    #[default]
    NotAsked,
    Unsupported,
    Failed,
    Reported,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct FaultAddress {
    pub access: Access,
    pub precision_bits: u8,
    pub rewrite: Option<Rewrite>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Access {
    #[default]
    None,
    ReadInvalid,
    WriteInvalid,
    ExecuteInvalid,
    InstructionPointerUnknown,
    InstructionPointerInvalid,
    InstructionPointerFault,
    Other,
}

impl Access {
    pub fn of(address_type: u32) -> Self {
        match address_type {
            0 => Self::None,
            1 => Self::ReadInvalid,
            2 => Self::WriteInvalid,
            3 => Self::ExecuteInvalid,
            4 => Self::InstructionPointerUnknown,
            5 => Self::InstructionPointerInvalid,
            6 => Self::InstructionPointerFault,
            _ => Self::Other,
        }
    }

    pub fn is_instruction(self) -> bool {
        matches!(
            self,
            Self::InstructionPointerUnknown
                | Self::InstructionPointerInvalid
                | Self::InstructionPointerFault
        )
    }

    pub fn text(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ReadInvalid => "read invalid",
            Self::WriteInvalid => "write invalid",
            Self::ExecuteInvalid => "execute invalid",
            Self::InstructionPointerUnknown => "instruction pointer unknown",
            Self::InstructionPointerInvalid => "instruction pointer invalid",
            Self::InstructionPointerFault => "instruction pointer fault",
            Self::Other => "other",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Rewrite {
    pub alias: Alias,
    pub position: Position,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Alias {
    #[default]
    Shadow,
    High,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Position {
    #[default]
    Inside,
    Below,
    Above,
    Crossing,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Resources {
    pub overlaps: Vec<Overlap>,
    pub unchecked: Vec<Owner>,
}

impl Resources {
    pub fn overlap(
        &mut self,
        address: usize,
        owner: Owner,
        state: State,
        frames_since: Option<u64>,
    ) {
        if self.overlaps.len() < OVERLAPS {
            self.overlaps.push(Overlap {
                address: address.min(usize::from(u8::MAX)) as u8,
                owner,
                state,
                frames_since: frames_since.map(|frames| frames.min(u64::from(u32::MAX)) as u32),
            });
        }
    }

    pub fn unchecked(&mut self, owner: Owner) {
        if !self.unchecked.contains(&owner) {
            self.unchecked.push(owner);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Overlap {
    pub address: u8,
    pub owner: Owner,
    pub state: State,
    pub frames_since: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Owner {
    #[default]
    Texture,
    TextureDepthTwin,
    TextureStencilTwin,
    ImageMemory,
    ImageAddressSpace,
    ImagePages,
    TitleMemory,
    Heap,
    DirectorySlab,
    PageMapSlab,
    PrivateWordsSlab,
    DirectoryBlock,
    PageMapBlock,
    PrivateWordsBlock,
    RayTracingBuffer,
    RayTracingTlas,
    RayTracingBlas,
}

impl Owner {
    pub fn container(self) -> bool {
        matches!(
            self,
            Self::ImageAddressSpace
                | Self::ImagePages
                | Self::TitleMemory
                | Self::Heap
                | Self::DirectorySlab
                | Self::PageMapSlab
                | Self::PrivateWordsSlab
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum State {
    #[default]
    Live,
    LiveUnknown,
    LiveLetGo,
    LiveFree,
    LetGo,
    Destroyed,
    Freed,
    PendingRetire,
    Retired,
}

impl State {
    pub fn released(self) -> bool {
        !matches!(self, Self::Live | Self::LiveUnknown)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Execution {
    pub frame: u64,
    pub presents: u64,
    pub recordings: u64,
    pub lanes: Vec<Lane>,
    pub retiring: u32,
    pub fences: Option<Fences>,
    pub frame_generation: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Lane {
    pub queue: Queue,
    pub submitted: u64,
    pub completed: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Queue {
    #[default]
    Graphics,
    Compute,
    Transfer,
    Other,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Fences {
    pub watched: u32,
    pub submissions: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Bind {
    pub graphics: bool,
    pub list: u16,
    pub recording: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unconfirmed_lanes: Option<u16>,
    pub draws: u32,
    pub programs: [u32; 4],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct CardMemory {
    pub vram_used_mib: u32,
    pub vram_total_mib: u32,
    pub gtt_used_mib: u32,
    pub gtt_total_mib: u32,
    pub evicted_vram_mib: u32,
    pub budget: Option<Budget>,
    pub ram_side_full: bool,
    pub card_unreached: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Budget {
    pub used_mib: u32,
    pub budget_mib: u32,
}

pub fn mib(bytes: u64) -> u32 {
    (bytes >> 20).min(u64::from(u32::MAX)) as u32
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Memory {
    pub card: Option<CardMemory>,
    pub rebar: Option<bool>,
    pub pressure: Option<Pressure>,
    pub oom_kills: u32,
    pub title_oom_killed: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Pressure {
    pub some_avg10_permille: u16,
    pub some_avg60_permille: u16,
    pub full_avg10_permille: u16,
    pub full_avg60_permille: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Attribution {
    #[default]
    Unattributed,
    Title,
    OtherProcess,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Amd {
    pub page_faults: u32,
    pub pages: u32,
    pub page_faults_elsewhere: u32,
    pub page_fault: Option<PageFault>,
    pub ring_timeouts: Vec<RingTimeout>,
    pub resets: Vec<Reset>,
    pub submissions_refused: u32,
    pub wedged: bool,
    pub bus_lost: bool,
    pub scheduler_unresponsive: bool,
    pub vram_lost: bool,
    pub coredump: Option<Coredump>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct PageFault {
    pub hub: Hub,
    pub client: Client,
    pub attribution: Attribution,
    pub more_faults: bool,
    pub walker_error: u8,
    pub permission_faults: u8,
    pub mapping_error: bool,
    pub write: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Hub {
    #[default]
    Graphics,
    Multimedia,
    Other,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Client {
    #[default]
    Unknown,
    ColorDepth,
    Geometry,
    CommandFetch,
    CommandCompute,
    CommandGraphics,
    PowerController,
    TextureCache,
    ShaderInstructions,
    ShaderData,
    ShaderQueue,
    Dma,
    PrimitiveAssembly,
    Video,
    MemoryController,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct RingTimeout {
    pub ring: Ring,
    pub attribution: Attribution,
    pub pending: Option<u32>,
    pub soft_recovered: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Ring {
    #[default]
    Other,
    Graphics,
    Compute,
    Dma,
    Video,
    Scheduler,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Reset {
    pub scope: ResetScope,
    pub ring: Option<Ring>,
    pub succeeded: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ResetScope {
    #[default]
    Gpu,
    Ring,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Coredump {
    pub attribution: Attribution,
    pub ring: Option<Ring>,
    pub page_fault: bool,
    pub vram_lost: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Nvidia {
    pub xids: Vec<Xid>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Xid {
    pub number: u32,
    pub attribution: Attribution,
    pub gpu_wide: bool,
    pub fatal: bool,
    pub channel: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}
