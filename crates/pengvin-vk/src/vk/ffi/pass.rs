use super::VkCommandBuffer;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Units(pub u16);

impl Units {
    pub const NONE: Self = Self(0);
    pub const FRONT: Self = Self(0x001);
    pub const GEOMETRY: Self = Self(0x002);
    pub const DEPTH: Self = Self(0x004);
    pub const PIXEL: Self = Self(0x008);
    pub const COLOR: Self = Self(0x010);
    pub const COMPUTE: Self = Self(0x020);
    pub const COPY: Self = Self(0x040);
    pub const BUILD: Self = Self(0x080);
    pub const HOST: Self = Self(0x100);
    pub const DRAWS: Self = Self(0x01f);
    pub const ALL: Self = Self(0x1ff);

    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn meets(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Stale(pub u32);

impl Stale {
    pub const NONE: Self = Self(0);
    pub const TEXTURE: Self = Self(0x1);
    pub const DATA: Self = Self(0x2);
    pub const CONSTANT: Self = Self(0x4);
    pub const INDIRECT: Self = Self(0x8);
    pub const HEADERS: Self = Self(0x10);

    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct VkPassWaitPENGVIN {
    pub pass: u32,
    pub from: Units,
    pub to: Units,
    pub stale: Stale,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[allow(non_snake_case)]
pub struct VkPassBeginPENGVIN {
    pub pass: u32,
    pub units: u32,
    pub waitCount: u32,
    pub chained: u32,
    pub pWaits: *const VkPassWaitPENGVIN,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct VkPassEndPENGVIN {
    pub pass: u32,
    pub made: Units,
    pub later: Units,
    pub queues: u32,
}

const _: () = assert!(size_of::<VkPassWaitPENGVIN>() == 12);
const _: () = assert!(size_of::<VkPassBeginPENGVIN>() == 24);
const _: () = assert!(size_of::<VkPassEndPENGVIN>() == 12);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[allow(non_snake_case)]
pub struct VkLaunchAgainPENGVIN {
    pub launch: u32,
    pub first: u32,
    pub count: u32,
    pub pad: u32,
    pub groups: u64,
    pub pWords: *const u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[allow(non_snake_case)]
pub struct VkPlayAgainPENGVIN {
    pub passes: u32,
    pub launchCount: u32,
    pub markCount: u32,
    pub sendCount: u32,
    pub launchesKept: u32,
    pub pad: u32,
    pub pLaunches: *const VkLaunchAgainPENGVIN,
    pub pMarks: *const u32,
    pub pMarkAddresses: *const u64,
    pub pSends: *const u64,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[allow(non_snake_case)]
pub struct VkPieceBeginPENGVIN {
    pub list: VkCommandBuffer,
    pub piece: u32,
    pub passes: u32,
}

const _: () = assert!(size_of::<VkPieceBeginPENGVIN>() == 16);
const _: () = assert!(size_of::<VkLaunchAgainPENGVIN>() == 32);
const _: () = assert!(size_of::<VkPlayAgainPENGVIN>() == 56);

pub const LATE_MARKS: u32 = 0x10000;
pub const STARTS_LIST: u32 = 0x20000;
pub const OUTER: u32 = u32::MAX;

pub type PFN_vkAwaitPassesPENGVIN = unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const u32, Stale) -> super::VkResult;
pub type PFN_vkKeepCommandsPENGVIN = unsafe extern "system" fn(VkCommandBuffer) -> super::VkResult;
pub type PFN_vkCmdBeginPiecePENGVIN = unsafe extern "system" fn(VkCommandBuffer, *const VkPieceBeginPENGVIN) -> super::VkResult;
pub type PFN_vkCmdEndPiecePENGVIN = unsafe extern "system" fn(VkCommandBuffer) -> super::VkResult;
pub type PFN_vkChangePiecePENGVIN = unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const u32) -> super::VkResult;
pub type PFN_vkPlayAgainPENGVIN = unsafe extern "system" fn(VkCommandBuffer, *const VkPlayAgainPENGVIN) -> super::VkResult;
pub type PFN_vkCmdBeginPassPENGVIN = unsafe extern "system" fn(VkCommandBuffer, *const VkPassBeginPENGVIN);
pub type PFN_vkCmdEndPassPENGVIN = unsafe extern "system" fn(VkCommandBuffer, *const VkPassEndPENGVIN);
