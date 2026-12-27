mod card;
mod passes;

pub use card::Device;
pub use passes::{Pass, pass};
use serde::Serialize;
use std::sync::OnceLock;

static CARD: OnceLock<Plan> = OnceLock::new();

crate::switch!(CARD_PLAN = "dev.gpu.card_plan", NvidiaAndNvk, Launch, "Plans the work for the installed card's processors, caches and memory.");
crate::switch!(CARD_GUESS = "dev.gpu.card_guess", NvidiaAndNvk, Launch, "Plans for RTX 20, GTX 16, RTX 30, 40 and 50 cards missing from the list by their size.");

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Plan {
    pub pci_id: u32,
    pub sm: u32,
    pub sms: u32,
    pub warps_per_sm: u32,
    pub shared_bytes: u32,
    pub core_mhz: u32,
    pub clock_sampled: bool,
    pub bus_bits: u32,
    pub l2_bytes: u64,
    pub vram_bytes: u64,
    pub bandwidth_bps: u64,
    pub gpcs: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Work {
    pub instructions: u64,
    pub bytes: u64,
    pub textures: u64,
    pub triangles: u64,
    pub ray_tests: u64,
    pub tensor_ops: u64,
    pub serial_cycles: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Rates {
    pub issue_ns: u64,
    pub vram_ns: u64,
    pub texture_ns: u64,
    pub raster_ns: Option<u64>,
    pub traversal_ns: u64,
    pub matrix_ns: u64,
    pub serial_ns: u64,
}

impl Rates {
    pub fn longest(&self) -> u64 {
        self.issue_ns.max(self.vram_ns).max(self.texture_ns).max(self.raster_ns.unwrap_or(0))
            .max(self.traversal_ns).max(self.matrix_ns).max(self.serial_ns)
    }
}

pub fn install(device: Device) {
    if let Some(card) = device.resolve() {
        tracing::info!(?card, enabled = CARD_PLAN.on(), "NVIDIA topology and nominal rates");
        let _ = CARD.set(card);
    }
}

#[inline]
pub fn plan() -> Option<&'static Plan> {
    if CARD_PLAN.on() { CARD.get() } else { None }
}

fn scaled(value: u64, mult: u64, div: u64) -> u64 {
    if let Some(value) = value.checked_mul(mult) {
        return value.div_ceil(div.max(1));
    }
    let value = u128::from(value) * u128::from(mult);
    value.div_ceil(u128::from(div.max(1))).min(u128::from(u64::MAX)) as u64
}

impl Plan {
    pub fn at_clock(&self, mhz: u32) -> Self {
        if (100..=5000).contains(&mhz) {
            Self { core_mhz: mhz, clock_sampled: true, ..*self }
        } else {
            *self
        }
    }

    pub fn resident_warps(&self, threads: u32, registers: u32, shared: u32) -> u32 {
        if threads == 0 || threads > 1024 || registers > 255 || shared > self.shared_bytes {
            return 0;
        }
        let warps = threads.div_ceil(32);
        let per_partition = 512 / registers.max(1).next_multiple_of(8);
        let slots = self.warps_per_sm.min(4 * per_partition) / warps;
        let max_blocks = if self.sm <= 86 { 16 } else { 24 };
        let block_bytes = shared.next_multiple_of(128) + 1024;
        let sm_shared = if self.sm == 75 { 64 << 10 } else { 100 << 10 };
        let by_shared = (sm_shared / block_bytes).max(1);
        slots.min(max_blocks).min(by_shared) * warps
    }

    pub fn memory_bound(&self) -> bool {
        let sms = u64::from(self.sms);
        self.l2_bytes < sms * (192 << 10) || self.bandwidth_bps < sms * u64::from(self.core_mhz) * 3_000_000
    }

    pub fn rates(&self, work: &Work) -> Rates {
        let clock = u64::from(self.core_mhz);
        let sm_cycles = u64::from(self.sms) * clock;
        let issues = if self.sm == 75 { 64 } else { 128 };
        let tests = match self.sm { 75 | 86 => 1, 89 => 2, _ => 4 };
        Rates {
            issue_ns: scaled(work.instructions, 1000, sm_cycles * issues),
            vram_ns: scaled(work.bytes, 1_000_000_000, self.bandwidth_bps),
            texture_ns: scaled(work.textures, 1000, sm_cycles * 4),
            raster_ns: self.gpcs.map(|n| scaled(work.triangles, 1000, u64::from(n) * clock)),
            traversal_ns: scaled(work.ray_tests, 1000, sm_cycles * tests),
            matrix_ns: scaled(work.tensor_ops, 1000, sm_cycles * 1024),
            serial_ns: scaled(work.serial_cycles, 1000, clock),
        }
    }

    pub fn floor_ns(&self, work: &Work) -> u64 {
        self.rates(work).longest()
    }
}
