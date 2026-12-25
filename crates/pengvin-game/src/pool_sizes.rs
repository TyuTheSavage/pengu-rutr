use crate::resolution::{Site, install_sites};

const MIB: u64 = 1 << 20;

pub(crate) const POOL_2: [Site; 2] = [
    Site { at: 0x6186268, what: "Series S pool 2's size", bytes: &[0x00, 0x00, 0xd0, 0x4f, 0, 0, 0, 0] },
    Site { at: 0x61862b8, what: "Series X pool 2's size", bytes: &[0x00, 0x00, 0x70, 0x89, 0, 0, 0, 0] },
];

pub(crate) const TRANSIENT: Site = Site {
    at: 0x1d488ac,
    what: "the transient pages (Series S, Series X)",
    bytes: &[0xb8, 0x90, 0x12, 0x00, 0x00, 0xbe, 0x60, 0x2c, 0x00, 0x00],
};

/// Pool 2's built-in allocator hands out 32-bit offsets (0xffffffff for none): without `slot2_demand`,
/// it takes less than 4 GiB.
pub(crate) const POOL_2_LARGEST_MB: u64 = 4095;

/// With `slot2_demand` replacing Pool 2's vtable with PengVIn's 64-bit demand-committed chunk
/// allocator, the heap can reserve more than 4 GiB (only committing 64 MiB chunks as used).
const POOL_2_DEMAND_LARGEST_MB: u64 = 8192;

const SLOT2_ROOM_MB: u64 = 512;

/// Extra Pool 2 headroom when high graphics settings combine with renders above 1440p: the
/// `slot2_demand` allocator uses 64 MiB chunks, and 4K Native + full Ultra overrides exceeds
/// 4,095 MiB. Rounding up to 64 MiB multiples keeps the whole reservation chunk-aligned.
const POOL_2_CHUNK_MB: u64 = 64;

/// `graphics.preset = "ps5_pro"`: the PS5 Pro preset (Ultra BVH, RT sun and local shadows) needs pool 2 above the
/// Series X 2,199 MiB (its allocator asserts at +0x2219650) and about 835 MiB of transient (RT pool) pages at
/// 1440p, above Series X's 710; Hufflez's Linux build gives it 896 MiB of those (rt_pool_frames 0x3800). Its
/// graphics.gpu_heap writes 2,816 MiB for pool 2 by default, but its demand_slot2 mode (on by default) reserves
/// 3,840: with the Ultra overlay at a 2560x1440 render 2,816 was full 13 s into the boot (crash context "Game
/// Physical: 2841000192/2952790016", the assert above on a 2.6 MiB request).
const PS5_PRO_POOL_2_MB: u64 = 3840;
const PS5_PRO_TRANSIENT_MB: u64 = 896;

/// Minimum `(pool_2_mb, transient_mb)` needed when high graphics settings exceed Series X defaults.
pub fn high_graphics_minimum() -> (u64, u64) {
    (PS5_PRO_POOL_2_MB, PS5_PRO_TRANSIENT_MB)
}

const TRANSIENT_LARGEST_MB: u64 = 4095;

const OWN_PIXELS: u64 = 2560 * 1440;
const MEASURED_PIXELS: u64 = 3840 * 2160;
const SERIES_X_POOL_2_MB: u64 = 2199;
const POOL_2_HELD_MB: u64 = 3223;
const SERIES_X_TRANSIENT_MB: u64 = 710;

/// A Series S pool 2 (1,277 MiB) holds the console's stock 1920x1080 output rendered at 2/3 scale
/// (1280x720) with the Series S graphics preset. Above 1920x1080 output (with the 3840x2160 UI
/// overlay), above 1280x720 internal render (e.g. Ultra Quality ~1476x830 or Native 1920x1080),
/// or with graphics settings above Series S, it refuses allocations during Game Init (int3 at
/// +0x2219650).
const SERIES_S_OUTPUT_PIXELS: u64 = 1920 * 1080;
const SERIES_S_RENDER_PIXELS: u64 = 1280 * 720;

fn outgrows_series_s(output: (u32, u32), render: Option<(u32, u32)>, heavy: bool) -> bool {
    let pixels = |(w, h)| u64::from(w) * u64::from(h);
    heavy || pixels(output) > SERIES_S_OUTPUT_PIXELS || render.is_some_and(|r| pixels(r) > SERIES_S_RENDER_PIXELS)
}

pub fn render_size((width, height): (u32, u32), scale: f32) -> (u32, u32) {
    let side = |n: u32| ((n as f32 * scale) as u32) & !1;
    (side(width), side(height))
}

pub(crate) fn output_pool_2_mb(pixels: u64) -> Option<u64> {
    if pixels <= OWN_PIXELS {
        return None;
    }
    let delta = u128::from(pixels - OWN_PIXELS);
    let mb = u128::from(SERIES_X_POOL_2_MB)
        + u128::from(POOL_2_HELD_MB - SERIES_X_POOL_2_MB) * delta
            / u128::from(MEASURED_PIXELS - OWN_PIXELS);
    Some((mb as u64).max(POOL_2_HELD_MB))
}

pub(crate) fn sized(pixels: u64) -> Option<(u64, u64)> {
    let pool_2 = output_pool_2_mb(pixels)?.min(POOL_2_LARGEST_MB);
    let need = 183 + 135 * u128::from(pixels) / 1_000_000;
    let transient = (need * 115)
        .div_ceil(100)
        .clamp(u128::from(SERIES_X_TRANSIENT_MB), u128::from(TRANSIENT_LARGEST_MB)) as u64;
    Some((pool_2, transient))
}

pub(crate) fn pool_2_code(mb: u64) -> Vec<u8> {
    (mb * MIB).to_le_bytes().to_vec()
}

pub(crate) fn transient_code(mb: u64) -> Vec<u8> {
    let pages = u32::try_from(mb * 16).expect("a size in range is under 2^32 pages");
    let mut code = vec![0xb8];
    code.extend(pages.to_le_bytes());
    code.push(0xbe);
    code.extend(pages.to_le_bytes());
    code
}

#[derive(Clone, Copy, Debug)]
pub struct Capacity {
    pool: u64,
    transient: u64,
    heavy: bool,
    above_s: bool,
}

impl Capacity {
    fn expanded(render: Option<(u32, u32)>, heavy: bool) -> Option<(u64, u64)> {
        let sizes = render.and_then(|(w, h)| sized(u64::from(w) * u64::from(h)));
        match (sizes, heavy) {
            (Some((pool, transient)), true) => {
                let raw = pool + PS5_PRO_POOL_2_MB - SERIES_X_POOL_2_MB + 1024;
                let aligned = raw.div_ceil(POOL_2_CHUNK_MB) * POOL_2_CHUNK_MB;
                Some((aligned.min(POOL_2_DEMAND_LARGEST_MB), transient.max(PS5_PRO_TRANSIENT_MB)))
            }
            (None, true) => Some(high_graphics_minimum()),
            (sizes, false) => sizes,
        }
    }

    pub fn fits(self, output: (u32, u32), render: (u32, u32)) -> bool {
        if self.pool < SERIES_X_POOL_2_MB && outgrows_series_s(output, Some(render), self.above_s) {
            return false;
        }
        Self::expanded(Some(render), self.heavy)
            .is_none_or(|(pool, transient)| pool <= self.pool && transient <= self.transient)
    }
}

pub struct BootSizing {
    pub output: (u32, u32),
    pub render: Option<(u32, u32)>,
    pub boot_render: Option<(u32, u32)>,
    pub heavy_graphics: bool,
    pub series_s_heavy_graphics: bool,
    pub series_s: bool,
}

pub struct Plan {
    stock: Capacity,
    wanted: Capacity,
}

impl BootSizing {
    pub fn plan(self) -> Plan {
        let stock = Capacity {
            pool: if self.series_s { 1277 } else { SERIES_X_POOL_2_MB },
            transient: if self.series_s { 297 } else { SERIES_X_TRANSIENT_MB },
            heavy: self.heavy_graphics,
            above_s: self.series_s_heavy_graphics,
        };
        let mut wanted = stock;
        if let Some((pool, transient)) = Capacity::expanded(self.render, stock.heavy) {
            wanted.pool = pool;
            wanted.transient = transient;
        } else if outgrows_series_s(self.output, self.boot_render, stock.above_s) {
            wanted.pool = SERIES_X_POOL_2_MB;
        }
        Plan { stock, wanted }
    }
}

impl Plan {
    pub fn requires_demand(&self) -> bool {
        self.wanted.pool > POOL_2_LARGEST_MB
    }

    pub fn capacity(&self, demand: bool) -> Capacity {
        let limit = if demand { POOL_2_DEMAND_LARGEST_MB } else { POOL_2_LARGEST_MB };
        Capacity { pool: self.wanted.pool.min(limit), ..self.wanted }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn apply(self, base: usize, size: usize, demand: bool) -> Result<Capacity, pengvin_loader::replace::ReplaceError> {
        let reserved = self.capacity(demand);
        let mut writes = Vec::new();
        if reserved.pool > self.stock.pool {
            writes.push((&POOL_2[0], pool_2_code(reserved.pool)));
        }
        if reserved.pool > SERIES_X_POOL_2_MB {
            writes.push((&POOL_2[1], pool_2_code(reserved.pool)));
        }
        if reserved.transient > self.stock.transient {
            let pages = reserved.transient * 16;
            let room = crate::transient_pages::room();
            if pages > room {
                println!("transient pages: not applied: the title's page array holds {room} pages, not {pages}");
                return Ok(self.stock);
            }
            writes.push((&TRANSIENT, transient_code(reserved.transient)));
        }
        if writes.is_empty() {
            return Ok(self.stock);
        }
        if !unsafe { install_sites(base, size, "display pools", &writes) }? {
            return Ok(self.stock);
        }
        println!("pool 2: {} MiB; transient pages: {} MiB", reserved.pool, reserved.transient);
        Ok(reserved)
    }
}

/// # Safety
/// As [`apply`]'s.
pub unsafe fn add_slot2_room(base: usize, size: usize) {
    let mut grown = [0; 2];
    for (site, out) in POOL_2.iter().zip(&mut grown) {
        if site.at.checked_add(8).is_none_or(|end| end > size) {
            println!("pool 2: {} lies outside the image; skipped its slot 2 increase", site.what);
            return;
        }
        let at = base + site.at;
        let held = unsafe { (at as *const u64).read_unaligned() };
        let bytes = held.saturating_add(SLOT2_ROOM_MB * MIB).min((POOL_2_DEMAND_LARGEST_MB * MIB).max(held));
        if unsafe { pengvin_linux::mem::patch(at, 8, |code| code.copy_from_slice(&bytes.to_le_bytes())) }.is_err() {
            println!("pool 2: could not increase {} for slot 2", site.what);
            return;
        }
        tracing::info!(
            site = format_args!("{:#x}", site.at),
            what = site.what,
            from_mb = held / MIB,
            to_mb = bytes / MIB,
            "pool 2: room for slot 2's chunks"
        );
        *out = bytes / MIB;
    }
    println!(
        "pool 2: {} MiB (Series X), {} MiB (Series S): up to {SLOT2_ROOM_MB} MiB more for what slot 2's 64 MiB chunks lose, backed only when used",
        grown[1], grown[0]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_series_s_takes_the_series_x_pool_2_when_output_render_or_settings_outgrow_stock() {
        use crate::resolution::Fsr4Preset;

        assert_eq!(pool_2_code(SERIES_X_POOL_2_MB), POOL_2[1].bytes, "the size a Series X holds");
        let cases = [
            ("720p_stock", (1280, 720), None, false, false),
            ("720p_native", (1280, 720), Some((1280, 720)), false, false),
            ("936p_ultra_quality_fits_720p", (1664, 936), Some(render_size((1664, 936), Fsr4Preset::UltraQuality.scale())), false, false),
            ("936p_native_outgrows", (1664, 936), Some((1664, 936)), false, true),
            ("1080p_stock_no_render_override", (1920, 1080), None, false, false),
            ("1080p_ultra_performance", (1920, 1080), Some(render_size((1920, 1080), Fsr4Preset::UltraPerformance.scale())), false, false),
            ("1080p_performance", (1920, 1080), Some(render_size((1920, 1080), Fsr4Preset::Performance.scale())), false, false),
            ("1080p_balanced", (1920, 1080), Some(render_size((1920, 1080), Fsr4Preset::Balanced.scale())), false, false),
            ("1080p_quality_1280x720", (1920, 1080), Some(render_size((1920, 1080), Fsr4Preset::Quality.scale())), false, false),
            ("1080p_ultra_quality_1476x830", (1920, 1080), Some(render_size((1920, 1080), Fsr4Preset::UltraQuality.scale())), false, true),
            ("1080p_native_1920x1080", (1920, 1080), Some(render_size((1920, 1080), Fsr4Preset::NativeAA.scale())), false, true),
            ("1080p_render_scale_0_75", (1920, 1080), Some(render_size((1920, 1080), 0.75)), false, true),
            ("1080p_quality_with_series_s_heavy_graphics", (1920, 1080), Some((1280, 720)), true, true),
            ("1200p_performance_output_outgrows", (1920, 1200), Some((960, 600)), false, true),
            ("1440p_performance_output_outgrows", (2560, 1440), Some((1280, 720)), false, true),
            ("4k_stock_output_outgrows", (3840, 2160), None, false, true),
        ];
        for (name, output, render, series_s_heavy, want) in cases {
            assert_eq!(outgrows_series_s(output, render, series_s_heavy), want, "case {name}");
        }
    }

    #[test]
    fn target_sizes_grow_above_4_gib_only_with_slot2_demand() {
        let capacity = |output, heavy_graphics, demand| {
            let plan = BootSizing {
                output,
                render: Some(output),
                boot_render: Some(output),
                heavy_graphics,
                series_s_heavy_graphics: false,
                series_s: false,
            }.plan();
            let c = plan.capacity(demand);
            (c.pool, c.transient)
        };
        let qhd = (2560, 1440);
        let uhd = (3840, 2160);
        for demand in [false, true] {
            assert_eq!(capacity(qhd, false, demand), (SERIES_X_POOL_2_MB, SERIES_X_TRANSIENT_MB));
        }
        assert_eq!(capacity(qhd, true, false), (PS5_PRO_POOL_2_MB, PS5_PRO_TRANSIENT_MB));
        let (stock, pages) = capacity(uhd, false, false);
        assert_eq!(stock, POOL_2_HELD_MB);
        assert!(pages > PS5_PRO_TRANSIENT_MB);
        assert_eq!(capacity(uhd, true, false), (POOL_2_LARGEST_MB, pages));
        let (large, same) = capacity(uhd, true, true);
        assert!(large > POOL_2_LARGEST_MB);
        assert_eq!(large % POOL_2_CHUNK_MB, 0);
        assert!(large <= POOL_2_DEMAND_LARGEST_MB);
        assert_eq!(same, pages);
    }
}
