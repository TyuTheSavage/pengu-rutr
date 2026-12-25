//! Restores missing free-roam rain on the retail build.
//!
//! Only the weather records being blended affect an update: the previous and
//! the next one, and the one a script's timed change moves towards. They are
//! re-read after every dynamic weather update so save loads never leave stale
//! pointers behind. Outside missions and cutscene atmosphere managers, wet
//! weather types whose preset has zero rain borrow the matching rainy base
//! type's preset and `ModAtmosphere` hash, and the rain FX override is driven
//! with the blended intensity. A blend of types that need no such loan is left
//! to the title, which samples its rain at the camera.
//!
//! Ported from vodka v0.9.0-rc.4 (GPL-3.0-or-later).

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use pengvin_linux::mem::{Access, State as MemState};
use pengvin_loader::detour::detour;

/// `weather::update_dynamic()`, verified on the retail build (`push rsi; sub rsp, 50h`).
const UPDATE_DYNAMIC_RVA: usize = 0x237_0F50;
const UPDATE_DYNAMIC_ENTRY: &[u8] = &[0x56, 0x48, 0x83, 0xEC, 0x50];

// Weather globals verified against the retail build.
const WEATHER_TYPE_COUNT: usize = 0x0AB4_5E80;
const WEATHER_TYPES_PTR: usize = 0x0AB4_5EB8;
const PREV_TYPE_IDX: usize = 0x0AB4_6190;
const NEXT_TYPE_IDX: usize = 0x0AB4_6194;
const INTERP: usize = 0x0AB4_6198;
/// Negative values let the title sample weather at the camera.
const RAIN_FX_OVERRIDE: usize = 0x09E6_FFD0;
/// Where the title keeps the override while a script's lights are on
/// (saved by +0x336e6c0, put back by +0x336e750).
const SAVED_RAIN_FX_OVERRIDE: usize = 0x09E6_FFE0;
const ON_MISSION_FLAG: usize = 0x09E4_0E38;
const ATMOS_PRESET_MGR_PTR: usize = 0x0856_E340;
const FORCE_TYPE_IDX: usize = 0x0AB4_61CC;
/// The weather a script's timed change moves towards (-1: none) and its weight.
/// The title's blend (+0x5384ee0) applies it over the previous/next blend.
const TIMED_TYPE_IDX: usize = 0x0AB4_61B0;
const TIMED_WEIGHT: usize = 0x0AB4_61BC;
const OVERRIDE_TYPE_IDX: usize = 0x0AB4_6418;

/// Weather type record layout.
const TYPE_STRIDE: usize = 0x38;
/// `ModAtmosphere` timecycle modifier hash (0 when absent).
const TYPE_ATMOSPHERE: usize = 0x04;
const TYPE_PRESET: usize = 0x28;
const TYPE_KIND: usize = 0x30;
const PRESET_RAIN: usize = 0x18;
/// Cycle types begin here; below are base types identified by their own name.
const FIRST_CYCLE_TYPE: usize = 17;
const MAX_TYPES: u32 = 512;

const RAINY_BASE_TYPES: [usize; 5] = [7, 8, 10, 11, 12];

/// Base rainy type index for a wet kind hash, if applicable.
fn rainy_base(kind: u32) -> Option<usize> {
    Some(match kind {
        0x54A6_9840 => 8,  // rain -> rain
        0x7D71_0BF6 => 10, // heavyrain -> thunderstorm
        0xE726_79D5 => 12, // shower -> shower
        0x031E_5073 => 12, // showers -> shower
        0xE7CB_5783 => 10, // heavyshower -> thunderstorm
        0x995C_7F44 => 7,  // drizzle -> drizzle
        0x7C1C_4A13 => 10, // thunderstorm -> thunderstorm
        0x6515_D1FA => 11, // tropicalstorm -> hurricane
        0x320D_0951 => 11, // hurricane -> hurricane
        0xB677_829F => 8,  // thunder -> rain (base thunder is dry)
        0x606D_FA69 => 10, // thunderlightning -> thunderstorm
        _ => return None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Precip {
    None,
    Drizzle,
    Rain,
    HeavyRain,
}

/// `ModPrecipitation` modifier hashes (`joaat("w_mod_precip_<n>_<family>")`).
const PRECIPITATION_TAGS: [(u32, Precip, f32); 16] = [
    (0x03AB_85B6, Precip::None, 0.0),
    (0xCCF4_59BC, Precip::Drizzle, 0.2),
    (0x342D_C4B6, Precip::Drizzle, 0.4),
    (0x2C20_7B4E, Precip::Drizzle, 0.6),
    (0xCE5F_F86F, Precip::Drizzle, 0.8),
    (0x2ADD_2736, Precip::Drizzle, 1.0),
    (0x2F81_3006, Precip::Rain, 0.2),
    (0xDAB7_C79C, Precip::Rain, 0.4),
    (0x7534_96AE, Precip::Rain, 0.6),
    (0x341E_67D4, Precip::Rain, 0.8),
    (0x2045_4440, Precip::Rain, 1.0),
    (0xF959_E7D1, Precip::HeavyRain, 0.2),
    (0xE45B_8E26, Precip::HeavyRain, 0.4),
    (0xF10E_1333, Precip::HeavyRain, 0.6),
    (0x2574_1297, Precip::HeavyRain, 0.8),
    (0x60CE_51BB, Precip::HeavyRain, 1.0),
];

fn precipitation(tag: u32) -> Option<(Precip, f32)> {
    PRECIPITATION_TAGS
        .iter()
        .find(|&&(hash, ..)| hash == tag)
        .map(|&(_, family, strength)| (family, strength))
}

/// Maps wet kinds to their rainy base type, refining showers from
/// `ModPrecipitation` so visible rain matches the rain audio modifier. A type
/// tagged as having no precipitation, such as dry thunder, stays dry.
fn rainy_base_for(kind: u32, tag: Option<u32>) -> Option<usize> {
    let base = rainy_base(kind)?;
    let precipitation = tag.and_then(precipitation);
    if matches!(precipitation, Some((Precip::None, _))) {
        return None;
    }
    if base != 12 {
        return Some(base);
    }
    Some(match precipitation {
        Some((Precip::HeavyRain, s)) if s >= 0.6 => 10,
        Some((Precip::HeavyRain, _)) => 8,
        Some((Precip::Rain, s)) if s >= 0.6 => 8,
        Some((Precip::Rain, s)) if s >= 0.4 => 7,
        _ => base,
    })
}

fn sanitize_interp(interp: f32) -> f32 {
    if interp.is_finite() {
        interp.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn blend_rain(from: f32, to_idx: i32, to: f32, weight: f32) -> f32 {
    if to_idx < 0 {
        from
    } else {
        let weight = sanitize_interp(weight);
        from * (1.0 - weight) + to * weight
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MappedRegion {
    base: usize,
    end: usize,
    writable: bool,
}

impl MappedRegion {
    const EMPTY: Self = Self {
        base: 0,
        end: 0,
        writable: false,
    };
}

/// Small cache of committed regions verified via `pengvin_linux::mem::query`.
/// Avoids locking the memory table on every weather tick; invalidated whenever
/// the title's weather table or atmosphere manager root pointer changes.
struct MappedCache {
    entries: [MappedRegion; 16],
    len: usize,
    next: usize,
}

impl MappedCache {
    const fn new() -> Self {
        Self {
            entries: [MappedRegion::EMPTY; 16],
            len: 0,
            next: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
    }

    fn record(&mut self, region: MappedRegion) {
        for slot in &mut self.entries[..self.len] {
            if slot.base == region.base && slot.end == region.end {
                slot.writable |= region.writable;
                return;
            }
        }
        if self.len < self.entries.len() {
            self.entries[self.len] = region;
            self.len += 1;
        } else {
            self.entries[self.next] = region;
            self.next = (self.next + 1) % self.entries.len();
        }
    }

    fn check(&mut self, addr: usize, len: usize, write: bool) -> bool {
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        if addr < 0x10000 || len == 0 {
            return false;
        }
        for entry in &self.entries[..self.len] {
            if entry.base <= addr && end <= entry.end && (!write || entry.writable) {
                return true;
            }
        }
        let Some(region) = query_mapped_region(addr, len, write) else {
            return false;
        };
        self.record(region);
        true
    }
}

impl Default for MappedCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
thread_local! {
    static TEST_REGIONS: std::cell::RefCell<Vec<MappedRegion>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn query_mapped_region(addr: usize, len: usize, write: bool) -> Option<MappedRegion> {
    let end = addr.checked_add(len)?;
    if addr < 0x10000 || len == 0 {
        return None;
    }
    #[cfg(test)]
    {
        let found = TEST_REGIONS.with(|regions| {
            regions
                .borrow()
                .iter()
                .copied()
                .find(|r| r.base <= addr && end <= r.end && (!write || r.writable))
        });
        if found.is_some() {
            return found;
        }
    }
    let mut cursor = addr;
    let mut base = 0usize;
    let mut limit = 0usize;
    let mut all_writable = true;
    while cursor < end {
        let info = pengvin_linux::mem::query(cursor)?;
        if info.state != MemState::Committed || info.run.start > cursor || info.run.end <= cursor {
            return None;
        }
        let writable = matches!(info.access, Access::ReadWrite | Access::ReadWriteExecute);
        let readable = !matches!(info.access, Access::None);
        if if write { !writable } else { !readable } {
            return None;
        }
        if cursor == addr {
            base = info.run.start;
        } else if info.run.start != limit {
            return None;
        }
        limit = info.run.end;
        all_writable &= writable;
        cursor = limit;
    }
    Some(MappedRegion {
        base,
        end: limit,
        writable: all_writable,
    })
}

fn mapped(addr: usize, len: usize, write: bool) -> bool {
    query_mapped_region(addr, len, write).is_some()
}

/// # Safety
/// `addr` must be 4-byte aligned and readable for the duration of the call.
unsafe fn word(addr: usize) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

/// # Safety
/// `addr` must be pointer-aligned and readable for the duration of the call.
unsafe fn pointer(addr: usize) -> usize {
    unsafe { (addr as *const usize).read_volatile() }
}

/// # Safety
/// `addr` must be readable for the duration of the call.
unsafe fn byte(addr: usize) -> u8 {
    unsafe { (addr as *const u8).read_volatile() }
}

fn preset_rain_with(preset: usize, cache: &mut MappedCache) -> Option<f32> {
    if preset == 0 {
        return Some(0.0);
    }
    if !preset.is_multiple_of(4) || !cache.check(preset, PRESET_RAIN + 4, false) {
        return None;
    }
    // SAFETY: the weather update holds this preset live, verified readable above.
    let value = f32::from_bits(unsafe { word(preset + PRESET_RAIN) });
    value.is_finite().then(|| value.max(0.0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Types {
    table: usize,
    count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Patch {
    index: usize,
    kind: u32,
    original: usize,
    replacement: usize,
    original_atmosphere: u32,
    replacement_atmosphere: u32,
    precipitation: u32,
}

/// One for each weather of a [`Blend`].
type Patches = [Option<Patch>; 3];
const NO_PATCHES: Patches = [None; 3];

impl Types {
    fn checked_with(table: usize, count: u32, cache: &mut MappedCache) -> Option<Self> {
        let count = count as usize;
        if count <= FIRST_CYCLE_TYPE || count > MAX_TYPES as usize {
            return None;
        }
        (table.is_multiple_of(align_of::<AtomicUsize>())
            && cache.check(table, count * TYPE_STRIDE, true))
        .then_some(Self { table, count })
    }

    fn record(&self, index: usize) -> Option<usize> {
        (index < self.count).then(|| self.table + index * TYPE_STRIDE)
    }

    fn kind(&self, index: usize, cache: &mut MappedCache) -> Option<u32> {
        let record = self.record(index)?;
        // SAFETY: checked, aligned record within the live table.
        let named = unsafe { pointer(record + TYPE_KIND) };
        if named == 0 {
            return Some(if index < FIRST_CYCLE_TYPE {
                unsafe { word(record) }
            } else {
                0
            });
        }
        if !named.is_multiple_of(4) || !cache.check(named, 4, false) {
            return None;
        }
        // SAFETY: `named` is aligned and verified readable above.
        Some(unsafe { word(named) })
    }

    fn slot(&self, index: usize) -> Option<&AtomicUsize> {
        let record = self.record(index)?;
        // SAFETY: checked writable and aligned; never retained past this tick.
        Some(unsafe { AtomicUsize::from_ptr((record + TYPE_PRESET) as *mut usize) })
    }

    fn preset(&self, index: usize) -> Option<usize> {
        Some(self.slot(index)?.load(Ordering::Relaxed))
    }

    fn atmosphere_slot(&self, index: usize) -> Option<&AtomicU32> {
        let record = self.record(index)?;
        // SAFETY: checked writable and aligned; never retained past this tick.
        Some(unsafe { AtomicU32::from_ptr((record + TYPE_ATMOSPHERE) as *mut u32) })
    }

    fn atmosphere(&self, index: usize) -> Option<u32> {
        Some(self.atmosphere_slot(index)?.load(Ordering::Relaxed))
    }

    fn precipitation_tag(&self, index: usize) -> Option<u32> {
        let record = self.record(index)?;
        // Eight `Mod*` axes follow the name hash; skip index 0 (`ModAtmosphere`).
        (1..8)
            // SAFETY: checked, aligned fields within the live record.
            .map(|i| unsafe { word(record + TYPE_ATMOSPHERE + i * 4) })
            .find(|&v| precipitation(v).is_some())
    }

    fn sample(
        &self,
        index: usize,
        old: &Patches,
        cache: &mut MappedCache,
    ) -> Option<(f32, Option<Patch>)> {
        let current = self.preset(index)?;
        let kind = self.kind(index, cache)?;
        let rain = preset_rain_with(current, cache)?;
        let tag = self.precipitation_tag(index);
        let Some(base) = rainy_base_for(kind, tag) else {
            return Some((rain, None));
        };
        // Keep the original atmosphere if the title restored only the preset mid-blend.
        let ours = old.iter().flatten().find(|p| {
            p.index == index
                && p.kind == kind
                && (p.replacement == current
                    || (p.original == current
                        && self.atmosphere(index) == Some(p.replacement_atmosphere)))
        });
        let original = ours.map_or(current, |p| p.original);
        let original_rain = if original == current {
            rain
        } else {
            preset_rain_with(original, cache)?
        };
        // Rain of its own: the title's value stands.
        if original_rain > 0.0 {
            return Some((original_rain, None));
        }
        let replacement = self.preset(base)?;
        let borrowed = if replacement == current {
            rain
        } else {
            preset_rain_with(replacement, cache)?
        };
        if borrowed <= 0.0 {
            return None;
        }
        let amount = tag
            .and_then(precipitation)
            .map_or(borrowed, |(_, strength)| borrowed.max(strength));
        let original_atmosphere = match ours {
            Some(p) => p.original_atmosphere,
            None => self.atmosphere(index)?,
        };
        let replacement_atmosphere = self.atmosphere(base)?;
        Some((
            amount,
            Some(Patch {
                index,
                kind,
                original,
                replacement,
                original_atmosphere,
                replacement_atmosphere,
                precipitation: tag.unwrap_or(0),
            }),
        ))
    }

    fn plan(&self, blend: Blend, old: &Patches, cache: &mut MappedCache) -> Option<Plan> {
        let (prev, a) = self.sample(usize::try_from(blend.prev).ok()?, old, cache)?;
        let (next, b) = if blend.next == -1 || blend.next == blend.prev {
            (prev, None)
        } else {
            self.sample(usize::try_from(blend.next).ok()?, old, cache)?
        };
        let (timed, c) = if blend.timed == -1 || blend.timed == blend.prev {
            (prev, None)
        } else if blend.timed == blend.next {
            (next, None)
        } else {
            self.sample(usize::try_from(blend.timed).ok()?, old, cache)?
        };
        let amount = blend_rain(prev, blend.next, next, blend.interp);
        let amount = blend_rain(amount, blend.timed, timed, blend.timed_weight);
        let patches = [a, b, c];
        if amount <= 0.0 || patches == NO_PATCHES {
            return None;
        }
        if patches != *old {
            for base in RAINY_BASE_TYPES {
                if preset_rain_with(self.preset(base)?, cache)? <= 0.0 {
                    return None;
                }
            }
        }
        Some(Plan {
            patches,
            intensity: amount.min(1.0),
        })
    }

    fn restore(&self, patch: Patch, cache: &mut MappedCache) {
        if self.kind(patch.index, cache) != Some(patch.kind) {
            return;
        }
        let Some(slot) = self.slot(patch.index) else {
            return;
        };
        let preset = slot.load(Ordering::Relaxed);
        if patch.original != patch.replacement
            && preset == patch.replacement
            && preset_rain_with(patch.original, cache).is_some()
        {
            let _ = slot.compare_exchange(
                patch.replacement,
                patch.original,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        if patch.original_atmosphere != patch.replacement_atmosphere
            && (preset == patch.replacement || preset == patch.original)
            && let Some(atmosphere) = self.atmosphere_slot(patch.index)
        {
            let _ = atmosphere.compare_exchange(
                patch.replacement_atmosphere,
                patch.original_atmosphere,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Blend {
    prev: i32,
    next: i32,
    interp: f32,
    /// What a script's timed change moves towards, over the blend of the other two.
    timed: i32,
    timed_weight: f32,
}

struct Plan {
    patches: Patches,
    intensity: f32,
}

#[derive(Default)]
struct State {
    table: Option<Types>,
    patches: Patches,
    fx: Option<(u32, u32)>,
    logged_active: Option<(i32, i32, i32, u8)>,
    last_roots: (usize, usize),
    mapped_cache: MappedCache,
}

impl State {
    fn release_fx(&mut self, fx: &AtomicU32) {
        if let Some((original, mine)) = self.fx.take() {
            let _ = fx.compare_exchange(mine, original, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// Puts the title's value in its saved copy when that holds ours, so that
    /// a script's lights going off can't bring our rain back.
    fn disown_saved(&self, saved: &AtomicU32) {
        if let Some((original, mine)) = self.fx {
            let _ = saved.compare_exchange(mine, original, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    fn update(&mut self, types: Option<Types>, blend: Option<Blend>, fx: &AtomicU32) {
        let Some(types) = types else {
            self.release_fx(fx);
            return;
        };
        if self.table.is_some_and(|old| old.table != types.table) {
            self.release_fx(fx);
            self.patches = NO_PATCHES;
        }
        self.table = Some(types);
        let plan = blend.and_then(|b| types.plan(b, &self.patches, &mut self.mapped_cache));
        let wanted = plan.as_ref().map_or(NO_PATCHES, |p| p.patches);
        let mut kept_unresolved = NO_PATCHES;
        let mut unresolved_n = 0usize;
        for &patch in self.patches.iter().flatten() {
            if !wanted.contains(&Some(patch)) {
                if patch.index < types.count {
                    types.restore(patch, &mut self.mapped_cache);
                } else if unresolved_n < kept_unresolved.len() {
                    kept_unresolved[unresolved_n] = Some(patch);
                    unresolved_n += 1;
                }
            }
        }
        if unresolved_n != 0 {
            for &patch in self.patches.iter().flatten() {
                if wanted.contains(&Some(patch)) && patch.index < types.count {
                    types.restore(patch, &mut self.mapped_cache);
                }
            }
            self.patches = kept_unresolved;
            self.release_fx(fx);
            return;
        }
        for (i, change) in wanted.iter().enumerate() {
            let Some(patch) = *change else { continue };
            let Some(slot) = types.slot(patch.index) else {
                continue;
            };
            let owned_before = self.patches.contains(&Some(patch));
            let preset_mine = slot.load(Ordering::Relaxed) == patch.replacement;
            let atmosphere_slot = (patch.original_atmosphere != patch.replacement_atmosphere)
                .then(|| types.atmosphere_slot(patch.index))
                .flatten();
            let atmosphere_mine = atmosphere_slot
                .is_none_or(|a| a.load(Ordering::Relaxed) == patch.replacement_atmosphere);
            if owned_before && preset_mine && atmosphere_mine {
                continue;
            }
            let mut wrote_preset = false;
            if !preset_mine {
                if slot
                    .compare_exchange(
                        patch.original,
                        patch.replacement,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_err()
                {
                    for &p in wanted[..i].iter().chain(&self.patches).flatten() {
                        types.restore(p, &mut self.mapped_cache);
                    }
                    self.patches = NO_PATCHES;
                    self.release_fx(fx);
                    return;
                }
                wrote_preset = true;
            }
            if let Some(atmosphere) = atmosphere_slot
                && atmosphere.load(Ordering::Relaxed) != patch.replacement_atmosphere
                && atmosphere
                    .compare_exchange(
                        patch.original_atmosphere,
                        patch.replacement_atmosphere,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_err()
            {
                if wrote_preset {
                    let _ = slot.compare_exchange(
                        patch.replacement,
                        patch.original,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }
                for &p in wanted[..i].iter().chain(&self.patches).flatten() {
                    types.restore(p, &mut self.mapped_cache);
                }
                self.patches = NO_PATCHES;
                self.release_fx(fx);
                return;
            }
        }
        self.patches = wanted;
        let Some(plan) = plan else {
            self.release_fx(fx);
            return;
        };
        let now = fx.load(Ordering::Relaxed);
        let owned = self.fx.filter(|&(_, mine)| mine == now);
        if owned.is_none() {
            self.fx = None;
            let current = f32::from_bits(now);
            if !(current.is_finite() && current < 0.0) {
                return;
            }
        }
        let original = owned.map_or(now, |(saved, _)| saved);
        let mine = plan.intensity.to_bits();
        if self.fx == Some((original, mine)) && now == mine {
            return;
        }
        if fx
            .compare_exchange(now, mine, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            self.fx = Some((original, mine));
        }
    }
}

struct Site {
    base: usize,
}

static SITE: OnceLock<Site> = OnceLock::new();
static INSTALLED: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<State> = Mutex::new(State {
    table: None,
    patches: NO_PATCHES,
    fx: None,
    logged_active: None,
    last_roots: (0, 0),
    mapped_cache: MappedCache::new(),
});
static ORIG_UPDATE_DYNAMIC: AtomicUsize = AtomicUsize::new(0);

fn valid_image(base: usize, size: usize) -> bool {
    let fields = [
        (WEATHER_TYPES_PTR, 8),
        (WEATHER_TYPE_COUNT, 4),
        (PREV_TYPE_IDX, 4),
        (NEXT_TYPE_IDX, 4),
        (INTERP, 4),
        (RAIN_FX_OVERRIDE, 4),
        (SAVED_RAIN_FX_OVERRIDE, 4),
        (ON_MISSION_FLAG, 1),
        (ATMOS_PRESET_MGR_PTR, 8),
        (FORCE_TYPE_IDX, 4),
        (TIMED_TYPE_IDX, 4),
        (TIMED_WEIGHT, 4),
        (OVERRIDE_TYPE_IDX, 4),
    ];
    base >= 0x10000
        && base.checked_add(size).is_some()
        && UPDATE_DYNAMIC_RVA
            .checked_add(UPDATE_DYNAMIC_ENTRY.len())
            .is_some_and(|end| end <= size)
        && mapped(base + UPDATE_DYNAMIC_RVA, UPDATE_DYNAMIC_ENTRY.len(), false)
        && fields.into_iter().all(|(rva, len)| {
            rva.checked_add(len).is_some_and(|end| end <= size)
                && (base + rva).is_multiple_of(len)
                && mapped(
                    base + rva,
                    len,
                    matches!(rva, RAIN_FX_OVERRIDE | SAVED_RAIN_FX_OVERRIDE),
                )
        })
}

impl Site {
    /// True only while a story mission or cutscene atmosphere manager owns weather.
    fn mission_or_cutscene_with(&self, cache: &mut MappedCache) -> bool {
        // SAFETY: `valid_image` verified each fixed global before installation.
        unsafe {
            if byte(self.base + ON_MISSION_FLAG) != 0 {
                return true;
            }
            let mgr = pointer(self.base + ATMOS_PRESET_MGR_PTR);
            mgr != 0
                && (!mgr.is_multiple_of(4) || !cache.check(mgr, 8, false) || word(mgr + 4) != 0)
        }
    }

    fn active_blend(&self) -> Blend {
        // SAFETY: `valid_image` verified each fixed global before installation.
        unsafe {
            let overriding = [OVERRIDE_TYPE_IDX, FORCE_TYPE_IDX]
                .into_iter()
                .map(|rva| word(self.base + rva) as i32)
                .find(|&index| index >= 0);
            let (prev, next, interp) = match overriding {
                Some(index) => (index, -1, 0.0),
                None => (
                    word(self.base + PREV_TYPE_IDX) as i32,
                    word(self.base + NEXT_TYPE_IDX) as i32,
                    f32::from_bits(word(self.base + INTERP)),
                ),
            };
            Blend {
                prev,
                next,
                interp,
                timed: word(self.base + TIMED_TYPE_IDX) as i32,
                timed_weight: f32::from_bits(word(self.base + TIMED_WEIGHT)),
            }
        }
    }
}

/// # Safety
/// Call only synchronously on the title's weather thread immediately after
/// `weather::update_dynamic` returns.
unsafe fn tick_at(site: &Site, state: &mut State) {
    // SAFETY: on the weather thread after its update; globals verified at install.
    unsafe {
        let base = site.base;
        let raw_table = pointer(base + WEATHER_TYPES_PTR);
        let raw_mgr = pointer(base + ATMOS_PRESET_MGR_PTR);
        if raw_table == 0 || (raw_table, raw_mgr) != state.last_roots {
            state.mapped_cache.clear();
            state.last_roots = (raw_table, raw_mgr);
        }
        let types = Types::checked_with(
            raw_table,
            word(base + WEATHER_TYPE_COUNT),
            &mut state.mapped_cache,
        );
        let mission = site.mission_or_cutscene_with(&mut state.mapped_cache);
        let blend = (!mission).then(|| site.active_blend());
        let fx = AtomicU32::from_ptr((base + RAIN_FX_OVERRIDE) as *mut u32);
        let saved = AtomicU32::from_ptr((base + SAVED_RAIN_FX_OVERRIDE) as *mut u32);
        state.disown_saved(saved);
        state.update(types, blend, fx);
        let driving = state.fx.map(|(_, mine)| {
            let (prev, next, timed) = blend.map_or((-1, -1, -1), |b| (b.prev, b.next, b.timed));
            let patched = state.patches.iter().flatten().count() as u8;
            (prev, next, timed, patched, f32::from_bits(mine))
        });
        let compact = driving.map(|(p, n, t, c, _)| (p, n, t, c));
        if compact != state.logged_active {
            state.logged_active = compact;
            if let Some((prev, next, timed, patched, intensity)) = driving {
                let atmosphere = state
                    .patches
                    .iter()
                    .flatten()
                    .find(|p| p.original_atmosphere != p.replacement_atmosphere)
                    .map(|p| {
                        format!(
                            "{:#010x}->{:#010x}",
                            p.original_atmosphere, p.replacement_atmosphere
                        )
                    })
                    .unwrap_or_default();
                let precipitation = state
                    .patches
                    .iter()
                    .flatten()
                    .map(|p| p.precipitation)
                    .find(|&p| p != 0)
                    .map(|p| format!("{p:#010x}"))
                    .unwrap_or_default();
                tracing::debug!(
                    prev,
                    next,
                    timed,
                    patched,
                    intensity,
                    atmosphere = %atmosphere,
                    precipitation = %precipitation,
                    "rain fix: driving falling rain"
                );
            } else {
                let reason = if mission {
                    "mission_or_cutscene"
                } else {
                    "dry_or_external"
                };
                tracing::debug!(reason, "rain fix: released");
            }
        }
    }
}

extern "win64" fn hook_update_dynamic() {
    // SAFETY: detour publishes the trampoline before any title thread runs.
    let orig: extern "win64" fn() =
        unsafe { std::mem::transmute(ORIG_UPDATE_DYNAMIC.load(Ordering::Acquire)) };
    orig();
    let Some(site) = SITE.get() else { return };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: running on the weather thread right after `update_dynamic`.
    unsafe { tick_at(site, &mut state) };
}

/// Installs the free-roam rain fix for the retail build.
///
/// # Safety
/// `base..base+size` must be the mapped retail image and no title
/// thread may be executing yet.
pub unsafe fn install(base: usize, size: usize) {
    if INSTALLED.load(Ordering::Relaxed) {
        return;
    }
    if !valid_image(base, size) {
        tracing::warn!("rain fix: invalid weather image ranges; not installed");
        return;
    }
    // SAFETY: exact verified prologue with no RIP-relative operands; no title thread runs yet.
    if let Err(err) = unsafe {
        detour(
            base + UPDATE_DYNAMIC_RVA,
            UPDATE_DYNAMIC_ENTRY,
            &[],
            hook_update_dynamic as *const () as usize,
            &ORIG_UPDATE_DYNAMIC,
        )
    } {
        tracing::warn!("rain fix: weather update hook unavailable: {err}");
        return;
    }
    let _ = SITE.set(Site { base });
    INSTALLED.store(true, Ordering::Release);
    tracing::info!("rain fix: active for free-roam weather updates");
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestArena {
        _mem: Vec<u64>,
        region: MappedRegion,
    }

    impl TestArena {
        fn new(bytes: usize) -> Self {
            let words = bytes.div_ceil(8);
            let mut mem = vec![0u64; words];
            let base = mem.as_mut_ptr() as usize;
            let region = MappedRegion {
                base,
                end: base + words * 8,
                writable: true,
            };
            TEST_REGIONS.with(|r| r.borrow_mut().push(region));
            Self { _mem: mem, region }
        }

        fn base(&self) -> usize {
            self.region.base
        }
    }

    impl Drop for TestArena {
        fn drop(&mut self) {
            let target = self.region;
            TEST_REGIONS.with(|r| r.borrow_mut().retain(|&e| e != target));
        }
    }

    fn write_u32(addr: usize, value: u32) {
        unsafe { (addr as *mut u32).write(value) };
    }

    fn read_u32(addr: usize) -> u32 {
        unsafe { (addr as *const u32).read() }
    }

    fn write_usize(addr: usize, value: usize) {
        unsafe { (addr as *mut usize).write(value) };
    }

    fn read_usize(addr: usize) -> usize {
        unsafe { (addr as *const usize).read() }
    }

    const DRY: i32 = 17;
    /// Wet by its kind, without rain in its preset.
    const DRY_WET: i32 = 18;
    /// Wet, with rain of its own and a tag for more of it.
    const RAINING: i32 = 19;
    const OWN_RAIN: f32 = 0.25;
    const BASE_RAIN: f32 = 0.75;

    struct Table {
        _arena: TestArena,
        records: usize,
        dry_preset: usize,
        rain_preset: usize,
        state: State,
        fx: AtomicU32,
    }

    impl Table {
        fn new() -> Self {
            let arena = TestArena::new(0x4000);
            let base = arena.base();
            let records = base + 0x100;
            let [dry_preset, rain_preset, own_preset] =
                [(0x1000, 0.0), (0x1100, BASE_RAIN), (0x1300, OWN_RAIN)].map(
                    |(at, rain): (usize, f32)| {
                        write_u32(base + at + PRESET_RAIN, rain.to_bits());
                        base + at
                    },
                );
            let kind_rain = base + 0x1200;
            write_u32(kind_rain, 0x54A6_9840); // rain
            let record = |index: usize, atmosphere: u32, preset: usize, kind: usize| {
                let at = records + index * TYPE_STRIDE;
                write_u32(at + TYPE_ATMOSPHERE, atmosphere);
                write_usize(at + TYPE_PRESET, preset);
                write_usize(at + TYPE_KIND, kind);
            };
            for index in RAINY_BASE_TYPES {
                record(index, 0xAA00_0000 + index as u32, rain_preset, kind_rain);
            }
            record(DRY as usize, 0x3333_4444, dry_preset, 0);
            record(DRY_WET as usize, 0x1111_2222, dry_preset, kind_rain);
            record(RAINING as usize, 0x5555_6666, own_preset, kind_rain);
            write_u32(
                records + RAINING as usize * TYPE_STRIDE + TYPE_ATMOSPHERE + 4,
                0x2045_4440,
            );
            Self {
                _arena: arena,
                records,
                dry_preset,
                rain_preset,
                state: State::default(),
                fx: AtomicU32::new((-1.0f32).to_bits()),
            }
        }

        /// The rain override after an update with this blend.
        fn update(&mut self, blend: Option<Blend>) -> f32 {
            let types = Types::checked_with(self.records, 20, &mut self.state.mapped_cache);
            self.state.update(Some(types.unwrap()), blend, &self.fx);
            f32::from_bits(self.fx.load(Ordering::Relaxed))
        }

        fn atmosphere(&self, index: i32) -> u32 {
            read_u32(self.records + index as usize * TYPE_STRIDE + TYPE_ATMOSPHERE)
        }

        fn preset(&self, index: i32) -> usize {
            read_usize(self.records + index as usize * TYPE_STRIDE + TYPE_PRESET)
        }
    }

    fn blend(prev: i32, next: i32, interp: f32, timed: i32, timed_weight: f32) -> Option<Blend> {
        Some(Blend {
            prev,
            next,
            interp,
            timed,
            timed_weight,
        })
    }

    #[test]
    fn state_patches_wet_type_and_restores_when_dry() {
        let mut table = Table::new();

        assert_eq!(table.update(blend(DRY_WET, -1, 0.0, -1, 0.0)), BASE_RAIN);
        assert_eq!(table.preset(DRY_WET), table.rain_preset);
        assert_eq!(table.atmosphere(DRY_WET), 0xAA00_0008);

        // Clearing blend restores both preset, atmosphere, and FX sentinel.
        assert_eq!(table.update(None), -1.0);
        assert_eq!(table.preset(DRY_WET), table.dry_preset);
        assert_eq!(table.atmosphere(DRY_WET), 0x1111_2222);
    }
}
