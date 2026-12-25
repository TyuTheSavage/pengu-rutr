//! CPU recolour of diffuse textures by texture name: the fur masks' zones and painted eyes
//! ([`MASKS`], BC1) and the leads' own eyes ([`EYES`], BC7, iris only by the alpha mask).
//!
//! Off unless [`set_enabled`] turns it on (villain-wear: `texture_override = on`). A streamed
//! texture whose name [`tracks_name`] accepts (every mask; an eye texture only when the
//! [`EyeScope`] draws into it) is tracked per handle (never shared through the kept store): its
//! console-tiled bytes are cached as they land, and while colours are set for its name each
//! landing is recoloured on the landing thread before it is staged, so the GPU work (one retile
//! upload) is what it would be anyway.
//!
//! A colour change re-stages a texture already shown from the cached bytes, on this module's own
//! worker thread: a NEW host texture is made and staged, and the model queues its Upload and
//! Shows the way a loaded texture's are (`Streamed::restage`). A texture on screen is never
//! written; nothing here reads back from the card or waits on a submission. A handle with a
//! change open is left for a later pass, and a handle is re-staged at most once per
//! [`RESTAGE_EVERY`].
//!
//! Refused, and never touched: a mask in a format other than BC1 (70 typeless, 71, 72), an eye
//! in one other than BC7 (97 typeless, 98, 99), an out-of-range shift (`shift + mips > 16`),
//! several slices or not 2D, malformed mip bounds, or a layout the CPU cannot address.

pub mod bc1;
pub mod bc7;
pub mod recolour;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use pengvin_formats::texture::{Dimension, Layout};

pub use recolour::{Colours, EYES, EyeStyle, Kind, MASKS, Mask, mask_of_item, mask_of_name, target_of_name};

/// The least time between two re-stages of one handle.
pub const RESTAGE_EVERY: Duration = Duration::from_millis(100);
/// Handles tracked at once; past it a mask texture is left as the title has it.
const MAX_TRACKED: usize = 128;
/// The largest image tracked (a 1024x1024 BC1 chain is 0xAAAB0 bytes).
const MAX_BYTES: u64 = 4 << 20;
/// Maximum total mip chain length (`shift + layout.desc.mips`) accepted for a 2D texture.
const MAX_MIPS: u32 = 16;
/// Threads one level's recolour may spread over: half the CPUs, at most 8.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 8)
}

static ENABLED: AtomicBool = AtomicBool::new(false);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The kill switch: off (the default) tracks nothing new and sets no colours.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Relaxed);
    tracing::info!(on, "texture override: {}", if on { "on" } else { "off" });
}

pub fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// The colours wanted per mask name, each with the generation it was set at.
#[derive(Default)]
pub struct Wanted {
    custom: HashMap<u64, Vec<CustomBc7Entry>>,
    by_name: HashMap<u64, (Colours, u64)>,
    generation: u64,
}

impl Wanted {
    fn custom(&self, name: u64) -> Option<&CustomBc7Entry> {
        self.custom.get(&name)?.iter().rev().find(|e| e.patch.active())
    }

    /// Sets a mask's colours; gives whether they changed. All `None` clears them.
    pub fn set(&mut self, name_hash: u64, colours: Colours) -> bool {
        if target_of_name(name_hash).is_none() && self.custom(name_hash).is_none() {
            return false;
        }
        let before = self.by_name.get(&name_hash).map_or(Colours::default(), |w| w.0);
        if before == colours {
            return false;
        }
        self.generation += 1;
        self.by_name.insert(name_hash, (colours, self.generation));
        true
    }

    /// Increments the custom patch generation for a registered custom BC7 texture.
    fn bump_custom(&mut self, owner: &Callbacks, name_hash: u64) -> bool {
        if !self.custom(name_hash).is_some_and(|e| e.patch.belongs_to(owner)) {
            return false;
        }
        let mut cur = self.by_name.get(&name_hash).map_or(Colours::default(), |w| w.0);
        cur.custom_gen = cur.custom_gen.wrapping_add(1).max(1);
        self.generation += 1;
        self.by_name.insert(name_hash, (cur, self.generation));
        true
    }

    /// The colours for a name and their generation (0: never set).
    pub fn get(&self, name_hash: u64) -> (Colours, u64) {
        self.by_name.get(&name_hash).copied().unwrap_or_default()
    }
}

fn wanted() -> &'static Mutex<Wanted> {
    static WANTED: OnceLock<Mutex<Wanted>> = OnceLock::new();
    WANTED.get_or_init(Mutex::default)
}

pub fn wanted_of(name_hash: u64) -> (Colours, u64) {
    lock(wanted()).get(name_hash)
}

/// Sets zone colours, eye colour, and optional eye-style stamp (`Star` / `Heart` / `Round`) for a mask.
pub fn set_mask_colours_styled(
    name_hash: u64,
    zones: [Option<[u8; 3]>; 3],
    eye: Option<[u8; 3]>,
    eye_style: EyeStyle,
) -> bool {
    if !enabled() {
        return false;
    }
    let changed = lock(wanted()).set(name_hash, Colours { zones, eye, eye_style, custom_gen: 0 });
    if changed {
        wake();
    }
    changed
}

/// A lead whose own eyes take a colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lead {
    Lucia,
    Jason,
}

/// Which eye textures a lead's eye colour is drawn into.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EyeScope {
    /// Only the private eye texture (1_3:4821, no NPC head uses it), in the player's colour
    /// ([`set_player_eye`]). villain-wear dresses the player in a child of their eye item whose
    /// element names that texture, so only the player's eyes change.
    #[default]
    Lead,
    /// The leads' own textures (0_3:1766, 1_3:884), which about 700 NPC heads share.
    Global,
}

/// The eye colours per lead and where they are drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EyeState {
    pub colour: [Option<[u8; 3]>; 2],
    pub scope: EyeScope,
    /// The colour of the private eye texture: the player's eyes.
    pub player: Option<[u8; 3]>,
}

impl EyeState {
    /// The colour each of [`EYES`] is to have.
    pub fn targets(&self) -> [(u64, Option<[u8; 3]>); 3] {
        let of = |l: Lead| self.colour[l as usize];
        let [lucia, jason, lead_only] = EYES.map(|m| m.name_hash);
        match self.scope {
            EyeScope::Global => [(lucia, of(Lead::Lucia)), (jason, of(Lead::Jason)), (lead_only, None)],
            EyeScope::Lead => [(lucia, None), (jason, None), (lead_only, self.player)],
        }
    }

    /// Whether texture `name_hash` is one this scope may draw into (and so is worth tracking).
    pub fn draws_into(&self, name_hash: u64) -> bool {
        let [lucia, jason, lead_only] = EYES.map(|m| m.name_hash);
        match self.scope {
            EyeScope::Global => name_hash == lucia || name_hash == jason,
            EyeScope::Lead => name_hash == lead_only,
        }
    }
}

fn eye_state() -> &'static Mutex<EyeState> {
    static EYE: OnceLock<Mutex<EyeState>> = OnceLock::new();
    EYE.get_or_init(Mutex::default)
}

/// Changes the eye state and hands the resulting colours to the wanted table.
fn update_eyes(change: impl FnOnce(&mut EyeState)) -> bool {
    let targets = {
        let mut e = lock(eye_state());
        change(&mut e);
        e.targets()
    };
    if !enabled() {
        return false;
    }
    let changed = {
        let mut w = lock(wanted());
        targets
            .iter()
            .fold(false, |any, &(name, eye)| w.set(name, Colours { zones: [None; 3], eye, eye_style: EyeStyle::Default, custom_gen: 0 }) | any)
    };
    if changed {
        wake();
    }
    changed
}

/// Sets (or with `None` clears) a lead's own eye colour; drawn where [`EyeScope`] says. Gives
/// whether any texture's wanted colour changed.
pub fn set_eye_colour(lead: Lead, rgb: Option<[u8; 3]>) -> bool {
    update_eyes(|e| e.colour[lead as usize] = rgb)
}

/// Sets where eye colours are drawn (villain-wear `eye_tint_scope = lead|global`). Set it before
/// the title streams textures: a texture handed out before is not tracked.
pub fn set_eye_scope(scope: EyeScope) -> bool {
    tracing::info!(?scope, "texture override: eye colour scope");
    update_eyes(|e| e.scope = scope)
}

/// Sets (or with `None` clears) the colour of the private eye texture the player's eye child
/// names ([`EyeScope::Lead`]). Gives whether a texture's wanted colour changed.
pub fn set_player_eye(rgb: Option<[u8; 3]>) -> bool {
    update_eyes(|e| e.player = rgb)
}

/// The ttdb name hash of the private eye texture (1_3:4821).
pub fn private_eye_texture() -> u64 {
    EYES[2].name_hash
}

use pengvin_core::callback::{Callback, Callbacks};
use pengvin_mod::gpu::CustomBc7PatchFn;

#[derive(Clone)]
struct CustomBc7Entry {
    v_min: f32,
    v_max: f32,
    patch: Callback<CustomBc7PatchFn>,
}

fn custom_bc7_of(name_hash: u64) -> Option<CustomBc7Entry> {
    lock(wanted()).custom(name_hash).cloned()
}

fn custom_bc7_mask(name_hash: u64) -> Option<Mask> {
    custom_bc7_of(name_hash)?;
    Some(Mask {
        item: 0,
        name_hash,
        label: "custom BC7",
        kind: Kind::CustomBc7,
        dxgi: 99,
        zones: recolour::Zones::None,
        eye: None,
        default_stamp: None,
    })
}

pub fn release_custom_bc7(owner: &Callbacks, published: bool) {
    let mut w = lock(wanted());
    let Wanted { custom, generation, by_name } = &mut *w;
    let before = *generation;
    custom.retain(|name, entries| {
        let visible = entries.iter().rev().find(|e| e.patch.active() || e.patch.belongs_to(owner));
        let changed = published && visible.is_some_and(|e| e.patch.belongs_to(owner));
        entries.retain(|e| !e.patch.belongs_to(owner));
        if changed && let Some((colours, version)) = by_name.get_mut(name) {
            *generation += 1;
            *version = *generation;
            colours.custom_gen = if entries.iter().any(|e| e.patch.active()) { *generation } else { 0 };
        }
        !entries.is_empty()
    });
    if w.generation != before {
        drop(w);
        wake();
    }
}

/// Registers (or updates) a custom BC7 texture patch callback for `name_hash`, decoding only the vertical
/// UV band `[v_min, v_max]` when patching.
pub fn register_custom_bc7(
    name_hash: u64,
    v_min: f32,
    v_max: f32,
    patch: Callback<CustomBc7PatchFn>,
) {
    if !v_min.is_finite() || !v_max.is_finite() {
        return;
    }
    let v_min = v_min.clamp(0.0, 1.0);
    let v_max = v_max.clamp(v_min, 1.0);
    let mut w = lock(wanted());
    let entries = w.custom.entry(name_hash).or_default();
    entries.retain(|e| !e.patch.same_owner(&patch));
    entries.push(CustomBc7Entry { v_min, v_max, patch });
}

/// Increments the wanted generation for a registered custom BC7 texture and wakes the worker to restage it.
/// Returns `false` when overrides are disabled or `name_hash` is not registered.
pub fn bump_custom_bc7(owner: &Callbacks, name_hash: u64) -> bool {
    if !enabled() {
        return false;
    }
    let changed = lock(wanted()).bump_custom(owner, name_hash);
    if changed {
        wake();
    }
    changed
}

/// Whether a streamed texture named `name_hash` is to be tracked: fur masks and registered custom BC7
/// textures always (when enabled), an eye texture only when the eye scope draws into it.
pub fn tracks_name(name_hash: u64) -> bool {
    match target_of_name(name_hash) {
        Some(m) if m.kind == Kind::FurMask => true,
        Some(_) => lock(eye_state()).draws_into(name_hash),
        None => custom_bc7_of(name_hash).is_some(),
    }
}

struct Wake {
    pending: Mutex<bool>,
    ring: Condvar,
}

fn waker() -> &'static Wake {
    static WAKE: OnceLock<Wake> = OnceLock::new();
    WAKE.get_or_init(|| Wake { pending: Mutex::new(false), ring: Condvar::new() })
}

fn wake() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !STARTED.swap(true, Relaxed) {
        let spawned = pengvin_linux::thread::spawn(
            pengvin_linux::thread::Class::Io,
            "texture override",
            0,
            worker,
        );
        if let Err(why) = spawned {
            tracing::warn!(%why, "texture override: no worker; colour changes show on the next load");
        }
    }
    let w = waker();
    *lock(&w.pending) = true;
    w.ring.notify_one();
}

fn worker() {
    crate::topology::pin_background_worker();
    let w = waker();
    let mut retry = false;
    loop {
        {
            let mut pending = lock(&w.pending);
            while !*pending {
                if retry {
                    let (p, timeout) = w
                        .ring
                        .wait_timeout(pending, RESTAGE_EVERY)
                        .unwrap_or_else(|e| e.into_inner());
                    pending = p;
                    if timeout.timed_out() {
                        break;
                    }
                } else {
                    pending = w.ring.wait(pending).unwrap_or_else(|e| e.into_inner());
                }
            }
            *pending = false;
        }
        retry = crate::d3d12x::streamed::restage_overrides();
    }
}

/// Counters, for the log.
#[derive(Default)]
pub struct Counts {
    pub tracked: AtomicU64,
    pub refused: AtomicU64,
    pub landings: AtomicU64,
    pub restaged: AtomicU64,
    pub deferred: AtomicU64,
}

/// One tracked handle: its mask, its layout, its mip shift, and its bytes as the title gave them.
pub struct Tracked {
    pub mask: Mask,
    pub layout: Arc<Layout>,
    pub shift: u32,
    original: Vec<u8>,
    have: Vec<bool>,
    applied: u64,
    last: Option<Instant>,
    broken: bool,
}

impl Tracked {
    /// Maps a logical (title) mip level to its index inside `self.layout`, or `None` if out of
    /// range.
    fn layout_level(&self, level: u32) -> Option<u32> {
        let local = level.checked_sub(self.shift)?;
        (local < self.layout.desc.mips).then_some(local)
    }

    fn has_levels(&self, from: u32) -> bool {
        let Some(local) = self.layout_level(from) else {
            return false;
        };
        self.have.get(local as usize..).is_some_and(|h| !h.is_empty() && h.iter().all(|&b| b))
    }
}

/// Byte range `[start, end)` of layout-local mip `level` (slice 0) inside `layout`, or `None` if
/// the level is out of bounds, empty, overflows, or runs past `layout.size`.
fn mip_range(layout: &Layout, level: u32) -> Option<(u64, u64)> {
    let m = layout.mips.get(level as usize)?;
    if m.width == 0 || m.height == 0 {
        return None;
    }
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch)
            .checked_mul(u64::from(m.rows))?
            .checked_mul(u64::from(layout.desc.element_bytes))?,
    };
    if extent == 0 {
        return None;
    }
    let end = m.offset.checked_add(extent)?;
    (end <= layout.size).then_some((m.offset, end))
}

/// Why a texture is not tracked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NotAMask,
    Format,
    Shifted,
    Shape,
    Full,
}

/// Whether a texture of this shape is one the recolour handles.
pub fn accepts(mask: &Mask, layout: &Layout, shift: u32, dxgi: u32) -> Result<(), Refusal> {
    // Typeless, UNORM and UNORM_SRGB of one BC format share its block layout.
    if !mask.kind.takes(dxgi) {
        return Err(Refusal::Format);
    }
    let d = &layout.desc;
    let shape_ok = d.dimension == Dimension::Tex2d
        && d.depth == 1
        && layout.slices == 1
        && d.samples == 1
        && d.block == 4
        && d.element_bytes == mask.kind.block_bytes() as u32
        && (1..=MAX_MIPS).contains(&d.mips)
        && layout.mips.len() == d.mips as usize
        && layout.size > 0
        && layout.size <= MAX_BYTES
        && (0..d.mips).all(|level| mip_range(layout, level).is_some());
    if !shape_ok {
        return Err(Refusal::Shape);
    }
    if shift > 0 && shift.checked_add(d.mips).is_none_or(|total| total > MAX_MIPS) {
        return Err(Refusal::Shifted);
    }
    Ok(())
}

/// Encodes into `blocks` (`B` bytes each, row by row) the blocks whose texels differ between
/// `before` and `after` (both `4 * bw` x `4 * bh`), in bands of block rows over up to `threads`
/// threads; the rest keep their bytes. Gives the number written.
fn encode_changed_by<const B: usize>(
    before: &[bc1::Rgba],
    after: &[bc1::Rgba],
    bw: usize,
    bh: usize,
    blocks: &mut [u8],
    threads: usize,
    encode: fn(&[bc1::Rgba; 16]) -> [u8; B],
) -> Option<usize> {
    let w = bw * 4;
    if before.len() < w * bh * 4 || after.len() < w * bh * 4 || blocks.len() < bw * bh * B {
        return None;
    }
    let gather = |rgba: &[bc1::Rgba], bx: usize, by: usize| -> [bc1::Rgba; 16] {
        std::array::from_fn(|i| rgba[(by * 4 + i / 4) * w + bx * 4 + i % 4])
    };
    let rows = |blocks: &mut [u8], from: usize| -> usize {
        let mut written = 0;
        for (i, row) in blocks.chunks_exact_mut(bw * B).enumerate() {
            let by = from + i;
            for bx in 0..bw {
                let new = gather(after, bx, by);
                if new == gather(before, bx, by) {
                    continue;
                }
                row[bx * B..(bx + 1) * B].copy_from_slice(&encode(&new));
                written += 1;
            }
        }
        written
    };
    let blocks = &mut blocks[..bw * bh * B];
    let threads = threads.clamp(1, 8);
    if threads == 1 || bw * bh < 4096 {
        return Some(rows(blocks, 0));
    }
    let per = bh.div_ceil(threads);
    let written = std::thread::scope(|s| {
        let jobs: Vec<_> = blocks
            .chunks_mut(per * bw * B)
            .enumerate()
            .map(|(i, part)| s.spawn(move || rows(part, i * per)))
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap_or(0)).sum()
    });
    Some(written)
}

/// Decodes, recolours and re-encodes one level's blocks (`bw` x `bh`, row by row) in place, in
/// bands of block rows over up to `threads` threads. Blocks nothing changed keep their bytes.
/// Gives the blocks written.
#[allow(clippy::too_many_arguments)]
pub fn recolour_blocks(
    mask: &Mask,
    colours: &Colours,
    blocks: &mut [u8],
    bw: usize,
    bh: usize,
    uv_w: usize,
    uv_h: usize,
    threads: usize,
) -> usize {
    let row_bytes = bw * mask.kind.block_bytes();
    if bw == 0 || bh == 0 || blocks.len() < row_bytes * bh {
        return 0;
    }
    if mask.kind == Kind::OwnEye {
        // About an eighth of an eye's blocks hold iris; a 512x512 level is 16k blocks.
        let Some(rgb) = colours.eye else { return 0 };
        let Some(before) = bc7::decode_alpha_only_where_clear(blocks, bw, bh) else { return 0 };
        let mut after = before.clone();
        recolour::recolour_own_eye(&mut after, rgb);
        return bc7::encode_changed(&before, &after, bw, bh, blocks, threads).unwrap_or(0);
    }
    if mask.kind == Kind::CustomBc7 {
        let Some(entry) = custom_bc7_of(mask.name_hash) else { return 0 };
        let row = |v: f32| ((v * uv_h as f32 / 4.0).max(0.0) as usize).min(bh);
        let from = row(entry.v_min);
        let to = (row(entry.v_max) + 1).min(bh);
        if from >= to {
            return 0;
        }
        let rows = to - from;
        let band = &mut blocks[from * row_bytes..to * row_bytes];
        let Some(before) = bc7::decode(band, bw, rows) else { return 0 };
        let mut after = before.clone();
        if !entry.patch.dispatch(|patch, user| unsafe {
            patch(after.as_mut_ptr().cast(), bw * 4, rows * 4, from * 4, uv_w, uv_h, mask.name_hash, user);
            true
        }) {
            return 0;
        }
        return bc7::encode_changed(&before, &after, bw, rows, band, threads.clamp(1, 8)).unwrap_or(0);
    }
    let band_at = |part: &mut [u8], by0: usize| -> usize {
        let rows = part.len() / row_bytes;
        let Some(before) = bc1::decode(part, bw, rows) else {
            return 0;
        };
        let mut after = before.clone();
        recolour::recolour(mask, colours, &mut after, bw * 4, rows * 4, by0 * 4, uv_w, uv_h);
        bc1::encode_changed(&before, &after, bw, rows, part, 1).unwrap_or(0)
    };
    // Only the block rows the colours can reach: every row for zones, the eye's rows for an
    // eye alone.
    let stamp_on = mask.eye.is_some()
        && (colours.eye_style != recolour::EyeStyle::Default || mask.default_stamp.is_some());
    let zones_on = mask.zones != recolour::Zones::None
        && (mask.zones == recolour::Zones::CatMap || mask.zones == recolour::Zones::NativeMap || colours.zones.iter().any(Option::is_some));
    let (from, to) = match (zones_on, mask.eye.filter(|_| colours.eye.is_some() || stamp_on)) {
        (true, _) => (0, bh),
        (false, None) => return 0,
        (false, Some(e)) => {
            let row = |v: f32| ((v * uv_h as f32 / 4.0).max(0.0) as usize).min(bh);
            (row(e.part_box[2]), (row(e.part_box[3]) + 1).min(bh))
        }
    };
    if from >= to {
        return 0;
    }
    let band = |part: &mut [u8], by0: usize| band_at(part, from + by0);
    let (bh, blocks) = (to - from, &mut blocks[from * row_bytes..to * row_bytes]);
    let threads = threads.clamp(1, 8);
    if threads == 1 || bw * bh < 4096 {
        return band(blocks, 0);
    }
    let per = bh.div_ceil(threads);
    std::thread::scope(|s| {
        let jobs: Vec<_> = blocks
            .chunks_mut(per * row_bytes)
            .enumerate()
            .map(|(i, part)| s.spawn(move || band(part, i * per)))
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap_or(0)).sum()
    })
}

/// Recolours levels `levels` of `source` (a whole tiled image of `layout`) into `out` (the same
/// size, holding `source`'s bytes or earlier output). Blocks nothing changed keep their bytes.
/// Gives the blocks written.
pub fn recolour_tiled(
    mask: &Mask,
    colours: &Colours,
    layout: &Layout,
    source: &[u8],
    out: &mut [u8],
    levels: impl IntoIterator<Item = u32>,
    threads: usize,
) -> Result<usize, pengvin_formats::texture::Error> {
    use pengvin_formats::texture::Error;
    if source.len() as u64 != layout.size || out.len() != source.len() {
        return Err(Error::TooSmall);
    }
    let mut written = 0;
    for level in levels {
        if mip_range(layout, level).is_none() {
            return Err(Error::Invalid);
        }
        let m = &layout.mips[level as usize];
        let (bw, bh) = (m.width as usize, m.height as usize);
        let pitch = bw.checked_mul(mask.kind.block_bytes()).ok_or(Error::Invalid)?;
        let linear_len = pitch.checked_mul(bh).ok_or(Error::Invalid)?;
        let mut linear = vec![0u8; linear_len];
        layout.detile(source, level, 0, &mut linear, pitch, linear_len)?;
        let uv_w = layout.desc.width.checked_shr(level).unwrap_or(0).max(1) as usize;
        let uv_h = layout.desc.height.checked_shr(level).unwrap_or(0).max(1) as usize;
        let n = recolour_blocks(mask, colours, &mut linear, bw, bh, uv_w, uv_h, threads);
        if n > 0 {
            layout.tile(out, level, 0, &linear, pitch, linear_len)?;
            written += n;
        }
    }
    Ok(written)
}

/// The handles of mask textures: what landed for them and the colours their shown texture has.
pub struct Tracker {
    handles: Mutex<HashMap<u64, Arc<Mutex<Tracked>>>>,
    wanted: fn(u64) -> (Colours, u64),
    pub counts: Counts,
}

impl Default for Tracker {
    fn default() -> Self {
        Self::with_wanted(wanted_of)
    }
}

/// A whole recoloured image to re-stage from logical level `first`.
pub struct Restage {
    pub bytes: Vec<u8>,
    pub layout: Arc<Layout>,
    pub shift: u32,
    pub generation: u64,
}

impl Restage {
    /// Logical `(level, slice)` pieces from `first` through the end of this layout, or `None` if
    /// `first` lies outside `shift .. shift + layout.desc.mips`.
    pub fn pieces(&self, first: u32) -> Option<Vec<(u32, u32)>> {
        let local = first.checked_sub(self.shift)?;
        if local >= self.layout.desc.mips {
            return None;
        }
        let end = self.shift.checked_add(self.layout.desc.mips)?;
        Some((first..end).map(|l| (l, 0)).collect())
    }
}

impl Tracker {
    /// A tracker reading the wanted colours from `wanted` (the process's: [`wanted_of`]).
    pub fn with_wanted(wanted: fn(u64) -> (Colours, u64)) -> Self {
        Self { handles: Mutex::default(), wanted, counts: Counts::default() }
    }

    /// Tracks `handle` when its name is a mask's and its shape is accepted.
    pub fn track(
        &self,
        handle: u64,
        name_hash: u64,
        layout: &Arc<Layout>,
        shift: u32,
        dxgi: u32,
    ) -> Result<(), Refusal> {
        let mask = target_of_name(name_hash)
            .copied()
            .or_else(|| custom_bc7_mask(name_hash))
            .ok_or(Refusal::NotAMask)?;
        let refused = |why: Refusal| {
            if self.counts.refused.fetch_add(1, Relaxed) < 8 {
                tracing::info!(
                    mask = mask.label,
                    ?why,
                    dxgi,
                    shift,
                    "texture override: a mask texture left as the title has it"
                );
            }
            why
        };
        accepts(&mask, layout, shift, dxgi).map_err(refused)?;
        let mut handles = lock(&self.handles);
        if handles.len() >= MAX_TRACKED {
            return Err(refused(Refusal::Full));
        }
        let tracked = Tracked {
            mask,
            layout: layout.clone(),
            shift,
            original: vec![0; layout.size as usize],
            have: vec![false; layout.desc.mips as usize],
            applied: 0,
            last: None,
            broken: false,
        };
        handles.insert(handle, Arc::new(Mutex::new(tracked)));
        if mask.kind == Kind::FurMask || self.counts.tracked.fetch_add(1, Relaxed) < 8 {
            tracing::info!(handle = format_args!("{handle:#x}"), mask = mask.label, shift, "texture override: tracked");
        }
        Ok(())
    }

    pub fn forget(&self, handle: u64) {
        let gone = lock(&self.handles).remove(&handle);
        drop(gone);
    }

    pub fn tracks(&self, handle: u64) -> bool {
        lock(&self.handles).contains_key(&handle)
    }

    fn get(&self, handle: u64) -> Option<Arc<Mutex<Tracked>>> {
        lock(&self.handles).get(&handle).cloned()
    }

    /// A read of `bytes` at `offset` landed for `handle`, holding whole logical levels `pieces`:
    /// caches them and, when the mask has colours, gives the read's bytes recoloured.
    pub fn landing(
        &self,
        handle: u64,
        bytes: &[u8],
        offset: u64,
        pieces: &[(u32, u32)],
    ) -> Option<Vec<u8>> {
        let tracked = self.get(handle)?;
        let mut t = lock(&tracked);
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(bytes.len())?;
        let end_u64 = offset.checked_add(bytes.len() as u64)?;
        if t.broken || pieces.is_empty() || end > t.original.len() {
            return None;
        }
        let mut local_levels = Vec::with_capacity(pieces.len());
        for &(level, slice) in pieces {
            if slice != 0 {
                return None;
            }
            let local = t.layout_level(level)?;
            let (mip_start, mip_end) = mip_range(&t.layout, local)?;
            if mip_start < offset || mip_end > end_u64 {
                return None;
            }
            local_levels.push(local);
        }
        self.counts.landings.fetch_add(1, Relaxed);
        t.original[start..end].copy_from_slice(bytes);
        for &local in &local_levels {
            if let Some(h) = t.have.get_mut(local as usize) {
                *h = true;
            }
        }
        let (colours, _) = (self.wanted)(t.mask.name_hash);
        if colours.is_empty() {
            return None;
        }
        let mut out = t.original.clone();
        match recolour_tiled(&t.mask, &colours, &t.layout, &t.original, &mut out, local_levels, threads()) {
            // A change of fewer levels keeps the rest from the texture shown: the worker
            // re-stages when that texture's colours are older.
            Ok(written) => {
                if t.mask.kind == Kind::FurMask && written > 0 {
                    tracing::info!(handle = format_args!("{handle:#x}"), mask = t.mask.label, shift = t.shift, written, "texture override: recoloured fur mask on landing");
                }
                Some(out[start..end].to_vec())
            }
            Err(why) => {
                t.broken = true;
                tracing::warn!(?why, mask = t.mask.label, "texture override: the layout refused a recolour; this texture stays as the title has it");
                None
            }
        }
    }

    /// The handles whose shown colours are older than wanted and not re-staged within
    /// [`RESTAGE_EVERY`] of `now`, and whether any waits on the rate limit.
    pub fn due(&self, now: Instant) -> (Vec<u64>, bool) {
        let handles: Vec<(u64, Arc<Mutex<Tracked>>)> =
            lock(&self.handles).iter().map(|(h, t)| (*h, t.clone())).collect();
        let mut due = Vec::new();
        let mut later = false;
        for (handle, tracked) in handles {
            let t = lock(&tracked);
            if t.broken || (self.wanted)(t.mask.name_hash).1 == t.applied {
                continue;
            }
            if t.last.is_some_and(|last| now.saturating_duration_since(last) < RESTAGE_EVERY) {
                later = true;
                continue;
            }
            due.push(handle);
        }
        (due, later)
    }

    /// The whole image recoloured from logical level `first`, when every level from it has landed.
    pub fn build(&self, handle: u64, first: u32) -> Option<Restage> {
        let tracked = self.get(handle)?;
        let (mask, layout, shift, local_first, source) = {
            let t = lock(&tracked);
            if t.broken || !t.has_levels(first) {
                return None;
            }
            let local_first = t.layout_level(first)?;
            (t.mask, t.layout.clone(), t.shift, local_first, t.original.clone())
        };
        let (colours, generation) = (self.wanted)(mask.name_hash);
        let mut bytes = source.clone();
        let levels = local_first..layout.desc.mips;
        match recolour_tiled(&mask, &colours, &layout, &source, &mut bytes, levels, threads()) {
            Ok(written) => {
                if mask.kind == Kind::FurMask {
                    tracing::info!(
                        handle = format_args!("{handle:#x}"),
                        mask = mask.label,
                        first,
                        shift,
                        written,
                        eye = ?colours.eye,
                        "texture override: built fur mask restage"
                    );
                }
                Some(Restage { bytes, layout, shift, generation })
            }
            Err(why) => {
                lock(&tracked).broken = true;
                tracing::warn!(?why, mask = mask.label, "texture override: the layout refused a recolour");
                None
            }
        }
    }

    /// The shown texture of `handle` now has the colours of `generation`.
    pub fn applied(&self, handle: u64, generation: u64, at: Instant) {
        if let Some(tracked) = self.get(handle) {
            let mut t = lock(&tracked);
            t.applied = generation;
            t.last = Some(at);
        }
        self.counts.restaged.fetch_add(1, Relaxed);
    }

    /// A re-stage was put off (a change open, levels missing): tried again on a later pass.
    pub fn deferred(&self, handle: u64, at: Instant) {
        if let Some(tracked) = self.get(handle) {
            lock(&tracked).last = Some(at);
        }
        self.counts.deferred.fetch_add(1, Relaxed);
    }
}
