//! What `dev.discard_zero = "fill" | "need"` needs beside `barriers.rs`: which discards may be zeroed through their
//! bytes, which classes of texture need no zeroing at the title's current render and output sizes
//! (`discard_classes.txt`), the poison that finds them (`dev.discard_poison`), and the tally of what the title
//! discards (`dev.discard_tally`).
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::settings::{DiscardPoison, DiscardZero};
use crate::vk::NativeImage;

/// Where an image's binding lies: `(0, start, end)` at title addresses when its memory is an identity window (there the
/// card's address is the title's, whoever owns the memory), `(memory, start, end)` as offsets in a device memory
/// of its own otherwise, `None` for a paged image. Two bindings share bytes only when `meet` says so.
pub fn host_span(image: &NativeImage) -> Option<(u64, u64, u64)> {
    if image.paged() || image.memory == 0 || image.memory_size == 0 {
        return None;
    }
    match crate::um::identity_address_of(image.memory, image.memory_offset) {
        Some(at) => Some((0, at, at.checked_add(image.memory_size)?)),
        None => Some((image.memory, image.memory_offset, image.memory_offset.checked_add(image.memory_size)?)),
    }
}

/// Whether two bindings may share bytes: unknown ones may, known ones when they lie in one space and their ranges overlap.
pub fn meet(a: Option<(u64, u64, u64)>, b: Option<(u64, u64, u64)>) -> bool {
    match (a, b) {
        (Some((sa, a0, a1)), Some((sb, b0, b1))) => sa == sb && a0 < b1 && b0 < a1,
        _ => true,
    }
}

/// `0..n` cut into runs whose members do not meet each other: a member starts the next run when it meets one of the run so far.
pub fn runs_apart(n: usize, meets: impl Fn(usize, usize) -> bool) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for k in 1..=n {
        if k == n || (start..k).any(|j| meets(j, k)) {
            out.push(start..k);
            start = k;
        }
    }
    out
}

/// The bytes `[start, end)` a discard may be zeroed through instead of a clear of its image: the range is the whole
/// image (every mip and layer), the image's binding starts at the title address `at` (`host_span` in space 0), and its
/// `host_bytes` can be handed to `vkCmdFillBuffer`.
pub fn fill_span(whole: bool, at: Option<u64>, host_bytes: u64) -> Option<(u64, u64)> {
    let at = at?;
    if !whole || host_bytes == 0 || !at.is_multiple_of(4) || !host_bytes.is_multiple_of(4) {
        return None;
    }
    Some((at, at.checked_add(host_bytes)?))
}

/// `spans` sorted, with spans that touch or overlap made one where `fits` takes the union. Fills of one value
/// need no order among themselves, so spans left apart (a union that does not fit) may overlap.
pub fn merged(mut spans: Vec<(u64, u64)>, fits: impl Fn(u64, u64) -> bool) -> Vec<(u64, u64)> {
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match out.last_mut() {
            Some(last) if start <= last.1 && (end <= last.1 || fits(last.0, end)) => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// What identifies "the same texture" across frames and runs (never its address).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Class {
    format: u32,
    extent: (u32, u32, u32),
    mips: u32,
    layers: u32,
    layout_after: u32,
}

pub(crate) fn class_of(image: &NativeImage, layout_after: u32) -> Class {
    let i = &image.desc;
    Class { format: i.dxgi_format, extent: (i.width, i.height, i.depth), mips: i.mip_levels, layers: i.array_layers, layout_after }
}

/// The divisors a side of a table row may be of the render or output size; anything else is absolute.
const DIVISORS: [u32; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Round {
    /// The division was exact where the row was tallied: floor and ceil both match elsewhere.
    Either,
    Floor,
    Ceil,
}

/// One side (width or height) of a table row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    Render(u32, Round),
    Output(u32, Round),
    Absolute(u32),
}

impl Side {
    fn parse(text: &str) -> Option<Self> {
        let (round, inner) = if let Some(rest) = text.strip_prefix("floor(") {
            (Round::Floor, rest.strip_suffix(')')?)
        } else if let Some(rest) = text.strip_prefix("ceil(") {
            (Round::Ceil, rest.strip_suffix(')')?)
        } else {
            (Round::Either, text)
        };
        let (base, k) = inner.split_once('/').map_or((inner, Some(1)), |(b, k)| (b, k.parse().ok()));
        let k: u32 = k.filter(|k| DIVISORS.contains(k))?;
        match base {
            "r" => Some(Self::Render(k, round)),
            "o" => Some(Self::Output(k, round)),
            n if round == Round::Either && k == 1 => n.parse().ok().map(Self::Absolute),
            _ => None,
        }
    }

    /// The one or two lengths the side is at a render side `r` and output side `o` (0: not known, no length).
    fn at(self, r: u32, o: u32) -> [Option<u32>; 2] {
        let of = |base: u32, k: u32, round: Round| {
            if base == 0 {
                return [None, None];
            }
            let (floor, ceil) = (base / k, base.div_ceil(k));
            match round {
                Round::Either if floor != ceil => [Some(floor), Some(ceil)],
                Round::Either | Round::Floor => [Some(floor), None],
                Round::Ceil => [Some(ceil), None],
            }
        };
        match self {
            Self::Render(k, round) => of(r, k, round),
            Self::Output(k, round) => of(o, k, round),
            Self::Absolute(n) => [Some(n), None],
        }
    }

    /// `length` as a share of `base` by the table's rule, if it is one.
    fn share(length: u32, base: u32, render: bool) -> Option<Self> {
        DIVISORS.iter().find_map(|&k| {
            let (floor, ceil) = (base / k, base.div_ceil(k));
            let round = if floor == ceil && length == floor {
                Round::Either
            } else if length == floor {
                Round::Floor
            } else if length == ceil {
                Round::Ceil
            } else {
                return None;
            };
            Some(if render { Self::Render(k, round) } else { Self::Output(k, round) })
        })
    }
}

impl std::fmt::Display for Side {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (base, k, round) = match *self {
            Self::Absolute(n) => return write!(f, "{n}"),
            Self::Render(k, round) => ("r", k, round),
            Self::Output(k, round) => ("o", k, round),
        };
        let inner = if k == 1 { base.to_owned() } else { format!("{base}/{k}") };
        match round {
            Round::Either => f.write_str(&inner),
            Round::Floor => write!(f, "floor({inner})"),
            Round::Ceil => write!(f, "ceil({inner})"),
        }
    }
}

/// The table's rule for an extent seen at `render` and `output`: both sides shares of the render size, else both of
/// the output size, else both absolute.
fn describe((width, height): (u32, u32), render: (u32, u32), output: (u32, u32)) -> (Side, Side) {
    for (base, is_render) in [(render, true), (output, false)] {
        if let (Some(w), Some(h)) = (Side::share(width, base.0, is_render), Side::share(height, base.1, is_render)) {
            return (w, h);
        }
    }
    (Side::Absolute(width), Side::Absolute(height))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Row {
    id: u32,
    need: bool,
    proven: bool,
    format: u32,
    width: Side,
    height: Side,
    depth: u32,
    mips: u32,
    layers: u32,
    layout_after: u32,
}

impl Row {
    fn classes(&self, render: (u32, u32), output: (u32, u32)) -> impl Iterator<Item = Class> {
        let Row { format, depth, mips, layers, layout_after, .. } = *self;
        let heights = self.height.at(render.1, output.1);
        self.width.at(render.0, output.0).into_iter().flatten().flat_map(move |w| {
            heights.into_iter().flatten().map(move |h| Class { format, extent: (w, h, depth), mips, layers, layout_after })
        })
    }
}

/// The rows `id need dxgi width height depth mips layers layout_after ...` of a class table; `#` lines and rows that do not read are left out.
fn rows_from(text: &str) -> Vec<Row> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            Some(Row {
                id: f.first()?.parse().ok()?,
                need: *f.get(1)? != "0",
                proven: *f.get(1)? != "?",
                format: f.get(2)?.parse().ok()?,
                width: Side::parse(f.get(3)?)?,
                height: Side::parse(f.get(4)?)?,
                depth: f.get(5)?.parse().ok()?,
                mips: f.get(6)?.parse().ok()?,
                layers: f.get(7)?.parse().ok()?,
                layout_after: u32::from_str_radix(f.get(8)?.trim_start_matches("0x"), 16).ok()?,
            })
        })
        .collect()
}

const PERFORMANCE: ((u32, u32), (u32, u32)) = ((1920, 1080), (3840, 2160));
const PERFORMANCE_ROWS: std::ops::RangeInclusive<u32> = 167..=245;
const QUALITY_1080P: ((u32, u32), (u32, u32)) = ((1280, 720), (1920, 1080));
const QUALITY_1080P_ONLY_ROWS: std::ops::RangeInclusive<u32> = 275..=286;

fn built_in() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| rows_from(include_str!("discard_classes.txt")))
}

/// The classes `rows` name at the title's render and output sizes, with their id and need. A class two rows name
/// keeps the need 1 row's, whatever their order; else the first row's. Unknown sizes name nothing.
fn resolve(rows: &[Row], render: (u32, u32), output: (u32, u32)) -> HashMap<Class, (u32, bool)> {
    let mut out: HashMap<Class, (u32, bool)> = HashMap::new();
    if render.0 == 0 || render.1 == 0 || output.0 == 0 || output.1 == 0 {
        return out;
    }
    for row in rows.iter().filter(|row| row.proven) {
        if PERFORMANCE_ROWS.contains(&row.id) && !row.need && (render, output) != PERFORMANCE {
            continue;
        }
        if QUALITY_1080P_ONLY_ROWS.contains(&row.id) && !row.need && (render, output) != QUALITY_1080P {
            continue;
        }
        for class in row.classes(render, output) {
            let held = out.entry(class).or_insert((row.id, row.need));
            if row.need && !held.1 {
                *held = (row.id, true);
            }
        }
    }
    for rt_local_shadows in [false, true] {
        let (w, h) = shadow_atlas(render.1, rt_local_shadows);
        for (id, layout_after) in [(167, 0x3), (170, 0x6)] {
            out.entry(Class { format: 62, extent: (w, h, 1), mips: 1, layers: 1, layout_after }).or_insert((id, false));
        }
    }
    let (pw, ph) = probe_grid(render);
    for (id, format) in [(26, 26), (43, 24), (44, 42)] {
        out.entry(Class { format, extent: (pw, ph, 68), mips: 1, layers: 1, layout_after: 0x3 }).or_insert((id, false));
    }
    let atlas_h = probe_atlas_height(pw, ph);
    out.entry(Class { format: 42, extent: (2048, atlas_h, 1), mips: 1, layers: 1, layout_after: 0x3 }).or_insert((45, false));
    for row in rows.iter().filter(|row| !row.proven) {
        for class in row.classes(render, output) {
            out.entry(class).or_insert((row.id, true));
        }
    }
    out
}

fn full_radiance(render: (u32, u32)) -> Class {
    Class { format: 26, extent: (render.0, render.1, 1), mips: 1, layers: 1, layout_after: 0x3 }
}

/// The screen-space probe tile grid rounds `ceil(render / 16)` up to an even tile count (`142x80` at `2258x1270`,
/// `120x68` at `1920x1080`, `80x46` at `1280x720`).
fn probe_grid(render: (u32, u32)) -> (u32, u32) {
    (render.0.div_ceil(16).next_multiple_of(2), render.1.div_ceil(16).next_multiple_of(2))
}

/// The probe atlas packs `8x8` texels per probe tile into a `2048`-wide texture whose height rounds up to a multiple
/// of 8 (`2048x360` at `2258x1270`, `2048x256` at `1920x1080`, `2048x120` at `1280x720`).
fn probe_atlas_height(pw: u32, ph: u32) -> u32 {
    (pw * ph * 64).div_ceil(2048).next_multiple_of(8)
}

fn shadow_atlas(render_height: u32, rt_local_shadows: bool) -> (u32, u32) {
    let texels = if rt_local_shadows { render_height * 3 / 2 } else { render_height } * 4096;
    let (across, down) = (texels / 1080, texels / 2160);
    let width = across.next_power_of_two() / 2;
    (width, (across * down / width * width.div_ceil(16384)).next_multiple_of(8))
}

/// What to do with one discard.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Act {
    Zero,
    /// Written with `POISON` instead of zero: a texel read before the title writes it shows.
    Poison,
    /// Not zeroed: the title is taken to write every texel it reads.
    Skip,
    /// As `Skip`, but the range still takes its `UNDEFINED -> GENERAL` barrier, which resets the DCC keys a host
    /// before GFX12 keeps in the binding (`resets_skipped`).
    Reset,
}

/// What a poisoned discard is cleared to: loud and finite in every format (1.0 in UNORM, the float's bits in integer ones).
pub const POISON: f32 = 4096.0;

/// The act for a class the resolved table holds at `at` (`None`: not in the table, zeroed). `each` zeroes every
/// discard, as before these modes.
fn decide(mode: DiscardZero, at: Option<(u32, bool)>, poison: &DiscardPoison) -> Act {
    if !matches!(mode, DiscardZero::Fill | DiscardZero::Need) {
        return Act::Zero;
    }
    let skipped = mode == DiscardZero::Need && at.is_some_and(|(_, need)| !need);
    let poisoned = match poison {
        DiscardPoison::None => false,
        DiscardPoison::All => true,
        DiscardPoison::Need => at.is_some_and(|(_, need)| need),
        DiscardPoison::Skipped => skipped,
        DiscardPoison::Ids(ranges) => at.is_some_and(|(id, _)| ranges.iter().any(|&(lo, hi)| lo <= id && id <= hi)),
    };
    if poisoned {
        Act::Poison
    } else if skipped {
        Act::Skip
    } else {
        Act::Zero
    }
}

fn pack(render: (u32, u32), output: (u32, u32)) -> u64 {
    let sides = [render.0, render.1, output.0, output.1];
    if sides.iter().any(|&v| v == 0 || v > 0xffff) || render.0 > output.0 || render.1 > output.1 {
        return 0;
    }
    sides.iter().fold(0, |packed, &v| (packed << 16) | u64::from(v))
}

fn unpack(v: u64) -> ((u32, u32), (u32, u32)) {
    let s = |shift: u32| ((v >> shift) & 0xffff) as u32;
    ((s(48), s(32)), (s(16), s(0)))
}

/// Each class's id and whether it needs the clear.
type Resolved = HashMap<Class, (u32, bool)>;

/// The title's upscaling sizes and the table resolved at them.
struct Extents {
    /// Render and output sizes, 16 bits each (0: unknown).
    sizes: AtomicU64,
    full_reflections: AtomicBool,
    regenerated: AtomicBool,
    resolved: Mutex<Option<((u64, bool), Arc<Resolved>)>>,
}

impl Extents {
    const fn new() -> Self {
        Self { sizes: AtomicU64::new(0), full_reflections: AtomicBool::new(false), regenerated: AtomicBool::new(false), resolved: Mutex::new(None) }
    }

    fn publish(&self, render: (u32, u32), output: (u32, u32)) {
        self.sizes.store(pack(render, output), Ordering::Relaxed);
    }

    fn sizes(&self) -> ((u32, u32), (u32, u32)) {
        unpack(self.sizes.load(Ordering::Relaxed))
    }

    fn key(&self) -> (u64, bool) {
        let replaced = self.full_reflections.load(Ordering::Relaxed) || self.regenerated.load(Ordering::Relaxed);
        (self.sizes.load(Ordering::Relaxed), replaced)
    }

    fn resolved(&self) -> Arc<Resolved> {
        let key = self.key();
        let mut held = self.resolved.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, map)) = held.as_ref()
            && *at == key
        {
            return map.clone();
        }
        let (render, output) = unpack(key.0);
        let mut map = resolve(built_in(), render, output);
        if key.1 {
            map.entry(full_radiance(render)).and_modify(|row| row.1 = true);
        }
        let map = Arc::new(map);
        let need: Vec<String> = map.iter().filter(|(_, (_, need))| *need).map(|(c, (id, _))| format!("{id}: dxgi {} {}x{}", c.format, c.extent.0, c.extent.1)).collect();
        tracing::info!(
            render = ?render,
            output = ?output,
            rows = built_in().len(),
            classes = map.len(),
            need = ?need,
            "discard classes: the table resolved at the title's sizes (a class it does not name is zeroed)"
        );
        *held = Some((key, map.clone()));
        map
    }
}

static TITLE: Extents = Extents::new();

/// The sizes of the title's upscaling, from FidelityFX's dispatch or the built-in upscaler's size query; zeros forget them.
pub fn upscaling(render: [u32; 2], output: [u32; 2]) {
    TITLE.publish((render[0], render[1]), (output[0], output[1]));
}

pub fn full_reflections(on: bool) {
    TITLE.full_reflections.store(on, Ordering::Relaxed);
}

/// Ray Regeneration stands in for the pass that writes the traced half of the title's full size reflections, and reads
/// what that pass leaves as empty.
pub fn regenerated() {
    TITLE.regenerated.store(true, Ordering::Relaxed);
}

pub fn sizes() -> ((u32, u32), (u32, u32)) {
    TITLE.sizes()
}

/// Effective discard-zeroing mode for the Radeon generation `amd` (`None` off AMD).
///
/// Before GFX12, RADV keeps DCC keys in a colour image's binding. A discard `need` skips without its
/// `UNDEFINED -> GENERAL` transition leaves them, so an aliased target reads keys another texture's bytes left
/// behind (#2942 on RDNA 3; flashes and coloured blobs on RDNA 2). On GFX11 fall back to `DiscardZero::Fill`
/// (which clears every discarded texture with batched barriers) unless diagnostic poisoning is explicitly
/// enabled; on GFX10.3 `need` stays, and the discards it skips keep the transition (`resets_skipped`).
pub fn effective_mode(
    configured: DiscardZero,
    amd: Option<pengvin_shader::HostGfx>,
    poison: &DiscardPoison,
) -> DiscardZero {
    if configured == DiscardZero::Need
        && amd == Some(pengvin_shader::HostGfx::Gfx11)
        && *poison == DiscardPoison::None
    {
        DiscardZero::Fill
    } else {
        configured
    }
}

/// Whether the discards `need` skips on the Radeon generation `amd` still take their `UNDEFINED -> GENERAL`
/// barrier (`Act::Reset`): on GFX10.3 that resets the DCC keys without the clear `fill` pays for.
pub fn resets_skipped(amd: Option<pengvin_shader::HostGfx>) -> bool {
    amd == Some(pengvin_shader::HostGfx::Gfx10_3)
}

thread_local! {
    static LOCAL_RESOLVED: std::cell::RefCell<Option<((u64, bool), Arc<Resolved>)>> =
        const { std::cell::RefCell::new(None) };
}

/// What `fill` and `need` do with a discard of `image` (`Zero` under `each`), and the table's row for its class.
pub fn act(image: &NativeImage, layout_after: u32, mode: DiscardZero) -> (Act, Option<(u32, bool)>) {
    let policy = &crate::settings::settings().discard;
    if mode == DiscardZero::Each || (mode == DiscardZero::Fill && !policy.tally && policy.poison == DiscardPoison::None) {
        return (Act::Zero, None);
    }
    let key = TITLE.key();
    let at = LOCAL_RESOLVED.with(|cell| {
        let mut cache = cell.borrow_mut();
        let map = match cache.as_ref() {
            Some((at, map)) if *at == key => map,
            _ => {
                let fresh = TITLE.resolved();
                &cache.insert((key, fresh)).1
            }
        };
        map.get(&class_of(image, layout_after)).copied()
    });
    (decide(mode, at, &policy.poison), at)
}

pub fn tally_on() -> bool {
    crate::settings::settings().discard.tally
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    class: Class,
    act: Act,
    row: Option<(u32, bool)>,
    filled: bool,
}

#[derive(Default)]
struct Tally {
    /// The packed render and output sizes it counts at: it starts again when they change.
    sizes: u64,
    since: u64,
    last: u64,
    calls: u64,
    fills: u64,
    fill_bytes: u64,
    clears: u64,
    /// By key: discards and their texel bytes.
    keys: HashMap<Key, (u64, u64)>,
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);
const EVERY: u64 = 1024;
const CLASSES_EVERY: u64 = 4096;

pub struct Seen<'a> {
    pub image: &'a NativeImage,
    pub range: (u32, u32, u32, u32),
    pub act: Act,
    pub row: Option<(u32, bool)>,
    pub filled: bool,
    pub layout_after: u32,
}

/// One title barrier call's discards (skipped ones too), as they were zeroed: `fills` byte fills of `fill_bytes`, and
/// `clears`. The counts are since the render and output sizes last changed.
pub fn seen(discards: &[Seen<'_>], fills: u64, fill_bytes: u64, clears: u64) {
    let now = crate::frame::current();
    let mut guard = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let sizes = TITLE.sizes.load(Ordering::Relaxed);
    if guard.as_ref().is_some_and(|t| t.sizes != sizes) {
        *guard = None;
    }
    let t = guard.get_or_insert_with(|| Tally { sizes, since: now, last: now, ..Tally::default() });
    t.calls += 1;
    t.fills += fills;
    t.fill_bytes += fill_bytes;
    t.clears += clears;
    for d in discards {
        let at = t.keys.entry(Key { class: class_of(d.image, d.layout_after), act: d.act, row: d.row, filled: d.filled }).or_default();
        at.0 += 1;
        at.1 += texel_bytes(d.image, d.range);
    }
    if now >= t.last + EVERY {
        let classes = (now - t.since) / CLASSES_EVERY != (t.last - t.since) / CLASSES_EVERY;
        t.last = now;
        write(t, now, classes);
    }
}

/// The bytes of the texels of `range` (first mip, mips, first layer, layers) of `image`, without the tiling's padding.
fn texel_bytes(image: &NativeImage, range: (u32, u32, u32, u32)) -> u64 {
    let (first_mip, mips, _, layers) = range;
    let block = image.format_info.block_dim.max(1);
    (first_mip..first_mip + mips)
        .map(|mip| {
            let (w, h, depth) = image.desc.mip_extent(mip);
            level_bytes((w, h, depth), block, image.format_info.element_bytes) * u64::from(layers) * u64::from(image.desc.samples.max(1))
        })
        .sum()
}

/// The bytes of one level of `extent` in a format of `block`x`block` texel blocks of `element` bytes each.
fn level_bytes((w, h, depth): (u32, u32, u32), block: u32, element: u32) -> u64 {
    u64::from(w.div_ceil(block)) * u64::from(h.div_ceil(block)) * u64::from(depth) * u64::from(element)
}

fn write(t: &Tally, now: u64, classes: bool) {
    let frames = (now - t.since).max(1) as f64;
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64 / frames;
    let per = |n: u64| n as f64 / frames;
    let sum = |keep: &dyn Fn(&Key) -> bool| t.keys.iter().filter(|(k, _)| keep(k)).fold((0, 0), |a, (_, v)| (a.0 + v.0, a.1 + v.1));
    let all = sum(&|_| true);
    let skipped = sum(&|k| matches!(k.act, Act::Skip | Act::Reset));
    let poisoned = sum(&|k| k.act == Act::Poison);
    let unlisted = sum(&|k| k.row.is_none());
    let (render, output) = sizes();
    tracing::info!(
        "discard zero tally: frames {}..{now} at render {}x{} output {}x{}: per frame {:.1} calls, {:.1} discards of {:.1} MiB of texels; skipped {:.1} ({:.1} MiB), poisoned {:.1} ({:.1} MiB), zeroed {:.1} ({:.1} MiB) by {:.1} fills of {:.1} MiB and {:.1} clears; not in the table {:.1} ({:.1} MiB)",
        t.since,
        render.0,
        render.1,
        output.0,
        output.1,
        per(t.calls),
        per(all.0),
        mib(all.1),
        per(skipped.0),
        mib(skipped.1),
        per(poisoned.0),
        mib(poisoned.1),
        per(all.0 - skipped.0 - poisoned.0),
        mib(all.1 - skipped.1 - poisoned.1),
        per(t.fills),
        mib(t.fill_bytes),
        per(t.clears),
        per(unlisted.0),
        mib(unlisted.1),
    );
    if !classes {
        return;
    }
    let mut keys: Vec<(&Key, &(u64, u64))> = t.keys.iter().collect();
    keys.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.1));
    for (k, (n, bytes)) in keys {
        let c = &k.class;
        let (w, h) = describe((c.extent.0, c.extent.1), render, output);
        let row = k.row.map_or_else(|| "none".to_owned(), |(id, need)| format!("{id} need {}", u8::from(need)));
        tracing::info!(
            "discard zero class: row {row}, {:?}{}, dxgi {} {}x{}x{} ({w} x {h}), {} mips, {} layers, layout after {:#x}: {:.3} a frame, {:.3} MiB of texels a frame",
            k.act,
            if k.filled { " by a fill" } else { "" },
            c.format,
            c.extent.0,
            c.extent.1,
            c.extent.2,
            c.mips,
            c.layers,
            c.layout_after,
            per(*n),
            mib(*bytes),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BALANCED: ((u32, u32), (u32, u32)) = ((2258, 1270), (3840, 2160));
    const QUALITY: ((u32, u32), (u32, u32)) = ((2560, 1440), (3840, 2160));

    fn class(format: u32, (w, h): (u32, u32), mips: u32, layout_after: u32) -> Class {
        Class { format, extent: (w, h, 1), mips, layers: 1, layout_after }
    }

    /// The reflection radiance class that needs zeroing: R11G11B10_FLOAT at half the render size, one mip, unordered access after.
    fn radiance(render: (u32, u32)) -> Class {
        class(26, (render.0 / 2, render.1 / 2), 1, 0x3)
    }

    #[test]
    fn the_class_that_needs_zeroing_wins_over_any_row_naming_it() {
        // At render 1920x1080 the radiance (960x540) is also row 61's class (R11G11B10 at a quarter of the output).
        let map = resolve(built_in(), PERFORMANCE.0, PERFORMANCE.1);
        assert_eq!(map.get(&radiance(PERFORMANCE.0)), Some(&(13, true)));
        assert_eq!(decide(DiscardZero::Need, map.get(&radiance(PERFORMANCE.0)).copied(), &DiscardPoison::None), Act::Zero);
        // Whatever the order of the rows, and at render sizes from 2/3 of 1280x720 to 3840x2160 under each output.
        let need = rows_from("0\t1\t26\tr/2\tr/2\t1\t1\t1\t0x3\n")[0];
        let other = rows_from("1\t0\t26\to/4\to/4\t1\t1\t1\t0x3\n")[0];
        let mut all = built_in().to_vec();
        all.reverse();
        for output in [(1920, 1080), (2560, 1440), (3840, 2160)] {
            for (w, h) in [(853, 480), (1280, 720), (1706, 960), (1920, 1080), (2258, 1270), (2560, 1440), (3840, 2160)] {
                for rows in [vec![other, need], vec![need, other]] {
                    let at = resolve(&rows, (w, h), output).get(&class(26, (w / 2, h / 2), 1, 0x3)).copied();
                    assert_eq!(at.map(|a| a.1), Some(true), "render {w}x{h} output {output:?}");
                }
                for rows in [built_in().to_vec(), all.clone()] {
                    let map = resolve(&rows, (w, h), output);
                    for c in [class(26, (w / 2, h / 2), 1, 0x3), class(26, (w.div_ceil(2), h.div_ceil(2)), 1, 0x3)] {
                        assert_eq!(decide(DiscardZero::Need, map.get(&c).copied(), &DiscardPoison::None), Act::Zero, "render {w}x{h} output {output:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_half_size_pyramid_is_zeroed_at_every_render_size() {
        let sizes = [
            BALANCED,
            // FidelityFX also rounds both render dimensions down to full 16x16 tiles.
            ((2256, 1264), (3840, 2160)),
            ((1920, 1072), (3840, 2160)),
            QUALITY,
            PERFORMANCE,
            ((3840, 2160), (3840, 2160)),
            ((1280, 720), (3840, 2160)),
            ((1920, 1080), (1920, 1080)),
            ((3440, 1440), (3440, 1440)),
            ((2288, 960), (3440, 1440)),
            ((5120, 1440), (5120, 1440)),
        ];
        let mut reversed = built_in().to_vec();
        reversed.reverse();
        for rows in [built_in().to_vec(), reversed] {
            for ((w, h), output) in sizes {
                let map = resolve(&rows, (w, h), output);
                for side in [(w / 2, h / 2), ((w / 2).next_multiple_of(16), (h / 2).next_multiple_of(16))] {
                    let at = map.get(&class(10, side, 4, 0x3)).copied();
                    assert_eq!(
                        decide(DiscardZero::Need, at, &DiscardPoison::None),
                        Act::Zero,
                        "{side:?} at render {w}x{h} output {output:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn fill_span_takes_whole_images_bound_in_place() {
        let cases = [
            ("whole", true, Some(0x1000), 0x3c0000, Some((0x1000, 0x3c1000))),
            ("one mip or slice", false, Some(0x1000), 0x3c0000, None),
            ("memory of its own", true, None, 0x3c0000, None),
            ("no bytes", true, Some(0x1000), 0, None),
            ("unaligned start", true, Some(0x1002), 0x1000, None),
            ("unaligned length", true, Some(0x1000), 0x1002, None),
            ("past the end of the space", true, Some(u64::MAX - 3), 8, None),
        ];
        for (name, whole, at, bytes, want) in cases {
            assert_eq!(fill_span(whole, at, bytes), want, "case {name}");
        }
    }

    #[test]
    fn effective_mode_falls_back_to_fill_for_need_on_gfx11() {
        use pengvin_shader::HostGfx;

        let cases = [
            ("need_gfx11_no_poison", DiscardZero::Need, Some(HostGfx::Gfx11), DiscardPoison::None, DiscardZero::Fill),
            ("need_gfx11_with_poison", DiscardZero::Need, Some(HostGfx::Gfx11), DiscardPoison::Skipped, DiscardZero::Need),
            ("fill_gfx11_no_poison", DiscardZero::Fill, Some(HostGfx::Gfx11), DiscardPoison::None, DiscardZero::Fill),
            ("each_gfx11_no_poison", DiscardZero::Each, Some(HostGfx::Gfx11), DiscardPoison::None, DiscardZero::Each),
            ("need_gfx12_no_poison", DiscardZero::Need, Some(HostGfx::Gfx12), DiscardPoison::None, DiscardZero::Need),
            ("need_gfx10_3_no_poison", DiscardZero::Need, Some(HostGfx::Gfx10_3), DiscardPoison::None, DiscardZero::Need),
        ];
        for (name, configured, amd, poison, want) in cases {
            assert_eq!(effective_mode(configured, amd, &poison), want, "case {name}");
        }
    }
}
