//! Every pixel of the title's fog and smoke traced in every frame.
//!
//! The title traces one pixel in four of them in a frame, rebuilds the others from its last frames, and takes four frames
//! to come round. Here its own passes run again for the other three: with tables that name images and lists of ours for all
//! that they write, up to the rebuild, which then sees rays of this frame for each of its pixels in one of the four runs.
//! What a pixel shows, and what the title keeps of it for the next frame, comes from the run that traced it.
//!
//! The light the passes leave in the volume around the camera stays that of the title's own rays. The cones of far lamps
//! are drawn, not traced: the other pixels take them from the title's (`fog_lamps.comp`).
//!
//! Most of the picture would look the same: what the title kept still holds. Its passes go over tiles of 8 by 4 rays, and only
//! those in which the pixels it has just traced stand out, or that it has nothing to keep of, are left in the lists of the
//! other runs (`fog_tiles.comp`, `fog_cull.comp`).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use smallvec::SmallVec;

use super::raw::image;
use super::buffer;
use crate::d3d12x::textures::ImageViewKey;
use crate::d3d12x::{backend, descriptors, release_slots, slot_map, sync};
use crate::vk::NativeImage;
use crate::vk::compute::Storage;
use crate::vk::dlssg::{OwnImage, barrier};
use crate::vk::ffi::*;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// How often that was set: what was noted before the last time is of no use.
static TIMES: AtomicU32 = AtomicU32::new(0);

/// Whether every pixel of fog and smoke is traced, from the next frame on.
pub fn set(on: bool) {
    if ENABLED.swap(on, Ordering::Relaxed) != on {
        TIMES.fetch_add(1, Ordering::Relaxed);
    }
    if !on {
        *own() = None;
    }
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Whether it runs: it is on, and the card takes its tables.
pub(crate) fn runs() -> bool {
    enabled() && takes_tables()
}

/// Whether the title's passes can be given tables of ours. Only where a shader reads a descriptor from the table itself:
/// NVK takes the table's address for a number in the title's own heap, and NVIDIA's driver knows an image by a number alone.
pub(crate) fn takes_tables() -> bool {
    backend::get().is_some_and(|vk| !vk.descriptors.indexed())
}

pub(crate) fn times() -> u32 {
    TIMES.load(Ordering::Relaxed)
}

/// The title's passes from its choice of a pixel to the picture, in their order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Step {
    Reset,
    Choose,
    Classify,
    Sort,
    Fog,
    Lamps,
    /// The last of the 32 for lamps. The far ones are drawn over it.
    LastLamps,
    Motion,
    Rebuild,
}

const FOG: [u32; 32] = [
    0x5707_1f64, 0xb62e_062a, 0x3489_092f, 0x7415_700a, 0xd8c0_ed61, 0x950e_c720, 0xdc96_3597, 0xd7e6_3597, 0xf968_007a,
    0x7404_5ab6, 0x0393_5a9b, 0xe245_f54d, 0x27ba_fc8b, 0x09ea_1a56, 0x9150_443f, 0x8f1a_be63, 0xfc60_24b1, 0xa829_9766,
    0xfc82_4120, 0xd84c_cd04, 0x8247_c932, 0x9392_bd19, 0xb558_a7d6, 0xf866_b4bf, 0xd954_5565, 0x4642_bcac, 0x1b52_353a,
    0xa281_45e9, 0x5bb2_5d2f, 0xf957_11e0, 0xf6bb_2340, 0x5263_9b8d,
];
const LAMPS: [u32; 31] = [
    0xde1a_fd72, 0x5243_a02a, 0xbfab_aa12, 0x70a5_1da2, 0x1568_7f0d, 0xc40c_6cb1, 0x4e02_4fb0, 0x362b_071f, 0x73be_c660,
    0x9a2d_e634, 0xafc3_aa5c, 0x16ed_a4ec, 0xbf2c_743e, 0x7b14_b6fa, 0x94d4_a26c, 0x935c_3dfa, 0x91f4_3d48, 0x0b75_c806,
    0xc012_e049, 0x15a1_6528, 0xe822_21e4, 0x880b_edae, 0xb1e1_9044, 0x13ee_0d8f, 0x2e27_d025, 0x25dc_79d2, 0x4ea3_eade,
    0x01c5_8924, 0x6503_3cd9, 0x87e3_0aff, 0x617e_6394,
];

impl Step {
    pub(super) fn of(program: u32) -> Option<Self> {
        Some(match program {
            0x71ad_5d37 => Self::Reset,
            0x1ad0_7682 => Self::Choose,
            0x8403_b5cc => Self::Classify,
            0x48ee_729c => Self::Sort,
            0xd4d1_5fe1 => Self::LastLamps,
            0x5272_f972 => Self::Motion,
            0x2208_eb99 => Self::Rebuild,
            _ if FOG.contains(&program) => Self::Fog,
            _ if LAMPS.contains(&program) => Self::Lamps,
            _ => return None,
        })
    }

    /// The entries of its table that may name what is written here. Others may follow.
    fn slots(self) -> usize {
        match self {
            Self::Reset | Self::Sort => 3,
            Self::Choose => 9,
            Self::Classify => 11,
            Self::Fog => 21,
            Self::Lamps | Self::LastLamps => 14,
            Self::Motion => 2,
            Self::Rebuild => 28,
        }
    }

    /// The images it writes that only the title's own run may.
    fn kept_from(self) -> &'static [u64] {
        match self {
            Self::Fog => &[11, 12],
            Self::Lamps | Self::LastLamps => &[8, 9, 11],
            _ => &[],
        }
    }
}

/// Where the title's passes of a frame have their tables.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tables {
    pub global: u32,
    pub reset: u32,
    pub choose: u32,
    pub classify: u32,
    pub sorts: [u32; 2],
    pub fog: u32,
    pub lamps: u32,
    pub rebuild: u32,
}

pub(crate) const OTHERS: usize = 3;
pub(super) const VIEW: u64 = 101;
pub(super) const VIEW_BYTES: u64 = 0x1000;
pub(super) const GLOBAL_SLOTS: usize = 136;
/// More than the longest table of a pass has.
const PASS_SLOTS: usize = 64;

const DISTANCE: u32 = 41;
const HALF: u32 = 54;
const RAY: u32 = 16;
const LIGHT: u32 = 10;
const CLEAR: u32 = 24;
const PACKED: u32 = 42;

const IMAGES: usize = 16;
/// Of [`Pixels::images`]: the title's choice, then the light of the rays and their motion, then the pictures.
const CHOICE: [usize; 3] = [0, 1, 2];
const LIT: [usize; 3] = [7, 5, 8];
const PICTURES: [usize; 6] = [10, 11, 12, 13, 14, 15];
/// The light of the picture that is laid over the title's own, and what it lets through.
const SHOWN: [usize; 2] = [14, 12];

fn format(dxgi: u32) -> VkFormat {
    match dxgi {
        DISTANCE => VK_FORMAT_R32_SFLOAT,
        HALF => VK_FORMAT_R16_SFLOAT,
        RAY => VK_FORMAT_R32G32_SFLOAT,
        LIGHT => VK_FORMAT_R16G16B16A16_SFLOAT,
        CLEAR => VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        _ => VK_FORMAT_R32_UINT,
    }
}

/// What the title's passes write, by table and slot.
fn written(tables: &Tables) -> [(u32, u64, u32); IMAGES] {
    let (choose, fog, rebuild) = (tables.choose, tables.fog, tables.rebuild);
    [
        (choose, 5, DISTANCE), (choose, 7, HALF), (choose, 8, RAY),
        (fog, 9, CLEAR), (fog, 10, CLEAR), (fog, 14, LIGHT), (fog, 15, LIGHT), (fog, 16, LIGHT), (fog, 17, LIGHT), (fog, 18, HALF),
        (rebuild, 17, CLEAR), (rebuild, 20, CLEAR), (rebuild, 25, CLEAR),
        (rebuild, 18, PACKED), (rebuild, 19, PACKED), (rebuild, 23, PACKED),
    ]
}

type Twin = (Arc<OwnImage>, [u32; 8]);

struct Pixels {
    size: [u32; 2],
    full: [u32; 2],
    images: [Vec<Twin>; OTHERS],
}

struct Before {
    size: [u32; 2],
    images: [Arc<OwnImage>; 3],
    lamps: u32,
}

#[derive(Default)]
struct Own {
    pixels: Option<Pixels>,
    before: Option<Before>,
}

static OWN: Mutex<Option<Own>> = Mutex::new(None);

fn own() -> std::sync::MutexGuard<'static, Option<Own>> {
    OWN.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn make(size: [u32; 2], format: VkFormat) -> Result<Arc<OwnImage>, String> {
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    OwnImage::new(ctx, size, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, "fog rays").map(Arc::new)
}

pub(super) fn descriptor(image: &OwnImage, dxgi: u32) -> Result<[u32; 8], String> {
    let native = backend::get().and_then(|vk| vk.descriptors.native()).ok_or("this card does not take the title's descriptors")?;
    let key = ImageViewKey {
        dxgi_format: dxgi,
        view_type: 4,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
        swizzle_mapping: 0x1688,
        usage: VK_IMAGE_USAGE_STORAGE_BIT,
        min_lod: 0,
        plane_slice: 0,
    };
    native.storage_image_slot(image.view, None, key, format(dxgi), 1).map(|words| words.slot).ok_or_else(|| "no descriptor of an image".into())
}

/// The title's light as its rays leave it, before it draws the far lamps.
pub(crate) fn keep(cmd: VkCommandBuffer, lamps: u32) -> Result<(), String> {
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let from = [12, 10, 13].map(|slot| image(lamps, slot, &[LIGHT], None));
    let [Some(light), Some(pane), Some(motion)] = from else { return Err("the light of its lamps is not bound".into()) };
    let size = [light.desc.width, light.desc.height];
    let mut held = own();
    let held = held.get_or_insert_default();
    if held.before.as_ref().is_none_or(|before| before.size != size) {
        let image = || make(size, VK_FORMAT_R16G16B16A16_SFLOAT);
        held.before = Some(Before { size, images: [image()?, image()?, image()?], lamps });
    }
    let before = held.before.as_mut().ok_or("no images")?;
    before.lamps = lamps;
    let fresh: SmallVec<[_; 3]> = before.images.iter().filter_map(|image| image.to_general()).collect();
    barrier(ctx, cmd, &fresh);
    let layers = VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
    let region = VkImageCopy2::whole(layers, layers, [size[0], size[1], 1]);
    for (from, to) in [&light, &pane, &motion].into_iter().zip(&before.images) {
        // SAFETY: a recording command buffer, and images of one size and format in GENERAL.
        unsafe { ctx.copy_image(cmd, (from.image, VK_IMAGE_LAYOUT_GENERAL), (to.image, VK_IMAGE_LAYOUT_GENERAL), &[region]) };
    }
    barrier(ctx, cmd, &[]);
    sync::hold(cmd, (light, pane, motion, before.images.clone()));
    Ok(())
}

/// What a pass is to a list: the ones that make it, those that go over the tiles left in it, and the rebuild.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    Make,
    Trace,
    Rebuild,
}

impl From<Step> for Use {
    fn from(step: Step) -> Self {
        match step {
            Step::Reset | Step::Choose | Step::Classify => Self::Make,
            Step::Rebuild => Self::Rebuild,
            _ => Self::Trace,
        }
    }
}

struct List {
    from: u64,
    bytes: u64,
    /// By [`Use`]. The others are left with the title's.
    to: [Option<[u64; OTHERS]>; 3],
}

/// The counts of a list by class, and its tiles.
#[derive(Clone, Copy)]
struct Tiles {
    counts: u64,
    list: u64,
}

const CLASSES: u32 = 32;
/// The lists of the rebuild: for pixels with glass, and for those without.
const REBUILDS: u32 = 2;
/// Bytes from the count of one class to that of the next.
const COUNT: u64 = 32;
/// Where the view has how many tiles of rays there are across and down, and how many of the picture.
const RAY_TILES: u32 = 0x970 / 4;
const PICTURE_TILES: u32 = 0xb90 / 4;
/// How far a pixel may be off from those beside it, of 1 for white and as the eye sees it, before its tile is traced.
const EVEN: f32 = 0.003;

/// What the title's passes take for the other pixels in place of their own.
pub(crate) struct Others {
    size: [u32; 2],
    full: [u32; 2],
    tables: Tables,
    title: Vec<Arc<NativeImage>>,
    ids: Vec<u64>,
    twins: [Vec<Twin>; OTHERS],
    before: [Arc<OwnImage>; 3],
    lists: SmallVec<[List; 8]>,
    /// Which tiles are traced, and the counts of all lists of them.
    tiles: u64,
    counts: u64,
    /// The lists as the runs make them, then as they go over them: of fog and of lamps for each.
    made: [[Tiles; OTHERS]; 2],
    kept: [[Tiles; OTHERS]; 2],
    /// The title's own of the rebuild, and what is left of it.
    rebuilds: [Tiles; 2],
    pub globals: [u32; OTHERS],
    view: (u64, u64, [u64; OTHERS]),
    done: Vec<(u32, Use, [u32; OTHERS])>,
}

pub(super) fn put(at: u64, words: &[u32]) -> Result<u32, String> {
    if at == 0 {
        return Err("no memory for its tables".into());
    }
    // SAFETY: room of the list's own upload memory, at least as long as `words`, which the card reads once the list runs.
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), at as *mut u32, words.len()) };
    u32::try_from(at).map_err(|_| "its tables lie too high".into())
}

pub(super) fn read(at: u64, words: &mut [u32]) -> bool {
    // SAFETY: the bytes of `words`, any of which make a word.
    let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 4) };
    crate::d3d12x::crumbs::peek(at, bytes)
}

pub(super) fn moved(descriptor: &mut [u32], to: u64) {
    descriptor[0] = to as u32;
    descriptor[1] = descriptor[1] & 0xffff_0000 | (to >> 32) as u32 & 0xffff;
}

/// The title's view of a frame, which the card itself fills in, `turns` frames on. With none, one in which the points of the
/// fog lie in one place.
pub(super) fn turn(cmd: VkCommandBuffer, view: u64, bytes: u64, to: u64, turns: u32) -> Result<(), String> {
    static PASS: OnceLock<Result<Storage<0, 0, 6>, String>> = OnceLock::new();
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let pass = PASS
        .get_or_init(|| Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog_view.raw.spv")), "fog view").map_err(|why| why.to_string()))
        .as_ref()
        .map_err(Clone::clone)?;
    let words = (bytes / 4) as u32;
    let ([a, b], [c, d]) = (halves(view), halves(to));
    // SAFETY: a recording command buffer; the title's constants, and as much room of the list's own.
    unsafe { pass.dispatch(cmd, [], [], [a, b, c, d, words, turns], [words.div_ceil(64), 1, 1]) };
    Ok(())
}

fn halves(at: u64) -> [u32; 2] {
    [at as u32, (at >> 32) as u32]
}

/// A list of the title's whose entries are of one word each.
fn words_of(table: u32, slot: u64) -> Option<(u64, u64)> {
    let descriptor: [u32; 4] = super::words(u64::from(table) + slot * 32)?;
    buffer(table, slot).filter(|_| descriptor[1] >> 16 & 0x3fff == 4)
}

impl Others {
    /// `room` gives memory that the processor writes, `card` memory that the card does.
    pub(crate) fn new(cmd: VkCommandBuffer, tables: Tables, mut room: impl FnMut(usize) -> u64, mut card: impl FnMut(usize) -> u64) -> Result<Self, String> {
        let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
        let size = image(tables.choose, 8, &[RAY], None).map(|image| [image.desc.width, image.desc.height]).ok_or("its rays are not bound")?;
        let full = image(tables.rebuild, 17, &[CLEAR], None).map(|image| [image.desc.width, image.desc.height]).ok_or("its picture is not bound")?;
        if full.map(|side| side.div_ceil(2)) != size && full.map(|side| side / 2) != size {
            return Err(format!("{size:?} rays for a picture of {full:?}"));
        }
        let title = written(&tables)
            .iter()
            .enumerate()
            .map(|(at, &(table, slot, format))| {
                image(table, slot, &[format], Some(if at < PICTURES[0] { size } else { full })).ok_or_else(|| format!("image {at} of what it writes is not bound"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ids: Vec<_> = title.iter().map(|image| slot_map::image_id(image.image)).collect();
        if ids.contains(&0) {
            return Err("an image it writes has no number".into());
        }
        let mut some = |bytes: u64| Some(card(bytes as usize)).filter(|&at| at != 0).ok_or("no memory for its lists");
        let counted = u64::from(CLASSES) * COUNT;
        let tiles = some(u64::from(size[0].div_ceil(8) * size[1].div_ceil(4)) * 4)?;
        let counts = some(counted * 2 * OTHERS as u64 + u64::from(REBUILDS) * COUNT)?;
        let mut lists = SmallVec::<[List; 8]>::new();
        let (mut made, mut kept) = ([[Tiles { counts: 0, list: 0 }; OTHERS]; 2], [[Tiles { counts: 0, list: 0 }; OTHERS]; 2]);
        for (kind, (count, list)) in [(9, 8), (6, 7)].into_iter().enumerate() {
            let (from, bytes) = buffer(tables.classify, count).filter(|&(_, bytes)| bytes >= counted).ok_or("the counts of its tiles are not bound")?;
            let (all, long) = words_of(tables.classify, list).ok_or("a list of its tiles is not bound")?;
            for k in 0..OTHERS {
                made[kind][k] = Tiles { counts: some(bytes)?, list: some(long)? };
                kept[kind][k] = Tiles { counts: counts + counted * (kind * OTHERS + k) as u64, list: some(long)? };
            }
            lists.push(List { from, bytes, to: [Some(made[kind].map(|to| to.counts)), Some(kept[kind].map(|to| to.counts)), None] });
            lists.push(List { from: all, bytes: long, to: [Some(made[kind].map(|to| to.list)), Some(kept[kind].map(|to| to.list)), None] });
        }
        for table in tables.sorts {
            let (from, bytes) = buffer(table, 1).ok_or("a list of its rays is not bound")?;
            if !lists.iter().any(|list| list.from == from) {
                lists.push(List { from, bytes, to: [None, Some([some(bytes)?, some(bytes)?, some(bytes)?]), None] });
            }
        }
        let (from, bytes) = buffer(tables.reset, 1).ok_or("the counts of its picture are not bound")?;
        let (all, long) = words_of(tables.rebuild, 1).ok_or("the tiles of its picture are not bound")?;
        let left = Tiles { counts: counts + counted * 2 * OTHERS as u64, list: some(long)? };
        lists.push(List { from, bytes, to: [Some([some(bytes)?; OTHERS]), None, Some([left.counts; OTHERS])] });
        lists.push(List { from: all, bytes: long, to: [None, None, Some([left.list; OTHERS])] });
        let rebuilds = [Tiles { counts: from, list: all }, left];
        let (view, bytes) = buffer(tables.global, VIEW).ok_or("its view is not bound")?;
        if bytes > VIEW_BYTES {
            return Err("its view is longer than any known".into());
        }
        let mut global = vec![0u32; GLOBAL_SLOTS * 8];
        if !read(tables.global.into(), &mut global) {
            return Err("its table cannot be read".into());
        }
        let mut globals = [0; OTHERS];
        let turned = [(); OTHERS].map(|()| card(bytes as usize));
        for (to, &turned) in globals.iter_mut().zip(&turned) {
            if turned == 0 {
                return Err("no memory for its view".into());
            }
            moved(&mut global[VIEW as usize * 8..], turned);
            *to = put(room(global.len() * 4), &global)?;
        }
        let mut held = own();
        let held = held.get_or_insert_default();
        let before = held.before.as_ref().filter(|before| before.size == size && before.lamps == tables.lamps).ok_or("the light of its lamps was not kept")?;
        let before = before.images.clone();
        if held.pixels.as_ref().is_none_or(|pixels| (pixels.size, pixels.full) != (size, full)) {
            let twins = || -> Result<Vec<Twin>, String> {
                written(&tables)
                    .iter()
                    .enumerate()
                    .map(|(at, &(_, _, dxgi))| {
                        let format = if at == CHOICE[0] { VK_FORMAT_R32_UINT } else { format(dxgi) };
                        let image = make(if at < PICTURES[0] { size } else { full }, format)?;
                        let words = descriptor(&image, dxgi)?;
                        Ok((image, words))
                    })
                    .collect()
            };
            held.pixels = Some(Pixels { size, full, images: [twins()?, twins()?, twins()?] });
        }
        let twins = held.pixels.as_ref().ok_or("no images")?.images.clone();
        let fresh: Vec<_> = twins.iter().flatten().filter_map(|(image, _)| image.to_general()).collect();
        barrier(ctx, cmd, &fresh);
        // Held from the first pass on: one that is refused later leaves those before it on the list.
        let held: Vec<_> = twins.iter().flatten().map(|(image, _)| image.clone()).collect();
        sync::hold(cmd, (title.clone(), held, before.clone()));
        Ok(Self { size, full, tables, title, ids, twins, before, lists, tiles, counts, made, kept, rebuilds, globals, view: (view, bytes, turned), done: Vec::new() })
    }

    /// The table at `table` as `step` takes it for each of the other pixels.
    pub(crate) fn table(&mut self, step: Step, table: u32, mut room: impl FnMut(usize) -> u64) -> Result<[u32; OTHERS], String> {
        let kept = step.kept_from();
        let by = Use::from(step);
        if let Some(&(.., made)) = self.done.iter().find(|&&(of, other, _)| of == table && other == by) {
            return Ok(made);
        }
        let mut words = vec![0u32; PASS_SLOTS * 8];
        if !read(table.into(), &mut words) {
            return Err("a table cannot be read".into());
        }
        let mut made = [words.clone(), words.clone(), words.clone()];
        for slot in 0..step.slots() {
            let own: [u32; 8] = std::array::from_fn(|i| words[slot * 8 + i]);
            let at = slot * 8..slot * 8 + 8;
            if kept.contains(&(slot as u64)) {
                made.iter_mut().for_each(|words| words[at.clone()].copy_from_slice(&descriptors::null_words()));
            } else if let Some((.., id)) = release_slots::view_of(&own) {
                if let Some(image) = self.ids.iter().position(|&own| own == id) {
                    made.iter_mut().zip(&self.twins).for_each(|(words, twins)| words[at.clone()].copy_from_slice(&twins[image].1));
                }
            } else if own[3] >> 30 == 0 {
                let from = u64::from(own[0]) | u64::from(own[1] & 0xffff) << 32;
                if let Some(to) = self.lists.iter().find(|list| list.from == from).and_then(|list| list.to[by as usize]) {
                    made.iter_mut().zip(to).for_each(|(words, to)| moved(&mut words[at.clone()], to));
                }
            }
        }
        let mut tables = [0; OTHERS];
        for (to, words) in tables.iter_mut().zip(&made) {
            *to = put(room(words.len() * 4), words)?;
        }
        self.done.push((table, by, tables));
        Ok(tables)
    }

    /// Where a pass has the count of its groups.
    pub(crate) fn groups(&self, step: Step, at: u64) -> Result<[u64; OTHERS], String> {
        let list = self.lists.iter().find(|list| (list.from..list.from + list.bytes).contains(&at));
        let (list, to) = list.and_then(|list| Some((list, list.to[Use::from(step) as usize]?))).ok_or("a pass is counted elsewhere")?;
        Ok(to.map(|to| to + (at - list.from)))
    }

    /// Finds the tiles that the other runs are to trace.
    pub(crate) fn mark(&self, cmd: VkCommandBuffer) -> Result<(), String> {
        static PASS: OnceLock<Result<Storage<3, 0, 6, 3>, String>> = OnceLock::new();
        let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
        let pass = PASS
            .get_or_init(|| Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog_tiles.raw.spv")), "fog tiles").map_err(|why| why.to_string()))
            .as_ref()
            .map_err(Clone::clone)?;
        let depth = image(self.tables.rebuild, 15, &[DISTANCE], Some(self.full)).ok_or("the depth of its picture is not bound")?;
        let views = [self.title[SHOWN[0]].default_view, self.title[SHOWN[1]].default_view, depth.default_view];
        let ([a, b], [c, d]) = (halves(self.tiles), halves(self.counts));
        let lists = CLASSES * 2 * OTHERS as u32 + REBUILDS;
        // SAFETY: a recording command buffer, views of what the pass declares, and room of the list's own.
        unsafe { pass.dispatch(cmd, views, [], [a, b, c, d, lists, EVEN.to_bits()], self.tiled()) };
        sync::hold(cmd, depth);
        Ok(())
    }

    fn tiled(&self) -> [u32; 3] {
        [self.size[0].div_ceil(8), self.size[1].div_ceil(4), 1]
    }

    /// Leaves only those tiles in the lists.
    pub(crate) fn cull(&self, cmd: VkCommandBuffer) -> Result<(), String> {
        static PASS: OnceLock<Result<Storage<0, 0, 15>, String>> = OnceLock::new();
        let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
        let pass = PASS
            .get_or_init(|| Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog_cull.raw.spv")), "fog lists").map_err(|why| why.to_string()))
            .as_ref()
            .map_err(Clone::clone)?;
        let [across, down, _] = self.tiled();
        let run = |from: Tiles, to: Tiles, room: u32, places: u32, classes: u32| {
            let at = [self.view.0, self.tiles, from.counts, from.list, to.counts, to.list].map(halves);
            let mut words = [0; 15];
            words[..12].copy_from_slice(at.as_flattened());
            words[12..].copy_from_slice(&[across, places, u32::from(places == PICTURE_TILES)]);
            // SAFETY: a recording command buffer; the title's constants and lists, and as much room of the list's own.
            unsafe { pass.dispatch(cmd, [], [], words, [room.div_ceil(64), classes, 1]) };
        };
        for (made, kept) in self.made.iter().flatten().zip(self.kept.iter().flatten()) {
            run(*made, *kept, across * down, RAY_TILES, CLASSES);
        }
        run(self.rebuilds[0], self.rebuilds[1], self.full[0].div_ceil(8) * self.full[1].div_ceil(8), PICTURE_TILES, REBUILDS);
        Ok(())
    }

    /// Gives the tiles that are not traced what the title traced in them.
    pub(crate) fn fill(&self, cmd: VkCommandBuffer) -> Result<(), String> {
        static PASS: OnceLock<Result<Storage<20, 0, 2, 10>, String>> = OnceLock::new();
        let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
        let pass = PASS
            .get_or_init(|| Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog_fill.raw.spv")), "fog of even tiles").map_err(|why| why.to_string()))
            .as_ref()
            .map_err(Clone::clone)?;
        for twins in &self.twins {
            let views = std::array::from_fn(|at| if at < PICTURES[0] { self.title[at].default_view } else { twins[at - PICTURES[0]].0.view });
            // SAFETY: as in `choose`.
            unsafe { pass.dispatch(cmd, views, [], halves(self.tiles), self.tiled()) };
        }
        Ok(())
    }

    /// The title's view of this frame as each of the runs takes it.
    pub(crate) fn turn(&self, cmd: VkCommandBuffer) -> Result<(), String> {
        let (view, bytes, turned) = self.view;
        (1..).zip(turned).try_for_each(|(turns, to)| turn(cmd, view, bytes, to, turns))
    }

    pub(crate) fn choose(&self, cmd: VkCommandBuffer) -> Result<(), String> {
        static PASS: OnceLock<Result<Storage<14, 0, 0, 5>, String>> = OnceLock::new();
        let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
        let pass = PASS
            .get_or_init(|| Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog_rays.raw.spv")), "fog rays").map_err(|why| why.to_string()))
            .as_ref()
            .map_err(Clone::clone)?;
        let from = [(0, DISTANCE), (1, HALF), (2, DISTANCE)].map(|(slot, format)| image(self.tables.choose, slot, &[format], Some(self.full)));
        let [Some(glass), Some(reach), Some(depths)] = from else { return Err("the depth for its rays is not bound".into()) };
        let twin = |image: usize, k: usize| self.twins[k][CHOICE[image]].0.view;
        let views = std::array::from_fn(|at| match at {
            0 => glass.default_view,
            1 => reach.default_view,
            2 => depths.default_view,
            3 => self.title[CHOICE[2]].default_view,
            4 => self.title[CHOICE[0]].default_view,
            _ => twin((at - 5) / OTHERS, (at - 5) % OTHERS),
        });
        // SAFETY: a recording command buffer, and views of what the pass declares.
        unsafe { pass.dispatch(cmd, views, [], [], self.over()) };
        sync::hold(cmd, (glass, reach, depths));
        Ok(())
    }

    fn over(&self) -> [u32; 3] {
        [self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1]
    }

    pub(crate) fn lamps(&self, cmd: VkCommandBuffer) -> Result<(), String> {
        static PASS: OnceLock<Result<Storage<11, 0, 0, 8>, String>> = OnceLock::new();
        let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
        let pass = PASS
            .get_or_init(|| Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog_lamps.raw.spv")), "fog of far lamps").map_err(|why| why.to_string()))
            .as_ref()
            .map_err(Clone::clone)?;
        for twins in &self.twins {
            let views = std::array::from_fn(|at| match at {
                0..=2 => self.before[at].view,
                3..=5 => self.title[LIT[at - 3]].default_view,
                6 => self.title[CHOICE[2]].default_view,
                7 => twins[CHOICE[2]].0.view,
                _ => twins[LIT[at - 8]].0.view,
            });
            // SAFETY: as in `choose`.
            unsafe { pass.dispatch(cmd, views, [], [], self.over()) };
        }
        Ok(())
    }

    /// The other pixels into the title's pictures.
    pub(crate) fn pick(&self, cmd: VkCommandBuffer) -> Result<(), String> {
        static PASS: OnceLock<Result<Storage<13, 0, 2, 7>, String>> = OnceLock::new();
        let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
        let pass = PASS
            .get_or_init(|| Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog_pick.raw.spv")), "fog pixels").map_err(|why| why.to_string()))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut to = [0; PICTURES.len()];
        for (view, at) in to.iter_mut().zip(PICTURES) {
            *view = self.title[at].typed_storage_view().map_err(|why| format!("it cannot be written: {why}"))?;
        }
        for twins in &self.twins {
            let views = std::array::from_fn(|at| match at {
                0 => twins[CHOICE[2]].0.view,
                1..=6 => twins[PICTURES[at - 1]].0.view,
                _ => to[at - 7],
            });
            // SAFETY: as in `choose`. No two of the runs have a pixel in common.
            unsafe { pass.dispatch(cmd, views, [], halves(self.tiles), self.over()) };
        }
        Ok(())
    }
}
