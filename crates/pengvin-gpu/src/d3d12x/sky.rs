use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use super::backend::{VkBackend, VkCommandBuffer};
use super::{crumbs, light_cache, readback};
use crate::external::raw::image;
use crate::vk::ffi::{VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT};

const VIEW: u32 = 0xe778_3e70;
const MAIN: u32 = 0xa483_fde5;
const AIR_SLOT: u32 = 17;
const AIR_BYTES: usize = 0x100;
const LIGHT_SLOT: u32 = 11;
const LIGHT_BYTES: usize = 0x190;

pub struct Table {
    pub size: [u32; 2],
    pub format: u32,
    pub texels: Vec<u8>,
}

#[derive(Default)]
pub struct Sky {
    pub air: Vec<u32>,
    pub light: Vec<u32>,
    pub view_tables: Vec<Table>,
    pub main_tables: Vec<Table>,
}

struct Asked {
    turn: u32,
    sky: Sky,
}

static WANTED: AtomicBool = AtomicBool::new(false);
static ASKED: Mutex<Asked> = Mutex::new(Asked {
    turn: 0,
    sky: Sky { air: Vec::new(), light: Vec::new(), view_tables: Vec::new(), main_tables: Vec::new() },
});
static LANDED: Condvar = Condvar::new();
static READING: Mutex<()> = Mutex::new(());

fn asked() -> MutexGuard<'static, Asked> {
    ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn read(most: Duration) -> Option<Sky> {
    let _one = READING.lock().unwrap_or_else(|e| e.into_inner());
    let mut asked = asked();
    asked.turn += 1;
    asked.sky = Sky::default();
    WANTED.store(true, Ordering::Release);
    let missing = |asked: &mut Asked| asked.sky.view_tables.is_empty() || asked.sky.main_tables.is_empty();
    let (mut asked, _) = LANDED.wait_timeout_while(asked, most, missing).unwrap_or_else(|e| e.into_inner());
    WANTED.store(false, Ordering::Release);
    asked.turn += 1;
    let sky = std::mem::take(&mut asked.sky);
    (!sky.air.is_empty()).then_some(sky)
}

#[inline]
pub(super) fn wanted(program: impl FnOnce() -> Option<u32>) -> Option<u32> {
    WANTED.load(Ordering::Relaxed).then(program).flatten().filter(|program| matches!(*program, VIEW | MAIN))
}

fn constants(table: u32, slot: u32, bytes: usize) -> Vec<u32> {
    let mut read = vec![0; bytes];
    match light_cache::descriptor(table, slot) {
        Some((address, _)) if crumbs::peek(address, &mut read) => {
            read.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect()
        }
        _ => Vec::new(),
    }
}

pub(super) fn copy(vk: &VkBackend, cmd: VkCommandBuffer, program: u32, [global, pass]: [u32; 2]) -> bool {
    let main = program == MAIN;
    let mut asked = asked();
    let done = if main { !asked.sky.light.is_empty() } else { !asked.sky.air.is_empty() };
    if done {
        return false;
    }
    if main {
        asked.sky.light = constants(pass, LIGHT_SLOT, LIGHT_BYTES);
    } else {
        asked.sky.air = constants(global, AIR_SLOT, AIR_BYTES);
    }
    let turn = asked.turn;
    drop(asked);
    let slots = if main { [5, 6] } else { [0, 1] };
    let images: Vec<_> = slots
        .into_iter()
        .filter_map(|slot| image(pass, slot, &[], None))
        .filter(|image| {
            image.effective_usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT != 0
                && !image.format_info.is_compressed
                && image.format_info.aspect_mask() == VK_IMAGE_ASPECT_COLOR_BIT
                && image.desc.width.max(image.desc.height) <= 512
        })
        .collect();
    let mut bytes = 0;
    let mut regions = Vec::with_capacity(images.len());
    let mut tables = Vec::with_capacity(images.len());
    for image in &images {
        let size = [image.desc.width, image.desc.height];
        let length = size[0] as usize * size[1] as usize * image.format_info.element_bytes as usize;
        regions.push((image.image, bytes, VK_IMAGE_ASPECT_COLOR_BIT, size));
        tables.push((size, image.desc.dxgi_format, bytes..bytes + length));
        bytes += length.next_multiple_of(16);
    }
    if regions.is_empty() {
        return false;
    }
    let land = move |read: &[u8]| {
        let _held = images;
        let mut asked = self::asked();
        if asked.turn != turn {
            return;
        }
        let tables = tables
            .into_iter()
            .map(|(size, format, at)| Table { size, format, texels: read[at].to_vec() })
            .collect();
        if main {
            asked.sky.main_tables = tables;
        } else {
            asked.sky.view_tables = tables;
        }
        LANDED.notify_all();
    };
    readback::capture(vk, cmd, bytes, Box::new(land), &regions)
}
