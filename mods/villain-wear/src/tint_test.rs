//! Owner 12-13 ("try a tint test in the title and one on the fur masks too"): does a live write of a drawable's own
//! `tintOverride` constant (joaat f08653a5, a vec4 that is (1,1,1,0) in the title files) change how it draws?
//! Findings: cac-menu/findings/EY-eye-rgb.md s1.4.
//!
//! Config `tint_test = eyes|masks|both` (default off), `tint_test_value = r,g,b,w` (floats, default 1,0,0,1) and
//! `tint_test_view = face|head|hat|whole` (the menu camera while the test runs; default face).
//!
//! Targets, found in memory by their shader block (u32 shader hash + `atem`, the layout of packs.rpf drawables):
//! - eyes: shader 0x89a1cf72 on drawables named `*_eyes*` (every loaded eye, NPCs too: a test only);
//! - masks: shader 0xd5ed50f4 on drawables named `masksnovelty_*_059_*` / `*_060_*` (Cat and Fox family).
//! Block +0x08 points at the constant buffer pointer, +0x20 at the parameter layout (`{hash, type 3, byte offset,
//! size}` entries after an 8-byte header). The write lands only where the readback is the file's (1,1,1,0) or our
//! own value. Reads and writes go through `mem` (fault-safe). Probe events: tint_test_hit, tint_test_write.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::*};
use std::sync::Mutex;

use crate::mem;

const TINT_OVERRIDE: u32 = 0xf086_53a5;
const EYE_SHADER: u32 = 0x89a1_cf72;
const PED_SHADER: u32 = 0xd5ed_50f4;
const CHUNK: usize = 4 << 20;
const MAX_SCAN_BYTES: u64 = 64 << 30;
const FILE_VALUE: [f32; 4] = [1.0, 1.0, 1.0, 0.0];

static EYES: AtomicBool = AtomicBool::new(false);
static MASKS: AtomicBool = AtomicBool::new(false);
static VIEW: AtomicU8 = AtomicU8::new(255);
static VALUE: Mutex<[f32; 4]> = Mutex::new([1.0, 0.0, 0.0, 1.0]);

pub(crate) fn configure(cfg_text: &str) {
    let mode = crate::probe_logic::config_value(cfg_text, "tint_test").unwrap_or_default().to_ascii_lowercase();
    let (eyes, masks) = match mode.as_str() {
        "eyes" => (true, false),
        "masks" => (false, true),
        "both" => (true, true),
        _ => return,
    };
    if let Some(v) = crate::probe_logic::config_value(cfg_text, "tint_test_value") {
        let f: Vec<f32> = v.split(',').filter_map(|w| w.trim().parse::<f32>().ok()).collect();
        if f.len() == 4 && f.iter().all(|x| x.is_finite()) {
            if let Ok(mut g) = VALUE.lock() {
                *g = [f[0], f[1], f[2], f[3]];
            }
        }
    }
    use crate::section_cam::{view_index, View};
    let view = match crate::probe_logic::config_value(cfg_text, "tint_test_view").unwrap_or_default().to_ascii_lowercase().as_str() {
        "head" => Some(View::Head),
        "hat" => Some(View::Hat),
        "whole" => None,
        _ => Some(View::Face),
    };
    VIEW.store(view.map_or(255, view_index), Relaxed);
    EYES.store(eyes, Relaxed);
    MASKS.store(masks, Relaxed);
    let value = VALUE.lock().map(|g| *g).unwrap_or(FILE_VALUE);
    crate::log(&format!("tint_test: ON eyes={eyes} masks={masks} value={value:?} (TEST: tintOverride f08653a5 live write)"));
    std::thread::Builder::new().name("vw-tint-test".into()).spawn(worker).ok();
}

/// The menu camera the test wants (overlay: before the card capture's own view), None when off.
pub fn view_override() -> Option<u8> {
    let v = VIEW.load(Relaxed);
    ((EYES.load(Relaxed) || MASKS.load(Relaxed)) && v != 255).then_some(v)
}

fn worker() {
    let mut last = (usize::MAX, 0usize, 0usize);
    loop {
        let value = VALUE.lock().map(|g| *g).unwrap_or(FILE_VALUE);
        let (hits, st) = scan_and_write(value);
        if (hits, st.blocks, st.named) != last {
            crate::log(&format!(
                "tint_test: pass wrote/kept {hits}; scanned {} MB in {} regions, shader blocks eye {} ped {}, named {}, wanted {}, layout ok {}; sample names {:?}",
                st.scanned >> 20, st.regions, st.eye_blocks, st.ped_blocks, st.named, st.wanted, st.layout_ok, st.names
            ));
            last = (hits, st.blocks, st.named);
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
}

fn floats(b: &[u8]) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn to_bytes(v: [f32; 4]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for (i, f) in v.iter().enumerate() {
        o[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    o
}

/// The drawable name after a shader block (`<name>.#dr`, within 0x400 bytes), lower case.
fn name_after(block: usize) -> Option<String> {
    let mut b = vec![0u8; 0x400];
    if !mem::bytes(block, &mut b) {
        return None;
    }
    let end = b.windows(4).position(|w| w == b".#dr")?;
    let start = b[..end].iter().rposition(|c| *c == 0).map_or(0, |p| p + 1);
    let s = std::str::from_utf8(&b[start..end]).ok()?;
    (s.len() >= 4 && s.bytes().all(|c| c.is_ascii_graphic())).then(|| s.to_ascii_lowercase())
}

/// The byte offset of `tintOverride` in the constant buffer, from the parameter layout.
fn tint_offset(layout: usize) -> Option<usize> {
    let mut h = [0u8; 8];
    if !mem::bytes(layout, &mut h) {
        return None;
    }
    let count = usize::from(h[4]);
    if count == 0 || count > 96 {
        return None;
    }
    let mut e = vec![0u8; count * 8];
    if !mem::bytes(layout + 8, &mut e) {
        return None;
    }
    e.chunks_exact(8).find(|c| u32::from_le_bytes(c[..4].try_into().unwrap()) == TINT_OVERRIDE && c[4] == 3).map(|c| usize::from(c[5]))
}

#[derive(Default)]
struct Stats {
    scanned: u64,
    regions: usize,
    blocks: usize,
    eye_blocks: usize,
    ped_blocks: usize,
    named: usize,
    wanted: usize,
    layout_ok: usize,
    names: Vec<String>,
}

/// One block: (shader, address) -> the constant's address when it is ours to write.
fn target_of(shader: u32, block: usize, st: &mut Stats) -> Option<(usize, String)> {
    let name = name_after(block)?;
    st.named += 1;
    if st.names.len() < 6 && !st.names.contains(&name) {
        st.names.push(name.clone());
    }
    let wanted = match shader {
        EYE_SHADER => EYES.load(Relaxed) && name.contains("_eyes"),
        PED_SHADER => MASKS.load(Relaxed) && name.starts_with("masksnovelty_") && (name.contains("_059_") || name.contains("_060_")),
        _ => false,
    };
    if !wanted {
        return None;
    }
    st.wanted += 1;
    let p1 = mem::u64(block + 8)? as usize;
    // +0x08 names the constant buffer's pointer (in the files it points at the data right after it)
    let data = mem::u64(p1).map(|d| d as usize).filter(|d| *d == p1 + 8).unwrap_or(p1);
    let layout = mem::u64(block + 0x20)? as usize;
    let off = tint_offset(layout)?;
    st.layout_ok += 1;
    Some((data + off, name))
}

fn scan_and_write(value: [f32; 4]) -> (usize, Stats) {
    let mut st = Stats::default();
    let mut hits = 0usize;
    let mut scanned: u64 = 0;
    let mut buf: Vec<u8> = Vec::with_capacity(CHUNK);
    let want = to_bytes(value);
    // every readable region (the drawables may sit in read-only or high mappings); writes still need writable pages
    let vmas: Vec<(usize, usize)> = mem::vmas(false).into_iter().filter(|&(b, e)| e - b >= 0x40 && e - b <= (16 << 30)).collect();
    st.regions = vmas.len();
    for (base, end) in vmas {
        let size = end - base;
        let mut off = 0usize;
        while off < size && scanned < MAX_SCAN_BYTES {
            let take = (size - off).min(CHUNK);
            buf.resize(take, 0);
            if !mem::bytes(base + off, &mut buf) {
                off += take;
                continue;
            }
            scanned += take as u64;
            let mut pos = 0usize;
            while let Some(p) = buf[pos..].windows(4).position(|w| w == b"atem") {
                let at = pos + p;
                pos = at + 4;
                if at < 4 {
                    continue;
                }
                let shader = u32::from_le_bytes(buf[at - 4..at].try_into().unwrap());
                if shader != EYE_SHADER && shader != PED_SHADER {
                    continue;
                }
                let block = base + off + at - 4;
                st.blocks += 1;
                if shader == EYE_SHADER { st.eye_blocks += 1 } else { st.ped_blocks += 1 }
                let Some((addr, name)) = target_of(shader, block, &mut st) else { continue };
                let mut cur = [0u8; 16];
                if !mem::bytes(addr, &mut cur) {
                    continue;
                }
                if cur == want {
                    hits += 1;
                    continue;
                }
                if floats(&cur) != FILE_VALUE {
                    crate::probe_live::emit_ext("tint_test_hit", &[("name", name), ("at", format!("{addr:x}")), ("now", format!("{:?}", floats(&cur))), ("skipped", "1".into())]);
                    continue;
                }
                let ok = mem::write_bytes(addr, &want);
                crate::probe_live::emit_ext("tint_test_write", &[("name", name), ("at", format!("{addr:x}")), ("ok", u8::from(ok).to_string())]);
                if ok {
                    hits += 1;
                }
            }
            if take <= 0x40 {
                break;
            }
            off += take - 0x40;
        }
    }
    st.scanned = scanned;
    (hits, st)
}
