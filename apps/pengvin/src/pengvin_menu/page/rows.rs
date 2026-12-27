use super::*;
use super::tabs::{self, Kind};
use crate::pengvin_menu::hook::{read64, rva_if_image};
use crate::pengvin_menu::{shared, sys};

const FN_GET_LAYOUT_SIZE_RVA: usize = 0x593e30;

/// `row_container_node -> sid`; the node is the single-row container (`w >= 1200 && 80 <= h <= 220`), never the shared `SettingsList`.
pub(super) static ROW_SID_MAP: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());

/// `(title_fwuiText_node, sid)` pairs: Scaleform calls `ApplyText` on row titles before layout sizes the containers, so `ROW_SID_MAP` resolves from these later.
pub(super) static ROW_TITLE_NODES: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());
/// Stepper numerators met on PengVIn rows, each with the "/" and total nodes hidden beside it.
static COUNTERS: Mutex<Vec<(usize, Option<[usize; 2]>)>> = Mutex::new(Vec::new());

/// The rows of the tab on screen, as `title_row` reads them.
static TAB_TITLES: Mutex<Vec<(&[u8], Option<u32>)>> = Mutex::new(Vec::new());

static BENCHMARK_ACCEPT_ROW_TRACED: AtomicBool = AtomicBool::new(false);

pub(super) fn note_title(title: &'static [u8], sid: Option<u32>) {
    if let Ok(mut rows) = TAB_TITLES.lock() {
        rows.push((title, sid));
    }
}

pub(super) fn leave_tab() {
    if let Ok(mut rows) = TAB_TITLES.lock() {
        rows.clear();
    }
    // Before the next tab's rows take these widgets; the ones that stay PengVIn rows are hidden again.
    sync_totals(false);
}

pub(super) fn enter_tab(other: bool) {
    BENCHMARK_ACCEPT_ROW_TRACED.store(false, Ordering::Relaxed);
    if other {
        if let Ok(mut map) = ROW_SID_MAP.lock() {
            map.clear();
        }
        if let Ok(mut titles) = ROW_TITLE_NODES.lock() {
            titles.clear();
        }
    }
}

pub(super) fn leave_page() {
    if let Ok(mut rows) = TAB_TITLES.lock() {
        rows.clear();
        rows.shrink_to_fit();
    }
    if let Ok(mut map) = ROW_SID_MAP.lock() {
        map.clear();
        map.shrink_to_fit();
    }
    if let Ok(mut titles) = ROW_TITLE_NODES.lock() {
        titles.clear();
        titles.shrink_to_fit();
    }
    // The totals too while the nodes are still there: a pooled widget must not reach the stock menu without one.
    sync_totals(false);
    if let Ok(mut counters) = COUNTERS.lock() {
        counters.clear();
        counters.shrink_to_fit();
    }
}

fn peek_cstr_bytes(addr: usize, max_len: usize) -> Option<Vec<u8>> {
    if addr < 0x10000 || max_len == 0 {
        return None;
    }
    let first_page_rem = 4096 - (addr & 0xfff);
    let first_chunk = max_len.min(first_page_rem);
    let mut buf = sys::peek(addr, first_chunk)?;
    if buf.contains(&0) || first_chunk >= max_len {
        return Some(buf);
    }
    if let Some(rest) = sys::peek(addr + first_chunk, max_len - first_chunk) {
        buf.extend_from_slice(&rest);
    }
    Some(buf)
}

/// A slider's value text as a percent: "1.25" is "125%".
fn percent_text(shown: &str) -> Option<String> {
    let value: f32 = shown.trim().parse().ok().filter(|v: &f32| v.is_finite())?;
    Some(format!("{}%", (value * 100.0).round()))
}

/// The row of the tab on screen titled `s`, with its setting if `override_choice_text` rewrites its values.
fn title_row(rows: &[(&[u8], Option<u32>)], s: &str) -> Option<Option<u32>> {
    rows.iter()
        .find(|(title, _)| title.strip_suffix(b"\0") == Some(s.as_bytes()))
        .map(|&(_, sid)| sid)
}

/// Records the setting of the row a node shows; widgets are recycled, so a node showing a row without one forgets it.
fn note_row(map: &mut Vec<(usize, u32)>, node: usize, sid: Option<u32>) {
    match (map.iter().position(|e| e.0 == node), sid) {
        (Some(at), Some(sid)) => map[at].1 = sid,
        (Some(at), None) => {
            map.remove(at);
        }
        (None, Some(sid)) => {
            if map.len() >= 128 {
                map.drain(0..32);
            }
            map.push((node, sid));
        }
        (None, None) => {}
    }
}

fn stepper_label(sid: u32, at: usize) -> Option<&'static [u8]> {
    if sid == save_names::SID_PLAYTHROUGH {
        return save_names::playthrough_label(at);
    }
    if mods::is_mod_config_sid(sid) {
        return mods::lookup_mod_choice_label(sid, at);
    }
    if is_graphics_sid(sid) {
        return graphics::row(sid)?.labels.into_iter().nth(at).map(|label| intern(&zh::translate(&label)));
    }
    tabs::find(sid)?.label(at).map(zh::label)
}

fn is_stepper_numerator(node: usize) -> bool {
    let Some(parent) = read64(node + 0x70) else { return false };
    if parent < 0x10000 {
        return false;
    }
    let nch = read32(parent + 0x16c).unwrap_or(0);
    let ch = read64(parent + 0x170).unwrap_or(0);
    if nch < 3 || ch < 0x10000 {
        return false;
    }
    if read64(ch).unwrap_or(0) != node {
        return false;
    }
    let c1 = read64(ch + 8).unwrap_or(0);
    let c2 = read64(ch + 16).unwrap_or(0);
    let vt1 = read64(c1).and_then(rva_if_image).unwrap_or(0);
    let vt2 = read64(c2).and_then(rva_if_image).unwrap_or(0);
    vt1 == VT_FWUI_TEXT_RVA && vt2 == VT_FWUI_TEXT_RVA
}

fn note_counter(counters: &mut Vec<(usize, Option<[usize; 2]>)>, node: usize) {
    if !counters.iter().any(|counter| counter.0 == node) {
        counters.push((node, None));
    }
}

/// Hides the total of each numerator on a PengVIn row and shows it again once its widget is on another row.
/// `look_up` gives whether it is on one and its total's nodes, or None for a node that is no numerator any more.
fn update_counters(
    counters: &mut Vec<(usize, Option<[usize; 2]>)>,
    look_up: impl Fn(usize) -> Option<(bool, [usize; 2])>,
    mut set_visible: impl FnMut(usize, bool),
) {
    counters.retain_mut(|(numerator, hidden)| {
        let found = look_up(*numerator);
        let hide = found.and_then(|(graphics, total)| graphics.then_some(total));
        // Shown by the nodes remembered from hiding them: a numerator that fails the lookup no longer leads there.
        if *hidden != hide {
            (*hidden).into_iter().flatten().for_each(|node| set_visible(node, true));
        }
        hide.into_iter().flatten().for_each(|node| set_visible(node, false));
        *hidden = hide;
        found.is_some()
    });
}

/// Judged by the exact row alone, so a counter outside any row, like the list's own, is never hidden.
fn counter_on_own_row(node: usize) -> Option<(bool, [usize; 2])> {
    if read64(node).and_then(rva_if_image) != Some(VT_FWUI_TEXT_RVA) || !is_stepper_numerator(node) {
        return None;
    }
    let children = read64(node + 0x70).and_then(|parent| read64(parent + 0x170))?;
    let total = [read64(children + 8)?, read64(children + 16)?];
    let row = find_exact_row_node(node);
    let map = ROW_SID_MAP.lock().ok()?;
    Some((map.iter().any(|&(of, _)| Some(of) == row), total))
}

/// Shows or hides a counter's "/" or total; the arrows step the item, which this leaves alone.
fn set_total_node_visible(node: usize, visible: bool) {
    // A remembered address may since hold something else.
    if read64(node).and_then(rva_if_image) == Some(VT_FWUI_TEXT_RVA) {
        crate::pengvin_menu::menu::set_node_visible(node, visible);
    }
}

/// Brings every noted total in line with its row; `hide` false shows them all.
pub(super) fn sync_totals(hide: bool) {
    // Taken out of the lock: showing a node runs title code, which may draw a text and note a counter.
    let Ok(mut counters) = COUNTERS.lock().map(|mut counters| std::mem::take(&mut *counters)) else { return };
    let look_up = |node| counter_on_own_row(node).map(|(own, total)| (own && hide, total));
    update_counters(&mut counters, look_up, set_total_node_visible);
    if let Ok(mut kept) = COUNTERS.lock() {
        for (node, _) in std::mem::replace(&mut *kept, counters) {
            note_counter(&mut kept, node);
        }
    }
}

/// Stops before the shared `SettingsList` (`h > 220`) so two rows never share a key in `ROW_SID_MAP`.
fn find_exact_row_node(node: usize) -> Option<usize> {
    let base = GAME_BASE.load(Ordering::Relaxed);
    if base == 0 || node < 0x10000 {
        return None;
    }
    let get_sz: extern "win64" fn(usize) -> *const [f32; 2] =
        unsafe { std::mem::transmute(base + FN_GET_LAYOUT_SIZE_RVA) };
    let mut cur = node;
    for _ in 0..12 {
        let p = read64(cur + 0x70)?;
        if p < 0x10000 || p == cur {
            break;
        }
        let sz_ptr = get_sz(p);
        if !sz_ptr.is_null() {
            let sz = unsafe { *sz_ptr };
            if sz[0] >= 1200.0 && (80.0..=220.0).contains(&sz[1]) {
                return Some(p);
            }
            if sz[1] > 260.0 {
                break;
            }
        }
        cur = p;
    }
    None
}

fn row_ancestors_of(node: usize) -> ([usize; 8], usize) {
    let base = GAME_BASE.load(Ordering::Relaxed);
    let get_sz: Option<extern "win64" fn(usize) -> *const [f32; 2]> = if base != 0 {
        Some(unsafe { std::mem::transmute::<usize, extern "win64" fn(usize) -> *const [f32; 2]>(base + FN_GET_LAYOUT_SIZE_RVA) })
    } else {
        None
    };
    let mut out = [0usize; 8];
    let mut len = 0usize;
    let mut cur = node;
    for _ in 0..8 {
        let Some(p) = read64(cur + 0x70) else { break };
        if p < 0x10000 || p == cur {
            break;
        }
        if let Some(f) = get_sz {
            let sz_ptr = f(p);
            if !sz_ptr.is_null() {
                let sz = unsafe { *sz_ptr };
                if sz[1] > 260.0 {
                    break;
                }
            }
        }
        out[len] = p;
        len += 1;
        cur = p;
    }
    (out, len)
}

pub(super) fn resolve_pending_title_rows() {
    let titles: Vec<(usize, u32)> = ROW_TITLE_NODES
        .lock()
        .map(|v| v.clone())
        .unwrap_or_default();
    if titles.is_empty() {
        return;
    }
    for (tnode, sid) in titles {
        if let Some(row) = find_exact_row_node(tnode)
            && let Ok(mut map) = ROW_SID_MAP.lock() {
                note_row(&mut map, row, Some(sid));
            }
    }
}

/// Needs at least 2 distinct row titles registered, so a shared multi-row container is ambiguous rather than a wrong label.
fn find_row_sid_by_lca(num_node: usize) -> Option<u32> {
    let titles: Vec<(usize, u32)> = ROW_TITLE_NODES
        .lock()
        .map(|v| v.clone())
        .unwrap_or_default();
    if titles.len() < 2 {
        return None;
    }
    let first_sid = titles[0].1;
    if !titles.iter().any(|t| t.1 != first_sid) {
        return None;
    }
    let (num_anc, num_len) = row_ancestors_of(num_node);
    for &cand in &num_anc[..num_len.min(5)] {
        let mut matched_sid: Option<u32> = None;
        let mut ambiguous = false;
        for &(tnode, sid) in &titles {
            let (t_anc, t_len) = row_ancestors_of(tnode);
            if t_anc[..t_len.min(5)].contains(&cand) {
                if let Some(prev) = matched_sid {
                    if prev != sid {
                        ambiguous = true;
                        break;
                    }
                } else {
                    matched_sid = Some(sid);
                }
            }
        }
        if ambiguous {
            return None;
        }
        if let Some(sid) = matched_sid {
            return Some(sid);
        }
    }
    None
}

pub fn override_choice_text(node: usize, text_addr: usize) -> Option<&'static [u8]> {
    if !PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) || node < 0x10000 || text_addr < 0x10000 {
        return None;
    }
    let b = peek_cstr_bytes(text_addr, 256)?;
    let len = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    let s = std::str::from_utf8(&b[..len]).ok()?.trim();
    if s.is_empty() {
        return None;
    }

    if ACTIVE_TAB_ID.load(Ordering::Acquire) == TAB_MODS_ID
        && let Some(text) = mods::hotkey_text(node, find_exact_row_node(node), text_addr, s)
    {
        if let Ok(mut titles) = ROW_TITLE_NODES.lock() {
            note_row(&mut titles, node, None);
        }
        return text;
    }

    if matches!(s, "Run Benchmark" | "运行基准测试")
        && tracing::enabled!(target: "pengvin_menu", tracing::Level::DEBUG)
        && !BENCHMARK_ACCEPT_ROW_TRACED.load(Ordering::Relaxed)
        && let Some(row) = find_exact_row_node(node)
        && !BENCHMARK_ACCEPT_ROW_TRACED.swap(true, Ordering::Relaxed)
    {
        crate::pengvin_menu::menu::trace_row_accept_behavior(row);
    }

    let titled = TAB_TITLES.lock().ok().and_then(|rows| title_row(&rows, s));
    if let Some(sid) = titled {
        mods::forget_hotkey_node(node);
        if let Ok(mut titles) = ROW_TITLE_NODES.lock() {
            note_row(&mut titles, node, sid);
        }
        if let Some(row) = find_exact_row_node(node)
            && let Ok(mut map) = ROW_SID_MAP.lock() {
                note_row(&mut map, row, sid);
            }
        return None;
    }

    if matches!(s, "Off" | "On" | "Auto")
        && pengvin_core::hud::menu_zh_cn()
        && matches!(
            ACTIVE_TAB_ID.load(Ordering::Acquire),
            TAB_GENERAL_ID
                | TAB_DISPLAY_ID
                | TAB_GRAPHICS_ID
                | TAB_INPUT_ID
                | TAB_OVERLAYS_ID
                | TAB_ADVANCED_ID
                | TAB_MODS_ID
        )
    {
        return Some(intern(&zh::translate(s)));
    }
    let position: f32 = s.parse().ok()?;
    let sid = row_sid(node);
    // The Frame Rate Limit slider stands at an index into its caps: it shows the cap's FPS, and Off past the top. The
    // value column is about 3 digits wide, so the word is short.
    match sid.and_then(tabs::find).map(|setting| &setting.kind) {
        Some(Kind::Rate(_)) => return Some(zh::label(shared::slider_label(position))),
        Some(Kind::Slider { percent: true, .. }) => {
            if let Some(percent) = percent_text(s) {
                return Some(intern(&percent));
            }
        }
        _ => {}
    }

    let num: usize = s.parse().ok()?;
    if !(1..=256).contains(&num) || !is_stepper_numerator(node) {
        return None;
    }
    let label = stepper_label(sid?, num - 1)?;
    if let Ok(mut counters) = COUNTERS.lock() {
        note_counter(&mut counters, node);
    }
    Some(label)
}

/// The setting of the row `node` is in, from the row titles seen so far.
fn row_sid(node: usize) -> Option<u32> {
    resolve_pending_title_rows();
    if let Some(row) = find_exact_row_node(node)
        && let Ok(map) = ROW_SID_MAP.lock()
        && let Some(&(_, sid)) = map.iter().find(|e| e.0 == row)
    {
        return Some(sid);
    }
    find_row_sid_by_lca(node)
}
