#![allow(unsafe_code, non_snake_case)]

#[path = "restart.rs"]
pub(super) mod restart;

use super::hook::{hook_inline_n, hook_vtable_slot, read32, read64, rva_if_image};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

const VT_FWUI_PAGE_RVA: usize = 0x61a1ac0;
const SLOT_PAGE_ON_ATTACH: usize = 26; // +0xd0
const FN_PAGE_ON_ATTACH_RVA: usize = 0x5949b30;
const SLOT_PAGE_ON_DETACH: usize = 51; // +0x198
const FN_PAGE_ON_DETACH_RVA: usize = 0x22bc450;

const VT_FWUI_GRID_RVA: usize = 0x631ad00;
const SLOT_GRID_DTOR: usize = 0; // +0x00
const FN_GRID_DTOR_RVA: usize = 0x22cc910;
const VT_FWUI_LIST_ITEM_RVA: usize = 0x6310470;
const FN_GET_LAYOUT_POS_RVA: usize = 0x0593e40;
const VT_FWUI_TEXT_RVA: usize = 0x61a2c90;
const VT_COMP_BEHAVIOR_RVA: usize = 0x61bed90;
const VT_HOTKEY_COMP_RVA: usize = 0x61bea00;

const FN_DEEP_CLONE_RVA: usize = 0x19d49e0;
const GLOBAL_UI_ALLOC_RVA: usize = 0x69735f0;
const FN_POST_CLONE_INIT_RVA: usize = 0x195c2c0;
const FN_SET_VISIBLE_RVA: usize = 0x0b844a0;
const FN_INSERT_CHILD_RVA: usize = 0x1998580;
const FN_TRIGGER_FLOW_ACTION_RVA: usize = 0x230bb90;
const FN_UI_PROMPT_SUBMIT_RVA: usize = 0x0b1e6d0;
// RAGE TLS allocator scope guard + allocator-0 alloc (matching 0x14066b6e0):
const FN_PUSH_TLS_ALLOC_RVA: usize = 0x4fc9930;
const FN_POP_TLS_ALLOC_RVA: usize = 0x4fd9d80;
const FN_MEM_ALLOC_RVA: usize = 0x4d9c140;

const PAUSE_APP_HASH: u32 = 0x770f1a11;
const PAUSE_PAGE_ID: u64 = 0xf513ba6d_770f1a11;
/// The page attached when the map actions become active, including the direct map shortcut.
const MAP_PAGE_ID: u64 = 0x9273ee38_8646b488;
/// The settings page, opened on its CONTROL SCHEME tab (the controller diagram).
const SETTINGS_PAGE_ID: u64 = 0xea876174_2e95ba1e;
const LANDING_PAGE_ID: u64 = 0x44b19b07_9837fb2e;
const PAUSE_GRID_ID: u64 = 0x10e9604e_770f1a11;
const SETTINGS_ITEM_ID: u64 = 0xb662fc4e_770f1a11;
/// The title's Store row, hidden: PengVIn runs the title offline.
const STORE_ITEM_ID: u64 = 0x557529ee_770f1a11;

const ACCEPT_COMP_HASH: u32 = 0xc427433c;
const SETTINGS_EVENT_HASH: u32 = 0x0fd0408d;
const PENGVIN_EVENT_HASH: u32 = 0x50454e47;
const PENGVIN_ID_XOR: u32 = 0x50454e47;
const EXIT_EVENT_HASH: u32 = 0x45584954;
const EXIT_ID_XOR: u32 = 0x45584954;
const ACCOUNT_PICKER_COMP_HASH: u32 = 0x250caea6;
const LANDING_EXIT_COMP_HASH: u32 = 0x5056_4558;
/// The boot screen's Account Picker hotkey opens the Saves tab instead.
#[cfg(feature = "launcher")]
const SAVES_EVENT_HASH: u32 = 0x5056_5356;
/// The title's native `IB_EXIT` hold-B / hold-Circle / hold-Cancel UI action hash (`.data` +0x6969b10).
const LANDING_EXIT_INPUT_HASH: u32 = 0x9304_938d;

const GLOBAL_ALERT_MGR_RVA: usize = 0x9e24df8;
const FN_ALERT_PUSH_AUTO_RVA: usize = 0x2359940;
const FN_ALERT_ON_ACTION_RVA: usize = 0x2358620;
const ALERT_ACT_PRIMARY: u32 = 0xbecd815a;   // Confirm (A / Enter)
const ALERT_ACT_SECONDARY: u32 = 0x946f81f8; // Cancel  (B / Esc)

use super::page::{
    H_EXIT_TITLE, H_EXIT_BODY, H_EXIT_CONFIRM, H_EXIT_CANCEL,
    H_RES_TITLE, H_RES_BODY, H_RES_BODY_NEXT_LAUNCH, H_PRESET_TITLE, H_PRESET_BODY,
};

#[repr(C)]
struct AlertButtons {
    btn0_hash: u32,
    btn1_hash: u32,
    btn2_hash: u32,
    btn3_hash: u32,
    btn4_hash: u32,
    hold_mask: u8,
    _pad: [u8; 3],
}

pub static PENGVIN_LABEL_CSTR: &[u8] = b"PengVIn\0";
pub static EXIT_LABEL_CSTR: &[u8] = b"Exit Game\0";

static GAME_BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_PAGE_ON_ATTACH: AtomicUsize = AtomicUsize::new(0);
static ORIG_PAGE_ON_DETACH: AtomicUsize = AtomicUsize::new(0);
static PAGE_DETACH_HOOKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ORIG_GRID_DTOR: AtomicUsize = AtomicUsize::new(0);
static ORIG_TRIGGER_FLOW: AtomicUsize = AtomicUsize::new(0);
static ORIG_ALERT_ON_ACTION: AtomicUsize = AtomicUsize::new(0);
static ORIG_GET_LAYOUT_POS: AtomicUsize = AtomicUsize::new(0);
static ORIG_UI_PROMPT_SUBMIT: AtomicUsize = AtomicUsize::new(0);

static PAUSE_PAGE_NODE: AtomicUsize = AtomicUsize::new(0);
static LANDING_EXIT_BAG: AtomicUsize = AtomicUsize::new(0);
static LANDING_EXIT_OLD_PTR: AtomicUsize = AtomicUsize::new(0);
static LANDING_EXIT_OLD_CNT_CAP: AtomicU32 = AtomicU32::new(0);
static PENGVIN_ITEM_NODE: AtomicUsize = AtomicUsize::new(0);
static PENGVIN_TEXT_NODE: AtomicUsize = AtomicUsize::new(0);
static EXIT_ITEM_NODE: AtomicUsize = AtomicUsize::new(0);
static EXIT_TEXT_NODE: AtomicUsize = AtomicUsize::new(0);
static STORE_ITEM_NODE: AtomicUsize = AtomicUsize::new(0);
static STORE_TEXT_NODE: AtomicUsize = AtomicUsize::new(0);
static STORE_HIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Forgets the Store row of a Pause page that went away, or before a new one is searched.
fn forget_store_row() {
    STORE_ITEM_NODE.store(0, Ordering::Release);
    STORE_TEXT_NODE.store(0, Ordering::Release);
    STORE_HIDDEN.store(false, Ordering::Relaxed);
    publish_host_rows();
}

/// Tells mods which rows of the Pause page are PengVIn's (`pause_menu.row_owner`).
fn publish_host_rows() {
    pengvin_runtime::mods::pause_rows::set_host_rows(
        PENGVIN_ITEM_NODE.load(Ordering::Acquire),
        EXIT_ITEM_NODE.load(Ordering::Acquire),
        STORE_ITEM_NODE.load(Ordering::Acquire),
    );
}

static EXIT_ALERT_HANDLE: AtomicU64 = AtomicU64::new(0);
static RES_ALERT_HANDLE: AtomicU64 = AtomicU64::new(0);
static PRESET_ALERT_HANDLE: AtomicU64 = AtomicU64::new(0);
static LOAD_ALERT_HANDLE: AtomicU64 = AtomicU64::new(0);
static SAVED_GRID_NODE: AtomicUsize = AtomicUsize::new(0);
static SAVED_GRID_OLD_PTR: AtomicUsize = AtomicUsize::new(0);
static SAVED_GRID_OLD_CAP: AtomicUsize = AtomicUsize::new(0);
static SAVED_GRID_OLD_CNT: AtomicUsize = AtomicUsize::new(0);
#[derive(Default)]
struct ActivePauseState {
    current_page: usize,
    current_gen: u64,
    active_grid: usize,
    active_grid_page: usize,
    active_grid_gen: u64,
}

static ACTIVE_PAUSE: std::sync::Mutex<ActivePauseState> =
    std::sync::Mutex::new(ActivePauseState {
        current_page: 0,
        current_gen: 0,
        active_grid: 0,
        active_grid_page: 0,
        active_grid_gen: 0,
    });
static SELECT_COUNT: AtomicU64 = AtomicU64::new(0);
static PAUSE_OPENS: AtomicU64 = AtomicU64::new(0);
static PENGVIN_OVERRIDES: AtomicU32 = AtomicU32::new(0);
static EXIT_OVERRIDES: AtomicU32 = AtomicU32::new(0);

/// `sys::peek` is two system calls under a lock, so the text of every `ApplyText` is read only while the Pause page is attached.
pub fn pause_is_open() -> bool {
    PAUSE_PAGE_NODE.load(Ordering::Acquire) != 0
}

pub fn pause_opens() -> u64 {
    PAUSE_OPENS.load(Ordering::Relaxed)
}

/// The label for a cloned row's text node, and whether this is that row's first override since the Pause page attached.
pub fn sidebar_label_override(node: usize) -> Option<(&'static [u8], bool)> {
    if node == 0 {
        return None;
    }
    if node == PENGVIN_TEXT_NODE.load(Ordering::Acquire) {
        return Some((
            PENGVIN_LABEL_CSTR,
            PENGVIN_OVERRIDES.fetch_add(1, Ordering::Relaxed) == 0,
        ));
    }
    if node == EXIT_TEXT_NODE.load(Ordering::Acquire) {
        return Some((
            if pengvin_core::hud::menu_zh_cn() {
                c"退出游戏".to_bytes_with_nul()
            } else {
                EXIT_LABEL_CSTR
            },
            EXIT_OVERRIDES.fetch_add(1, Ordering::Relaxed) == 0,
        ));
    }
    None
}

/// Hides the Store row when the title draws its label. The title shows its rows again after the page attaches,
/// so hiding it there does not last. The grid lays out and moves focus over visible rows only.
pub fn note_store_text(node: usize) {
    if node == 0 || node != STORE_TEXT_NODE.load(Ordering::Acquire) {
        return;
    }
    let row = STORE_ITEM_NODE.load(Ordering::Acquire);
    if read64(row + 0x80) != Some(STORE_ITEM_ID as usize) {
        return;
    }
    set_node_visible(row, false);
    if !STORE_HIDDEN.swap(true, Ordering::Relaxed) {
        super::log(&format!("menu: open #{} hid the Store row {row:#x}", pause_opens()));
    }
}

static SETTINGS_TEXT_NODES_SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Logs, once per node per Pause open, a text node the title gives "Settings": the Settings row's own, or one the clones still carry.
pub fn note_settings_text(node: usize, disp: usize) {
    let Ok(mut seen) = SETTINGS_TEXT_NODES_SEEN.lock() else {
        return;
    };
    if seen.contains(&node) || seen.len() >= 16 {
        return;
    }
    seen.push(node);
    drop(seen);
    super::log(&format!(
        "menu: open #{} fwuiText::ApplyText \"Settings\" on node={node:#x} disp={disp:#x} (not overridden)",
        pause_opens()
    ));
}

fn child_slot(node: usize, i: usize) -> Option<usize> {
    let nch = read32(node + 0x16c).unwrap_or(0) as usize;
    let ch_arr = read64(node + 0x170).unwrap_or(0);
    if i >= nch || nch > 64 || ch_arr < 0x10000 {
        return None;
    }
    read64(ch_arr + i * 8).filter(|&ch| ch >= 0x10000)
}

/// The children of an attached `node` that name it as their parent, with their slots. `+0x168` (cap),
/// `+0x16c` (count) and `+0x170` (array) are a child array only on containers: fwuiText's draw reads
/// `+0x168` as a pointer, so on a text node they read a pointer's high half as a count and walk into
/// other rows. Attaching a child writes its parent to the child's `+0x70` (`+0x669d40`), which no
/// node reached that way carries.
fn children(node: usize) -> Vec<(usize, usize)> {
    let nch = read32(node + 0x16c).unwrap_or(0) as usize;
    (0..nch.min(64))
        .filter_map(|i| child_slot(node, i).map(|ch| (i, ch)))
        .filter(|&(_, ch)| read64(ch + 0x70) == Some(node))
        .collect()
}

/// fwuiText's draw (vtable slot 38, +0x7bed20) reaches `ApplyText` only when
/// `(+0x58 == 1 && +0x60 != 3) || (+0x5c == 1 && +0x64 != 3) || (+0x14d & 2)`, then clears bit 2 of +0x14d.
fn text_draw_gate(node: usize) -> String {
    if node < 0x10000 {
        return String::from("<no text node>");
    }
    let r = |off: usize| read32(node + off).map_or(-1, |v| v as i64);
    let flags = read32(node + 0x14c).map_or(-1, |v| ((v >> 8) & 0xff) as i64);
    let opens = (r(0x58) == 1 && r(0x60) != 3)
        || (r(0x5c) == 1 && r(0x64) != 3)
        || (flags >= 0 && flags & 2 != 0);
    format!(
        "+0x58={} +0x5c={} +0x60={} +0x64={} +0x14d={flags:#x} draw_applies={opens}",
        r(0x58),
        r(0x5c),
        r(0x60),
        r(0x64)
    )
}

fn find_node_dfs(root: usize, want_vt_rva: usize, want_id: u64, max_depth: usize, visited: &mut usize) -> Option<usize> {
    if root < 0x10000 || *visited >= 512 {
        return None;
    }
    *visited += 1;
    let vt = read64(root).and_then(rva_if_image).unwrap_or(0);
    let id = read64(root + 0x80).unwrap_or(0) as u64;
    if vt == want_vt_rva && (want_id == 0 || id == want_id) {
        return Some(root);
    }
    if max_depth == 0 {
        return None;
    }
    children(root)
        .into_iter()
        .find_map(|(_, ch)| find_node_dfs(ch, want_vt_rva, want_id, max_depth - 1, visited))
}

/// Visits `clone` in step with `source`, the attached row it was deep-cloned from. A fresh clone's
/// children do not name it at `+0x70` yet (that is written on attach), so which of its slots are
/// children is taken from the source's, and each clone node must have its source node's vtable.
fn walk_clone(source: usize, clone: usize, depth: usize, visit: &mut impl FnMut(usize, usize)) {
    if depth > 8 {
        return;
    }
    visit(source, clone);
    for (i, src_ch) in children(source) {
        if let Some(ch) = child_slot(clone, i)
            && read64(ch).is_some_and(|vt| Some(vt) == read64(src_ch))
        {
            walk_clone(src_ch, ch, depth + 1, visit);
        }
    }
}

fn customize_clone(node: usize, id_xor: u32, out_images: &mut Vec<(usize, u8)>) {
    let vt = read64(node).and_then(rva_if_image).unwrap_or(0);
    let id = read64(node + 0x80).unwrap_or(0) as u64;
    if (id as u32) == PAUSE_APP_HASH {
        let new_hi = ((id >> 32) as u32) ^ id_xor;
        let new_id = (id & 0xffff_ffff) | ((new_hi as u64) << 32);
        // SAFETY: `node` is a node of the clone, reached through slots its source row's children
        // hold and with its source node's vtable; its id at +0x80 was read just above.
        unsafe {
            std::ptr::write_volatile((node + 0x80) as *mut u64, new_id);
        }
    }
    if vt == super::icon::VT_FWUI_IMAGE_RVA {
        let vis = (read32(node + 0x154).unwrap_or(0) & 0xff) as u8;
        out_images.push((node, vis));
    }
}

fn accept_behavior(item: usize) -> Option<(usize, usize)> {
    let bag = read64(item + 0x78)?;
    if bag < 0x10000 {
        return None;
    }
    let arr = read64(bag).unwrap_or(0);
    let cnt = (read32(bag + 8).unwrap_or(0) & 0xffff) as usize;
    if arr < 0x10000 || cnt == 0 || cnt > 32 {
        return None;
    }
    for i in 0..cnt {
        let Some(comp) = read64(arr + i * 8) else { continue };
        if comp < 0x10000 {
            continue;
        }
        let cvt = read64(comp).and_then(rva_if_image).unwrap_or(0);
        if cvt == VT_COMP_BEHAVIOR_RVA && read32(comp + 0x38) == Some(ACCEPT_COMP_HASH) {
            return Some((i, comp));
        }
    }
    None
}

fn patch_accept_behavior(item: usize, event_hash: u32) -> bool {
    let Some((i, comp)) = accept_behavior(item) else { return false };
    let old = read32(comp + 0x78).unwrap_or(0);
    unsafe { std::ptr::write_volatile((comp + 0x78) as *mut u32, event_hash) };
    super::log(&format!(
        "menu: patched comp[{i}] @{comp:#x} (+0x38={ACCEPT_COMP_HASH:#x}): event hash {old:#x} -> {event_hash:#x}"
    ));
    old != 0
}

pub(super) fn trace_row_accept_behavior(row: usize) {
    let behavior = accept_behavior(row).map(|(_, comp)| comp);
    let event = behavior.and_then(|comp| read32(comp + 0x78));
    tracing::debug!(
        target: "pengvin_menu",
        row = format_args!("{row:#x}"),
        row_vtable = ?read64(row).and_then(rva_if_image),
        component_bag = ?read64(row + 0x78),
        behavior = ?behavior,
        event = ?event,
        "Run benchmark row accept component"
    );
}

/// The title's own setter, which returns at once when the node already is as asked.
pub(super) fn set_node_visible(node: usize, visible: bool) {
    let base = GAME_BASE.load(Ordering::Relaxed);
    if base == 0 || node < 0x10000 {
        return;
    }
    let set_visible: extern "win64" fn(usize, u8) =
        unsafe { std::mem::transmute(base + FN_SET_VISIBLE_RVA) };
    set_visible(node, u8::from(visible));
}

fn clone_sidebar_item(
    base: usize,
    ui_alloc: usize,
    ps: usize,
    settings_item: usize,
    id_xor: u32,
    event_hash: u32,
    label: &str,
) -> Option<(usize, usize, usize, usize)> {
    let deep_clone: extern "win64" fn(usize, usize, *mut usize, usize) -> u8 =
        unsafe { std::mem::transmute(base + FN_DEEP_CLONE_RVA) };
    let mut clone: usize = 0;
    let ok_clone = deep_clone(settings_item, ps, &mut clone as *mut usize, ui_alloc);
    if clone == 0 || clone == settings_item {
        super::log(&format!("menu: DeepClone({label}) failed (ok={ok_clone}, clone={clone:#x})"));
        return None;
    }
    let post_clone_init: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(base + FN_POST_CLONE_INIT_RVA) };
    post_clone_init(clone);

    let mut visited = 0usize;
    let settings_text =
        find_node_dfs(settings_item, VT_FWUI_TEXT_RVA, 0, 8, &mut visited).unwrap_or(0);
    let mut text_node: usize = 0;
    let mut texts = 0usize;
    let mut images: Vec<(usize, u8)> = Vec::new();
    walk_clone(settings_item, clone, 0, &mut |source, node| {
        if read64(node).and_then(rva_if_image) == Some(VT_FWUI_TEXT_RVA) {
            texts += 1;
        }
        if settings_text != 0 && source == settings_text {
            text_node = node;
        }
        customize_clone(node, id_xor, &mut images);
    });
    let patched_accept = patch_accept_behavior(clone, event_hash);
    let (icon_unfoc, icon_foc) = match images.as_slice() {
        [(a, va), (b, vb), ..] if *va == 0 && *vb != 0 => (*b, *a),
        [(a, _), (b, _), ..] => (*a, *b),
        [(a, _)] => (*a, 0),
        _ => (0, 0),
    };
    set_node_visible(clone, true);

    super::log(&format!(
        "menu: cloned '{label}' node={clone:#x} text={text_node:#x} (of {} fwuiText) icons=({icon_unfoc:#x},{icon_foc:#x}) accept={patched_accept} text gate: {}",
        texts,
        text_draw_gate(text_node)
    ));
    Some((clone, text_node, icon_unfoc, icon_foc))
}

fn inject_pengvin_entry(page: usize, open_gen: u64) {
    let base = GAME_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return;
    }
    let mut visited = 0usize;
    let Some(grid) = find_node_dfs(page, VT_FWUI_GRID_RVA, PAUSE_GRID_ID, 10, &mut visited) else {
        super::log(&format!(
            "menu: Pause page {page:#x} attached, but sidebar fwuiGrid not found (visited={visited})"
        ));
        return;
    };

    let nch = read32(grid + 0x16c).unwrap_or(0) as usize;
    let ch_arr = read64(grid + 0x170).unwrap_or(0);
    if nch == 0 || nch > 32 || ch_arr < 0x10000 {
        super::log(&format!("menu: Pause grid {grid:#x} unexpected nch={nch} (skipping)"));
        return;
    }

    let mut settings_found: Option<(usize, usize)> = None;
    for i in 0..nch {
        let Some(item) = read64(ch_arr + i * 8) else { continue };
        let vt = read64(item).and_then(rva_if_image).unwrap_or(0);
        let id = read64(item + 0x80).unwrap_or(0) as u64;
        if vt != VT_FWUI_LIST_ITEM_RVA {
            continue;
        }
        if id == STORE_ITEM_ID {
            let mut visited = 0usize;
            let text = find_node_dfs(item, VT_FWUI_TEXT_RVA, 0, 8, &mut visited).unwrap_or(0);
            STORE_ITEM_NODE.store(item, Ordering::Release);
            STORE_TEXT_NODE.store(text, Ordering::Release);
            publish_host_rows();
        }
        if id == SETTINGS_ITEM_ID {
            settings_found = Some((i, item));
        }
    }
    let Some((settings_idx, settings_item)) = settings_found else {
        super::log(&format!("menu: Settings item not found in Pause grid (nch={nch})"));
        return;
    };

    let ui_alloc = read64(base + GLOBAL_UI_ALLOC_RVA).unwrap_or(0);
    if ui_alloc == 0 {
        super::log("menu: g_uiAlloc is null (skipping)");
        return;
    }

    let Some(get_ps_addr) = read64(base + VT_FWUI_LIST_ITEM_RVA + 0x10) else { return };
    let get_ps: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(get_ps_addr) };
    let ps = get_ps(settings_item);
    if ps == 0 {
        super::log("menu: GetParStructure returned null");
        return;
    }

    // Pre-grow `grid->m_Children` ONCE for both PengVIn + Exit Game without freeing `.ymt`-owned `old_ptr`.
    let old_cap = read32(grid + 0x168).unwrap_or(0) as usize;
    let old_cnt = read32(grid + 0x16c).unwrap_or(0) as usize;
    let old_ptr = read64(grid + 0x170).unwrap_or(0);
    if old_cnt + 2 > old_cap && old_cnt > 0 && old_ptr > 0x10000 {
        let new_cap: u32 = ((old_cnt + 4).max(16)) as u32;
        let new_bytes = (new_cap as usize) * 8;
        unsafe {
            let push_alloc: extern "win64" fn(*mut usize, u32) =
                std::mem::transmute(base + FN_PUSH_TLS_ALLOC_RVA);
            let mem_alloc: extern "win64" fn(usize, usize) -> usize =
                std::mem::transmute(base + FN_MEM_ALLOC_RVA);
            let pop_alloc: extern "win64" fn(usize) =
                std::mem::transmute(base + FN_POP_TLS_ALLOC_RVA);
            let mut guard: [usize; 4] = [0; 4];
            push_alloc(guard.as_mut_ptr(), 0);
            let new_buf = mem_alloc(8, new_bytes);
            pop_alloc(guard[0]);
            if new_buf > 0x10000 {
                std::ptr::copy_nonoverlapping(old_ptr as *const usize, new_buf as *mut usize, old_cnt);
                std::ptr::write_volatile((grid + 0x170) as *mut usize, new_buf);
                std::ptr::write_volatile((grid + 0x168) as *mut u32, new_cap);
                SAVED_GRID_OLD_PTR.store(old_ptr, Ordering::Release);
                SAVED_GRID_OLD_CAP.store(old_cap, Ordering::Release);
                SAVED_GRID_OLD_CNT.store(old_cnt, Ordering::Release);
                SAVED_GRID_NODE.store(grid, Ordering::Release);
                super::log(&format!(
                    "menu: pre-grew grid->m_Children safely (old={old_ptr:#x} cap={old_cap} -> new={new_buf:#x} cap={new_cap}, skipped unsafe free)"
                ));
            }
        }
    }

    let insert_child: extern "win64" fn(usize, usize, i32) -> u8 =
        unsafe { std::mem::transmute(base + FN_INSERT_CHILD_RVA) };

    let mut settings_visited = 0usize;
    let settings_text =
        find_node_dfs(settings_item, VT_FWUI_TEXT_RVA, 0, 8, &mut settings_visited).unwrap_or(0);
    super::log(&format!(
        "menu: open #{} Settings row text={settings_text:#x} gate: {}",
        pause_opens(),
        text_draw_gate(settings_text)
    ));

    let mut injected = false;
    if let Some((clone, text_node, icon_unfoc, icon_foc)) = clone_sidebar_item(
        base, ui_alloc, ps, settings_item, PENGVIN_ID_XOR, PENGVIN_EVENT_HASH, "PengVIn",
    ) {
        injected = true;
        super::icon::set_icon_nodes(icon_unfoc, icon_foc);
        PENGVIN_ITEM_NODE.store(clone, Ordering::Release);
        PENGVIN_TEXT_NODE.store(text_node, Ordering::Release);
        publish_host_rows();
        let ok_ins = insert_child(grid, clone, (settings_idx + 1) as i32);
        let new_nch = read32(grid + 0x16c).unwrap_or(0);
        super::log(&format!(
            "menu: InsertChild(PengVIn, idx={}) -> ok={ok_ins} new_nch={new_nch} text gate: {}",
            settings_idx + 1,
            text_draw_gate(text_node)
        ));
    }

    if let Some((clone, text_node, icon_unfoc, icon_foc)) = clone_sidebar_item(
        base, ui_alloc, ps, settings_item, EXIT_ID_XOR, EXIT_EVENT_HASH, "Exit Game",
    ) {
        injected = true;
        super::icon::set_exit_icon_nodes(icon_unfoc, icon_foc);
        EXIT_ITEM_NODE.store(clone, Ordering::Release);
        EXIT_TEXT_NODE.store(text_node, Ordering::Release);
        publish_host_rows();
        let ok_ins = insert_child(grid, clone, -1);
        let new_nch = read32(grid + 0x16c).unwrap_or(0);
        super::log(&format!(
            "menu: InsertChild(Exit Game, idx=-1 [bottom]) -> ok={ok_ins} new_nch={new_nch} text gate: {}",
            text_draw_gate(text_node)
        ));
    }
    if injected {
        register_active_pause_grid(grid, page, open_gen);
    }
}

/// Per-page-id attach counts, so each page's boot order can be read from the event stream.
#[derive(Default)]
struct PageAttaches(std::collections::HashMap<u64, u64>);

impl PageAttaches {
    fn count(&mut self, id: u64) -> u64 {
        let n = self.0.entry(id).or_insert(0);
        *n += 1;
        *n
    }
}

fn report_page_attach(page: usize, id: u64) {
    static ATTACHES: std::sync::Mutex<Option<PageAttaches>> = std::sync::Mutex::new(None);
    let mut attaches = ATTACHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let n = attaches.get_or_insert_with(PageAttaches::default).count(id);
    tracing::info!(
        target: "pengvin_menu",
        id = format_args!("{id:#018x}"),
        page = format_args!("{page:#x}"),
        n,
        "page attached to the tree"
    );
}

/// Turns the boot screen's Account Picker hotkey into SAVES, which opens the saves picker.
#[cfg(feature = "launcher")]
fn retarget_account_picker(page: usize) {
    let Some(bag) = read64(page + 0x78).filter(|&b| b >= 0x10000) else { return };
    let ptr = read64(bag).unwrap_or(0);
    let cnt = (read32(bag + 8).unwrap_or(0) & 0xffff) as usize;
    if ptr < 0x10000 || cnt > 32 {
        return;
    }
    for i in 0..cnt {
        let Some(comp) = read64(ptr + i * 8).filter(|&c| c >= 0x10000) else { continue };
        if read64(comp).and_then(rva_if_image) != Some(VT_HOTKEY_COMP_RVA) || read32(comp + 0x38) != Some(ACCOUNT_PICKER_COMP_HASH) {
            continue;
        }
        super::log(&format!(
            "menu: boot screen Account Picker hotkey {comp:#x} event={:#x} label={:#x} input={:#x} -> SAVES",
            read32(comp + 0x78).unwrap_or(0),
            read32(comp + 0x88).unwrap_or(0),
            read32(comp + 0x98).unwrap_or(0)
        ));
        unsafe {
            std::ptr::write_volatile((comp + 0x78) as *mut u32, SAVES_EVENT_HASH);
            std::ptr::write_volatile((comp + 0x88) as *mut u32, super::save_names::H_TAB);
        }
        return;
    }
}

/// Clones the landing page's native hotkey behavior and appends a hold-B `Exit Game` entry at the end of
/// the page's component bag, so it registers last in the prompt bar (always furthest right).
fn inject_landing_exit_prompt(page: usize) {
    let base = GAME_BASE.load(Ordering::Relaxed);
    if base == 0 || page < 0x10000 {
        return;
    }
    let Some(bag) = read64(page + 0x78).filter(|&b| b >= 0x10000) else {
        super::log(&format!("menu: landing page {page:#x} has no component bag"));
        return;
    };
    if LANDING_EXIT_BAG.load(Ordering::Acquire) == bag {
        return;
    }
    let old_ptr = read64(bag).unwrap_or(0);
    let old_cnt_cap = read32(bag + 8).unwrap_or(0);
    let old_cnt = (old_cnt_cap & 0xffff) as usize;
    if old_ptr < 0x10000 || old_cnt == 0 || old_cnt > 32 {
        super::log(&format!("menu: landing component bag {bag:#x} unexpected cnt={old_cnt}"));
        return;
    }

    let mut template: Option<usize> = None;
    for i in 0..old_cnt {
        let Some(comp) = read64(old_ptr + i * 8).filter(|&c| c >= 0x10000) else { continue };
        let vt = read64(comp).and_then(rva_if_image).unwrap_or(0);
        if vt != VT_HOTKEY_COMP_RVA {
            continue;
        }
        let hash = read32(comp + 0x38).unwrap_or(0);
        if hash == LANDING_EXIT_COMP_HASH {
            return;
        }
        if hash == ACCOUNT_PICKER_COMP_HASH {
            template = Some(comp);
            break;
        }
        if template.is_none() && read32(comp + 0x88).unwrap_or(0) != 0 {
            template = Some(comp);
        }
    }
    let Some(template) = template else {
        super::log(&format!("menu: landing page {page:#x} has no hotkey template in bag {bag:#x}"));
        return;
    };

    let ui_alloc = read64(base + GLOBAL_UI_ALLOC_RVA).unwrap_or(0);
    let Some(get_ps_addr) = read64(base + VT_HOTKEY_COMP_RVA + 0x10) else { return };
    if ui_alloc == 0 || get_ps_addr < 0x10000 {
        return;
    }
    let get_ps: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(get_ps_addr) };
    let ps = get_ps(template);
    if ps == 0 {
        super::log("menu: landing hotkey GetParStructure returned null");
        return;
    }

    let deep_clone: extern "win64" fn(usize, usize, *mut usize, usize) -> u8 =
        unsafe { std::mem::transmute(base + FN_DEEP_CLONE_RVA) };
    let mut clone: usize = 0;
    let ok = deep_clone(template, ps, &mut clone as *mut usize, ui_alloc);
    if clone == 0 || clone == template {
        super::log(&format!("menu: DeepClone(landing Exit Game) failed (ok={ok}, clone={clone:#x})"));
        return;
    }

    // Configure the cloned hotkey for `IB_EXIT` (hold B / Circle / Cancel), label `H_EXIT_TITLE` ("EXIT GAME"),
    // and flow event `EXIT_EVENT_HASH` (opens the Pause menu's Exit Game confirmation modal).
    unsafe {
        std::ptr::write_volatile((clone + 0x30) as *mut usize, bag);
        std::ptr::write_volatile((clone + 0x38) as *mut u32, LANDING_EXIT_COMP_HASH);
        std::ptr::write_volatile((clone + 0x3c) as *mut u8, 1);
        std::ptr::write_volatile((clone + 0x40) as *mut usize, 0);
        std::ptr::write_volatile((clone + 0x48) as *mut usize, 0);
        std::ptr::write_volatile((clone + 0x68) as *mut usize, 0);
        std::ptr::write_volatile((clone + 0x70) as *mut usize, 0);
        std::ptr::write_volatile((clone + 0x78) as *mut u32, EXIT_EVENT_HASH);
        std::ptr::write_volatile((clone + 0x80) as *mut usize, 0);
        std::ptr::write_volatile((clone + 0x88) as *mut u32, H_EXIT_TITLE);
        std::ptr::write_volatile((clone + 0x8c) as *mut u8, 1);
        std::ptr::write_volatile((clone + 0x8d) as *mut u8, 0);
        std::ptr::write_volatile((clone + 0x90) as *mut u32, u32::MAX);
        std::ptr::write_volatile((clone + 0x94) as *mut u8, 0);
        std::ptr::write_volatile((clone + 0x98) as *mut u32, LANDING_EXIT_INPUT_HASH);
        std::ptr::write_volatile((clone + 0xa0) as *mut u32, 0);
    }

    let new_cnt = old_cnt + 1;
    let new_cap = (new_cnt + 2).max(8);
    let new_buf = unsafe {
        let push_alloc: extern "win64" fn(*mut usize, u32) =
            std::mem::transmute(base + FN_PUSH_TLS_ALLOC_RVA);
        let mem_alloc: extern "win64" fn(usize, usize) -> usize =
            std::mem::transmute(base + FN_MEM_ALLOC_RVA);
        let pop_alloc: extern "win64" fn(usize) =
            std::mem::transmute(base + FN_POP_TLS_ALLOC_RVA);
        let mut guard: [usize; 4] = [0; 4];
        push_alloc(guard.as_mut_ptr(), 0);
        let buf = mem_alloc(8, new_cap * 8);
        pop_alloc(guard[0]);
        buf
    };
    if new_buf < 0x10000 {
        super::log("menu: landing component bag alloc failed");
        return;
    }

    unsafe {
        std::ptr::copy_nonoverlapping(old_ptr as *const usize, new_buf as *mut usize, old_cnt);
        std::ptr::write_volatile((new_buf + old_cnt * 8) as *mut usize, clone);
        std::ptr::write_volatile(bag as *mut usize, new_buf);
        let packed = ((new_cap as u32) << 16) | (new_cnt as u32);
        std::ptr::write_volatile((bag + 8) as *mut u32, packed);
    }
    LANDING_EXIT_BAG.store(bag, Ordering::Release);
    LANDING_EXIT_OLD_PTR.store(old_ptr, Ordering::Release);
    LANDING_EXIT_OLD_CNT_CAP.store(old_cnt_cap, Ordering::Release);
    super::log(&format!(
        "menu: injected landing Exit Game hold-B hotkey clone={clone:#x} at bag[{old_cnt}] (bag={bag:#x}, cnt {old_cnt}->{new_cnt})"
    ));
}

fn restore_landing_component_bag(page: usize) {
    let bag = LANDING_EXIT_BAG.load(Ordering::Acquire);
    if bag == 0 || read64(page + 0x78) != Some(bag) {
        return;
    }
    let old_ptr = LANDING_EXIT_OLD_PTR.swap(0, Ordering::AcqRel);
    let old_cnt_cap = LANDING_EXIT_OLD_CNT_CAP.swap(0, Ordering::AcqRel);
    LANDING_EXIT_BAG.store(0, Ordering::Release);
    if old_ptr >= 0x10000 && (old_cnt_cap & 0xffff) > 0 {
        unsafe {
            std::ptr::write_volatile(bag as *mut usize, old_ptr);
            std::ptr::write_volatile((bag + 8) as *mut u32, old_cnt_cap);
        }
        super::log(&format!(
            "menu: restored stock landing component bag={bag:#x} (ptr={old_ptr:#x} cnt={})",
            old_cnt_cap & 0xffff
        ));
    }
}

/// Pages may overlap as the title moves between them. A late detach of an old
/// instance must not uncap its replacement. PengVIn uses the title's Settings page.
#[derive(Default)]
struct PacedPages {
    pause: usize,
    map: usize,
    settings: usize,
}

impl PacedPages {
    fn open(&self) -> bool {
        self.pause != 0 || self.map != 0 || self.settings != 0
    }

    fn transition(&mut self, page: usize, attached: Option<u64>) -> Option<bool> {
        let before = self.open();
        match attached {
            Some(PAUSE_PAGE_ID) => self.pause = page,
            Some(MAP_PAGE_ID) => self.map = page,
            Some(SETTINGS_PAGE_ID) => self.settings = page,
            Some(_) => return None,
            None => {
                for slot in [&mut self.pause, &mut self.map, &mut self.settings] {
                    if *slot == page {
                        *slot = 0;
                    }
                }
            }
        }
        let open = self.open();
        (before != open).then_some(open)
    }
}

fn pace_page(page: usize, attached: Option<u64>) {
    static PAGES: std::sync::Mutex<PacedPages> = std::sync::Mutex::new(PacedPages { pause: 0, map: 0, settings: 0 });
    if !PAGE_DETACH_HOOKED.load(Ordering::Acquire) {
        return;
    }
    let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(open) = pages.transition(page, attached) {
        pengvin_gpu::pacing::policy().set_menu_open(open);
    }
}

unsafe extern "win64" fn hk_page_on_attach(page: usize) {
    let orig_addr = ORIG_PAGE_ON_ATTACH.load(Ordering::Acquire);
    let orig: extern "win64" fn(usize) = unsafe { std::mem::transmute(orig_addr) };
    orig(page);

    let id = read64(page + 0x80).unwrap_or(0) as u64;
    pace_page(page, Some(id));
    pengvin_runtime::phone::page(page, id);
    if id == LANDING_PAGE_ID && PAGE_DETACH_HOOKED.load(Ordering::Acquire) {
        let settings = crate::settings::get();
        let skip = settings.title.skip_press_play
            && settings.dev.script.benchmark_flight.is_none()
            && settings.dev.keys.menu.is_none()
            && settings.dev.keys.always.is_none();
        if super::enabled() || skip {
            pengvin_hle::landing_attached(page, super::enabled(), skip);
        }
    }
    if !super::enabled() {
        return;
    }
    report_page_attach(page, id);
    if id == SETTINGS_PAGE_ID {
        rico::prompts::set_control_scheme_page(true);
    }
    if id == LANDING_PAGE_ID {
        #[cfg(feature = "launcher")]
        retarget_account_picker(page);
        inject_landing_exit_prompt(page);
    }
    if id == PAUSE_PAGE_ID {
        let open_gen = on_pause_page_attach(page);
        PENGVIN_OVERRIDES.store(0, Ordering::Relaxed);
        EXIT_OVERRIDES.store(0, Ordering::Relaxed);
        if let Ok(mut seen) = SETTINGS_TEXT_NODES_SEEN.lock() {
            seen.clear();
        }
        forget_store_row();
        let _ = super::gpu_caps::get();
        super::config::reconcile_with_gpu_caps();
        super::theme::on_pause_attached();
        super::log(&format!("menu: Pause fwuiPage OnAttachToTree page={page:#x} id={id:#x}"));
        inject_pengvin_entry(page, open_gen);
    }
}

fn on_pause_page_attach(page: usize) -> u64 {
    let open_gen = PAUSE_OPENS.fetch_add(1, Ordering::AcqRel) + 1;
    let mut state = ACTIVE_PAUSE.lock().unwrap_or_else(|e| e.into_inner());
    state.current_page = page;
    state.current_gen = open_gen;
    PAUSE_PAGE_NODE.store(page, Ordering::Release);
    pengvin_runtime::mods::pause_rows::page_attached();
    open_gen
}

fn register_active_pause_grid(grid: usize, page: usize, open_gen: u64) {
    let mut state = ACTIVE_PAUSE.lock().unwrap_or_else(|e| e.into_inner());
    state.active_grid = grid;
    state.active_grid_page = page;
    state.active_grid_gen = open_gen;
}

fn on_pause_page_detach(page: usize) {
    if page == 0 {
        return;
    }
    let mut state = ACTIVE_PAUSE.lock().unwrap_or_else(|e| e.into_inner());
    if state.current_page == page {
        state.current_page = 0;
        state.current_gen = 0;
        PAUSE_PAGE_NODE.store(0, Ordering::Release);
        pengvin_runtime::mods::pause_rows::page_detached();
    }
}

fn clear_active_pause_grid(grid: usize) -> bool {
    if grid == 0 {
        return false;
    }
    {
        let mut state = ACTIVE_PAUSE.lock().unwrap_or_else(|e| e.into_inner());
        if state.active_grid != grid {
            return false;
        }
        let matches_current = state.current_page != 0
            && state.current_page == state.active_grid_page
            && state.current_gen == state.active_grid_gen;
        state.active_grid = 0;
        state.active_grid_page = 0;
        state.active_grid_gen = 0;
        if matches_current {
            pace_page(state.current_page, None);
            state.current_page = 0;
            state.current_gen = 0;
            PAUSE_PAGE_NODE.store(0, Ordering::Release);
            pengvin_runtime::mods::pause_rows::page_detached();
        }
    }
    super::log(&format!(
        "menu: open #{} closed: ApplyText overrides PengVIn={} Exit Game={}",
        pause_opens(),
        PENGVIN_OVERRIDES.load(Ordering::Relaxed),
        EXIT_OVERRIDES.load(Ordering::Relaxed)
    ));
    LOGGED_EXIT_LAYOUT.store(false, Ordering::Relaxed);
    PENGVIN_ITEM_NODE.store(0, Ordering::Release);
    PENGVIN_TEXT_NODE.store(0, Ordering::Release);
    EXIT_ITEM_NODE.store(0, Ordering::Release);
    EXIT_TEXT_NODE.store(0, Ordering::Release);
    super::icon::set_icon_nodes(0, 0);
    super::icon::set_exit_icon_nodes(0, 0);
    // Also tells mods PengVIn's rows are gone.
    forget_store_row();
    true
}

unsafe extern "win64" fn hk_page_on_detach(page: usize) {
    pace_page(page, None);
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_PAGE_ON_DETACH.load(Ordering::Acquire)) };
    let id = read64(page + 0x80).unwrap_or(0) as u64;
    if id == LANDING_PAGE_ID {
        pengvin_hle::landing_detached(page);
    }
    if !super::enabled() {
        orig(page);
        return;
    }
    if id == SETTINGS_PAGE_ID {
        rico::prompts::set_control_scheme_page(false);
    }
    let is_landing = id == LANDING_PAGE_ID;
    if is_landing {
        pengvin_gpu::splash::set_modal_open(false);
        tracing::info!(target: "pengvin_menu", page = format_args!("{page:#x}"), "landing page detached from the tree");
    }
    if id == PAUSE_PAGE_ID {
        on_pause_page_detach(page);
        forget_store_row();
    }
    orig(page);
    if is_landing {
        restore_landing_component_bag(page);
    }
}

unsafe extern "win64" fn hk_grid_dtor(grid: usize, flags: u32) -> usize {
    if grid != 0 {
        if grid == SAVED_GRID_NODE.load(Ordering::Acquire) {
            let saved_grid = SAVED_GRID_NODE.swap(0, Ordering::AcqRel);
            let old_ptr = SAVED_GRID_OLD_PTR.swap(0, Ordering::AcqRel);
            let old_cap = SAVED_GRID_OLD_CAP.swap(0, Ordering::AcqRel);
            let old_cnt = SAVED_GRID_OLD_CNT.swap(0, Ordering::AcqRel);
            if saved_grid == grid && old_ptr > 0x10000 && old_cnt > 0 {
                unsafe {
                    std::ptr::write_volatile((grid + 0x170) as *mut usize, old_ptr);
                    std::ptr::write_volatile((grid + 0x16c) as *mut u32, old_cnt as u32);
                    std::ptr::write_volatile((grid + 0x168) as *mut u32, old_cap as u32);
                }
                super::log(&format!(
                    "menu: fwuiGrid::dtor -> restored stock grid->m_Children (grid={grid:#x} ptr={old_ptr:#x} cnt={old_cnt}/{old_cap}) before teardown"
                ));
            }
        }
        clear_active_pause_grid(grid);
    }
    let orig_addr = ORIG_GRID_DTOR.load(Ordering::Acquire);
    let orig: extern "win64" fn(usize, u32) -> usize = unsafe { std::mem::transmute(orig_addr) };
    orig(grid, flags)
}

static LOGGED_EXIT_LAYOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Reads the label from a UI prompt descriptor's SSO string slot (`desc + 0x38`, flag byte at `+0x47`).
fn prompt_desc_label_matches(slot: &[u8; 16], expected: &[u8]) -> bool {
    let bytes = if (slot[15] as i8) < 0 {
        let end = slot.iter().position(|&b| b == 0).unwrap_or(15);
        &slot[..end]
    } else {
        let ptr = usize::from_le_bytes(slot[0..8].try_into().unwrap_or([0; 8]));
        if ptr < 0x10000 {
            return false;
        }
        // SAFETY: non-SSO `atString` heap pointer validated against null/low page; read up to expected.len() + 1 bytes.
        let mut buf = [0u8; 32];
        let want = (expected.len() + 1).min(buf.len());
        for (i, dst) in buf[..want].iter_mut().enumerate() {
            let b = unsafe { std::ptr::read_volatile((ptr + i) as *const u8) };
            *dst = b;
            if b == 0 {
                return &buf[..i] == expected;
            }
        }
        return false;
    };
    bytes == expected
}

/// The settings page's prompt bar, learnt from its Restore All prompt, and the Restore All descriptor's head as a template.
static SETTINGS_PROMPT_MGR: AtomicUsize = AtomicUsize::new(0);
static SETTINGS_PROMPT_TEMPLATE: std::sync::Mutex<Option<[u8; PROMPT_DESC_LEN]>> = std::sync::Mutex::new(None);
/// Which of the Saves tab's prompts are on the bar (or asked to be): one of the `PROMPTS_*`.
static SAVE_PROMPTS_SHOWN: AtomicU32 = AtomicU32::new(PROMPTS_NONE);
pub(crate) const PROMPTS_NONE: u32 = 0;
/// A save row: Load, Rename and Delete.
pub(crate) const PROMPTS_SAVE_ROW: u32 = 1;
/// The Save Game row: Save.
pub(crate) const PROMPTS_SAVE_GAME: u32 = 2;
/// The Start Playthrough row: Start.
pub(crate) const PROMPTS_START: u32 = 3;

const PROMPT_DESC_LEN: usize = 0x90;
/// Input bindings the title's own prompts use: Select (A, Enter) and Restore Default (X). Delete takes Restore All's
/// (Y), read from the template.
const IB_SELECT: u16 = 0x241;
#[cfg(feature = "launcher")]
const IB_RESTORE_DEFAULT: u16 = 0x49;
const IB_TEMPLATE: u16 = 0;
/// (key, label, binding, order): the bar keys prompts by the descriptor's first word; a higher order sits further left.
const SAVE_PROMPTS: &[(u64, &[u8], u16, u32, u32)] = &[
    (0x5064_0000_4c4f_4144, b"Load", IB_SELECT, 0x4610, PROMPTS_SAVE_ROW),
    #[cfg(feature = "launcher")]
    (0x5064_0000_524e_414d, b"Rename", IB_RESTORE_DEFAULT, 0x4600, PROMPTS_SAVE_ROW),
    (0x5064_0000_4445_4c45, b"Delete", IB_TEMPLATE, 0x45f0, PROMPTS_SAVE_ROW),
    (0x5064_0000_5341_5645, b"Save", IB_SELECT, 0x4610, PROMPTS_SAVE_GAME),
    (0x5064_0000_5354_5254, b"Start", IB_SELECT, 0x4610, PROMPTS_START),
];

/// Puts `label` in the descriptor's label slot as an inline string: up to 15 bytes, the last byte 0x80 | length.
fn set_prompt_label(bytes: &mut [u8; PROMPT_DESC_LEN], label: &[u8]) {
    let mut text = [0u8; 16];
    text[..label.len()].copy_from_slice(label);
    text[15] = 0x80 | label.len() as u8;
    bytes[0x38..0x48].copy_from_slice(&text);
}

/// Hands a descriptor to the bar. The title reads one byte past the head (`+0x90`, which sends a prompt to another
/// slot when set), so it goes in zeroed.
fn submit_prompt(submit: extern "win64" fn(usize, u8, usize, u8), mgr: usize, bytes: &[u8; PROMPT_DESC_LEN], show: bool) {
    let mut words = [0u64; PROMPT_DESC_LEN / 8 + 1];
    for (w, c) in words.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *w = u64::from_le_bytes(*c);
    }
    submit(mgr, u8::from(show), words.as_mut_ptr() as usize, 1);
}

fn save_prompt_desc(template: &[u8; PROMPT_DESC_LEN], key: u64, label: &[u8], binding: u16, order: u32) -> [u8; PROMPT_DESC_LEN] {
    let mut bytes = *template;
    bytes[0..8].copy_from_slice(&key.to_le_bytes());
    let label = if pengvin_core::hud::menu_zh_cn() {
        match label {
            b"Load" => "读取".as_bytes(),
            b"Rename" => "重命名".as_bytes(),
            b"Delete" => "删除".as_bytes(),
            b"Save" => "保存".as_bytes(),
            b"Start" => "开始".as_bytes(),
            _ => label,
        }
    } else {
        label
    };
    set_prompt_label(&mut bytes, label);
    if binding != IB_TEMPLATE {
        bytes[0x6c..0x6e].copy_from_slice(&binding.to_le_bytes());
    }
    // A press, as Select is, not Restore All's hold: no hold flag, and no ring (a fill of -1).
    bytes[0x0c] = 0;
    bytes[0x10..0x14].copy_from_slice(&(-1.0f32).to_le_bytes());
    bytes[0x6e] = 2;
    bytes[0x6f] = 0;
    bytes[0x84..0x88].copy_from_slice(&1u32.to_le_bytes());
    bytes[0x88..0x8c].copy_from_slice(&order.to_le_bytes());
    bytes
}

/// Shows the Saves tab's prompts for the focused row (`PROMPTS_*`): Load (A), Rename (X) and Delete (Y) on a save,
/// Save (A) on Save Game,
/// Start (A) on Start Playthrough, none elsewhere. `force` puts them back after the bar was rebuilt.
pub(crate) fn show_save_prompts(kind: u32, force: bool) {
    let was = SAVE_PROMPTS_SHOWN.swap(kind, Ordering::AcqRel);
    if was == kind && !force {
        return;
    }
    let mgr = SETTINGS_PROMPT_MGR.load(Ordering::Acquire);
    let Some(template) = *SETTINGS_PROMPT_TEMPLATE.lock().unwrap_or_else(|e| e.into_inner()) else { return };
    let orig = ORIG_UI_PROMPT_SUBMIT.load(Ordering::Acquire);
    if mgr < 0x10000 || orig == 0 {
        return;
    }
    let submit: extern "win64" fn(usize, u8, usize, u8) = unsafe { std::mem::transmute(orig) };
    for &(key, label, binding, order, set) in SAVE_PROMPTS {
        // Hide what the last row showed, then show this row's.
        let show = set == kind;
        if !show && set != was {
            continue;
        }
        submit_prompt(submit, mgr, &save_prompt_desc(&template, key, label, binding, order), show);
        if !show {
            forget_prompt(mgr, key);
        }
    }
}

/// The page's own prompt list, which the bar is rebuilt from: a count and entries of `PROMPT_ENTRY` bytes, each keyed
/// by its descriptor's first word.
const PROMPT_LIST_COUNT: usize = 0x48 + 0x1c;
const PROMPT_LIST_DATA: usize = 0x48 + 0x20;
const PROMPT_ENTRY: usize = 0x2f8;
const PROMPT_ENTRY_KEY: usize = 0x2e0;

/// The first entry of the page's list that `pick` (given the entry's bytes) chooses, with the list's entries and
/// count. The list is read in one go.
fn find_prompt(mgr: usize, pick: impl Fn(&[u8]) -> bool) -> Option<(usize, u32, u32)> {
    let (count, data) = (read32(mgr + PROMPT_LIST_COUNT)?, read64(mgr + PROMPT_LIST_DATA)?);
    if count == 0 || count > 64 || data < 0x10000 {
        return None;
    }
    let list = super::sys::peek(data, count as usize * PROMPT_ENTRY)?;
    let at = list.as_chunks::<PROMPT_ENTRY>().0.iter().position(|entry| pick(entry))?;
    Some((data, count, at as u32))
}

/// Takes the entry at `at` out of the page's list. The last entry moves into its place, as the list keeps no order
/// of its own (the bar sorts by order).
fn drop_prompt(mgr: usize, (data, count, at): (usize, u32, u32)) {
    let entry = |i: u32| data + i as usize * PROMPT_ENTRY;
    let last = count - 1;
    // SAFETY: both entries are inside the page's list of `count`; an entry holds its label inline, so nothing is lost.
    unsafe {
        if at != last {
            std::ptr::copy_nonoverlapping(entry(last) as *const u8, entry(at) as *mut u8, PROMPT_ENTRY);
        }
        std::ptr::write_volatile((mgr + PROMPT_LIST_COUNT) as *mut u32, last);
    }
}

/// Takes one of our prompts out of the page's list, so the bar's next rebuild leaves it off. Hiding only takes it
/// off the bar.
fn forget_prompt(mgr: usize, key: u64) {
    if let Some(found) = find_prompt(mgr, |entry| entry[PROMPT_ENTRY_KEY..PROMPT_ENTRY_KEY + 8] == key.to_le_bytes()) {
        drop_prompt(mgr, found);
    }
}

/// The title's Restore All has no key (a zero first word), so it is found by the label an entry starts with.
const RESTORE_ALL: &[u8] = b"Restore All";
const RESTORE_ZH: &[u8] = "全部还原".as_bytes();
/// Restore All was taken off the Saves tab, so the next tab gets it back.
static RESTORE_ALL_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn find_restore_all(mgr: usize) -> Option<(usize, u32, u32)> {
    find_prompt(mgr, |entry| {
        [RESTORE_ALL, RESTORE_ZH]
            .iter()
            .any(|s| entry.starts_with(s) && entry.get(s.len()) == Some(&0))
    })
}

/// Nothing on the Saves tab has a default to restore, so it shows no Restore All. The tab after it gets the
/// title's back.
pub(crate) fn fit_restore_all(saves_tab: bool) {
    let mgr = SETTINGS_PROMPT_MGR.load(Ordering::Acquire);
    if mgr < 0x10000 {
        return;
    }
    if saves_tab {
        while let Some(found) = find_restore_all(mgr) {
            drop_prompt(mgr, found);
            RESTORE_ALL_OFF.store(true, Ordering::Release);
        }
        return;
    }
    if !RESTORE_ALL_OFF.swap(false, Ordering::AcqRel) || find_restore_all(mgr).is_some() {
        return;
    }
    let Some(mut template) = *SETTINGS_PROMPT_TEMPLATE.lock().unwrap_or_else(|e| e.into_inner()) else { return };
    let orig = ORIG_UI_PROMPT_SUBMIT.load(Ordering::Acquire);
    if orig == 0 {
        return;
    }
    let submit: extern "win64" fn(usize, u8, usize, u8) = unsafe { std::mem::transmute(orig) };
    let original = if template[0x38..].starts_with(RESTORE_ZH) { RESTORE_ZH } else { RESTORE_ALL };
    set_prompt_label(&mut template, original);
    submit_prompt(submit, mgr, &template, true);
}

/// The PengVIn page closed, and its prompt bar with it.
pub(crate) fn forget_restore_all() {
    RESTORE_ALL_OFF.store(false, Ordering::Release);
}

/// The title's start of a story load: `(slot, _, boot)`, `boot` set for the load it starts on its own at launch.
const FN_START_LOAD_RVA: usize = 0x289d6d0;
static ORIG_START_LOAD: AtomicUsize = AtomicUsize::new(0);

/// The launch loads twice: first its own pick of the newest save (`boot` set), then the save `newest save` names.
/// Both take the save picked on the boot screen, when one was.
unsafe extern "win64" fn hk_start_load(slot: u32, arg: u32, boot: u32) -> u32 {
    let orig: extern "win64" fn(u32, u32, u32) -> u32 = unsafe { std::mem::transmute(ORIG_START_LOAD.load(Ordering::Acquire)) };
    let picked = if boot & 0xff != 0 { super::save_names::boot_slot() } else { None };
    if let Some(picked) = picked {
        super::log(&format!("[PengVIn] Launch load of slot {slot} takes the boot screen's pick, slot {picked}"));
    }
    orig(picked.unwrap_or(slot), arg, boot)
}

/// The title's newest story save, as the launch's second load and the Load menu ask for it.
const FN_NEWEST_SAVE_RVA: usize = 0x289ce30;
static ORIG_NEWEST_SAVE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn hk_newest_save() -> i32 {
    let orig: extern "win64" fn() -> i32 = unsafe { std::mem::transmute(ORIG_NEWEST_SAVE.load(Ordering::Acquire)) };
    let newest = orig();
    match super::save_names::take_boot_slot() {
        Some(picked) => {
            super::log(&format!("[PengVIn] Launch's newest save {newest} is the boot screen's pick, slot {picked}"));
            picked as i32
        }
        None => newest,
    }
}

/// UI prompt bar sorts slots ascending by signed `i32` priority (`slot + 0x2e8`, copied from `desc + 0x88`),
/// with slot 0 rendered furthest right. Pinning the landing screen's `EXIT GAME` prompt to `i32::MIN` keeps it
/// furthest right regardless of what other prompts appear.
unsafe extern "win64" fn hk_ui_prompt_submit(mgr: usize, is_new: u8, desc: usize, arg4: u8) {
    let restore_all = desc >= 0x10000
        // SAFETY: `desc` is a valid prompt descriptor struct passed by `0x14226128c`.
        && {
            let slot = unsafe { std::ptr::read_volatile((desc + 0x38) as *const [u8; 16]) };
            prompt_desc_label_matches(&slot, RESTORE_ALL)
                || prompt_desc_label_matches(&slot, RESTORE_ZH)
        };
    if restore_all && is_new != 0 {
        SETTINGS_PROMPT_MGR.store(mgr, Ordering::Release);
        if let Some(head) = super::sys::peek(desc, PROMPT_DESC_LEN).and_then(|b| <[u8; PROMPT_DESC_LEN]>::try_from(b).ok()) {
            *SETTINGS_PROMPT_TEMPLATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(head);
        }
        if super::page::on_saves_tab() {
            // The bar was rebuilt: it goes back without Restore All, and with the Saves tab's own prompts.
            fit_restore_all(true);
            RESTORE_ALL_OFF.store(true, Ordering::Release);
            let shown = SAVE_PROMPTS_SHOWN.load(Ordering::Acquire);
            if shown != PROMPTS_NONE {
                show_save_prompts(shown, true);
            }
            return;
        }
    }
    if LANDING_EXIT_BAG.load(Ordering::Acquire) != 0 && desc >= 0x10000 {
        // SAFETY: `desc` is a valid prompt descriptor struct passed by `0x14226128c`.
        let slot = unsafe { std::ptr::read_volatile((desc + 0x38) as *const [u8; 16]) };
        let exit_label = if pengvin_core::hud::menu_zh_cn() {
            "退出游戏".as_bytes()
        } else {
            b"EXIT GAME"
        };
        if prompt_desc_label_matches(&slot, exit_label) {
            unsafe { std::ptr::write_volatile((desc + 0x88) as *mut i32, i32::MIN) };
        }
    }
    let orig: extern "win64" fn(usize, u8, usize, u8) =
        unsafe { std::mem::transmute(ORIG_UI_PROMPT_SUBMIT.load(Ordering::Acquire)) };
    orig(mgr, is_new, desc, arg4);
    let shown = SAVE_PROMPTS_SHOWN.load(Ordering::Acquire);
    if restore_all && is_new != 0 && shown != PROMPTS_NONE {
        show_save_prompts(shown, true);
    }
}

unsafe extern "win64" fn hk_get_layout_pos(node: usize, out_pos: *mut [f32; 2]) {
    let orig: extern "win64" fn(usize, *mut [f32; 2]) =
        unsafe { std::mem::transmute(ORIG_GET_LAYOUT_POS.load(Ordering::Acquire)) };
    orig(node, out_pos);
    if node != 0 && !out_pos.is_null() && node == EXIT_ITEM_NODE.load(Ordering::Acquire) {
        let page = PAUSE_PAGE_NODE.load(Ordering::Acquire);
        let item_h = f32::from_bits(read32(node + 0x11c).unwrap_or(0));
        let cur_y = unsafe { (*out_pos)[1] };
        let mut parent_abs_y = 0.0f32;
        let mut cur = read64(node + 0x70).unwrap_or(0);
        for _ in 0..8 {
            if cur < 0x10000 || cur == page {
                break;
            }
            let mut ppos = [0.0f32; 2];
            orig(cur, &mut ppos);
            parent_abs_y += ppos[1];
            cur = read64(cur + 0x70).unwrap_or(0);
        }
        // `GetLayoutPos` is Y-up in `fwuiGrid` (`y=0` is the bottom, `cur_y` decreases); `-0.45 * item_h` puts "Exit Game"
        // at the bottom and `.min(cur_y)` keeps it below the other items.
        let eff_item_h = if item_h > 10.0 { item_h } else { 128.0 };
        let target_y = (-eff_item_h * 0.45).min(cur_y);
        if !LOGGED_EXIT_LAYOUT.swap(true, Ordering::Relaxed) {
            super::log(&format!(
                "menu: exit_layout parent_abs_y={parent_abs_y:.1} item_h={eff_item_h:.1} cur_y={cur_y:.1} -> target_y={target_y:.1}"
            ));
        }
        unsafe {
            (*out_pos)[1] = target_y;
        }
    }
}

/// The title's own alert with `title` and `body` over CONFIRM / CANCEL; 0 when its alert manager is not up yet.
fn push_confirm_alert(title: u32, body: u32) -> u64 {
    push_alert(title, body, H_EXIT_CONFIRM, H_EXIT_CANCEL)
}

/// The title's own alert with `title` and `body` over the `yes` / `no` buttons; 0 when its alert manager is not up yet.
fn push_alert(title: u32, body: u32, yes: u32, no: u32) -> u64 {
    let base = GAME_BASE.load(Ordering::Relaxed);
    let mgr = if base == 0 { 0 } else { read64(base + GLOBAL_ALERT_MGR_RVA).unwrap_or(0) };
    if mgr < 0x10000 {
        return 0;
    }
    let buttons = AlertButtons {
        btn0_hash: yes,
        btn1_hash: no,
        btn2_hash: 0,
        btn3_hash: 0,
        btn4_hash: 0,
        hold_mask: 0,
        _pad: [0; 3],
    };
    let push_auto: extern "win64" fn(usize, u32, u32, *const AlertButtons, u32) -> u64 =
        unsafe { std::mem::transmute(base + FN_ALERT_PUSH_AUTO_RVA) };
    // Verified stock Pause/Settings dark alert backdrop (`0x9e2894f1` at +0x44cef5c) and boot/landing-safe
    // alert backdrop (`0x87e45fb3` at +0x85e992 / +0x2358ff0), which uses a boot-resident asset before world
    // streaming is up so the modal renders immediately on the landing screen.
    const ALERT_STYLE_DARK: u32 = 0x9e28_94f1;
    const ALERT_STYLE_BOOT: u32 = 0x87e4_5fb3;
    let style = if LANDING_EXIT_BAG.load(Ordering::Acquire) != 0 {
        ALERT_STYLE_BOOT
    } else {
        ALERT_STYLE_DARK
    };
    push_auto(mgr, title, body, &buttons, style)
}

/// Keep an output pick uncommitted until all questions have been answered.
pub fn on_settings_back() {
    if confirming() {
        return;
    }
    if !super::config::output_unconfirmed() {
        restart::leave(false);
        return;
    }
    let body = if super::config::picked_output_changes_live() { H_RES_BODY } else { H_RES_BODY_NEXT_LAUNCH };
    let handle = push_confirm_alert(H_RES_TITLE, body);
    if handle == 0 {
        super::log("menu: resolution confirmation unavailable, keeping the current size");
        super::config::finish_output(false);
        restart::leave(false);
        return;
    }
    RES_ALERT_HANDLE.store(handle, Ordering::Release);
    super::log(&format!("[PengVIn] Resolution confirmation modal pushed (handle={handle:#x})"));
}

/// A preset picked on the Graphics tab: CONFIRM sets every graphics setting to its values, CANCEL keeps them.
pub fn push_preset_confirm_modal() {
    if PRESET_ALERT_HANDLE.load(Ordering::Acquire) != 0 {
        return;
    }
    let handle = push_confirm_alert(H_PRESET_TITLE, H_PRESET_BODY);
    if handle == 0 {
        super::log("menu: preset confirmation unavailable, keeping the settings");
        super::graphics::answer_preset(false);
        return;
    }
    PRESET_ALERT_HANDLE.store(handle, Ordering::Release);
    super::log(&format!("[PengVIn] Preset confirmation modal pushed (handle={handle:#x})"));
}

/// One of PengVIn's own alerts is up: its buttons take the presses, not the page under it.
pub(crate) fn own_alert_open() -> bool {
    [&EXIT_ALERT_HANDLE, &RES_ALERT_HANDLE, &PRESET_ALERT_HANDLE, &LOAD_ALERT_HANDLE]
        .iter()
        .any(|h| h.load(Ordering::Acquire) != 0)
}

pub(super) fn confirming() -> bool {
    restart::pending() || own_alert_open()
}

/// The title's own start of a story load, as its Load menu calls it: slot 0..=15, ignored while a load runs.
const FN_LOAD_STORY_SLOT_RVA: usize = 0x289cd50;
const LOAD_STORY_SLOT_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30];

pub(crate) fn load_story_slot(slot: u32) -> bool {
    let base = GAME_BASE.load(Ordering::Relaxed);
    if base == 0 || slot > 15 {
        return false;
    }
    let target = base + FN_LOAD_STORY_SLOT_RVA;
    if super::sys::peek(target, 7).as_deref() != Some(LOAD_STORY_SLOT_PROLOGUE.as_slice()) {
        super::log("menu: the title's story load is not where it was expected, not loading");
        return false;
    }
    // SAFETY: the prologue matches the title's `load story slot` routine, which takes one slot index.
    let load: extern "win64" fn(u32) = unsafe { std::mem::transmute(target) };
    load(slot);
    true
}

/// The title's `_START_NEW_STORY_MODE` native: under the script lock, it asks for the story from its first file
/// (`Story000`) with nothing carried over.
const FN_NEW_STORY_NATIVE_RVA: usize = 0x3cd9150;
/// The native's head up to its call of the routine that asks for the new story (`0x3cdc210`), whose offset it holds.
const NEW_STORY_NATIVE_HEAD: [u8; 31] = [
    0x56, 0x48, 0x83, 0xec, 0x20, 0x83, 0x79, 0x10, 0x00, 0x78, 0x21, 0x48, 0x8d, 0x35, 0x7e, 0xb3, 0xdf, 0x06, 0x48,
    0x89, 0xf1, 0xe8, 0xd6, 0xb9, 0x32, 0xfc, 0xe8, 0xa1, 0x30, 0x00, 0x00,
];

/// Starts the title's story from the beginning, as its scripts do, once the native is where it was expected.
pub(crate) fn start_new_story() -> bool {
    let base = GAME_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return false;
    }
    let target = base + FN_NEW_STORY_NATIVE_RVA;
    if super::sys::peek(target, NEW_STORY_NATIVE_HEAD.len()).as_deref() != Some(NEW_STORY_NATIVE_HEAD.as_slice()) {
        super::log("menu: the title's new story call is not where it was expected, not starting");
        return false;
    }
    // A native's call context: the result, the arguments, then their count, which this native reads alone (none).
    let mut result = 0u64;
    let mut context = [0u64; 4];
    context[0] = &raw mut result as u64;
    // SAFETY: the head matches the title's native, which takes its call context and reads only the count at +0x10.
    let native: extern "win64" fn(*mut u64) = unsafe { std::mem::transmute(target) };
    native(context.as_mut_ptr());
    true
}

/// The title's own story save, run as its save and load task runs one: get the storage ready over a dozen steps, then
/// ask for a save of the slot as its Save menu does, step the save until it is written, and hand the storage back.
///
/// Each helper is called from the title's own task; its call there is checked first, so a title that differs saves
/// nothing.
mod title_save {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use super::GAME_BASE;

    /// (where the title's task calls it, the helper it calls), as RVAs.
    const CALLS: [(usize, usize); 18] = [
        (0x28b80da, 0x289a270), // 0  open the user's storage
        (0x28b80e1, 0x289a290), // 1  start enumerating
        (0x28b81e6, 0x289a2b0), // 2  enumeration done?
        (0x28b817e, 0x289a2c0), // 3  start the space check
        (0x28b811f, 0x289a320), // 4  claim the save system
        (0x28b8205, 0x289a370), // 5  claimed?
        (0x28b8218, 0x289a390), // 6  ask for access
        (0x28b822b, 0x289a3b0), // 7  access given?
        (0x28b81cb, 0x289a3d0), // 8  access wait
        (0x28b825d, 0x289a3f0), // 9  access settled?
        (0x28b813d, 0x289a430), // 10 storage ready?
        (0x28b8158, 0x289a450), // 11 the user
        (0x28b816b, 0x28b82d0), // 12 request a save or load
        (0x28b8241, 0x289a590), // 13 step the save
        (0x28b82a9, 0x289b440), // 14 close
        (0x28b82ae, 0x58367e0), // 15 close the storage
        (0x28b82b8, 0x289b980), // 16 close
        (0x28bbd86, 0x28bb570), // 17 the save's context (the Save menu's call)
    ];
    /// The enumeration's busy and success flags, the close's done flag, the user, the load task's status, the save
    /// request's state and the save system's mode.
    const ENUM_BUSY: usize = 0x78b28b0;
    const ENUM_OK: usize = 0x78b28b1;
    const CLOSED: usize = 0x78b4ab0;
    const USER: usize = 0x78b4ac4;
    const LOAD_TASK: usize = 0x7bdbfd0;
    const REQUEST: usize = 0x78ccd78;
    const MODE: usize = 0x9df77c4;

    fn base() -> usize {
        GAME_BASE.load(Ordering::Relaxed)
    }

    /// The helper `n` of [`CALLS`], once its call in the title's task is where it was.
    fn helper(n: usize) -> Option<usize> {
        let base = base();
        let (site, target) = CALLS[n];
        let bytes = super::super::sys::peek(base + site, 5)?;
        let rel = i32::from_le_bytes(bytes[1..5].try_into().ok()?);
        let called = (base + site + 5).wrapping_add_signed(rel as isize);
        (base != 0 && bytes[0] == 0xe8 && called == base + target).then_some(called)
    }

    fn read<T: Copy>(rva: usize) -> T {
        // SAFETY: one of the title's globals above, always mapped while it runs.
        unsafe { std::ptr::read_volatile((base() + rva) as *const T) }
    }

    /// Calls helper `$n`, or gives `None` when the title's code no longer holds the call `helper` checks.
    macro_rules! call {
        ($n:expr, fn($($t:ty),*) -> $r:ty $(, $a:expr)*) => {
            helper($n).map(|at| {
                // SAFETY: `helper` checked the title's own call to it; the arguments are the ones the title passes.
                let f: extern "win64" fn($($t),*) -> $r = unsafe { std::mem::transmute(at) };
                f($($a),*)
            })
        };
    }

    /// A save in progress: the slot, and the step it is on (the title's task's own numbering).
    struct Run {
        slot: u32,
        step: u32,
        failed: bool,
        /// The thread that started it: the title's task runs on it, so the steps do too.
        thread: std::thread::ThreadId,
    }

    static RUN: Mutex<Option<Run>> = Mutex::new(None);

    /// Starts saving story slot `slot` (0..=14). False when a save or load runs, or the title is not the one expected.
    pub(crate) fn start(slot: u32) -> bool {
        let mut run = RUN.lock().unwrap_or_else(|e| e.into_inner());
        if run.is_some() || slot >= 15 || (0..CALLS.len()).any(|n| helper(n).is_none()) {
            return false;
        }
        if read::<u32>(LOAD_TASK) == 1 || read::<u32>(REQUEST) != 0 || read::<u32>(MODE) != 0 {
            return false;
        }
        *run = Some(Run { slot, step: 0, failed: false, thread: std::thread::current().id() });
        true
    }

    /// One frame of the save. `None` while it runs, then whether it was written.
    pub(crate) fn step() -> Option<bool> {
        let mut guard = RUN.lock().unwrap_or_else(|e| e.into_inner());
        let run = guard.as_mut()?;
        if run.thread != std::thread::current().id() {
            static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !TOLD.swap(true, Ordering::Relaxed) {
                super::super::log("menu: a Save Game is moved on only from the thread that started it");
            }
            return None;
        }
        let fail = |run: &mut Run| {
            run.failed = true;
            run.step = 11;
        };
        let stepped = (|| {
            match run.step {
                0 => {
                    call!(0, fn(u32) -> usize, 2)?;
                    if call!(1, fn(u32) -> u8, 0)? != 0 { run.step = 1 } else { fail(run) }
                }
                1 => match call!(2, fn() -> u32)? {
                    0 => run.step = 2,
                    2 => fail(run),
                    _ => {}
                },
                2 => {
                    if call!(3, fn(u8) -> u8, 0)? != 0 { run.step = 3 } else { fail(run) }
                }
                3 => {
                    if read::<u8>(ENUM_BUSY) == 0 {
                        if read::<u8>(ENUM_OK) == 1 { run.step = 4 } else { fail(run) }
                    }
                }
                4 => {
                    if call!(4, fn(u8) -> u8, 4)? != 0 { run.step = 5 } else { fail(run) }
                }
                5 => match call!(5, fn() -> u32)? {
                    0 => {
                        call!(6, fn(u32) -> usize, 2)?;
                        run.step = 6;
                    }
                    2 => fail(run),
                    _ => {}
                },
                6 => match call!(7, fn(u32) -> i32, 2)? {
                    r if r < 0 => fail(run),
                    0 => run.step = 8,
                    _ => run.step = 7,
                },
                7 => match call!(8, fn(u32) -> u32, 2)? {
                    0 => run.step = 8,
                    2 => fail(run),
                    _ => {}
                },
                8 => match call!(9, fn(u32) -> u32, 2)? {
                    0 => run.step = 9,
                    2 => fail(run),
                    _ => {}
                },
                9 => match call!(10, fn(u32) -> u32, 2)? {
                    0 => {
                        let user = call!(11, fn(u32) -> u32, 2)?;
                        // SAFETY: the user goes where the title's task puts it before its request.
                        unsafe { std::ptr::write_volatile((base() + USER) as *mut u32, user) };
                        let context = call!(17, fn() -> u32)?;
                        call!(12, fn(i32, u32) -> usize, run.slot as i32, context)?;
                        run.step = 10;
                    }
                    2 => fail(run),
                    _ => {}
                },
                10 => match call!(13, fn(u8) -> u32, 1)? {
                    0 => run.step = 11,
                    2 => fail(run),
                    _ => {}
                },
                11 => {
                    call!(14, fn(u32) -> usize, 2)?;
                    call!(15, fn() -> usize)?;
                    call!(16, fn(u32) -> usize, 2)?;
                    run.step = 12;
                }
                _ => {
                    if read::<u8>(CLOSED) == 1 {
                        return Some(Some(!run.failed));
                    }
                }
            }
            Some(None)
        })();
        match stepped {
            Some(None) => None,
            Some(Some(written)) => {
                *guard = None;
                Some(written)
            }
            // A call it checked at the start is gone from the title's code: none of it is called again.
            None => {
                *guard = None;
                Some(false)
            }
        }
    }

    /// The step a save is on, for the log.
    pub(crate) fn at() -> Option<(u32, u32)> {
        RUN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|r| (r.slot, r.step))
    }
}

pub(crate) use title_save::{at as story_save_at, start as start_story_save, step as step_story_save};

/// A save picked on the Saves tab: YES loads it, NO stays on the page.
pub fn push_load_confirm_modal(title: u32, body: u32, yes: u32, no: u32) {
    if LOAD_ALERT_HANDLE.load(Ordering::Acquire) != 0 {
        return;
    }
    let handle = push_alert(title, body, yes, no);
    if handle == 0 {
        super::log("menu: load confirmation unavailable, not loading");
        super::save_names::answer_load(false);
        return;
    }
    LOAD_ALERT_HANDLE.store(handle, Ordering::Release);
}

fn push_exit_confirm_modal() {
    if EXIT_ALERT_HANDLE.load(Ordering::Acquire) != 0 {
        return;
    }
    let handle = push_confirm_alert(H_EXIT_TITLE, H_EXIT_BODY);
    if handle == 0 {
        super::log("menu: CAlertScreenManager is null -> falling back to direct clean exit");
        exit_game("Exit Game from Pause menu");
        return;
    }
    EXIT_ALERT_HANDLE.store(handle, Ordering::Release);
    pengvin_gpu::splash::set_modal_open(true);
    super::log(&format!("[PengVIn] Exit Game confirmation modal pushed (handle={handle:#x})"));
}

/// The pause menu's Exit Game: saves PengVIn's settings, then ends the title.
pub(crate) fn exit_game(reason: &'static str) {
    let _ = super::config::write_back();
    pengvin_win32::psm::end_title(reason);
}

unsafe extern "win64" fn hk_alert_on_action(mgr: usize, event_obj: usize) {
    let orig: extern "win64" fn(usize, usize) =
        unsafe { std::mem::transmute(ORIG_ALERT_ON_ACTION.load(Ordering::Acquire)) };
    let restart_answer = (event_obj > 0x10000 && restart::pending()).then(|| {
        (read64(event_obj + 0x08).unwrap_or(0) as u64, read32(event_obj + 0x10).unwrap_or(0))
    });
    let res_expected = RES_ALERT_HANDLE.load(Ordering::Acquire);
    let mut res_confirmed = false;
    if res_expected != 0 && event_obj > 0x10000 {
        let handle = read64(event_obj + 0x08).unwrap_or(0) as u64;
        let action = read32(event_obj + 0x10).unwrap_or(0);
        if handle == res_expected {
            RES_ALERT_HANDLE.store(0, Ordering::Release);
            res_confirmed = action == ALERT_ACT_PRIMARY;
            super::log(&format!(
                "[PengVIn] Resolution modal {}",
                if res_confirmed { "CONFIRMED" } else { "CANCELLED -> staying on the page" }
            ));
        }
    }
    let preset_expected = PRESET_ALERT_HANDLE.load(Ordering::Acquire);
    let mut preset_answer = None;
    if preset_expected != 0 && event_obj > 0x10000 {
        let handle = read64(event_obj + 0x08).unwrap_or(0) as u64;
        let action = read32(event_obj + 0x10).unwrap_or(0);
        if handle == preset_expected {
            PRESET_ALERT_HANDLE.store(0, Ordering::Release);
            preset_answer = Some(action == ALERT_ACT_PRIMARY);
            super::log(&format!("[PengVIn] Preset modal {}", if action == ALERT_ACT_PRIMARY { "CONFIRMED" } else { "CANCELLED" }));
        }
    }
    let load_expected = LOAD_ALERT_HANDLE.load(Ordering::Acquire);
    let mut load_answer = None;
    if load_expected != 0 && event_obj > 0x10000 {
        let handle = read64(event_obj + 0x08).unwrap_or(0) as u64;
        let action = read32(event_obj + 0x10).unwrap_or(0);
        if handle == load_expected {
            LOAD_ALERT_HANDLE.store(0, Ordering::Release);
            load_answer = Some(action == ALERT_ACT_PRIMARY);
        }
    }
    let expected = EXIT_ALERT_HANDLE.load(Ordering::Acquire);
    let mut confirmed = false;
    if expected != 0 && event_obj > 0x10000 {
        let handle = read64(event_obj + 0x08).unwrap_or(0) as u64;
        let action = read32(event_obj + 0x10).unwrap_or(0);
        if handle == expected {
            EXIT_ALERT_HANDLE.store(0, Ordering::Release);
            pengvin_gpu::splash::set_modal_open(false);
            if action == ALERT_ACT_PRIMARY {
                super::log("[PengVIn] Exit Game modal CONFIRMED -> saving config and suspending title");
                confirmed = true;
            } else if action == ALERT_ACT_SECONDARY {
                super::log("[PengVIn] Exit Game modal CANCELLED -> dismissing confirmation modal");
            } else {
                super::log(&format!("[PengVIn] Exit Game modal action={action:#x} -> dismissed"));
            }
        }
    }
    orig(mgr, event_obj);
    if let Some(confirmed) = load_answer {
        super::save_names::answer_load(confirmed);
    }
    if let Some(confirmed) = preset_answer {
        super::graphics::answer_preset(confirmed);
    }
    if let Some((handle, action)) = restart_answer {
        restart::on_action(handle, action);
    }
    if res_confirmed {
        restart::leave(true);
    }
    if confirmed {
        exit_game(if LANDING_EXIT_BAG.load(Ordering::Acquire) != 0 {
            "Exit Game confirmed from splash screen"
        } else {
            "Exit Game confirmed from Pause menu"
        });
    }
}

unsafe extern "win64" fn hk_trigger_flow_action(hash_ptr: *const u32, flow_ctx: *const c_void, flags: u32) -> u32 {
    let orig: extern "win64" fn(*const u32, *const c_void, u32) -> u32 =
        unsafe { std::mem::transmute(ORIG_TRIGGER_FLOW.load(Ordering::Acquire)) };
    let hash = if hash_ptr.is_null() { None } else { Some(unsafe { *hash_ptr }) };
    let (result, handled) = match (hash, (flags & 0x48) != 0) {
        (Some(h), true) if h == PENGVIN_EVENT_HASH => {
            let n = SELECT_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            super::log(&format!(
                "[PengVIn] Pause sidebar entry 'PengVIn' SELECTED! (count={n}, flags={flags:#x}, ctx={flow_ctx:p}) -> opening PengVIn page"
            ));
            super::page::enter_pengvin_page();
            let settings_hash = SETTINGS_EVENT_HASH;
            (orig(&settings_hash, flow_ctx, flags), true)
        }
        #[cfg(feature = "launcher")]
        (Some(h), true) if h == SAVES_EVENT_HASH => {
            super::log(&format!("[PengVIn] Boot screen SAVES selected (flags={flags:#x}) -> opening the saves picker"));
            super::save_names::pick_at_boot();
            (1, true)
        }
        (Some(h), true) if h == EXIT_EVENT_HASH => {
            let src = if LANDING_EXIT_BAG.load(Ordering::Acquire) != 0 {
                "Splash screen"
            } else {
                "Pause sidebar"
            };
            super::log(&format!(
                "[PengVIn] {src} entry 'Exit Game' SELECTED! (flags={flags:#x}) -> opening confirmation modal"
            ));
            push_exit_confirm_modal();
            (1, true)
        }
        (Some(h), true) if super::page::queue_native_action(h) => (1, true),
        _ => (orig(hash_ptr, flow_ctx, flags), false),
    };
    tracing::debug!(
        target: "pengvin_menu",
        hash = ?hash,
        ctx = format_args!("{flow_ctx:p}"),
        handled,
        "TriggerFlowAction"
    );
    result
}

pub(super) fn install_page_hooks(base: usize) {
    let detached = hook_vtable_slot(
        "fwuiPage::OnDetachFromTree",
        base + VT_FWUI_PAGE_RVA,
        SLOT_PAGE_ON_DETACH,
        base + FN_PAGE_ON_DETACH_RVA,
        hk_page_on_detach as *const () as usize,
        &ORIG_PAGE_ON_DETACH,
    );
    PAGE_DETACH_HOOKED.store(detached, Ordering::Release);
    hook_vtable_slot(
        "fwuiPage::OnAttachToTree",
        base + VT_FWUI_PAGE_RVA,
        SLOT_PAGE_ON_ATTACH,
        base + FN_PAGE_ON_ATTACH_RVA,
        hk_page_on_attach as *const () as usize,
        &ORIG_PAGE_ON_ATTACH,
    );
}

pub fn install(base: usize, cave_cursor: &mut usize) {
    GAME_BASE.store(base, Ordering::SeqCst);
    install_page_hooks(base);
    hook_vtable_slot(
        "fwuiGrid::dtor",
        base + VT_FWUI_GRID_RVA,
        SLOT_GRID_DTOR,
        base + FN_GRID_DTOR_RVA,
        hk_grid_dtor as *const () as usize,
        &ORIG_GRID_DTOR,
    );

    hook_inline_n(
        "fwuiObjectBase::GetLayoutPos",
        base + FN_GET_LAYOUT_POS_RVA,
        &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28],
        hk_get_layout_pos as *const () as usize,
        &ORIG_GET_LAYOUT_POS,
        cave_cursor,
    );

    hook_inline_n(
        "UiPromptBar::SubmitPrompt",
        base + FN_UI_PROMPT_SUBMIT_RVA,
        &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20],
        hk_ui_prompt_submit as *const () as usize,
        &ORIG_UI_PROMPT_SUBMIT,
        cave_cursor,
    );

    hook_inline_n(
        "TriggerFlowAction",
        base + FN_TRIGGER_FLOW_ACTION_RVA,
        &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28],
        hk_trigger_flow_action as *const () as usize,
        &ORIG_TRIGGER_FLOW,
        cave_cursor,
    );

    hook_inline_n(
        "SaveManager::StartLoad",
        base + FN_START_LOAD_RVA,
        &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20],
        hk_start_load as *const () as usize,
        &ORIG_START_LOAD,
        cave_cursor,
    );

    hook_inline_n(
        "SaveManager::NewestSave",
        base + FN_NEWEST_SAVE_RVA,
        &[0x56, 0x48, 0x83, 0xec, 0x30],
        hk_newest_save as *const () as usize,
        &ORIG_NEWEST_SAVE,
        cave_cursor,
    );

    // On the detour chains, so a mod's own link on the title's alert buttons runs before PengVIn's.
    let actions = match pengvin_runtime::mods::chain_builtin_detour(
        base + FN_ALERT_ON_ACTION_RVA,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
        hk_alert_on_action as *const () as usize,
        &ORIG_ALERT_ON_ACTION,
    ) {
        Ok(()) => true,
        Err(why) => {
            super::log(&format!(
                "hook CAlertScreenManager::OnAlertAction: not chained at {:#x}: {why}",
                base + FN_ALERT_ON_ACTION_RVA
            ));
            false
        }
    };

    super::display::install();
    super::icon::install(base);
    super::theme::install(base, cave_cursor);
    super::ultrawide::install(base, cave_cursor);
    super::engine::install(base);
    let page = super::page::install(base, cave_cursor);
    restart::enable(actions && page);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_globals_clear_on_grid_dtor_even_without_buffer_growth_and_on_page_detach() {
        // Simulate Pause injection when m_Children already had spare capacity (SAVED_GRID_NODE == 0).
        let page = 0x2000_1000;
        let grid = 0x2000_2000;
        SAVED_GRID_NODE.store(0, Ordering::Release);
        let gen1 = on_pause_page_attach(page);
        register_active_pause_grid(grid, page, gen1);
        PENGVIN_ITEM_NODE.store(0x2000_3000, Ordering::Release);
        PENGVIN_TEXT_NODE.store(0x2000_3010, Ordering::Release);
        EXIT_ITEM_NODE.store(0x2000_4000, Ordering::Release);
        EXIT_TEXT_NODE.store(0x2000_4010, Ordering::Release);
        STORE_ITEM_NODE.store(0x2000_7000, Ordering::Release);
        publish_host_rows();
        assert_eq!(
            pengvin_runtime::mods::pause_rows::reported(),
            ([0x2000_3000, 0x2000_4000, 0x2000_7000], true),
            "mods hear PengVIn's rows while the page is up"
        );
        super::super::icon::set_icon_nodes(0x2000_5000, 0x2000_5010);
        super::super::icon::set_exit_icon_nodes(0x2000_6000, 0x2000_6010);
        LOGGED_EXIT_LAYOUT.store(true, Ordering::Relaxed);

        // Unrelated grid teardown must not clear active pause globals.
        assert!(!clear_active_pause_grid(0x2000_9999));
        assert!(pause_is_open());

        // Matching grid teardown must clear all pause globals even when SAVED_GRID_NODE == 0.
        assert!(clear_active_pause_grid(grid));
        assert!(!pause_is_open());
        assert_eq!(ACTIVE_PAUSE.lock().unwrap().active_grid, 0);
        assert_eq!(PENGVIN_ITEM_NODE.load(Ordering::Acquire), 0);
        assert_eq!(PENGVIN_TEXT_NODE.load(Ordering::Acquire), 0);
        assert_eq!(EXIT_ITEM_NODE.load(Ordering::Acquire), 0);
        assert_eq!(EXIT_TEXT_NODE.load(Ordering::Acquire), 0);
        assert_eq!(super::super::icon::icon_nodes(), (0, 0));
        assert!(!LOGGED_EXIT_LAYOUT.load(Ordering::Relaxed));
        assert_eq!(pengvin_runtime::mods::pause_rows::reported(), ([0; 3], false), "and hear they are gone");

        // Detaching the pause page clears PAUSE_PAGE_NODE even when inject_pengvin_entry returned early.
        let _ = on_pause_page_attach(page);
        assert!(pause_is_open());
        on_pause_page_detach(page + 0x100);
        assert!(pause_is_open(), "detaching an unrelated page must not clear PAUSE_PAGE_NODE");
        assert!(pengvin_runtime::mods::pause_rows::reported().1);
        on_pause_page_detach(page);
        assert!(!pause_is_open(), "detaching the pause page must clear PAUSE_PAGE_NODE");
        assert!(!pengvin_runtime::mods::pause_rows::reported().1, "mods hear the page closed");

        // Delayed grid destructor from page A must not clear a newly attached page B whose
        // injection failed (even if page B reuses page A's address).
        for page_b in [0x2000_8000, page] {
            let gen_a = on_pause_page_attach(page);
            register_active_pause_grid(grid, page, gen_a);
            PENGVIN_ITEM_NODE.store(0x2000_3000, Ordering::Release);
            on_pause_page_detach(page);
            assert!(!pause_is_open());

            let _gen_b = on_pause_page_attach(page_b);
            assert_eq!(PAUSE_PAGE_NODE.load(Ordering::Acquire), page_b);

            assert!(clear_active_pause_grid(grid), "stale grid A should still clear its own cloned nodes");
            assert_eq!(
                PAUSE_PAGE_NODE.load(Ordering::Acquire),
                page_b,
                "delayed grid A dtor must preserve page B's PAUSE_PAGE_NODE (page_b={page_b:#x})"
            );
            assert_eq!(PENGVIN_ITEM_NODE.load(Ordering::Acquire), 0);

            on_pause_page_detach(page_b);
            assert!(!pause_is_open());
        }
    }
}
