use super::*;
use super::item::{Source, PengBoolItem, PengFloatItem, PengIntItem, SectionVec, action_item, bool_item, float_item, int_item, push_item_to_section, section as open_section};
use crate::pengvin_menu::hook::{read64, rva_if_image};
use crate::pengvin_menu::sys;
use pengvin_runtime::mods::{live, ConfigKind, ModConfigRow, ModHotkeyRow, ModSettingsSection};
use std::collections::{BTreeMap, BTreeSet};

// Dynamic strings, setting IDs, and actions for native mods in Settings -> PengVIn -> Mods.
pub(super) const H_MOD_TEXT_BASE: u32 = 0x505c_0000;
const SID_MOD_CONFIG_BASE: u32 = 0x4000_0000;
const ACT_MOD_BUTTON_BASE: u32 = 0x505d_0000;
const ACT_MOD_HOTKEY_BASE: u32 = 0x505e_0000;
const ACT_MOD_NAV_BACK: u32 = 0x505f_0001;
const ACT_MOD_NAV_CONFLICTS: u32 = 0x505f_0002;
const ACT_MOD_NAV_OPEN_BASE: u32 = 0x505f_1000;
pub(super) const H_MOD_HOTKEY_TITLE_BASE: u32 = 0x5060_0000;

/// Interned dynamic mod text hashes (`H_MOD_TEXT_BASE + index`), kept allocated for the process.
static MOD_TEXTS: Mutex<Vec<&'static [u8]>> = Mutex::new(Vec::new());

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum ModsView {
    #[default]
    Root,
    Conflicts,
    Mod(String),
}

struct ModHotkeyRowState {
    action_id: u32,
    mod_prefix: Option<String>,
    current_cstr: &'static [u8],
    known_cstrs: Vec<&'static [u8]>,
}

static MOD_HOTKEY_CSTRS: Mutex<BTreeMap<(u32, String), &'static [u8]>> = Mutex::new(BTreeMap::new());

#[derive(Default)]
struct ModTab {
    view: ModsView,
    order: Vec<String>,
    choices: BTreeMap<u32, Vec<&'static [u8]>>,
    rows: Vec<ModHotkeyRowState>,
    nodes: Vec<HotkeyTitleNode>,
}

fn tab() -> pengvin_probe::MutexGuard<'static, ModTab> {
    static TAB: std::sync::LazyLock<Mutex<ModTab>> = std::sync::LazyLock::new(Mutex::default);
    TAB.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn is_mod_config_sid(sid: u32) -> bool {
    sid >= SID_MOD_CONFIG_BASE
}

pub(super) fn mod_config_id(sid: u32) -> u32 {
    sid - SID_MOD_CONFIG_BASE
}

fn mod_button_action_hash(config_id: u32) -> u32 {
    ACT_MOD_BUTTON_BASE | (config_id & 0xffff)
}

fn mod_button_config_id(action_hash: u32) -> Option<u32> {
    ((action_hash & 0xffff_0000) == ACT_MOD_BUTTON_BASE).then_some(action_hash & 0xffff)
}

fn mod_hotkey_action_hash(action_id: u32) -> u32 {
    ACT_MOD_HOTKEY_BASE | (action_id & 0xffff)
}

fn mod_hotkey_action_id(action_hash: u32) -> Option<u32> {
    ((action_hash & 0xffff_0000) == ACT_MOD_HOTKEY_BASE).then_some(action_hash & 0xffff)
}

fn mod_hotkey_title_hash(action_id: u32) -> u32 {
    H_MOD_HOTKEY_TITLE_BASE | (action_id & 0xffff)
}

fn mod_hotkey_title_action_id(hash: u32) -> Option<u32> {
    ((hash & 0xffff_0000) == H_MOD_HOTKEY_TITLE_BASE).then_some(hash & 0xffff)
}

/// Allocates a distinct C-string per `(action_id, text)` pair so two hotkey rows sharing identical
/// formatted text still have distinct pointers and never leak across repeated menu opens.
fn mod_hotkey_cstr(action_id: u32, text: &str) -> &'static [u8] {
    let clean = if text.as_bytes().contains(&0) {
        text.replace('\0', "")
    } else {
        text.to_owned()
    };
    let mut cache = MOD_HOTKEY_CSTRS.lock().unwrap_or_else(|e| e.into_inner());
    cache
        .entry((action_id, clean.clone()))
        .or_insert_with(|| leak_cstr(clean))
}

pub(super) fn mod_hotkey_title_bytes(hash: u32) -> Option<&'static [u8]> {
    let action_id = mod_hotkey_title_action_id(hash)?;
    tab().rows.iter().find(|r| r.action_id == action_id).map(|r| r.current_cstr)
}

fn mod_nav_open_hash(idx: usize) -> u32 {
    ACT_MOD_NAV_OPEN_BASE | ((idx as u32) & 0x0fff)
}

fn mod_nav_open_index(action_hash: u32) -> Option<usize> {
    ((action_hash & 0xffff_f000) == ACT_MOD_NAV_OPEN_BASE).then_some((action_hash & 0x0fff) as usize)
}

pub(super) fn in_mods_subview() -> bool {
    ACTIVE_TAB_ID.load(Ordering::Acquire) == TAB_MODS_ID
        && !matches!(tab().view, ModsView::Root)
}

pub(super) fn clamp_i64_to_i32(value: i64) -> i32 {
    value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

fn chinese() -> bool {
    pengvin_core::hud::menu_zh_cn()
}

fn mod_label(text: &str) -> &str {
    if !chinese() {
        return text;
    }
    match text {
        "Conflicts" => "快捷键冲突",
        "Conflicts  —  None" => "无快捷键冲突",
        "No hotkey conflicts detected." => "未检测到快捷键冲突。",
        "Mods" => "模组",
        "Select to configure this mod." => "选择此项可配置该模组。",
        "Hotkey Conflicts" => "快捷键冲突",
        "Back to Mods" => "返回模组列表",
        "Return to the Mods list (or press Esc / B)." => "返回模组列表，也可按 Esc 或手柄返回键。",
        "No hotkey conflicts" => "无快捷键冲突",
        "All mod hotkeys are conflict-free." => "所有模组的快捷键均无冲突。",
        "Hotkeys" => "快捷键",
        "Settings" => "设置",
        "lobo claus" => "圣诞企鹅洛博",
        "Lobo Claus" => "圣诞企鹅洛博",
        "They say a snowman near you would do anything for a cookie." => {
            "听说附近有个雪人，为了一块饼干什么都愿意做。"
        }
        "Press a key combo or gamepad buttons. Esc cancels, Backspace or Delete unbinds." => {
            "请按下组合键或手柄按键。按 Esc 取消，按退格键或 Delete 解除绑定。"
        }
        "Select to rebind. While capturing, Backspace or Delete unbinds." => {
            "选择此项可重新绑定。等待输入时，按退格键或 Delete 解除绑定。"
        }
        "Unbound" => "未绑定",
        "On" => "开",
        "Off" => "关",
        "Auto" => "自动",
        "Default" => "默认",
        _ => text,
    }
}

fn mod_text_hash(text: &str) -> u32 {
    let bytes = if text.as_bytes().contains(&0) {
        intern(&text.replace('\0', ""))
    } else {
        intern(text)
    };
    let mut texts = MOD_TEXTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(index) = texts.iter().position(|&existing| existing == bytes) {
        return H_MOD_TEXT_BASE + index as u32;
    }
    let Ok(index) = u16::try_from(texts.len()) else {
        return H_DESC_MODS_EMPTY;
    };
    texts.push(bytes);
    H_MOD_TEXT_BASE + u32::from(index)
}

pub(super) fn mod_text_bytes(hash: u32) -> Option<&'static [u8]> {
    if (hash & 0xffff_0000) != H_MOD_TEXT_BASE {
        return None;
    }
    let index = (hash & 0xffff) as usize;
    let texts = MOD_TEXTS.lock().unwrap_or_else(|e| e.into_inner());
    texts.get(index).copied()
}

pub(super) fn lookup_mod_choice_label(sid: u32, idx: usize) -> Option<&'static [u8]> {
    tab().choices.get(&sid)?.get(idx).copied()
}

pub(super) fn mod_config_kind(sid: u32) -> Option<ConfigKind> {
    live()?.config_kind(mod_config_id(sid))
}

fn format_mod_hotkey_title_with_prefix(mod_prefix: Option<&str>, hk: &ModHotkeyRow) -> String {
    let name = match mod_prefix {
        Some(prefix) => format!("{}: {}", mod_label(prefix), mod_label(&hk.label)),
        None => mod_label(&hk.label).to_owned(),
    };
    if hk.capturing {
        if chinese() {
            format!("{name}  —  请按键…")
        } else {
            format!("{name}  —  Press a key...")
        }
    } else if !hk.conflicts.is_empty() {
        if chinese() {
            format!("{name}  —  {} [冲突]", mod_label(&hk.combined_display))
        } else {
            format!("{name}  —  {} [Conflict]", hk.combined_display)
        }
    } else {
        format!("{name}  —  {}", mod_label(&hk.combined_display))
    }
}

fn format_mod_hotkey_desc(hk: &ModHotkeyRow) -> String {
    if hk.capturing {
        return mod_label("Press a key combo or gamepad buttons. Esc cancels, Backspace or Delete unbinds.").to_owned();
    }
    let mut parts = Vec::new();
    let desc = hk.description.trim();
    if !desc.is_empty() {
        parts.push(mod_label(desc).to_owned());
    }
    parts.push(if chinese() {
        format!("键盘：{} | 手柄：{}", mod_label(&hk.key_display), mod_label(&hk.pad_display))
    } else {
        format!("Keyboard: {} | Gamepad: {}", hk.key_display, hk.pad_display)
    });
    if !hk.conflicts.is_empty() {
        parts.push(if chinese() {
            format!("冲突项：{}", hk.conflicts.join("、"))
        } else {
            format!("Conflicts with: {}", hk.conflicts.join(", "))
        });
    }
    parts.push(mod_label("Select to rebind. While capturing, Backspace or Delete unbinds.").to_owned());
    parts.join("\n")
}

fn conflicts_fit(rows: &[ModHotkeyRowState], keys: &[ModSettingsSection]) -> bool {
    keys.iter().flat_map(|s| &s.hotkeys).all(|hk| {
        hk.conflicts.is_empty() || rows.iter().any(|r| r.action_id == hk.id)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HotkeyTitleNode {
    node: usize,
    row_container: Option<usize>,
    action_id: u32,
}

fn note_hotkey_node(
    nodes: &mut Vec<HotkeyTitleNode>,
    node: usize,
    row_container: Option<usize>,
    action_id: Option<u32>,
) {
    match (nodes.iter().position(|entry| entry.node == node), action_id) {
        (Some(at), Some(action_id)) => {
            nodes[at].action_id = action_id;
            if row_container.is_some() {
                nodes[at].row_container = row_container;
            }
        }
        (Some(at), None) => {
            nodes.remove(at);
        }
        (None, Some(action_id)) => {
            if nodes.len() >= 128 {
                nodes.drain(0..32);
            }
            nodes.push(HotkeyTitleNode {
                node,
                row_container,
                action_id,
            });
        }
        (None, None) => {}
    }
}

fn row_matches_text(row: &ModHotkeyRowState, text: &str) -> bool {
    row.known_cstrs
        .iter()
        .any(|c| c.strip_suffix(b"\0") == Some(text.as_bytes()))
}

fn resolve_mod_hotkey_node(
    rows: &[ModHotkeyRowState],
    nodes: &mut Vec<HotkeyTitleNode>,
    node: usize,
    row_container: Option<usize>,
    text_addr: usize,
    text: &str,
) -> Option<(u32, Option<&'static [u8]>)> {
    // 1. Exact pointer identity from per-action `mod_hotkey_cstr` (immune to duplicate labels).
    let ptr_match = rows.iter().find(|r| {
        r.known_cstrs
            .iter()
            .any(|c| c.as_ptr() as usize == text_addr)
    });

    let matched_row = if let Some(row) = ptr_match {
        Some(row)
    } else {
        // 2. Existing binding on this node (or another text node inside the same row container)
        //    as long as the incoming text still belongs to that row.
        let existing_action = nodes
            .iter()
            .find(|entry| {
                entry.node == node
                    || (row_container.is_some() && entry.row_container == row_container)
            })
            .map(|entry| entry.action_id);
        let kept = existing_action.and_then(|aid| {
            rows.iter()
                .find(|r| r.action_id == aid && row_matches_text(r, text))
        });
        if let Some(row) = kept {
            Some(row)
        } else {
            let matching: Vec<&ModHotkeyRowState> = rows
                .iter()
                .filter(|r| row_matches_text(r, text))
                .collect();
            if matching.is_empty() {
                // Node is showing a non-hotkey label (recycled widget): release any stale claim.
                note_hotkey_node(nodes, node, None, None);
                return None;
            }
            if matching.len() == 1 {
                Some(matching[0])
            } else {
                // Duplicate-label rows: claim the first matching row not already owned by another
                // node/row container. If every duplicate is already owned elsewhere, refuse to
                // guess so another row's capture text is never mirrored here.
                let is_claimed_elsewhere = |action_id: u32| {
                    nodes.iter().any(|entry| {
                        entry.action_id == action_id
                            && entry.node != node
                            && (row_container.is_none() || entry.row_container != row_container)
                    })
                };
                matching
                    .into_iter()
                    .find(|r| !is_claimed_elsewhere(r.action_id))
            }
        }
    }?;

    note_hotkey_node(nodes, node, row_container, Some(matched_row.action_id));
    let override_cstr = (matched_row.current_cstr.strip_suffix(b"\0") != Some(text.as_bytes()))
        .then_some(matched_row.current_cstr);
    Some((matched_row.action_id, override_cstr))
}

pub(super) fn hotkey_text(node: usize, row_container: Option<usize>, text_addr: usize, text: &str) -> Option<Option<&'static [u8]>> {
    let ModTab { rows, nodes, .. } = &mut *tab();
    resolve_mod_hotkey_node(rows, nodes, node, row_container, text_addr, text).map(|(_, shown)| shown)
}

pub(super) fn forget_hotkey_node(node: usize) {
    note_hotkey_node(&mut tab().nodes, node, None, None);
}

fn sync_mod_hotkeys_in_place() {
    if ACTIVE_TAB_ID.load(Ordering::Acquire) != TAB_MODS_ID {
        return;
    }
    let sections = live().map(|m| m.settings_sections()).unwrap_or_default();
    sync_mod_hotkeys_in_place_with_sections(&sections);
}

fn sync_mod_hotkeys_in_place_with_sections(sections: &[ModSettingsSection]) {
    let by_id: BTreeMap<_, _> = sections.iter().flat_map(|s| &s.hotkeys).map(|hk| (hk.id, hk)).collect();
    let mut dirty_actions = BTreeSet::new();
    {
        for row in &mut tab().rows {
            if let Some(hk) = by_id.get(&row.action_id) {
                let new_title = format_mod_hotkey_title_with_prefix(row.mod_prefix.as_deref(), hk);
                let new_cstr = mod_hotkey_cstr(row.action_id, &new_title);
                if row.current_cstr != new_cstr {
                    row.current_cstr = new_cstr;
                    if !row.known_cstrs.contains(&new_cstr) {
                        row.known_cstrs.push(new_cstr);
                    }
                    dirty_actions.insert(row.action_id);
                }
            }
        }
    }
    if let Ok(items) = ACTIVE_TAB_ITEMS.lock() {
        for &(_, ptr, kind) in items.iter() {
            if kind != ItemKind::Action || ptr < 0x10000 {
                continue;
            }
            let Some(action_hash) = read32(ptr + std::mem::offset_of!(PengItemHeader, action_hash)) else {
                continue;
            };
            let Some(action_id) = mod_hotkey_action_id(action_hash) else {
                continue;
            };
            let Some(hk) = by_id.get(&action_id) else {
                continue;
            };
            let new_title_hash = mod_hotkey_title_hash(action_id);
            let new_desc_hash = mod_text_hash(&format_mod_hotkey_desc(hk));
            unsafe {
                let hdr = &mut *(ptr as *mut PengItemHeader);
                if hdr.title_hash != new_title_hash {
                    hdr.title_hash = new_title_hash;
                    dirty_actions.insert(action_id);
                }
                hdr.desc_hash = new_desc_hash;
            }
        }
    }

    if !dirty_actions.is_empty() {
        let nodes = tab().nodes.clone();
        for entry in nodes {
            if !dirty_actions.contains(&entry.action_id) || entry.node < 0x10000 {
                continue;
            }
            if read64(entry.node).and_then(rva_if_image) != Some(VT_FWUI_TEXT_RVA) {
                continue;
            }
            if let Some(flags) = sys::peek(entry.node + 0x14d, 1) {
                // fwuiText::Draw (vtable[38], RVA +0x7bed20) checks `(+0x14d & 0x02)` to re-run
                // ApplyText in place and then clears bit 1.
                unsafe {
                    std::ptr::write_volatile((entry.node + 0x14d) as *mut u8, flags[0] | 0x02);
                }
            }
        }
    }

    PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
}

fn sync_mod_configs_in_place(configs: &[ModConfigRow]) {
    let snapshot: Vec<(u32, usize, ItemKind)> = ACTIVE_TAB_ITEMS
        .lock()
        .map(|v| v.clone())
        .unwrap_or_default();
    let by_id: BTreeMap<u32, &ModConfigRow> = configs.iter().map(|cfg| (cfg.id, cfg)).collect();
    for (sid, ptr, kind) in snapshot {
        if !is_mod_config_sid(sid) || ptr < 0x10000 {
            continue;
        }
        let Some(cfg) = by_id.get(&mod_config_id(sid)) else {
            continue;
        };
        let value_changed = unsafe {
            match (kind, &cfg.kind) {
                (ItemKind::Bool, ConfigKind::Bool { value, .. }) => {
                    ((*(ptr as *const PengBoolItem)).value != 0) != *value
                }
                (ItemKind::Int, ConfigKind::Int { value, .. }) => {
                    let it = &*(ptr as *const PengIntItem);
                    it.value != clamp_i64_to_i32(*value).clamp(it.min, it.max)
                }
                (ItemKind::Int, ConfigKind::Choice { value, .. }) => {
                    let it = &*(ptr as *const PengIntItem);
                    it.value != (*value as i32).clamp(it.min, it.max)
                }
                (ItemKind::Float, ConfigKind::Float { value, .. }) => {
                    let it = &*(ptr as *const PengFloatItem);
                    it.value.to_bits() != (*value as f32).clamp(it.min, it.max).to_bits()
                }
                _ => false,
            }
        };
        if value_changed {
            unsafe { push_item_in_place(ptr, kind) };
        }
    }
}

pub(super) fn sync_or_refresh_mods_tab() {
    if ACTIVE_TAB_ID.load(Ordering::Acquire) != TAB_MODS_ID {
        return;
    }
    if PENDING_UI_REFRESH.load(Ordering::SeqCst) {
        return;
    }
    let sections = live().map(|m| m.settings_sections()).unwrap_or_default();
    let configs = {
        let mounted = tab();
        match &mounted.view {
            ModsView::Mod(id) => sections.iter().find(|s| s.mod_id == *id).map(|s| s.configs.as_slice()),
            ModsView::Conflicts if !sections.is_empty() && conflicts_fit(&mounted.rows, &sections) => Some([].as_slice()),
            _ => None,
        }
    };
    if let Some(configs) = configs {
        sync_mod_hotkeys_in_place_with_sections(&sections);
        if !configs.is_empty() {
            sync_mod_configs_in_place(configs);
        }
    } else {
        PENDING_UI_REFRESH.store(true, Ordering::SeqCst);
        PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
    }
}

fn show(view: ModsView) {
    if let Some(mods) = live() {
        mods.cancel_hotkey_capture();
    }
    tab().view = view;
    PENDING_UI_REFRESH.store(true, Ordering::SeqCst);
    PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
}

pub(super) fn show_root() {
    show(ModsView::Root);
}

pub(super) fn leave() {
    if let Some(mods) = live() {
        mods.cancel_hotkey_capture();
    }
    *tab() = ModTab::default();
}

pub(super) fn enter_tab(previous: u32, current: u32) {
    if previous == TAB_MODS_ID && current != TAB_MODS_ID {
        leave();
    } else if current == TAB_MODS_ID {
        let mut page = tab();
        let view = std::mem::take(&mut page.view);
        *page = ModTab { view, ..ModTab::default() };
    }
}

pub(super) fn is_action(hash: u32) -> bool {
    matches!(hash, ACT_MOD_NAV_BACK | ACT_MOD_NAV_CONFLICTS)
        || mod_button_config_id(hash).is_some()
        || mod_hotkey_action_id(hash).is_some()
        || mod_nav_open_index(hash).is_some()
}

pub(super) fn act(hash: u32) -> bool {
    let Some(mods) = live() else { return false };
    if let Some(id) = mod_button_config_id(hash) {
        mods.trigger_config_button(id);
        crate::pengvin_menu::log(&format!("[PengVIn] Mod button triggered: id={id}"));
    } else if hash == ACT_MOD_NAV_BACK {
        show(ModsView::Root);
    } else if hash == ACT_MOD_NAV_CONFLICTS {
        show(ModsView::Conflicts);
    } else if let Some(idx) = mod_nav_open_index(hash) {
        let target = tab().order.get(idx).cloned();
        if let Some(mod_id) = target {
            show(ModsView::Mod(mod_id));
        }
    } else if let Some(action_id) = mod_hotkey_action_id(hash) {
        if mods.start_hotkey_capture(action_id) {
            sync_mod_hotkeys_in_place();
            crate::pengvin_menu::log(&format!("[PengVIn] Started hotkey capture for mod action id={action_id}"));
        }
    } else {
        return false;
    }
    true
}

pub(super) fn restore_focused((sid, ptr, kind): (u32, usize, ItemKind), tag: &str) {
    let Some(mods) = live() else { return };
    if is_mod_config_sid(sid) {
        let id = mod_config_id(sid);
        if mods.reset_config_item(id) {
            unsafe { push_item_in_place(ptr, kind) };
            PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
            crate::pengvin_menu::log(&format!("[PengVIn] {tag} -> reset focused mod setting id={id}"));
        }
        return;
    }
    if kind == ItemKind::Action
        && let Some(action_hash) = read32(ptr + std::mem::offset_of!(PengItemHeader, action_hash))
        && let Some(action_id) = mod_hotkey_action_id(action_hash)
        && mods.reset_action_hotkey(action_id)
    {
        sync_mod_hotkeys_in_place();
        crate::pengvin_menu::log(&format!("[PengVIn] {tag} -> reset focused mod hotkey id={action_id}"));
    }
}

pub(super) fn restore_all(tag: &str) {
    let Some(mods) = live() else { return };
    mods.reset_all_settings();
    mods.reset_all_hotkeys();
    PENDING_UI_REFRESH.store(true, Ordering::SeqCst);
    PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
    crate::pengvin_menu::log(&format!("[PengVIn] {tag} -> reset all mod settings and hotkeys"));
}

pub(super) unsafe fn fill(base: usize, items: usize) {
    let get_sec = |hash: u32, sort_order: u32| unsafe { open_section(base, items, hash, sort_order) };
    let push = |sec: *mut SectionVec, item: *mut u8| unsafe { push_item_to_section(base, sec, item) };
    let sections = live().map(|m| m.settings_sections()).unwrap_or_default();
    if sections.is_empty() {
        tab().view = ModsView::Root;
        let sec = get_sec(H_SEC_MODS_EMPTY, 100);
        push(sec, action_item(H_OPT_MODS_EMPTY, H_DESC_MODS_EMPTY, 0, Some(H_DESC_MODS_EMPTY)));
        return;
    }
    let push_hotkey_row = |sec: *mut SectionVec, mod_prefix: Option<&str>, hk: &ModHotkeyRow| {
        let title_str = format_mod_hotkey_title_with_prefix(mod_prefix, hk);
        let cstr = mod_hotkey_cstr(hk.id, &title_str);
        let title = mod_hotkey_title_hash(hk.id);
        let desc = mod_text_hash(&format_mod_hotkey_desc(hk));
        tab().rows.push(ModHotkeyRowState {
            action_id: hk.id,
            mod_prefix: mod_prefix.map(str::to_owned),
            current_cstr: cstr,
            known_cstrs: vec![cstr],
        });
        push(sec, action_item(title, desc, mod_hotkey_action_hash(hk.id), None));
    };

    let mut view = tab().view.clone();
    if let ModsView::Mod(ref target_id) = view
        && !sections.iter().any(|s| s.mod_id == *target_id)
    {
        view = ModsView::Root;
        tab().view = ModsView::Root;
    }

    match view {
        ModsView::Root => {
            let conflict_count: usize = sections
                .iter()
                .flat_map(|s| s.hotkeys.iter())
                .filter(|hk| !hk.conflicts.is_empty())
                .count();
            let sec_conflicts = get_sec(mod_text_hash(mod_label("Conflicts")), 1000);
            if conflict_count > 0 {
                let title = mod_text_hash(&format!("{} ({conflict_count})", mod_label("Conflicts")));
                let desc = mod_text_hash(&if chinese() {
                    format!("检测到 {conflict_count} 个快捷键冲突。\n选择此项可查看并解决冲突。")
                } else {
                    format!(
                        "{conflict_count} conflicting hotkey(s) detected.\nSelect to view and fix only conflicting hotkeys."
                    )
                });
                push(sec_conflicts, action_item(title, desc, ACT_MOD_NAV_CONFLICTS, None));
            } else {
                let title = mod_text_hash(mod_label("Conflicts  —  None"));
                let desc = mod_text_hash(mod_label("No hotkey conflicts detected."));
                push(sec_conflicts, action_item(title, desc, 0, Some(desc)));
            }

            let sec_mods = get_sec(mod_text_hash(mod_label("Mods")), 900);
            tab().order = sections.iter().map(|s| s.mod_id.clone()).collect();
            for (idx, section) in sections.iter().enumerate() {
                let title = mod_text_hash(mod_label(&section.mod_name));
                let mod_conflicts = section
                    .hotkeys
                    .iter()
                    .filter(|hk| !hk.conflicts.is_empty())
                    .count();
                let mut desc_parts = Vec::new();
                desc_parts.push(if chinese() {
                    format!("{} 个快捷键，{} 项设置。", section.hotkeys.len(), section.configs.len())
                } else {
                    format!(
                        "{} hotkey(s), {} setting(s).",
                        section.hotkeys.len(),
                        section.configs.len()
                    )
                });
                if mod_conflicts > 0 {
                    desc_parts.push(if chinese() {
                        format!("{mod_conflicts} 个快捷键冲突。")
                    } else {
                        format!("{mod_conflicts} hotkey conflict(s).")
                    });
                }
                desc_parts.push(mod_label("Select to configure this mod.").to_owned());
                let desc = mod_text_hash(&desc_parts.join("\n"));
                push(sec_mods, action_item(title, desc, mod_nav_open_hash(idx), None));
            }
        }
        ModsView::Conflicts => {
            let sec = get_sec(mod_text_hash(mod_label("Hotkey Conflicts")), 1000);
            let back_title = mod_text_hash(mod_label("Back to Mods"));
            let back_desc = mod_text_hash(mod_label("Return to the Mods list (or press Esc / B)."));
            push(sec, action_item(back_title, back_desc, ACT_MOD_NAV_BACK, None));

            let mut conflicting: Vec<(String, &ModHotkeyRow)> = sections
                .iter()
                .flat_map(|s| {
                    s.hotkeys
                        .iter()
                        .filter(|hk| !hk.conflicts.is_empty())
                        .map(|hk| (s.mod_name.clone(), hk))
                })
                .collect();
            conflicting.sort_by(|(mod_a, a), (mod_b, b)| {
                a.combined_display
                    .cmp(&b.combined_display)
                    .then_with(|| mod_a.cmp(mod_b))
                    .then_with(|| a.label.cmp(&b.label))
            });
            if conflicting.is_empty() {
                let empty_title = mod_text_hash(mod_label("No hotkey conflicts"));
                let empty_desc = mod_text_hash(mod_label("All mod hotkeys are conflict-free."));
                push(sec, action_item(empty_title, empty_desc, 0, Some(empty_desc)));
            } else {
                for (mod_name, hk) in conflicting {
                    push_hotkey_row(sec, Some(&mod_name), hk);
                }
            }
        }
        ModsView::Mod(target_id) => {
            if let Some(section) = sections.into_iter().find(|s| s.mod_id == target_id) {
                let sec_head = get_sec(mod_text_hash(mod_label(&section.mod_name)), 1000);
                let back_title = mod_text_hash(mod_label("Back to Mods"));
                let back_desc = mod_text_hash(mod_label("Return to the Mods list (or press Esc / B)."));
                push(sec_head, action_item(back_title, back_desc, ACT_MOD_NAV_BACK, None));

                if !section.hotkeys.is_empty() {
                    let sec_hk = get_sec(mod_text_hash(mod_label("Hotkeys")), 950);
                    for hk in &section.hotkeys {
                        push_hotkey_row(sec_hk, None, hk);
                    }
                }

                if !section.configs.is_empty() {
                    let sec_cfg = get_sec(mod_text_hash(mod_label("Settings")), 900);
                    for cfg in section.configs {
                        let title = mod_text_hash(mod_label(&cfg.label));
                        let desc = mod_text_hash(mod_label(&cfg.description));
                        let sid = SID_MOD_CONFIG_BASE + cfg.id;
                        let item = match cfg.kind {
                            ConfigKind::Bool { value, .. } => bool_item(title, desc, Source::Mod(sid), value, None),
                            ConfigKind::Int { value, min, max, step, .. } => {
                                let min = clamp_i64_to_i32(min);
                                let max = clamp_i64_to_i32(max).max(min);
                                let val = clamp_i64_to_i32(value).clamp(min, max);
                                let step = clamp_i64_to_i32(step).max(1);
                                int_item(title, desc, Source::Mod(sid), [val, min, max, step], None)
                            }
                            ConfigKind::Float { value, min, max, step, .. } => {
                                let min = min as f32;
                                let max = (max as f32).max(min);
                                let val = (value as f32).clamp(min, max);
                                let step = (step as f32).max(1e-4);
                                float_item(title, desc, Source::Mod(sid), [val, min, max, step], None)
                            }
                            ConfigKind::Choice { value, options, .. } => {
                                let last = options.len().saturating_sub(1) as i32;
                                let val = (value as i32).clamp(0, last);
                                tab().choices.insert(sid, options.iter().map(|opt| intern(mod_label(opt))).collect());
                                int_item(title, desc, Source::Mod(sid), [val, 0, last, 1], None)
                            }
                            ConfigKind::Button => action_item(title, desc, mod_button_action_hash(cfg.id), None),
                        };
                        push(sec_cfg, item);
                    }
                }
            }
        }
    }
}
