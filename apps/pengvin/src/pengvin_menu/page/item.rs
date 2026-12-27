use super::*;
use super::accept::ACT_RUN_BENCHMARK;
use super::tabs::{self, Kind, Setting, Then};
use crate::pengvin_menu::shared;
use pengvin_game::resolution::Upscaler;
use pengvin_runtime::mods::ConfigKind;

const FN_GET_OR_CREATE_SEC_RVA: usize = 0x239e120;
const FN_GROW_PTR_ARRAY_RVA: usize = 0x22be480;

const FN_PUSH_BOOL_RVA: usize = 0x239eee0;
const FN_PUSH_INT_RVA: usize = 0x23a38e0;
const FN_PUSH_FLOAT_RVA: usize = 0x23a3fa0;

const FN_BASE_QI_RVA: usize = 0x239ef20;
const FN_REG_QI_RVA: usize = 0x23a34a0;
const FN_REG_IS_TYPE_RVA: usize = 0x23a34d0;
const FN_REG_GET_TYPE_RVA: usize = 0x23a3510;
const FN_REG_S05_RVA: usize = 0x23a3530;
const FN_REG_S06_RVA: usize = 0x22fbba0;

const FN_BASE_IS_TYPE_RVA: usize = 0x239ee10;
const FN_BASE_GET_TYPE_RVA: usize = 0x239ee40;
const FN_BASE_S05_RVA: usize = 0x018ab70;
const FN_BASE_S06_RVA: usize = 0x224d620;
const FN_RET_VOID_RVA: usize = 0x0004380;

const FN_PAR_BOOL_RVA: usize = 0x2381810;
const FN_PAR_FLOAT_RVA: usize = 0x23818e0;
const FN_PAR_INT32_RVA: usize = 0x2381c20;
const FN_PAR_ACTION_RVA: usize = 0x239f9b0;

const FN_VT08_S1_RVA: usize = 0x239eca0;
const FN_VT08_S2_RVA: usize = 0x0426320;
const FN_VT08_S3_RVA: usize = 0x001cef0;
const FN_VT08_S4_RVA: usize = 0x239ecb0;

const FN_VT10_S1_RVA: usize = 0x239eb80;
const FN_VT10_S2_RVA: usize = 0x2221120;
const FN_VT10_S3_RVA: usize = 0x239eb90;
const FN_VT10_S4_RVA: usize = 0x2221120;
const FN_VT10_S5_RVA: usize = 0x0004810;
const FN_VT10_S6_RVA: usize = 0x0004380;
const FN_VT10_S7_RVA: usize = 0x0004810;

/// The title sorts a section's rows by priority, descending.
const FIRST_PRIORITY: u32 = 1000;

const TPL_BOOL: u32 = 0x21fd55a2;
const TPL_FLOAT: u32 = 0x80f3187a;
const TPL_INT: u32 = 0xe87016bd;
const TPL_ACTION: u32 = 0x19dc391b;

const FMT_BOOL_ON_OFF: u32 = 0x471b54f1;
const FMT_FLOAT_STD: u32 = 0x0d2a5170;

const PROP_ENABLED_VIS: u32 = 0x769b5cd3;
const PROP_ENABLED: u32 = 0x654f7df1;
const PROP_VALUE: u32 = 0xf4e53011;
const PROP_VAL_MINUS_MIN: u32 = 0x3dbcf2f4;
const PROP_MAX_MINUS_MIN: u32 = 0x3790f4f2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ItemKind {
    Bool,
    Float,
    Int,
    Action,
}

static mut VT_BASE_08: [usize; 5] = [0; 5];
static mut VT_BASE_10: [usize; 8] = [0; 8];
static mut VT_BOOL_MAIN: [usize; 10] = [0; 10];
static mut VT_BOOL_OBS: [usize; 2] = [0; 2];
static mut VT_FLOAT_MAIN: [usize; 10] = [0; 10];
static mut VT_FLOAT_OBS: [usize; 2] = [0; 2];
static mut VT_INT_MAIN: [usize; 10] = [0; 10];
static mut VT_INT_OBS: [usize; 2] = [0; 2];
static mut VT_ACTION_MAIN: [usize; 10] = [0; 10];

#[repr(C)]
struct SectionKey {
    hash: u32,
    sort_order: u32,
}

#[repr(C)]
pub(super) struct SectionVec {
    cap: u32,
    count: u32,
    items: *mut *mut u8,
    title_hash: u32,
    sort_order: u32,
    has_visible: u8,
    _pad: [u8; 7],
}

#[repr(C)]
pub(super) struct PengItemHeader {
    vt0: *const usize,                  // +0x00
    vt08: *const usize,                 // +0x08
    vt10: *const usize,                 // +0x10
    pub(super) priority: u32,           // +0x18
    pub(super) title_hash: u32,         // +0x1c
    pub(super) desc_hash: u32,          // +0x20
    pub(super) preview_hash: u32,       // +0x24
    pub(super) disabled_hash: u32,      // +0x28
    pub(super) action_hash: u32,        // +0x2c
    extra_hash: u32,                    // +0x30
    pub(super) template_hash: u32,      // +0x34
    pub(super) state: u8,               // +0x38 (0=normal, 1=disabled/greyed out, 2=hidden)
    cached_vis: u8,                     // +0x39
    cached_enabled: u8,                 // +0x3a
    _pad3b: [u8; 5],                    // +0x3b..0x40
    /// +0x40..0x58: the native setting row's binding pointers, copied in by its constructor.
    /// visitor at `game+0x239b8d0`, taken when SettingsVM+0x370 is set, as it was from the pause
    /// menu): they must stay zero here. A setting ID at +0x40 crashed opening the page (read at `1 + 8`).
    _native40: [u64; 3],
    format_hash: u32,                   // +0x58
    _pad5c: u32,                        // +0x5c
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct FwuiPath {
    ptr: *const u32,
    len: usize,
    data: [u32; 48],
    count: i32,
    _pad: u32,
}

impl Default for FwuiPath {
    fn default() -> Self {
        Self { ptr: std::ptr::null(), len: 0, data: [0; 48], count: 0, _pad: 0 }
    }
}

unsafe fn copy_fwui_path(src_addr: usize, dst: &mut FwuiPath) -> bool {
    if src_addr < 0x10000 {
        return false;
    }
    if src_addr == (dst as *const FwuiPath) as usize {
        dst.ptr = dst.data.as_ptr();
        return true;
    }
    let src = unsafe { &*(src_addr as *const FwuiPath) };
    let n = src.len.min(48);
    dst.data = [0; 48];
    if n > 0 && !src.ptr.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(src.ptr, dst.data.as_mut_ptr(), n); }
    }
    dst.len = n;
    dst.count = n as i32;
    dst.ptr = dst.data.as_ptr();
    true
}

#[derive(Clone, Copy)]
pub(super) enum Source {
    Fixed(&'static Setting),
    Mod(u32),
    Graphics(u32),
    /// The Saves tab's Playthrough row.
    Playthrough,
}

impl Source {
    fn id(self) -> u32 {
        match self {
            Self::Fixed(setting) => setting.sid(),
            Self::Mod(sid) | Self::Graphics(sid) => sid,
            Self::Playthrough => save_names::SID_PLAYTHROUGH,
        }
    }
}

#[repr(C)]
pub(super) struct SettingItem<T, const PAD: usize = 0> {
    pub(super) hdr: PengItemHeader,
    vt60: *const usize,
    pub(super) value: T,
    pub(super) min: T,
    pub(super) max: T,
    step: T,
    val_minus_min: T,
    max_minus_min: T,
    _pad: [u8; PAD],
    pub(super) has_path: u8,
    _path_pad: [u8; 7],
    saved_path: FwuiPath,
    source: Source,
}

pub(super) type PengBoolItem = SettingItem<u8, 2>;
pub(super) type PengFloatItem = SettingItem<f32>;
pub(super) type PengIntItem = SettingItem<i32>;

#[repr(C)]
pub(super) struct PengActionItem {
    pub(super) hdr: PengItemHeader,
}

const _: () = {
    assert!(std::mem::size_of::<PengItemHeader>() == 0x60);
    assert!(std::mem::offset_of!(PengItemHeader, _native40) == 0x40);
    assert!(std::mem::offset_of!(PengBoolItem, vt60) == 0x60);
    assert!(std::mem::offset_of!(PengBoolItem, value) == 0x68);
    assert!(std::mem::offset_of!(PengFloatItem, vt60) == 0x60);
    assert!(std::mem::offset_of!(PengFloatItem, value) == 0x68);
    assert!(std::mem::offset_of!(PengIntItem, vt60) == 0x60);
    assert!(std::mem::offset_of!(PengIntItem, value) == 0x68);
    assert!(std::mem::offset_of!(PengBoolItem, saved_path) == 0x78);
    assert!(std::mem::offset_of!(PengFloatItem, saved_path) == 0x88);
    assert!(std::mem::offset_of!(PengIntItem, saved_path) == 0x88);
};

#[inline]
unsafe fn push_bool(cached: *mut u8, val: u8, path: usize, prop_hash: u32) {
    let base = GAME_BASE.load(Ordering::Relaxed);
    let f: extern "win64" fn(*mut u8, u8, usize, u32) =
        unsafe { std::mem::transmute(base + FN_PUSH_BOOL_RVA) };
    f(cached, val, path, prop_hash);
}

#[inline]
unsafe fn push_int(cached: *mut i32, val: i32, path: usize, prop_hash: u32) {
    let base = GAME_BASE.load(Ordering::Relaxed);
    let f: extern "win64" fn(*mut i32, i32, usize, u32) =
        unsafe { std::mem::transmute(base + FN_PUSH_INT_RVA) };
    f(cached, val, path, prop_hash);
}

#[inline]
unsafe fn push_float(cached: *mut f32, val: f32, path: usize, prop_hash: u32) {
    let base = GAME_BASE.load(Ordering::Relaxed);
    let f: extern "win64" fn(*mut f32, f32, usize, u32) =
        unsafe { std::mem::transmute(base + FN_PUSH_FLOAT_RVA) };
    f(cached, val, path, prop_hash);
}

unsafe extern "win64" fn noop_dtor(this: usize, _flags: u32) -> usize { this }
unsafe extern "win64" fn noop_sync(_this: usize) {}

pub(super) unsafe extern "win64" fn eval_visibility(this: *mut PengItemHeader) -> u8 {
    let st = unsafe { (*this).state };
    u8::from(st != 2)
}

unsafe extern "win64" fn drop_item<T>(this: *mut T, flags: u32) -> *mut T {
    if flags & 1 != 0 && !this.is_null() {
        unsafe { drop(Box::from_raw(this)) };
    }
    this
}

/// Where a value row keeps the widget path it pushes to; action rows push none.
unsafe fn binding<'a>(ptr: usize, kind: ItemKind) -> Option<(&'a mut u8, &'a mut FwuiPath)> {
    unsafe {
        match kind {
            ItemKind::Bool => {
                let item = &mut *(ptr as *mut PengBoolItem);
                Some((&mut item.has_path, &mut item.saved_path))
            }
            ItemKind::Float => {
                let item = &mut *(ptr as *mut PengFloatItem);
                Some((&mut item.has_path, &mut item.saved_path))
            }
            ItemKind::Int => {
                let item = &mut *(ptr as *mut PengIntItem);
                Some((&mut item.has_path, &mut item.saved_path))
            }
            ItemKind::Action => None,
        }
    }
}

/// Widgets are recycled, so a binding takes its path from any other row, which then pushes nothing; true when new.
unsafe fn claim_path(items: &[(u32, usize, ItemKind)], owner: usize, kind: ItemKind, src: usize) -> bool {
    unsafe {
        let Some((has_path, path)) = binding(owner, kind) else { return false };
        let before = (*has_path != 0).then_some((path.data, path.len));
        if !copy_fwui_path(src, path) {
            return false;
        }
        *has_path = 1;
        if before == Some((path.data, path.len)) {
            return false;
        }
        for &(_, other, kind) in items {
            if other != owner
                && path.len > 0
                && let Some((has_other, taken)) = binding(other, kind)
                && *has_other != 0
                && (taken.data, taken.len) == (path.data, path.len)
            {
                *has_other = 0;
            }
        }
        true
    }
}

unsafe fn bind_row(owner: usize, kind: ItemKind, path: usize) {
    let items = ACTIVE_TAB_ITEMS.lock().map(|v| v.clone()).unwrap_or_default();
    if unsafe { claim_path(&items, owner, kind, path) } {
        REPOLL_IN.store(2 * REPOLL_PASS_UPDATES, Ordering::Release);
    }
}

fn menu_label(bytes: &'static [u8]) -> Option<&'static str> {
    std::ffi::CStr::from_bytes_with_nul(bytes).ok()?.to_str().ok()
}

impl<T: Copy, const PAD: usize> SettingItem<T, PAD> {
    fn log_change(&self, value: impl std::fmt::Display) {
        let name = own_text(self.hdr.title_hash).and_then(menu_label).unwrap_or("Setting");
        crate::pengvin_menu::log(&format!("[PengVIn] Setting changed: {name} = {value}"));
    }

    unsafe fn show(&mut self, val: T, path: usize, push: unsafe fn(*mut T, T, usize, u32), diff: fn(T, T) -> T, max: fn(T, T) -> T) {
        let enabled = u8::from(self.hdr.state != 1);
        unsafe {
            push_bool(&mut self.hdr.cached_enabled, enabled, path, PROP_ENABLED);
            push_bool(&mut self.hdr.cached_vis, enabled, path, PROP_ENABLED_VIS);
            push(&mut self.value, val, path, PROP_VALUE);
            push(&mut self.val_minus_min, diff(self.value, self.min), path, PROP_VAL_MINUS_MIN);
            push(&mut self.max_minus_min, diff(max(self.max, self.value), self.min), path, PROP_MAX_MINUS_MIN);
        }
    }

    unsafe fn changed(&mut self, diff: T, push: unsafe fn(*mut T, T, usize, u32)) {
        if self.has_path != 0 {
            self.saved_path.ptr = self.saved_path.data.as_ptr();
            unsafe { push(&mut self.val_minus_min, diff, (&raw const self.saved_path) as usize, PROP_VAL_MINUS_MIN) };
        }
    }

    fn create(
        hdr: PengItemHeader,
        observer: *const [usize; 2],
        source: Source,
        [value, min, max, step]: [T; 4],
        offset: fn(T, T) -> T,
    ) -> *mut u8 {
        Box::into_raw(Box::new(Self {
            hdr,
            vt60: observer.cast(),
            value, min, max, step,
            val_minus_min: offset(value, min),
            max_minus_min: offset(max, min),
            _pad: [0; PAD],
            has_path: 0,
            _path_pad: [0; 7],
            saved_path: FwuiPath::default(),
            source,
        })).cast()
    }
}

unsafe extern "win64" fn push_binding_bool(this: *mut PengBoolItem, path: usize) {
    unsafe {
        bind_row(this as usize, ItemKind::Bool, path);
        let item = &mut *this;
        let value = match item.source {
            Source::Fixed(setting) => setting.on(),
            Source::Mod(sid) => match mods::mod_config_kind(sid) {
                Some(ConfigKind::Bool { value, .. }) => Some(value),
                _ => None,
            },
            Source::Graphics(sid) => graphics::row(sid).and_then(|row| row.on),
            Source::Playthrough => None,
        };
        item.show(value.map_or(item.value, u8::from), path, push_bool, |x, y| u8::from(x != y), u8::max);
    }
}

unsafe extern "win64" fn push_binding_float(this: *mut PengFloatItem, path: usize) {
    unsafe {
        bind_row(this as usize, ItemKind::Float, path);
        let item = &mut *this;
        let value = match item.source {
            Source::Fixed(setting) => setting.amount(),
            Source::Mod(sid) => match mods::mod_config_kind(sid) {
                Some(ConfigKind::Float { value, .. }) => Some(value as f32),
                _ => None,
            },
            Source::Graphics(_) | Source::Playthrough => None,
        };
        item.show(value.unwrap_or(item.value), path, push_float, |x, y| x - y, f32::max);
    }
}

unsafe extern "win64" fn push_binding_int(this: *mut PengIntItem, path: usize) {
    unsafe {
        bind_row(this as usize, ItemKind::Int, path);
        let item = &mut *this;
        let value = match item.source {
            Source::Fixed(setting) => {
                if let Some(last) = setting.live_last() {
                    item.max = last;
                }
                setting.row()
            }
            Source::Graphics(sid) => graphics::row(sid).map(|row| {
                item.max = row.labels.len() as i32 - 1;
                row.selected as i32
            }),
            Source::Mod(sid) => match mods::mod_config_kind(sid) {
                Some(ConfigKind::Int { value, .. }) => Some(mods::clamp_i64_to_i32(value)),
                Some(ConfigKind::Choice { value, .. }) => Some(value as i32),
                _ => None,
            },
            Source::Playthrough => Some(save_names::shown_index()),
        };
        item.show(value.unwrap_or(item.value).clamp(item.min, item.max), path, push_int, i32::saturating_sub, i32::max);
    }
}

unsafe extern "win64" fn push_binding_action(this: *mut PengActionItem, path: usize) {
    unsafe {
        let item = &mut *this;
        let en = u8::from(item.hdr.state != 1);
        push_bool(&mut item.hdr.cached_vis, en, path, PROP_ENABLED_VIS);
        push_bool(&mut item.hdr.cached_enabled, en, path, PROP_ENABLED);
    }
}

fn follow(setting: &Setting) {
    if setting.note.is_some() {
        PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
    }
    match setting.after {
        Then::Nothing => {}
        Then::Dependents => sync_dependent_rows_in_place(),
        Then::Rebuild => PENDING_UI_REFRESH.store(true, Ordering::SeqCst),
    }
}

unsafe extern "win64" fn on_changed_bool(obs_at_60: usize) {
    let item = unsafe { &mut *(obs_at_60.wrapping_sub(0x60) as *mut PengBoolItem) };
    if !is_active() || item.hdr.state == 1 {
        return;
    }
    let v = item.value != 0;
    unsafe { item.changed(u8::from(item.value != item.min), push_bool) };
    let setting = if let Source::Fixed(row) = item.source { Some(row) } else { None };
    if let Source::Mod(sid) = item.source {
        if let Some(runtime) = pengvin_runtime::mods::live() {
            runtime.set_config_bool(mods::mod_config_id(sid), v);
        }
    } else if let Source::Graphics(sid) = item.source {
        edit_row(sid, || graphics::switch(sid, v));
    } else if let Some(setting) = setting {
        setting.set_on(v);
    }
    item.log_change(if v { "ON" } else { "OFF" });
    if let Some(setting) = setting {
        follow(setting);
    }
}

unsafe extern "win64" fn on_changed_float(obs_at_60: usize) {
    let item = unsafe { &mut *(obs_at_60.wrapping_sub(0x60) as *mut PengFloatItem) };
    if !is_active() || item.hdr.state == 1 {
        return;
    }
    let v = item.value;
    unsafe { item.changed(v - item.min, push_float) };
    let setting = if let Source::Fixed(row) = item.source { Some(row) } else { None };
    if let Source::Mod(sid) = item.source {
        if let Some(runtime) = pengvin_runtime::mods::live() {
            runtime.set_config_float(mods::mod_config_id(sid), f64::from(v));
        }
    } else if let Some(setting) = setting {
        setting.set_amount(v);
    }
    if setting.is_some_and(|setting| matches!(setting.kind, Kind::Rate(_))) {
        item.log_change(shared::rate_name(draft::frame_rate_interval()));
    } else {
        item.log_change(format_args!("{v:.2}"));
    }
    if let Some(setting) = setting {
        follow(setting);
    }
}

unsafe extern "win64" fn on_changed_int(obs_at_60: usize) {
    let item = unsafe { &mut *(obs_at_60.wrapping_sub(0x60) as *mut PengIntItem) };
    if !is_active() || item.hdr.state == 1 {
        return;
    }
    let v = item.value.clamp(item.min, item.max);
    unsafe { item.changed(v.saturating_sub(item.min), push_int) };
    if let Source::Playthrough = item.source {
        save_names::pick(v);
    } else if let Source::Mod(sid) = item.source {
        let id = mods::mod_config_id(sid);
        if let Some(runtime) = pengvin_runtime::mods::live() {
            runtime.set_config_row(id, v);
        }
        crate::pengvin_menu::log(&format!("[PengVIn] Mod setting changed: id={id} = {v}"));
    } else if let Source::Graphics(sid) = item.source {
        edit_row(sid, || graphics::choose(sid, v as usize));
        if let Some(row) = graphics::row(sid) {
            let (at, last) = (row.selected as i32, row.labels.len() as i32 - 1);
            if (at, last) != (item.value, item.max) {
                item.max = last;
                if item.has_path != 0 {
                    let path_ptr = (&item.saved_path as *const FwuiPath) as usize;
                    unsafe {
                        push_int(&mut item.value, at, path_ptr, PROP_VALUE);
                        push_int(&mut item.val_minus_min, at.saturating_sub(item.min), path_ptr, PROP_VAL_MINUS_MIN);
                        push_int(&mut item.max_minus_min, last.saturating_sub(item.min), path_ptr, PROP_MAX_MINUS_MIN);
                    }
                } else {
                    item.value = at;
                }
            }
            let label = row.labels.get(row.selected).map_or("", String::as_str);
            crate::pengvin_menu::log(&format!("[PengVIn] Setting changed: {} = {label}", row.title));
        }
    } else if let Source::Fixed(setting) = item.source {
        setting.set_row(v);
        match setting.label(v as usize).and_then(menu_label) {
            Some(label) => item.log_change(label),
            None => item.log_change(v),
        }
        follow(setting);
    }
}

#[allow(clippy::too_many_arguments)]
fn make_header(
    vt0: *const usize,
    title_hash: u32,
    desc_hash: u32,
    preview_hash: u32,
    blocked: Option<u32>,
    template_hash: u32,
    format_hash: u32,
) -> PengItemHeader {
    let disabled = blocked.is_some();
    PengItemHeader {
        vt0,
        vt08: (&raw const VT_BASE_08) as *const usize,
        vt10: (&raw const VT_BASE_10) as *const usize,
        priority: 0,
        title_hash,
        desc_hash,
        preview_hash,
        disabled_hash: blocked.unwrap_or_default(),
        action_hash: 0,
        extra_hash: 0,
        template_hash,
        state: u8::from(disabled),
        cached_vis: u8::from(!disabled),
        cached_enabled: u8::from(!disabled),
        _pad3b: [0; 5],
        _native40: [0; 3],
        format_hash,
        _pad5c: 0,
    }
}

pub(super) fn bool_item(title: u32, desc: u32, source: Source, on: bool, blocked: Option<u32>) -> *mut u8 {
    let header = make_header((&raw const VT_BOOL_MAIN).cast(), title, desc, 0, blocked, TPL_BOOL, FMT_BOOL_ON_OFF);
    PengBoolItem::create(header, &raw const VT_BOOL_OBS, source, [on.into(), 0, 1, 1], u8::saturating_sub)
}

pub(super) fn float_item(title: u32, desc: u32, source: Source, range: [f32; 4], blocked: Option<u32>) -> *mut u8 {
    let header = make_header((&raw const VT_FLOAT_MAIN).cast(), title, desc, 0, blocked, TPL_FLOAT, FMT_FLOAT_STD);
    PengFloatItem::create(header, &raw const VT_FLOAT_OBS, source, range, |a, b| a - b)
}

pub(super) fn int_item(title: u32, desc: u32, source: Source, range: [i32; 4], blocked: Option<u32>) -> *mut u8 {
    let header = make_header((&raw const VT_INT_MAIN).cast(), title, desc, 0, blocked, TPL_INT, 0);
    PengIntItem::create(header, &raw const VT_INT_OBS, source, range, i32::saturating_sub)
}

pub(super) fn action_item(
    title: u32,
    desc: u32,
    action_hash: u32,
    disabled_reason: Option<u32>,
) -> *mut u8 {
    let preview_hash = if action_hash == ACT_RUN_BENCHMARK {
        0
    } else {
        action_hash
    };
    let mut hdr = make_header(
        (&raw const VT_ACTION_MAIN) as *const usize,
        title,
        desc,
        preview_hash,
        disabled_reason,
        TPL_ACTION,
        0,
    );
    if disabled_reason.is_none() {
        hdr.action_hash = action_hash;
    }
    Box::into_raw(Box::new(PengActionItem { hdr })) as *mut u8
}

/// Why a graphics row is greyed out: a `--set` pins it, or it is the render scale and the upscaler in use is not
/// the one that reads it.
fn graphics_lock(sid: u32, pinned: bool) -> Option<u32> {
    if pinned {
        return Some(H_DIS_PINNED);
    }
    (graphics::listed_sid("display.render_scale") == Some(sid))
        .then(|| (draft::upscaler_backend() != Upscaler::Title as i32).then_some(H_DIS_NEED_TAAU))
        .flatten()
}

/// A graphics row is a switch or a stepper over its list; a locked one is greyed out, the footer naming why.
pub(super) fn graphics_item(sid: u32, row: &MenuRow) -> *mut u8 {
    let index = sid - FIRST_SID;
    let last = row.labels.len() as i32 - 1;
    let desc = graphics_desc(sid, row.selected);
    if let Some(on) = row.on {
        return bool_item(H_GFX_TITLE + index, desc, Source::Graphics(sid), on, graphics_lock(sid, row.pinned));
    }
    let header = make_header(
        (&raw const VT_INT_MAIN).cast(), H_GFX_TITLE + index, desc, 0, graphics_lock(sid, row.pinned), TPL_INT, 0,
    );
    PengIntItem::create(header, &raw const VT_INT_OBS, Source::Graphics(sid), [row.selected as i32, 0, last, 1], i32::saturating_sub)
}

pub(super) unsafe fn section(base: usize, items: usize, hash: u32, sort_order: u32) -> *mut SectionVec {
    unsafe {
        let get_sec: extern "win64" fn(usize, *const SectionKey) -> *mut SectionVec =
            std::mem::transmute(base + FN_GET_OR_CREATE_SEC_RVA);
        get_sec(items, &SectionKey { hash, sort_order })
    }
}

pub(super) unsafe fn push_item_to_section(base: usize, sec: *mut SectionVec, item: *mut u8) {
    unsafe {
        if !item.is_null() {
            let hdr = &*(item as *const PengItemHeader);
            let (kind, sid) = if hdr.template_hash == TPL_BOOL {
                (ItemKind::Bool, (*(item as *const PengBoolItem)).source.id())
            } else if hdr.template_hash == TPL_FLOAT {
                (ItemKind::Float, (*(item as *const PengFloatItem)).source.id())
            } else if hdr.template_hash == TPL_INT {
                (ItemKind::Int, (*(item as *const PengIntItem)).source.id())
            } else {
                (ItemKind::Action, 0)
            };
            if let Ok(mut list) = ACTIVE_TAB_ITEMS.lock() {
                list.push((sid, item as usize, kind));
            }
            if let Some(title) = own_text(hdr.title_hash) {
                let relabelled = kind == ItemKind::Int || tabs::find(sid).is_some_and(Setting::relabels);
                rows::note_title(title, relabelled.then_some(sid));
            }
            // Push order is display order, which the focused row index into `ACTIVE_TAB_ITEMS` relies on.
            (*item.cast::<PengItemHeader>()).priority = FIRST_PRIORITY - (*sec).count;
        }
        let s = &mut *sec;
        if s.count >= s.cap {
            let add = if s.count >= 2 { s.count >> 1 } else { 1 };
            let new_cap = s.count + add;
            let grow: extern "win64" fn(*mut SectionVec, u32) =
                std::mem::transmute(base + FN_GROW_PTR_ARRAY_RVA);
            grow(sec, new_cap);
        }
        let idx = s.count as usize;
        s.count += 1;
        if !s.items.is_null() {
            *s.items.add(idx) = item;
        }
    }
}

pub(super) unsafe fn push_item_in_place(ptr: usize, kind: ItemKind) {
    if ptr < 0x10000 {
        return;
    }
    unsafe {
        let Some((has_path, path)) = binding(ptr, kind) else { return };
        if *has_path == 0 {
            return;
        }
        path.ptr = path.data.as_ptr();
        let path_ptr = (path as *const FwuiPath) as usize;
        match kind {
            ItemKind::Bool => push_binding_bool(ptr as *mut PengBoolItem, path_ptr),
            ItemKind::Float => push_binding_float(ptr as *mut PengFloatItem, path_ptr),
            ItemKind::Int => push_binding_int(ptr as *mut PengIntItem, path_ptr),
            ItemKind::Action => {}
        }
    }
}

pub(super) fn sync_dependent_rows_in_place() {
    let items = ACTIVE_TAB_ITEMS.lock().map(|v| v.clone()).unwrap_or_default();
    let render_scale = graphics::listed_sid("display.render_scale");
    for (sid, ptr, kind) in items {
        if ptr < 0x10000 || kind == ItemKind::Action {
            continue;
        }
        if render_scale == Some(sid) {
            if let Some(row) = graphics::row(sid) {
                let blocked = graphics_lock(sid, row.pinned);
                unsafe {
                    let header = &mut *(ptr as *mut PengItemHeader);
                    header.state = u8::from(blocked.is_some());
                    header.disabled_hash = blocked.unwrap_or_default();
                    push_item_in_place(ptr, kind);
                }
            }
            continue;
        }
        let Some(setting) = tabs::find(sid).filter(|setting| setting.follows()) else { continue };
        unsafe {
            let header = &mut *(ptr as *mut PengItemHeader);
            let blocked = setting.blocked();
            header.state = u8::from(blocked.is_some());
            header.disabled_hash = blocked.unwrap_or_default();
            if kind == ItemKind::Int
                && let Some(last) = setting.live_last()
            {
                let item = &mut *(ptr as *mut PengIntItem);
                item.max = last;
                if item.has_path != 0 {
                    item.value = setting.row().unwrap_or(item.value).min(last).wrapping_add(1);
                    item.val_minus_min = item.value;
                    item.max_minus_min = last.wrapping_add(1);
                }
            }
            push_item_in_place(ptr, kind);
        }
    }
}

pub(super) unsafe fn repoll_active_tab_steppers() {
    rows::resolve_pending_title_rows();
    let snapshot: Vec<(u32, usize, ItemKind)> = ACTIVE_TAB_ITEMS
        .lock()
        .map(|v| v.clone())
        .unwrap_or_default();
    let mut repolled = 0usize;
    for (_sid, ptr, kind) in snapshot {
        if kind != ItemKind::Int || ptr < 0x10000 {
            continue;
        }
        unsafe {
            let item = &mut *(ptr as *mut PengIntItem);
            if item.has_path != 0 {
                item.saved_path.ptr = item.saved_path.data.as_ptr();
                let path_ptr = (&item.saved_path as *const FwuiPath) as usize;
                // Force a real value diff so the title's binding re-runs `fwuiText::ApplyText`.
                item.value = item.value.wrapping_add(1);
                item.val_minus_min = item.val_minus_min.wrapping_add(1);
                push_binding_int(ptr as *mut PengIntItem, path_ptr);
                repolled += 1;
            }
        }
    }
    if repolled > 0 {
        let mapped = rows::ROW_SID_MAP.lock().map(|m| m.len()).unwrap_or(0);
        let titles = rows::ROW_TITLE_NODES.lock().map(|t| t.len()).unwrap_or(0);
        crate::pengvin_menu::log(&format!(
            "[PengVIn] repolled {repolled} stepper(s) on tab={:#x} (titles={titles}, rows={mapped})",
            ACTIVE_TAB_ID.load(Ordering::Relaxed)
        ));
    }
}

pub(super) unsafe fn install_vtables(base: usize) {
    unsafe {
        VT_BASE_08 = [
            noop_dtor as *const () as usize,
            base + FN_VT08_S1_RVA,
            base + FN_VT08_S2_RVA,
            base + FN_VT08_S3_RVA,
            base + FN_VT08_S4_RVA,
        ];
        VT_BASE_10 = [
            noop_dtor as *const () as usize,
            base + FN_VT10_S1_RVA,
            base + FN_VT10_S2_RVA,
            base + FN_VT10_S3_RVA,
            base + FN_VT10_S4_RVA,
            base + FN_VT10_S5_RVA,
            base + FN_VT10_S6_RVA,
            base + FN_VT10_S7_RVA,
        ];

        let setting = |drop, parent, bind| [
            drop,
            base + FN_REG_QI_RVA,
            base + parent,
            base + FN_REG_IS_TYPE_RVA,
            base + FN_REG_GET_TYPE_RVA,
            base + FN_REG_S05_RVA,
            base + FN_REG_S06_RVA,
            noop_sync as *const () as usize,
            eval_visibility as *const () as usize,
            bind,
        ];
        VT_BOOL_MAIN = setting(
            drop_item::<PengBoolItem> as *const () as usize,
            FN_PAR_BOOL_RVA,
            push_binding_bool as *const () as usize,
        );
        VT_BOOL_OBS = [noop_dtor as *const () as usize, on_changed_bool as *const () as usize];
        VT_FLOAT_MAIN = setting(
            drop_item::<PengFloatItem> as *const () as usize,
            FN_PAR_FLOAT_RVA,
            push_binding_float as *const () as usize,
        );
        VT_FLOAT_OBS = [noop_dtor as *const () as usize, on_changed_float as *const () as usize];
        VT_INT_MAIN = setting(
            drop_item::<PengIntItem> as *const () as usize,
            FN_PAR_INT32_RVA,
            push_binding_int as *const () as usize,
        );
        VT_INT_OBS = [noop_dtor as *const () as usize, on_changed_int as *const () as usize];

        VT_ACTION_MAIN = [
            drop_item::<PengActionItem> as *const () as usize,
            base + FN_BASE_QI_RVA,
            base + FN_PAR_ACTION_RVA,
            base + FN_BASE_IS_TYPE_RVA,
            base + FN_BASE_GET_TYPE_RVA,
            base + FN_BASE_S05_RVA,
            base + FN_BASE_S06_RVA,
            base + FN_RET_VOID_RVA,
            eval_visibility as *const () as usize,
            push_binding_action as *const () as usize,
        ];
    }
}
