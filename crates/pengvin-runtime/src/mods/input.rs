//! Unified ABI v1 host input state: window focus, exclusive mod focus arbitration,
//! 1-frame auto-lapsing title input blocking, held-key tracking, multi-slot gamepad
//! snapshots/vendors, pointer coordinates, and OS cursor visibility requests.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use pengvin_mod::input::{
    BLOCK_ALL_PAD, BLOCK_KEYBOARD, BLOCK_MOUSE, BLOCK_PAD_NAV, InputApi, MOD_ALT, MOD_CTRL,
    MOD_SHIFT, PAD_NAV_MASK, POINTER_IN_PICTURE, POINTER_IN_WINDOW, VK_CONTROL, VK_LCONTROL,
    VK_LMENU, VK_LSHIFT, VK_MENU, VK_RCONTROL, VK_RMENU, VK_RSHIFT, VK_SHIFT,
};

pub use pengvin_mod::input::{Pad, PadVendor};

pub const MAX_PAD_SLOTS: usize = 8;
const INJECTED_KEYS_CAP: usize = 256;
const TYPED_CAP: usize = 256;
/// The longest a mod's rumble request runs.
pub(crate) const RUMBLE_MOST: Duration = Duration::from_secs(10);

/// The pointer over the whole window: where it is as fractions of the window, `POINTER_IN_*`,
/// and the title's picture in the window (left, top, right, bottom fractions).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WindowPointer {
    pub flags: u32,
    pub x: f32,
    pub y: f32,
    pub picture: [f32; 4],
}

/// One mod's rumble on one slot: the two motors' levels until `until`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shake {
    pub low: u16,
    pub high: u16,
    pub until: Instant,
}

/// What the pointer slot holds: the title-frame position `pointer_pos` answers, and the
/// window view beside it (`None` only from the tests' `set_pointer_abs`).
type PointerSlot = Option<((f32, f32), Option<WindowPointer>)>;

const VALID_BLOCK_MASK: u32 = BLOCK_KEYBOARD | BLOCK_PAD_NAV | BLOCK_ALL_PAD | BLOCK_MOUSE;

#[derive(Default)]
struct BlockTable {
    frame: HashMap<usize, u32>,
    active: HashMap<usize, u32>,
}

impl BlockTable {
    fn active_union(&self) -> u32 {
        self.active.values().fold(0u32, |acc, &mask| acc | mask)
    }
}

struct InputInner {
    window_focused: AtomicBool,
    focus_owner: AtomicUsize,
    active_block: AtomicU32,
    blocks: Mutex<BlockTable>,
    held_keys: [AtomicU64; 4],
    pads: Mutex<[Option<Pad>; MAX_PAD_SLOTS]>,
    pad_vendors: [AtomicU8; MAX_PAD_SLOTS],
    pad_extras: [AtomicU32; MAX_PAD_SLOTS],
    mouse_buttons: AtomicU8,
    pointer: Mutex<PointerSlot>,
    /// Each mod's rumble per slot. `rumble_pending` stays set until the host has read the table
    /// once after its last request went away, so the host also hears the stop.
    rumble: Mutex<HashMap<usize, [Option<Shake>; MAX_PAD_SLOTS]>>,
    rumble_pending: AtomicBool,
    cursor_visible_owners: Mutex<BTreeSet<usize>>,
    cursor_hidden_owners: Mutex<BTreeSet<usize>>,
    client_flags: Mutex<Vec<Arc<AtomicBool>>>,
    frame_block_keys: [AtomicU64; 4],
    active_block_keys: [AtomicU64; 4],
    injected_keys: Mutex<VecDeque<(u8, bool)>>,
    wants_text: AtomicBool,
    typed: Mutex<HashMap<usize, VecDeque<u32>>>,
}

/// Shared host input state for ABI v1 native mods.
#[derive(Clone)]
pub(crate) struct InputState(Arc<InputInner>);

static STATE: LazyLock<InputState> = LazyLock::new(InputState::new);

pub(crate) fn state() -> &'static InputState {
    &STATE
}

impl Default for InputState {
    fn default() -> Self {
        Self::new()
    }
}

impl InputState {
    pub(crate) fn new() -> Self {
        Self(Arc::new(InputInner {
            window_focused: AtomicBool::new(false),
            focus_owner: AtomicUsize::new(0),
            active_block: AtomicU32::new(0),
            blocks: Mutex::new(BlockTable::default()),
            held_keys: std::array::from_fn(|_| AtomicU64::new(0)),
            pads: Mutex::new([None; MAX_PAD_SLOTS]),
            pad_vendors: std::array::from_fn(|_| AtomicU8::new(PadVendor::Generic as u8)),
            pad_extras: std::array::from_fn(|_| AtomicU32::new(0)),
            mouse_buttons: AtomicU8::new(0),
            pointer: Mutex::new(None),
            rumble: Mutex::new(HashMap::new()),
            rumble_pending: AtomicBool::new(false),
            cursor_visible_owners: Mutex::new(BTreeSet::new()),
            cursor_hidden_owners: Mutex::new(BTreeSet::new()),
            client_flags: Mutex::new(Vec::new()),
            frame_block_keys: std::array::from_fn(|_| AtomicU64::new(0)),
            active_block_keys: std::array::from_fn(|_| AtomicU64::new(0)),
            injected_keys: Mutex::new(VecDeque::new()),
            wants_text: AtomicBool::new(false),
            typed: Mutex::new(HashMap::new()),
        }))
    }

    pub(crate) fn set_window_focused(&self, focused: bool) {
        self.0.window_focused.store(focused, Ordering::Release);
    }

    pub(crate) fn window_focused(&self) -> bool {
        self.0.window_focused.load(Ordering::Acquire)
    }

    /// Acquires (`active == true`) or releases (`active == false`) exclusive mod input focus.
    ///
    /// Returns `true` if `owner` now holds focus (for `active == true`) or owned and released
    /// focus (for `active == false`), and `false` if another owner holds focus or `owner == 0`.
    pub(crate) fn focus(&self, owner: usize, active: bool) -> bool {
        if owner == 0 {
            return false;
        }
        if active {
            let mut current = self.0.focus_owner.load(Ordering::Acquire);
            loop {
                if current == owner {
                    return true;
                }
                if current != 0 {
                    return false;
                }
                match self.0.focus_owner.compare_exchange_weak(
                    0,
                    owner,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(actual) => current = actual,
                }
            }
        } else {
            self.0
                .focus_owner
                .compare_exchange(owner, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        }
    }

    /// Releases exclusive input focus if currently held by `owner`.
    pub(crate) fn release_focus(&self, owner: usize) {
        if owner != 0 {
            let _ =
                self.0
                    .focus_owner
                    .compare_exchange(owner, 0, Ordering::AcqRel, Ordering::Acquire);
        }
    }

    pub(crate) fn focus_owner(&self) -> usize {
        self.0.focus_owner.load(Ordering::Acquire)
    }

    /// Requests title input blocking selected by `mask` for one frame (auto-lapses on the
    /// next unrenewed [`Self::end_tick`]).
    pub(crate) fn block_title(&self, owner: usize, mask: u32) {
        let valid = mask & VALID_BLOCK_MASK;
        if valid == 0 {
            return;
        }
        let mut table = self.0.blocks.lock().unwrap_or_else(|e| e.into_inner());
        *table.frame.entry(owner).or_insert(0) |= valid;
        *table.active.entry(owner).or_insert(0) |= valid;
        let union = table.active_union();
        self.0.active_block.store(union, Ordering::Release);
    }

    /// Rotates current-tick block requests into active state so unrenewed blocks lapse
    /// automatically after one tick.
    pub(crate) fn end_tick(&self) {
        let mut table = self.0.blocks.lock().unwrap_or_else(|e| e.into_inner());
        table.active = std::mem::take(&mut table.frame);
        let union = table.active_union();
        self.0.active_block.store(union, Ordering::Release);
        for (frame, active) in self.0.frame_block_keys.iter().zip(&self.0.active_block_keys) {
            active.store(frame.swap(0, Ordering::AcqRel), Ordering::Release);
        }
    }

    /// Keeps `vk` from the title until the next unrenewed [`Self::end_tick`].
    pub(crate) fn block_key(&self, vk: u8) {
        let (word, bit) = (usize::from(vk >> 6), 1u64 << (vk & 63));
        self.0.frame_block_keys[word].fetch_or(bit, Ordering::AcqRel);
        self.0.active_block_keys[word].fetch_or(bit, Ordering::AcqRel);
    }

    pub(crate) fn blocks_key(&self, vk: u8) -> bool {
        let (word, bit) = (usize::from(vk >> 6), 1u64 << (vk & 63));
        self.blocks_keyboard() || self.0.active_block_keys[word].load(Ordering::Acquire) & bit != 0
    }

    /// Queues a synthetic key edge for the title; false when the queue is full.
    pub(crate) fn inject_key(&self, vk: u8, down: bool) -> bool {
        let mut queue = self.0.injected_keys.lock().unwrap_or_else(|e| e.into_inner());
        if queue.len() >= INJECTED_KEYS_CAP {
            return false;
        }
        queue.push_back((vk, down));
        true
    }

    pub(crate) fn drain_injected_keys(&self) -> Vec<(u8, bool)> {
        self.0.injected_keys.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect()
    }

    pub(crate) fn set_want_text(&self, owner: usize, want: bool) {
        let mut typed = self.0.typed.lock().unwrap_or_else(|e| e.into_inner());
        if want {
            typed.entry(owner).or_default();
        } else {
            typed.remove(&owner);
        }
        self.0.wants_text.store(!typed.is_empty(), Ordering::Release);
    }

    pub(crate) fn wants_text(&self) -> bool {
        self.0.wants_text.load(Ordering::Acquire)
    }

    /// Queues `c` for every mod that wants text and is not shut out by another mod's focus.
    /// A full queue drops its oldest character.
    pub(crate) fn push_char(&self, c: char) {
        if !self.wants_text() {
            return;
        }
        let focus = self.focus_owner();
        let mut typed = self.0.typed.lock().unwrap_or_else(|e| e.into_inner());
        for (_, queue) in typed.iter_mut().filter(|(owner, _)| focus == 0 || **owner == focus) {
            if queue.len() >= TYPED_CAP {
                queue.pop_front();
            }
            queue.push_back(u32::from(c));
        }
    }

    pub(crate) fn drain_typed(&self, owner: usize, out: &mut [u32]) -> usize {
        let mut typed = self.0.typed.lock().unwrap_or_else(|e| e.into_inner());
        let Some(queue) = typed.get_mut(&owner) else {
            return 0;
        };
        let n = out.len().min(queue.len());
        for (slot, c) in out.iter_mut().zip(queue.drain(..n)) {
            *slot = c;
        }
        n
    }

    /// Drains typed characters without an owner key (for ABI 2.5 `InputV25::drain_typed`).
    /// Prefers the active focus owner when it has text queued, otherwise the first non-empty queue.
    pub(crate) fn drain_typed_any(&self, out: &mut [u32]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let focus = self.focus_owner();
        let mut typed = self.0.typed.lock().unwrap_or_else(|e| e.into_inner());
        let queue = if focus != 0 && typed.get(&focus).is_some_and(|q| !q.is_empty()) {
            typed.get_mut(&focus)
        } else {
            typed.values_mut().find(|q| !q.is_empty())
        };
        let Some(queue) = queue else {
            return 0;
        };
        let n = out.len().min(queue.len());
        for (slot, c) in out.iter_mut().zip(queue.drain(..n)) {
            *slot = c;
        }
        n
    }

    pub(crate) fn blocks_keyboard(&self) -> bool {
        self.0.active_block.load(Ordering::Acquire) & BLOCK_KEYBOARD != 0
    }

    pub(crate) fn blocks_mouse(&self) -> bool {
        self.0.active_block.load(Ordering::Acquire) & BLOCK_MOUSE != 0
    }

    pub(crate) fn blocked_pad_mask(&self) -> u32 {
        let active = self.0.active_block.load(Ordering::Acquire);
        if active & BLOCK_ALL_PAD != 0 {
            u32::MAX
        } else if active & BLOCK_PAD_NAV != 0 {
            PAD_NAV_MASK
        } else {
            0
        }
    }

    /// Replaces the currently held virtual-key set from the latest keyboard poll.
    pub(crate) fn update_held_keys(&self, held: &[u8]) -> [u64; 4] {
        let bits = key_bits(held);
        for (slot, word) in self.0.held_keys.iter().zip(bits) {
            slot.store(word, Ordering::Release);
        }
        bits
    }

    pub(crate) fn is_key_down(&self, vk: u8) -> bool {
        let word = usize::from(vk >> 6);
        let bit = 1u64 << (vk & 63);
        self.0.held_keys[word].load(Ordering::Acquire) & bit != 0
    }

    pub(crate) fn modifiers(&self) -> u8 {
        let bits: [u64; 4] = std::array::from_fn(|i| self.0.held_keys[i].load(Ordering::Acquire));
        modifiers_from_bits(&bits)
    }

    pub(crate) fn update_pad(&self, slot: usize, pad: Option<Pad>) {
        if slot >= MAX_PAD_SLOTS {
            return;
        }
        self.0.pads.lock().unwrap_or_else(|e| e.into_inner())[slot] = pad;
    }

    pub(crate) fn pad_state(&self, slot: usize) -> Option<Pad> {
        if slot >= MAX_PAD_SLOTS {
            return None;
        }
        self.0.pads.lock().unwrap_or_else(|e| e.into_inner())[slot]
    }

    pub(crate) fn set_pad_vendor(&self, slot: usize, vendor: PadVendor) {
        if let Some(cell) = self.0.pad_vendors.get(slot) {
            cell.store(vendor as u8, Ordering::Release);
        }
    }

    pub(crate) fn pad_vendor(&self, slot: usize) -> PadVendor {
        self.0
            .pad_vendors
            .get(slot)
            .map_or(PadVendor::Generic, |cell| {
                PadVendor::from_u8(cell.load(Ordering::Acquire))
            })
    }

    /// Sets the title-frame position and the window view together, so `pointer_view` answers
    /// exactly when `pointer_pos` does. Non-finite positions mark both unavailable.
    pub(crate) fn set_pointer(&self, now: Option<((f32, f32), WindowPointer)>) {
        let next = now
            .filter(|((x, y), _)| x.is_finite() && y.is_finite())
            .map(|(pos, view)| (pos, Some(view)));
        *self.0.pointer.lock().unwrap_or_else(|e| e.into_inner()) = next;
    }

    pub(crate) fn pointer_pos(&self) -> Option<(f32, f32)> {
        self.0.pointer.lock().unwrap_or_else(|e| e.into_inner()).map(|(pos, _)| pos)
    }

    pub(crate) fn pointer_view(&self) -> Option<WindowPointer> {
        self.0.pointer.lock().unwrap_or_else(|e| e.into_inner()).and_then(|(_, view)| view)
    }

    /// `MOUSE_*` held now, as the mouse poll last saw them.
    pub(crate) fn set_mouse_buttons(&self, buttons: u8) {
        self.0.mouse_buttons.store(buttons, Ordering::Release);
    }

    pub(crate) fn mouse_buttons(&self) -> u8 {
        self.0.mouse_buttons.load(Ordering::Acquire)
    }

    pub(crate) fn set_pad_extras(&self, slot: usize, extras: u32) {
        if let Some(cell) = self.0.pad_extras.get(slot) {
            cell.store(extras, Ordering::Release);
        }
    }

    pub(crate) fn pad_extras(&self, slot: usize) -> u32 {
        self.0.pad_extras.get(slot).map_or(0, |cell| cell.load(Ordering::Acquire))
    }

    /// Starts, replaces or (with `duration` zero or both levels zero) stops `owner`'s rumble on
    /// `slot`; false for a slot past the last.
    pub(crate) fn rumble(&self, owner: usize, slot: usize, levels: (u16, u16), duration: Duration, now: Instant) -> bool {
        if slot >= MAX_PAD_SLOTS {
            return false;
        }
        let mut table = self.0.rumble.lock().unwrap_or_else(|e| e.into_inner());
        if duration.is_zero() || levels == (0, 0) {
            if let Some(slots) = table.get_mut(&owner) {
                slots[slot] = None;
                if slots.iter().all(Option::is_none) {
                    table.remove(&owner);
                }
            }
        } else {
            table.entry(owner).or_insert([None; MAX_PAD_SLOTS])[slot] = Some(Shake {
                low: levels.0,
                high: levels.1,
                until: now + duration.min(RUMBLE_MOST),
            });
        }
        self.0.rumble_pending.store(true, Ordering::Release);
        true
    }

    /// The most each motor of each slot is asked by mods at `now`; `None` while no mod asked since
    /// the last answer that had nothing left. Expired requests are dropped.
    pub(crate) fn mod_rumble(&self, now: Instant) -> Option<[(u16, u16); MAX_PAD_SLOTS]> {
        if !self.0.rumble_pending.load(Ordering::Acquire) {
            return None;
        }
        let mut table = self.0.rumble.lock().unwrap_or_else(|e| e.into_inner());
        let levels = merge_requests(table.values(), now);
        table.retain(|_, slots| {
            for shake in slots.iter_mut() {
                if shake.is_some_and(|s| s.until <= now) {
                    *shake = None;
                }
            }
            slots.iter().any(Option::is_some)
        });
        if table.is_empty() {
            self.0.rumble_pending.store(false, Ordering::Release);
        }
        Some(levels)
    }

    pub(crate) fn set_cursor_visible(&self, owner: usize, visible: bool) {
        let mut owners = self
            .0
            .cursor_visible_owners
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if visible {
            owners.insert(owner);
        } else {
            owners.remove(&owner);
        }
    }

    pub(crate) fn cursor_forced_visible(&self) -> bool {
        !self
            .0
            .cursor_visible_owners
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    pub(crate) fn set_cursor_hidden(&self, owner: usize, hidden: bool) {
        let mut owners = self
            .0
            .cursor_hidden_owners
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if hidden {
            owners.insert(owner);
        } else {
            owners.remove(&owner);
        }
    }

    /// Whether the pointer is hidden over the title window for mods: some mod asks it hidden
    /// and none asks it visible.
    pub(crate) fn cursor_hidden(&self) -> bool {
        let asked = !self
            .0
            .cursor_hidden_owners
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
        asked && !self.cursor_forced_visible()
    }

    pub(crate) fn client(&self, owner_id: usize) -> Client {
        let closed = Arc::new(AtomicBool::new(false));
        {
            let mut flags = self
                .0
                .client_flags
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            flags.retain(|f| !f.load(Ordering::Acquire));
            flags.push(Arc::clone(&closed));
        }
        Client {
            owner_id,
            closed,
            state: self.clone(),
            pad_keys: Mutex::new(None),
        }
    }

    fn release_owner(&self, owner: usize) {
        self.release_focus(owner);
        self.set_cursor_visible(owner, false);
        self.set_cursor_hidden(owner, false);
        self.set_want_text(owner, false);
        // The host hears the stop at its next read of the table.
        if self.0.rumble.lock().unwrap_or_else(|e| e.into_inner()).remove(&owner).is_some() {
            self.0.rumble_pending.store(true, Ordering::Release);
        }
        let mut table = self.0.blocks.lock().unwrap_or_else(|e| e.into_inner());
        table.frame.remove(&owner);
        table.active.remove(&owner);
        let union = table.active_union();
        self.0.active_block.store(union, Ordering::Release);
    }

    pub(crate) fn clear(&self) {
        self.0.window_focused.store(false, Ordering::Release);
        self.0.focus_owner.store(0, Ordering::Release);
        {
            let mut table = self.0.blocks.lock().unwrap_or_else(|e| e.into_inner());
            table.frame.clear();
            table.active.clear();
            self.0.active_block.store(0, Ordering::Release);
        }
        for slot in &self.0.held_keys {
            slot.store(0, Ordering::Release);
        }
        for slot in self.0.frame_block_keys.iter().chain(&self.0.active_block_keys) {
            slot.store(0, Ordering::Release);
        }
        self.0.injected_keys.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.0.typed.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.0.wants_text.store(false, Ordering::Release);
        *self.0.pads.lock().unwrap_or_else(|e| e.into_inner()) = [None; MAX_PAD_SLOTS];
        for cell in &self.0.pad_vendors {
            cell.store(PadVendor::Generic as u8, Ordering::Release);
        }
        for cell in &self.0.pad_extras {
            cell.store(0, Ordering::Release);
        }
        self.0.mouse_buttons.store(0, Ordering::Release);
        *self.0.pointer.lock().unwrap_or_else(|e| e.into_inner()) = None;
        {
            let mut table = self.0.rumble.lock().unwrap_or_else(|e| e.into_inner());
            if !table.is_empty() {
                table.clear();
                self.0.rumble_pending.store(true, Ordering::Release);
            }
        }
        self.0
            .cursor_visible_owners
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.0
            .cursor_hidden_owners
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let drained = std::mem::take(
            &mut *self
                .0
                .client_flags
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        for flag in drained {
            flag.store(true, Ordering::Release);
        }
    }
}

/// Per-mod scoped handle into [`InputState`] backing [`pengvin_mod::input::InputApi`].
pub(crate) struct Client {
    owner_id: usize,
    closed: Arc<AtomicBool>,
    state: InputState,
    /// Present while the mod takes pad buttons as `on_key` edges.
    pad_keys: Mutex<Option<super::input_ext::PadKeys>>,
}

impl Client {
    pub(crate) fn owner_id(&self) -> usize {
        self.owner_id
    }

    pub(crate) fn state(&self) -> &InputState {
        &self.state
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub(crate) fn focus(&self, active: bool) -> bool {
        if self.is_closed() {
            return false;
        }
        self.state.focus(self.owner_id, active)
    }

    pub(crate) fn block_title(&self, mask: u32) {
        if !self.is_closed() {
            self.state.block_title(self.owner_id, mask);
        }
    }

    pub(crate) fn set_cursor_visible(&self, visible: bool) {
        if !self.is_closed() {
            self.state.set_cursor_visible(self.owner_id, visible);
        }
    }

    pub(crate) fn set_cursor_hidden(&self, hidden: bool) {
        if !self.is_closed() {
            self.state.set_cursor_hidden(self.owner_id, hidden);
        }
    }

    pub(crate) fn pad_keys(&self) -> std::sync::MutexGuard<'_, Option<super::input_ext::PadKeys>> {
        self.pad_keys.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        *self.pad_keys() = None;
        self.state.release_owner(self.owner_id);
    }

    /// # Safety
    /// This client must remain pinned and outlive all copies of the returned [`InputApi`] table.
    pub(crate) unsafe fn api(&self) -> InputApi {
        InputApi {
            ctx: std::ptr::from_ref(self) as usize,
            focus: focus_ffi,
            block_title: block_title_ffi,
            is_key_down: is_key_down_ffi,
            pad_state: pad_state_ffi,
            pad_vendor: pad_vendor_ffi,
            pointer_pos: pointer_pos_ffi,
            set_cursor_visible: set_cursor_visible_ffi,
            window_focused: window_focused_ffi,
        }
    }
}

/// Unmaps window-relative cursor pixels `(x, y)` inside `(win_w, win_h)` into title output-frame
/// pixels `[0..out_w, 0..out_h]`, stripping any aspect-ratio letterboxing or pillarboxing bars.
pub(crate) fn unmap_letterbox_pointer(
    x: f32,
    y: f32,
    win_w: f32,
    win_h: f32,
    out_w: f32,
    out_h: f32,
) -> Option<(f32, f32)> {
    if !(x.is_finite()
        && y.is_finite()
        && win_w.is_finite()
        && win_h.is_finite()
        && win_w > 0.0
        && win_h > 0.0)
    {
        return None;
    }
    if !(out_w.is_finite() && out_h.is_finite() && out_w > 0.0 && out_h > 0.0) {
        return Some((x.clamp(0.0, win_w), y.clamp(0.0, win_h)));
    }
    let scale = (win_w / out_w).min(win_h / out_h);
    let shown_w = out_w * scale;
    let shown_h = out_h * scale;
    let ox = (win_w - shown_w) * 0.5;
    let oy = (win_h - shown_h) * 0.5;
    let fx = ((x - ox) / shown_w).clamp(0.0, 1.0);
    let fy = ((y - oy) / shown_h).clamp(0.0, 1.0);
    Some((fx * out_w, fy * out_h))
}

/// The title's picture fitted into a `win_w` x `win_h` window, centred, as `unmap_letterbox_pointer`
/// fits it: left, top, right, bottom fractions. The whole window without a known output size.
pub(crate) fn fit_picture(win_w: f32, win_h: f32, out_w: f32, out_h: f32) -> [f32; 4] {
    let valid = |v: f32| v.is_finite() && v > 0.0;
    if !(valid(win_w) && valid(win_h) && valid(out_w) && valid(out_h)) {
        return [0.0, 0.0, 1.0, 1.0];
    }
    let scale = (win_w / out_w).min(win_h / out_h);
    let (shown_w, shown_h) = (out_w * scale / win_w, out_h * scale / win_h);
    let (left, top) = ((1.0 - shown_w) * 0.5, (1.0 - shown_h) * 0.5);
    [left, top, left + shown_w, top + shown_h]
}

/// The pointer at window pixels `(x, y)` in a `win_w` x `win_h` window, with the picture at
/// `picture`. `None` exactly when `unmap_letterbox_pointer` gives `None`. `same_screen`: whether
/// the pointer is on the window's screen at all.
pub(crate) fn window_pointer(
    x: f32,
    y: f32,
    win_w: f32,
    win_h: f32,
    same_screen: bool,
    picture: [f32; 4],
) -> Option<WindowPointer> {
    if !(x.is_finite() && y.is_finite() && win_w.is_finite() && win_h.is_finite() && win_w > 0.0 && win_h > 0.0) {
        return None;
    }
    let (fx, fy) = (x / win_w, y / win_h);
    let in_window = same_screen && (0.0..win_w).contains(&x) && (0.0..win_h).contains(&y);
    let [left, top, right, bottom] = picture;
    let in_picture = in_window && (left..right).contains(&fx) && (top..bottom).contains(&fy);
    let flags = if in_window { POINTER_IN_WINDOW } else { 0 } | if in_picture { POINTER_IN_PICTURE } else { 0 };
    Some(WindowPointer { flags, x: fx, y: fy, picture })
}

/// The most each motor of each slot is asked by `requests` at `now`; expired ones count nothing.
pub(crate) fn merge_requests<'a>(
    requests: impl IntoIterator<Item = &'a [Option<Shake>; MAX_PAD_SLOTS]>,
    now: Instant,
) -> [(u16, u16); MAX_PAD_SLOTS] {
    let mut levels = [(0u16, 0u16); MAX_PAD_SLOTS];
    for slots in requests {
        for (level, shake) in levels.iter_mut().zip(slots) {
            if let Some(s) = shake.filter(|s| s.until > now) {
                *level = (level.0.max(s.low), level.1.max(s.high));
            }
        }
    }
    levels
}

fn key_bits(held: &[u8]) -> [u64; 4] {
    let mut bits = [0u64; 4];
    for &vk in held {
        bits[usize::from(vk >> 6)] |= 1u64 << (vk & 63);
    }
    bits
}

pub(super) fn has_key(bits: &[u64; 4], vk: u8) -> bool {
    bits[usize::from(vk >> 6)] & (1u64 << (vk & 63)) != 0
}

pub(super) fn modifiers_from_bits(bits: &[u64; 4]) -> u8 {
    let any = |keys: &[u8]| keys.iter().any(|&vk| has_key(bits, vk));
    let mut mods = 0u8;
    if any(&[VK_CONTROL, VK_LCONTROL, VK_RCONTROL]) {
        mods |= MOD_CTRL;
    }
    if any(&[VK_SHIFT, VK_LSHIFT, VK_RSHIFT]) {
        mods |= MOD_SHIFT;
    }
    if any(&[VK_MENU, VK_LMENU, VK_RMENU]) {
        mods |= MOD_ALT;
    }
    mods
}

// SAFETY: `ctx` is a live pinned `Client` address when non-zero.
unsafe fn client_ref<'a>(ctx: usize) -> Option<&'a Client> {
    (ctx != 0).then(|| unsafe { &*(ctx as *const Client) })
}

extern "C" fn focus_ffi(ctx: usize, active: bool) -> bool {
    // SAFETY: host passes pinned `Client` pointer as `ctx`.
    unsafe { client_ref(ctx) }.is_some_and(|c| c.focus(active))
}

extern "C" fn block_title_ffi(ctx: usize, mask: u32) {
    // SAFETY: host passes pinned `Client` pointer as `ctx`.
    if let Some(c) = unsafe { client_ref(ctx) } {
        c.block_title(mask);
    }
}

extern "C" fn is_key_down_ffi(vk: u8) -> bool {
    state().is_key_down(vk)
}

unsafe extern "C" fn pad_state_ffi(slot: u32, out: *mut Pad) -> bool {
    if out.is_null() || !out.is_aligned() {
        return false;
    }
    let Some(pad) = state().pad_state(slot as usize) else {
        return false;
    };
    // SAFETY: checked non-null and aligned; caller lends writable storage for one `Pad`.
    unsafe { out.write(pad) };
    true
}

extern "C" fn pad_vendor_ffi(slot: u32) -> u8 {
    state().pad_vendor(slot as usize) as u8
}

unsafe extern "C" fn pointer_pos_ffi(out_x: *mut f32, out_y: *mut f32) -> bool {
    if out_x.is_null() || out_y.is_null() || !out_x.is_aligned() || !out_y.is_aligned() {
        return false;
    }
    let Some((x, y)) = state().pointer_pos() else {
        return false;
    };
    // SAFETY: checked non-null and aligned; caller lends writable storage for `x` and `y`.
    unsafe {
        out_x.write(x);
        out_y.write(y);
    }
    true
}

extern "C" fn set_cursor_visible_ffi(ctx: usize, visible: bool) {
    // SAFETY: host passes pinned `Client` pointer as `ctx`.
    if let Some(c) = unsafe { client_ref(ctx) } {
        c.set_cursor_visible(visible);
    }
}

extern "C" fn window_focused_ffi() -> bool {
    state().window_focused()
}
