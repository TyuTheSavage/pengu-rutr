//! Optional second entry point, `pengvin_mod_v2`. Check table sizes before using
//! extensions. The loader prefers v2 when both versions are exported.
use crate::{Callbacks, Host, Install};
use std::ffi::c_char;

pub type Init = unsafe extern "C" fn(&Session, *const c_char, &mut Install, &mut Listeners) -> bool;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Session {
    pub size: u32,
    pub major: u16,
    pub minor: u16,
    pub host: Host,
    pub resolve: unsafe extern "C" fn(*const u8, usize) -> u64,
    /// Only on the script tick thread. Up to 32 argument and 4 return cells.
    /// The caller is responsible for signatures, pointers and title state.
    pub invoke: unsafe extern "C" fn(u64, *const u64, usize, *mut u64) -> bool,
    /// Acquire or release exclusive input for an interactive menu. Release on close.
    pub focus: extern "C" fn(usize, bool) -> bool,
    /// ABI 2.2. One audio channel per plugin.
    pub audio: Audio,
    /// ABI 2.3. Nul-terminated UTF-8 path to the plugin's persistent data directory.
    pub data_dir: *const c_char,
    /// ABI 2.3. Shared cross-mod event bus.
    pub events: Events,
    /// ABI 2.3. Multi-voice streaming PCM audio.
    pub streams: Streams,
    /// ABI 2.3. Decoded APU PCM tap registry.
    pub apu: ApuTap,
    /// ABI 2.4. Extended native existence, 16-cell return calls and script thread query.
    pub natives_ext: NativesExt,
    /// ABI 2.4. Cooperative script-thread fibers.
    pub fibers: Fibers,
    /// ABI 2.4. Auto-lapsing input blocking, pad snapshot and unified key/pad edge events.
    pub input_ext: InputExt,
    /// ABI 2.4. Immediate-mode 2D primitives, textures and notifications.
    pub draw2d: Draw2d,
    /// ABI 2.5. Guarded writes, Win64 calls, pattern scanning, TEB/TLS helpers.
    pub host_ext: HostExt,
    /// ABI 2.5. Hook trampolines, near-image RX stubs, and runtime detours.
    pub hooks_ext: HooksExt,
    /// ABI 2.5. Per-VK blocking, repeat edges, Unicode text, abs pointer, cursor, injection, vendor.
    pub input_v25: InputV25,
    /// ABI 2.5. Stream pause/flush, 8-slot clip channels, and 3D spatial audio mixer.
    pub audio_v25: AudioV25,
    /// ABI 2.5. Custom toast durations, in-memory textures, release, additive draw, line/circle.
    pub draw2d_v25: Draw2dV25,
    /// ABI 2.5. Script-start filter, bare content, commands, farewell, entity pools, VFS overrides.
    pub world_ext: WorldExt,
}

impl Session {
    pub fn native(&self, name: &str) -> Option<u64> {
        // SAFETY: resolve only borrows name for this call.
        let hash = unsafe { (self.resolve)(name.as_ptr(), name.len()) };
        (hash != 0).then_some(hash)
    }

    /// # Safety
    /// The signature, referenced memory and state must satisfy the title handler.
    pub unsafe fn call(&self, hash: u64, args: &[u64]) -> Option<[u64; 4]> {
        let mut results = [0; 4];
        unsafe { (self.invoke)(hash, args.as_ptr(), args.len(), results.as_mut_ptr()) }
            .then_some(results)
    }

    pub fn focus(&self, active: bool) -> bool {
        (self.focus)(self.host.context, active)
    }
}

#[repr(C)]
#[derive(Default)]
pub struct Listeners {
    pub size: u32,
    pub input: Callbacks,
    /// One call per eligible title frame. Frame number, elapsed seconds, player present.
    pub tick: Option<extern "C" fn(u32, f64, bool)>,
    /// Session ending. Flush state here. Hook targets must remain live until exit.
    pub shutdown: Option<extern "C" fn()>,
    /// One call per physical slot with the slot index and connection state.
    /// Return a consumed button mask, or u32::MAX for the entire device.
    pub gamepad: Option<extern "C" fn(u32, bool, Pad) -> u32>,
    /// Native mouse buttons, relative X/Y motion, wheel. Return true to consume.
    pub mouse: Option<extern "C" fn(u8, i32, i32, i32) -> bool>,
    /// ABI 2.1. Available on the composited HUD path, outside the script tick.
    pub overlay: Option<extern "C" fn(&crate::hud::Overlay)>,
    /// ABI 2.5. Mutable physical gamepad filter (slot, connected, &mut Pad) -> consumed mask.
    pub gamepad_mut: Option<extern "C" fn(u32, bool, &mut Pad) -> u32>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pad {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

/// Playback replaces the previous clip on success. Run on a worker thread:
/// opening the device and decoding local files can block. Gain is 0..1.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Audio {
    ctx: usize,
    play_file: unsafe extern "C" fn(usize, *const c_char, f32) -> bool,
    play_pcm: unsafe extern "C" fn(usize, u32, u16, *const f32, usize, f32) -> bool,
    volume: unsafe extern "C" fn(usize, f32),
    stop: unsafe extern "C" fn(usize),
}

impl Audio {
    /// # Safety
    /// The callbacks must be thread-safe and keep the context alive for all
    /// copies of this table. They may borrow arguments only during the call.
    pub unsafe fn new(
        ctx: usize,
        play_file: unsafe extern "C" fn(usize, *const c_char, f32) -> bool,
        play_pcm: unsafe extern "C" fn(usize, u32, u16, *const f32, usize, f32) -> bool,
        volume: unsafe extern "C" fn(usize, f32),
        stop: unsafe extern "C" fn(usize),
    ) -> Self {
        Self {
            ctx,
            play_file,
            play_pcm,
            volume,
            stop,
        }
    }

    /// Local clips supported by libsndfile, including WAV and Ogg Opus.
    pub fn file(&self, path: &std::ffi::CStr, gain: f32) -> bool {
        unsafe { (self.play_file)(self.ctx, path.as_ptr(), gain) }
    }
    /// At most 30 seconds, mono or stereo, interleaved, 8–192 kHz.
    pub fn pcm(&self, rate: u32, channels: u16, samples: &[f32], gain: f32) -> bool {
        unsafe {
            (self.play_pcm)(
                self.ctx,
                rate,
                channels,
                samples.as_ptr(),
                samples.len(),
                gain,
            )
        }
    }
    pub fn volume(&self, gain: f32) {
        unsafe { (self.volume)(self.ctx, gain) }
    }
    pub fn stop(&self) {
        unsafe { (self.stop)(self.ctx) }
    }
}

pub const EVENT_DEFERRED: u32 = 1 << 0;
pub const EVENT_EXCLUDE_SELF: u32 = 1 << 1;

pub type EventFn = unsafe extern "C" fn(usize, *const u8, usize, *const u8, usize);

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Events {
    ctx: usize,
    subscribe: unsafe extern "C" fn(usize, *const u8, usize, EventFn, usize) -> u64,
    unsubscribe: unsafe extern "C" fn(usize, u64) -> bool,
    emit: unsafe extern "C" fn(usize, *const u8, usize, *const u8, usize, u32) -> bool,
}

impl Events {
    /// # Safety
    /// The callbacks must be thread-safe and keep the context alive for all
    /// copies of this table. They may borrow arguments only during the call.
    pub unsafe fn new(
        ctx: usize,
        subscribe: unsafe extern "C" fn(usize, *const u8, usize, EventFn, usize) -> u64,
        unsubscribe: unsafe extern "C" fn(usize, u64) -> bool,
        emit: unsafe extern "C" fn(usize, *const u8, usize, *const u8, usize, u32) -> bool,
    ) -> Self {
        Self {
            ctx,
            subscribe,
            unsubscribe,
            emit,
        }
    }

    pub fn subscribe(&self, name: &str, callback: EventFn, user: usize) -> Option<u64> {
        let handle =
            unsafe { (self.subscribe)(self.ctx, name.as_ptr(), name.len(), callback, user) };
        (handle != 0).then_some(handle)
    }

    pub fn unsubscribe(&self, handle: u64) -> bool {
        unsafe { (self.unsubscribe)(self.ctx, handle) }
    }

    pub fn emit(&self, name: &str, payload: &str, flags: u32) -> bool {
        unsafe {
            (self.emit)(
                self.ctx,
                name.as_ptr(),
                name.len(),
                payload.as_ptr(),
                payload.len(),
                flags,
            )
        }
    }
}

/// Multi-voice continuous PCM playback. Up to 16 concurrent streams per plugin.
/// Rate is 8–192 kHz, mono or stereo, interleaved f32, gain 0..1.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Streams {
    ctx: usize,
    open: unsafe extern "C" fn(usize, u32, u16, f32) -> u32,
    write: unsafe extern "C" fn(usize, u32, *const f32, usize) -> usize,
    queued: unsafe extern "C" fn(usize, u32) -> usize,
    volume: unsafe extern "C" fn(usize, u32, f32),
    close: unsafe extern "C" fn(usize, u32),
}

impl Streams {
    /// # Safety
    /// The callbacks must be thread-safe and keep the context alive for all
    /// copies of this table. They may borrow arguments only during the call.
    pub unsafe fn new(
        ctx: usize,
        open: unsafe extern "C" fn(usize, u32, u16, f32) -> u32,
        write: unsafe extern "C" fn(usize, u32, *const f32, usize) -> usize,
        queued: unsafe extern "C" fn(usize, u32) -> usize,
        volume: unsafe extern "C" fn(usize, u32, f32),
        close: unsafe extern "C" fn(usize, u32),
    ) -> Self {
        Self {
            ctx,
            open,
            write,
            queued,
            volume,
            close,
        }
    }

    pub fn open(&self, rate: u32, channels: u16, gain: f32) -> Option<u32> {
        let handle = unsafe { (self.open)(self.ctx, rate, channels, gain) };
        (handle != 0).then_some(handle)
    }

    pub fn write(&self, handle: u32, samples: &[f32]) -> usize {
        unsafe { (self.write)(self.ctx, handle, samples.as_ptr(), samples.len()) }
    }

    pub fn queued(&self, handle: u32) -> usize {
        unsafe { (self.queued)(self.ctx, handle) }
    }

    pub fn volume(&self, handle: u32, gain: f32) {
        unsafe { (self.volume)(self.ctx, handle, gain) }
    }

    pub fn close(&self, handle: u32) {
        unsafe { (self.close)(self.ctx, handle) }
    }
}

pub type PcmTapFn = unsafe extern "C" fn(usize, u32, u16, *mut f32, usize);

#[derive(Clone, Copy)]
#[repr(C)]
pub struct ApuTap {
    ctx: usize,
    register: unsafe extern "C" fn(usize, PcmTapFn, usize) -> u64,
    unregister: unsafe extern "C" fn(usize, u64) -> bool,
}

impl ApuTap {
    /// # Safety
    /// The callbacks must be thread-safe and keep the context alive for all
    /// copies of this table.
    pub unsafe fn new(
        ctx: usize,
        register: unsafe extern "C" fn(usize, PcmTapFn, usize) -> u64,
        unregister: unsafe extern "C" fn(usize, u64) -> bool,
    ) -> Self {
        Self {
            ctx,
            register,
            unregister,
        }
    }

    pub fn register(&self, callback: PcmTapFn, user: usize) -> Option<u64> {
        let handle = unsafe { (self.register)(self.ctx, callback, user) };
        (handle != 0).then_some(handle)
    }

    pub fn unregister(&self, handle: u64) -> bool {
        unsafe { (self.unregister)(self.ctx, handle) }
    }
}

pub const BLOCK_KEYBOARD: u32 = 1 << 0;
/// Blocks D-Pad Up/Down/Left/Right, A and B from reaching the title.
pub const BLOCK_PAD_NAV: u32 = 1 << 1;
pub const BLOCK_ALL_PAD: u32 = 1 << 2;
pub const BLOCK_MOUSE: u32 = 1 << 3;

pub const VK_GAMEPAD_A: u32 = 0xC3;
pub const VK_GAMEPAD_B: u32 = 0xC4;
pub const VK_GAMEPAD_X: u32 = 0xC5;
pub const VK_GAMEPAD_Y: u32 = 0xC6;
pub const VK_GAMEPAD_RIGHT_SHOULDER: u32 = 0xC7;
pub const VK_GAMEPAD_LEFT_SHOULDER: u32 = 0xC8;
pub const VK_GAMEPAD_LEFT_TRIGGER: u32 = 0xC9;
pub const VK_GAMEPAD_RIGHT_TRIGGER: u32 = 0xCA;
pub const VK_GAMEPAD_DPAD_UP: u32 = 0xCB;
pub const VK_GAMEPAD_DPAD_DOWN: u32 = 0xCC;
pub const VK_GAMEPAD_DPAD_LEFT: u32 = 0xCD;
pub const VK_GAMEPAD_DPAD_RIGHT: u32 = 0xCE;
pub const VK_GAMEPAD_MENU: u32 = 0xCF;
pub const VK_GAMEPAD_VIEW: u32 = 0xD0;
pub const VK_GAMEPAD_LEFT_THUMBSTICK_BUTTON: u32 = 0xD1;
pub const VK_GAMEPAD_RIGHT_THUMBSTICK_BUTTON: u32 = 0xD2;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NativesExt {
    exists: unsafe extern "C" fn(u64) -> bool,
    invoke16: unsafe extern "C" fn(u64, *const u64, usize, *mut u64) -> bool,
    script_thread: extern "C" fn() -> usize,
}

impl NativesExt {
    /// # Safety
    /// The callbacks must be thread-safe and remain valid for all copies of this
    /// table. `invoke16` may borrow `args` and write `out` only during the call.
    pub unsafe fn new(
        exists: unsafe extern "C" fn(u64) -> bool,
        invoke16: unsafe extern "C" fn(u64, *const u64, usize, *mut u64) -> bool,
        script_thread: extern "C" fn() -> usize,
    ) -> Self {
        Self {
            exists,
            invoke16,
            script_thread,
        }
    }

    pub fn exists(&self, hash: u64) -> bool {
        unsafe { (self.exists)(hash) }
    }

    /// # Safety
    /// The signature, referenced memory and state must satisfy the title handler.
    pub unsafe fn call16(&self, hash: u64, args: &[u64]) -> Option<[u64; 16]> {
        let mut results = [0; 16];
        unsafe { (self.invoke16)(hash, args.as_ptr(), args.len(), results.as_mut_ptr()) }
            .then_some(results)
    }

    pub fn script_thread(&self) -> usize {
        (self.script_thread)()
    }
}

pub type FiberFn = extern "C" fn(usize);

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Fibers {
    ctx: usize,
    spawn: unsafe extern "C" fn(usize, FiberFn, usize) -> u64,
    cancel: unsafe extern "C" fn(usize, u64) -> bool,
    wait: extern "C" fn(f64) -> bool,
}

impl Fibers {
    /// # Safety
    /// The callbacks must be thread-safe and keep the context alive for all
    /// copies of this table.
    pub unsafe fn new(
        ctx: usize,
        spawn: unsafe extern "C" fn(usize, FiberFn, usize) -> u64,
        cancel: unsafe extern "C" fn(usize, u64) -> bool,
        wait: extern "C" fn(f64) -> bool,
    ) -> Self {
        Self {
            ctx,
            spawn,
            cancel,
            wait,
        }
    }

    pub fn spawn(&self, entry: FiberFn, user: usize) -> Option<u64> {
        let handle = unsafe { (self.spawn)(self.ctx, entry, user) };
        (handle != 0).then_some(handle)
    }

    pub fn cancel(&self, handle: u64) -> bool {
        unsafe { (self.cancel)(self.ctx, handle) }
    }

    pub fn wait(&self, ms: f64) -> bool {
        (self.wait)(ms)
    }
}

/// `(user, vk, down, modifiers)` where `vk` includes `VK_GAMEPAD_*` and
/// `modifiers` packs bit 0 = Shift, bit 1 = Ctrl, bit 2 = Alt.
pub type KeyEdgeFn = extern "C" fn(usize, u32, bool, u32);

#[derive(Clone, Copy)]
#[repr(C)]
pub struct InputExt {
    ctx: usize,
    block_input: extern "C" fn(u32),
    pad_state: unsafe extern "C" fn(*mut Pad) -> bool,
    in_view: extern "C" fn() -> bool,
    subscribe_key_edges: unsafe extern "C" fn(usize, KeyEdgeFn, usize) -> u64,
    unsubscribe_key_edges: unsafe extern "C" fn(usize, u64) -> bool,
}

impl InputExt {
    /// # Safety
    /// The callbacks must be thread-safe and keep the context alive for all
    /// copies of this table. `pad_state` may write to its output pointer only
    /// during the call.
    pub unsafe fn new(
        ctx: usize,
        block_input: extern "C" fn(u32),
        pad_state: unsafe extern "C" fn(*mut Pad) -> bool,
        in_view: extern "C" fn() -> bool,
        subscribe_key_edges: unsafe extern "C" fn(usize, KeyEdgeFn, usize) -> u64,
        unsubscribe_key_edges: unsafe extern "C" fn(usize, u64) -> bool,
    ) -> Self {
        Self {
            ctx,
            block_input,
            pad_state,
            in_view,
            subscribe_key_edges,
            unsubscribe_key_edges,
        }
    }

    pub fn block(&self, mask: u32) {
        (self.block_input)(mask);
    }

    pub fn pad_state(&self) -> Option<Pad> {
        let mut pad = Pad::default();
        unsafe { (self.pad_state)(&raw mut pad) }.then_some(pad)
    }

    pub fn in_view(&self) -> bool {
        (self.in_view)()
    }

    pub fn subscribe_key_edges(&self, callback: KeyEdgeFn, user: usize) -> Option<u64> {
        let handle = unsafe { (self.subscribe_key_edges)(self.ctx, callback, user) };
        (handle != 0).then_some(handle)
    }

    pub fn unsubscribe_key_edges(&self, handle: u64) -> bool {
        unsafe { (self.unsubscribe_key_edges)(self.ctx, handle) }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Draw2d {
    ctx: usize,
    rect: unsafe extern "C" fn(usize, f32, f32, f32, f32, u32),
    text: unsafe extern "C" fn(usize, *const u8, usize, f32, f32, f32, u32, i32),
    create_texture: unsafe extern "C" fn(usize, *const u8, usize) -> i32,
    draw_image: unsafe extern "C" fn(usize, i32, f32, f32, f32, f32, f32),
    notify: unsafe extern "C" fn(usize, *const u8, usize),
}

impl Draw2d {
    /// # Safety
    /// The callbacks must be thread-safe and keep the context alive for all
    /// copies of this table. Slice arguments may be borrowed only during a call.
    pub unsafe fn new(
        ctx: usize,
        rect: unsafe extern "C" fn(usize, f32, f32, f32, f32, u32),
        text: unsafe extern "C" fn(usize, *const u8, usize, f32, f32, f32, u32, i32),
        create_texture: unsafe extern "C" fn(usize, *const u8, usize) -> i32,
        draw_image: unsafe extern "C" fn(usize, i32, f32, f32, f32, f32, f32),
        notify: unsafe extern "C" fn(usize, *const u8, usize),
    ) -> Self {
        Self {
            ctx,
            rect,
            text,
            create_texture,
            draw_image,
            notify,
        }
    }

    pub fn rect(&self, x: f32, y: f32, w: f32, h: f32, color: u32) {
        unsafe { (self.rect)(self.ctx, x, y, w, h, color) }
    }

    pub fn text(&self, text: &str, x: f32, y: f32, scale: f32, color: u32, align: i32) {
        unsafe {
            (self.text)(
                self.ctx,
                text.as_ptr(),
                text.len(),
                x,
                y,
                scale,
                color,
                align,
            )
        }
    }

    pub fn create_texture(&self, data: impl AsRef<[u8]>) -> i32 {
        let bytes = data.as_ref();
        unsafe { (self.create_texture)(self.ctx, bytes.as_ptr(), bytes.len()) }
    }

    pub fn draw_image(&self, id: i32, x: f32, y: f32, w: f32, h: f32, alpha: f32) {
        unsafe { (self.draw_image)(self.ctx, id, x, y, w, h, alpha) }
    }

    pub fn notify(&self, message: &str) {
        unsafe { (self.notify)(self.ctx, message.as_ptr(), message.len()) }
    }
}

/// Extended key-edge callback: `(user, vk, down, was_down, repeats, modifiers)`.
pub type KeyEdgeExFn = extern "C" fn(usize, u32, bool, bool, u32, u32);
pub type ScriptStartFilterFn = extern "C" fn(usize, u32) -> bool;
pub type ReplyFn = unsafe extern "C" fn(usize, *const u8, usize);
pub type CommandFn = unsafe extern "C" fn(usize, *const u8, usize, ReplyFn, usize);
pub type FarewellFn = extern "C" fn(usize, u32);

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PadVendor {
    #[default]
    Generic = 0,
    Xbox = 1,
    PlayStation = 2,
    Switch = 3,
}

/// ABI 2.5: Guarded memory writes, readability probes, fault-guarded Win64 calls,
/// IDA-style pattern scanning, and title TLS/TEB thread queries.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HostExt {
    pub write: unsafe extern "C" fn(usize, *const u8, usize) -> bool,
    pub is_readable: extern "C" fn(usize, usize) -> bool,
    /// Fault-guarded Win64 call with up to 8 u64 args. Returns true on completion and writes
    /// RAX to `out_rax`; returns false and writes the signal number to `out_signal` on fault.
    pub call_win64:
        unsafe extern "C" fn(usize, *const u64, usize, *mut u64, *mut u32) -> bool,
    /// IDA-style hex/`?` pattern scan over guarded reads. Returns 0 when not found.
    pub find_pattern: unsafe extern "C" fn(usize, usize, *const u8, usize) -> usize,
    pub title_tls_block: extern "C" fn() -> usize,
    pub win32_tid: extern "C" fn() -> u32,
}

/// ABI 2.5: Hook original-function trampolines, near-image RX stub allocation,
/// and runtime dynamic detours.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HooksExt {
    /// Returns the relocated original-function trampoline for a staged or runtime entry hook.
    pub trampoline_for: extern "C" fn(usize) -> usize,
    /// Allocates an RX stub within ±2 GiB of the title image containing `code`.
    pub alloc_near_stub: unsafe extern "C" fn(*const u8, usize) -> usize,
    /// Installs a runtime detour at `target` jumping to `detour` (optional `expected` byte guard).
    /// Returns the callable original trampoline address, or 0 on failure.
    pub runtime_hook: unsafe extern "C" fn(usize, usize, *const u8, usize) -> usize,
    /// Removes a runtime detour installed at `target` and restores original bytes.
    pub runtime_unhook: extern "C" fn(usize) -> bool,
}

/// ABI 2.5: Per-VK auto-lapsing key blocking, key-repeat edge subscriptions,
/// Unicode text capture, absolute pointer coordinates, cursor visibility,
/// synthetic key injection, and per-slot controller vendor queries.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct InputV25 {
    pub ctx: usize,
    pub block_key: extern "C" fn(usize, u8),
    pub subscribe_key_edges_ex: unsafe extern "C" fn(usize, KeyEdgeExFn, usize) -> u64,
    pub set_want_text: extern "C" fn(usize, bool),
    pub drain_typed: unsafe extern "C" fn(*mut u32, usize) -> usize,
    pub pointer_abs: unsafe extern "C" fn(*mut f32, *mut f32, *mut f32, *mut f32),
    pub set_cursor_visible: extern "C" fn(usize, bool),
    pub inject_key: extern "C" fn(usize, u8, bool) -> bool,
    pub pad_vendor: extern "C" fn(u32) -> u8,
}

/// ABI 2.5: Stream pause/flush, 8-slot clip channels with `is_playing`, and 3D spatial audio.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct AudioV25 {
    pub ctx: usize,
    pub stream_pause: unsafe extern "C" fn(usize, u32, bool) -> bool,
    pub stream_flush: unsafe extern "C" fn(usize, u32) -> bool,
    pub clip_play_file_slot: unsafe extern "C" fn(usize, u32, *const c_char, f32) -> bool,
    pub clip_play_pcm_slot:
        unsafe extern "C" fn(usize, u32, u32, u16, *const f32, usize, f32) -> bool,
    pub clip_volume_slot: unsafe extern "C" fn(usize, u32, f32),
    pub clip_stop_slot: unsafe extern "C" fn(usize, u32),
    pub clip_is_playing_slot: unsafe extern "C" fn(usize, u32) -> bool,
    pub spatial_set_listener: unsafe extern "C" fn(usize, f32, f32, f32, f32),
    pub spatial_play_at: unsafe extern "C" fn(
        usize,
        *const f32,
        usize,
        u32,
        u16,
        f32,
        f32,
        f32,
        f32,
        f32,
        f32,
    ) -> u32,
    pub spatial_move_voice: unsafe extern "C" fn(usize, u32, f32, f32, f32) -> bool,
    pub spatial_set_volume: unsafe extern "C" fn(usize, u32, f32) -> bool,
    pub spatial_set_filter: unsafe extern "C" fn(usize, u32, f32) -> bool,
    pub spatial_stop_voice: unsafe extern "C" fn(usize, u32) -> bool,
    pub spatial_is_playing: unsafe extern "C" fn(usize, u32) -> bool,
}

/// ABI 2.5: Custom toast durations, in-memory texture decode/eviction, additive images, line/circle.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Draw2dV25 {
    pub ctx: usize,
    pub notify_for: unsafe extern "C" fn(usize, *const u8, usize, u32),
    pub create_texture_memory: unsafe extern "C" fn(usize, *const u8, usize) -> i32,
    pub release_texture: unsafe extern "C" fn(usize, i32) -> bool,
    pub draw_image_add: unsafe extern "C" fn(usize, i32, f32, f32, f32, f32, u32),
    pub line: unsafe extern "C" fn(usize, f32, f32, f32, f32, f32, u32),
    pub circle: unsafe extern "C" fn(usize, f32, f32, f32, u32),
}

/// ABI 2.5: Script-start filter, bare content mode, mod commands, farewell hooks,
/// Vulkan `vkGetDeviceProcAddr` pointer type without pulling Vulkan crates into `pengvin-mod`.
pub type VkGetDeviceProcAddr =
    unsafe extern "system" fn(usize, *const core::ffi::c_char) -> Option<unsafe extern "system" fn()>;

/// C-ABI frame descriptor handed to registered pre-upscaler Vulkan 3D render hooks.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PreUpscaleFrame {
    pub size: u32,
    pub device: usize,
    pub physical_device: usize,
    pub get_device_proc_addr: Option<VkGetDeviceProcAddr>,
    pub cmd: usize,
    pub color_image: u64,
    pub color_width: u32,
    pub color_height: u32,
    pub depth_image: u64,
    pub motion_image: u64,
    pub output_image: u64,
}

/// Callback invoked right before the external upscaler pass on a recording command buffer.
pub type PreUpscaleHookFn = unsafe extern "C" fn(usize, *const PreUpscaleFrame);

/// ABI 2.5 world lifecycle, script-start filter, mod RPC, farewell hooks,
/// safe entity pool reads, DirectStorage/VFS overrides, and pre-upscaler Vulkan hooks.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct WorldExt {
    pub ctx: usize,
    pub register_script_start_filter: extern "C" fn(ScriptStartFilterFn, usize) -> u64,
    pub unregister_script_start_filter: extern "C" fn(u64) -> bool,
    pub set_bare_content: extern "C" fn(usize, bool),
    pub register_command: unsafe extern "C" fn(*const u8, usize, CommandFn, usize) -> u64,
    pub unregister_command: extern "C" fn(u64) -> bool,
    pub register_farewell: extern "C" fn(FarewellFn, usize) -> u64,
    pub unregister_farewell: extern "C" fn(u64) -> bool,
    /// Copies up to `max_out` `(lo, hi)` entity handle pairs for `kind` (0=Ped,1=Veh,2=Obj,3=Pickup).
    pub world_get_all: unsafe extern "C" fn(u32, *mut [u64; 2], usize) -> usize,
    pub entity_ptr: extern "C" fn(u64, u64) -> usize,
    /// Registers a DirectStorage file-read override `(path_suffix, file_offset, bytes) -> handle`.
    pub vfs_register_override: unsafe extern "C" fn(*const u8, usize, u64, *const u8, usize) -> u64,
    pub vfs_unregister_override: extern "C" fn(u64) -> bool,
    /// Registers a pre-upscaler Vulkan 3D render hook `(callback, user) -> handle`.
    pub register_pre_upscale: extern "C" fn(PreUpscaleHookFn, usize) -> u64,
    pub unregister_pre_upscale: extern "C" fn(u64) -> bool,
}
