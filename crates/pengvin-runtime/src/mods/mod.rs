//! Native Linux mod loader, ABI v1 host runtime, and native Settings bridge.
//!
//! Libraries stay loaded for the lifetime of the process (`dlclose` is intentionally avoided
//! because mods may spawn threads, install hooks, or register callbacks).

pub mod audio;
mod actions;
mod canvases;
mod code;
mod commands;
mod compat;
use pengvin_core::callback as callbacks;
mod config;
mod draw2d;
mod events;
mod fibers;
mod input_ext;
pub(crate) mod native_watch;
mod natives_ext;
mod texture_layers;
mod file_hooks;
mod files;
pub(crate) mod guard;
mod host_net;
mod http;
mod input;
mod input_more;
mod keyboard;
mod last_load;
mod menu;
mod own_bytes;
pub mod pause_rows;
pub(crate) mod natives;
pub mod packages;
mod patches;
mod phone;
mod programs;
mod saved_settings;
pub mod saves;
mod screens;
mod session;
mod window;
mod graphics;
pub use graphics::prepare_frame;
use pengvin_gpu::d3d12x::{texture_layers as layers, texture_override as tex};

use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

use callbacks::{Callbacks, HookKind};
pub use callbacks::Callback;
pub use config::ConfigKind;
pub use saved_settings::{SavedSetting, SavedValue, save_setting, saved_settings};
pub use input_ext::{PAD_MASK_LEFT_TRIGGER, PAD_MASK_RIGHT_TRIGGER};
pub use last_load::{LastLoad, last_loads};
pub use packages::{
    DiscoveredMod, HookCollision, ModFile, ModStatus, PackagePlan, data_dir,
    discover as discover_packages, inventory, migrate_legacy_state,
    save_enabled_override, switched_on,
};
pub use pengvin_mod as api;
pub use pengvin_mod::input::{Pad, PadVendor};
pub use pengvin_mod::overlay::{MeshVertex, Overlay, Utf8};

/// One mod config item projected for the native Settings → PengVIn → Mods tab.
#[derive(Clone, Debug)]
pub struct ModConfigRow {
    pub id: u32,
    pub key: String,
    pub label: String,
    pub description: String,
    pub kind: ConfigKind,
}

/// One mod hotkey binding projected for the native Settings → PengVIn → Mods tab.
#[derive(Clone, Debug)]
pub struct ModHotkeyRow {
    pub id: u32,
    pub action_id: String,
    pub label: String,
    pub description: String,
    pub key_display: String,
    pub pad_display: String,
    pub combined_display: String,
    pub conflicts: Vec<String>,
    pub capturing: bool,
}

/// Per-mod section of settings and hotkeys for the native Settings → PengVIn → Mods tab.
#[derive(Clone, Debug)]
pub struct ModSettingsSection {
    pub mod_id: String,
    pub mod_name: String,
    pub configs: Vec<ModConfigRow>,
    pub hotkeys: Vec<ModHotkeyRow>,
}

use api::actions::{ActionDesc, ActionId, ActionsApi, ActionsExtApi, KeyChord, PadChord};
use api::config::ConfigApi;
use api::events::{FileWatcher, PreUpscaleHookFn, WorldApi};
use api::ext::{Draw2dApi, FibersApi, InputExtApi, NativesExtApi};
use api::gpu::{
    CardGrabNotifyFn, CardGrabTakeFn, CustomBc7PatchFn, ExternalOverlayProviderFn, GpuExtApi,
};
use api::hooks::{
    GuardedFn, HookCallback, HooksApi, MemoryApi, MemoryExtApi, NativesApi, ScriptObserverFn,
};
use api::layers::TextureLayersApi;
use api::programs::ProgramsApi;
use api::{ABI_VERSION, ENTRY_SYMBOL, EntryFn, HostApi, LogLevel, ModCallbacks};

const MAX_LOG_BYTES: usize = 8192;
const MAX_TOAST_BYTES: usize = 1024;
const MAX_PATTERN_BYTES: usize = 2048;
const MAX_PATCH_BYTES: usize = 4096;
const MAX_DETOUR_EXPECTED: usize = 64;
const MAX_STUB_BYTES: usize = 4096;
const MAX_VFS_PATH_BYTES: usize = 4096;
const MAX_VFS_DATA_BYTES: usize = 64 << 20;

const KEY_REPEAT_DELAY: Duration = Duration::from_millis(400);
const KEY_REPEAT_INTERVAL: Duration = Duration::from_millis(60);

/// Host-supplied audio, VFS, VRAM, and GPU callbacks passed into [`load`].
#[derive(Clone, Copy)]
pub struct HostServices {
    pub play_clip: audio::Play,
    pub open_stream: audio::OpenStream,
    pub register_pcm_tap: audio::RegisterPcmTap,
    pub unregister_pcm_tap: audio::UnregisterPcmTap,
    pub clear_pcm_taps: fn(),
    pub register_vfs_override: fn(Arc<Callbacks>, &str, u64, &[u8]) -> u64,
    pub unregister_vfs_override: fn(u64) -> bool,
    pub clear_vfs_overrides: fn(),
    pub register_pre_upscale: fn(Callback<PreUpscaleHookFn>) -> u64,
    pub unregister_pre_upscale: fn(u64) -> bool,
    pub clear_pre_upscale: fn(),
    pub notify_vram_write: fn(usize, usize) -> u64,
    /// Ends the title as the pause menu's Exit Game does; `None` where nothing can.
    pub exit_game: Option<fn(&'static str)>,
    pub graphics: bool,
}

impl HostServices {
    unsafe fn override_file(&self, owner: &Arc<Callbacks>, path: Utf8, offset: u64, data: *const u8, len: usize) -> u64 {
        if !(1..=MAX_VFS_DATA_BYTES).contains(&len) || data.is_null() || (data as usize).checked_add(len).is_none() {
            return 0;
        }
        let Some(suffix) = (unsafe { path.text(MAX_VFS_PATH_BYTES) }).filter(|s| !s.is_empty()) else {
            return 0;
        };
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        owner.register(HookKind::Override, || (self.register_vfs_override)(owner.clone(), suffix, offset, bytes))
    }

    fn upscale(&self, owner: &Arc<Callbacks>, callback: PreUpscaleHookFn, user: usize) -> u64 {
        owner.register(HookKind::Upscale, || (self.register_pre_upscale)(owner.bind(callback, user)))
    }

    fn stop_upscale(&self, owner: &Callbacks) {
        for handle in owner.close(HookKind::Upscale) {
            (self.unregister_pre_upscale)(handle);
        }
    }

    pub fn noop() -> Self {
        fn noop_play(_: u32, _: u16, _: &[f32], _: f32) -> Option<Box<dyn audio::Clip>> {
            None
        }
        fn noop_open_stream(_: u32, _: u16, _: f32) -> Option<Box<dyn audio::StreamSink>> {
            None
        }
        fn noop_reg_tap(_: audio::PcmTap) -> u64 {
            0
        }
        fn noop_unreg_u64(_: u64) -> bool {
            false
        }
        fn noop_clear() {}
        fn noop_reg_vfs(_: Arc<Callbacks>, _: &str, _: u64, _: &[u8]) -> u64 {
            0
        }
        fn noop_reg_pre(_: Callback<PreUpscaleHookFn>) -> u64 {
            0
        }
        fn noop_vram_write(_: usize, _: usize) -> u64 {
            0
        }
        Self {
            play_clip: noop_play,
            open_stream: noop_open_stream,
            register_pcm_tap: noop_reg_tap,
            unregister_pcm_tap: noop_unreg_u64,
            clear_pcm_taps: noop_clear,
            register_vfs_override: noop_reg_vfs,
            unregister_vfs_override: noop_unreg_u64,
            clear_vfs_overrides: noop_clear,
            register_pre_upscale: noop_reg_pre,
            unregister_pre_upscale: noop_unreg_u64,
            clear_pre_upscale: noop_clear,
            notify_vram_write: noop_vram_write,
            exit_game: None,
            graphics: false,
        }
    }

    fn audio_host(self) -> audio::AudioHost {
        audio::AudioHost {
            play_clip: self.play_clip,
            open_stream: self.open_stream,
            register_pcm_tap: self.register_pcm_tap,
            unregister_pcm_tap: self.unregister_pcm_tap,
        }
    }
}

struct ScriptObserverEntry {
    handle: u64,
    owner: usize,
    cb: ScriptObserverFn,
    user: usize,
    removed: AtomicBool,
    dispatch: Mutex<()>,
}

type ObserverList = Vec<Arc<ScriptObserverEntry>>;

#[derive(Default)]
struct ScriptObservers {
    next: AtomicU64,
    count: AtomicUsize,
    entries: Mutex<Arc<ObserverList>>,
}

impl ScriptObservers {
    fn edit<T>(&self, change: impl FnOnce(&mut ObserverList) -> T) -> T {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let result = change(Arc::make_mut(&mut entries));
        self.count.store(entries.len(), Ordering::Release);
        result
    }

    fn register(&self, owner: usize, cb: ScriptObserverFn, user: usize) -> u64 {
        let handle = self.next.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if handle != 0 {
            let entry = Arc::new(ScriptObserverEntry {
                handle,
                owner,
                cb,
                user,
                removed: AtomicBool::new(false),
                dispatch: Mutex::new(()),
            });
            self.edit(|e| e.push(entry));
        }
        handle
    }

    fn unregister(&self, owner: usize, handle: u64) -> bool {
        let Some(entry) = self.edit(|entries| {
            let i = entries.iter().position(|e| e.handle == handle && e.owner == owner)?;
            Some(entries.remove(i))
        }) else {
            return false;
        };
        entry.removed.store(true, Ordering::Release);
        if !natives::on_script_thread() {
            drop(entry.dispatch.lock().unwrap_or_else(|e| e.into_inner()));
        }
        true
    }

    fn has_any(&self) -> bool {
        self.count.load(Ordering::Acquire) != 0
    }

    fn notify(&self, thread: usize, frame: u32) -> bool {
        if !self.has_any() {
            return false;
        }
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut wants_more = false;
        natives::during_tick(|| {
            for entry in entries.iter() {
                let _dispatch = entry.dispatch.lock().unwrap_or_else(|e| e.into_inner());
                if !entry.removed.load(Ordering::Acquire) {
                    wants_more |= unsafe { (entry.cb)(entry.user, thread, frame) };
                }
            }
        });
        wants_more
    }
}

struct LogWorkerState {
    closed: bool,
    tx: Option<mpsc::Sender<(String, String)>>,
    thread: Option<JoinHandle<()>>,
}

/// Asynchronous per-mod log writer backed by `<root>/.pengvin/logs/<mod-id>.log`.
///
/// Spawns its background writer thread lazily on the first log line so silent sessions and
/// tests incur zero thread overhead.
struct LogWorker {
    root: PathBuf,
    state: Mutex<LogWorkerState>,
}

impl LogWorker {
    fn new(root: PathBuf) -> Self {
        Self {
            root,
            state: Mutex::new(LogWorkerState {
                closed: false,
                tx: None,
                thread: None,
            }),
        }
    }

    fn write_line(&self, mod_id: &str, level: LogLevel, msg: &str) {
        let tag = match level {
            LogLevel::Error => {
                tracing::error!(mod_id, "{msg}");
                "ERROR"
            }
            LogLevel::Warn => {
                tracing::warn!(mod_id, "{msg}");
                "WARN"
            }
            LogLevel::Info => "INFO",
            LogLevel::Debug => "DEBUG",
        };
        let line = format!("[{tag}] {msg}");
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        if state.tx.is_none() {
            let (tx, rx) = mpsc::channel::<(String, String)>();
            let root = self.root.clone();
            match std::thread::Builder::new()
                .name("mod-log".into())
                .spawn(move || {
                    let mut files: HashMap<String, std::fs::File> = HashMap::new();
                    for (id, text) in rx {
                        let file = match files.entry(id) {
                            std::collections::hash_map::Entry::Occupied(occ) => occ.into_mut(),
                            std::collections::hash_map::Entry::Vacant(vac) => {
                                let Ok(path) = packages::mod_log_path(&root, vac.key()) else {
                                    continue;
                                };
                                let Ok(opened) =
                                    OpenOptions::new().create(true).append(true).open(&path)
                                else {
                                    continue;
                                };
                                vac.insert(opened)
                            }
                        };
                        let _ = writeln!(file, "{text}");
                    }
                }) {
                Ok(handle) => {
                    state.tx = Some(tx);
                    state.thread = Some(handle);
                }
                Err(_) => return,
            }
        }
        if let Some(tx) = &state.tx {
            let _ = tx.send((mod_id.to_owned(), line));
        }
    }

    fn shutdown(&self) {
        let thread = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closed = true;
            state.tx.take();
            state.thread.take()
        };
        if let Some(handle) = thread {
            let _ = handle.join();
        }
    }
}

struct PinnedHostApi(Box<HostApi>);

// SAFETY: `HostApi` is immutable after construction and its embedded `Utf8` views point to
// pinned immutable strings inside the sibling `Box<ModContext>`.
unsafe impl Send for PinnedHostApi {}
unsafe impl Sync for PinnedHostApi {}

struct StagingSlot(Mutex<Option<patches::Changes>>);

// SAFETY: `patches::Changes` is accessed exclusively under its mutex during serial `load()`
// initialization and cleared (`None`) before `ModRuntime` is published; any `gate` pointers
// stored inside `Changes` point to process-live `AtomicU64` gates per the ABI v1 contract.
unsafe impl Send for StagingSlot {}
unsafe impl Sync for StagingSlot {}

struct Session {
    legacy: Arc<Callbacks>,
    services: HostServices,
    actions: actions::ActionRegistry,
    config: config::ConfigRegistry,
    toasts: menu::ToastQueue,
    staging: StagingSlot,
    script_observers: ScriptObservers,
    fibers: fibers::Scheduler,
    events_bus: events::Bus,
    input_state: input::InputState,
    log_worker: LogWorker,
    extent: AtomicU64,
    canvases: canvases::Registry,
    exit_requested: AtomicBool,
}

impl Session {
    fn shutdown(&self, loaded: &[Loaded]) {
        self.services.stop_upscale(&self.legacy);
        for m in loaded.iter().rev() {
            // Stop console callbacks before the mod can free their state.
            for command in &m.commands {
                command.close();
            }
            m.ctx.close(self, Some(&m.callbacks));
        }
        self.fibers.shutdown();
        self.input_state.clear();
        self.actions.clear_held();
        (self.services.clear_pcm_taps)();
        (self.services.clear_vfs_overrides)();
        (self.services.clear_pre_upscale)();
        self.log_worker.shutdown();
    }
}

struct ModContext {
    calls: Arc<Callbacks>,
    identity: LoadedMod,
    data_dir: String,
    mod_dir: String,
    title_dir: String,
    commands: commands::Pending,
    draw2d: draw2d::Client,
    input: input::Client,
    audio: audio::Client,
    events: events::Client,
    watchers: file_hooks::Watchers,
    screens: screens::Watchers,
    graphics: graphics::Graphics,
    code: code::Code,
    /// Its programs may have the network: see [`DiscoveredMod::network`].
    network: bool,
    host_net: host_net::Listeners,
    http: http::Requests,
    session: std::sync::Weak<Session>,
    faults_left_script_lock: AtomicUsize,
    ticks_left_script_lock: AtomicUsize,
}

/// Where `raw`, relative to `mod_dir` or absolute, leads with links followed; `None` if nothing is
/// there or it is in neither of a mod's two folders.
fn own_path(mod_dir: &Path, data_dir: &Path, raw: &str) -> Option<PathBuf> {
    if raw.is_empty() || raw.contains('\0') {
        return None;
    }
    let path = mod_dir.join(raw.replace('\\', "/")).canonicalize().ok()?;
    let own = |dir: &Path| dir.canonicalize().is_ok_and(|dir| path.starts_with(dir));
    (own(mod_dir) || own(data_dir)).then_some(path)
}

fn worth_a_warning(count: &AtomicUsize) -> Option<usize> {
    let times = count.fetch_add(1, Ordering::Relaxed) + 1;
    (times <= 8 || times.is_power_of_two()).then_some(times)
}

impl ModContext {
    /// # Safety
    /// `self` must be pinned on the heap and outlive all uses of the returned [`HostApi`].
    unsafe fn build_host_api(&self, base: usize, image_size: u32, timestamp: u32) -> HostApi {
        let ctx_ptr = std::ptr::from_ref(self) as usize;
        HostApi {
            abi_version: ABI_VERSION,
            size: size_of::<HostApi>() as u32,
            title_base: base,
            title_image_size: image_size,
            title_timestamp: timestamp,
            mod_id: Utf8::new(&self.identity.id),
            data_dir: Utf8::new(&self.data_dir),
            ctx: ctx_ptr,
            log: log_ffi,
            toast: toast_ffi,
            actions: ActionsApi {
                ctx: ctx_ptr,
                register: actions_register_ffi,
            },
            config: ConfigApi {
                ctx: ctx_ptr,
                register_bool: config::register_bool,
                register_int: config::register_int,
                register_float: config::register_float,
                register_choice: config::register_choice,
                register_button: config::register_button,
                get_bool: config::get_bool,
                set_bool: config::set_bool,
                get_int: config::get_int,
                set_int: config::set_int,
                get_float: config::get_float,
                set_float: config::set_float,
                get_choice: config::get_choice,
                set_choice: config::set_choice,
            },
            natives: NativesApi {
                resolve: natives::resolve_ffi,
                exists: natives::exists,
                invoke: natives::invoke,
                on_script_thread: natives::on_script_thread,
                script_thread: natives::script_thread_ffi,
            },
            memory: MemoryApi {
                read: memory_read_ffi,
                write: memory_write_ffi,
                is_readable: memory_is_readable_ffi,
                find_pattern: memory_find_pattern_ffi,
                call_win64: memory_call_win64_ffi,
                title_tls_block: memory_title_tls_block_ffi,
                win32_tid: memory_win32_tid_ffi,
            },
            hooks: HooksApi {
                ctx: ctx_ptr,
                stage_patch: hooks_stage_patch_ffi,
                stage_entry: hooks_stage_entry_ffi,
                stage_call: hooks_stage_call_ffi,
                install_detour: hooks_install_detour_ffi,
                remove_detour: hooks_remove_detour_ffi,
                trampoline_for: hooks_trampoline_for_ffi,
                alloc_near_stub: hooks_alloc_near_stub_ffi,
            },
            // SAFETY: `self` is pinned for the lifetime of `HostApi`.
            input: unsafe { self.input.api() },
            audio: unsafe { self.audio.api() },
            events: unsafe { self.events.api() },
            world: WorldApi {
                ctx: ctx_ptr,
                watch_files: world_watch_files_ffi,
                unwatch_files: world_unwatch_files_ffi,
                register_vfs_override: world_register_vfs_override_ffi,
                unregister_vfs_override: world_unregister_vfs_override_ffi,
                register_pre_upscale: world_register_pre_upscale_ffi,
                unregister_pre_upscale: world_unregister_pre_upscale_ffi,
            },
            mod_dir: Utf8::new(&self.mod_dir),
            actions_ext: ActionsExtApi {
                ctx: ctx_ptr,
                is_down: actions_ext_is_down_ffi,
                get_binding: actions_ext_get_binding_ffi,
                format_binding: actions_ext_format_binding_ffi,
            },
            memory_ext: MemoryExtApi {
                ctx: ctx_ptr,
                run_guarded: memory_ext_run_guarded_ffi,
                current_script_thread: memory_ext_current_script_thread_ffi,
                register_script_observer: memory_ext_register_script_observer_ffi,
                unregister_script_observer: memory_ext_unregister_script_observer_ffi,
                patch_live: memory_ext_patch_live_ffi,
                output_size: memory_ext_output_size_ffi,
            },
            gpu_ext: GpuExtApi {
                ctx: ctx_ptr,
                set_external_overlay: gpu_ext_set_external_overlay_ffi,
                card_grab_set_notify: gpu_ext_card_grab_set_notify_ffi,
                card_grab_last_extent: gpu_ext_card_grab_last_extent_ffi,
                card_grab_request_cropped: gpu_ext_card_grab_request_cropped_ffi,
                card_grab_has_ready: gpu_ext_card_grab_has_ready_ffi,
                card_grab_take_cropped: gpu_ext_card_grab_take_cropped_ffi,
                tex_set_enabled: gpu_ext_tex_set_enabled_ffi,
                tex_enabled: gpu_ext_tex_enabled_ffi,
                tex_set_mask_colours_styled: gpu_ext_tex_set_mask_colours_styled_ffi,
                tex_set_eye_scope: gpu_ext_tex_set_eye_scope_ffi,
                tex_set_eye_colour: gpu_ext_tex_set_eye_colour_ffi,
                tex_set_player_eye: gpu_ext_tex_set_player_eye_ffi,
                tex_private_eye_texture: gpu_ext_tex_private_eye_texture_ffi,
                tex_register_custom_bc7: gpu_ext_tex_register_custom_bc7_ffi,
                tex_bump_custom_bc7: gpu_ext_tex_bump_custom_bc7_ffi,
            },
            fibers: FibersApi {
                ctx: ctx_ptr,
                spawn: fibers::spawn_ffi,
                cancel: fibers::cancel_ffi,
                wait: fibers::wait,
            },
            draw2d: Draw2dApi {
                ctx: ctx_ptr,
                rect: draw2d::rect_ffi,
                line: draw2d::line_ffi,
                circle: draw2d::circle_ffi,
                text: draw2d::text_ffi,
                create_texture: draw2d::create_texture_ffi,
                create_texture_memory: draw2d::create_texture_memory_ffi,
                release_texture: draw2d::release_texture_ffi,
                draw_image: draw2d::draw_image_ffi,
                draw_image_add: draw2d::draw_image_add_ffi,
            },
            input_ext: InputExtApi {
                ctx: ctx_ptr,
                block_key: input_ext::block_key_ffi,
                inject_key: input_ext::inject_key_ffi,
                set_want_text: input_ext::set_want_text_ffi,
                drain_typed: input_ext::drain_typed_ffi,
                focus_held: input_ext::focus_held_ffi,
                set_pad_keys: input_ext::set_pad_keys_ffi,
            },
            natives_ext: NativesExtApi {
                ctx: ctx_ptr,
                count: natives_ext::count_ffi,
                name_of: natives_ext::name_of_ffi,
                find_pattern_all: natives_ext::find_pattern_all_ffi,
            },
            texture_layers: TextureLayersApi {
                ctx: ctx_ptr,
                set: texture_layers::set_ffi,
                clear: texture_layers::clear_ffi,
                laid: texture_layers::laid_ffi,
            },
            screens: self.screens.api(),
            programs: ProgramsApi {
                ctx: usize::from(self.network),
                run: programs::run,
            },
            register_command: Some(commands::register),
            title_dir: Utf8::new(&self.title_dir),
            session: session::api(ctx_ptr),
            regions: pengvin_mod::regions::RegionsApi {
                ctx: ctx_ptr,
                query: regions_query_ffi,
            },
            detours: pengvin_mod::detours::DetoursApi {
                ctx: ctx_ptr,
                install: detours_install_ffi,
                remove: detours_remove_ffi,
                set_enabled: detours_set_enabled_ffi,
                set_target_enabled: detours_set_target_enabled_ffi,
            },
            code: code::api(ctx_ptr),
            input_more: unsafe { input_more::api(&self.input) },
            pause_menu: unsafe { pause_rows::api(ctx_ptr) },
            native_watch: pengvin_mod::native_watch::NativeWatchApi {
                ctx: ctx_ptr,
                watch: native_watch::watch_ffi,
                unwatch: native_watch::unwatch_ffi,
            },
            keyboard: keyboard::api(ctx_ptr),
            net: pengvin_mod::net::HostNetApi {
                ctx: ctx_ptr,
                listen_host_loopback: host_net::listen_host_loopback_ffi,
            },
            saves: pengvin_mod::saves::SavesApi {
                ctx: ctx_ptr,
                watch: saves::watch_ffi,
                unwatch: saves::unwatch_ffi,
                read_now: saves::read_now_ffi,
            },
            detours_more: pengvin_mod::detours::DetoursMoreApi {
                ctx: ctx_ptr,
                original_bytes: own_bytes::original_bytes_ffi,
            },
            window: unsafe { window::api(&self.input) },
            http: pengvin_mod::net::HttpApi {
                ctx: ctx_ptr,
                get: http::get_ffi,
                cancel: http::cancel_ffi,
            },
            phone: phone::api(ctx_ptr),
            files: files::api(ctx_ptr),
        }
    }

    fn owner(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }

    fn close(&self, session: &Session, callbacks: Option<&ModCallbacks>) {
        if !self.events.close() { return; }
        let services = &session.services;
        self.screens.close();
        phone::close_owner(&self.calls);
        if services.graphics { tex::release_custom_bc7(&self.calls, callbacks.is_some()); }
        self.watchers.unwatch_all();
        self.audio.stop_taps();
        session.script_observers.edit(|e| e.retain(|r| r.owner != self.owner()));
        saves::watchers().close_owner(self.owner());
        native_watch::close_owner(self.owner());
        self.graphics.close();
        self.http.close();
        services.stop_upscale(&self.calls);
        if let Some(cb) = callbacks {
            if let Some(stop) = cb.shutdown {
                unsafe { stop(cb.user) };
            }
        } else {
            if let Some(changes) = session.staging.0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                changes.rollback_mod(&self.identity.id);
            }
            session.actions.rollback_mod(&self.identity.id);
            session.config.rollback_mod(&self.identity.id);
        }
        self.calls.retire();
        session.canvases.close(self.owner());
        pause_rows::release_owner(self.owner());
        for handle in self.calls.close(HookKind::Override) {
            (services.unregister_vfs_override)(handle);
        }
        files::close_owner(&self.calls);
        session.fibers.cancel_owner(self.owner());
        self.draw2d.close();
        if services.graphics { layers::clear_owner(self.owner()); }
        self.input.close();
        self.audio.close();
        self.code.close();
        self.host_net.close();
        let _ = patches::remove_all_for_mod(&self.identity.id);
    }
}

// --- Core & Toast FFI trampolines ---

// SAFETY: `ctx` is a live pinned `ModContext` pointer when non-zero.
unsafe fn mod_ctx<'a>(ctx: usize) -> Option<&'a ModContext> {
    unsafe { (ctx as *const ModContext).as_ref() }.filter(|c| !c.calls.retired())
}

struct Caller<'a> {
    context: &'a ModContext,
    session: Arc<Session>,
}

impl std::ops::Deref for Caller<'_> {
    type Target = ModContext;

    fn deref(&self) -> &ModContext {
        self.context
    }
}

unsafe fn caller<'a>(ctx: usize) -> Option<Caller<'a>> {
    let context = unsafe { mod_ctx(ctx) }?;
    Some(Caller { context, session: context.session.upgrade()? })
}

unsafe extern "C" fn log_ffi(ctx: usize, level: u8, msg: Utf8) {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return;
    };
    let Some(text) = (unsafe { msg.text(MAX_LOG_BYTES) }) else {
        return;
    };
    c.session.log_worker
        .write_line(&c.identity.id, LogLevel::from_u8(level), text);
}

unsafe extern "C" fn toast_ffi(ctx: usize, msg: Utf8, duration_ms: u32) {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return;
    };
    let Some(text) = (unsafe { msg.text(MAX_TOAST_BYTES) }) else {
        return;
    };
    c.session.toasts.push(text, duration_ms);
}

// --- Actions FFI trampoline ---

unsafe extern "C" fn actions_register_ffi(ctx: usize, desc: *const ActionDesc) -> ActionId {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return 0;
    };
    if desc.is_null() || !desc.is_aligned() {
        return 0;
    }
    // SAFETY: check the leading `size` field before reading the full `ActionDesc`.
    let size = unsafe { (&raw const (*desc).size).read() };
    if (size as usize) < size_of::<ActionDesc>() {
        return 0;
    }
    // SAFETY: `desc` is aligned, non-null, and covers at least `size_of::<ActionDesc>()`.
    let desc_ref = unsafe { &*desc };
    unsafe { c.session.actions.register(&c.identity.id, desc_ref) }
}

unsafe extern "C" fn actions_ext_is_down_ffi(ctx: usize, id: ActionId) -> bool {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return false;
    };
    c.session.actions.is_action_down(id, c.input.state())
}

unsafe extern "C" fn actions_ext_get_binding_ffi(
    ctx: usize,
    id: ActionId,
    out_key: *mut KeyChord,
    out_pad: *mut PadChord,
) -> bool {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return false;
    };
    if (!out_key.is_null() && !out_key.is_aligned())
        || (!out_pad.is_null() && !out_pad.is_aligned())
    {
        return false;
    }
    let Some((key, pad)) = c.session.actions.get_binding(id) else {
        return false;
    };
    if !out_key.is_null() {
        // SAFETY: validated non-null and aligned writable slot lent by the caller.
        unsafe { out_key.write(key) };
    }
    if !out_pad.is_null() {
        // SAFETY: validated non-null and aligned writable slot lent by the caller.
        unsafe { out_pad.write(pad) };
    }
    true
}

unsafe extern "C" fn actions_ext_format_binding_ffi(
    ctx: usize,
    id: ActionId,
    buf: *mut u8,
    cap: usize,
) -> usize {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return 0;
    };
    let Some(formatted) = c.session.actions.format_binding(id) else {
        return 0;
    };
    let bytes = formatted.as_bytes();
    if !buf.is_null() && cap > 0 {
        let n = bytes.len().min(cap);
        // SAFETY: caller lends writable `buf[..cap]`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, n) };
    }
    bytes.len()
}

// --- Memory FFI trampolines ---

unsafe extern "C" fn memory_read_ffi(address: usize, out: *mut u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if out.is_null()
        || len > isize::MAX as usize
        || (out as usize).checked_add(len).is_none()
        || address
            .checked_add(len)
            .and_then(|end| end.checked_add(15))
            .is_none()
    {
        return false;
    }
    // SAFETY: `out` is non-null, `len <= isize::MAX`, and `[out, out + len)` does not wrap.
    pengvin_loader::title_read::read(address as u64, unsafe {
        std::slice::from_raw_parts_mut(out, len)
    })
}

static NOTIFY_VRAM_WRITE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn memory_write_ffi(address: usize, data: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if data.is_null()
        || len > isize::MAX as usize
        || (data as usize).checked_add(len).is_none()
        || address.checked_add(len).is_none()
    {
        return false;
    }
    // SAFETY: `data` is non-null, `len <= isize::MAX`, and `[data, data + len)` does not wrap.
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    let ok = pengvin_loader::title_read::write(address, slice);
    if ok {
        let notify = NOTIFY_VRAM_WRITE.load(Ordering::Acquire);
        if notify != 0 {
            // SAFETY: `NOTIFY_VRAM_WRITE` is populated exclusively from `HostServices.notify_vram_write`.
            let f: fn(usize, usize) -> u64 = unsafe { std::mem::transmute(notify) };
            let _ = f(address, len);
        }
    }
    ok
}

extern "C" fn memory_is_readable_ffi(address: usize, len: usize) -> bool {
    pengvin_loader::title_read::is_readable(address, len)
}

unsafe extern "C" fn memory_find_pattern_ffi(start: usize, len: usize, pattern: Utf8) -> usize {
    let Some(pat) = (unsafe { pattern.text(MAX_PATTERN_BYTES) }) else {
        return 0;
    };
    if pat.is_empty() {
        return 0;
    }
    pengvin_loader::title_read::find_pattern(start, len, pat).unwrap_or(0)
}

unsafe extern "C" fn memory_call_win64_ffi(
    func: usize,
    args: *const u64,
    arg_count: usize,
    out_rax: *mut u64,
    out_signal: *mut u32,
) -> bool {
    if func == 0
        || arg_count > 8
        || (arg_count > 0 && (args.is_null() || !args.is_aligned()))
        || (!out_rax.is_null() && !out_rax.is_aligned())
        || (!out_signal.is_null() && !out_signal.is_aligned())
    {
        return false;
    }
    let mut padded = [0u64; 8];
    if arg_count > 0 {
        // SAFETY: `args` is non-null, aligned, and holds `arg_count <= 8` `u64` values.
        let src = unsafe { std::slice::from_raw_parts(args, arg_count) };
        padded[..arg_count].copy_from_slice(src);
    }
    match unsafe { crate::script_hook::call_title_guarded(func, &padded) } {
        Ok(rax) => {
            if !out_rax.is_null() {
                // SAFETY: non-null, aligned writable slot lent by the caller.
                unsafe { out_rax.write(rax) };
            }
            if !out_signal.is_null() {
                unsafe { out_signal.write(0) };
            }
            true
        }
        Err(fault) => {
            if !out_signal.is_null() {
                unsafe { out_signal.write(fault.sig) };
            }
            false
        }
    }
}

extern "C" fn memory_title_tls_block_ffi() -> usize {
    pengvin_loader::title_read::title_tls_block()
}

extern "C" fn memory_win32_tid_ffi() -> u32 {
    pengvin_loader::title_read::win32_tid()
}

// --- Regions FFI trampoline (ABI v1.6) ---

/// The answer for `at`, as `pengvin_memory_region_t` lays it out.
fn region_at(at: usize) -> Option<pengvin_mod::regions::MemoryRegion> {
    use pengvin_mod::regions as r;
    use pengvin_win32::winmem::{self, Holder};
    let (info, holder) = winmem::describe_all(at)?;
    Some(r::MemoryRegion {
        size: r::MemoryRegion::SIZE_V1_6,
        owner: match holder {
            Holder::Free => 0,
            Holder::Title => r::OWNER_TITLE,
            Holder::Image => r::OWNER_IMAGE,
            Holder::Host => r::OWNER_HOST,
        },
        base: info.BaseAddress as usize,
        allocation_base: info.AllocationBase as usize,
        region_size: info.RegionSize as u64,
        state: info.State,
        protect: if info.State == r::MEM_COMMIT {
            info.Protect
        } else {
            0
        },
        allocation_protect: info.AllocationProtect,
        kind: info.Type,
    })
}

unsafe extern "C" fn regions_query_ffi(
    _ctx: usize,
    addr: usize,
    out: *mut pengvin_mod::regions::MemoryRegion,
) -> bool {
    if out.is_null() {
        return false;
    }
    // SAFETY: the caller lends `out` with at least its `size` field.
    let size = unsafe { out.cast::<u32>().read_unaligned() };
    if size < pengvin_mod::regions::MemoryRegion::SIZE_V1_6 {
        return false;
    }
    let Some(region) = region_at(addr) else {
        return false;
    };
    let len = (size as usize).min(size_of::<pengvin_mod::regions::MemoryRegion>());
    // SAFETY: the caller's `size` says `out` holds at least `len` bytes; only those are written,
    // and `size` itself is left as the caller set it.
    unsafe {
        let from = (&raw const region).cast::<u8>().add(4);
        std::ptr::copy_nonoverlapping(from, out.cast::<u8>().add(4), len - 4);
    }
    true
}

// --- MemoryExt FFI trampolines (ABI v1.1) ---

unsafe extern "C" fn memory_ext_run_guarded_ffi(
    ctx: usize,
    func: GuardedFn,
    arg: usize,
    out_signal: *mut u32,
    out_addr: *mut usize,
) -> bool {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return false;
    };
    if (!out_signal.is_null() && !out_signal.is_aligned())
        || (!out_addr.is_null() && !out_addr.is_aligned())
    {
        return false;
    }
    let mark = crate::script_hook::ScriptLockMark::take();
    // SAFETY: `func` is a caller-supplied non-unwinding C callback.
    match unsafe { guard::run_guarded(func, arg) } {
        Ok(()) => {
            if !out_signal.is_null() {
                unsafe { out_signal.write(0) };
            }
            if !out_addr.is_null() {
                unsafe { out_addr.write(0) };
            }
            true
        }
        Err((sig, rip)) => {
            if let Some(mark) = mark {
                let released = mark.restore();
                if released > 0
                    && let Some(times) = worth_a_warning(&c.faults_left_script_lock)
                {
                    tracing::warn!(
                        mod_id = %c.identity.id,
                        released,
                        times,
                        signal = sig,
                        at = %pengvin_loader::crash::locate(rip),
                        "mods: restored script lock after a fault in a mod's guarded code"
                    );
                }
            }
            if !out_signal.is_null() {
                unsafe { out_signal.write(sig) };
            }
            if !out_addr.is_null() {
                unsafe { out_addr.write(rip) };
            }
            false
        }
    }
}

unsafe extern "C" fn memory_ext_current_script_thread_ffi(ctx: usize) -> usize {
    if unsafe { mod_ctx(ctx) }.is_none() {
        return 0;
    }
    crate::script_hook::current_script_thread()
}

unsafe extern "C" fn memory_ext_register_script_observer_ffi(
    ctx: usize,
    cb: Option<ScriptObserverFn>,
    user: usize,
) -> u64 {
    let (Some(c), Some(cb)) = (unsafe { caller(ctx) }, cb) else {
        return 0;
    };
    c.calls.install(|| c.session.script_observers.register(c.owner(), cb, user))
}

unsafe extern "C" fn memory_ext_unregister_script_observer_ffi(ctx: usize, handle: u64) -> bool {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return false;
    };
    c.session.script_observers.unregister(c.owner(), handle)
}

unsafe extern "C" fn memory_ext_patch_live_ffi(
    ctx: usize,
    addr: usize,
    expected: *const u8,
    new_bytes: *const u8,
    len: usize,
) -> bool {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return false;
    };
    if c.calls.closed()
        || addr < 0x1_0000
        || len == 0
        || len > MAX_PATCH_BYTES
        || new_bytes.is_null()
        || addr.checked_add(len).is_none()
        || (new_bytes as usize).checked_add(len).is_none()
        || (!expected.is_null() && (expected as usize).checked_add(len).is_none())
    {
        return false;
    }
    // SAFETY: validated non-null and non-wrapping slices lent synchronously by caller.
    let new = unsafe { std::slice::from_raw_parts(new_bytes, len) };
    let exp = (!expected.is_null()).then(|| unsafe { std::slice::from_raw_parts(expected, len) });
    if let Some(exp) = exp {
        let mut current = vec![0u8; len];
        if !pengvin_loader::title_read::read(addr as u64, &mut current) || current != exp {
            return false;
        }
    } else if !pengvin_loader::title_read::is_readable(addr, len) {
        return false;
    }
    let mut matched = true;
    // SAFETY: `addr..addr + len` is verified mapped and readable; `patch_reporting` temporarily
    // adds PROT_WRITE and restores original page protections.
    let res = unsafe {
        pengvin_linux::mem::patch_reporting(addr, len, |dst| {
            if let Some(exp) = exp
                && dst != exp
            {
                matched = false;
                return;
            }
            dst.copy_from_slice(new);
        })
    };
    match res {
        Ok(()) => matched,
        Err(why) => {
            tracing::warn!(
                mod_id = %c.identity.id,
                addr = format_args!("{addr:#x}"),
                len,
                %why,
                "mods: patch_live failed"
            );
            false
        }
    }
}

unsafe extern "C" fn memory_ext_output_size_ffi(ctx: usize, out_w: *mut u32, out_h: *mut u32) {
    if unsafe { mod_ctx(ctx) }.is_none() {
        return;
    }
    let (w, h) = pengvin_game::resolution::output();
    if !out_w.is_null() && out_w.is_aligned() {
        unsafe { out_w.write(w) };
    }
    if !out_h.is_null() && out_h.is_aligned() {
        unsafe { out_h.write(h) };
    }
}

// --- GpuExt FFI trampolines (ABI v1.1) ---

unsafe fn graphics_ctx<'a>(ctx: usize) -> Option<Caller<'a>> {
    unsafe { caller(ctx) }.filter(|c| c.session.services.graphics && !c.calls.closed())
}

unsafe extern "C" fn gpu_ext_set_external_overlay_ffi(
    ctx: usize,
    provider: Option<ExternalOverlayProviderFn>,
    user: usize,
) {
    let Some(c) = (unsafe { graphics_ctx(ctx) }) else {
        return;
    };
    c.calls.install(|| c.graphics.set_overlay(provider.map(|f| c.calls.bind(f, user))));
}

unsafe extern "C" fn gpu_ext_card_grab_set_notify_ffi(
    ctx: usize,
    cb: Option<CardGrabNotifyFn>,
    user: usize,
) {
    let Some(c) = (unsafe { graphics_ctx(ctx) }) else {
        return;
    };
    c.calls.install(|| c.graphics.notify(cb.map(|f| c.calls.bind(f, user))));
}

unsafe extern "C" fn gpu_ext_card_grab_last_extent_ffi(
    ctx: usize,
    out_w: *mut u32,
    out_h: *mut u32,
) -> bool {
    let Some(c) = (unsafe { graphics_ctx(ctx) }) else {
        return false;
    };
    if out_w.is_null() || out_h.is_null() || !out_w.is_aligned() || !out_h.is_aligned() {
        return false;
    }
    let extent = c.session.extent.load(Ordering::Relaxed);
    let (w, h) = ((extent >> 32) as u32, extent as u32);
    if w == 0 || h == 0 { return false; }
    unsafe {
        out_w.write(w);
        out_h.write(h);
    }
    true
}

unsafe extern "C" fn gpu_ext_card_grab_request_cropped_ffi(
    ctx: usize,
    seq: u32,
    has_rect: bool,
    rect: *const [u32; 4],
) {
    let Some(c) = (unsafe { graphics_ctx(ctx) }) else {
        return;
    };
    let crop = if has_rect && !rect.is_null() && rect.is_aligned() {
        Some(unsafe { rect.read() })
    } else {
        None
    };
    c.graphics.request(seq, crop);
}

unsafe extern "C" fn gpu_ext_card_grab_has_ready_ffi(ctx: usize) -> bool {
    let Some(c) = (unsafe { graphics_ctx(ctx) }) else {
        return false;
    };
    c.graphics.ready()
}

unsafe extern "C" fn gpu_ext_card_grab_take_cropped_ffi(
    ctx: usize,
    cb: CardGrabTakeFn,
    user: usize,
) -> bool {
    let Some(c) = (unsafe { graphics_ctx(ctx) }) else {
        return false;
    };
    let Some((seq, width, height, crop, rgba)) = c.graphics.take() else {
        return false;
    };
    let (has_rect, rect_ptr) = match &crop {
        Some(r) => (true, std::ptr::from_ref(r)),
        None => (false, std::ptr::null()),
    };
    let (rgba_ptr, rgba_len) = if rgba.is_empty() {
        (std::ptr::null(), 0)
    } else {
        (rgba.as_ptr(), rgba.len())
    };
    // SAFETY: `crop` and `rgba` remain alive for the synchronous `cb` call.
    unsafe { cb(user, seq, width, height, has_rect, rect_ptr, rgba_ptr, rgba_len) };
    true
}

unsafe extern "C" fn gpu_ext_tex_set_enabled_ffi(ctx: usize, on: bool) {
    let Some(_) = (unsafe { graphics_ctx(ctx) }) else {
        return;
    };
    tex::set_enabled(on);
}

unsafe extern "C" fn gpu_ext_tex_enabled_ffi(ctx: usize) -> bool {
    let Some(_) = (unsafe { graphics_ctx(ctx) }) else {
        return false;
    };
    tex::enabled()
}

unsafe extern "C" fn gpu_ext_tex_set_mask_colours_styled_ffi(
    ctx: usize,
    name_hash: u64,
    zones_present: u8,
    zones_rgb: *const [[u8; 3]; 3],
    has_eye: bool,
    eye_rgb: *const [u8; 3],
    eye_style: u8,
) -> bool {
    let Some(_) = (unsafe { graphics_ctx(ctx) }) else {
        return false;
    };
    let mut zones: [Option<[u8; 3]>; 3] = [None; 3];
    if (zones_present & 0b111) != 0 {
        if zones_rgb.is_null() {
            return false;
        }
        let arr = unsafe { zones_rgb.read() };
        for (i, slot) in zones.iter_mut().enumerate() {
            if (zones_present & (1u8 << i)) != 0 {
                *slot = Some(arr[i]);
            }
        }
    }
    let eye = if has_eye {
        if eye_rgb.is_null() {
            return false;
        }
        Some(unsafe { eye_rgb.read() })
    } else {
        None
    };
    tex::set_mask_colours_styled(name_hash, zones, eye, tex::EyeStyle::from_u8(eye_style))
}

unsafe extern "C" fn gpu_ext_tex_set_eye_scope_ffi(ctx: usize, scope: u8) -> bool {
    let Some(_) = (unsafe { graphics_ctx(ctx) }) else {
        return false;
    };
    tex::set_eye_scope(if scope == 1 { tex::EyeScope::Global } else { tex::EyeScope::Lead })
}

unsafe extern "C" fn gpu_ext_tex_set_eye_colour_ffi(
    ctx: usize,
    lead: u8,
    has_rgb: bool,
    rgb: *const [u8; 3],
) -> bool {
    let Some(_) = (unsafe { graphics_ctx(ctx) }) else {
        return false;
    };
    let colour = if has_rgb {
        if rgb.is_null() {
            return false;
        }
        Some(unsafe { rgb.read() })
    } else {
        None
    };
    tex::set_eye_colour(if lead == 1 { tex::Lead::Jason } else { tex::Lead::Lucia }, colour)
}

unsafe extern "C" fn gpu_ext_tex_set_player_eye_ffi(
    ctx: usize,
    has_rgb: bool,
    rgb: *const [u8; 3],
) -> bool {
    let Some(_) = (unsafe { graphics_ctx(ctx) }) else {
        return false;
    };
    let colour = if has_rgb {
        if rgb.is_null() {
            return false;
        }
        Some(unsafe { rgb.read() })
    } else {
        None
    };
    tex::set_player_eye(colour)
}

unsafe extern "C" fn gpu_ext_tex_private_eye_texture_ffi(ctx: usize) -> u64 {
    let Some(_) = (unsafe { graphics_ctx(ctx) }) else {
        return 0;
    };
    tex::private_eye_texture()
}

unsafe extern "C" fn gpu_ext_tex_register_custom_bc7_ffi(
    ctx: usize,
    name_hash: u64,
    v_min: f32,
    v_max: f32,
    patch: CustomBc7PatchFn,
    user_data: usize,
) {
    let Some(c) = (unsafe { graphics_ctx(ctx) }) else {
        return;
    };
    c.calls.install(|| tex::register_custom_bc7(name_hash, v_min, v_max, c.calls.bind(patch, user_data)));
}

unsafe extern "C" fn gpu_ext_tex_bump_custom_bc7_ffi(ctx: usize, name_hash: u64) -> bool {
    unsafe { graphics_ctx(ctx) }.is_some_and(|c| tex::bump_custom_bc7(&c.calls, name_hash))
}

// --- Hooks FFI trampolines ---

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static TITLE_IMAGE_SIZE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn hooks_stage_patch_ffi(
    ctx: usize,
    addr: usize,
    expected: *const u8,
    new_bytes: *const u8,
    len: usize,
) -> bool {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return false;
    };
    if len == 0 || len > MAX_PATCH_BYTES || expected.is_null() || new_bytes.is_null() {
        return false;
    }
    let mut guard = c.session.staging.0.lock().unwrap_or_else(|e| e.into_inner());
    let Some(changes) = guard.as_mut() else {
        return false;
    };
    if !changes.is_current_mod(&c.identity.id) {
        return false;
    }
    // SAFETY: caller lends readable byte slices of length `len` for this synchronous call.
    let exp = unsafe { std::slice::from_raw_parts(expected, len) };
    let new = unsafe { std::slice::from_raw_parts(new_bytes, len) };
    changes.stage_patch(addr, exp, new)
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hooks_stage_entry_ffi(
    ctx: usize,
    addr: usize,
    expected: *const u8,
    expected_len: usize,
    before: Option<HookCallback>,
    after: Option<HookCallback>,
    user: usize,
    gate: *const u64,
) -> bool {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return false;
    };
    if expected_len == 0 || expected_len > MAX_DETOUR_EXPECTED || expected.is_null() {
        return false;
    }
    let mut guard = c.session.staging.0.lock().unwrap_or_else(|e| e.into_inner());
    let Some(changes) = guard.as_mut() else {
        return false;
    };
    if !changes.is_current_mod(&c.identity.id) {
        return false;
    }
    let exp = unsafe { std::slice::from_raw_parts(expected, expected_len) };
    changes.stage_entry(addr, exp, before, after, user, gate)
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hooks_stage_call_ffi(
    ctx: usize,
    site: usize,
    target: usize,
    before: Option<HookCallback>,
    after: Option<HookCallback>,
    user: usize,
    gate: *const u64,
    skippable: bool,
) -> bool {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return false;
    };
    let mut guard = c.session.staging.0.lock().unwrap_or_else(|e| e.into_inner());
    let Some(changes) = guard.as_mut() else {
        return false;
    };
    if !changes.is_current_mod(&c.identity.id) {
        return false;
    }
    changes.stage_call(site, target, before, after, user, gate, skippable)
}

unsafe extern "C" fn hooks_install_detour_ffi(
    ctx: usize,
    target: usize,
    expected: *const u8,
    expected_len: usize,
    detour: usize,
    out_trampoline: *mut usize,
) -> bool {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return false;
    };
    if target == 0
        || detour == 0
        || expected_len > MAX_DETOUR_EXPECTED
        || (expected_len > 0 && expected.is_null())
        || (!out_trampoline.is_null() && !out_trampoline.is_aligned())
    {
        return false;
    }
    let exp = (expected_len > 0 && !expected.is_null())
        .then(|| unsafe { std::slice::from_raw_parts(expected, expected_len) });
    // SAFETY: aligned writable slot lent by the caller, whose detour may read it as an atomic.
    let original = (!out_trampoline.is_null())
        .then(|| unsafe { std::sync::atomic::AtomicUsize::from_ptr(out_trampoline) });
    patches::install_runtime_detour(&c.identity.id, target, exp, detour, original).is_ok()
}

unsafe extern "C" fn hooks_remove_detour_ffi(ctx: usize, target: usize) -> bool {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return false;
    };
    patches::remove_runtime_detour(&c.identity.id, target)
}

fn hook_status(answer: std::result::Result<(), patches::RuntimeDetourError>) -> u32 {
    answer.map_or_else(|e| e.status(), |()| pengvin_mod::detours::HOOK_OK)
}

unsafe extern "C" fn detours_install_ffi(
    ctx: usize,
    desc: *const pengvin_mod::detours::DetourDesc,
    out_handle: *mut u64,
) -> u32 {
    use pengvin_mod::detours::{DetourDesc, HOOK_INVALID, HOOK_OK};
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return HOOK_INVALID;
    };
    if desc.is_null() || out_handle.is_null() || !out_handle.is_aligned() {
        return HOOK_INVALID;
    }
    // SAFETY: a live request lent for the call; its `size` comes first and says how long it is.
    if unsafe { desc.cast::<u32>().read_unaligned() } < DetourDesc::SIZE_V1_6 {
        return HOOK_INVALID;
    }
    // SAFETY: as above, at least a v1.6 request long.
    let d = unsafe { desc.read_unaligned() };
    let length_ok = d.expected_len == 0 || (5..=32).contains(&d.expected_len);
    if d.flags != 0
        || !length_ok
        || (d.expected_len > 0 && d.expected.is_null())
        || (!d.out_original.is_null() && !d.out_original.is_aligned())
    {
        return HOOK_INVALID;
    }
    let expected = (d.expected_len > 0)
        .then(|| unsafe { std::slice::from_raw_parts(d.expected, d.expected_len) });
    // SAFETY: aligned writable slot lent by the caller, whose detour may read it as an atomic.
    let original = (!d.out_original.is_null())
        .then(|| unsafe { std::sync::atomic::AtomicUsize::from_ptr(d.out_original) });
    match patches::install_chained_detour(&c.identity.id, d.target, expected, d.detour, original) {
        Ok(handle) => {
            // SAFETY: checked non-null and aligned above; the caller's answer slot.
            unsafe { out_handle.write(handle) };
            HOOK_OK
        }
        Err(error) => error.status(),
    }
}

unsafe extern "C" fn detours_remove_ffi(ctx: usize, handle: u64) -> u32 {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return pengvin_mod::detours::HOOK_NOT_FOUND;
    };
    hook_status(patches::remove_chained_detour(&c.identity.id, handle))
}

unsafe extern "C" fn detours_set_enabled_ffi(ctx: usize, handle: u64, enabled: bool) -> u32 {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return pengvin_mod::detours::HOOK_NOT_FOUND;
    };
    hook_status(patches::set_chained_detour_enabled(&c.identity.id, handle, enabled))
}

unsafe extern "C" fn detours_set_target_enabled_ffi(ctx: usize, target: usize, enabled: bool) -> u32 {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return pengvin_mod::detours::HOOK_NOT_FOUND;
    };
    hook_status(patches::set_runtime_detour_enabled(&c.identity.id, target, enabled))
}

extern "C" fn hooks_trampoline_for_ffi(addr: usize) -> usize {
    patches::trampoline_for(addr).unwrap_or(0)
}

unsafe extern "C" fn hooks_alloc_near_stub_ffi(code: *const u8, len: usize) -> usize {
    if code.is_null() || len == 0 || len > MAX_STUB_BYTES {
        return 0;
    }
    let base = TITLE_BASE.load(Ordering::Acquire);
    let size = TITLE_IMAGE_SIZE.load(Ordering::Acquire);
    if base == 0 || size == 0 {
        return 0;
    }
    // SAFETY: caller lends `len` readable machine-code bytes for this synchronous copy.
    let bytes = unsafe { std::slice::from_raw_parts(code, len) };
    patches::alloc_near_stub(base, size, bytes).unwrap_or(0)
}

// --- World FFI trampolines ---

unsafe extern "C" fn world_watch_files_ffi(
    ctx: usize,
    watcher: *const FileWatcher,
    user: usize,
) -> u64 {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return 0;
    };
    unsafe { c.watchers.watch(watcher, user) }
}

extern "C" fn world_unwatch_files_ffi(ctx: usize, handle: u64) -> bool {
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return false;
    };
    c.watchers.unwatch(handle)
}

unsafe extern "C" fn world_register_vfs_override_ffi(
    ctx: usize,
    path_suffix: Utf8,
    file_offset: u64,
    data: *const u8,
    len: usize,
) -> u64 {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return 0;
    };
    unsafe { c.session.services.override_file(&c.calls, path_suffix, file_offset, data, len) }
}

extern "C" fn world_unregister_vfs_override_ffi(ctx: usize, handle: u64) -> bool {
    unsafe { caller(ctx) }.is_some_and(|c| {
        c.calls.remove(HookKind::Override, handle) && (c.session.services.unregister_vfs_override)(handle)
    })
}

extern "C" fn world_register_pre_upscale_ffi(ctx: usize, callback: PreUpscaleHookFn, user: usize) -> u64 {
    let Some(c) = (unsafe { caller(ctx) }) else { return 0 };
    c.session.services.upscale(&c.calls, callback, user)
}

extern "C" fn world_unregister_pre_upscale_ffi(ctx: usize, handle: u64) -> bool {
    unsafe { caller(ctx) }.is_some_and(|c| {
        c.calls.remove(HookKind::Upscale, handle) && (c.session.services.unregister_pre_upscale)(handle)
    })
}

// --- Loaded mod & runtime state ---

enum Entry {
    Native(EntryFn),
    Legacy(compat::Legacy),
}

impl Entry {
    fn find(library: &Library, path: &Path) -> Option<Self> {
        match unsafe { library.get::<EntryFn>(ENTRY_SYMBOL) } {
            Ok(entry) => Some(Self::Native(*entry)),
            Err(_) => compat::Legacy::find(library, path).map(Self::Legacy),
        }
    }
}

struct Loaded {
    callbacks: ModCallbacks,
    // Both may call back into the mod and must drop before its host API.
    commands: Vec<commands::Command>,
    _compat: Option<compat::CompatHandle>,
    _host_api: PinnedHostApi,
    ctx: Box<ModContext>,
    /// Keys whose press this mod was given and whose release it hasn't been.
    keys_down: KeysDown,
}

/// A bit per virtual key.
#[derive(Default)]
struct KeysDown([AtomicU64; 4]);

impl KeysDown {
    fn has(&self, vk: u8) -> bool {
        self.0[usize::from(vk >> 6)].load(Ordering::Relaxed) & (1 << (vk & 63)) != 0
    }

    fn set(&self, vk: u8, down: bool) {
        let (word, bit) = (&self.0[usize::from(vk >> 6)], 1u64 << (vk & 63));
        if down {
            word.fetch_or(bit, Ordering::Relaxed);
        } else {
            word.fetch_and(!bit, Ordering::Relaxed);
        }
    }
}

struct Repeats<const N: usize>([Option<(Instant, u16)>; N]);

impl<const N: usize> Default for Repeats<N> {
    fn default() -> Self {
        Self([None; N])
    }
}

impl<const N: usize> Repeats<N> {
    fn edges<E>(
        &mut self,
        now: Instant,
        down: impl Fn(usize) -> bool,
        edge: impl Fn(usize, bool, u16) -> E,
    ) -> Vec<E> {
        let mut edges = Vec::new();
        for (i, pressed) in self.0.iter_mut().enumerate() {
            if pressed.is_some() && !down(i) {
                *pressed = None;
                edges.push(edge(i, false, 0));
            }
        }
        for (i, pressed) in self.0.iter_mut().enumerate() {
            if !down(i) {
                continue;
            }
            let repeats = if let Some((at, repeats)) = *pressed {
                let delay = if repeats == 0 { KEY_REPEAT_DELAY } else { KEY_REPEAT_INTERVAL };
                if now.duration_since(at) < delay {
                    continue;
                }
                repeats.saturating_add(1)
            } else {
                0
            };
            *pressed = Some((now, repeats));
            edges.push(edge(i, true, repeats));
        }
        edges
    }
}

pub struct ModRuntime {
    loaded: Vec<Loaded>,
    capture: menu::HotkeyCapture,
    repeats: Mutex<Repeats<256>>,
    mouse_consumed: AtomicBool,
    has_mod_overlays: bool,
    ticking: bool,
    last: Mutex<Option<Instant>>,
    stopped: AtomicBool,
    dispatch: RwLock<()>,
    session: Arc<Session>,
}

struct InitEnv<'a> {
    root: &'a Path,
    base: usize,
    image_size: u32,
    timestamp: u32,
    next_owner_id: usize,
    session: Arc<Session>,
    /// The title's folder, as mods see it; empty offline.
    title_dir: String,
}

impl<'a> InitEnv<'a> {
    fn new(
        root: &'a Path,
        base: usize,
        image_size: u32,
        timestamp: u32,
        services: HostServices,
        input_state: input::InputState,
    ) -> Self {
        Self {
            root,
            base,
            image_size,
            timestamp,
            session: Arc::new(Session {
                legacy: Arc::default(),
                services,
                actions: actions::ActionRegistry::new(root),
                config: config::ConfigRegistry::new(root),
                toasts: menu::ToastQueue::new(),
                staging: StagingSlot(Mutex::new(Some(patches::Changes::new(base, image_size)))),
                script_observers: ScriptObservers::default(),
                fibers: fibers::Scheduler::default(),
                events_bus: events::Bus::default(),
                input_state,
                log_worker: LogWorker::new(root.to_path_buf()),
                extent: AtomicU64::new(0),
                canvases: canvases::Registry::default(),
                exit_requested: AtomicBool::new(false),
            }),
            next_owner_id: 1,
            title_dir: String::new(),
        }
    }

    /// Absolute, as the G: drive is; empty when not UTF-8.
    fn set_title_dir(&mut self, dir: &Path) {
        let dir = std::path::absolute(dir).unwrap_or_else(|_| dir.to_owned());
        dir.to_str().unwrap_or_default().clone_into(&mut self.title_dir);
    }

    fn init(&mut self, package: &DiscoveredMod, entry: Entry) -> std::result::Result<Loaded, String> {
        let mod_id = package.id.as_str();
        let mod_dir = package.dir.as_path();
        let data_dir_path = packages::mod_data_dir(self.root, mod_id)
            .map_err(|why| format!("data directory error: {why}"))?;
        let data_dir = data_dir_path.to_string_lossy().into_owned();
        let draw2d = draw2d::Client::new(mod_dir.to_path_buf(), data_dir_path);
        let owner_id = self.next_owner_id;
        self.next_owner_id = self.next_owner_id.saturating_add(1);

        let calls = Callbacks::pending();
        let events = self.session.events_bus.client(calls.clone());
        let ctx = Box::new(ModContext {
            calls: calls.clone(),
            identity: LoadedMod {
                id: package.id.clone(),
                name: package.name().to_owned(),
                version: (!package.version.is_empty()).then(|| package.version.clone()),
            },
            data_dir,
            mod_dir: mod_dir.to_string_lossy().into_owned(),
            title_dir: self.title_dir.clone(),
            commands: Mutex::new(Some(Vec::new())),
            draw2d,
            input: self.session.input_state.client(owner_id),
            audio: audio::Client::new(calls.clone(), self.session.services.audio_host()),
            events,
            watchers: file_hooks::Watchers(calls.clone()),
            screens: screens::Watchers(calls),
            network: package.network,
            host_net: host_net::Listeners::new(package.network),
            http: http::Requests::new(package.network),
            graphics: graphics::Graphics::default(),
            code: code::Code::new(self.base, self.image_size as usize),
            session: Arc::downgrade(&self.session),
            faults_left_script_lock: AtomicUsize::new(0),
            ticks_left_script_lock: AtomicUsize::new(0),
        });

        let host_api = PinnedHostApi(Box::new(unsafe {
            ctx.build_host_api(self.base, self.image_size, self.timestamp)
        }));
        let host_api_ptr: *const HostApi = &*host_api.0;

        if let Some(changes) = self.session.staging.0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            changes.begin_mod(mod_id);
        }

        let mut loaded = Loaded {
            callbacks: ModCallbacks::default(),
            _compat: None,
            commands: Vec::new(),
            _host_api: host_api,
            ctx,
            keys_down: KeysDown::default(),
        };
        let result = match entry {
            Entry::Native(start) => unsafe { start(host_api_ptr, &mut loaded.callbacks) }
                .then_some(())
                .ok_or_else(|| "mod refused initialization".to_owned()),
            Entry::Legacy(legacy) => unsafe { compat::init_compat(mod_dir, legacy, &mut loaded) },
        };
        // Entry is over: the mod registers no more commands, and a refused mod's are released.
        let commands = loaded.ctx.commands.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        if let Err(reason) = result {
            drop(commands);
            loaded.ctx.close(&self.session, None);
            let _resident_api = ManuallyDrop::new(loaded);
            return Err(reason);
        }
        loaded.commands = commands;
        loaded.ctx.calls.publish();
        Ok(loaded)
    }

    fn finish(
        self,
        loaded: Vec<Loaded>,
        apply_patches: bool,
        before_apply: impl FnOnce(bool) -> Result<()>,
    ) -> Result<ModRuntime> {
        self.session.actions.seal_registration();
        self.session.config.seal_registration();

        let ticking = !loaded.is_empty() || self.session.script_observers.has_any();
        if let Err(why) = before_apply(ticking) {
            self.session.shutdown(&loaded);
            return Err(why);
        }

        let changes = self.session
            .staging
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let mut collisions = changes
            .as_ref()
            .map_or_else(Vec::new, |c| c.collisions().to_vec());
        for c in patches::runtime_collisions() {
            if !collisions.contains(&c) {
                collisions.push(c);
            }
        }
        for c in &collisions {
            tracing::warn!(
                address = format_args!("{:#x}", c.address),
                owner = %c.owner,
                requester = %c.requester,
                kind = c.kind,
                "mods: hook collision detected"
            );
        }
        if apply_patches
            && let Some(changes) = changes
            && let Err(why) = unsafe { changes.apply() }
        {
            self.session.shutdown(&loaded);
            return Err(why);
        }

        // Complete init-time cross-mod event handshakes (e.g. add-on discovery) before the title boots.
        self.session.events_bus.drain_init();
        self.session.config.save_records(self.root, loaded.iter().map(|m| m.ctx.identity.id.as_str()));

        let has_mod_overlays = loaded.iter().any(|m| m.callbacks.overlay.is_some());

        Ok(ModRuntime {
            loaded,
            capture: menu::HotkeyCapture::default(),
            repeats: Mutex::default(),
            mouse_consumed: AtomicBool::new(false),
            has_mod_overlays,
            ticking,
            last: Mutex::new(None),
            stopped: AtomicBool::new(false),
            dispatch: RwLock::new(()),
            session: self.session,
        })
    }
}

impl ModRuntime {
    fn enter(&self) -> Option<std::sync::RwLockReadGuard<'_, ()>> {
        let active = self.dispatch.read().unwrap_or_else(|e| e.into_inner());
        (!self.stopped.load(Ordering::Acquire)).then_some(active)
    }

    fn owns_input(&self, m: &Loaded) -> bool {
        let owner = self.session.input_state.focus_owner();
        owner == 0 || owner == m.ctx.input.owner_id()
    }

    fn focus_owner_mod_id(&self) -> Option<&str> {
        let owner = self.session.input_state.focus_owner();
        if owner == 0 {
            return None;
        }
        self.loaded
            .iter()
            .find(|m| m.ctx.input.owner_id() == owner)
            .map(|m| m.ctx.identity.id.as_str())
            .or(Some(""))
    }

    fn notify_script_observers(&self, thread: usize, frame: u32) -> bool {
        let Some(_guard) = self.enter() else { return false };
        self.session.script_observers.notify(thread, frame)
    }

    pub fn config_kind(&self, id: u32) -> Option<ConfigKind> {
        self.session.config.kind(id)
    }

    pub fn set_config_row(&self, id: u32, value: i32) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.session.config.set_row(id, value)
    }

    pub fn has_active_toasts(&self) -> bool {
        self.session.toasts.has_active()
    }

    pub fn set_config_bool(&self, id: u32, value: bool) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.session.config.set_bool(id, value)
    }

    pub fn set_config_int(&self, id: u32, value: i64) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.session.config.set_int(id, value)
    }

    pub fn set_config_float(&self, id: u32, value: f64) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.session.config.set_float(id, value)
    }

    pub fn set_config_choice(&self, id: u32, value: u32) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.session.config.set_choice(id, value)
    }

    pub fn trigger_config_button(&self, id: u32) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.session.config.trigger_button(id)
    }

    pub fn reset_config_item(&self, id: u32) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.session.config.reset_item(id)
    }

    pub fn reset_all_settings(&self) {
        if !self.stopped.load(Ordering::Acquire) {
            self.session.config.reset_all();
        }
    }

    pub fn capturing_hotkey(&self) -> Option<u32> {
        if self.stopped.load(Ordering::Acquire) { return None; }
        self.capture.target()
    }

    pub fn take_settings_dirty(&self) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.capture.take_dirty()
    }

    pub fn reset_action_hotkey(&self, action_id: u32) -> bool {
        !self.stopped.load(Ordering::Acquire) && self.session.actions.reset_action(action_id)
    }

    pub fn reset_all_hotkeys(&self) {
        if !self.stopped.load(Ordering::Acquire) {
            self.session.actions.reset_defaults();
        }
    }

    pub fn emit_host_event(&self, topic: &str, payload: &[u8]) {
        if !self.stopped.load(Ordering::Acquire)
            && let Ok(text) = std::str::from_utf8(payload)
        {
            self.session.events_bus.emit_host(topic, text);
        }
    }

    pub fn hotkey_capture_active(&self) -> bool {
        self.capturing_hotkey().is_some()
    }

    pub fn settings_sections(&self) -> Vec<ModSettingsSection> {
        if self.stopped.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut configs = self.session.config.rows();
        let mut hotkeys = self.capture.bindings(&self.session.actions);
        self.loaded.iter().filter_map(|loaded| {
            let id = &loaded.ctx.identity.id;
            let configs = configs.remove(id).unwrap_or_default();
            let hotkeys = hotkeys.remove(id).unwrap_or_default();
            if configs.is_empty() && hotkeys.is_empty() {
                return None;
            }
            Some(ModSettingsSection {
                mod_id: id.clone(),
                mod_name: loaded.ctx.identity.name.clone(),
                configs,
                hotkeys,
            })
        }).collect()
    }

    pub fn start_hotkey_capture(&self, action_id: u32) -> bool {
        let Some(_guard) = self.enter() else { return false };
        if !self.session.actions.exists(action_id) {
            return false;
        }
        self.capture.start(action_id);
        true
    }

    pub fn cancel_hotkey_capture(&self) {
        self.capture.cancel();
    }

    pub fn has_overlay(&self) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        self.session.toasts.has_active()
            || self.has_mod_overlays
            || self.loaded.iter().any(|m| m.ctx.draw2d.has_content())
    }

    fn render_overlay(&self, surface: &Overlay) {
        // Canvases released since the last pass, or left by a closed mod, go first.
        self.session.canvases.destroy_released(surface);
        let Some(_guard) = self.enter() else { return };
        for m in &self.loaded {
            m.ctx.draw2d.render(surface);
            if let Some(draw) = m.callbacks.overlay {
                self.session.canvases.draw_as(m.ctx.owner(), surface, |own| {
                    // SAFETY: `own` is valid for this synchronous call; `user` is mod-owned.
                    unsafe { draw(m.callbacks.user, own) };
                });
            }
        }
        self.session.toasts.render(surface);
    }

    fn run_tick(&self, frame: u32, player: bool) {
        if !self.ticking {
            return;
        }
        let Some(_guard) = self.enter() else { return };
        let now = Instant::now();
        let last = self
            .last
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(now);
        let dt = last.map_or(0.0, |at| now.duration_since(at).as_secs_f64());
        for m in &self.loaded {
            m.ctx.draw2d.drawing.begin_tick();
        }
        natives::during_tick(|| {
            self.session.actions.drain_pending();
            self.session.config.drain_pending();
            self.session.events_bus.drain();
            for m in &self.loaded {
                if let Some(tick_fn) = m.callbacks.tick {
                    let mark = crate::script_hook::ScriptLockMark::take();
                    // SAFETY: `user` is mod-owned and valid until `shutdown`.
                    unsafe { tick_fn(m.callbacks.user, frame, dt, player) };
                    if let Some(mark) = mark {
                        let released = mark.restore();
                        if released > 0
                            && let Some(times) = worth_a_warning(&m.ctx.ticks_left_script_lock)
                        {
                            tracing::warn!(
                                mod_id = %m.ctx.identity.id,
                                released,
                                times,
                                "mods: restored script lock levels a mod's tick left held"
                            );
                        }
                    }
                }
            }
            self.session.fibers.tick(dt);
        });
        for m in &self.loaded {
            m.ctx.draw2d.drawing.commit_tick();
        }
        self.session.input_state.end_tick();
    }

    fn process_keys(&self, down: &[u8], now: Instant) {
        let Some(_guard) = self.enter() else { return };
        let held = self.session.input_state.update_held_keys(down);
        let modifiers = input::modifiers_from_bits(&held);
        let edges = self.repeats.lock().unwrap_or_else(|e| e.into_inner()).edges(
            now,
            |i| input::has_key(&held, i as u8),
            |i, down, repeats| (i as u8, down, repeats),
        );
        for (vk, down, repeats) in edges {
            if down {
                self.type_key(vk, modifiers);
            }
            let captured =
                self.capture.handle_key(vk, down, modifiers, &self.session.actions, self.focus_owner_mod_id());
            let mut taken = false;
            for m in &self.loaded {
                let Some(on_key) = m.callbacks.on_key else { continue };
                // A press (and its repeats) goes to the mods that own the input now and
                // isn't captured; a release to every mod that was given the press, even
                // after another took the focus or a capture began, so none is left
                // holding a key that is up. None gets a release without its press.
                let send = if !down {
                    m.keys_down.has(vk)
                } else {
                    !captured && self.owns_input(m) && (repeats == 0 || m.keys_down.has(vk))
                };
                if !send {
                    continue;
                }
                m.keys_down.set(vk, down);
                taken |= unsafe { on_key(m.callbacks.user, vk, down, repeats, modifiers) };
            }
            if down && taken {
                self.capture.taken_by_mod(vk);
            }
        }
    }

    pub fn captures(&self, vk: u8) -> bool {
        !self.stopped.load(Ordering::Acquire)
            && (self.session.input_state.blocks_key(vk) || self.capture.captures_key(vk))
    }

    fn process_mouse(&self, buttons: u8, raw: (i32, i32), wheel: i32) -> bool {
        let Some(_guard) = self.enter() else { return false };

        let blocked = self.session.input_state.blocks_mouse();
        let mut consumed = false;
        for m in self.loaded.iter().filter(|m| self.owns_input(m)) {
            if let Some(on_mouse) = m.callbacks.on_mouse
                && unsafe { on_mouse(m.callbacks.user, buttons, raw.0, raw.1, wheel) }
            {
                consumed = true;
            }
        }
        self.mouse_consumed.store(consumed, Ordering::Release);
        consumed || blocked
    }

    fn mouse_suppressed(&self) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        self.session.input_state.blocks_mouse() || self.mouse_consumed.load(Ordering::Acquire)
    }

    fn cursor_visible(&self) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        self.session.input_state.cursor_forced_visible()
    }

    fn cursor_hidden(&self) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        self.session.input_state.cursor_hidden()
    }

    fn process_gamepad_mut(&self, slot: usize, pad: &mut Option<Pad>) -> u32 {
        let Some(_guard) = self.enter() else { return 0 };
        self.session.input_state.update_pad(slot, *pad);
        if self.capture.target().is_some() {
            return u32::MAX;
        }
        let mut mask = 0u32;
        for m in self.loaded.iter().filter(|m| self.owns_input(m)) {
            if let Some(on_gamepad) = m.callbacks.on_gamepad {
                let mut state = pad.unwrap_or_default();
                // SAFETY: `state` is an exclusively borrowed local `Pad` for this synchronous call.
                mask |= unsafe {
                    on_gamepad(m.callbacks.user, slot as u32, pad.is_some(), &raw mut state)
                };
                if let Some(dst) = pad.as_mut() {
                    *dst = state;
                }
            }
        }
        mask
    }

    fn process_pad(&self, buttons: u32, triggers: (f32, f32)) -> u32 {
        let Some(_guard) = self.enter() else { return 0 };

        let Some(capture_mask) = self.capture.handle_pad(buttons, &self.session.actions) else {
            self.session.actions.on_pad_state(buttons, true, None);
            return u32::MAX;
        };

        let focus_owner = self.focus_owner_mod_id();
        let action_mask =
            self.session.actions
                .on_pad_state(buttons & !capture_mask, false, focus_owner);

        let pad_keys_mask = self.dispatch_pad_keys(
            buttons & !(capture_mask | action_mask),
            triggers.0,
            triggers.1,
            Instant::now(),
        );
        capture_mask | action_mask | pad_keys_mask | self.session.input_state.blocked_pad_mask()
    }

    fn shutdown(&self, sync_global: bool) {
        if !self.stopped.swap(true, Ordering::AcqRel) {
            if sync_global {
                NOTIFY_VRAM_WRITE.store(0, Ordering::Release);
                crate::script_hook::clear_mod_vehicle_spawn();
            }
            drop(self.dispatch.write().unwrap_or_else(|e| e.into_inner()));
            self.capture.reset();
            self.session.shutdown(&self.loaded);
        }
    }
}

static MODS: OnceLock<ModRuntime> = OnceLock::new();

fn library_copy(path: &Path) -> std::io::Result<Option<tempfile::NamedTempFile>> {
    use std::io::{self, ErrorKind, Read};
    use std::os::unix::fs::OpenOptionsExt;

    let source = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let before = source.metadata()?;
    if !before.is_file() {
        return Err(io::Error::from(ErrorKind::InvalidInput));
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let id = path.file_stem().and_then(|id| id.to_str()).filter(|id| id.len() <= 200);
    let prefix = id.map_or_else(|| ".pengvin-mod-".to_owned(), |id| format!(".pengvin-mod-{id}-"));
    let mut copy = match tempfile::Builder::new().prefix(&prefix).tempfile_in(parent) {
        Ok(copy) => copy,
        Err(e) if matches!(e.kind(), ErrorKind::ReadOnlyFilesystem | ErrorKind::PermissionDenied) => {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    let copied = io::copy(&mut (&source).take(before.len()), copy.as_file_mut())?;
    let after = source.metadata()?;
    if copied != before.len() || copied != after.len() || before.modified()? != after.modified()? {
        return Err(io::Error::other("The mod changed while loading"));
    }
    Ok(Some(copy))
}

impl InitEnv<'_> {
    fn load(
        mut self,
        plan: PackagePlan,
        apply_patches: bool,
        before_apply: impl FnOnce(bool) -> Result<()>,
    ) -> Result<ModRuntime> {
        let mut record = last_load::Record::new(self.root);
        let mut loaded = Vec::with_capacity(plan.load_order.len());
        let mut failed = HashSet::new();
        for index in plan.load_order {
            let package = &plan.all[index];
            let mod_id = package.id.as_str();
            let Some(path) = package.library.as_deref() else {
                failed.insert(mod_id);
                continue;
            };
            let result = if let Some(dep) = package.requires.iter().find(|dep| failed.contains(dep.as_str())) {
                Err(format!("dependency '{dep}' failed to load"))
            } else {
                self.open(package, path)
            };
            match result {
                Ok(instance) => {
                    tracing::info!(mod_id, path = %path.display(), "mods: loaded native mod");
                    record.loaded(path);
                    loaded.push(instance);
                }
                Err(reason) => {
                    tracing::error!(mod_id, path = %path.display(), %reason, "mods: mod initialization failed");
                    record.failed_msg(path, &reason);
                    failed.insert(mod_id);
                }
            }
        }
        if apply_patches {
            record.write();
        }
        self.finish(loaded, apply_patches, before_apply)
    }

    fn open(&mut self, package: &DiscoveredMod, path: &Path) -> std::result::Result<Loaded, String> {
        let failure = |why: &dyn std::fmt::Display| format!("failed to open {}: {why}", path.display());
        let copy = library_copy(path).map_err(|why| failure(&why))?;
        let image = copy.as_ref().map_or(path, |file| file.path());
        let library = unsafe { Library::open(Some(image), RTLD_NOW | RTLD_LOCAL) }
            .map(ManuallyDrop::new)
            .map_err(|why| failure(&why))?;
        if let Some(copy) = copy {
            let _resident = ManuallyDrop::new(copy.into_file());
        }
        let entry = Entry::find(&library, path)
            .ok_or_else(|| "missing symbol pengvin_mod_entry (and no supported legacy entrypoint)".to_owned())?;
        self.init(package, entry)
    }
}

/// Starts the helper that starts programs for mods, if `folder` holds any to load. Called before
/// the title cuts its network, so programs of a mod that asks for it in its package can have it;
/// [`load`] calls it otherwise. Once. Also starts the helper that makes listeners on the machine's
/// loopback, if a mod to load asks for them in its package: only here, as one started after the
/// cut would be inside the title's network.
pub fn start_programs(folder: &Path) {
    let plan = discover_packages(folder);
    plan.start_programs();
    if plan.load_order.iter().any(|&i| plan.all[i].library.is_some() && plan.all[i].network) {
        host_net::start();
    }
}

impl PackagePlan {
    fn start_programs(&self) {
        let mut programs = self.load_order.iter().map(|&i| &self.all[i]).filter(|m| m.library.is_some());
        if let Some(first) = programs.next() {
            programs::start(first.network || programs.any(|m| m.network));
        }
    }
}

/// Hooks the title function `target` for PengVIn itself on the detour chains mods use, so their
/// links (`detours.install`) run in front of it and call it as their original. `expected` is what
/// the function starts with; `original` holds where `detour` goes on before the hook goes live.
/// PengVIn's link is never removed. Before the title starts, serially, like every built-in hook.
pub fn chain_builtin_detour(
    target: usize,
    expected: &[u8],
    detour: usize,
    original: &std::sync::atomic::AtomicUsize,
) -> std::result::Result<(), String> {
    patches::install_chained_detour(patches::BUILTIN_OWNER, target, Some(expected), detour, Some(original))
        .map(|_handle| ())
        .map_err(|why| why.to_string())
}

/// Discovers native Linux mods in `folder`, loads valid mods in dependency order with per-mod
/// fault isolation, seals registration, and applies staged title patches. `exe` is the title's
/// executable, mapped at `base` as `info` describes it.
///
/// # Safety
/// The main image is mapped at `base`, all built-in hooks are installed, and no title thread
/// can run until this returns. Called once, serially, before the title starts.
pub unsafe fn load(
    folder: &Path,
    exe: &Path,
    base: usize,
    info: &pengvin_pe::ImageInfo,
    services: HostServices,
) -> Result<()> {
    ensure!(MODS.get().is_none(), "native mods already loaded");
    // Before any mod starts, and so before the card opens: see `programs`.
    let plan = discover_packages(folder);
    if plan.load_order.is_empty() {
        // What the player changed on the phone needs no mod.
        if crate::phone::kept_in(folder) {
            TITLE_BASE.store(base, Ordering::Release);
            TITLE_IMAGE_SIZE.store(info.size_of_image as usize, Ordering::Release);
            // SAFETY: the caller's promise.
            if unsafe { natives::prepare(folder, base, info) }.is_ok() {
                let title = exe.parent().unwrap_or(Path::new("."));
                crate::phone::start(base, title, folder);
            }
        }
        phone_ready(&[]);
        return Ok(());
    }
    plan.start_programs();
    TITLE_BASE.store(base, Ordering::Release);
    TITLE_IMAGE_SIZE.store(info.size_of_image as usize, Ordering::Release);
    own_bytes::set_title(exe, base, info);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    NOTIFY_VRAM_WRITE.store(services.notify_vram_write as usize, Ordering::Release);

    // Prepare verified title script natives before calling mod entry points so mods can resolve
    // native hashes during initialization. Failures are non-fatal for mods not using natives.
    if let Err(why) = unsafe { natives::prepare(folder, base, info) } {
        tracing::warn!(%why, "mods: script native discovery unavailable for this build");
    }
    crate::phone::start(base, title_dir, folder);

    let mut env = InitEnv::new(folder, base, info.size_of_image, info.timestamp, services, input::state().clone());
    env.set_title_dir(title_dir);
    let runtime = env.load(
        plan,
        true,
        |ticking| {
            if ticking {
                // SAFETY: title image is mapped and no title thread has started yet; runs BEFORE
                // `changes.apply()` so a failed script hook leaves title bytes untouched.
                unsafe { crate::script_hook::ensure_mod_tick(base, info) }?;
            }
            Ok(())
        },
    );
    // Also when the mods did not load: what the player changed on the phone goes on without them.
    phone_ready(runtime.as_ref().map_or(&[], |r| &r.loaded));
    let runtime = runtime?;
    ensure!(MODS.set(runtime).is_ok(), "native mods already loaded");
    // Mods may ask where the picture sits in the window (`pointer_view`).
    pengvin_core::picture::want();
    // Only the process-resident runtime publishes commands. Offline runs remain isolated.
    let runtime = MODS.get().unwrap();
    for module in &runtime.loaded {
        for command in &module.commands {
            command.publish(runtime);
        }
    }
    Ok(())
}

/// Every mod has loaded: the phone's natives are watched and its hooks go in, before the title runs.
fn phone_ready(loaded: &[Loaded]) {
    let ended = native_watch::loaded();
    if !ended.is_empty() {
        let watching = loaded.iter().filter(|m| ended.contains(&m.ctx.owner()));
        let mods: Vec<_> = watching.map(|m| m.ctx.identity.id.as_str()).collect();
        tracing::warn!(?mods, "mods: these mods' native watches ended: another mod changed the title's script interpreter");
        crate::phone::unwatched();
    }
    crate::phone::seal();
}

/// Isolated offline mod runtime for end-to-end `.so` integration tests without a live title image.
#[doc(hidden)]
pub struct OfflineRuntime(ModRuntime);

/// Loads native mods from `folder` into an isolated runtime without patching a live title image.
///
/// # Safety
/// Any `.so` libraries discovered under `folder` are opened with `dlopen` and their
/// `pengvin_mod_entry` entry points are executed as trusted ABI v1 native mods.
#[doc(hidden)]
pub unsafe fn load_offline(folder: &Path, services: HostServices) -> Result<OfflineRuntime> {
    let env = InitEnv::new(folder, 0, 0, 0, services, input::InputState::new());
    let runtime = env.load(discover_packages(folder), false, |_| Ok(()))?;
    Ok(OfflineRuntime(runtime))
}

impl std::ops::Deref for OfflineRuntime {
    type Target = ModRuntime;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl OfflineRuntime {
    pub fn active_mod_ids(&self) -> Vec<String> {
        self.0
            .loaded
            .iter()
            .map(|m| m.ctx.identity.id.clone())
            .collect()
    }

    pub fn tick(&self, frame: u32, player_ready: bool) {
        self.0.run_tick(frame, player_ready);
    }

    pub fn keys(&self, down: &[u8]) {
        self.0.process_keys(down, Instant::now());
    }

    pub fn pad(&self, buttons: u32) -> u32 {
        self.0.process_pad(buttons, (0.0, 0.0))
    }

    pub fn overlay(&self, surface: &Overlay) {
        self.0.render_overlay(surface);
    }

    pub fn shutdown(&self) {
        self.0.shutdown(false);
    }
}

/// Publishes a host-originated event to all subscribed mods (no-op when mods are inactive).
pub fn emit_host_event(topic: &str, payload: &[u8]) {
    if let Some(mods) = MODS.get() {
        mods.emit_host_event(topic, payload);
    }
}

fn parse_spawn_vehicle(payload: &str) -> Option<(u64, [f32; 3], f32)> {
    let text = payload.trim().trim_matches('"');
    let mut parts = text.split_whitespace();
    let key_tok = parts.next()?;
    let model_key = if let Some(hex) = key_tok
        .strip_prefix("0x")
        .or_else(|| key_tok.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()?
    } else {
        key_tok.parse::<u64>().ok()?
    };
    let x: f32 = parts.next()?.parse().ok()?;
    let y: f32 = parts.next()?.parse().ok()?;
    let z: f32 = parts.next()?.parse().ok()?;
    let heading: f32 = parts.next()?.parse().ok()?;
    if parts.next().is_some()
        || !x.is_finite()
        || !y.is_finite()
        || !z.is_finite()
        || !heading.is_finite()
    {
        return None;
    }
    Some((model_key, [x, y, z], heading))
}

/// Shuts down all loaded mods in reverse load order and cleans up host resources.
pub fn shutdown() {
    if let Some(mods) = MODS.get() {
        mods.shutdown(true);
    }
}

/// Fast lock-free check used by input, DirectStorage, and HUD hot paths to skip mod work
/// when `title.mods` is not configured or empty.
pub fn is_active() -> bool {
    live().is_some()
}

pub fn live() -> Option<&'static ModRuntime> {
    MODS.get().filter(|m| !m.stopped.load(Ordering::Acquire))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedMod {
    pub id: String,
    pub name: String,
    pub version: Option<String>,
}

pub fn loaded_mods() -> Vec<LoadedMod> {
    let Some(mods) = live() else {
        return Vec::new();
    };
    mods.loaded.iter().map(|m| m.ctx.identity.clone()).collect()
}

pub fn hotkey_capture_active() -> bool {
    MODS.get().is_some_and(ModRuntime::hotkey_capture_active)
}

/// Fast lock-free check returning `true` iff any mod overlay or active toast needs to be rendered
/// on this frame.
pub fn has_overlay() -> bool {
    NOTICES.has_active() || MODS.get().is_some_and(ModRuntime::has_overlay)
}

static NOTICES: std::sync::LazyLock<menu::ToastQueue> = std::sync::LazyLock::new(menu::ToastQueue::new);

pub fn notice(text: &str, duration_ms: u32) {
    match live() {
        Some(mods) => mods.session.toasts.push(text, duration_ms),
        None => NOTICES.push(text, duration_ms),
    }
}

/// Renders active mod overlays in load order, followed by corner toasts.
pub fn overlay(surface: &Overlay) {
    if let Some(mods) = MODS.get() {
        mods.render_overlay(surface);
    }
    NOTICES.render(surface);
}

pub(crate) fn ticking() -> bool {
    live().is_some_and(|m| m.ticking || m.session.script_observers.has_any())
}

pub(crate) fn notify_script_observers(thread: usize, frame: u32) -> bool {
    MODS.get()
        .is_some_and(|m| m.notify_script_observers(thread, frame))
}

pub(crate) fn tick(frame: u32, player: bool) {
    if let Some(mods) = MODS.get() {
        mods.run_tick(frame, player);
    }
    crate::phone::deliver();
}

// --- Input entry points for `pengvin-hle` ---

pub fn set_window_focused(focused: bool) {
    input::state().set_window_focused(focused);
}

pub fn set_pad_vendor(slot: usize, vendor: PadVendor) {
    input::state().set_pad_vendor(slot, vendor);
}

pub(crate) fn pad_vendor(slot: usize) -> PadVendor {
    input::state().pad_vendor(slot)
}

/// The pointer at window pixels `(x, y)` of a `w` x `h` window: the title-frame position
/// `pointer_pos` answers and the whole-window view `pointer_view` answers, set together.
/// `same_screen`: whether the pointer is on the window's screen at all.
pub fn set_pointer_window(x: f32, y: f32, w: f32, h: f32, same_screen: bool) {
    let (out_w, out_h) = pengvin_game::resolution::output();
    let (out_w, out_h) = (out_w as f32, out_h as f32);
    let now = input::unmap_letterbox_pointer(x, y, w, h, out_w, out_h).and_then(|pos| {
        let picture = pengvin_core::picture::shown()
            .unwrap_or_else(|| input::fit_picture(w, h, out_w, out_h));
        input::window_pointer(x, y, w, h, same_screen, picture).map(|view| (pos, view))
    });
    input::state().set_pointer(now);
}

pub use input::MAX_PAD_SLOTS;

/// `MOUSE_*` held now; 0 while the window is unfocused or the mouse is off.
pub fn set_mouse_buttons(buttons: u8) {
    input::state().set_mouse_buttons(buttons);
}

/// Pad buttons the title never sees (`PAD_EXTRA_*`) held on `slot`.
pub fn set_pad_extras(slot: usize, extras: u32) {
    input::state().set_pad_extras(slot, extras);
}

/// The most each motor of each pad slot is asked by mods now; `None` while no mod asked since
/// the last answer that had nothing left (one atomic load then).
pub fn mod_rumble(now: Instant) -> Option<[(u16, u16); MAX_PAD_SLOTS]> {
    input::state().mod_rumble(now)
}

pub fn cursor_visible() -> bool {
    MODS.get().is_some_and(ModRuntime::cursor_visible)
}

/// Whether mods ask the pointer hidden over the title window (`window.set_cursor_hidden`) and
/// none asks it visible.
pub fn cursor_hidden() -> bool {
    MODS.get().is_some_and(ModRuntime::cursor_hidden)
}

pub fn keys(down: &[u8]) {
    if let Some(mods) = MODS.get() {
        mods.process_keys(down, Instant::now());
    }
}

pub fn captures(vk: u8) -> bool {
    MODS.get().is_some_and(|mods| mods.captures(vk))
}

pub fn mouse(buttons: u8, raw: (i32, i32), wheel: i32) -> bool {
    MODS.get()
        .is_some_and(|mods| mods.process_mouse(buttons, raw, wheel))
}

pub fn wheel(notches: i32) -> bool {
    notches != 0 && input::state().blocks_mouse()
}

pub fn mouse_suppressed() -> bool {
    MODS.get().is_some_and(ModRuntime::mouse_suppressed)
}

pub fn gamepad_mut(slot: usize, pad: &mut Option<Pad>) -> u32 {
    MODS.get()
        .map_or(0, |mods| mods.process_gamepad_mut(slot, pad))
}

pub fn pad_snapshot(pad: Option<Pad>) {
    if pad.is_none() {
        for slot in 0..input::MAX_PAD_SLOTS {
            input::state().update_pad(slot, None);
        }
    }
}

pub fn pad(buttons: u32, left: f32, right: f32) -> u32 {
    MODS.get()
        .map_or(0, |mods| mods.process_pad(buttons, (left, right)))
}

/// Key edges mods asked to send to the title since the last call.
pub fn drain_injected_keys() -> Vec<(u8, bool)> {
    input::state().drain_injected_keys()
}

#[cfg(test)]
mod tests {
    use pengvin_mod::input::VK_F8;

    use super::*;
    use crate::mods::packages::{DiscoveredMod, ModStatus};

    pub(super) fn discovered(id: &str, dir: &Path) -> DiscoveredMod {
        DiscoveredMod {
            id: id.to_owned(),
            manifest_name: None,
            version: "1.0.0".to_owned(),
            author: String::new(),
            description: String::new(),
            library: None,
            dir: dir.to_owned(),
            requires: Vec::new(),
            network: false,
            enabled: true,
            status: ModStatus::Active,
        }
    }

    mod sdk;
}
