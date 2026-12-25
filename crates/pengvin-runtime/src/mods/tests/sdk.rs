use super::*;
use pengvin_mod::hooks::Hooks;
use pengvin_mod::{Host, NativeMod, run_entry};
use std::mem::offset_of;

struct InitPanicMod;
impl NativeMod for InitPanicMod {
    fn init(_host: Host) -> Result<Self, String> {
        panic!("boom during init");
    }
}

mod exported_init_panic {
    use super::InitPanicMod;
    pengvin_mod::declare_mod!(InitPanicMod);
}

struct RegisterPanicMod;
impl NativeMod for RegisterPanicMod {
    fn init(_host: Host) -> Result<Self, String> {
        Ok(Self)
    }
    fn register(&self, _host: Host) -> Result<(), String> {
        panic!("boom during register");
    }
}

struct MinimalMod;
impl NativeMod for MinimalMod {
    fn init(_host: Host) -> Result<Self, String> {
        Ok(Self)
    }
}

struct CallbackPanicMod;
impl NativeMod for CallbackPanicMod {
    const HAS_OVERLAY: bool = true;
    const HAS_KEY_LISTENER: bool = true;
    const HAS_MOUSE_LISTENER: bool = true;
    const HAS_GAMEPAD_LISTENER: bool = true;

    fn init(_host: Host) -> Result<Self, String> {
        Ok(Self)
    }
    fn tick(&self, _: u32, _: f64, _: bool) {
        panic!("tick exploded");
    }
    fn overlay(&self, _: &Overlay) {
        panic!("overlay exploded");
    }
    fn on_key(&self, _: u8, _: bool, _: u16, _: u8) -> bool {
        panic!("on_key exploded");
    }
    fn on_mouse(&self, _: u8, _: i32, _: i32, _: i32) -> bool {
        panic!("on_mouse exploded");
    }
    fn on_gamepad(&self, _: u32, _: bool, _: &mut Pad) -> u32 {
        panic!("on_gamepad exploded");
    }
    fn shutdown(&self) {
        panic!("shutdown exploded");
    }
}

#[test]
fn declare_mod_catches_panics_without_unwinding() {
    let dir = tempfile::tempdir().unwrap();
    let mut env = InitEnv::new(
        dir.path(),
        0x10000,
        0x1000,
        0,
        HostServices::noop(),
        input::InputState::new(),
    );
    unsafe extern "C" fn minimal(host: *const HostApi, callbacks: *mut ModCallbacks) -> bool {
        unsafe { run_entry::<MinimalMod>(host, callbacks) }
    }
    let loaded = env
        .init(&discovered("test-mod", &dir.path().join("test-mod")), Entry::Native(minimal))
        .unwrap();
    let host = *loaded._host_api.0;
    let cb_min = &loaded.callbacks;
    assert!(cb_min.tick.is_some());
    assert!(cb_min.shutdown.is_some());
    assert!(cb_min.overlay.is_none());
    assert!(cb_min.on_key.is_none());
    assert!(cb_min.on_mouse.is_none());
    assert!(cb_min.on_gamepad.is_none());

    let mut cb_init = ModCallbacks::default();
    assert!(!unsafe { exported_init_panic::pengvin_mod_entry(&host, &mut cb_init) });
    assert_eq!(cb_init.user, 0);
    let mut cb_reg = ModCallbacks::default();
    assert!(!unsafe { run_entry::<RegisterPanicMod>(&host, &mut cb_reg) });
    assert_eq!(cb_reg.user, 0);
    let mut cb = ModCallbacks::default();
    assert!(unsafe { run_entry::<CallbackPanicMod>(&host, &mut cb) });
    assert_ne!(cb.user, 0);
    unsafe { (cb.tick.unwrap())(cb.user, 1, 0.016, true) };
    pengvin_gpu::hud::ModCanvas::default().render((1920, 1080), |surface| {
        let small = Overlay { size: size_of::<Overlay>() as u32 - 1, ..*surface };
        unsafe { (cb.overlay.unwrap())(cb.user, &small) };
        unsafe { (cb.overlay.unwrap())(cb.user, surface) };
    });
    assert!(!unsafe { (cb.on_key.unwrap())(cb.user, VK_F8, true, 0, 0) });
    assert!(!unsafe { (cb.on_mouse.unwrap())(cb.user, 1, 0, 0, 0) });
    let mut pad = Pad::default();
    assert_eq!(
        unsafe { (cb.on_gamepad.unwrap())(cb.user, 0, true, &mut pad) },
        0
    );
    unsafe { (cb.shutdown.unwrap())(cb.user) };

    let mut bad_ver = host;
    bad_ver.abi_version = ABI_VERSION + 1;
    let mut cb_bad = ModCallbacks::default();
    assert!(!unsafe { run_entry::<CallbackPanicMod>(&bad_ver, &mut cb_bad) });

    let mut small_host = host;
    small_host.size = offset_of!(HostApi, texture_layers) as u32 - 1;
    let mut cb_small_host = ModCallbacks::default();
    assert!(!unsafe { run_entry::<CallbackPanicMod>(&small_host, &mut cb_small_host) });

    unsafe extern "C" fn laid_seven(_: usize, _: u32, _: u32) -> u64 {
        7
    }
    for (version, size, laid, programs_ctx) in [
        ("v1.2", offset_of!(HostApi, texture_layers), 0, 0),
        ("v1.3", offset_of!(HostApi, screens), 7, 0),
        ("v1.4", offset_of!(HostApi, register_command), 7, 42),
    ] {
        let mut older = host;
        older.size = size as u32;
        older.texture_layers.laid = laid_seven;
        older.programs.ctx = 42;
        unsafe {
            let tail = (&raw mut older).cast::<u8>().add(size);
            tail.write_bytes(0xFF, size_of::<HostApi>() - size);
        }
        let host = unsafe { Host::from_raw(&older) }.unwrap();
        assert_eq!(host.mod_id(), "test-mod", "{version}");
        assert!(!host.texture_layers().set(1, 1, &[0; 4], &[]), "{version}");
        assert_eq!(host.texture_layers().laid(1, 1), laid, "{version}");
        assert!(!host.screens().unwatch(1), "{version}");
        assert_eq!(host.raw().programs.ctx, programs_ctx, "{version}");
        assert!(host.raw().register_command.is_none(), "{version}");
        let started = host.programs().start(&["true"], None, 0, false);
        let errno = started.err().and_then(|e| e.raw_os_error());
        assert_eq!(errno, Some(38), "{version}");
    }

    let mut v1_7 = host;
    v1_7.size = offset_of!(HostApi, files) as u32;
    v1_7.phone.ctx = 7;
    // A v1.7 host has nothing after its table.
    unsafe { (&raw mut v1_7.files).cast::<u8>().write_bytes(0xFF, size_of_val(&host.files)) };
    let older = unsafe { Host::from_raw(&v1_7) }.unwrap();
    assert_eq!(older.raw().phone.ctx, 7, "the last table of v1.7 is the host's");
    assert_eq!(older.files().overlay("a", "b"), None);
    assert!(!older.files().remove(1));

    let mut small_cb = ModCallbacks {
        size: size_of::<ModCallbacks>() as u32 - 1,
        ..ModCallbacks::default()
    };
    assert!(!unsafe { run_entry::<CallbackPanicMod>(&host, &mut small_cb) });

    let mut cb_null_host = ModCallbacks::default();
    assert!(!unsafe { run_entry::<CallbackPanicMod>(std::ptr::null(), &mut cb_null_host) });
    assert!(!unsafe { run_entry::<CallbackPanicMod>(&host, std::ptr::null_mut()) });

    unsafe extern "C" fn capture_detour(
        ctx: usize,
        _target: usize,
        expected: *const u8,
        expected_len: usize,
        _detour: usize,
        out_trampoline: *mut usize,
    ) -> bool {
        let seen = unsafe { &mut *(ctx as *mut (bool, usize)) };
        *seen = (expected.is_null(), expected_len);
        unsafe { out_trampoline.write(0x1234) };
        true
    }
    let mut seen = (false, usize::MAX);
    let mut h_api = host.hooks;
    h_api.ctx = (&raw mut seen) as usize;
    h_api.install_detour = capture_detour;
    let hooks = Hooks::new(h_api);
    assert_eq!(
        unsafe { hooks.install_detour(0x1000, Some(&[]), 0x2000) },
        Some(0x1234)
    );
    assert_eq!(seen, (true, 0));
    env.session.shutdown(&[loaded]);
    let path = packages::mod_log_path(dir.path(), "test-mod").unwrap();
    let log = std::fs::read_to_string(path).unwrap();
    for message in [
        "boom during init",
        "boom during register",
        "tick exploded",
        "overlay exploded",
        "on_key exploded",
        "on_mouse exploded",
        "on_gamepad exploded",
        "shutdown exploded",
    ] {
        let mut entries = log.lines().filter(|line| line.contains(message));
        assert!(
            entries
                .next()
                .is_some_and(|line| line.starts_with("[ERROR]")),
            "{message}"
        );
        assert_eq!(entries.next(), None);
    }
}
