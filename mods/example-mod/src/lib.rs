//! Example native Linux mod for PengVIn (ABI v1).
//!
//! Demonstrates:
//! - Exporting `pengvin_mod_entry` via [`pengvin_mod::declare_mod!`]
//! - Registering typed settings (`bool`, `float`, `choice`, `button`) shown in the Mod Menu
//! - Registering a host-managed hotkey action (`Ctrl+F7`) with toast feedback
//! - Tracking `player_ready` and frame counts on the script tick thread
//! - Drawing a minimal status badge on the HUD overlay surface

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use pengvin_mod::actions::{ActionId, KeyChord};
use pengvin_mod::config::ConfigId;
use pengvin_mod::input::{MOD_CTRL, VK_F7};
use pengvin_mod::overlay::Overlay;
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};

const CORNERS: &[&str] = &["Top Left", "Top Right", "Bottom Left", "Bottom Right"];

struct ExampleMod {
    host: Host,
    enabled_cfg: AtomicU32,
    enabled: AtomicBool,
    scale_bits: AtomicU64,
    corner: AtomicU32,
    player_ready: AtomicBool,
    logged_ready: AtomicBool,
    frame: AtomicU32,
    pings: AtomicU32,
}

impl NativeMod for ExampleMod {
    const HAS_OVERLAY: bool = true;

    fn init(host: Host) -> Result<Self, String> {
        host.log(
            LogLevel::Info,
            &format!(
                "example-mod initialized (mod_id={}, title_base={:#x}, data_dir={})",
                host.mod_id(),
                host.title_base(),
                host.data_dir(),
            ),
        );
        Ok(Self {
            host,
            enabled_cfg: AtomicU32::new(0),
            enabled: AtomicBool::new(true),
            scale_bits: AtomicU64::new(1.0_f64.to_bits()),
            corner: AtomicU32::new(0),
            player_ready: AtomicBool::new(false),
            logged_ready: AtomicBool::new(false),
            frame: AtomicU32::new(0),
            pings: AtomicU32::new(0),
        })
    }

    fn register(&self, host: Host) -> Result<(), String> {
        let user = std::ptr::from_ref(self) as usize;
        let cfg = host.config();

        let enabled_id = cfg
            .register_bool(
                "enabled",
                "Show badge",
                "Draws the status badge in the selected screen corner.",
                true,
                Some(on_enabled_change),
                user,
            )
            .ok_or_else(|| "failed to register 'enabled' setting".to_owned())?;
        self.enabled_cfg.store(enabled_id, Ordering::Release);
        self.enabled
            .store(cfg.get_bool(enabled_id), Ordering::Release);

        let scale_id = cfg
            .register_float(
                "scale",
                "Badge scale",
                "Adjusts the size of the status badge.",
                1.0,
                0.75,
                2.0,
                0.25,
                Some(on_scale_change),
                user,
            )
            .ok_or_else(|| "failed to register 'scale' setting".to_owned())?;
        self.scale_bits
            .store(cfg.get_float(scale_id).to_bits(), Ordering::Release);

        let corner_id = cfg
            .register_choice(
                "corner",
                "Corner",
                "Moves the status badge to another corner.",
                CORNERS,
                0,
                Some(on_corner_change),
                user,
            )
            .ok_or_else(|| "failed to register 'corner' setting".to_owned())?;
        self.corner
            .store(cfg.get_choice(corner_id), Ordering::Release);

        cfg.register_button(
            "ping",
            "Send test toast",
            "Displays a corner toast with the current frame count.",
            on_ping_press,
            user,
        )
        .ok_or_else(|| "failed to register 'ping' button".to_owned())?;

        host.actions()
            .action("toggle_hud", "Toggle badge")
            .description("Shows or hides the status badge.")
            .default_key(KeyChord::new(VK_F7, MOD_CTRL))
            .on_trigger(on_toggle_hud, user)
            .ok_or_else(|| "failed to register 'toggle_hud' action".to_owned())?;

        Ok(())
    }

    fn tick(&self, frame: u32, _dt: f64, player_ready: bool) {
        self.frame.store(frame, Ordering::Relaxed);
        self.player_ready.store(player_ready, Ordering::Relaxed);
        if player_ready && !self.logged_ready.swap(true, Ordering::Relaxed) {
            self.host
                .log(LogLevel::Info, &format!("player ready at frame {frame}"));
        }
    }

    fn overlay(&self, surface: &Overlay) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }

        let scale = f64::from_bits(self.scale_bits.load(Ordering::Acquire)) as f32;
        let corner = self.corner.load(Ordering::Acquire);
        let ready = self.player_ready.load(Ordering::Relaxed);
        let frame = self.frame.load(Ordering::Relaxed);

        let status = if ready { "READY" } else { "BOOT" };
        let label = format!("EXAMPLE MOD  {status}  #{frame}");

        let text_scale = 1.0 * scale;
        let (text_w, text_h) = surface.measure(&label, text_scale);
        let pad_x = 12.0 * scale;
        let pad_y = 8.0 * scale;
        let dot_r = 4.5 * scale;
        let dot_gap = 8.0 * scale;
        let box_w = pad_x * 2.0 + dot_r * 2.0 + dot_gap + text_w;
        let box_h = pad_y * 2.0 + text_h.max(14.0 * scale);
        let margin = 20.0 * scale;

        let (x, y) = match corner {
            1 => ((surface.width - box_w - margin).max(margin), margin),
            2 => (margin, (surface.height - box_h - margin).max(margin)),
            3 => (
                (surface.width - box_w - margin).max(margin),
                (surface.height - box_h - margin).max(margin),
            ),
            _ => (margin, margin),
        };

        let radius = 6.0 * scale;
        let bg = [0.07, 0.09, 0.13, 0.88];
        let border = [0.24, 0.68, 0.96, 0.85];
        let dot = if ready {
            [0.36, 0.90, 0.56, 1.0]
        } else {
            [0.98, 0.76, 0.30, 1.0]
        };
        let fg = [0.95, 0.96, 0.98, 1.0];

        surface.rect(x, y, box_w, box_h, bg, radius);
        surface.outline(x, y, box_w, box_h, border, radius, 1.5 * scale);
        surface.circle(x + pad_x + dot_r, y + box_h * 0.5, dot_r, dot, 0.0);
        let text_x = x + pad_x + dot_r * 2.0 + dot_gap;
        let text_y = y + (box_h - text_h) * 0.5;
        surface.text(text_x, text_y, &label, text_scale, fg, 0);
    }

    fn shutdown(&self) {
        self.host.log(LogLevel::Info, "example-mod shutting down");
    }
}

unsafe extern "C" fn on_toggle_hud(user: usize, _id: ActionId) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 {
            return;
        }
        // SAFETY: `user` is the live `ExampleMod` pointer registered in `NativeMod::register`.
        let m = unsafe { &*(user as *const ExampleMod) };
        let next = !m.enabled.load(Ordering::Acquire);
        m.enabled.store(next, Ordering::Release);
        let cfg_id = m.enabled_cfg.load(Ordering::Acquire);
        if cfg_id != 0 {
            let _ = m.host.config().set_bool(cfg_id, next);
        }
        let msg = if next {
            "Example badge shown"
        } else {
            "Example badge hidden"
        };
        m.host.toast(msg, 2_500);
    }));
}

unsafe extern "C" fn on_enabled_change(user: usize, _id: ConfigId, value: bool) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 {
            return;
        }
        // SAFETY: `user` is the live `ExampleMod` pointer registered in `NativeMod::register`.
        let m = unsafe { &*(user as *const ExampleMod) };
        m.enabled.store(value, Ordering::Release);
    }));
}

unsafe extern "C" fn on_scale_change(user: usize, _id: ConfigId, value: f64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 {
            return;
        }
        // SAFETY: `user` is the live `ExampleMod` pointer registered in `NativeMod::register`.
        let m = unsafe { &*(user as *const ExampleMod) };
        m.scale_bits.store(value.to_bits(), Ordering::Release);
    }));
}

unsafe extern "C" fn on_corner_change(user: usize, _id: ConfigId, index: u32) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 {
            return;
        }
        // SAFETY: `user` is the live `ExampleMod` pointer registered in `NativeMod::register`.
        let m = unsafe { &*(user as *const ExampleMod) };
        m.corner.store(index, Ordering::Release);
    }));
}

unsafe extern "C" fn on_ping_press(user: usize, _id: ConfigId) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 {
            return;
        }
        // SAFETY: `user` is the live `ExampleMod` pointer registered in `NativeMod::register`.
        let m = unsafe { &*(user as *const ExampleMod) };
        let count = m.pings.fetch_add(1, Ordering::Relaxed) + 1;
        let frame = m.frame.load(Ordering::Relaxed);
        m.host
            .toast(&format!("Example Mod ping #{count} (frame {frame})"), 3_000);
    }));
}

declare_mod!(ExampleMod);
