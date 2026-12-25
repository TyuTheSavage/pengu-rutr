use pengvin_gpu::frame::{Capture, DisplayState, FrameContext, Notice, Panels, Session};
use pengvin_gpu::hud::{FrameInput, OverlayDraw};
use rico::keyboard_events as keys;
use std::sync::{Arc, LazyLock};
use pengvin_game::{render_phases, resolution::{Scaling, Upscaler}};
use pengvin_runtime::{mods, route::scene::{MARKS, PHOTOS, SHOTS}, script_hook};

pub fn session(display: DisplayState, scaling: Scaling, upscaler: Upscaler, output: (u32, u32)) -> Session {
    Session {
        display,
        world_mip_bias: Box::new(move || crate::pengvin_menu::ultrawide::world_mip_bias(scaling, upscaler, output)),
        input,
        hud: pengvin_runtime::hud::status,
        hud_inset,
        camera: || script_hook::camera().map(|camera| camera[0]),
        phase_name: render_phases::name,
    }
}

fn hud_inset(width: u32, height: u32) -> Option<i32> {
    let inset = pengvin_game::ultrawide::hud_inset(width, height)?;
    let route = keys::capture();
    let in_menu = (route.menu && !route.trigger_minigame && !route.tabs) || pengvin_gpu::pacing::policy().menu_open();
    (!in_menu).then_some(inset)
}

fn input(extent: Option<(u32, u32)>) -> FrameContext {
    let capture = SHOTS.wanted().map(|(turn, path)| Capture {
        path, turn, complete: |turn, result| SHOTS.taken(turn, result),
    }).or_else(|| PHOTOS.wanted().map(|(turn, path)| Capture {
        path, turn, complete: |turn, result| PHOTOS.taken(turn, result),
    })).or_else(|| MARKS.due()?.wanted().map(|(turn, path)| Capture {
        path, turn, complete: |turn, result| MARKS.taken(turn, result),
    }));
    static MODS: LazyLock<OverlayDraw> = LazyLock::new(|| Arc::new(mods::overlay));
    let hud = FrameInput {
        level: pengvin_runtime::hud::level(),
        overlay: mods::has_overlay().then(|| Arc::clone(&MODS)),
        controls: controls(),
        layer: pengvin_runtime::hud::benchmark_layer(),
    };
    let mut frame = FrameContext {
        hud,
        capture,
        panels: Some(|| Panels {
            surface: pengvin_win32::window::visible_layer(),
            banners: [
                pengvin_hle::exit_sign::shown().map(|(held, left)| Notice::Exit(held, left)),
                pengvin_win32::achievements::shown_toast().map(Notice::Toast),
            ],
        }),
        ..Default::default()
    };
    mods::prepare_frame(&mut frame, extent);
    frame
}

fn controls() -> Option<OverlayDraw> {
    let route = keys::capture();
    let partial = (!route.menu || route.trigger_minigame).then(keys::partial_press_view).flatten();
    let console = pengvin_core::console_overlay::view();
    if partial.is_none() && console.is_none() {
        return None;
    }
    Some(Arc::new(move |surface| {
        if let Some(view) = &partial { partial_press(surface, view); }
        // Last, over the partial press panel.
        if let Some(view) = &console { pengvin_gpu::hud::console::draw(surface, view); }
    }))
}

fn partial_press(surface: &mods::Overlay, view: &keys::PartialPressView) {
    let s = (surface.height / 1080.0).min(surface.width / 1920.0).clamp(0.65, 2.5);
    let text_scale = 0.92 * (surface.height / 1080.0).clamp(0.7, 1.0);
    let title = "Partial press";
    let (title_w, text_h) = surface.measure(title, text_scale);
    let label_w = view.rows.iter().map(|row| surface.measure(row.label, text_scale).0).fold(0.0, f32::max);
    let (value_w, _) = surface.measure("100%", text_scale);
    let (pad_x, pad_y, gap, row_gap) = (14.0 * s, 10.0 * s, 12.0 * s, 6.0 * s);
    let bar_w = 120.0 * s;
    let bar_h = (5.0 * s).max(2.0);
    let w = (pad_x * 2.0 + label_w + gap + bar_w + gap + value_w).max(pad_x * 2.0 + title_w);
    let row_h = text_h + row_gap;
    let h = pad_y * 2.0 + text_h + row_gap + row_h * view.rows.len() as f32 - row_gap;
    let x = (surface.width - w) / 2.0;
    let y = 24.0 * s;
    surface.rect(x, y, w, h, [0.05, 0.05, 0.06, 0.88], 6.0 * s);
    surface.text(x + pad_x, y + pad_y, title, text_scale, [0.6, 0.6, 0.62, 1.0], 0);
    for (index, row) in view.rows.iter().enumerate() {
        let row_y = y + pad_y + text_h + row_gap + row_h * index as f32;
        let selected = index == view.selected;
        if selected {
            surface.rect(x + pad_x / 2.0, row_y - row_gap / 2.0, w - pad_x, row_h, [1.0, 1.0, 1.0, 0.1], 4.0 * s);
        }
        let ink = if selected { [1.0, 1.0, 1.0, 1.0] } else { [0.6, 0.6, 0.62, 1.0] };
        surface.text(x + pad_x, row_y, row.label, text_scale, ink, 0);
        let bar_x = x + pad_x + label_w + gap;
        let bar_y = row_y + (text_h - bar_h) / 2.0;
        surface.rect(bar_x, bar_y, bar_w, bar_h, [0.3, 0.3, 0.32, 1.0], bar_h / 2.0);
        let filled = bar_w * f32::from(row.percent.min(100)) / 100.0;
        let fill = if row.held { [0.35, 0.85, 0.45, 1.0] } else { ink };
        surface.rect(bar_x, bar_y, filled, bar_h, fill, bar_h / 2.0);
        surface.text(x + w - pad_x, row_y, &format!("{}%", row.percent), text_scale, ink, 2);
    }
}
