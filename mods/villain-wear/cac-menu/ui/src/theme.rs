//! The visual system (UI-SPEC section 2): one palette, one type scale, one grid. Sizes are design units
//! (design height 1440); `Gfx` scales them to the canvas.

use crate::canvas::Color;

pub const GRAPHITE: Color = Color::rgb(0x14161A);
pub const SLATE: Color = Color::rgb(0x1F2329);
pub const SLATE_HI: Color = Color::rgb(0x252A31);
pub const STEEL: Color = Color::rgb(0x323A46);
pub const STEEL_HI: Color = Color::rgb(0x3A4350);
pub const MIST: Color = Color::rgb(0xC9CED6);
pub const MIST_DIM: Color = Color::rgb(0x9AA2AE);
pub const IVORY: Color = Color::rgb(0xF4F1EA);
pub const CHAMPAGNE: Color = Color::rgb(0xC8A96A);
pub const CHAMPAGNE_HI: Color = Color::rgb(0xE0C48A);
pub const SUCCESS: Color = Color::rgb(0x6FB38A);
/// Wear, the menu's main button: its own colour, used nowhere else.
pub const WEAR: Color = Color::rgb(0x3FA66B);
pub const WEAR_HI: Color = Color::rgb(0x55BE82);
pub const WARNING: Color = Color::rgb(0xD9A441);
pub const DANGER: Color = Color::rgb(0xD0605E);
/// The menu's sunset wash (owner, 2026-12-10): pastel pink-purple at the top fading to soft yellow at the bottom,
/// laid over the dark panels at low strength so light text keeps its contrast.
pub const SUNSET_TOP: Color = Color::rgb(0xD89BD8);
pub const SUNSET_BOTTOM: Color = Color::rgb(0xF6D98E);
pub const SUNSET_TOP_ALPHA: u8 = 72;
pub const SUNSET_BOTTOM_ALPHA: u8 = 58;

pub const DESIGN_H: f32 = 1440.0;
pub const RADIUS: f32 = 10.0;
pub const TOP_BAR_H: f32 = 80.0;
pub const STATUS_H: f32 = 68.0;
pub const RAIL_W: f32 = 272.0;
/// The rail with icons only, for a stage that would otherwise be narrower than `RAIL_COMPACT_BELOW`.
pub const RAIL_W_COMPACT: f32 = 96.0;
pub const RAIL_COMPACT_BELOW: f32 = 720.0;
pub const PANEL_W: f32 = 720.0;
/// The panel grows into a wide stage (owner 12-11 on the compact UI: "Still a lot of empty space on the right side"):
/// up to `PANEL_W_MAX` while the stage keeps at least `STAGE_KEEP` units; a 4th card column fits from 836 units inside.
pub const PANEL_W_MAX: f32 = 880.0;
pub const STAGE_KEEP: f32 = 1200.0;
/// Aspect ratio threshold above which the screen is treated as ultrawide (21:9 is ~2.37, 32:9 is ~3.56).
/// Windowed 16:9 screens (e.g. 2560x1370 -> 1.87) and 18:9 screens (2.0) stay edge-to-edge.
pub const ULTRAWIDE_ASPECT: f32 = 2.1;

/// Left edge and width `(x, w)` of the interactive studio shell inside a canvas `w x h` design units.
/// On standard widescreens (`w / h <= ULTRAWIDE_ASPECT`) the shell spans edge-to-edge (`x = 0`).
/// On ultrawide screens (21:9, 32:9) the rail, stage, panel, top-bar actions and status hints stay
/// centered inside a 16:9 span (`h * 16/9`) while the title's world remains visible edge-to-edge behind the wings.
pub fn shell_bounds(w: f32, h: f32) -> (f32, f32) {
    if h <= 0.0 || w / h <= ULTRAWIDE_ASPECT {
        return (0.0, w);
    }
    let sw = w.min((h * (16.0 / 9.0)).round());
    let sx = ((w - sw) * 0.5).floor().max(0.0);
    (sx, sw)
}

/// The panel's width for a design `w` units wide with a rail `rail_w` wide.
pub fn panel_w(w: f32, rail_w: f32) -> f32 {
    (w - rail_w - STAGE_KEEP).clamp(PANEL_W, PANEL_W_MAX)
}
pub const PAD: f32 = 22.0;

/// `ui_scale` limits (config `ui_scale = auto|0.75..2.0`, owner 12-11).
pub const UI_SCALE_MIN: f32 = 0.75;
pub const UI_SCALE_MAX: f32 = 2.0;
/// Auto scale: at least this many pixels per design unit, so a caption (T_CAPTION) never drops under ~10 px on small
/// screens (1280x720 was 0.5 px/unit: 8 px captions). Never smaller than 1.0 on big screens.
pub const MIN_PX_PER_UNIT: f32 = 0.6;
/// The narrowest layout in design units: rail (icons) + panel + a usable stage. A narrower window (portrait, 4:3 at a
/// big scale) gets a smaller scale instead of overlapping columns.
pub const MIN_DESIGN_W: f32 = RAIL_W_COMPACT + PANEL_W + 480.0;

/// The section camera's sideways shift, as a share of its distance, that puts the framed target at the horizontal
/// centre of the stage (`stage_cx`, 0..1 of the screen width) on a screen `aspect` wide (w/h) through a vertical lens
/// of `fov_deg` (owner 12-11: "Character is off-center" after the compact layout). The camera moves by +side along its
/// right vector, so the target appears that much left of the screen's middle.
pub fn stage_side(stage_cx: f32, aspect: f32, fov_deg: f32) -> f32 {
    if !(stage_cx.is_finite() && aspect.is_finite() && fov_deg.is_finite()) || aspect <= 0.0 {
        return 0.0;
    }
    -(stage_cx.clamp(0.0, 1.0) - 0.5) * 2.0 * (fov_deg.to_radians() / 2.0).tan() * aspect
}

/// The automatic `ui_scale` for a backbuffer `px_h` pixels tall.
pub fn auto_ui_scale(px_h: u32) -> f32 {
    (MIN_PX_PER_UNIT * DESIGN_H / px_h.max(1) as f32).clamp(1.0, UI_SCALE_MAX)
}

/// Pixels per design unit and the design size for a `px_w` x `px_h` backbuffer: the design is `DESIGN_H / ui_scale`
/// tall (so everything scales with the screen's height, and extra width goes to the stage, never stretched), and no
/// narrower than `MIN_DESIGN_W`.
pub fn fit(px_w: u32, px_h: u32, ui_scale: f32) -> (f32, f32, f32) {
    let (pw, ph) = (px_w.max(1) as f32, px_h.max(1) as f32);
    let mut s = ph / (DESIGN_H / ui_scale.clamp(UI_SCALE_MIN, UI_SCALE_MAX));
    if pw / s < MIN_DESIGN_W {
        s = pw / MIN_DESIGN_W;
    }
    (s, pw / s, ph / s)
}

/// Config `ui_scale = auto|0.75..2.0`: None = auto (also when absent). Err = a warning (auto used).
pub fn parse_ui_scale(cfg: &str) -> Result<Option<f32>, String> {
    let mut v = None;
    for line in cfg.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if let Some((k, val)) = line.split_once('=') {
            if k.trim().eq_ignore_ascii_case("ui_scale") {
                v = Some(val.trim().to_string());
            }
        }
    }
    match v.as_deref() {
        None => Ok(None),
        Some(x) if x.eq_ignore_ascii_case("auto") => Ok(None),
        Some(x) => match x.parse::<f32>() {
            Ok(f) if f.is_finite() && (UI_SCALE_MIN..=UI_SCALE_MAX).contains(&f) => Ok(Some(f)),
            _ => Err(format!("ui_scale = {x:?}: auto or {UI_SCALE_MIN}..{UI_SCALE_MAX}; auto used")),
        },
    }
}

pub const T_TITLE: f32 = 30.0;
pub const T_SECTION: f32 = 24.0;
pub const T_BODY: f32 = 20.0;
pub const T_CAPTION: f32 = 16.0;
