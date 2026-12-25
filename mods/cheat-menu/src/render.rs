//! PengVIn-styled menu card rasterizer and cached `Overlay` canvas presenter.
//!
//! Rasterizes the exact PengVIn card aesthetic (crimson accent bar, geometric PengVIn emblem,
//! rounded controls, toggles, pills, keycaps, scrollbar, footer hints) into a **straight-alpha
//! RGBA8** buffer for `Overlay::canvas_update`, cached by `(Shown, output_w, output_h)`.

use pengvin_mod::overlay::Overlay;

use crate::font::{self, Atlas, Font};
use crate::paint::{Align, Canvas, Colour};
use crate::state::{ItemKind, Screen, Shown};
use crate::theme::{
    ACCENT, DISABLED, LINE, MUTED, OK, ON_ACCENT, PAGE, RAISED, TEXT, WARN, WELL,
};

const CONTROL: Colour = Colour(0x22, 0x1f, 0x23, 255);
const CONTROL_HOVER: Colour = Colour(0x2b, 0x27, 0x2c, 255);
const SELECTED: Colour = Colour(0x2a, 0x1d, 0x22, 255);
const ROW_TEXT: Colour = Colour(0xdc, 0xd5, 0xd7, 255);
const ACCENT_SOFT: Colour = Colour(0xff, 0x6f, 0x8a, 255);
const PANEL_BG_ALPHA: u8 = 240;

pub(crate) struct Surface {
    pub(crate) canvas: Canvas,
    pub(crate) alpha: Vec<u8>,
    pub(crate) x: i32,
    pub(crate) y: i32,
}

/// Packs `surface` as **straight-alpha RGBA8** (`[r, g, b, a]`, no RGB premultiplication),
/// modulating only pure interior card background pixels by `PANEL_BG_ALPHA`.
pub(crate) fn pack_straight_rgba(surface: &Surface) -> Vec<u8> {
    let scaled = |component: u8, by: u8| ((u16::from(component) * u16::from(by) + 127) / 255) as u8;
    let bg_mask = surface.canvas.surface.as_deref();
    let mut out = Vec::with_capacity(surface.canvas.pixels.len() * 4);
    for (at, &[r, g, b]) in surface.canvas.pixels.iter().enumerate() {
        let mut a = surface.alpha[at];
        if let Some(bg_mask) = bg_mask {
            a = scaled(a, 255 - scaled(bg_mask[at], 255 - PANEL_BG_ALPHA));
        }
        out.extend_from_slice(&[r, g, b, a]);
    }
    out
}

struct CachedCanvas {
    key: (Shown, u32, u32),
    canvas_id: u32,
    width: u32,
    height: u32,
    x: f32,
    y: f32,
}

#[derive(Default)]
pub(crate) struct OverlayRenderer {
    cached: Option<CachedCanvas>,
}

impl OverlayRenderer {
    /// Renders `shown` onto `overlay`. When `shown` is `None`, returns immediately without
    /// drawing or uploading anything (zero per-frame draw overhead while closed).
    pub(crate) fn draw(&mut self, overlay: &Overlay, shown: Option<Shown>) {
        let Some(shown) = shown else {
            return;
        };
        let out_w = overlay.width.round().max(0.0) as u32;
        let out_h = overlay.height.round().max(0.0) as u32;
        if out_w < 280 || out_h < 240 {
            return;
        }

        let needs_upload = self
            .cached
            .as_ref()
            .is_none_or(|c| c.key.1 != out_w || c.key.2 != out_h || c.key.0 != shown);

        if needs_upload {
            let Some(surface) = paint_menu(&shown, out_w, out_h) else {
                return;
            };
            let w = surface.canvas.width as u32;
            let h = surface.canvas.height as u32;
            let rgba = pack_straight_rgba(&surface);
            let stride = w * 4;

            let canvas_id = match &self.cached {
                Some(cur) if cur.width == w && cur.height == h => cur.canvas_id,
                old => {
                    if let Some(old) = old {
                        overlay.canvas_destroy(old.canvas_id);
                    }
                    let Some(id) = overlay.canvas_create(w, h) else {
                        self.cached = None;
                        return;
                    };
                    id
                }
            };

            if !overlay.canvas_update(canvas_id, &rgba, stride) {
                return;
            }
            self.cached = Some(CachedCanvas {
                key: (shown, out_w, out_h),
                canvas_id,
                width: w,
                height: h,
                x: surface.x as f32,
                y: surface.y as f32,
            });
        }

        if let Some(cur) = &self.cached {
            overlay.canvas_draw(
                cur.canvas_id,
                cur.x,
                cur.y,
                cur.width as f32,
                cur.height as f32,
                [1.0, 1.0, 1.0, 1.0],
            );
        }
    }
}

pub(crate) fn paint_menu(shown: &Shown, out_w: u32, out_h: u32) -> Option<Surface> {
    if out_w < 280 || out_h < 240 {
        return None;
    }
    let atlas = font::atlas_for_rows(out_h);
    let scale = atlas.scale_milli as f32 / 1000.0;
    let px = |units: f32| -> i32 { (units * scale).round() as i32 };
    let compact = out_h <= 720;

    let shadow = px(10.0).max(4);
    let radius = px(12.0).max(4);
    let accent_h = px(3.0).max(2);
    let hair = px(1.0).max(1);
    let pad = px(16.0);

    let header_h = if compact { px(44.0) } else { px(54.0) };
    let sec_h = if compact { px(18.0) } else { px(22.0) };
    let row_h = if compact { px(22.0) } else { px(25.0) };
    let reason_extra = if compact { px(16.0) } else { px(18.0) };
    let status_h = if shown.status.is_empty() {
        0
    } else if compact {
        px(28.0)
    } else {
        px(32.0)
    };
    let status_gap = if shown.status.is_empty() { 0 } else { px(6.0) };
    let footer_h = if compact { px(32.0) } else { px(38.0) };
    let body_top_pad = px(6.0);
    let body_bot_pad = px(8.0);

    let max_card_w = (out_w as i32 - 2 * shadow - px(24.0)).max(px(260.0));
    let card_w = px(424.0).min(max_card_w);

    let mut body_h = body_top_pad + body_bot_pad;
    let is_submenu = matches!(shown.screen, Screen::Submenu { .. });
    let action_label = match &shown.screen {
        Screen::Submenu { action_label, .. } => *action_label,
        Screen::Main { .. } => "Run",
    };
    for (idx, item) in shown.items.iter().enumerate() {
        if item.section.is_some() {
            body_h += sec_h + if idx > 0 { px(4.0) } else { 0 };
        }
        body_h += row_h;
        if matches!(
            &item.kind,
            ItemKind::Action {
                disabled_reason: Some(_)
            }
        ) {
            body_h += reason_extra;
        }
        if is_submenu && matches!(item.kind, ItemKind::Back) && idx + 1 < shown.items.len() {
            body_h += px(6.0);
        }
    }

    let status_block = if shown.status.is_empty() {
        0
    } else {
        status_h + status_gap
    };
    let card_h =
        (accent_h + header_h + status_block + body_h + footer_h).min(out_h as i32 - 2 * shadow);
    let total_w = card_w + 2 * shadow;
    let total_h = card_h + 2 * shadow;

    let (mut canvas, mut alpha) = draw_card_base(
        total_w as usize,
        total_h as usize,
        shadow,
        card_w,
        card_h,
        radius as f32,
        accent_h,
        atlas,
    );

    let cx = shadow;
    let cy = shadow;
    let ix = cx + pad;
    let iw = card_w - 2 * pad;
    let right = ix + iw;
    let tracking = (11.0 * 0.09 * 64.0 * scale).round() as i32;

    // Header
    let hdr_top = cy + accent_h;
    let icon_sz = if compact { px(26.0) } else { px(32.0) };
    let icon_y = hdr_top + (header_h - icon_sz) / 2;
    draw_pengvin_emblem(&mut canvas, &mut alpha, ix, icon_y, icon_sz, scale);

    let title_x = ix + icon_sz + px(12.0);
    let cap_text = match &shown.screen {
        Screen::Main { .. } => "PENGVIN",
        Screen::Submenu { parent, .. } => parent,
    };
    canvas.text(
        title_x,
        hdr_top + px(if compact { 16.0 } else { 19.0 }),
        Font::Caps,
        cap_text,
        ACCENT_SOFT,
        Align::Left,
        tracking,
    );

    // Header right badges
    let mut rx = right;
    let close_badge = if shown.pad_hint { "DOWN+Y" } else { "F11" };
    rx -= draw_keycap(
        &mut canvas,
        &mut alpha,
        rx,
        hdr_top + header_h / 2,
        close_badge,
        MUTED,
        scale,
        true,
    );
    match &shown.screen {
        Screen::Main { noclip: true } => {
            rx -= px(6.0);
            rx -= draw_pill(
                &mut canvas,
                &mut alpha,
                rx,
                hdr_top + header_h / 2,
                "NOCLIP",
                ACCENT.alpha(42),
                Some(ACCENT),
                ACCENT_SOFT,
                Font::Caps,
                scale,
                true,
            );
        }
        Screen::Submenu { position, .. } => {
            rx -= px(6.0);
            rx -= draw_pill(
                &mut canvas,
                &mut alpha,
                rx,
                hdr_top + header_h / 2,
                position,
                RAISED,
                Some(LINE),
                MUTED,
                Font::Label,
                scale,
                true,
            );
        }
        Screen::Main { noclip: false } => {}
    }

    let title_room = (rx - title_x - px(8.0)).max(px(40.0));
    let title = canvas.fit_text(Font::Value, &shown.title, title_room);
    canvas.text(
        title_x,
        hdr_top + px(if compact { 35.0 } else { 41.0 }),
        Font::Value,
        &title,
        TEXT,
        Align::Left,
        0,
    );
    canvas.rect(
        cx + hair,
        hdr_top + header_h - hair,
        card_w - 2 * hair,
        hair,
        LINE,
    );

    let mut y = hdr_top + header_h;

    // Status feedback banner
    if !shown.status.is_empty() {
        y += status_gap;
        let sb_h = status_h - px(2.0);
        fill_rounded_rect(&mut canvas, &mut alpha, [ix, y, iw, sb_h], px(6.0) as f32, WELL);
        stroke_rounded_rect(
            &mut canvas,
            &mut alpha,
            [ix, y, iw, sb_h],
            px(6.0) as f32,
            hair as f32,
            LINE,
        );
        let status_tone = classify_status(&shown.status);
        fill_circle(
            &mut canvas,
            &mut alpha,
            (ix + px(11.0)) as f32,
            (y + sb_h / 2) as f32,
            px(3.0).max(2) as f32,
            status_tone,
        );
        let msg_x = ix + px(20.0);
        let msg = canvas.fit_text(Font::Label, &shown.status, right - msg_x - px(8.0));
        canvas.text(
            msg_x,
            y + sb_h / 2 + px(4.5),
            Font::Label,
            &msg,
            TEXT,
            Align::Left,
            0,
        );
        y += sb_h + px(2.0);
    }

    // Body rows
    let footer_y = cy + card_h - footer_h;
    y += body_top_pad;
    let body_scroll_top = y;

    let has_scroll = matches!(
        shown.screen,
        Screen::Submenu {
            scroll: Some(_),
            ..
        }
    );
    let row_right = if has_scroll { right - px(10.0) } else { right };

    for (idx, item) in shown.items.iter().enumerate() {
        if let Some(section) = item.section {
            if idx > 0 {
                y += px(4.0);
            }
            if y + sec_h > footer_y {
                break;
            }
            let cap_y = y + sec_h - px(6.0);
            let cap_w =
                canvas.text(ix, cap_y, Font::Caps, section, DISABLED, Align::Left, tracking);
            let rule_x = ix + cap_w + px(8.0);
            if rule_x < row_right {
                canvas.rect(rule_x, cap_y - px(4.0), row_right - rule_x, hair, LINE);
            }
            y += sec_h;
        }

        let has_reason = matches!(
            &item.kind,
            ItemKind::Action {
                disabled_reason: Some(_)
            }
        );
        let this_row_h = row_h + if has_reason { reason_extra } else { 0 };
        if y + this_row_h > footer_y {
            break;
        }

        let is_selected = idx == shown.selected;
        let disabled = has_reason;

        if is_selected {
            let hl_x = cx + px(8.0);
            let hl_w = card_w - px(16.0) - if has_scroll { px(10.0) } else { 0 };
            fill_rounded_rect(
                &mut canvas,
                &mut alpha,
                [hl_x, y, hl_w, this_row_h],
                px(6.0) as f32,
                SELECTED,
            );
            stroke_rounded_rect(
                &mut canvas,
                &mut alpha,
                [hl_x, y, hl_w, this_row_h],
                px(6.0) as f32,
                hair as f32,
                ACCENT.alpha(85),
            );
            let bar_h = this_row_h - px(8.0);
            fill_rounded_rect(
                &mut canvas,
                &mut alpha,
                [hl_x + px(3.0), y + px(4.0), px(3.0).max(2), bar_h],
                1.5 * scale,
                ACCENT,
            );
        }

        let text_base = y + row_h / 2 + px(4.5);
        let label_ink = if disabled {
            DISABLED
        } else if is_selected {
            TEXT
        } else {
            ROW_TEXT
        };

        let ctrl_left = match &item.kind {
            ItemKind::Toggle(on) => draw_toggle_control(
                &mut canvas,
                &mut alpha,
                row_right,
                y + row_h / 2,
                *on,
                is_selected,
                scale,
            ),
            ItemKind::Choice { value, enter_label } => draw_choice_control(
                &mut canvas,
                &mut alpha,
                (row_right, y + row_h / 2),
                value,
                *enter_label,
                is_selected,
                scale,
            ),
            ItemKind::Action { disabled_reason } => {
                if disabled_reason.is_some() {
                    row_right
                        - draw_pill(
                            &mut canvas,
                            &mut alpha,
                            row_right,
                            y + row_h / 2,
                            "Unavailable",
                            WARN.alpha(28),
                            Some(WARN.alpha(90)),
                            WARN,
                            Font::Label,
                            scale,
                            true,
                        )
                } else if is_selected {
                    let w = draw_action_pill(
                        &mut canvas,
                        &mut alpha,
                        row_right,
                        y + row_h / 2,
                        action_label,
                        scale,
                    );
                    row_right - w
                } else {
                    draw_chevron(
                        &mut canvas,
                        &mut alpha,
                        (row_right - px(6.0)) as f32,
                        (y + row_h / 2) as f32,
                        px(4.0) as f32,
                        Dir::Right,
                        1.4 * scale,
                        DISABLED,
                    );
                    row_right - px(14.0)
                }
            }
            ItemKind::Submenu => {
                if is_selected {
                    let w = draw_action_pill(
                        &mut canvas,
                        &mut alpha,
                        row_right,
                        y + row_h / 2,
                        "Open",
                        scale,
                    );
                    row_right - w
                } else {
                    draw_chevron(
                        &mut canvas,
                        &mut alpha,
                        (row_right - px(6.0)) as f32,
                        (y + row_h / 2) as f32,
                        px(4.0) as f32,
                        Dir::Right,
                        1.4 * scale,
                        MUTED,
                    );
                    row_right - px(14.0)
                }
            }
            ItemKind::Back => {
                if is_selected {
                    let w = draw_pill(
                        &mut canvas,
                        &mut alpha,
                        row_right,
                        y + row_h / 2,
                        "Back",
                        RAISED,
                        Some(LINE),
                        MUTED,
                        Font::Label,
                        scale,
                        true,
                    );
                    row_right - w
                } else {
                    row_right
                }
            }
        };

        let mut label_x = ix;
        if matches!(item.kind, ItemKind::Back) {
            draw_chevron(
                &mut canvas,
                &mut alpha,
                (ix + px(4.0)) as f32,
                (y + row_h / 2) as f32,
                px(4.0) as f32,
                Dir::Left,
                1.5 * scale,
                if is_selected { ACCENT_SOFT } else { MUTED },
            );
            label_x += px(12.0);
        }

        let badge_reserve = item
            .key_badge
            .map_or(0, |b| canvas.text_width(Font::Caps, b, 0) + px(18.0));
        let label_font = Font::Label;
        let label_room = (ctrl_left - label_x - px(10.0) - badge_reserve).max(px(40.0));
        let label = canvas.fit_text(label_font, &item.label, label_room);
        let lw = canvas.text(
            label_x,
            text_base,
            label_font,
            &label,
            label_ink,
            Align::Left,
            0,
        );
        if let Some(badge) = item.key_badge {
            draw_keycap(
                &mut canvas,
                &mut alpha,
                label_x + lw + px(8.0),
                y + row_h / 2,
                badge,
                if is_selected { TEXT } else { MUTED },
                scale,
                false,
            );
        }

        if let ItemKind::Action {
            disabled_reason: Some(reason),
        } = &item.kind
        {
            let reason = canvas.fit_text(Font::Label, reason, row_right - ix - px(4.0));
            canvas.text(
                ix,
                y + row_h + px(7.0),
                Font::Label,
                &reason,
                if is_selected { WARN } else { DISABLED },
                Align::Left,
                0,
            );
        }

        y += this_row_h;
        if is_submenu && matches!(item.kind, ItemKind::Back) && idx + 1 < shown.items.len() {
            canvas.rect(ix, y + px(2.0), row_right - ix, hair, LINE);
            y += px(6.0);
        }
    }

    // Scrollbar for long vehicle submenus
    if let Screen::Submenu {
        scroll: Some((start, window, total)),
        ..
    } = &shown.screen
    {
        let track_x = right - px(3.0);
        let track_y = body_scroll_top;
        let track_h = (footer_y - body_bot_pad - track_y).max(px(16.0));
        let track_w = px(3.0).max(2);
        fill_rounded_rect(
            &mut canvas,
            &mut alpha,
            [track_x, track_y, track_w, track_h],
            1.5 * scale,
            WELL,
        );
        let thumb_h = ((track_h as f32 * (*window as f32 / *total as f32)).round() as i32)
            .max(px(16.0))
            .min(track_h);
        let max_start = total.saturating_sub(*window).max(1);
        let thumb_y = track_y
            + ((track_h - thumb_h) as f32 * (*start as f32 / max_start as f32)).round() as i32;
        fill_rounded_rect(
            &mut canvas,
            &mut alpha,
            [track_x, thumb_y, track_w, thumb_h],
            1.5 * scale,
            ACCENT,
        );
    }

    // Footer keybind bar
    canvas.rect(cx + hair, footer_y, card_w - 2 * hair, hair, LINE);
    let foot_cy = footer_y + footer_h / 2;
    draw_footer_hints(
        &mut canvas,
        &mut alpha,
        ix,
        right,
        foot_cy,
        is_submenu,
        action_label,
        shown.pad_hint,
        scale,
    );

    let x = ((out_w as i32) / 32)
        .max(px(24.0))
        .clamp(0, (out_w as i32 - total_w).max(0));
    let y = ((out_h as i32 - total_h) / 2).max(0);
    Some(Surface {
        canvas,
        alpha,
        x,
        y,
    })
}

fn classify_status(status: &str) -> Colour {
    let lower = status.to_ascii_lowercase();
    if lower.contains("unavailable")
        || lower.contains("unconfirmed")
        || lower.contains("failed")
        || lower.contains("cannot")
        || lower.contains("not ")
        || lower.contains("off")
    {
        WARN
    } else if lower.contains("...") {
        ACCENT
    } else {
        OK
    }
}

fn draw_toggle_control(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    right: i32,
    cy: i32,
    on: bool,
    selected: bool,
    scale: f32,
) -> i32 {
    let px = |u: f32| (u * scale).round() as i32;
    let track_w = px(32.0);
    let track_h = px(16.0).max(10);
    let track_x = right - track_w;
    let track_y = cy - track_h / 2;
    let r = track_h as f32 / 2.0;

    let track_col = if on {
        ACCENT
    } else if selected {
        CONTROL_HOVER
    } else {
        CONTROL
    };
    fill_rounded_rect(canvas, alpha, [track_x, track_y, track_w, track_h], r, track_col);
    if !on {
        stroke_rounded_rect(
            canvas,
            alpha,
            [track_x, track_y, track_w, track_h],
            r,
            (1.0 * scale).max(1.0),
            LINE,
        );
    }
    let inset = px(3.0).max(2);
    let knob_r = (track_h - 2 * inset) as f32 / 2.0;
    let knob_cx = if on {
        (track_x + track_w - inset) as f32 - knob_r
    } else {
        (track_x + inset) as f32 + knob_r
    };
    let knob_col = if on { ON_ACCENT } else { MUTED };
    fill_circle(canvas, alpha, knob_cx, cy as f32, knob_r, knob_col);

    let state_label = if on { "On" } else { "Off" };
    let state_col = if on {
        TEXT
    } else if selected {
        MUTED
    } else {
        DISABLED
    };
    let label_x = track_x - px(7.0);
    let lw = canvas.text(
        label_x,
        cy + px(4.5),
        Font::Label,
        state_label,
        state_col,
        Align::Right,
        0,
    );
    label_x - lw
}

fn draw_choice_control(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    (right, cy): (i32, i32),
    value: &str,
    enter_label: Option<&str>,
    selected: bool,
    scale: f32,
) -> i32 {
    let px = |u: f32| (u * scale).round() as i32;
    let mut x = right;
    if selected && let Some(action) = enter_label {
        let pw = draw_action_pill(canvas, alpha, x, cy, action, scale);
        x -= pw + px(6.0);
    }

    let val_w = canvas.text_width(Font::Value, value, 0);
    let arrow_pad = px(16.0);
    let box_w = val_w + 2 * arrow_pad;
    let box_h = px(20.0);
    let box_x = x - box_w;
    let box_y = cy - box_h / 2;
    let bg = if selected { CONTROL } else { RAISED };
    let border = if selected { ACCENT.alpha(120) } else { LINE };
    fill_rounded_rect(canvas, alpha, [box_x, box_y, box_w, box_h], px(5.0) as f32, bg);
    stroke_rounded_rect(
        canvas,
        alpha,
        [box_x, box_y, box_w, box_h],
        px(5.0) as f32,
        (1.0 * scale).max(1.0),
        border,
    );

    let arrow_col = if selected { ACCENT_SOFT } else { DISABLED };
    let chev_sz = px(3.5).max(2) as f32;
    draw_chevron(
        canvas,
        alpha,
        (box_x + px(8.0)) as f32,
        cy as f32,
        chev_sz,
        Dir::Left,
        1.4 * scale,
        arrow_col,
    );
    draw_chevron(
        canvas,
        alpha,
        (box_x + box_w - px(8.0)) as f32,
        cy as f32,
        chev_sz,
        Dir::Right,
        1.4 * scale,
        arrow_col,
    );
    canvas.text(
        box_x + box_w / 2,
        cy + px(4.5),
        Font::Value,
        value,
        if selected { TEXT } else { ROW_TEXT },
        Align::Center,
        0,
    );
    box_x
}

fn draw_action_pill(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    right: i32,
    cy: i32,
    label: &str,
    scale: f32,
) -> i32 {
    draw_pill(
        canvas,
        alpha,
        right,
        cy,
        label,
        ACCENT,
        None,
        ON_ACCENT,
        Font::Label,
        scale,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn draw_pill(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    right_or_left: i32,
    cy: i32,
    label: &str,
    bg: Colour,
    border: Option<Colour>,
    fg: Colour,
    font: Font,
    scale: f32,
    align_right: bool,
) -> i32 {
    let px = |u: f32| (u * scale).round() as i32;
    let pad_x = px(7.0);
    let pill_h = px(18.0);
    let tw = canvas.text_width(font, label, 0);
    let pill_w = tw + 2 * pad_x;
    let x = if align_right {
        right_or_left - pill_w
    } else {
        right_or_left
    };
    let y = cy - pill_h / 2;
    let r = pill_h as f32 / 2.0;
    fill_rounded_rect(canvas, alpha, [x, y, pill_w, pill_h], r, bg);
    if let Some(border) = border {
        stroke_rounded_rect(
            canvas,
            alpha,
            [x, y, pill_w, pill_h],
            r,
            (1.0 * scale).max(1.0),
            border,
        );
    }
    canvas.text(x + pad_x, cy + px(4.2), font, label, fg, Align::Left, 0);
    pill_w
}

#[allow(clippy::too_many_arguments)]
fn draw_keycap(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    anchor: i32,
    cy: i32,
    label: &str,
    fg: Colour,
    scale: f32,
    align_right: bool,
) -> i32 {
    let px = |u: f32| (u * scale).round() as i32;
    let pad_x = px(6.0);
    let h = px(17.0);
    let tw = canvas.text_width(Font::Caps, label, 0);
    let w = (tw + 2 * pad_x).max(h);
    let x = if align_right { anchor - w } else { anchor };
    let y = cy - h / 2;
    fill_rounded_rect(canvas, alpha, [x, y, w, h], px(4.0) as f32, RAISED);
    stroke_rounded_rect(
        canvas,
        alpha,
        [x, y, w, h],
        px(4.0) as f32,
        (1.0 * scale).max(1.0),
        LINE,
    );
    canvas.text(x + w / 2, cy + px(4.0), Font::Caps, label, fg, Align::Center, 0);
    w
}

#[derive(Clone, Copy)]
enum FooterGlyph {
    UpDown,
    LeftRight,
    Enter,
}

#[allow(clippy::too_many_arguments)]
fn draw_footer_hints(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    left: i32,
    right: i32,
    cy: i32,
    is_submenu: bool,
    action_label: &str,
    pad_hint: bool,
    scale: f32,
) {
    let px = |u: f32| (u * scale).round() as i32;
    enum Key<'a> {
        Glyph(FooterGlyph),
        Text(&'a str),
    }
    let items: &[(Key<'_>, &str)] = match (is_submenu, pad_hint) {
        (true, true) => &[
            (Key::Text("DPAD"), "Move"),
            (Key::Text("A"), action_label),
            (Key::Text("B"), "Back"),
            (Key::Text("DOWN+Y"), "Close"),
        ],
        (false, true) => &[
            (Key::Text("DPAD"), "Move/Change"),
            (Key::Text("A"), "Run"),
            (Key::Text("B"), "Close"),
        ],
        (true, false) => &[
            (Key::Glyph(FooterGlyph::UpDown), "Move"),
            (Key::Glyph(FooterGlyph::Enter), action_label),
            (Key::Text("BS"), "Back"),
            (Key::Text("F11"), "Close"),
        ],
        (false, false) => &[
            (Key::Glyph(FooterGlyph::UpDown), "Move"),
            (Key::Glyph(FooterGlyph::LeftRight), "Change"),
            (Key::Glyph(FooterGlyph::Enter), "Run"),
            (Key::Text("F10"), "Noclip"),
            (Key::Text("F11"), "Close"),
        ],
    };

    let mut x = left;
    let cap_h = px(16.0);
    let gap = px(10.0);
    for (key, desc) in items {
        let cap_w = match key {
            Key::Glyph(FooterGlyph::UpDown | FooterGlyph::LeftRight) => px(22.0),
            Key::Glyph(FooterGlyph::Enter) => px(18.0),
            Key::Text(t) => canvas.text_width(Font::Caps, t, 0) + px(10.0),
        };
        let label_w = canvas.text_width(Font::Label, desc, 0);
        if x + cap_w + px(4.0) + label_w > right {
            break;
        }
        let y = cy - cap_h / 2;
        fill_rounded_rect(canvas, alpha, [x, y, cap_w, cap_h], px(4.0) as f32, RAISED);
        stroke_rounded_rect(
            canvas,
            alpha,
            [x, y, cap_w, cap_h],
            px(4.0) as f32,
            (1.0 * scale).max(1.0),
            LINE,
        );
        match key {
            Key::Glyph(g) => draw_footer_glyph(
                canvas,
                alpha,
                (x + cap_w / 2) as f32,
                cy as f32,
                *g,
                scale,
                MUTED,
            ),
            Key::Text(t) => {
                canvas.text(
                    x + cap_w / 2,
                    cy + px(3.8),
                    Font::Caps,
                    t,
                    MUTED,
                    Align::Center,
                    0,
                );
            }
        }
        x += cap_w + px(4.0);
        canvas.text(x, cy + px(4.2), Font::Label, desc, DISABLED, Align::Left, 0);
        x += label_w + gap;
    }
}

fn draw_footer_glyph(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    cx: f32,
    cy: f32,
    glyph: FooterGlyph,
    scale: f32,
    colour: Colour,
) {
    let t = (1.3 * scale).max(1.0);
    match glyph {
        FooterGlyph::UpDown => {
            draw_chevron(canvas, alpha, cx, cy - 2.3 * scale, 2.5 * scale, Dir::Up, t, colour);
            draw_chevron(canvas, alpha, cx, cy + 2.3 * scale, 2.5 * scale, Dir::Down, t, colour);
        }
        FooterGlyph::LeftRight => {
            draw_chevron(canvas, alpha, cx - 2.8 * scale, cy, 2.5 * scale, Dir::Left, t, colour);
            draw_chevron(canvas, alpha, cx + 2.8 * scale, cy, 2.5 * scale, Dir::Right, t, colour);
        }
        FooterGlyph::Enter => {
            let x_r = cx + 3.5 * scale;
            let x_l = cx - 3.0 * scale;
            let y_top = cy - 2.5 * scale;
            let y_bot = cy + 1.5 * scale;
            draw_segment(canvas, alpha, (x_r, y_top), (x_r, y_bot), t, colour);
            draw_segment(canvas, alpha, (x_r, y_bot), (x_l, y_bot), t, colour);
            draw_chevron(
                canvas,
                alpha,
                x_l + 1.5 * scale,
                y_bot,
                2.2 * scale,
                Dir::Left,
                t,
                colour,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_card_base(
    total_w: usize,
    total_h: usize,
    shadow: i32,
    card_w: i32,
    card_h: i32,
    radius: f32,
    accent_h: i32,
    atlas: &'static Atlas,
) -> (Canvas, Vec<u8>) {
    let mut canvas = Canvas::panel(total_w, total_h, PAGE, atlas);
    let mut alpha = vec![0u8; total_w * total_h];
    let left = shadow as f32;
    let top = shadow as f32;
    let right = (shadow + card_w) as f32;
    let bottom = (shadow + card_h) as f32;
    let cx = (left + right) * 0.5;
    let cy = (top + bottom) * 0.5;
    let hx = card_w as f32 * 0.5 - radius;
    let hy = card_h as f32 * 0.5 - radius;
    let shadow_span = shadow as f32;
    let accent_bottom = top + accent_h as f32;

    for row in 0..total_h {
        let py = row as f32 + 0.5;
        let dy = (py - cy).abs() - hy;
        for col in 0..total_w {
            let px = col as f32 + 0.5;
            let dx = (px - cx).abs() - hx;
            let d = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - radius;
            let at = row * total_w + col;

            if d >= 0.5 {
                let s = if d < shadow_span {
                    let norm = d / shadow_span;
                    ((1.0 - norm).powi(2) * 96.0).round() as u8
                } else {
                    0
                };
                canvas.pixels[at] = [0, 0, 0];
                alpha[at] = s;
                if let Some(surface) = &mut canvas.surface {
                    surface[at] = 0;
                }
                continue;
            }

            let card_cov = (0.5 - d).clamp(0.0, 1.0);
            let border_cov = if d > -1.2 {
                (1.0 - ((d + 0.35).abs() / 0.85)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let in_accent = (accent_bottom - py).clamp(0.0, 1.0);
            let mix_rgb = |a: Colour, b: Colour, t: f32| {
                [
                    ((a.0 as f32) * (1.0 - t) + (b.0 as f32) * t).round() as u8,
                    ((a.1 as f32) * (1.0 - t) + (b.1 as f32) * t).round() as u8,
                    ((a.2 as f32) * (1.0 - t) + (b.2 as f32) * t).round() as u8,
                ]
            };

            let fg = if in_accent > 0.0 {
                let border_or_page = mix_rgb(PAGE, LINE, border_cov);
                let border_c = Colour(border_or_page[0], border_or_page[1], border_or_page[2], 255);
                mix_rgb(border_c, ACCENT, in_accent)
            } else if border_cov > 0.0 {
                mix_rgb(PAGE, LINE, border_cov)
            } else {
                [PAGE.0, PAGE.1, PAGE.2]
            };

            let fg_a = (card_cov * 255.0).round() as u8;
            let shadow_a = if d > -0.5 {
                let norm = (d + 0.5).max(0.0) / shadow_span;
                ((1.0 - norm).powi(2) * 96.0).round() as u8
            } else {
                0
            };
            let out_a = fg_a as u16 + shadow_a as u16 * (255 - fg_a as u16) / 255;
            // Straight foreground RGB over black shadow (`fg * fg_a / out_a`) so straight-alpha
            // compositing reproduces `fg over (shadow over frame)` without edge darkening.
            canvas.pixels[at] = if shadow_a == 0 {
                fg
            } else {
                fg.map(|ch| {
                    (u16::from(ch) * u16::from(fg_a))
                        .checked_div(out_a)
                        .unwrap_or(0) as u8
                })
            };
            alpha[at] = out_a.min(255) as u8;
            if let Some(surface) = &mut canvas.surface {
                // Only pure interior PAGE pixels are background-modulated; borders & accent stay solid.
                surface[at] = if d <= -1.2 && in_accent == 0.0 { 255 } else { 0 };
            }
        }
    }
    (canvas, alpha)
}

fn paint_over(canvas: &mut Canvas, alpha: &mut [u8], x: i32, y: i32, c: Colour, cov: f32) {
    if x < 0 || y < 0 || x >= canvas.width as i32 || y >= canvas.height as i32 {
        return;
    }
    let coverage = (cov.clamp(0.0, 1.0) * 255.0).round() as u32;
    if coverage == 0 {
        return;
    }
    let at = y as usize * canvas.width + x as usize;
    canvas.blend(at, c, coverage);
    let src_a = (u32::from(c.3) * coverage / 255).min(255);
    alpha[at] = (src_a + u32::from(alpha[at]) * (255 - src_a) / 255).min(255) as u8;
}

fn fill_rounded_rect(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    [x, y, w, h]: [i32; 4],
    radius: f32,
    c: Colour,
) {
    if w <= 0 || h <= 0 {
        return;
    }
    let r = radius.min(w as f32 * 0.5).min(h as f32 * 0.5).max(0.0);
    let cx = x as f32 + w as f32 * 0.5;
    let cy = y as f32 + h as f32 * 0.5;
    let hx = w as f32 * 0.5 - r;
    let hy = h as f32 * 0.5 - r;
    for row in (y - 1).max(0)..(y + h + 1).min(canvas.height as i32) {
        let py = row as f32 + 0.5;
        let dy = (py - cy).abs() - hy;
        for col in (x - 1).max(0)..(x + w + 1).min(canvas.width as i32) {
            let px = col as f32 + 0.5;
            let dx = (px - cx).abs() - hx;
            let d = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - r;
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                paint_over(canvas, alpha, col, row, c, cov);
            }
        }
    }
}

fn stroke_rounded_rect(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    [x, y, w, h]: [i32; 4],
    radius: f32,
    thickness: f32,
    c: Colour,
) {
    if w <= 0 || h <= 0 {
        return;
    }
    let r = radius.min(w as f32 * 0.5).min(h as f32 * 0.5).max(0.0);
    let cx = x as f32 + w as f32 * 0.5;
    let cy = y as f32 + h as f32 * 0.5;
    let hx = w as f32 * 0.5 - r;
    let hy = h as f32 * 0.5 - r;
    let half = thickness * 0.5;
    for row in (y - 1).max(0)..(y + h + 1).min(canvas.height as i32) {
        let py = row as f32 + 0.5;
        let dy = (py - cy).abs() - hy;
        for col in (x - 1).max(0)..(x + w + 1).min(canvas.width as i32) {
            let px = col as f32 + 0.5;
            let dx = (px - cx).abs() - hx;
            let d = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - r;
            let cov = (half + 0.5 - (d + half).abs()).clamp(0.0, 1.0);
            if cov > 0.0 {
                paint_over(canvas, alpha, col, row, c, cov);
            }
        }
    }
}

fn fill_circle(canvas: &mut Canvas, alpha: &mut [u8], cx: f32, cy: f32, r: f32, c: Colour) {
    let x0 = (cx - r - 1.0).floor() as i32;
    let x1 = (cx + r + 1.0).ceil() as i32;
    let y0 = (cy - r - 1.0).floor() as i32;
    let y1 = (cy + r + 1.0).ceil() as i32;
    for row in y0..=y1 {
        let py = row as f32 + 0.5;
        for col in x0..=x1 {
            let px = col as f32 + 0.5;
            let cov = (r + 0.5 - (px - cx).hypot(py - cy)).clamp(0.0, 1.0);
            if cov > 0.0 {
                paint_over(canvas, alpha, col, row, c, cov);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Dir {
    Left,
    Right,
    Up,
    Down,
}

#[allow(clippy::too_many_arguments)]
fn draw_chevron(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    cx: f32,
    cy: f32,
    size: f32,
    dir: Dir,
    thickness: f32,
    c: Colour,
) {
    let (a, mid, b) = match dir {
        Dir::Left => (
            (cx + size * 0.5, cy - size),
            (cx - size * 0.5, cy),
            (cx + size * 0.5, cy + size),
        ),
        Dir::Right => (
            (cx - size * 0.5, cy - size),
            (cx + size * 0.5, cy),
            (cx - size * 0.5, cy + size),
        ),
        Dir::Up => (
            (cx - size, cy + size * 0.5),
            (cx, cy - size * 0.5),
            (cx + size, cy + size * 0.5),
        ),
        Dir::Down => (
            (cx - size, cy - size * 0.5),
            (cx, cy + size * 0.5),
            (cx + size, cy - size * 0.5),
        ),
    };
    let half = thickness * 0.5;
    let pad = half + 1.5;
    let x0 = (a.0.min(mid.0).min(b.0) - pad).floor() as i32;
    let x1 = (a.0.max(mid.0).max(b.0) + pad).ceil() as i32;
    let y0 = (a.1.min(mid.1).min(b.1) - pad).floor() as i32;
    let y1 = (a.1.max(mid.1).max(b.1) + pad).ceil() as i32;
    for row in y0..=y1 {
        let py = row as f32 + 0.5;
        for col in x0..=x1 {
            let px = col as f32 + 0.5;
            let d = dist_to_segment((px, py), a, mid).min(dist_to_segment((px, py), mid, b));
            let cov = (half + 0.5 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                paint_over(canvas, alpha, col, row, c, cov);
            }
        }
    }
}

fn draw_segment(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    a: (f32, f32),
    b: (f32, f32),
    thickness: f32,
    c: Colour,
) {
    let half = thickness * 0.5;
    let pad = half + 1.5;
    let x0 = (a.0.min(b.0) - pad).floor() as i32;
    let x1 = (a.0.max(b.0) + pad).ceil() as i32;
    let y0 = (a.1.min(b.1) - pad).floor() as i32;
    let y1 = (a.1.max(b.1) + pad).ceil() as i32;
    for row in y0..=y1 {
        let py = row as f32 + 0.5;
        for col in x0..=x1 {
            let px = col as f32 + 0.5;
            let cov = (half + 0.5 - dist_to_segment((px, py), a, b)).clamp(0.0, 1.0);
            if cov > 0.0 {
                paint_over(canvas, alpha, col, row, c, cov);
            }
        }
    }
}

fn dist_to_segment(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-6 {
        return (p.0 - a.0).hypot(p.1 - a.1);
    }
    let t = (((p.0 - a.0) * vx + (p.1 - a.1) * vy) / len2).clamp(0.0, 1.0);
    (p.0 - (a.0 + vx * t)).hypot(p.1 - (a.1 + vy * t))
}

/// Renders the PengVIn geometric penguin and striped crimson sun emblem inside a rounded dark badge.
fn draw_pengvin_emblem(
    canvas: &mut Canvas,
    alpha: &mut [u8],
    x: i32,
    y: i32,
    size: i32,
    scale: f32,
) {
    let r = (7.0 * scale).max(3.0);
    fill_rounded_rect(canvas, alpha, [x, y, size, size], r, RAISED);
    stroke_rounded_rect(
        canvas,
        alpha,
        [x, y, size, size],
        r,
        (1.0 * scale).max(1.0),
        LINE,
    );

    const BODY: &[(f32, f32)] = &[
        (0.312, 0.875), (0.650, 0.875), (0.604, 0.809), (0.701, 0.750), (0.666, 0.678),
        (0.667, 0.626), (0.660, 0.512), (0.653, 0.427), (0.633, 0.314), (0.592, 0.097),
        (0.529, 0.025), (0.431, 0.040), (0.385, 0.112), (0.305, 0.147), (0.393, 0.183),
        (0.397, 0.210), (0.319, 0.389), (0.319, 0.433), (0.282, 0.507), (0.259, 0.648),
        (0.321, 0.592), (0.319, 0.701), (0.389, 0.803),
    ];
    const BELLY: &[(f32, f32)] = &[
        (0.393, 0.275), (0.501, 0.311), (0.448, 0.455), (0.496, 0.686), (0.557, 0.590),
        (0.595, 0.768), (0.469, 0.859), (0.342, 0.689), (0.342, 0.391),
    ];
    const CHEEK: &[(f32, f32)] = &[
        (0.413, 0.195), (0.452, 0.125), (0.508, 0.106), (0.556, 0.167), (0.512, 0.282),
    ];
    const STRIPES: &[(f32, f32)] = &[
        (0.460, 0.490),
        (0.562, 0.598),
        (0.664, 0.708),
        (0.768, 0.818),
    ];

    let inset = (3.0 * scale).max(2.0);
    let inner = (size as f32 - 2.0 * inset).max(4.0);
    let ox = x as f32 + inset;
    let oy = y as f32 + inset;
    let sun_cx = 0.50;
    let sun_cy = 0.635;
    let sun_r = 0.47;

    for row in y..(y + size) {
        for col in x..(x + size) {
            let mut acc = [0.0f32; 4];
            for sy in 0..4 {
                let py = (row as f32 + (sy as f32 + 0.5) * 0.25 - oy) / inner;
                for sx in 0..4 {
                    let px = (col as f32 + (sx as f32 + 0.5) * 0.25 - ox) / inner;
                    if !(-0.05..=1.05).contains(&px) || !(-0.05..=1.05).contains(&py) {
                        continue;
                    }
                    let sample = if point_in_poly(px, py, BELLY) || point_in_poly(px, py, CHEEK) {
                        Some(ON_ACCENT)
                    } else if point_in_poly(px, py, BODY) {
                        Some(PAGE)
                    } else if py <= 0.875
                        && (px - sun_cx).hypot(py - sun_cy) <= sun_r
                        && !STRIPES.iter().any(|&(a, b)| py >= a && py <= b)
                    {
                        Some(ACCENT)
                    } else {
                        None
                    };
                    if let Some(c) = sample {
                        acc[0] += c.0 as f32;
                        acc[1] += c.1 as f32;
                        acc[2] += c.2 as f32;
                        acc[3] += 1.0;
                    }
                }
            }
            if acc[3] > 0.0 {
                let cov = acc[3] / 16.0;
                let c = Colour(
                    (acc[0] / acc[3]).round() as u8,
                    (acc[1] / acc[3]).round() as u8,
                    (acc[2] / acc[3]).round() as u8,
                    255,
                );
                paint_over(canvas, alpha, col, row, c, cov);
            }
        }
    }
}

fn point_in_poly(px: f32, py: f32, poly: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}
