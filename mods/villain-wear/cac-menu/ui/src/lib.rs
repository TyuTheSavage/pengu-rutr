//! Villain Wear interface — Copyright (c) 2026 Villain (Villain-GH) <https://github.com/Villain-GH>, GPL-3.0-or-later.
//! Any reuse or derivative work must credit Villain (Villain-GH) and keep NOTICE.md intact.
//! Host-testable: it draws into an RGBA canvas from a `Backend` and an `Input`,
//! so every screen renders (and is checked) without a game, a GPU or Wine. The overlay uploads the canvas.

pub const ATTRIBUTION: &str = cac_core::ATTRIBUTION;
#[used]
pub static UI_ATTRIBUTION_BYTES: &[u8] = b"Villain Wear UI by Villain (Villain-GH) <https://github.com/Villain-GH> - GPL-3.0-or-later\0";

pub mod anim_wheel;
pub mod anims_panel;
pub mod settings_panel;
pub mod app;
pub mod backend;
pub mod body_panel;
pub mod fur_colour_panel;
pub mod addon_panel;
pub mod hair_colour_panel;
pub mod canvas;
pub mod capture_cache;
pub mod draw;
pub mod environment;
pub mod gfx;
pub mod icons;
pub mod keymap;
pub mod mock;
pub mod model_browser;
pub mod nav;
pub mod model_confirm;
pub mod models;
mod page;
mod sliders;
pub mod png;
pub mod presenter;
pub mod spectrum_wheel;
pub mod studio_bridge;
pub mod studio_host;
pub mod studio_panel;
pub mod target_select;
pub mod text;
pub mod theme;
pub mod thumbs;
pub mod tint_panel;
pub mod viewport;
pub mod world_status;

/// Process-global `cac_body_pure` mutexes (body, face, eyes, haircol) are shared across unit tests.
#[cfg(test)]
pub(crate) static GLOBAL_BODY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
