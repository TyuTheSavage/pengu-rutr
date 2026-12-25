//! The player character's eye colour: the menu's Eyes tab and the DLL meet here (villain-wear `eye_colour.rs` dresses
//! the character in a private eye item and draws the colour into its private eye texture through PengVIn's texture
//! override, so NPC eyes never change). The DLL publishes whether eye colour works and whose eyes the menu's character
//! has; the menu writes a colour (or `None`, the character's own) and bumps `rev`; the DLL applies and saves each new
//! `rev`, kept per character model.

use std::sync::{Mutex, MutexGuard};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EyeShared {
    /// Texture override on (`texture_override = on`): eye colour can be drawn.
    pub enabled: bool,
    /// The menu's character by name ("Lucia", "Jason" or "This character"); `None`: no character to colour.
    pub character: Option<&'static str>,
    /// The character's chosen colour; `None` = their own.
    pub rgb: Option<[u8; 3]>,
    /// Bumped by each menu change; the DLL applies changes it has not applied yet.
    pub rev: u64,
    /// `rev` when the colour was last loaded or saved (Wear); `rev != loaded_rev`: an eye colour not worn yet (the
    /// menu asks Wear / Just exit on close).
    pub loaded_rev: u64,
    /// A swatch under the pointer: shown on the character while hovered, never saved and never a change to Wear.
    pub hover: Option<[u8; 3]>,
}

static EYES: Mutex<EyeShared> = Mutex::new(EyeShared { enabled: false, character: None, rgb: None, rev: 0, loaded_rev: 0, hover: None });

pub fn lock() -> MutexGuard<'static, EyeShared> {
    EYES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Menu: the character's eye colour to `rgb` (`None`: their own). Only while enabled and there is a character.
pub fn ui_set(rgb: Option<[u8; 3]>) -> bool {
    let mut g = lock();
    if !g.enabled || g.character.is_none() || g.rgb == rgb {
        return false;
    }
    g.rgb = rgb;
    g.rev += 1;
    true
}

/// Menu: the swatch under the pointer (`None`: none). Only while enabled and there is a character.
pub fn ui_hover(rgb: Option<[u8; 3]>) {
    let mut g = lock();
    let rgb = rgb.filter(|_| g.enabled && g.character.is_some());
    if g.hover != rgb {
        g.hover = rgb;
    }
}

/// The colour the character shows now: a hovered swatch, else the chosen colour (`None` = their own).
pub fn shown(g: &EyeShared) -> Option<[u8; 3]> {
    g.hover.or(g.rgb)
}

/// Eye colours offered as one-click swatches (name, colour).
pub const PRESETS: [(&str, [u8; 3]); 12] = [
    ("Dark brown", [0x3b, 0x24, 0x14]),
    ("Brown", [0x6b, 0x43, 0x22]),
    ("Hazel", [0x8a, 0x6a, 0x32]),
    ("Amber", [0xc0, 0x80, 0x20]),
    ("Green", [0x3c, 0x8a, 0x4a]),
    ("Emerald", [0x20, 0xb0, 0x60]),
    ("Grey", [0x80, 0x88, 0x90]),
    ("Blue grey", [0x5a, 0x78, 0x96]),
    ("Blue", [0x2e, 0x6c, 0xc8]),
    ("Ice blue", [0x8c, 0xc8, 0xf0]),
    ("Violet", [0x80, 0x48, 0xc0]),
    ("Red", [0xc0, 0x20, 0x28]),
];
