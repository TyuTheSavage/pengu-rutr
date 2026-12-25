//! A complete character look in memory: which model, what is worn, and the continuous settings
//! (height, body sliders). Colours that the title only offers as items (hair colour, makeup, skin
//! tone) are pieces of the outfit. Face sliders and any further parameter find their place here
//! once their title routines are proven; until then nothing is stored for them.

use crate::outfit::Outfit;

/// Most body sliders one look may hold.
pub const MAX_SLIDERS: usize = 256;
/// Most face sculpt sliders one look may hold.
pub const MAX_FACE_SLIDERS: usize = 64;
/// Most hair colour lines one look may hold.
pub const MAX_HAIR_COL: usize = 16;
/// Most material overrides one look may hold.
pub const MAX_MAT_OVERRIDES: usize = 512;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Appearance {
    /// Ped model name, `None` = leave the player's model alone.
    pub model: Option<String>,
    /// Height in centimetres, `None` = the model's own.
    pub height_cm: Option<f32>,
    /// Whole-body size scale, `None` = the model's own.
    pub body_size: Option<f32>,
    /// Body slider `(game morph id, value)`, in the order they were set.
    sliders: Vec<(u32, f32)>,
    /// Face sculpt sliders `(key, value)`.
    pub face_sliders: Vec<(String, f32)>,
    /// Custom eye colour RGB, `None` = the model's own.
    pub eye_rgb: Option<[u8; 3]>,
    /// Custom hair colour specification lines (payload after `haircol `).
    pub hair_col: Vec<String>,
    /// Per-item zone colourways `(item, colourway)`.
    pub colourways: Vec<(u32, crate::colourway::Colourway)>,
    /// Per-part full-RGB material overrides `(item, part, rgb)`.
    pub mat_overrides: Vec<(u32, u8, [u8; 3])>,
    pub outfit: Outfit,
}

impl Appearance {
    pub fn new() -> Appearance {
        Appearance::default()
    }

    pub fn sliders(&self) -> &[(u32, f32)] {
        &self.sliders
    }

    pub fn slider(&self, id: u32) -> Option<f32> {
        self.sliders.iter().find(|(i, _)| *i == id).map(|(_, v)| *v)
    }

    /// Sets a slider; false (nothing changed) for NaN or infinity, or when `MAX_SLIDERS` are set already.
    pub fn set_slider(&mut self, id: u32, value: f32) -> bool {
        if !value.is_finite() {
            return false;
        }
        if let Some(s) = self.sliders.iter_mut().find(|(i, _)| *i == id) {
            s.1 = value;
            return true;
        }
        if self.sliders.len() >= MAX_SLIDERS {
            return false;
        }
        self.sliders.push((id, value));
        true
    }

    /// Sets the height; false for a value that is not a finite positive number.
    pub fn set_height(&mut self, cm: f32) -> bool {
        if !(cm.is_finite() && cm > 0.0) {
            return false;
        }
        self.height_cm = Some(cm);
        true
    }

    /// Sets whole-body size; false for a value that is not a finite positive number.
    pub fn set_body_size(&mut self, size: f32) -> bool {
        if !(size.is_finite() && size > 0.0) {
            return false;
        }
        self.body_size = Some(size);
        true
    }
}
