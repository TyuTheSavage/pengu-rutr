//! The three appearances are kept apart here, too: `committed` (what the player accepted), `shown`
//! (what the character is asked to show: the preview, if any) and `actual` (the title's worn list as last read).

use std::sync::Arc;

use cac_core::{Appearance, Catalog, Piece, SaveWait, TryOnInput, TryOnStatus};

#[derive(Clone, Debug)]
pub struct View {
    pub status: TryOnStatus,
    /// The piece being shown on trial, if any.
    pub preview: Option<Piece>,
    pub committed: Appearance,
    /// What the title reports worn. Not the same as `committed`: it differs while a preview or a repair is under way.
    pub actual: Vec<Piece>,
    pub safe_to_save: bool,
}

pub fn capture_appearance(
    pieces: impl IntoIterator<Item = Piece>,
    hair: impl FnOnce(&cac_body_pure::haircol::HairShared) -> Option<cac_body_pure::haircol::Spec>,
    lead: Option<cac_core::colourway::Lead>,
    colourways: &cac_core::colourway::ColourwayBook,
    materials: &cac_core::mat_override::MatOverrideBook,
) -> Appearance {
    let mut look = Appearance::new();
    look.outfit = cac_core::Outfit::from_pieces(pieces);
    {
        let body = cac_body_pure::shared::lock();
        if body.enabled {
            if let Some(size) = body.ov.size {
                look.set_body_size(size);
            }
            for &(id, value) in &body.ov.ctl {
                look.set_slider(id, value);
            }
        }
    }
    {
        let face = cac_body_pure::face::lock();
        if face.enabled {
            for (ctl, &value) in cac_body_pure::face::FACE_CTLS.iter().zip(&face.values.0) {
                if value.is_finite() && value != 0.0 {
                    look.face_sliders.push((ctl.key.to_string(), value));
                }
            }
        }
    }
    {
        let eyes = cac_body_pure::eyes::lock();
        if eyes.enabled {
            look.eye_rgb = eyes.rgb;
        }
    }
    let spec = {
        let shared = cac_body_pure::haircol::lock();
        if shared.enabled { hair(&shared) } else { None }
    };
    if let Some(spec) = spec {
        look.hair_col = cac_body_pure::haircol::payloads(&spec).collect();
    }
    if let Some(lead) = lead {
        look.colourways = colourways.of_lead(lead);
    }
    look.mat_overrides = materials.entries().collect();
    look
}

pub trait Backend {
    fn catalog(&self) -> &Arc<Catalog>;
    fn view(&self) -> View;
    fn send(&mut self, input: TryOnInput);
    /// The wear style the menu chose for `item` (findings/CS-wear-styles.md), told just before the Hover that shows it:
    /// Some(variant) = chosen in the strip's Style row (the default variant included), None = the item keeps its own
    /// (a kept style, the player's, else the default). The mock ignores it; the DLL passes it to the title with the pick.
    fn style_hint(&mut self, _item: u32, _chosen: Option<u32>) {}
    /// Replaces the committed look (undo, redo, reset, apply a saved look).
    fn set_committed(&mut self, look: Appearance);
    /// Asks to save the committed look now; `Ok` only when the session is verified at this moment.
    fn try_save(&mut self) -> Result<Appearance, SaveWait>;
    /// Advances time by `dt_ms` (the prototype's simulated game; the DLL's frame hook does this itself).
    fn advance(&mut self, dt_ms: u32);

    /// The look controls (mod on/off, look 0 to 14, wardrobe mode, saved outfit, hook state).
    fn controls(&self) -> Controls;
    fn controls_mut(&mut self) -> &mut dyn ControlsApi;
}

// ---- the player's look controls (the Vicky mod's settings, now part of the studio)

/// How the title's own wardrobe, barber and shops treat the look: `Off` always the chosen look, `On` the title's
/// wardrobe wins, `Auto` the wardrobe wins unless it holds Lucia's own body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WardrobeMode {
    Off,
    Auto,
    On,
}

/// Whether the look hooks (dress, build, session, commit, repeat filter) are in place. They are placed all
/// together or not at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HookState {
    /// Switched off by the config (the default): none of the hooks is installed.
    Disabled,
    NotPlaced,
    Placed,
    /// Placed and working, but a thread would not resume after the write; it is retried until it does.
    Degraded { stuck: usize },
    /// The title's code may be partly patched: restart the title.
    Unsafe { reason: String },
    /// The batch was refused; nothing was changed. `other_tool` is true for a conflict with another tool's patch
    /// (Menyoo's appearance swap armed at the same call site).
    Refused { reason: String, other_tool: bool },
}

/// The work that has to run on the title's frame thread (changing the look while the title runs, "put on now") is
/// off until the in-title thread test has shown it safe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameWork {
    Off,
    On,
    Faulted,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CommitInfo {
    /// Pieces of the last composed look the title committed, how many body pieces were added to it and how many
    /// were left out for their category.
    pub pieces: usize,
    pub body_added: usize,
    pub left_out: usize,
    /// Commits acted on and left alone since the title started.
    pub acted: u64,
    pub left_alone: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Controls {
    /// `false` = the mod is off: Lucia as the title has her.
    pub mod_on: bool,
    /// Active outfit/look index of the chosen model.
    pub look: usize,
    /// Number of outfits/looks available for the chosen model (0 while reading).
    pub look_count: usize,
    pub wardrobe: WardrobeMode,
    /// Pieces in the saved outfit.
    pub saved_pieces: usize,
    pub commit: Option<CommitInfo>,
    pub hooks: HookState,
    pub frame_work: FrameWork,
}

pub const LOOKS: usize = 15;

/// What the studio needs from the look settings. The DLL implements it over the ported Vicky code and the
/// settings file; the prototype over memory.
pub trait ControlsApi: Send {
    fn read(&self) -> Controls;
    fn set_mod_on(&mut self, on: bool);
    /// True when only the menu's copy wears the look, so Wear is needed to put it on the player.
    fn set_look(&mut self, look: usize) -> bool;
    fn set_wardrobe(&mut self, mode: WardrobeMode);
    /// Saves the player's current look as the outfit put on at every session start. Returns the piece count.
    fn save_outfit(&mut self) -> Result<usize, String>;
    fn clear_outfit(&mut self);
    /// Puts the saved outfit on now (needs the frame work). `Err` carries a plain-language reason.
    fn put_on_now(&mut self) -> Result<(), String>;
}
