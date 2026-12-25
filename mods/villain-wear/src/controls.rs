//! The studio's look controls over the built-in Protagonist Swap (`pswap::settings`) and the quick outfit
//! (`saved_looks`). Nothing here calls into the title.

use cac_core::outfits::look_id;
use cac_ui::backend::{Controls, ControlsApi, FrameWork, HookState, WardrobeMode};

use crate::pswap::settings::Wardrobe as PsWardrobe;

pub struct DllControls;

fn mode_of(w: PsWardrobe) -> WardrobeMode {
    match w {
        PsWardrobe::Off => WardrobeMode::Off,
        PsWardrobe::Auto => WardrobeMode::Auto,
        PsWardrobe::On => WardrobeMode::On,
    }
}

fn wardrobe_of(m: WardrobeMode) -> PsWardrobe {
    match m {
        WardrobeMode::Off => PsWardrobe::Off,
        WardrobeMode::Auto => PsWardrobe::Auto,
        WardrobeMode::On => PsWardrobe::On,
    }
}

fn active_lead() -> usize {
    if let Some(s) = crate::outfits_logic::swap() {
        return s.lead;
    }
    if crate::coll_dress::PLAYER_MODEL.load(std::sync::atomic::Ordering::Relaxed) == crate::probe_logic::JASON_KEY {
        1
    } else {
        0
    }
}

fn active_lead_gender() -> cac_core::Gender {
    if let Some(g) = crate::probe_logic::edited_body() {
        return g;
    }
    if active_lead() == 1 {
        cac_core::Gender::Male
    } else {
        cac_core::Gender::Female
    }
}

fn current_look(lead: usize, count: usize) -> usize {
    let cap = count.max(1);
    if crate::outfits_logic::swap().is_some() {
        return crate::pswap::settings::look(lead).min(cap - 1);
    }
    if let Some(base) = crate::player_wear::published_base() {
        if let Some(idx) = crate::outfits_logic::worn_look_index(&base) {
            return idx.min(cap - 1);
        }
    }
    0
}

impl ControlsApi for DllControls {
    fn read(&self) -> Controls {
        let lead = active_lead();
        let look_count = crate::outfits_logic::look_count();
        Controls {
            mod_on: !crate::pswap::settings::restore(),
            look: current_look(lead, look_count),
            look_count,
            // the title wardrobe of the built-in Protagonist Swap (protagonist-swap.ini `wardrobe`), owner 12-12
            wardrobe: mode_of(crate::pswap::settings::wardrobe(lead)),
            saved_pieces: crate::saved_looks::quick_outfit_count(active_lead_gender()),
            commit: None,
            hooks: if crate::pswap::INSTALLED.load(std::sync::atomic::Ordering::Relaxed) { HookState::Placed } else { HookState::Disabled },
            frame_work: FrameWork::On,
        }
    }

    fn set_mod_on(&mut self, on: bool) {
        crate::pswap::settings::set_restore(!on);
    }

    fn set_look(&mut self, look: usize) -> bool {
        // Correlates to the chosen model's outfits.
        let count = crate::outfits_logic::look_count();
        let idx = if count > 0 { look.min(count - 1) } else { look };
        if let Some(s) = crate::outfits_logic::swap() {
            if s.key == cac_core::VICKI_KEY && !crate::addon_host::is_loaded() && matches!(idx, 13 | 14) {
                return false;
            }
            let same = crate::pswap::settings::look(s.lead) == idx;
            crate::pswap::settings::set_look(s.lead, idx);
            if same {
                crate::pswap::wears::redress(s.lead);
            }
            crate::fitting::rebase();
            return false;
        }
        if let Some(id) = look_id(idx).filter(|id| crate::outfits_logic::has_ready_outfit(*id)) {
            crate::fitting::ask(crate::fitting::Op::Keep { item: id, style: 0, combine: false });
            return true;
        }
        false
    }

    fn set_wardrobe(&mut self, mode: WardrobeMode) {
        // Protagonist Swap's setting, not the Vicky look's: not gated by character_hooks (owner 12-12 "we should
        // be able to change it")
        crate::pswap::settings::set_wardrobe(active_lead(), wardrobe_of(mode));
    }

    fn save_outfit(&mut self) -> Result<usize, String> {
        let owner = crate::player_wear::target();
        let Some(pieces) = crate::player_wear::published_pairs(owner.session).filter(|p| !p.is_empty()) else {
            return Err("character look is not ready yet".into());
        };
        let lead = active_lead_gender();
        let cw = crate::add_items::current_colourways();
        let mat = crate::mat_override::current_book();
        let look = crate::saved_looks::capture_live_appearance(lead, &pieces, &cw, &mat);
        if owner != crate::player_wear::target() {
            return Err("character look is not ready yet".into());
        }
        crate::saved_looks::save_quick_outfit(lead, &look)
    }

    fn clear_outfit(&mut self) {
        crate::saved_looks::clear_quick_outfit(active_lead_gender());
    }

    fn put_on_now(&mut self) -> Result<(), String> {
        let owner = crate::player_wear::target();
        let lead = active_lead_gender();
        let Some(look) = crate::saved_looks::load_quick_outfit(lead) else {
            return Err("no outfit is saved yet".into());
        };
        let (items, vars) = crate::saved_looks::split_look_pieces(&look);
        if items.is_empty() {
            return Err("saved outfit has no pieces".into());
        }
        crate::saved_looks::queue_apply_when_ready(owner, lead, Some(look), items, vars, "put_on_now", false);
        Ok(())
    }
}
