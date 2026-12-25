use cac_core::colourway::{ColourwayBook, Lead};
use cac_core::fur_palette::PaletteTable;
use cac_core::mat_override::MatOverrideBook;

use crate::addon_panel::AddonPanel;
use crate::anims_panel::AnimsPanel;
use crate::app::Key;
use crate::body_panel::{BodyPanel, Part};
use crate::canvas::Rect;
use crate::fur_colour_panel::{FurColourPanel, PickerView};
use crate::gfx::Gfx;
use crate::hair_colour_panel::HairColourPanel;
use crate::settings_panel::SettingsPanel;
use crate::tint_panel::TintPanel;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Page {
    Body,
    Skin,
    Face,
    Eyes,
    Settings,
    Anims,
    HairColour,
    GarmentDye,
    Grillz,
    Addon(usize),
    Fur(u32),
}

pub(crate) struct Env<'a> {
    pub page: Page,
    pub palettes: &'a PaletteTable,
    pub fur: Option<PickerView<'a>>,
}

impl<'a> Env<'a> {
    pub fn new(page: Page, palettes: &'a PaletteTable, colourways: &ColourwayBook, mat: &MatOverrideBook, lead: Option<Lead>, mask_only: bool) -> Env<'a> {
        let fur = match page {
            Page::Fur(item) => crate::fur_colour_panel::picker_view(palettes, colourways, mat, lead, item, mask_only),
            _ => None,
        };
        Env { page, palettes, fur }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Pointer {
    pub mouse: Option<(f32, f32)>,
    pub down: bool,
    pub click: bool,
    pub wheel: f32,
}

pub(crate) trait Panel {
    fn live(&self) -> bool {
        true
    }
    fn header(&self) -> (&'static str, &'static str) {
        ("", "")
    }
    fn takes(&self, k: Key) -> bool {
        matches!(k, Key::Up | Key::Down | Key::Left | Key::Right | Key::Accept)
    }
    fn marks_pad(&self, _k: Key) -> bool {
        true
    }
    fn at_top(&self) -> bool {
        false
    }
    fn wheel_focused(&self) -> bool {
        false
    }
    fn card(&self) -> Option<usize> {
        None
    }
    fn key(&mut self, view: Rect, env: &Env, k: Key) -> bool;
    fn pointer(&mut self, view: Rect, env: &Env, p: Pointer) -> (bool, bool);
    fn stick(&mut self, _env: &Env, _left: (f32, f32), _right: (f32, f32), _dt_s: f32) -> bool {
        false
    }
    fn draw(&self, g: &mut Gfx, view: Rect, env: &Env, pad: bool);
    fn leave(&mut self) {}
}

pub(crate) struct Pages {
    pub body: BodyPanel,
    pub skin: BodyPanel,
    pub face: BodyPanel,
    pub eyes: BodyPanel,
    pub settings: SettingsPanel,
    pub anims: AnimsPanel,
    pub hair: HairColourPanel,
    pub dye: TintPanel,
    pub grillz: TintPanel,
    pub addon: AddonPanel,
    pub fur: FurColourPanel,
}

impl Pages {
    pub fn new() -> Pages {
        Pages {
            body: BodyPanel::new(Part::Body),
            skin: BodyPanel::new(Part::Skin),
            face: BodyPanel::new(Part::Face),
            eyes: BodyPanel::new(Part::Eyes),
            settings: SettingsPanel::new(),
            anims: AnimsPanel::new(),
            hair: HairColourPanel::new(),
            dye: TintPanel::dye(),
            grillz: TintPanel::grillz(),
            addon: AddonPanel::new(),
            fur: FurColourPanel::new(),
        }
    }

    pub fn get(&self, p: Page) -> &dyn Panel {
        match p {
            Page::Body => &self.body,
            Page::Skin => &self.skin,
            Page::Face => &self.face,
            Page::Eyes => &self.eyes,
            Page::Settings => &self.settings,
            Page::Anims => &self.anims,
            Page::HairColour => &self.hair,
            Page::GarmentDye => &self.dye,
            Page::Grillz => &self.grillz,
            Page::Addon(_) => &self.addon,
            Page::Fur(_) => &self.fur,
        }
    }

    pub fn get_mut(&mut self, p: Page) -> &mut dyn Panel {
        match p {
            Page::Body => &mut self.body,
            Page::Skin => &mut self.skin,
            Page::Face => &mut self.face,
            Page::Eyes => &mut self.eyes,
            Page::Settings => &mut self.settings,
            Page::Anims => &mut self.anims,
            Page::HairColour => &mut self.hair,
            Page::GarmentDye => &mut self.dye,
            Page::Grillz => &mut self.grillz,
            Page::Addon(_) => &mut self.addon,
            Page::Fur(_) => &mut self.fur,
        }
    }

    pub fn leave(&mut self) {
        for p in [
            Page::Fur(0),
            Page::Body,
            Page::Skin,
            Page::Face,
            Page::Eyes,
            Page::HairColour,
            Page::Addon(0),
            Page::Settings,
            Page::Anims,
            Page::GarmentDye,
            Page::Grillz,
        ] {
            self.get_mut(p).leave();
        }
    }
}
