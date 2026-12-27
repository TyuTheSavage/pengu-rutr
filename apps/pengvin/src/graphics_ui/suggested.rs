use pengvin_core::config::{Entry, en, shown};
use pengvin_game::graphics_settings::Preset;
use pengvin_game::resolution::{Fsr4Preset, Upscaler};
use pengvin_gpu::console::Console;
use pengvin_gpu::external::dlss;
use pengvin_gpu::vk::context::Adapter;
use toml::Value;

use crate::settings::console_preset;

const NVIDIA: u32 = 0x10de;
const SERIES_X_MIB: u64 = 14 * 1024;
const UNNAMED_SERIES_X_MIB: u64 = 24 * 1024;
const PAST_1440P: u64 = 6_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Suggested {
    pub console: Console,
    pub upscaler: Upscaler,
    pub quality: Fsr4Preset,
    pub model: dlss::Preset,
}

fn class(name: &str) -> Option<(u32, u32)> {
    let (_, name) = name.split_once("RTX ")?;
    let number: u32 = name.get(..4)?.parse().ok()?;
    let tier = number % 100;
    let laptop = if name.contains("Laptop") { 10 } else { 0 };
    (tier >= 50).then_some((number / 1000, tier - laptop))
}

impl Suggested {
    pub fn of(card: &Adapter, output: (u32, u32), dlss: bool, chosen: Option<Console>) -> Option<Self> {
        if card.vendor != NVIDIA || card.integrated || card.local_vram_mib == 0 {
            return None;
        }
        let class = class(&card.name);
        let large = u64::from(output.0) * u64::from(output.1) > PAST_1440P;
        let series_x = class.map_or(card.local_vram_mib >= UNNAMED_SERIES_X_MIB, |(_, tier)| {
            card.local_vram_mib >= SERIES_X_MIB && tier >= if large { 80 } else { 70 }
        });
        let console = if series_x { Console::SeriesX } else { Console::SeriesS };
        let halved = dlss && large && chosen.unwrap_or(console) == Console::SeriesS;
        Some(Self {
            console,
            upscaler: if dlss { Upscaler::Dlss } else { Upscaler::Title },
            quality: if halved { Fsr4Preset::Performance } else { Fsr4Preset::Quality },
            model: if halved && class.is_some_and(|(generation, _)| generation >= 4) { dlss::Preset::M } else { dlss::Preset::K },
        })
    }

    pub fn value(&self, key: &str) -> Option<Value> {
        match key {
            "title.console" => shown(&self.console),
            "graphics.preset" => shown(&console_preset(self.console)),
            "display.upscaler" => shown(&self.upscaler),
            "display.upscaler_quality" => shown(&self.quality),
            "display.dlss_preset" if self.upscaler == Upscaler::Dlss => shown(&self.model),
            _ => None,
        }
    }

    pub fn note(&self, card: &str, entry: &Entry, say: super::Say) -> Option<String> {
        let value = self.value(&entry.key)?;
        let current = entry.value.as_ref()?;
        let same = *current == value
            || entry.key == "graphics.preset" && self.console == Console::SeriesX && Some(current) == shown(&Preset::Ps5).as_ref();
        (!same).then(|| say(en("Suggested for {card}: {value}."), &[("card", card), ("value", &say(&super::label(entry, &value), &[]))]))
    }
}
