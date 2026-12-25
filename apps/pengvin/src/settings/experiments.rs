use pengvin_core::config::Entry;
use pengvin_gpu::settings::{DiscardPoison, DiscardZero, KeptMb};
use serde::{Deserialize, Serialize};

use super::{Family, RecordingThreads, Settings};
use crate::run::driver::{Driver, Gpu};

pengvin_core::section! {
    pub struct Experiments / ExperimentsLayer for diagnostics {
        #[help = "Groups compatible shadows on NVIDIA (On only) or discrete RDNA 2–4 cards (patched RADV), plus opaque materials on RX 7000."]
        pub shadow_batch: Switch = Switch::Auto,
        #[help = "Uses more CPU threads to prepare each frame on the retail build."]
        pub recording_threads: RecordingThreads = RecordingThreads(5),
        #[title = "Async compute"]
        #[help = "With 6 to 8 recording threads, turn this off to run compute and graphics work in sequence."]
        pub recording_async_compute: bool = true,
        #[help = "Starts lighting earlier with the retail build's five recording threads."]
        pub lighting_first: Switch = Switch::Off,
        #[title = "Linear readback"]
        #[help = "Speeds up CPU reads but can lower frame rates after graphics changes."]
        pub linear_readback: Switch = Switch::Off,
        #[help = "Backs the title's second GPU pool only where it is used, saving about 600 MiB. Auto: on with 17 GiB of video memory or less."]
        pub slot2_demand: Switch = Switch::Auto,
        #[help = "Limits the released textures kept in free VRAM to this many MiB. Empty sizes it automatically and 0 turns it off."]
        pub kept_mb: Option<KeptMb> = None,
        #[title = "VRAM for streamed data"]
        #[help = "Uses spare video memory for streamed data even when little system memory is available to the GPU."]
        pub pager_card: Switch = Switch::Auto,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Switch {
    #[default]
    Auto,
    On,
    Off,
}

pengvin_core::choices!(Switch {
    Switch::Auto => "Auto",
    Switch::On => "On",
    Switch::Off => "Off",
});

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Decision {
    pub on: Option<bool>,
    pub why: String,
}

impl Decision {
    fn on(why: impl Into<String>) -> Self {
        Self { on: Some(true), why: why.into() }
    }

    fn off(why: impl Into<String>) -> Self {
        Self { on: Some(false), why: why.into() }
    }

    fn later(why: impl Into<String>) -> Self {
        Self { on: None, why: why.into() }
    }

    pub fn is_on(&self) -> bool {
        self.on == Some(true)
    }

    pub fn shown(&self) -> &'static str {
        match self.on {
            Some(true) => "on",
            Some(false) => "off",
            None => "auto",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Decided {
    pub shadow_batch: Decision,
    pub lighting_first: Decision,
    pub linear_readback: Decision,
    pub slot2_demand: Decision,
    pub pager_card: Decision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discard_zero: Option<DiscardZero>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub recording_stock_fallback: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub recording_wide: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

pub struct Launch<'a> {
    pub settings: &'a Settings,
    pub driver: &'a Driver,
    pub gpus: &'a [Gpu],
    pub recording_defaulted: bool,
    pub retail_build: bool,
    pub recording_cores: usize,
}

impl Decided {
    pub fn at_launch(launch: &Launch<'_>) -> Self {
        Self::with(&launch.settings.experiments, Some(launch))
    }

    pub fn outside_a_run(asked: &Experiments) -> Self {
        Self::with(asked, None)
    }

    fn with(asked: &Experiments, launch: Option<&Launch<'_>>) -> Self {
        let decide = |switch: Switch, rule: fn(&Launch<'_>) -> Decision| match (switch, launch) {
            (Switch::On, _) => Decision::on("asked"),
            (Switch::Off, _) => Decision::off("asked"),
            (Switch::Auto, Some(launch)) => rule(launch),
            (Switch::Auto, None) => Decision::off("auto, outside a run"),
        };
        Self {
            shadow_batch: decide(asked.shadow_batch, shadow_batch),
            lighting_first: decide(asked.lighting_first, |_| Decision::off("opt-in only")),
            linear_readback: decide(asked.linear_readback, |_| Decision::off("opt-in only")),
            slot2_demand: decide(asked.slot2_demand, |_| Decision::later("decided as the title starts, from the card's video memory")),
            pager_card: decide(asked.pager_card, |_| Decision::on("uses spare VRAM on demand with at least 512 MiB of GTT free")),
            discard_zero: launch.and_then(effective_discard_zero),
            recording_stock_fallback: launch.is_some_and(|launch| {
                launch.recording_defaulted
                    && !launch.retail_build
                    && (asked.recording_threads.0 != 5 || !asked.recording_async_compute)
            }),
            recording_wide: launch.is_some_and(|launch| {
                launch.recording_defaulted
                    && asked.recording_threads.0 == 5
                    && asked.recording_async_compute
                    && asked.lighting_first != Switch::On
                    && launch.recording_cores >= pengvin_game::recording_threads::WIDEST
            }),
        }
    }

    pub fn each(&self) -> Vec<(String, Decision)> {
        let Ok(serde_json::Value::Object(fields)) = serde_json::to_value(self) else {
            return Vec::new();
        };
        fields
            .into_iter()
            .filter_map(|(name, decision)| Some((format!("experiments.{name}"), serde_json::from_value(decision).ok()?)))
            .collect()
    }

    pub fn of(&self, key: &str) -> Option<Decision> {
        self.each().into_iter().find(|(name, _)| name == key).map(|(_, decision)| decision)
    }

    pub fn ran(&self, mut entries: Vec<Entry>) -> Vec<Entry> {
        let each = self.each();
        for entry in &mut entries {
            if let Some((_, decision)) = each.iter().find(|(key, decision)| *key == entry.key && decision.on.is_some()) {
                entry.value = Some(decision.shown().into());
            } else if entry.key == "dev.discard_zero"
                && let Some(mode) = self.discard_zero
            {
                entry.value = Some(pengvin_core::config::name(&mode).into());
            } else if self.recording_stock_fallback {
                match entry.key.as_str() {
                    "experiments.recording_threads" => entry.value = Some(5i64.into()),
                    "experiments.recording_async_compute" => entry.value = Some(true.into()),
                    _ => {}
                }
            } else if self.recording_wide && entry.key == "experiments.recording_threads" {
                entry.value = Some((pengvin_game::recording_threads::WIDEST as i64).into());
            }
        }
        entries
    }
}

fn shadow_batch(launch: &Launch<'_>) -> Decision {
    if launch.driver.family == Family::Nvidia {
        Decision::off("NVIDIA shadow batching is opt-in until tested on more cards")
    } else if launch.settings.driver.overrides_icd() {
        Decision::off("driver.env names another Vulkan driver")
    } else if !batches_shadows(launch.gpus) {
        Decision::off("no compatible Radeon card")
    } else {
        Decision::on("a compatible Radeon card on patched RADV")
    }
}

fn batches_shadows(gpus: &[Gpu]) -> bool {
    use pengvin_gpu::vk::host::MenuFacts;
    gpus.iter().any(|gpu| {
        crate::run::driver::discrete_rdna2(gpu)
            || gpu.device_id().is_some_and(|id| MenuFacts::discrete_rdna3(gpu.vendor, id))
            || crate::run::driver::rdna4(gpu)
    })
}

fn effective_discard_zero(launch: &Launch<'_>) -> Option<DiscardZero> {
    if launch.driver.family != Family::Radv
        || launch.settings.dev.discard_zero != DiscardZero::Need
        || launch.settings.dev.discard_poison != DiscardPoison::None
    {
        return None;
    }
    launch
        .driver
        .selected_gpu(launch.settings, launch.gpus)
        .is_some_and(crate::run::driver::rdna3)
        .then_some(DiscardZero::Fill)
}

pub fn slot2_demand(decided: &Decision, local_mib: Option<u64>, integrated: bool, retail_hooks: bool) -> (bool, &str) {
    match decided.on {
        Some(on) => (on, decided.why.as_str()),
        None if !retail_hooks => (false, "auto: the build lacks slot 2 hooks"),
        None if integrated => (true, "auto: integrated GPU shares system memory"),
        None if local_mib.is_none_or(|mib| mib <= 17 * 1024) => (true, "auto: local VRAM size <= 17 GiB"),
        None => (false, "auto: local VRAM size > 17 GiB"),
    }
}

impl Experiments {
    pub fn conflict(&self) -> Option<&'static str> {
        match self.recording_threads.0 {
            5 if !self.recording_async_compute => Some("Disabling async compute requires 6 to 8 recording threads."),
            6..=8 if self.lighting_first == Switch::On => Some("Lighting first requires 5 recording threads."),
            _ => None,
        }
    }
}

pub fn plain() -> Vec<(String, toml::Value)> {
    let mut entries = Vec::new();
    pengvin_core::config::Section::entries(&Experiments::default(), "experiments", &pengvin_core::config::Origins::default(), &mut entries);
    entries
        .into_iter()
        .filter_map(|entry| {
            let value = entry.value?;
            let off = value.clone().try_into::<Switch>().is_ok_and(|switch| switch == Switch::Auto);
            Some((entry.key, if off { "off".into() } else { value }))
        })
        .collect()
}
