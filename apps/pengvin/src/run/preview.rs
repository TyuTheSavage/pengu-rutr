//! The NVIDIA preview: what stands between an NVIDIA card and the title, and how its last session ended.

use std::path::PathBuf;

use pengvin_core::mesa::Driver as MesaDriver;
use pengvin_gpu::vk::cuda::Architecture;

use super::driver::{Driver, Gpu};
use super::nouveau;
use crate::settings::{Family, Settings};
use crate::setup::mesa::{Installed, Mesa};
use crate::setup::nouveau::{Module, supported};

/// What the player does next, in the order it is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The build is a stable one, which leaves NVIDIA out.
    Nightly,
    Card,
    Kernel,
    /// NVK or its Nouveau module is not built yet.
    Setup,
    /// The Nouveau module was set up by another PengVIn, of other patches.
    Update,
    /// Both are built, and the card still runs another kernel driver or an older module.
    Switch,
    /// The card runs the module, and goes back to its driver unless the player keeps it.
    Keep,
    Ready,
}

/// `None` where the title runs on an AMD card. A driver picked in the settings is the player's to try: it skips the
/// steps that lead to NVK, not the stable build's.
pub fn stage(settings: &Settings, driver: &Driver, gpus: &[Gpu], stable: bool) -> Option<Stage> {
    if driver.family != Family::Nvidia {
        return None;
    }
    if stable {
        return Some(Stage::Nightly);
    }
    if settings.driver.picked() {
        return Some(Stage::Ready);
    }
    let card = driver.selected_gpu(settings, gpus).and_then(Gpu::device_id).and_then(Architecture::of_device);
    if !matches!(card, Some(Architecture::Turing | Architecture::Ampere | Architecture::Ada | Architecture::Blackwell)) {
        return Some(Stage::Card);
    }
    if !supported() {
        return Some(Stage::Kernel);
    }
    let module = Module::of(settings);
    let nvk = Mesa::for_driver(settings, MesaDriver::Nvk);
    // An older NVK is built again before the title starts, as RADV is.
    let built = matches!(nvk.installed(), Installed::Current | Installed::Stale);
    if !built || !module.current() {
        return Some(if built && module.outdated() { Stage::Update } else { Stage::Setup });
    }
    Some(match nouveau::current() {
        true if nouveau::pending() => Stage::Keep,
        true => Stage::Ready,
        false => Stage::Switch,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trouble {
    Card,
    Computer,
}

const CARD: &str = "card";

fn file() -> PathBuf {
    pengvin_core::paths::state_home().join("nvidia-session")
}

pub(super) fn boot() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default().trim().to_owned()
}

pub fn began() {
    if let Err(error) = std::fs::write(file(), boot()) {
        tracing::warn!(%error, "The launcher will not know if this session stops the computer");
    }
}

pub fn ended(card_lost: bool) {
    if card_lost {
        let _ = std::fs::write(file(), CARD);
    } else {
        settled();
    }
}

/// What the last session did, until the player reads it.
pub fn trouble() -> Option<Trouble> {
    let last = std::fs::read_to_string(file()).ok()?;
    match last.trim() {
        CARD => Some(Trouble::Card),
        last => (last != boot()).then_some(Trouble::Computer),
    }
}

pub fn settled() {
    let _ = std::fs::remove_file(file());
}
