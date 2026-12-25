//! The menu's weather choices underneath the title's scripted weather: a fixed or random
//! schedule, and Hail's precipitation. Nothing in the title changes unless this mod is on.

pub(crate) mod hail;
pub(crate) mod random;

use pengvin_mod::Host;

/// Stages the title's weather hook; call during the mod's entry, before the title runs.
pub(crate) fn install(host: Host) {
    random::install(host);
}
