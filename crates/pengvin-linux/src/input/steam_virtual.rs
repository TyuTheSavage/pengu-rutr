//! Steam Input's virtual pads, and the controller each one stands for.
//!
//! Steam gives a title one virtual Xbox 360 pad per controller it maps (Valve's ids, 28de:11ff), named
//! "Microsoft X-Box 360 pad N", N being the pad's slot. The file `SteamVirtualGamepadInfo` names in the
//! title's environment says, slot by slot, which controller is behind each one, as SDL reads it:
//!
//! ```text
//! [slot 0]
//! name=Steam Controller
//! VID=0x28de
//! PID=0x1302
//! handle=0x0000000000000001
//! type=steam
//! ```

use super::icons::Family;

/// Steam Input's virtual pad: Valve's vendor id and its virtual gamepad's product id.
pub const VENDOR: u16 = 0x28de;
pub const PRODUCT: u16 = 0x11ff;

const NAME: &str = "Microsoft X-Box 360 pad ";
const ENV: &str = "SteamVirtualGamepadInfo";

/// Whether `(vendor, product)` is Steam Input's virtual Xbox 360 pad.
pub fn is_virtual(vendor: u16, product: u16) -> bool {
    vendor == VENDOR && product == PRODUCT
}

/// Reads the file `SteamVirtualGamepadInfo` names, when the environment sets it and it can be read.
pub fn read() -> Option<String> {
    let path = std::env::var_os(ENV)?;
    std::fs::read_to_string(path).ok()
}

/// The prompts' family for the controller behind a virtual pad named `name`, when Steam's file says which.
pub fn family(name: &str) -> Option<Family> {
    let slot = slot(name)?;
    let text = read()?;
    family_in(&text, slot)
}

/// The prompts' family for a seated virtual pad named `name` from an already-read `SteamVirtualGamepadInfo`
/// file, returning `None` if the file has no slot sections yet (e.g. mid-write) or `name` has no slot.
pub fn refresh(text: &str, name: &str) -> Option<Family> {
    let slot = slot(name)?;
    if !text.contains("[slot ") {
        return None;
    }
    Some(family_in(text, slot).unwrap_or(Family::Xbox))
}

/// The slot in a virtual pad's name.
fn slot(name: &str) -> Option<u32> {
    name.strip_prefix(NAME)?.trim().parse().ok()
}

/// The family of the controller in `slot` of Steam's file, when its type names one.
fn family_in(text: &str, slot: u32) -> Option<Family> {
    let mut current = None;
    for line in text.lines().map(str::trim) {
        if let Some(header) = line
            .strip_prefix("[slot ")
            .and_then(|rest| rest.strip_suffix(']'))
        {
            current = header.trim().parse::<u32>().ok();
        } else if current == Some(slot)
            && let Some(kind) = line.strip_prefix("type=")
        {
            return family_of_type(kind.trim());
        }
    }
    None
}

/// Steam's controller types (SDL's names for them) by the family whose buttons they have.
fn family_of_type(kind: &str) -> Option<Family> {
    match kind {
        "steam" => Some(Family::Steam),
        "ps3" | "ps4" | "ps5" => Some(Family::PlayStation),
        "switchpro" | "joyconleft" | "joyconright" | "joyconpair" => Some(Family::Nintendo),
        "xbox360" | "xboxone" => Some(Family::Xbox),
        _ => None,
    }
}
