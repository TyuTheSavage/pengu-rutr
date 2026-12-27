//! Which family of button pictures a controller's prompts show: the one its ids name, or the one the player chose.

use std::sync::atomic::{AtomicU8, Ordering};

/// The button pictures of one family of controllers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Xbox,
    PlayStation,
    Nintendo,
    /// Valve's: the Steam Controllers and the Steam Deck.
    Steam,
}

/// The player's choice: the family each controller's ids name, or one family for every controller.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Icons {
    #[default]
    Auto,
    Xbox,
    PlayStation,
    Nintendo,
    Steam,
}

static CHOSEN: AtomicU8 = AtomicU8::new(Icons::Auto as u8);

pub fn set(icons: Icons) {
    if CHOSEN.swap(icons as u8, Ordering::Relaxed) != icons as u8 {
        tracing::info!(?icons, "controller icons: the prompts' button pictures");
    }
}

fn chosen() -> Icons {
    match CHOSEN.load(Ordering::Relaxed) {
        1 => Icons::Xbox,
        2 => Icons::PlayStation,
        3 => Icons::Nintendo,
        4 => Icons::Steam,
        _ => Icons::Auto,
    }
}

/// The family a controller's prompts show, given the one its ids name.
pub fn shown(named: Family) -> Family {
    shown_with(chosen(), named)
}

fn shown_with(icons: Icons, named: Family) -> Family {
    match icons {
        Icons::Auto => named,
        Icons::Xbox => Family::Xbox,
        Icons::PlayStation => Family::PlayStation,
        Icons::Nintendo => Family::Nintendo,
        Icons::Steam => Family::Steam,
    }
}
