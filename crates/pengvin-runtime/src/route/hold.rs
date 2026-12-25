//! Holding the world still for comparisons: the simulation stopped (pedestrians, traffic, physics, the clock and
//! the wind in the trees) while the frame keeps being drawn, the streets kept empty so a scene matches across
//! relaunches, and the player hidden, whose idle pose differs run to run.
//! The scene's `freeze`, `empty` and `player` steps and the mod menu's rows all go through here, once per
//! script tick.
//!
//! The stop is the time scale at 0, asked again every tick since the title's own scripts set it too. The
//! engine's pause (SET_GAME_PAUSED) is not used: it stops the script tick this runs on, so nothing could end it
//! (a title run, 14 Dec 2026). The foliage sways by its own clock, not the time scale, so the wind is set to 0
//! for the freeze and handed back to the title (a negative speed) after.

use super::World;

/// How far from the player the title's own pedestrians and traffic go when the streets are emptied.
pub(crate) const CLEAR_RADIUS: f32 = 300.0;
/// A hidden player is looked at this often and hidden again if the title showed it.
const HIDE_TICKS: u32 = 60;
/// How long the player is asked to show again, once a tick, before the hold gives up. The title keeps one
/// hiding per script that asked and the tick runs on whichever script calls first in a frame, so a show
/// clears only the hiding of the script it runs on: it is asked until the player is seen (a title run, 14 Dec
/// 2026: one show after hides from several ticks left the player hidden).
const SHOW_TICKS: u32 = 600;

#[derive(Debug, Default)]
pub(crate) struct Hold {
    frozen: bool,
    frozen_applied: bool,
    empty: bool,
    cleared: bool,
    hidden: bool,
    hidden_applied: bool,
    /// Ticks left to ask the player to show again.
    showing: u32,
    ticks: u32,
}

impl Hold {
    pub(crate) fn set_frozen(&mut self, on: bool) {
        self.frozen = on;
    }

    pub(crate) fn frozen(&self) -> bool {
        self.frozen
    }

    /// Turning it on clears the area around the player again on the next tick.
    pub(crate) fn set_empty(&mut self, on: bool) {
        self.empty = on;
        self.cleared = false;
    }

    /// Suppress new traffic and pedestrians without removing any already in flight.
    pub(crate) fn set_population(&mut self, on: bool) {
        self.empty = !on;
        self.cleared = true;
    }

    pub(crate) fn set_hidden(&mut self, on: bool) {
        self.hidden = on;
    }

    /// Lets the world run again, as it was before the hold.
    pub(crate) fn release(&mut self, world: &dyn World) {
        self.frozen = false;
        self.empty = false;
        self.hidden = false;
        self.tick(world);
    }

    /// One script tick with the player's ped up.
    pub(crate) fn tick(&mut self, world: &dyn World) {
        self.ticks = self.ticks.wrapping_add(1);
        if self.frozen != self.frozen_applied {
            if self.frozen {
                world.wind_speed(0.0);
            } else {
                world.time_scale(1.0);
                world.wind_speed(-1.0);
            }
            tracing::info!(frozen = self.frozen, "world hold: freeze changed");
            self.frozen_applied = self.frozen;
        }
        if self.frozen {
            world.time_scale(0.0);
        }
        if self.hidden != self.hidden_applied {
            tracing::info!(hidden = self.hidden, "world hold: player hidden changed");
            self.hidden_applied = self.hidden;
            self.showing = if self.hidden { 0 } else { SHOW_TICKS };
            if self.hidden {
                world.player_visible(world.player(), false);
            }
        } else if self.hidden && self.ticks.is_multiple_of(HIDE_TICKS) {
            let player = world.player();
            if world.player_shown(player) {
                world.player_visible(player, false);
            }
        }
        if self.showing > 0 {
            let player = world.player();
            if world.player_shown(player) {
                tracing::info!(asks = SHOW_TICKS - self.showing, "world hold: player shown again");
                self.showing = 0;
            } else {
                world.player_visible(player, true);
                self.showing -= 1;
                if self.showing == 0 {
                    tracing::warn!("world hold: the player still hidden after {SHOW_TICKS} asks to show");
                }
            }
        }
        if self.empty {
            world.no_population();
            if !self.cleared {
                let at = world.coords(world.player());
                world.clear_streets(at, CLEAR_RADIUS);
                tracing::info!("world hold: streets emptied within {CLEAR_RADIUS} m of {at:?}");
                self.cleared = true;
            }
        }
    }
}
