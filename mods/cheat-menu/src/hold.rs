//! Holding the world still: Freeze world (`SET_TIME_SCALE` + `SET_WIND_SPEED`),
//! Empty streets (density multipliers + `CLEAR_AREA`), and Hide player (`SET_ENTITY_VISIBLE`).

use crate::natives::World;

/// Radius around the player cleared when emptying streets.
pub(crate) const CLEAR_RADIUS: f32 = 300.0;
/// Hidden player re-check cadence in ticks.
const HIDE_TICKS: u32 = 60;
/// Maximum ticks spent asking to re-show the player (the title tracks per-script hides).
const SHOW_TICKS: u32 = 600;

#[derive(Debug, Default)]
pub(crate) struct Hold {
    frozen: bool,
    frozen_applied: bool,
    empty: bool,
    cleared: bool,
    hidden: bool,
    hidden_applied: bool,
    showing: u32,
    ticks: u32,
}

impl Hold {
    pub(crate) fn frozen(&self) -> bool {
        self.frozen
    }

    pub(crate) fn empty(&self) -> bool {
        self.empty
    }

    pub(crate) fn hidden(&self) -> bool {
        self.hidden
    }

    pub(crate) fn set_frozen(&mut self, on: bool) {
        self.frozen = on;
    }

    /// Turning it on clears the area around the player again on the next tick.
    pub(crate) fn set_empty(&mut self, on: bool) {
        self.empty = on;
        self.cleared = false;
    }

    pub(crate) fn set_hidden(&mut self, on: bool) {
        self.hidden = on;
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
            self.frozen_applied = self.frozen;
        }
        if self.frozen {
            world.time_scale(0.0);
        }
        if self.hidden != self.hidden_applied {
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
                self.showing = 0;
            } else {
                world.player_visible(player, true);
                self.showing -= 1;
            }
        }
        if self.empty {
            world.no_population();
            if !self.cleared {
                let at = world.coords(world.player());
                world.clear_area(at, CLEAR_RADIUS);
                self.cleared = true;
            }
        }
    }
}
