// SPDX-License-Identifier: GPL-3.0-or-later
use crate::backend::{INTERIOR, POWERED, SELECTED, State};

#[derive(Default)]
pub struct Vehicle {
    selected: bool,
}

impl Vehicle {
    pub fn apply(&mut self, state: &mut State, seated: bool, ours: bool, powered: bool) {
        state.flags &= !(INTERIOR | POWERED);
        if seated {
            self.selected = ours;
            state.flags |= INTERIOR;
            if ours && powered {
                state.flags |= POWERED;
            }
        }
        // Keep the stopped receiver's identity while on foot so the desktop
        // worker can acknowledge its pause even if it misses the exit tick.
        // Personal receivers are applied afterwards and can explicitly power on.
        if self.selected {
            state.flags |= SELECTED;
        }
    }
}
