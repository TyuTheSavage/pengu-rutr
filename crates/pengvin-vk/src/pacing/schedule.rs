//! When each frame is to reach the screen: a target refresh for each, from the presentation engine's feedback.
//!
//! A fixed refresh shows a frame only at the start of a refresh, and a rate of a whole number n of refreshes is even
//! only if every frame lands n refreshes after the one before. A timer alone drifts against the screen's clock and the
//! title's frames come with milliseconds of jitter, so each frame gets a target refresh on the screen's own grid, kept
//! from the feedback, the lead after it is authorised; it is presented "not before" three quarters of a refresh ahead
//! of that refresh, and the engine holds it until then. The next frame is authorised from the target before, not from
//! when it came, so a frame up to most of a refresh late costs nothing. A rate between whole numbers of refreshes goes
//! to the nearest refresh after its lead: a regular pattern rather than a random one. A variable refresh shows a frame
//! when it comes, so it gets no target: the hold where it is authorised paces it. A refresh reported fixed is found
//! variable when its frames land off its grid. No target on a fixed refresh under two refreshes a frame: the frames
//! queue on the timer alone there.
//!
//! No lock and no clock: the policy ([`super::Policy`]) owns one. Times are CLOCK_MONOTONIC nanoseconds.

/// Frames whose feedback is looked at for whether a refresh reported fixed varies.
const GRID_WINDOW: usize = 64;
/// Frames on their target in a row before the lead comes down.
const ON_TIME_BEFORE_SHORTER_LEAD: u32 = 120;
/// Frames on their target since the last a refresh late before the lead may come back down to the one it was late with.
const ON_TIME_BEFORE_FAILED_FORGOTTEN: u32 = 1_200;
/// Frames off the grid in a row before the grid is taken from the feedback anew.
const OUTLIERS_BEFORE_REGRID: u32 = 8;

/// The screen as the presentation engine tells it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Display {
    /// Its refresh in nanoseconds; 0 when not known (no targets: the timer alone).
    pub(crate) refresh: u64,
    pub(crate) variable: bool,
    /// What the swapchain shows on, its size: another size starts afresh.
    pub(crate) surface: u64,
}

/// When a frame is to start going out, and what the swapchain is given: the engine shows it on the first refresh at
/// or after `not_before`. Both 0: at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Target {
    pub(crate) scanout: u64,
    pub(crate) not_before: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct Schedule {
    display: Display,
    /// A refresh's start: 0 until the first feedback.
    origin: u64,
    outliers: u32,
    lead: u64,
    on_time: u32,
    last_target: u64,
    /// The last plan's interval.
    interval: u64,
    /// The longest lead a frame went out a refresh late with, since [`ON_TIME_BEFORE_FAILED_FORGOTTEN`] were on time.
    failed_lead: u64,
    /// Frames on their target since the last a refresh late.
    since_failed: u32,
    off_grid: [bool; GRID_WINDOW],
    off_grid_count: u32,
    feedback_count: u64,
    found_variable: bool,
    aim_enabled: bool,
}

impl Default for Schedule {
    fn default() -> Self {
        Schedule {
            display: Display::default(),
            origin: 0,
            outliers: 0,
            lead: 0,
            on_time: 0,
            last_target: 0,
            interval: 0,
            failed_lead: 0,
            since_failed: 0,
            off_grid: [false; GRID_WINDOW],
            off_grid_count: 0,
            feedback_count: 0,
            found_variable: false,
            aim_enabled: true,
        }
    }
}

impl Schedule {
    /// A new swapchain's screen. One on the same surface keeps what the feedback found; a surface of another size
    /// starts afresh. The lead starts at half a refresh: a frame is presented once the one before is let go (three
    /// quarters of a refresh before its own refresh), so the engine never holds two.
    pub(crate) fn set_display(&mut self, display: Display) {
        let keep_found = self.found_variable
            && !display.variable
            && display.refresh == self.display.refresh
            && display.surface == self.display.surface;
        *self = Schedule { aim_enabled: self.aim_enabled, display, lead: display.refresh / 2, ..Schedule::default() };
        if keep_found {
            self.found_variable = true;
            self.display.variable = true;
        }
    }

    /// Without vsync, frames are paced by the timer alone, never snapped to whole refreshes.
    pub(crate) fn set_aim_enabled(&mut self, enabled: bool) {
        self.aim_enabled = enabled;
        if !enabled {
            self.last_target = 0;
        }
    }

    pub(crate) fn aim_enabled(&self) -> bool {
        self.aim_enabled
    }

    pub(super) fn clear_target(&mut self) {
        self.last_target = 0;
    }

    /// n when n refreshes are `interval` within a sixteenth of a refresh on a fixed refresh, and not shorter than it
    /// beyond rounding (a thousandth): the interval is the title's step floor, and a faster cadence runs its time fast.
    fn locked_refreshes(&self, interval: u64) -> u64 {
        let r = self.display.refresh;
        if !self.aim_enabled || r == 0 || self.display.variable {
            return 0;
        }
        let n = (interval + r / 2) / r;
        if n == 0 || n * r + interval / 1000 < interval {
            return 0;
        }
        if (n * r).abs_diff(interval) * 16 <= r { n } else { 0 }
    }

    /// The interval to pace at: n refreshes when locked ([`Schedule::locked_refreshes`]), else the one asked.
    pub(crate) fn cadence(&self, interval: u64) -> u64 {
        match self.locked_refreshes(interval) {
            0 => interval,
            n => n * self.display.refresh,
        }
    }

    /// Whether frames get a time to be shown at: on a fixed refresh at two refreshes a frame or more (less a
    /// sixteenth); under two, a queued targeted frame leaves the swapchain no free image. Never on a variable refresh,
    /// which shows a frame when it comes: a target the lead after it held every frame by the lead, which grew to its
    /// most (5 ms at 180 Hz), and cost 4 ms from a frame's beginning to its first pixel in spin at 30 fps.
    pub(crate) fn aim(&self, interval: u64) -> bool {
        let r = self.display.refresh;
        self.aim_enabled && r != 0 && !self.display.variable && interval * 16 >= 2 * r * 15
    }

    /// When the next present is to be authorised, or 0 to leave it to the timer: on a locked cadence, the lead before a
    /// point a quarter of a refresh into the slot n refreshes after the target before.
    pub(crate) fn next_deadline(&self, interval: u64) -> u64 {
        let n = self.locked_refreshes(interval);
        if n == 0 || self.origin == 0 || self.last_target == 0 {
            return 0;
        }
        let r = self.display.refresh;
        let point = self.last_target + n * r - r + r / 4;
        if point > self.lead { point - self.lead } else { 1 }
    }

    fn next_refresh_at_or_after(&self, t: u64) -> u64 {
        let r = i128::from(self.display.refresh);
        let d = i128::from(t) - i128::from(self.origin);
        let k = if d >= 0 { (d + r - 1) / r } else { -((-d) / r) };
        (i128::from(self.origin) + k * r).max(0) as u64
    }

    /// The target of a frame authorised at `at`. On a fixed refresh, the first refresh the lead after it, but at least
    /// n refreshes (a locked cadence) or one after the target before, less half a refresh for the grid's drift. Its
    /// `not_before` is three quarters of a refresh ahead of it: the engine shows it on the first refresh at or after
    /// that, its target even with the screen's refreshes up to a quarter of a refresh later than the grid or three
    /// quarters earlier.
    pub(crate) fn plan(&mut self, at: u64, interval: u64) -> Target {
        let r = self.display.refresh;
        self.interval = interval;
        if !self.aim(interval) || self.origin == 0 {
            return Target::default();
        }
        let mut slot = self.next_refresh_at_or_after(at + self.lead);
        if self.last_target != 0 {
            let step = match self.locked_refreshes(interval) {
                0 => r,
                n => n * r,
            };
            slot = slot.max(self.next_refresh_at_or_after(self.last_target + step - r / 2));
        }
        self.last_target = slot;
        Target { scanout: slot, not_before: slot - r + r / 4 }
    }

    /// A frame aimed at `scanout` (0: not aimed) started going out at `shown`. On a fixed refresh the grid follows the
    /// screen's clock: a small residue moves it a quarter of the way, eight large ones in a row take it from this
    /// frame; once a quarter of the last 64 frames landed off it by more than an eighth of a refresh, the refresh is
    /// taken as variable until the surface changes size (not back on frames that land on it: a variable screen shows
    /// those on whole refreshes too). A frame about a refresh after its target grows the lead half a refresh, to at
    /// most the interval less half a refresh (a longer one keeps more frames waiting than the swapchain has images);
    /// one later still was held up past any lead (a load, a long frame on the card) and leaves it. 120 on time in a row
    /// bring it down by half of what it is over the shortest it may come back to, at least an eighth of a refresh: half
    /// a refresh, or an eighth above a lead a frame was a refresh late with until 1,200 have been on time since.
    /// Without the 1,200, a load's late frames kept the lead at its most for the rest of a run.
    pub(crate) fn scanned_out(&mut self, scanout: u64, shown: u64) {
        let r = self.display.refresh;
        if r == 0 {
            return;
        }
        if !self.display.variable {
            if self.origin == 0 {
                self.origin = shown;
            } else {
                let r = r as i128;
                let mut residue = (i128::from(shown) - i128::from(self.origin)) % r;
                if residue >= r / 2 {
                    residue -= r;
                } else if residue < -(r / 2) {
                    residue += r;
                }
                let off = residue.abs() * 8 > r;
                let slot = &mut self.off_grid[(self.feedback_count % GRID_WINDOW as u64) as usize];
                self.off_grid_count = self.off_grid_count + u32::from(off) - u32::from(*slot);
                *slot = off;
                self.feedback_count += 1;
                if self.feedback_count >= GRID_WINDOW as u64 && !self.found_variable && self.off_grid_count as usize * 4 >= GRID_WINDOW {
                    self.found_variable = true;
                    self.display.variable = true;
                    self.last_target = 0;
                }
                if !off {
                    self.origin = (i128::from(self.origin) + residue / 4) as u64;
                    self.outliers = 0;
                } else {
                    self.outliers += 1;
                    if self.outliers >= OUTLIERS_BEFORE_REGRID {
                        self.origin = shown;
                        self.outliers = 0;
                    }
                }
            }
        }
        if scanout == 0 {
            return;
        }
        if shown > scanout + r / 2 {
            if shown <= scanout + r + r / 2 {
                self.failed_lead = self.failed_lead.max(self.lead);
                self.since_failed = 0;
                self.lead = (self.lead + r / 2).min((r / 2).max(self.interval.saturating_sub(r / 2)));
            }
            self.on_time = 0;
            return;
        }
        self.on_time += 1;
        self.since_failed = self.since_failed.saturating_add(1);
        if self.since_failed >= ON_TIME_BEFORE_FAILED_FORGOTTEN {
            self.failed_lead = 0;
        }
        if self.on_time >= ON_TIME_BEFORE_SHORTER_LEAD {
            let floor = if self.failed_lead == 0 { r / 2 } else { (r / 2).max(self.failed_lead + r / 8) };
            let step = (self.lead.saturating_sub(floor) / 2).max(r / 8);
            self.lead = self.lead.saturating_sub(step).max(floor).min(self.lead);
            self.on_time = 0;
        }
    }

    /// Rounded screen refresh rate in Hz when the display is known to have a fixed
    /// (non-VRR) refresh; `None` when VRR is active or the refresh is not known.
    pub(crate) fn fixed_refresh_hz(&self) -> Option<u32> {
        let r = self.display.refresh;
        if r == 0 || self.display.variable {
            return None;
        }
        Some((((1_000_000_000u64 + r / 2) / r) as u32).max(1))
    }
}
