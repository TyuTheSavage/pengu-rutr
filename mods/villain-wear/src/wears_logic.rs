//! The pure decisions of the player's look handling, ported from the Vicky mod and kept free of the title and of
//! Windows so they run in host tests (`wears-pure`): the COMMIT gate and the category-skip planner (the fix for the
//! invisible player), the "what to put on in place of this appearance" table, the repeat filter, the saved-outfit
//! window and the settings text. `wears.rs` reads the title and executes what this decides.


// ---- settings and controls support (Villain Wear's studio look controls)

/// `studio_ui = on`: the Wardrobe Studio panel and model browser are connected to the studio bridge in the overlay (the UI
/// thread shows the real world status, entry decision and model verdicts). Default OFF, and it implies NOTHING else: it
/// does not enable `studio_adapter`, `gate_feed`, `frame_work` or any write, and it has no effect unless `mode = canvas`.
pub fn parse_studio_ui(text: &str) -> bool {
    parse_flag(text, "studio_ui")
}

/// The value of `key = value` in the config text (`#` starts a comment), lowercased; the last line wins. The key
/// must match exactly: `model = x` is not `mode`.
pub fn parse_value(text: &str, key: &str) -> Option<String> {
    crate::probe_logic::config_value(text, key).map(str::to_ascii_lowercase)
}

/// `key = on` in the config text (`#` starts a comment); anything else, or no line, is off. The last line wins.
pub fn parse_flag(text: &str, key: &str) -> bool {
    crate::probe_logic::config_value(text, key).is_some_and(|v| v.eq_ignore_ascii_case("on"))
}

/// How the next log line is handled by a `LogBudget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogStep {
    /// Write the line.
    Log,
    /// The budget just ran out: write one "logging stopped" notice instead of the line.
    LimitNotice,
    /// Over budget: write nothing.
    Skip,
}

/// Caps LOG LINES only. The sampler/adapter loops call `next()` before each line and keep pumping whatever it
/// answers: a spent budget must never stop the pump or the routing of a restore (shutdown, fault).
#[derive(Clone, Debug)]
pub struct LogBudget {
    max: usize,
    used: usize,
    noted: bool,
}

impl LogBudget {
    pub fn new(max: usize) -> Self {
        Self { max, used: 0, noted: false }
    }

    pub fn next(&mut self) -> LogStep {
        if self.used < self.max {
            self.used += 1;
            LogStep::Log
        } else if !self.noted {
            self.noted = true;
            LogStep::LimitNotice
        } else {
            LogStep::Skip
        }
    }
}
