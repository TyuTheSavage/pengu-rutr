use cac_core::StudioSample;

use crate::app::{App, Tone};
use crate::model_browser::{BrowserAction, PendingOp};
use crate::studio_panel::PanelAction;

/// What a model Apply or Switch back is answered with while no live game operation exists.
pub const LIVE_OPS_DISABLED: &str = "Not available: live game operations are disabled";
/// Log lines this glue returns over a whole run; after that it keeps answering the UI and logs nothing more.
pub const LOG_MAX: usize = 40;

/// What one tick did, for the caller's log and for tests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostReport {
    /// Lines for the DLL's log (bounded by `LOG_MAX` over the whole run).
    pub log: Vec<String>,
    /// Model Apply and Switch back requests answered with `LIVE_OPS_DISABLED` this tick.
    pub refused_model_ops: usize,
    pub ignored_panel_actions: usize,
}

#[derive(Debug, Default)]
pub struct StudioHost {
    logged: usize,
}

impl StudioHost {
    pub fn new() -> StudioHost {
        StudioHost::default()
    }

    fn log(&mut self, r: &mut HostReport, line: String) {
        if self.logged < LOG_MAX {
            self.logged += 1;
            r.log.push(line);
            if self.logged == LOG_MAX {
                r.log.push("studio_ui: log limit reached, no more studio_ui lines (the interface keeps answering)".to_string());
            }
        }
    }

    pub fn tick(&mut self, app: &mut App, sample: Option<&StudioSample>) -> HostReport {
        let mut rep = HostReport::default();
        app.set_studio_entry_enabled(true);
        let actions = app.take_panel_actions();
        if sample.is_none() && !actions.is_empty() {
            rep.ignored_panel_actions = actions.len();
            app.show_notice("Not available: no world is connected (studio_adapter is off)", Tone::Warn);
        } else {
            rep.ignored_panel_actions = actions.iter().filter(|a| matches!(a, PanelAction::Enter)).count();
            if rep.ignored_panel_actions != 0 {
                app.show_notice("Entering the studio is not available: live game operations are disabled", Tone::Warn);
            }
        }
        app.sync_studio(sample);
        // model operations: nothing reaches the title
        for a in app.take_browser_actions() {
            match a {
                BrowserAction::Apply { key, mechanism, protagonist } => {
                    rep.refused_model_ops += 1;
                    self.log(&mut rep, format!("studio_ui: model Apply {key:#x} ({mechanism:?}, {protagonist:?}) NOT performed: {LIVE_OPS_DISABLED}"));
                    app.show_notice(LIVE_OPS_DISABLED, Tone::Warn);
                    // answered (refused): the Apply button is usable again
                    app.set_action_result(PendingOp::Apply);
                }
                BrowserAction::SwitchBack => {
                    rep.refused_model_ops += 1;
                    self.log(&mut rep, format!("studio_ui: model Switch back NOT performed: {LIVE_OPS_DISABLED}"));
                    app.show_notice(LIVE_OPS_DISABLED, Tone::Warn);
                    app.set_action_result(PendingOp::SwitchBack);
                }
                BrowserAction::Select(_) | BrowserAction::SetMechanism(_) | BrowserAction::Close => {}
            }
        }
        rep
    }
}
