//! Back from settings. Only the title's primary and secondary alert actions are known.
//! Ask whether to save first, then when to restart. Back can never request a restart.

use super::{ALERT_ACT_PRIMARY, ALERT_ACT_SECONDARY, H_EXIT_CANCEL, push_alert};
use crate::pengvin_menu::{config, graphics, log, page};
use crate::run::restart;
use pengvin_probe::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use page::{
    H_RESTART_CONTINUE as CONTINUE, H_RESTART_LATER as LATER, H_RESTART_NOW as NOW, H_RESTART_SAVE as SAVE,
    H_RESTART_TITLE as TITLE, H_RESTART_WARNING as WARNING,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Save,
    When,
    NextLaunch,
    RestartNow,
    Cancel,
}

impl Step {
    fn answer(self, action: u32, can_restart: bool) -> Self {
        match (self, action) {
            (Self::Save, ALERT_ACT_PRIMARY) if can_restart => Self::When,
            (Self::Save, ALERT_ACT_PRIMARY) | (Self::When, ALERT_ACT_SECONDARY) => Self::NextLaunch,
            (Self::When, ALERT_ACT_PRIMARY) if can_restart => Self::RestartNow,
            _ => Self::Cancel,
        }
    }
}

#[derive(Default)]
enum State {
    #[default]
    Idle,
    Asking {
        handle: u64,
        question: Step,
        output_confirmed: bool,
    },
    Leaving {
        now: bool,
    },
}

static STATE: Mutex<State> = Mutex::new(State::Idle);
static ENABLED: AtomicBool = AtomicBool::new(false);

pub(super) fn enable(ready: bool) {
    ENABLED.store(ready, Ordering::Release);
}

pub(in crate::pengvin_menu) fn pending() -> bool {
    !matches!(
        *STATE.lock().unwrap_or_else(|e| e.into_inner()),
        State::Idle
    )
}

pub(in crate::pengvin_menu) fn needed() -> bool {
    ENABLED.load(Ordering::Acquire) && (config::draft::needs_restart() || graphics::needs_restart())
}

pub(in crate::pengvin_menu) fn leave(output_confirmed: bool) {
    if !page::is_active() {
        return;
    }
    let step = if output_confirmed
        && !config::pinned(crate::pengvin_menu::shared::OUTPUT)
        && !config::picked_output_changes_live()
    {
        // The output alert already asked whether to save for the next launch.
        if ENABLED.load(Ordering::Acquire) && restart::can_restart() {
            Step::When
        } else {
            Step::NextLaunch
        }
    } else if needed() {
        Step::Save
    } else {
        Step::NextLaunch
    };
    advance(step, output_confirmed);
}

fn advance(step: Step, output_confirmed: bool) {
    if !page::is_active() || step == Step::Cancel {
        return;
    }
    let handle = match step {
        Step::Save => push_alert(
            TITLE,
            SAVE,
            if restart::can_restart() {
                CONTINUE
            } else {
                LATER
            },
            H_EXIT_CANCEL,
        ),
        Step::When => push_alert(TITLE, WARNING, NOW, LATER),
        _ => 0,
    };
    if handle != 0 {
        log(&format!(
            "menu: restart alert {step:?} opened (handle={handle:#x})"
        ));
        *STATE.lock().unwrap_or_else(|e| e.into_inner()) = State::Asking {
            handle,
            question: step,
            output_confirmed,
        };
        return;
    }
    if matches!(step, Step::Save | Step::When) {
        // A missing alert manager must not trap Back or turn an ordinary save into a restart.
        log("menu: restart alert unavailable, deferring changes to the next launch");
    }
    if ENABLED.load(Ordering::Acquire) {
        *STATE.lock().unwrap_or_else(|e| e.into_inner()) = State::Leaving {
            now: step == Step::RestartNow,
        };
    }
    if output_confirmed {
        config::finish_output(true);
    }
    pengvin_hle::release_settings_back();
}

impl State {
    fn take_now(&mut self) -> bool {
        matches!(std::mem::take(self), Self::Leaving { now: true })
    }

    fn take_answer(&mut self, handle: u64) -> Option<(Step, bool)> {
        match *self {
            Self::Asking {
                handle: expected,
                question,
                output_confirmed,
            } if handle == expected => {
                *self = Self::Idle;
                Some((question, output_confirmed))
            }
            _ => None,
        }
    }
}

pub(super) fn on_action(handle: u64, action: u32) {
    let answered = STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_answer(handle);
    if let Some((question, output_confirmed)) = answered {
        let step = question.answer(action, restart::can_restart());
        log(&format!(
            "menu: restart alert {question:?} answered with {step:?}"
        ));
        advance(step, output_confirmed);
    }
}

/// Consume the choice on the matching page's exit, even if the draft fails to save.
pub(in crate::pengvin_menu) fn take_now() -> bool {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).take_now()
}

pub(in crate::pengvin_menu) fn after_save(
    now: bool,
    saved: bool,
    request: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    if !now {
        return Ok(());
    }
    if !saved {
        return Err("settings could not be saved".into());
    }
    request()
}
