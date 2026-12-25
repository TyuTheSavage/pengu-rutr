//! Steam Input for a native Wayland window.
//!
//! Steam picks the controller configuration (the game's or Desktop's) from the process that owns
//! the focused X11 window, so a title on Wayland, which has no X11 window, gets Desktop's. While
//! the title's Wayland surface has the keyboard, this holds the X11 input focus on an invisible
//! input-only window of the title's process on Xwayland ([`crate::x11::Display::create_focus_target`]).
//! Compositors move the X11 focus back to their own helper window, so it is taken again every
//! 50 ms, but never from a window another X11 client shows (the Steam client's, for one).
//! GE-Proton does the same for Wine-Wayland (`lsteamclient/overlay_bridge/src/focus_proxy.c`).
//! KWin and Mutter leave the focus where it is put; wlroots compositors such as Labwc take it
//! back at once, and there this changes nothing.

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use crate::x11;

const RETAKE: Duration = Duration::from_millis(50);

/// Steam sets `SteamGameId` on everything it launches, non-Steam shortcuts included, and the
/// focus means nothing without an X server to hold it on.
fn wanted(display: Option<&OsStr>, game_id: Option<&OsStr>) -> bool {
    let set = |v: Option<&OsStr>| v.is_some_and(|v| !v.is_empty());
    set(display) && set(game_id)
}

static SENDER: OnceLock<Option<Sender<bool>>> = OnceLock::new();

/// Starts the focus thread when Steam launched the title; called before the Wayland window
/// exists, outside its locks, as the spawn waits for the new thread.
pub(crate) fn start() {
    SENDER.get_or_init(|| {
        if !wanted(
            std::env::var_os("DISPLAY").as_deref(),
            std::env::var_os("SteamGameId").as_deref(),
        ) {
            return None;
        }
        let (tx, rx) = mpsc::channel();
        pengvin_linux::thread::spawn(
            pengvin_linux::thread::Class::Io,
            "steam focus",
            0,
            move || run(rx),
        )
        .inspect_err(|e| tracing::warn!(error = %e, "no Steam Input focus thread"))
        .ok()?;
        Some(tx)
    });
}

/// The title's Wayland surface gained (`true`) or lost the keyboard. Never blocks: a send on an
/// unbounded channel, or nothing before [`start`].
pub(crate) fn keyboard_focus(focused: bool) {
    if let Some(Some(tx)) = SENDER.get() {
        let _ = tx.send(focused);
    }
}

/// Ticks in a row the compositor took the focus straight back before this stops retaking it
/// until the surface gains the keyboard again (wlroots compositors such as Labwc).
const GIVE_UP_AFTER: u32 = 10;

fn run(rx: Receiver<bool>) {
    let display = match x11::Display::connect() {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!(error = %e, "Steam Input stays on Desktop's configuration: no X server");
            return;
        }
    };
    let target = match display.create_focus_target() {
        Ok(w) => w,
        Err(e) => {
            tracing::warn!(error = %e, "Steam Input stays on Desktop's configuration");
            return;
        }
    };
    tracing::info!(
        window = target,
        "Steam Input follows the Wayland window through an X11 focus window"
    );
    let mut focused = false;
    // Whether the last tick gave the target the focus, and how many ticks in a row lost it again.
    let mut took = false;
    let mut lost = 0;
    loop {
        let next = if focused && lost < GIVE_UP_AFTER {
            rx.recv_timeout(RETAKE)
        } else {
            rx.recv()
                .map_err(|mpsc::RecvError| RecvTimeoutError::Disconnected)
        };
        match next {
            Ok(mut now) => {
                // Only the latest state counts: one queued while the window was being made
                // must not grab the focus after the surface lost the keyboard.
                while let Ok(later) = rx.try_recv() {
                    now = later;
                }
                if now != focused {
                    focused = now;
                    (took, lost) = (false, 0);
                    if !focused && display.focus() == Some(target) {
                        display.release_focus();
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        if !focused {
            continue;
        }
        let Some(current) = display.focus() else {
            if display.has_error() {
                tracing::warn!("Steam Input focus window: lost the X server");
                return;
            }
            continue;
        };
        if current == target {
            (took, lost) = (false, 0);
        } else if !display.focus_is_on_app(current) {
            if took {
                lost += 1;
                if lost == GIVE_UP_AFTER {
                    tracing::info!(
                        "Steam Input focus window: the compositor keeps taking the X11 focus back; \
                         Steam Input stays on Desktop's configuration until the window is focused again"
                    );
                    continue;
                }
            }
            took = display.set_focus(target);
        }
    }
}
