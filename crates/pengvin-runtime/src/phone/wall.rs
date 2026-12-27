//! The player's own picture behind the phone's home screen. The script writes the title's there
//! each time the phone comes up; PengVIn's goes over it, and the title's is kept to go back to.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use super::lock;
use super::places::View;
use super::state::Home;
use super::title::{Fault, Title};
use super::{Icon, SCREEN, backgrounds, picture};

/// The number of the first of these pictures.
const FIRST: u32 = 0x5047_0000;
/// The most made in one run: the title keeps each, two megabytes. One past them shows from the
/// next run on.
pub(super) const MOST: usize = 24;

type Choice = (String, View);

#[derive(Default)]
struct Wall {
    choice: Option<Choice>,
    /// The choice's picture, until the title has it.
    ready: Option<Arc<Icon>>,
    /// The choice has no picture that can be read.
    unread: bool,
    /// The choices made pictures, by their numbers.
    made: Vec<Choice>,
    /// The title's own key, while one of PengVIn's is in its place.
    kept: Option<u64>,
}

static WALL: LazyLock<Mutex<Wall>> = LazyLock::new(Mutex::default);
/// Whether the home may not show the choice yet.
static CHANGED: AtomicBool = AtomicBool::new(false);

fn wall() -> MutexGuard<'static, Wall> {
    lock(&WALL)
}

/// The player's choice, none for the title's own. [`prepare`] makes its picture.
pub(super) fn choose(choice: Option<Choice>) {
    let mut wall = wall();
    if wall.choice != choice {
        wall.choice = choice;
        wall.ready = None;
        wall.unread = false;
        CHANGED.store(true, Ordering::Release);
    }
}

/// Reads the choice's picture, off the script thread.
pub(super) fn prepare() {
    let choice = {
        let wall = wall();
        let made = wall.choice.as_ref().is_some_and(|c| wall.made.contains(c));
        if made || wall.unread || wall.ready.is_some() {
            return;
        }
        wall.choice.clone()
    };
    let Some(choice) = choice else { return };
    let source = backgrounds::Behind::File(choice.0.clone());
    let made = backgrounds::source(&source).map(|p| backgrounds::backdrop(&p, SCREEN, choice.1));
    let mut wall = wall();
    // The player may have chosen another meanwhile: that one is asked for too.
    if wall.choice.as_ref() == Some(&choice) {
        wall.unread = made.is_none();
        wall.ready = made.map(Arc::new);
        CHANGED.store(true, Ordering::Release);
    }
}

/// The key of the title's own background, whether it shows or not; on the script thread.
pub(super) fn title_key(t: Title, home: Home) -> Option<u64> {
    let now = t.background(home)?;
    if picture::is_ours(now) {
        wall().kept
    } else {
        Some(now)
    }
}

/// Whether the player's own is to go over what is behind the grid of `home` now.
pub(super) fn covers(t: Title, home: Home) -> bool {
    let now = t.background(home);
    wall().choice.is_some() && now.is_some_and(|now| !picture::is_ours(now))
}

/// Whether [`show`] has something to do.
pub(super) fn changed() -> bool {
    CHANGED.load(Ordering::Acquire)
}

/// Puts the choice, or the title's own again, behind the grid of `home`.
pub(super) fn show(t: Title, home: Home) -> Result<(), Fault> {
    CHANGED.store(false, Ordering::Release);
    let Some(now) = t.background(home) else {
        return Ok(());
    };
    if !picture::is_ours(now) {
        wall().kept = Some(now);
    }
    let made = key(t)?;
    let (coming, kept) = {
        let wall = wall();
        (wall.choice.is_some() && !wall.unread, wall.kept)
    };
    let key = match made {
        Some(key) => key,
        // What there is stays until the choice can be shown.
        None if coming => return Ok(()),
        None => match kept {
            Some(kept) => kept,
            None => return Ok(()),
        },
    };
    if key == now {
        return Ok(());
    }
    t.set_background(home, key)
}

/// The key of the choice's picture, made now if it is ready and not made yet.
fn key(t: Title) -> Result<Option<u64>, Fault> {
    let (choice, icon) = {
        let wall = wall();
        let Some(choice) = &wall.choice else {
            return Ok(None);
        };
        if let Some(at) = wall.made.iter().position(|c| c == choice) {
            return Ok(picture::key_of(FIRST + at as u32));
        }
        let Some(icon) = &wall.ready else {
            return Ok(None);
        };
        (choice.clone(), icon.clone())
    };
    let at = wall().made.len();
    if at >= MOST || !super::pictures(t.base) {
        tracing::warn!("phone: the new background shows from the next start of the title");
        wall().unread = true;
        return Ok(None);
    }
    let made = picture::make(t, FIRST + at as u32, &icon)?;
    let mut wall = wall();
    wall.ready = None;
    match made {
        Ok(key) => {
            wall.made.push(choice);
            Ok(Some(key))
        }
        Err(why) => {
            tracing::warn!(why, "phone: the title keeps its own background");
            wall.unread = true;
            Ok(None)
        }
    }
}
