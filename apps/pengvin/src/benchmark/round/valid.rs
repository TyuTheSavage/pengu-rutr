use super::report::things;
use super::{Cell, End, Launch};

const STILL_MS: f64 = 1000.0;
const HALF_LEAST_M: f32 = 0.4;
const HALF_MOST_M: f32 = 32.0;

#[derive(Debug, Default)]
pub(super) struct Judged {
    spoiled: Vec<String>,
    unsure: Vec<String>,
}

impl Judged {
    pub(super) fn counts(&self) -> Option<bool> {
        if self.spoiled.is_empty() { self.unsure.is_empty().then_some(true) } else { Some(false) }
    }

    pub(super) fn why(&self) -> Vec<String> {
        self.spoiled.iter().chain(&self.unsure).cloned().collect()
    }
}

pub(super) fn window(cell: &Cell) -> Judged {
    let mut judged = Judged::default();
    if let Some(halves) = cell.walked_m {
        match cell.still_ms {
            None => judged.spoiled.push("the walk was interrupted".to_owned()),
            Some(still) if still > STILL_MS => {
                let window = cell.window_ms.unwrap_or_default();
                judged.spoiled.push(format!("stood still for {:.1} of {:.1} s", still / 1e3, window / 1e3));
            }
            Some(_) if halves.into_iter().any(|metres| metres < HALF_LEAST_M) => {
                judged.spoiled.push("the player barely moved during part of the walk".to_owned());
            }
            Some(_) if halves.into_iter().any(|metres| metres > HALF_MOST_M) => {
                judged.spoiled.push("the player was moved faster than on foot".to_owned());
            }
            Some(_) if cell.moved_m < 1.0 => judged.spoiled.push("the camera did not follow the walk".to_owned()),
            Some(_) => {}
        }
    }
    if cell.tick_gap_ms.is_some_and(|gap| gap > cell.longest_ms + 500.0) {
        judged.spoiled.push("the scene stopped while frames kept arriving".to_owned());
    }
    if cell.missing > 0 {
        judged.spoiled.push(format!("{} missing", things(cell.missing as usize)));
    }
    match cell.compiled {
        Some(0) => {}
        Some(1) => judged.spoiled.push("1 shader compiled meanwhile".to_owned()),
        Some(count) => judged.spoiled.push(format!("{count} shaders compiled meanwhile")),
        None if cell.builds + cell.urgent == 0 => {}
        None => judged.unsure.push("shaders may have been compiled meanwhile".to_owned()),
    }
    if cell.compiling {
        judged.spoiled.push("shaders were still being compiled".to_owned());
    }
    if cell.dropped > 0 {
        judged.spoiled.push(format!("frames lost from the count: {}", cell.dropped));
    }
    let covered = f64::from(cell.frames) * cell.frame_ms;
    match cell.window_ms {
        Some(window) if covered + 2.0 * cell.frame_ms < window || covered < 0.9 * window => {
            judged.spoiled.push(format!("frames for only {:.1} of its {:.1} s", covered / 1e3, window / 1e3));
        }
        Some(_) => {}
        None => judged.unsure.push("nothing says how long it was measured".to_owned()),
    }
    judged
}

pub(super) fn stop(launch: &Launch, cell: &Cell) -> Judged {
    let mut judged = window(cell);
    match cell.loaded {
        Some(true) => {}
        Some(false) => judged.spoiled.push("the place never finished loading".to_owned()),
        None => judged.unsure.push("nothing says whether the place loaded".to_owned()),
    }
    match launch.complete {
        Some(true) => {}
        Some(false) if cell.missing > 0 => {}
        Some(false) => judged.spoiled.push("shaders or draws were missing elsewhere in this launch".to_owned()),
        None => judged.unsure.push("the draws could not be checked".to_owned()),
    }
    let before_the_walk = launch.on_foot && cell.walked_m.is_none();
    match launch.end {
        _ if before_the_walk => {}
        End::Lost | End::Froze => judged.spoiled.push("the card stopped in this launch".to_owned()),
        End::Broke => judged.unsure.push("the title ended early".to_owned()),
        End::Held | End::Caught | End::Stopped => {}
    }
    judged
}

pub(super) fn only_the_walk_fails(launch: &Launch) -> bool {
    let count = |on_foot: bool| {
        let mut cells = launch.cells.iter().filter(|cell| !cell.frozen && cell.walked_m.is_some() == on_foot).peekable();
        cells.peek().is_some() && cells.all(|cell| stop(launch, cell).counts() == Some(true))
    };
    launch.on_foot && count(false) && !count(true)
}
