use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::older::{self, Older};
use super::report;

const FROM_THEN_ON: [&str; 17] = [
    "internal compute stage object creation failed",
    "draws are skipped",
    "dispatches are skipped",
    "a draw of the console's rect list is skipped",
    "a draw could not stage its vertex buffer table and is skipped",
    "whose records could not be read is not run",
    "is not supported: not run",
    "without a complete argument record is not run",
    "without a readable count is not run",
    "their commands are not recorded",
    "the bundle's commands are not run",
    "pipeline bound is skipped",
    "a mesh dispatch exceeds the group limit",
    "could not prepare indirect mesh stream records",
    "could not allocate the mesh stream",
    "PipelineState failed",
    "PipelineState (0x218) failed",
];

const ONLY_THEN: [(&str, &str); 5] = [
    ("did not fit the mesh stream", "mesh groups did not fit the mesh stream and were not drawn"),
    (" records refused, ", "indirect draws were refused or cut short"),
    ("the driver refused the recording", "the driver refused a whole command list"),
    ("the driver refused a list recorded on tape", "the driver refused a whole command list"),
    ("vkQueueSubmit2 failed in ExecuteCommandLists", "the driver refused a whole submission"),
];

const TRIED_AGAIN: [&str; 2] = [": driver refused ", "making its triangles in a compute pass instead"];
const OTHER_WAY: &str = "using the Vulkan compute shader";
const MERGED: &str = "a compute program bound as a variant of its merged object";
const LINES_LOST: &str = "async log queue full; dropped ";
const GO: &str = "script scene: go ";
const NOT_THERE: [&str; 3] = ["NOT loaded after ", "HELD in the air ", "FELL THROUGH: "];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Gap {
    pub programs: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub stage: Option<String>,
    pub why: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub said: Option<String>,
    pub from_s: f64,
    pub times: u32,
    pub only_then: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub stop: Option<u8>,
    #[serde(default)]
    pub on_foot: bool,
    #[serde(skip)]
    moments: Vec<f64>,
}

#[derive(Default)]
pub(super) struct Picture {
    pub known: bool,
    pub gaps: Vec<Gap>,
    pub replaced: Vec<Older>,
    places: Vec<Arrival>,
}

struct Arrival {
    place: String,
    at: f64,
    loaded: Option<bool>,
}

struct Tried {
    name: String,
    refused: Older,
    waiting: Vec<f64>,
    again: bool,
    lost: Option<f64>,
    times: u32,
}

impl Picture {
    pub(super) fn read(text: &str, zero: f64, title: f64) -> Self {
        let mut picture = Self::default();
        let (mut at, mut heard) = (f64::NEG_INFINITY, false);
        let mut tried: Vec<Tried> = Vec::new();
        let mut merged = BTreeSet::new();
        for line in text.lines() {
            at = moment(line).map_or(at, |moment| moment - zero);
            if at < title {
                continue;
            }
            heard = true;
            if let Some((place, said)) = line.split_once(GO).and_then(|(_, rest)| rest.split_once(": ")) {
                picture.arrive(place, said, at);
            } else if let Some(&(_, why)) = ONLY_THEN.iter().find(|(said, _)| line.contains(said)) {
                picture.gap(Vec::new(), why.to_owned(), Some(message(line)), at, true);
            } else if FROM_THEN_ON.iter().any(|said| line.contains(said)) {
                let programs = older::named(line).map(older::programs).unwrap_or_default();
                picture.gap(programs, message(line), None, at, false);
            } else if TRIED_AGAIN.iter().any(|said| line.contains(said)) {
                again(&mut tried, line);
            } else if line.contains(OTHER_WAY) {
                picture.replaced(Older { programs: Vec::new(), stage: None, why: message(line) });
            } else if line.contains(MERGED) {
                merged.extend(older::named(line).map(older::programs).unwrap_or_default());
            } else if let Some((refused, name)) = older::read(line).zip(older::named(line)) {
                if matches!(refused.programs[..], [program] if merged.contains(&program)) {
                    picture.replaced(refused);
                    continue;
                }
                let known = tried.iter().position(|one| one.name == name).unwrap_or_else(|| {
                    tried.push(Tried { name: name.to_owned(), refused, waiting: Vec::new(), again: false, lost: None, times: 0 });
                    tried.len() - 1
                });
                tried[known].waiting.push(at);
                tried[known].times += 1;
            }
        }
        for mut one in tried {
            one.lost = one.lost.or(one.waiting.first().copied());
            match one.lost {
                Some(from_s) => {
                    let Older { programs, stage, why } = one.refused;
                    picture.gaps.push(Gap { programs, stage, why, from_s, times: one.times, ..Gap::default() });
                }
                None => picture.replaced(one.refused),
            }
        }
        picture.gaps.sort_by(|a, b| a.from_s.total_cmp(&b.from_s));
        picture.known = heard && !text.contains(LINES_LOST);
        picture
    }

    fn gap(&mut self, programs: Vec<u32>, why: String, said: Option<String>, at: f64, only_then: bool) {
        let same = |gap: &&mut Gap| gap.programs == programs && gap.why == why;
        if let Some(gap) = self.gaps.iter_mut().find(same) {
            gap.times += 1;
            gap.moments.extend(only_then.then_some(at));
            return;
        }
        let moments = only_then.then_some(at).into_iter().collect();
        self.gaps.push(Gap { programs, why, said, from_s: at, times: 1, only_then, moments, ..Gap::default() });
    }

    fn replaced(&mut self, older: Older) {
        if !self.replaced.contains(&older) {
            self.replaced.push(older);
        }
    }

    fn arrive(&mut self, place: &str, said: &str, at: f64) {
        let loaded = if said.starts_with("placing") {
            None
        } else if NOT_THERE.iter().any(|not| said.starts_with(not)) {
            Some(false)
        } else if said.starts_with("loaded after ") {
            Some(self.loaded(place, at) != Some(false))
        } else {
            return;
        };
        self.places.push(Arrival { place: place.to_owned(), at, loaded });
    }

    pub(super) fn loaded(&self, place: &str, until: f64) -> Option<bool> {
        self.places.iter().rev().find(|arrival| arrival.at <= until && arrival.place == place)?.loaded
    }

    pub(super) fn missing(&mut self, since: f64, until: f64, stop: u8, on_foot: bool) -> u32 {
        let mut missing = 0;
        for gap in &mut self.gaps {
            let there = if gap.only_then {
                gap.moments.iter().any(|at| (since..=until).contains(at))
            } else {
                gap.from_s <= until
            };
            if there {
                if gap.stop.is_none() {
                    (gap.stop, gap.on_foot) = (Some(stop), on_foot);
                }
                missing += 1;
            }
        }
        missing
    }
}

fn again(tried: &mut [Tried], line: &str) {
    let found = match older::named(line).filter(|name| !older::programs(name).is_empty()) {
        Some(name) => tried.iter_mut().find(|one| one.name.strip_prefix("Cs-").unwrap_or(&one.name) == name),
        None => tried
            .iter_mut()
            .filter(|one| one.name.starts_with("Cs-") && !one.waiting.is_empty())
            .max_by(|a, b| a.waiting.last().partial_cmp(&b.waiting.last()).unwrap_or(std::cmp::Ordering::Equal)),
    };
    let Some(one) = found else { return };
    if one.again && one.waiting.len() > 1 {
        one.lost.get_or_insert(one.waiting[0]);
    }
    one.waiting.clear();
    one.again = true;
}

fn message(line: &str) -> String {
    report::clean(line.split_once(": ").map_or(line, |(_, said)| said))
}

fn moment(line: &str) -> Option<f64> {
    let (stamp, _) = line.split_once("Z ")?;
    let mut parts = stamp.split(['-', 'T', ':']);
    let mut next = || parts.next()?.parse::<f64>().ok();
    let (year, month, day) = (next()?, next()?, next()?);
    let (hour, minute, second) = (next()?, next()?, next()?);
    let (year, month) = if month < 3.0 { (year - 1.0, month + 9.0) } else { (year, month - 3.0) };
    let leaps = (year / 4.0).floor() - (year / 100.0).floor() + (year / 400.0).floor();
    let days = 365.0 * year + leaps + ((153.0 * month + 2.0) / 5.0).floor() + day - 719_469.0;
    Some(86_400.0 * days + 3600.0 * hour + 60.0 * minute + second)
}
