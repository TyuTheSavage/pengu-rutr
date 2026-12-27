use std::collections::HashMap;

use pengvin_core::diagnostics::gpu::{BINDS, Bind};

use super::sync::{self, Sent};
use crate::vk::trail::{self, Recording, Step};

const ROOM: usize = BINDS / 2;

struct Seen {
    here: bool,
    number: u64,
    lanes: u16,
    count: u32,
    step: Step,
}

fn lanes(recording: &Recording, sent: &HashMap<u64, Sent>) -> Sent {
    if recording.generator {
        let begun = recording.reached.is_some() || recording.closed.is_some();
        let on = u16::from(begun) << sync::generator_lane();
        return Sent {
            on,
            unconfirmed: if recording.finished() { 0 } else { on },
            told: false,
        };
    }
    recording
        .closed
        .and_then(|closed| sent.get(&closed))
        .copied()
        .unwrap_or_default()
}

fn unfinished(recording: &Recording, sent: &HashMap<u64, Sent>) -> Vec<Seen> {
    let Sent { on, unconfirmed, told } = lanes(recording, sent);
    if recording.finished() || told && on != 0 && unconfirmed == 0 {
        return Vec::new();
    }
    let stretch = recording.standing();
    let from = match recording.reached {
        Some(_) => stretch.start,
        None if on != 0 => 0,
        None => return Vec::new(),
    };
    let late = |at| recording.late.iter().any(|range| range.contains(&at));
    recording
        .steps
        .iter()
        .filter(|step| step.at >= from || late(step.at))
        .map(|&step| Seen {
            here: stretch.contains(&step.at) || late(step.at),
            number: recording.number,
            lanes: if unconfirmed != 0 { unconfirmed } else { on },
            count: recording.count,
            step,
        })
        .collect()
}

fn shared(seen: Vec<Seen>) -> Vec<Seen> {
    let mut taken = HashMap::<u16, usize>::new();
    let mut turns: Vec<(usize, Seen)> = seen
        .into_iter()
        .map(|seen| {
            let turn = taken.entry(seen.lanes).or_default();
            *turn += 1;
            (*turn, seen)
        })
        .collect();
    turns.sort_by_key(|(turn, _)| *turn);
    turns.truncate(ROOM);
    turns.sort_by_key(|(_, seen)| seen.lanes);
    turns.into_iter().map(|(_, seen)| seen).collect()
}

fn found() -> Vec<Seen> {
    let sent = sync::sent_closes();
    let mut here: Vec<Seen> = Vec::new();
    let mut ahead = Vec::new();
    for seen in trail::recent()
        .iter()
        .flat_map(|recording| unfinished(recording, &sent))
    {
        if !seen.here {
            ahead.push(seen);
            continue;
        }
        let told = here.iter().any(|s| {
            s.number == seen.number
                && s.step.graphics == seen.step.graphics
                && s.step.programs == seen.step.programs
        });
        if !told {
            here.push(seen);
        }
    }
    let mut found = shared(here);
    found.append(&mut shared(ahead));
    found
}

pub(super) fn at_crash() -> Option<String> {
    super::lost()?;
    let seen = found();
    (!seen.is_empty()).then(|| summary(&seen))
}

pub(super) fn tell(what: &str, why: &str) -> Option<Vec<Bind>> {
    let seen = found();
    if seen.is_empty() {
        return None;
    }
    tracing::error!(why, "{what}: {}", summary(&seen));
    let binds = seen
        .iter()
        .map(|s| Bind {
            graphics: s.step.graphics,
            list: s.number as u16,
            recording: s.here,
            unconfirmed_lanes: Some(s.lanes),
            draws: s.step.calls,
            programs: s.step.programs,
        })
        .collect();
    Some(binds)
}

fn named(programs: [u32; 4]) -> String {
    if let [0, name, part, 0] = programs
        && name != 0
    {
        return format!("{} {part}", name.to_be_bytes().escape_ascii());
    }
    let ids: Vec<String> = programs
        .iter()
        .filter(|id| **id != 0)
        .map(|id| format!("{id:08x}"))
        .collect();
    ids.join("/")
}

fn summary(seen: &[Seen]) -> String {
    let mut text = String::from("programs the card did not finish:");
    for s in seen {
        text.push_str(&format!(
            "\n  {} in list {} ({} on lane mask {:#x}), {} of {}, after {} of its calls: programs {}",
            if s.step.graphics { "graphics" } else { "compute " },
            s.number,
            if s.here { "the card stood here" } else { "submitted, not reached" },
            s.lanes,
            s.step.at + 1,
            s.count,
            s.step.calls,
            named(s.step.programs)
        ));
    }
    text
}
