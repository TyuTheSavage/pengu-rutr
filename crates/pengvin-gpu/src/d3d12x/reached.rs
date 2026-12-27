use std::collections::{HashMap, hash_map::Entry};
use std::fmt::Write as _;

use super::{fault, sync};
use crate::vk::reach::{self, Place, Queue, Unended};
use crate::vk::trail;

const NAMED: usize = 12;

fn name(of: &Unended, lists: &HashMap<u64, u64>) -> String {
    let work = match sync::close_of(of.cmd) {
        Some(closed) => match lists.get(&closed) {
            Some(number) => format!("list {number}"),
            None => format!("list closed {closed}"),
        },
        None => "work of our own".into(),
    };
    match of.kernel() {
        Some((kernel, at, count)) => format!("{work}, past the start of DLSS kernel {kernel}, {at} of {count}"),
        None => work,
    }
}

fn placed(unended: &[Unended], place: Place, lists: &HashMap<u64, u64>) -> String {
    let mut names: Vec<String> = Vec::new();
    let mut left = 0;
    for of in unended.iter().filter(|of| of.place() == place) {
        let name = name(of, lists);
        if names.last() == Some(&name) {
            continue;
        }
        if names.len() < NAMED {
            names.push(name);
        } else {
            left += 1;
        }
    }
    let mut out = names.join(", ");
    if left != 0 {
        let _ = write!(out, " and {left} more");
    }
    out
}

fn told(queue: &Queue, unended: &[Unended], lists: &HashMap<u64, u64>) -> String {
    let Queue { family, index, sent, begun, ended, refused, .. } = *queue;
    let mut out = format!("queue {family}.{index}: {sent} command buffers sent, {begun} begun, {ended} ended");
    for (place, what) in [
        (Place::Begun, "the card was in"),
        (Place::Sent, "it had not begun"),
        (Place::Refused, "the kernel refused"),
    ] {
        let names = placed(unended, place, lists);
        if !names.is_empty() {
            let _ = write!(out, "; {what} {names}");
        }
    }
    if refused != 0 {
        let _ = write!(out, "; a send failed with: {}", std::io::Error::from_raw_os_error(refused.abs()));
    }
    out
}

pub(super) fn tell() {
    let queues = reach::queues();
    if queues.iter().all(|queue| queue.sent == 0) {
        return;
    }
    let mut lists = HashMap::new();
    for recording in trail::recent() {
        if let Some(closed) = recording.closed
            && let Entry::Vacant(place) = lists.entry(closed)
        {
            place.insert(recording.number);
        }
    }
    let unended = reach::unended();
    for queue in queues.iter().filter(|queue| queue.sent != 0) {
        let own: Vec<Unended> = unended
            .iter()
            .filter(|of| (of.family, of.index) == (queue.family, queue.index))
            .copied()
            .collect();
        let text = told(queue, &own, &lists);
        tracing::error!("device fault: {text}");
        fault::note(format!("by the card's own count, {text}"));
    }
}
