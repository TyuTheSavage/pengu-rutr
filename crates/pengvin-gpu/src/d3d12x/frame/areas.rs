use std::collections::VecDeque;

use smallvec::SmallVec;

use super::graph::Access;
use crate::vk::ffi::pass::Units;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Of {
    Writes,
    Reads,
    Wrote,
    Near,
}

pub(super) struct Late {
    pub units: Units,
    pub held: VecDeque<(u32, u64)>,
    pub known: usize,
}

pub(super) struct View {
    pub units: Units,
    pub class: u8,
    pub next: usize,
    pub turns: u64,
    pub late: Vec<Late>,
    pub join: Option<Access>,
    pub loose: Option<u32>,
    pub oldest: u64,
}

impl View {
    pub(super) fn blank() -> Self {
        Self {
            units: Units::NONE,
            class: 0,
            next: 0,
            turns: 0,
            late: Vec::new(),
            join: None,
            loose: None,
            oldest: u64::MAX,
        }
    }
}

#[derive(Default)]
pub(super) struct Log {
    held: Vec<Access>,
    pub views: Vec<View>,
}

impl Log {
    pub(super) fn push(&mut self, access: Access) {
        let known = |held: &Access| held.node == access.node && access.units.0 & !held.units.0 == 0;
        if !self.held.last().is_some_and(known) {
            self.held.push(access);
        }
    }

    fn reset(&mut self) {
        self.held.clear();
        self.views.clear();
    }

    pub(super) fn held(&self) -> &[Access] {
        &self.held
    }

    pub(super) fn end(&self) -> usize {
        self.held.len()
    }

    pub(super) fn since(&self, next: usize) -> &[Access] {
        &self.held[next..]
    }

    pub(super) fn view(&mut self, units: Units, class: u8) -> usize {
        let known = |view: &View| view.units == units && view.class == class;
        self.views.iter().position(known).unwrap_or_else(|| {
            self.views.push(View { units, class, ..View::blank() });
            self.views.len() - 1
        })
    }
}

pub(super) struct Area {
    pub start: u32,
    pub end: u32,
    pub tracks: bool,
    pub made: bool,
    logs: [Log; 4],
}

impl Area {
    pub(super) fn log(&mut self, of: Of) -> &mut Log {
        &mut self.logs[of as usize]
    }

    pub(super) fn held(&self, of: Of) -> &[Access] {
        self.logs[of as usize].held()
    }
}

struct Spot {
    start: u32,
    end: u32,
    reach: u32,
    at: usize,
}

#[derive(Default)]
pub(super) struct Areas {
    pub all: Vec<Area>,
    spots: Vec<Spot>,
}

impl Areas {
    pub(super) fn reset(&mut self) {
        self.all.clear();
        self.spots.clear();
    }

    pub(super) fn exact(&self, start: u32, end: u32) -> Option<usize> {
        let spot = self.spots.binary_search_by(|spot| (spot.start, spot.end).cmp(&(start, end))).ok()?;
        Some(self.spots[spot].at)
    }

    pub(super) fn add(&mut self, start: u32, end: u32) -> usize {
        let at = self.all.len();
        self.all.push(Area { start, end, tracks: false, made: false, logs: Default::default() });
        let spot = self.spots.partition_point(|spot| (spot.start, spot.end) < (start, end));
        self.spots.insert(spot, Spot { start, end, reach: end, at });
        self.stretch(spot);
        at
    }

    pub(super) fn meeting(&self, start: u32, end: u32) -> SmallVec<[usize; 16]> {
        let before = self.spots.partition_point(|spot| spot.start < end);
        let near = self.spots[..before].iter().rev().take_while(|spot| spot.reach > start);
        let mut found: SmallVec<[usize; 16]> = near.filter(|spot| spot.end > start).map(|spot| spot.at).collect();
        found.sort_unstable();
        found
    }

    fn stretch(&mut self, from: usize) {
        for at in from..self.spots.len() {
            self.spots[at].reach = at.checked_sub(1).map_or(0, |at| self.spots[at].reach).max(self.spots[at].end);
        }
    }
}

#[derive(Default)]
pub(super) struct Anywhere {
    pub ran: Log,
    pub wrote: Log,
}

impl Anywhere {
    pub(super) fn reset(&mut self) {
        self.ran.reset();
        self.wrote.reset();
    }
}
