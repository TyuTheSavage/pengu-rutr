use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::Instant;

use super::pool::OwnedAs;

pub(super) const UNPLACED: u32 = u32::MAX;

const LOOK: usize = 32;
const SEARCHES: usize = 8;
const LASTS: u32 = 20;
const SOON: u32 = 8;
const FEW: u32 = 3;
const FEW_IN: u32 = 1000;
const STEP: f32 = 8.0;
const STILL: f32 = 0.5;
const SAMPLES: usize = 255;
const BESIDE: f32 = 8.0;
const WANDER: f32 = 16.0;
const SPREAD: f32 = 0.04;
const GROUP: usize = 12;
const STRANGERS: u32 = 12;
const STRANGERS_IN: u32 = 140;

const MOST_TOLD: usize = 64;

type Place = [f32; 3];

static WANTED: AtomicBool = AtomicBool::new(false);
static TOLD: LazyLock<Mutex<HashMap<u64, Vec<Row>>>> = LazyLock::new(Mutex::default);

pub fn told_instances(at: u64, count: usize, all: &mut dyn Iterator<Item = ([[f32; 4]; 3], u32, u64)>) {
    if !WANTED.load(Ordering::Relaxed) {
        return;
    }
    let mut rows = Vec::with_capacity(count);
    rows.extend(all.map(|(rows, id_and_mask, blas)| Row::new(&rows, id_and_mask, blas)));
    let mut told = TOLD.lock().unwrap_or_else(PoisonError::into_inner);
    if told.len() >= MOST_TOLD {
        told.clear();
    }
    told.insert(at, rows);
}

pub(super) fn told(at: u64, count: u32) -> Option<Vec<Row>> {
    WANTED.store(true, Ordering::Relaxed);
    let rows = TOLD.lock().unwrap_or_else(PoisonError::into_inner).remove(&at)?;
    (rows.len() == count as usize).then_some(rows)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Row {
    kind: u64,
    blas: u64,
    at: Place,
}

fn mix(hash: u64, word: u64) -> u64 {
    (hash ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29)
}

fn turns([x, y, z]: &[[f32; 4]; 3]) -> bool {
    let volume = x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0]);
    volume != 0.0 && volume.is_finite()
}

fn apart(a: Place, b: Place) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum()
}

fn plus(a: Place, b: Place) -> Place {
    std::array::from_fn(|k| a[k] + b[k])
}

fn less(a: Place, b: Place) -> Place {
    std::array::from_fn(|k| a[k] - b[k])
}

fn common(steps: Vec<Place>) -> Option<Place> {
    let middle = steps.len() / 2;
    (!steps.is_empty()).then(|| {
        std::array::from_fn(|k| {
            let mut one: Vec<f32> = steps.iter().map(|step| step[k]).collect();
            *one.select_nth_unstable_by(middle, f32::total_cmp).1
        })
    })
}

fn axis(places: impl Iterator<Item = Place>) -> usize {
    let [low, high] = places.fold([[f32::MAX; 3], [f32::MIN; 3]], |[low, high], at| [
        std::array::from_fn(|k| low[k].min(at[k])),
        std::array::from_fn(|k| high[k].max(at[k])),
    ]);
    usize::from(high[1] - low[1] > high[0] - low[0])
}

fn nearest(line: &[(f32, usize)], at: f32, mut most: f32, far: impl Fn(usize) -> Option<f32>) -> Option<usize> {
    let mut above = line.partition_point(|mark| mark.0 < at);
    let mut below = above;
    let mut best = None;
    loop {
        let down = below.checked_sub(1).map(|k| at - line[k].0);
        let up = line.get(above).map(|mark| mark.0 - at);
        let (gap, k) = match (down, up) {
            (Some(down), up) if up.is_none_or(|up| down <= up) => {
                below -= 1;
                (down, below)
            }
            (_, Some(up)) => {
                above += 1;
                (up, above - 1)
            }
            _ => return best,
        };
        if gap * gap > most {
            return best;
        }
        let one = line[k].1;
        if let Some(far) = far(one)
            && (far < most || far == most && best.is_none_or(|best| one < best))
        {
            (best, most) = (Some(one), far);
        }
    }
}

impl Row {
    fn new(rows: &[[f32; 4]; 3], id_and_mask: u32, blas: u64) -> Self {
        let seen = id_and_mask >> 24 != 0 && blas != 0 && rows.iter().flatten().map(|v| v * 0.0).sum::<f32>() == 0.0 && turns(rows);
        if !seen {
            return Self::default();
        }
        Self { kind: mix(mix(0, blas), u64::from(id_and_mask & 0xff_ffff)), blas, at: rows.map(|row| row[3]) }
    }

    fn of(desc: &[u8; 64]) -> Self {
        let word = |at: usize| u32::from_le_bytes(desc[at * 4..][..4].try_into().unwrap());
        let rows = std::array::from_fn(|row| std::array::from_fn(|at| f32::from_bits(word(row * 4 + at))));
        Self::new(&rows, word(12), u64::from(word(14)) | u64::from(word(15)) << 32)
    }
}

pub(super) fn rows(descs: &[u8]) -> Vec<Row> {
    descs.as_chunks::<64>().0.iter().map(Row::of).collect()
}

#[derive(Clone, Copy)]
struct Left {
    slot: u32,
    at: Place,
}

#[derive(Default)]
struct Group {
    slots: Vec<u32>,
    cage: Option<[Place; 2]>,
}

impl Group {
    fn with(&self, at: Place) -> [Place; 2] {
        let one = [at.map(|v| v - 1.0), at.map(|v| v + 1.0)];
        self.cage.map_or(one, |[low, high]| [
            std::array::from_fn(|k| low[k].min(one[0][k])),
            std::array::from_fn(|k| high[k].max(one[1][k])),
        ])
    }

    fn growth(&self, at: Place, eye: Place) -> f32 {
        seen(self.with(at), eye) - self.cage.map_or(0.0, |cage| seen(cage, eye))
    }
}

fn seen([low, high]: [Place; 2], eye: Place) -> f32 {
    let [x, y, z]: Place = std::array::from_fn(|k| high[k] - low[k]);
    let gap = std::array::from_fn(|k| eye[k].clamp(low[k], high[k]));
    (x * y + y * z + z * x) / (apart(eye, gap) + 1.0)
}

pub(super) struct Kept {
    pub(super) frame: Arc<OwnedAs>,
    pub(super) room: u32,
    sent: Arc<AtomicBool>,
    rows: Vec<Row>,
    slots: Vec<u32>,
    homes: Vec<Place>,
    pace: Place,
    moved: Place,
    left: Vec<Left>,
    spares: Vec<Group>,
    strangers: u32,
    fresh: u32,
    age: u32,
}

#[derive(Default)]
pub(super) struct Said {
    since: Option<Instant>,
    frames: u32,
    moved: u32,
    rebuilt: u32,
    fresh: u32,
}

impl Said {
    pub(super) fn add(&mut self, rebuilt: bool, kept: &Kept) {
        *(if rebuilt { &mut self.rebuilt } else { &mut self.moved }) += 1;
        self.fresh += kept.fresh;
    }

    pub(super) fn present(&mut self) {
        self.frames += 1;
        let since = *self.since.get_or_insert_with(Instant::now);
        if since.elapsed() < super::STATS_LOG_INTERVAL {
            return;
        }
        let said = std::mem::take(self);
        if said.moved + said.rebuilt != 0 {
            let a_frame = |n: u32| f64::from(n) / f64::from(said.frames);
            tracing::info!(frames = said.frames, moved = a_frame(said.moved), rebuilt = a_frame(said.rebuilt), fresh = a_frame(said.fresh), "host_rt: scene trees kept between frames");
        }
    }
}

impl Kept {
    pub(super) fn new(frame: Arc<OwnedAs>, sent: Arc<AtomicBool>, rows: Vec<Row>, room: u32, pace: [f32; 3], stands: impl Fn(u64) -> bool) -> Self {
        let slots = rows.iter().zip(0..).map(|(row, at)| if row.blas != 0 && stands(row.blas) { at } else { UNPLACED }).collect();
        let free: Vec<u32> = (rows.len() as u32..room).collect();
        let spares = free.chunks(GROUP).map(|slots| Group { slots: slots.iter().rev().copied().collect(), cage: None }).collect();
        let homes = rows.iter().map(|row| row.at).collect();
        Self { frame, room, sent, rows, slots, homes, pace, moved: [0.0; 3], left: Vec::new(), spares, strangers: 0, fresh: 0, age: 0 }
    }

    pub(super) fn pace(&self) -> [f32; 3] {
        self.pace
    }

    pub(super) fn aged(&self) -> bool {
        self.age >= if self.strangers > FEW + self.room / FEW_IN { SOON } else { LASTS }
    }

    pub(super) fn follow(&mut self, rows: Vec<Row>, stands: impl Fn(u64) -> bool) -> Result<(), Vec<Row>> {
        if rows.len() > self.room as usize || !self.sent.load(Ordering::Relaxed) {
            return Err(rows);
        }
        let mut slots = vec![UNPLACED; rows.len()];
        let mut from = vec![usize::MAX; rows.len()];
        let mut stayed = vec![false; self.rows.len()];
        let mut late = Vec::new();
        let step = |row: &Row, had: &Row| apart(row.at, plus(had.at, self.pace));
        let (mut at, mut lost, mut searches) = (0, 0, 0);
        for (i, row) in rows.iter().enumerate() {
            if row.blas == 0 {
                at += usize::from(self.rows.get(at).is_some_and(|had| had.blas == 0));
                continue;
            }
            let look = if lost > LOOK { 1 } else { LOOK };
            let ahead = &self.rows[at..self.rows.len().min(at + look)];
            let near = |(k, had): (usize, &Row)| row.kind == had.kind && step(row, had) <= if k == 0 { STEP * STEP } else { STILL * STILL };
            let mut next = ahead.iter().enumerate().position(near);
            if next.is_none() {
                lost += 1;
                if lost >= LOOK && lost.is_power_of_two() && searches < SEARCHES {
                    searches += 1;
                    next = self.rows[at..].iter().position(|had| row.kind == had.kind && step(row, had) <= STILL * STILL);
                }
            }
            let Some(k) = next else {
                late.push(i);
                continue;
            };
            (from[i], stayed[at + k]) = (at + k, true);
            at += k + 1;
            lost = 0;
        }
        if !late.is_empty() {
            let mut had: Vec<_> = (0..stayed.len()).filter(|&at| !stayed[at] && self.rows[at].blas != 0).map(|at| (self.rows[at].kind, at)).collect();
            let mut new: Vec<_> = late.iter().map(|&at| (rows[at].kind, at)).collect();
            had.sort_unstable();
            new.sort_unstable();
            let mut had = had.chunk_by(|a, b| a.0 == b.0).peekable();
            let mut line = Vec::new();
            for new in new.chunk_by(|a, b| a.0 == b.0) {
                while had.next_if(|had| had[0].0 < new[0].0).is_some() {}
                let Some(had) = had.next_if(|had| had[0].0 == new[0].0) else { continue };
                let axis = axis(had.iter().map(|had| self.rows[had.1].at));
                line.clear();
                line.extend(had.iter().map(|&(_, at)| (self.rows[at].at[axis], at)));
                line.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                for &(_, i) in new {
                    let far = |at: usize| (!stayed[at]).then(|| step(&rows[i], &self.rows[at]));
                    if let Some(at) = nearest(&line, rows[i].at[axis] - self.pace[axis], STEP * STEP, far) {
                        (from[i], stayed[at]) = (at, true);
                    }
                }
            }
            late.retain(|&i| from[i] == usize::MAX);
        }
        let sampled = (0..rows.len()).step_by(rows.len().div_ceil(SAMPLES).max(1)).filter(|&i| from[i] != usize::MAX);
        if let Some(pace) = common(sampled.map(|i| less(rows[i].at, self.rows[from[i]].at)).collect()) {
            self.pace = pace;
        }
        self.moved = plus(self.moved, self.pace);
        let mut homes = vec![[0.0; 3]; rows.len()];
        for (i, &at) in from.iter().enumerate().filter(|&(_, &at)| at != usize::MAX) {
            let slot = self.slots[at];
            if slot == UNPLACED {
                late.push(i);
                continue;
            }
            let home = self.homes[at];
            if apart(less(rows[i].at, self.moved), home) > (SPREAD * SPREAD * apart(rows[i].at, [0.0; 3])).max(WANDER * WANDER) {
                self.left.push(Left { slot, at: home });
                late.push(i);
                continue;
            }
            (slots[i], homes[i]) = (slot, home);
        }
        let before = self.strangers;
        let eye = less([0.0; 3], self.moved);
        let gone = (0..stayed.len()).filter(|&had| !stayed[had] && self.slots[had] != UNPLACED);
        self.left.extend(gone.map(|had| Left { slot: self.slots[had], at: self.homes[had] }));
        late.retain(|&i| stands(rows[i].blas));
        if !late.is_empty() {
            let axis = axis(self.left.iter().map(|left| left.at));
            let mut line: Vec<_> = self.left.iter().map(|left| left.at[axis]).zip(0..).collect();
            line.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut taken = vec![false; self.left.len()];
            for i in late {
                let at = less(rows[i].at, self.moved);
                let reach = (SPREAD * SPREAD * apart(at, eye)).max(BESIDE * BESIDE);
                let far = |k: usize| (!taken[k]).then(|| apart(self.left[k].at, at));
                let left = if let Some(k) = nearest(&line, at[axis], reach, far) {
                    taken[k] = true;
                    self.left[k]
                } else if let Some(left) = self.settle(at, eye) {
                    left
                } else {
                    return Err(rows);
                };
                (slots[i], homes[i]) = (left.slot, left.at);
            }
            let mut taken = taken.into_iter();
            self.left.retain(|_| taken.next() != Some(true));
        }
        (self.rows, self.slots, self.homes) = (rows, slots, homes);
        self.fresh = self.strangers - before;
        self.age += 1;
        Ok(())
    }

    fn settle(&mut self, at: Place, eye: Place) -> Option<Left> {
        self.strangers += 1;
        if self.strangers > STRANGERS + self.room / STRANGERS_IN {
            return None;
        }
        let group = self.spares.iter_mut().filter(|group| !group.slots.is_empty()).min_by(|a, b| a.growth(at, eye).total_cmp(&b.growth(at, eye)))?;
        group.cage = Some(group.with(at));
        group.slots.pop().map(|slot| Left { slot, at })
    }

    pub(super) fn places(&self) -> Vec<u32> {
        let mut places = vec![UNPLACED; self.room as usize];
        for (&slot, instance) in self.slots.iter().zip(0..) {
            if let Some(place) = places.get_mut(slot as usize) {
                *place = instance;
            }
        }
        places
    }
}
