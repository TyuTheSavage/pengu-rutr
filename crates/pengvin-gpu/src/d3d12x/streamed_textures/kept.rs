use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

pub const GOING_FRAMES: u64 = 3;

pub use pengvin_core::gpu::streamed::Content;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Name {
    pub content: Content,
    pub first: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Room {
    pub growth: u64,
    pub card: u64,
    pub spilled: u64,
    pub spill_growth: u64,
    pub ease: u64,
}

#[cfg(test)]
impl Default for Room {
    fn default() -> Self {
        Self { growth: u64::MAX, card: 0, spilled: 0, spill_growth: u64::MAX, ease: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    Card(u64),
    Spilled(u64),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub kept: u64,
    pub kept_bytes: u64,
    pub kept_spilled: u64,
    pub kept_spilled_bytes: u64,
    pub limit: u64,
    pub worth: u64,
    pub from_kept: u64,
    pub from_kept_spilled: u64,
    pub from_shown: u64,
    pub not_found: u64,
    pub shown_not_shared: u64,
    pub other_desc: u64,
    pub unwritten: u64,
    pub unsubmitted: u64,
    pub entered: u64,
    pub superseded: u64,
    pub not_indexed: u64,
    pub kept_entered: u64,
    pub dropped: u64,
    pub dropped_bytes: u64,
    pub no_budget: u64,
}

const READ_COST: u64 = 60 << 10;
const WORTH: u64 = 1 << 10;
const MOST_USES: u32 = 255;
const TRIMMED_A_LOOK: usize = 64;
const TRIMMED_A_RELEASE: usize = 4;

type Rank = (u64, u64);

struct Stored<T> {
    texture: Arc<T>,
    desc: [u32; 14],
    users: u32,
    rank: Rank,
    let_go: u64,
    uses: u32,
    bytes: u64,
    spilled: bool,
}

const STEP: u64 = 128 << 20;
const STEPS: usize = 64;
const LEARNT: f64 = STEP as f64;
const FADES: f64 = 64.0 * STEP as f64;
const TAIL: f64 = 1.0 / 16.0;

#[derive(Clone, Copy)]
struct Gone {
    let_go: u64,
    uses: u32,
    bytes: u64,
}

struct Reuse {
    clock: u64,
    gone: HashMap<Name, Gone>,
    order: VecDeque<(u64, Name)>,
    saved: [f64; STEPS],
    beyond: f64,
}

impl Default for Reuse {
    fn default() -> Self {
        Self { clock: 0, gone: HashMap::new(), order: VecDeque::new(), saved: [0.0; STEPS], beyond: 0.0 }
    }
}

impl Reuse {
    fn back(&mut self, let_go: u64, bytes: u64) {
        let cost = (READ_COST + bytes) as f64;
        match self.saved.get_mut(((self.clock - let_go) / STEP) as usize) {
            Some(saved) => *saved += cost,
            None => self.beyond += cost,
        }
        if self.saved.iter().sum::<f64>() + self.beyond > FADES {
            self.saved.iter_mut().for_each(|saved| *saved /= 2.0);
            self.beyond /= 2.0;
        }
    }

    fn missed(&mut self, name: Name) -> u32 {
        let Some(gone) = self.gone.remove(&name) else {
            return 0;
        };
        self.back(gone.let_go, gone.bytes);
        gone.uses
    }

    fn dropped(&mut self, name: Name, gone: Gone) {
        self.gone.insert(name, gone);
        self.order.push_back((gone.let_go, name));
        while let Some(&(let_go, name)) = self.order.front() {
            if self.clock.saturating_sub(let_go) < STEP * STEPS as u64 {
                break;
            }
            self.order.pop_front();
            if self.gone.get(&name).is_some_and(|gone| gone.let_go == let_go) {
                self.gone.remove(&name);
            }
        }
    }

    fn worth(&self) -> u64 {
        let all = self.saved.iter().sum::<f64>();
        if all < LEARNT {
            return u64::MAX;
        }
        let mut tail = all;
        for (i, saved) in self.saved.iter().enumerate() {
            tail -= saved;
            if tail <= all * TAIL {
                return STEP * (i as u64 + 2);
            }
        }
        u64::MAX
    }
}

pub struct Store<T> {
    by_name: HashMap<Name, Stored<T>>,
    kept: BTreeMap<Rank, Name>,
    kept_spilled: BTreeMap<Rank, Name>,
    floors: [u64; 2],
    reuse: Reuse,
    tick: u64,
    kept_bytes: u64,
    kept_spilled_bytes: u64,
    going: VecDeque<(u64, Keep)>,
    looks: u64,
    cap: u64,
    limit: u64,
    spill_limit: u64,
    bytes_of: fn(&T) -> Option<Keep>,
    given: fn(&T) -> bool,
    share_shown: bool,
    stats: Stats,
}

impl<T> Store<T> {
    pub fn new(cap: u64, bytes_of: fn(&T) -> Option<Keep>, given: fn(&T) -> bool) -> Self {
        Self {
            by_name: HashMap::new(),
            kept: BTreeMap::new(),
            kept_spilled: BTreeMap::new(),
            floors: [0; 2],
            reuse: Reuse::default(),
            tick: 0,
            kept_bytes: 0,
            kept_spilled_bytes: 0,
            going: VecDeque::new(),
            looks: 0,
            cap,
            limit: 0,
            spill_limit: 0,
            bytes_of,
            given,
            share_shown: true,
            stats: Stats::default(),
        }
    }

    pub fn share_shown(&mut self, share: bool) {
        self.share_shown = share;
    }

    pub fn stats(&self) -> Stats {
        Stats {
            kept: self.kept.len() as u64,
            kept_bytes: self.kept_bytes,
            kept_spilled: self.kept_spilled.len() as u64,
            kept_spilled_bytes: self.kept_spilled_bytes,
            limit: self.limit,
            worth: self.reuse.worth(),
            ..self.stats
        }
    }

    pub fn find(&mut self, name: Name, desc: &[u32; 14], gone: &mut Vec<Arc<T>>) -> Option<Arc<T>> {
        let Some(s) = self.by_name.get_mut(&name) else {
            self.stats.not_found += 1;
            return None;
        };
        if s.desc != *desc {
            self.stats.other_desc += 1;
            self.stats.not_found += 1;
            return None;
        }
        if (self.bytes_of)(&s.texture).is_none() {
            self.stats.unwritten += 1;
            self.stats.not_found += 1;
            if s.users == 0 {
                if s.spilled {
                    self.kept_spilled.remove(&s.rank);
                    self.going.push_back((self.looks, Keep::Spilled(s.bytes)));
                    self.kept_spilled_bytes = self.kept_spilled_bytes.saturating_sub(s.bytes);
                } else {
                    self.kept.remove(&s.rank);
                    self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
                    self.going.push_back((self.looks, Keep::Card(s.bytes)));
                }
                if let Some(s) = self.by_name.remove(&name) {
                    gone.push(s.texture);
                }
            }
            return None;
        }
        if !(self.given)(&s.texture) {
            self.stats.unsubmitted += 1;
            self.stats.not_found += 1;
            return None;
        }
        if s.users > 0 && !self.share_shown {
            self.stats.shown_not_shared += 1;
            self.stats.not_found += 1;
            return None;
        }
        if s.users == 0 {
            if s.spilled {
                self.kept_spilled.remove(&s.rank);
                self.kept_spilled_bytes = self.kept_spilled_bytes.saturating_sub(s.bytes);
                self.stats.from_kept_spilled += 1;
            } else {
                self.kept.remove(&s.rank);
                self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            }
            s.uses = (s.uses + 1).min(MOST_USES);
            self.reuse.back(s.let_go, s.bytes);
            self.stats.from_kept += 1;
        } else {
            self.stats.from_shown += 1;
        }
        s.users += 1;
        Some(s.texture.clone())
    }

    pub fn enter(
        &mut self,
        name: Name,
        desc: [u32; 14],
        texture: &Arc<T>,
        gone: &mut Vec<Arc<T>>,
    ) -> bool {
        if let Some(s) = self.by_name.get(&name) {
            if s.users > 0 {
                self.stats.not_indexed += 1;
                return false;
            }
            if s.spilled {
                self.kept_spilled.remove(&s.rank);
                self.kept_spilled_bytes = self.kept_spilled_bytes.saturating_sub(s.bytes);
            } else {
                self.kept.remove(&s.rank);
                self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            }
            self.stats.superseded += 1;
            if let Some(old) = self.by_name.remove(&name) {
                gone.push(old.texture);
            }
        }
        let uses = self.reuse.missed(name);
        self.by_name.insert(
            name,
            Stored {
                texture: texture.clone(),
                desc,
                users: 1,
                rank: (0, 0),
                let_go: 0,
                uses: (uses + 1).min(MOST_USES),
                bytes: 0,
                spilled: false,
            },
        );
        self.stats.entered += 1;
        true
    }

    pub fn alone(&self, name: Name, texture: &Arc<T>) -> bool {
        self.by_name.get(&name).is_none_or(|s| s.users == 1 || !Arc::ptr_eq(&s.texture, texture))
    }

    pub fn moves(&mut self, name: Name, texture: &Arc<T>, into: &Arc<T>, queue: impl FnOnce()) -> bool {
        match self.by_name.get_mut(&name).filter(|s| Arc::ptr_eq(&s.texture, texture)) {
            Some(s) if s.users != 1 => return false,
            Some(s) => {
                queue();
                s.texture = into.clone();
            }
            None => queue(),
        }
        true
    }

    pub fn drop_kept(&mut self, which: impl Fn(&T) -> bool, gone: &mut Vec<Arc<T>>) -> u64 {
        let mut dropped = 0;
        for spilled in [false, true] {
            let queue = if spilled { &self.kept_spilled } else { &self.kept };
            let picked: Vec<((u64, u64), Name)> = queue
                .iter()
                .filter(|(_, name)| self.by_name.get(name).is_some_and(|s| which(&s.texture)))
                .map(|(&at, &name)| (at, name))
                .collect();
            for (at, name) in picked {
                let Some(s) = self.by_name.remove(&name) else { continue };
                let (queue, total) = if spilled {
                    (&mut self.kept_spilled, &mut self.kept_spilled_bytes)
                } else {
                    (&mut self.kept, &mut self.kept_bytes)
                };
                queue.remove(&at);
                *total = total.saturating_sub(s.bytes);
                self.going.push_back((self.looks, if spilled { Keep::Spilled(s.bytes) } else { Keep::Card(s.bytes) }));
                self.stats.dropped += 1;
                self.stats.dropped_bytes += s.bytes;
                dropped += s.bytes;
                gone.push(s.texture);
            }
        }
        dropped
    }

    pub fn release(&mut self, name: Name, texture: &Arc<T>, gone: &mut Vec<Arc<T>>) {
        let Some(s) = self
            .by_name
            .get_mut(&name)
            .filter(|s| Arc::ptr_eq(&s.texture, texture))
        else {
            return;
        };
        s.users = s.users.saturating_sub(1);
        if s.users > 0 {
            return;
        }
        let kept = (self.bytes_of)(&s.texture).filter(|kind| match kind {
            Keep::Card(_) => self.limit > 0,
            Keep::Spilled(_) => self.spill_limit > 0,
        });
        let Some(kept) = kept else {
            if let Some(s) = self.by_name.remove(&name) {
                gone.push(s.texture);
            }
            return;
        };
        self.tick += 1;
        let (bytes, spilled) = match kept {
            Keep::Card(bytes) => (bytes, false),
            Keep::Spilled(bytes) => (bytes, true),
        };
        let worth = u64::from(s.uses) * (READ_COST + bytes) * WORTH / bytes.max(1);
        s.rank = (self.floors[usize::from(spilled)] + worth, self.tick);
        (s.let_go, s.bytes, s.spilled) = (self.reuse.clock, bytes, spilled);
        self.reuse.clock += bytes;
        if spilled {
            self.kept_spilled.insert(s.rank, name);
            self.kept_spilled_bytes += bytes;
        } else {
            self.kept.insert(s.rank, name);
            self.kept_bytes += bytes;
        }
        self.stats.kept_entered += 1;
        self.trim_to_limit(TRIMMED_A_RELEASE, gone);
    }

    pub fn look(&mut self, room: Option<Room>, gone: &mut Vec<Arc<T>>) {
        self.looks += 1;
        let now = self.looks;
        self.going.retain(|&(at, _)| now < at + GOING_FRAMES);
        let Some(mut room) = room else {
            self.stats.no_budget += 1;
            self.limit = 0;
            self.spill_limit = 0;
            self.trim_to_limit(TRIMMED_A_LOOK, gone);
            return;
        };
        for &(_, freed) in &self.going {
            match freed {
                Keep::Card(n) => room.card = room.card.saturating_sub(n),
                Keep::Spilled(n) => room.spilled = room.spilled.saturating_sub(n),
            }
        }
        for (spilled, mut need) in [(false, room.card), (true, room.spilled)] {
            while need != 0 {
                let Some(bytes) = self.drop_least(spilled, gone) else { break };
                need = need.saturating_sub(bytes);
            }
        }
        let most = self.cap.min(self.reuse.worth());
        let growth = room.growth.saturating_sub(self.kept_bytes / 4);
        self.limit = most.min(self.kept_bytes.saturating_add(growth));
        self.spill_limit = if room.spilled == 0 {
            most.min(self.kept_spilled_bytes.saturating_add(room.spill_growth))
        } else {
            self.kept_spilled_bytes
        };
        self.trim_to_limit(TRIMMED_A_LOOK, gone);
    }

    pub fn card_bytes(&self) -> u64 {
        self.kept_bytes
    }

    pub fn short(&self) -> u64 {
        match self.cap.min(self.reuse.worth()) {
            u64::MAX => 0,
            most => most.saturating_sub(self.limit),
        }
    }

    fn trim_to_limit(&mut self, most: usize, gone: &mut Vec<Arc<T>>) {
        for _ in 0..most {
            let over = self.kept_bytes > self.limit || (self.limit == 0 && !self.kept.is_empty());
            if !over || self.drop_least(false, gone).is_none() {
                break;
            }
        }
        for _ in 0..most {
            let over = self.kept_spilled_bytes > self.spill_limit
                || (self.spill_limit == 0 && !self.kept_spilled.is_empty());
            if !over || self.drop_least(true, gone).is_none() {
                break;
            }
        }
    }

    fn drop_least(&mut self, spilled: bool, gone: &mut Vec<Arc<T>>) -> Option<u64> {
        let (queue, total) = if spilled {
            (&mut self.kept_spilled, &mut self.kept_spilled_bytes)
        } else {
            (&mut self.kept, &mut self.kept_bytes)
        };
        let ((worth, _), name) = queue.pop_first()?;
        let s = self.by_name.remove(&name)?;
        *total = total.saturating_sub(s.bytes);
        self.floors[usize::from(spilled)] = worth;
        self.reuse.dropped(name, Gone { let_go: s.let_go, uses: s.uses, bytes: s.bytes });
        let freed = if spilled { Keep::Spilled(s.bytes) } else { Keep::Card(s.bytes) };
        self.going.push_back((self.looks, freed));
        self.stats.dropped += 1;
        self.stats.dropped_bytes += s.bytes;
        gone.push(s.texture);
        Some(s.bytes)
    }
}

pub fn cap_of(megabytes: u64) -> u64 {
    megabytes << 20
}
