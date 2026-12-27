use std::collections::BTreeSet;

pub type Off = BTreeSet<usize>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fate {
    Held,
    Caught,
    Lost,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Held,
    Culprits { off: Off, toured: bool },
    Among(Off),
    Elsewhere,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Next {
    Whole(Off),
    Hold(Off),
    Settled(Verdict),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Ships,
    Bare,
    Narrow,
    Last,
    Tour,
    Over,
}

pub struct Hunt {
    order: Vec<usize>,
    stage: Stage,
    left: u32,
    kept: u32,
    on: usize,
    free: bool,
    seen: bool,
    narrowed: bool,
    good: Off,
    among: Vec<usize>,
    culprits: Off,
    verdict: Verdict,
}

fn told_apart(launches: u32, losses: u32) -> usize {
    let (mut sum, mut term) = (1u64, 1u64);
    for taken in 1..=launches.min(losses) {
        term = term * u64::from(launches - taken + 1) / u64::from(taken);
        sum = sum.saturating_add(term);
    }
    sum as usize
}

const PATIENCE: u32 = 16;

fn needed(among: usize, losses: u32) -> u32 {
    (0..).find(|&launches| told_apart(launches, losses) >= among).unwrap_or(0)
}

fn turned_on(among: usize, losses: u32) -> usize {
    let launches = needed(among, losses);
    told_apart(launches.saturating_sub(1), losses.saturating_sub(1)).clamp(1, among.saturating_sub(1).max(1))
}

impl Hunt {
    pub fn new(order: Vec<usize>, known: bool, losses: u32) -> Self {
        Self {
            good: order.iter().copied().collect(),
            among: order.clone(),
            order,
            stage: if known { Stage::Bare } else { Stage::Ships },
            left: losses,
            kept: 0,
            on: 1,
            free: false,
            seen: false,
            narrowed: false,
            culprits: Off::new(),
            verdict: Verdict::Held,
        }
    }

    pub fn after_a_stop(order: Vec<usize>, losses: u32) -> Self {
        Self { seen: true, kept: u32::from(losses > 2), ..Self::new(order, true, losses) }
    }

    pub fn so_far(&self) -> Option<Verdict> {
        match self.stage {
            Stage::Narrow if self.among.len() < self.order.len() => Some(Verdict::Among(self.among.iter().copied().collect())),
            Stage::Tour => Some(Verdict::Culprits { off: self.culprits.clone(), toured: false }),
            _ => None,
        }
    }

    pub fn forget(&mut self, id: usize) {
        self.order.retain(|known| *known != id);
        self.among.retain(|known| *known != id);
        self.good.remove(&id);
    }

    fn over(&mut self, verdict: Verdict) {
        self.verdict = verdict;
        self.stage = Stage::Over;
    }

    fn turned(&mut self) -> Off {
        let spare = self.left.saturating_sub(self.kept).max(1);
        let losses = if needed(self.among.len(), spare) <= PATIENCE { spare } else { self.left };
        self.on = if self.free { self.among.len() / 2 } else { turned_on(self.among.len(), losses) };
        let mut off = self.good.clone();
        for id in &self.among[..self.on] {
            off.remove(id);
        }
        off
    }

    pub fn next(&mut self) -> Next {
        if self.stage == Stage::Bare && self.order.is_empty() {
            self.over(Verdict::Elsewhere);
        }
        if self.stage == Stage::Narrow && self.among.len() == 1 {
            self.culprits.extend(self.among.iter().copied());
            self.stage = if self.narrowed { Stage::Tour } else { Stage::Last };
        }
        if self.left == 0 {
            match self.stage {
                Stage::Narrow => self.over(Verdict::Among(self.among.iter().copied().collect())),
                Stage::Tour => self.over(Verdict::Culprits { off: self.culprits.clone(), toured: false }),
                Stage::Ships | Stage::Bare | Stage::Last => self.over(Verdict::Among(self.good.clone())),
                Stage::Over => {}
            }
        }
        match self.stage {
            Stage::Ships => Next::Whole(Off::new()),
            Stage::Bare => Next::Hold(self.good.clone()),
            Stage::Narrow => Next::Hold(self.turned()),
            Stage::Last => Next::Hold(self.culprits.iter().copied().filter(|id| !self.among.contains(id)).collect()),
            Stage::Tour => Next::Whole(self.culprits.clone()),
            Stage::Over => Next::Settled(self.verdict.clone()),
        }
    }

    pub fn tried(&mut self, fate: Fate) {
        let held = fate == Fate::Held;
        self.seen |= !held;
        match fate {
            Fate::Held => {}
            Fate::Caught => self.free = true,
            Fate::Lost => {
                self.free = false;
                self.left = self.left.saturating_sub(1);
            }
        }
        match (self.stage, held) {
            (Stage::Ships, true) => self.over(Verdict::Held),
            (Stage::Ships, false) if self.culprits.is_empty() => self.stage = Stage::Bare,
            (Stage::Ships, false) => {
                self.culprits.clear();
                self.good = self.order.iter().copied().collect();
                self.among = self.order.clone();
                self.narrowed = false;
                self.stage = Stage::Narrow;
            }
            (Stage::Bare, true) => self.stage = Stage::Narrow,
            (Stage::Bare, false) => self.over(Verdict::Elsewhere),
            (Stage::Narrow, held) => {
                self.narrowed |= !held;
                let rest = self.among.split_off(self.on);
                if held {
                    for id in &self.among {
                        self.good.remove(id);
                    }
                    self.among = rest;
                }
            }
            (Stage::Last, true) if self.seen => self.over(Verdict::Among(self.order.iter().copied().collect())),
            (Stage::Last, true) => self.stage = Stage::Ships,
            (Stage::Last, false) => self.stage = Stage::Tour,
            (Stage::Tour, true) => self.over(Verdict::Culprits { off: self.culprits.clone(), toured: true }),
            (Stage::Tour, false) => {
                self.narrowed = false;
                self.good = self.order.iter().copied().collect();
                self.among = self.order.iter().copied().filter(|id| !self.culprits.contains(id)).collect();
                if self.among.is_empty() {
                    self.over(Verdict::Elsewhere);
                } else if self.kept != 0 && needed(self.among.len(), self.left.max(1)) > PATIENCE {
                    self.over(Verdict::Culprits { off: self.culprits.clone(), toured: false });
                } else {
                    self.stage = Stage::Narrow;
                }
            }
            (Stage::Over, _) => {}
        }
    }
}
