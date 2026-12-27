use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use pengvin_core::gpu::nvidia::Pass as Family;
use pengvin_shader::gfx10::loads::{At, Load, Recipe, Touch, Touches, What, touches};
use pengvin_shader::native::HwStage;

use super::crumbs::{self, Shaders};
use super::frame::memory::{Rows, Told, Uses, made_lately};
use super::sends::{self, Note};
use super::slot_map::FastMap;
use crate::vk::ffi::pass::Units;

const SLOT: u32 = 32;
const OWN: std::ops::Range<u64> = SPILL..VERTEX + 0x1000;
pub(super) const SPILL: u64 = 0x1000;
pub(super) const VERTEX: u64 = 0x2000;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Wants {
    Constants,
    Read,
    Written,
}

#[derive(Clone, Copy)]
struct Kept {
    slot: u32,
    kind: Wants,
}

pub(super) struct Table {
    user: u8,
    slots: Box<[u32]>,
    kinds: Box<[Wants]>,
}

impl Table {
    pub(super) fn slots(&self) -> &[u32] {
        &self.slots
    }

    pub(super) fn written(&self) -> impl Iterator<Item = bool> + '_ {
        self.kinds.iter().map(|&kind| kind == Wants::Written)
    }
}

type Row = [u8; 32];

enum Got {
    Nothing,
    Lost,
    Held(u64, Arc<[Row]>),
    Asked(u64, usize),
}

#[derive(Default)]
struct Asked {
    at: Vec<u64>,
    rows: Vec<Row>,
    lost: Vec<bool>,
    values: Vec<Option<u32>>,
}

const SEEN: usize = 256;

pub(super) struct Seen(Box<[u64; SEEN]>);

impl Default for Seen {
    fn default() -> Self {
        Self(Box::new([0; SEEN]))
    }
}

impl Seen {
    pub(super) fn clear(&mut self) {
        self.0.fill(0);
    }

    fn again(&mut self, table: &Arc<Table>, base: u64, units: Units) -> bool {
        const MIX: u64 = 0x9e37_79b9_7f4a_7c15;
        let key = ((Arc::as_ptr(table).addr() as u64 ^ u64::from(units.0) << 48).wrapping_mul(MIX) ^ base).wrapping_mul(MIX) | 1;
        std::mem::replace(&mut self.0[(key >> 56) as usize % SEEN], key) == key
    }
}

#[derive(Default)]
pub(super) struct Stage {
    tables: Box<[Arc<Table>]>,
    written: Box<[Arc<Table>]>,
    indexed: Box<[(Load, bool)]>,
    pointers: Box<[(u8, u32, u32)]>,
    far: Box<[Touch]>,
    recipe: Recipe,
    rays: bool,
    constants: bool,
    unnamed_constants: bool,
    unnamed_reads: bool,
    unnamed_writes: bool,
    flattens: bool,
    pub flat_writes: bool,
    pub writes: bool,
    pub words: u64,
    pub code: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Side {
    Compute,
    Low,
    Pixel,
    Other,
}

pub(super) struct Part {
    pub side: Side,
    pub first: u8,
    pub stage: Arc<Stage>,
}

pub(super) struct Reach {
    pub family: Family,
    pub parts: Box<[Part]>,
}

#[derive(Default)]
pub(super) struct Cell {
    asked: AtomicBool,
    found: OnceLock<Arc<Reach>>,
}

impl Cell {
    pub(super) fn get(self: &Arc<Self>, shaders: impl FnOnce() -> Shaders) -> Option<&Arc<Reach>> {
        if let Some(found) = self.found.get() {
            return Some(found);
        }
        if !self.asked.load(Relaxed) && !self.asked.swap(true, Relaxed) {
            let (cell, shaders) = (Arc::clone(self), shaders());
            super::compiler::scan_reach(move || {
                let _ = cell.found.set(Arc::new(Reach::of(&shaders)));
            });
        }
        None
    }
}

impl Reach {
    fn of(shaders: &Shaders) -> Self {
        let family = |program: u32, draw: bool| {
            pengvin_core::gpu::nvidia::pass(super::pass_time::pass_of(program, draw, None))
        };
        match shaders {
            Shaders::Compute(program) => Self {
                family: family(program.code.program_id(), false),
                parts: Box::new([Part { side: Side::Compute, first: 0, stage: Arc::clone(program.code.stage(program.wave64)) }]),
            },
            Shaders::Graphics(stages) => {
                let named = stages.iter().find(|(stage, ..)| *stage == HwStage::Ps).or(stages.first());
                Self {
                    family: named.map_or(Family::Other, |(_, code, _)| family(code.program_id(), true)),
                    parts: stages
                        .iter()
                        .map(|(stage, code, opts)| {
                            let (side, first) = match stage {
                                HwStage::Ps => (Side::Pixel, 0),
                                HwStage::Ms | HwStage::Gs => (Side::Low, if opts.ngg_es_verts != 0 { 8 } else { 0 }),
                                HwStage::Vs => (Side::Low, 0),
                                _ => (Side::Other, 0),
                            };
                            Part { side, first, stage: Arc::clone(code.stage(opts.wave64)) }
                        })
                        .collect(),
                }
            }
        }
    }
}

fn tables(kept: &[(u8, Kept)]) -> Box<[Arc<Table>]> {
    kept.chunk_by(|a, b| a.0 == b.0)
        .map(|of| {
            Arc::new(Table {
                user: of[0].0,
                slots: of.iter().map(|(_, kept)| kept.slot).collect(),
                kinds: of.iter().map(|(_, kept)| kept.kind).collect(),
            })
        })
        .collect()
}

impl Stage {
    pub(super) fn of(code: &[u8], wave64: bool) -> Self {
        let Touches { found, recipe, flattens, flat_writes } = touches(code, wave64);
        let mut stage = Self { words: recipe.users(), code: code.len() as u32, recipe, flattens, flat_writes, ..Self::default() };
        let mut slots: Vec<(u8, Kept)> = Vec::new();
        let mut indexed: Vec<(Load, bool)> = Vec::new();
        let mut pointers = Vec::new();
        let mut far = Vec::new();
        for touch in found {
            let Touch { at, what, write } = touch;
            stage.writes |= write;
            if what == What::Rays {
                stage.rays = true;
                continue;
            }
            match at {
                At::Slot(load) => {
                    let slot = load.offset & !(SLOT - 1);
                    stage.words |= 1 << load.base.min(63);
                    if let Some(bits) = load.index {
                        stage.words |= 1 << bits.user.min(63);
                        let load = Load { offset: slot, ..load };
                        match indexed.iter_mut().find(|(held, _)| *held == load) {
                            Some((_, held)) => *held |= write,
                            None => indexed.push((load, write)),
                        }
                    } else {
                        let kind = match what {
                            _ if write => Wants::Written,
                            What::Constants => Wants::Constants,
                            _ => Wants::Read,
                        };
                        stage.constants |= kind == Wants::Constants;
                        slots.push((load.base, Kept { slot, kind }));
                    }
                }
                At::Pointer { user, from, bytes } => {
                    stage.words |= 3 << user.min(62);
                    stage.constants = true;
                    pointers.push((user, from, bytes));
                }
                At::Unknown => match what {
                    _ if write => stage.unnamed_writes = true,
                    What::Constants => stage.unnamed_constants = true,
                    _ => stage.unnamed_reads = true,
                },
                At::Far(_) | At::Words(_) | At::Memory { .. } => far.push(touch),
            }
        }
        slots.sort_unstable_by_key(|(user, kept)| (*user, kept.slot));
        slots.dedup_by(|next, held| {
            let same = (next.0, next.1.slot) == (held.0, held.1.slot);
            if same {
                held.1.kind = held.1.kind.max(next.1.kind);
            }
            same
        });
        stage.tables = tables(&slots);
        slots.retain(|(_, kept)| kept.kind == Wants::Written);
        stage.written = tables(&slots);
        (stage.indexed, stage.pointers, stage.far) = (indexed.into(), pointers.into(), far.into());
        stage
    }

    pub(super) fn rays(&self) -> bool {
        self.rays
    }

    pub(super) fn named(&self) -> impl Iterator<Item = (u8, u32, bool)> + '_ {
        self.tables.iter().flat_map(|table| {
            table.slots.iter().zip(&table.kinds).map(move |(&slot, &kind)| (table.user, slot, kind == Wants::Constants))
        })
    }

    pub(super) fn pointers(&self) -> &[(u8, u32, u32)] {
        &self.pointers
    }

    pub(super) fn hides(&self) -> bool {
        self.flattens || !self.far.is_empty()
    }

    pub(super) fn gather(&self, given: &Given<'_>, units: Units, mut follow: Option<&mut Followed>, mut seen: Option<&mut Seen>, uses: &mut Uses) {
        thread_local! {
            static ASKED: RefCell<Asked> = RefCell::default();
        }
        let compute = follow.is_some();
        let blind = self.unnamed_reads && !compute;
        let user = |at: u8| at.checked_sub(given.first).filter(|&at| at < given.count).and_then(|at| given.user.get(usize::from(at)).copied());
        let name = |uses: &mut Uses, at: u64, row: Row, write: bool| {
            if compute { uses.slot(at, row, units, write) } else { uses.row(row, units, write) }
        };
        let lost = |uses: &mut Uses, what: What, write: bool| {
            if what == What::Constants && !write { uses.constants(units) } else { uses.unnamed(units, write) }
        };
        if self.rays {
            uses.structures(units, false);
        }
        if self.unnamed_reads {
            uses.unnamed(units, false);
        }
        if self.unnamed_writes {
            uses.unnamed(units, true);
        }
        if self.unnamed_constants || blind && self.constants {
            uses.constants(units);
        }
        let tables = if blind { &self.written } else { &self.tables };
        ASKED.with_borrow_mut(|asked| {
            asked.at.clear();
            let got: smallvec::SmallVec<[Got; 8]> = tables
                .iter()
                .map(|table| {
                    let base = match user(table.user).map(|base| u64::from(base & !3)) {
                        Some(0) => return Got::Nothing,
                        Some(base) => base,
                        None => return Got::Lost,
                    };
                    if let Some(rows) = follow.as_deref().and_then(|follow| follow.table(table, base)) {
                        return Got::Held(base, rows);
                    }
                    if seen.as_deref_mut().is_some_and(|seen| seen.again(table, base, units)) {
                        return Got::Nothing;
                    }
                    let from = asked.at.len();
                    asked.at.extend(table.slots.iter().map(|&slot| base + u64::from(slot)));
                    Got::Asked(base, from)
                })
                .collect();
            let indexed: smallvec::SmallVec<[(usize, bool); 8]> = self
                .indexed
                .iter()
                .filter(|(_, write)| *write || !blind)
                .map(|(load, write)| {
                    let from = load.at(user).map_or(usize::MAX, |at| {
                        asked.at.push(at & !3);
                        asked.at.len() - 1
                    });
                    (from, *write)
                })
                .collect();
            self.follow(given, &user, follow.as_deref_mut(), asked);
            for (table, got) in tables.iter().zip(got) {
                let (base, rows) = match got {
                    Got::Nothing => continue,
                    Got::Held(base, rows) => (base, Some(rows)),
                    Got::Lost => (0, None),
                    Got::Asked(base, from) => {
                        let held = from..from + table.slots.len();
                        let rows = &asked.rows[held.clone()];
                        if asked.lost[held].contains(&true) {
                            (base, None)
                        } else if let Some(follow) = follow.as_deref_mut() {
                            (base, Some(follow.keep(table, base, rows)))
                        } else {
                            for (&row, &kind) in rows.iter().zip(&table.kinds) {
                                self.tabled(uses, row, kind, units);
                            }
                            continue;
                        }
                    }
                };
                match rows {
                    Some(words) => {
                        for (&row, &kind) in words.iter().zip(&table.kinds) {
                            self.tabled(uses, row, kind, units);
                        }
                        if compute {
                            uses.tables.push(Rows { base, of: Arc::clone(table), words });
                        }
                    }
                    None => {
                        for &kind in &table.kinds {
                            lost(uses, if kind == Wants::Constants { What::Constants } else { What::Buffer }, kind == Wants::Written);
                        }
                    }
                }
            }
            for (from, write) in indexed {
                let row = asked.rows.get(from).filter(|_| !asked.lost[from]).copied();
                if row.and_then(|row| name(uses, asked.at[from], row, write)).is_none() {
                    uses.unnamed(units, write);
                }
            }
            if !blind {
                for &(at, from, bytes) in &self.pointers {
                    let words = at.checked_add(1).and_then(|high| Some((user(at)?, user(high)?)));
                    match words.map(|(low, high)| u64::from(low & !3) | u64::from(high & 0xffff) << 32) {
                        Some(0) => {}
                        Some(va) if OWN.contains(&va) => {}
                        Some(va) => uses.add(va + u64::from(from), u64::from(bytes), units, false),
                        None => uses.constants(units),
                    }
                }
            }
            if self.far.is_empty() {
                return;
            }
            self.recipe.run(user, |at| given.own(at).or_else(|| follow.as_deref_mut()?.read(at)), &mut asked.values);
            asked.at.clear();
            for touch in &self.far {
                if let At::Far(at) = &touch.at
                    && (touch.write || !blind)
                    && let Some(at) = at.at(&asked.values).filter(|at| !OWN.contains(at))
                {
                    asked.at.push(at);
                }
            }
            crumbs::peek_rows(&asked.at, &mut asked.rows, &mut asked.lost);
            let mut rows = asked.at.iter().zip(&asked.rows).zip(&asked.lost);
            for &Touch { at, what, write } in &self.far {
                let hidden = blind && !write;
                let found = match at {
                    At::Far(at) => match at.at(&asked.values) {
                        Some(at) if OWN.contains(&at) => given.own_row(at).and_then(|row| uses.row(row, units, write)),
                        _ if hidden => continue,
                        Some(_) => rows.next().filter(|(_, lost)| !**lost).and_then(|((&at, &row), _)| name(uses, at, row, write)),
                        None => None,
                    },
                    _ if hidden => continue,
                    At::Words(words) => words
                        .iter()
                        .map(|&at| asked.values.get(usize::from(at)).copied().flatten())
                        .collect::<Option<smallvec::SmallVec<[u32; 4]>>>()
                        .and_then(|words| uses.row(padded(&words), units, write)),
                    At::Memory { at, bytes } => at.at(&asked.values).map(|at| {
                        if !OWN.contains(&at) {
                            uses.add(at, u64::from(bytes), units, false);
                        }
                    }),
                    _ => None,
                };
                if found.is_none() {
                    lost(uses, what, write);
                }
            }
        });
    }

    fn tabled(&self, uses: &mut Uses, row: Row, kind: Wants, units: Units) {
        let write = kind == Wants::Written;
        if uses.row(row, units, write).is_none() {
            if kind == Wants::Constants { uses.constants(units) } else { uses.unnamed(units, write) }
        }
    }

    fn follow(&self, given: &Given<'_>, user: &impl Fn(u8) -> Option<u32>, follow: Option<&mut Followed>, asked: &mut Asked) {
        let mut clock = sends::Clock::start();
        let own = asked.at.len();
        sends::count(Note::TableSlots, own as u64);
        let Some(follow) = follow.filter(|_| !self.far.is_empty()) else {
            crumbs::peek_rows(&asked.at, &mut asked.rows, &mut asked.lost);
            clock.lap(Note::TableNs);
            return;
        };
        follow.asked.clear();
        self.recipe.run(user, |at| given.own(at).or_else(|| follow.ask(at)), &mut asked.values);
        asked.at.extend_from_slice(&follow.asked);
        follow.timed(|| crumbs::peek_rows(&asked.at, &mut asked.rows, &mut asked.lost));
        follow.learn(&asked.rows[own..], &asked.lost[own..]);
        clock.lap(Note::TableNs);
        let (mut rows, mut lost) = (Vec::new(), Vec::new());
        for _ in 0..DEEPEST {
            self.recipe.run(user, |at| given.own(at).or_else(|| follow.ask(at)), &mut asked.values);
            if follow.asked.is_empty() {
                break;
            }
            sends::count(Note::Words, follow.asked.len() as u64);
            let at = std::mem::take(&mut follow.asked);
            follow.timed(|| crumbs::peek_rows(&at, &mut rows, &mut lost));
            follow.asked = at;
            follow.learn(&rows, &lost);
        }
        clock.lap(Note::WordNs);
    }
}

fn padded(words: &[u32]) -> [u8; 32] {
    let mut row = [0; 32];
    for (to, word) in row.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *to = word.to_le_bytes();
    }
    row
}

pub(super) struct Given<'a> {
    pub user: [u32; 32],
    pub first: u8,
    pub count: u8,
    pub spill: &'a [u32],
    pub heaps: &'a [u32],
    pub vertex: &'a [[u32; 4]],
}

impl Given<'_> {
    fn own(&self, at: u64) -> Option<u32> {
        if at >= VERTEX {
            let word = at.checked_sub(VERTEX)? as usize / 4;
            return self.vertex.get(word / 4).map(|words| words[word & 3]);
        }
        let word = at.checked_sub(SPILL)? as usize / 4;
        self.spill.get(word).or_else(|| self.heaps.get(word - self.spill.len())).copied()
    }

    fn own_row(&self, at: u64) -> Option<[u8; 32]> {
        let words: smallvec::SmallVec<[u32; 4]> = (0..4).map(|k| self.own(at + 4 * k)).collect::<Option<_>>()?;
        Some(padded(&words))
    }
}

const DEEPEST: usize = 6;
const SLOW_TICKS: u64 = 16 << 10;
static ASKED: AtomicU64 = AtomicU64::new(0);
static TICKS: AtomicU64 = AtomicU64::new(0);
static STOPPED: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
pub(super) struct Followed {
    tables: FastMap<(usize, u64), (Arc<Table>, Arc<[Row]>)>,
    lines: FastMap<u64, Option<Row>>,
    words: FastMap<u64, u32>,
    asked: Vec<u64>,
    told: Told,
    ticket: u32,
}

impl Followed {
    pub(super) fn take(&mut self) -> Told {
        self.tables.clear();
        self.lines.clear();
        self.words.clear();
        self.ticket = 0;
        std::mem::take(&mut self.told)
    }

    pub(super) fn open(&mut self) -> u32 {
        self.ticket += 1;
        self.ticket
    }

    pub(super) fn retell(&mut self, from: u32, to: u32) {
        self.told.by.iter_mut().rev().take_while(|(_, ticket)| *ticket == from).for_each(|(_, ticket)| *ticket = to);
    }

    fn table(&self, table: &Arc<Table>, base: u64) -> Option<Arc<[Row]>> {
        self.tables.get(&(Arc::as_ptr(table).addr(), base)).map(|(_, rows)| Arc::clone(rows))
    }

    fn keep(&mut self, table: &Arc<Table>, base: u64, rows: &[Row]) -> Arc<[Row]> {
        let rows: Arc<[Row]> = rows.into();
        self.tables.insert((Arc::as_ptr(table).addr(), base), (Arc::clone(table), Arc::clone(&rows)));
        rows
    }

    fn word(&self, at: u64) -> Option<Option<u32>> {
        let line = self.lines.get(&(at >> 5))?;
        let from = (at & 31) as usize;
        Some(line.and_then(|line| Some(u32::from_le_bytes(line.get(from..from + 4)?.try_into().ok()?))))
    }

    fn ask(&mut self, at: u64) -> Option<u32> {
        if let Some(word) = self.word(at) {
            return word.filter(|_| !made_lately(at));
        }
        if !STOPPED.load(Relaxed) && !made_lately(at) {
            for line in [at & !63, at & !63 | 32] {
                if !self.asked.contains(&line) {
                    self.asked.push(line);
                }
            }
        }
        None
    }

    fn learn(&mut self, rows: &[Row], lost: &[bool]) {
        for ((&at, &row), &lost) in self.asked.iter().zip(rows).zip(lost) {
            self.lines.insert(at >> 5, (!lost).then_some(row));
        }
        self.asked.clear();
    }

    fn timed(&self, read: impl FnOnce()) {
        if self.asked.is_empty() {
            return read();
        }
        let began = unsafe { std::arch::x86_64::_rdtsc() };
        read();
        let took = unsafe { std::arch::x86_64::_rdtsc() }.wrapping_sub(began).min(1 << 20);
        let (asked, ticks) = (ASKED.fetch_add(1, Relaxed) + 1, TICKS.fetch_add(took, Relaxed) + took);
        if asked == 4096 {
            if ticks / asked > SLOW_TICKS && !STOPPED.swap(true, Relaxed) {
                tracing::info!(ticks = ticks / asked, "the title's constants are slow to read from here: what they name is left to its barriers");
            }
            ASKED.store(0, Relaxed);
            TICKS.store(0, Relaxed);
        }
    }

    fn read(&mut self, at: u64) -> Option<u32> {
        if let Some(&word) = self.words.get(&at) {
            self.told.by.push((word, self.ticket));
            return Some(self.told.words[word as usize].1);
        }
        let value = self.word(at)?.filter(|_| !made_lately(at))?;
        let word = self.told.words.len() as u32;
        self.words.insert(at, word);
        self.told.words.push((at, value));
        self.told.by.push((word, self.ticket));
        Some(value)
    }
}
