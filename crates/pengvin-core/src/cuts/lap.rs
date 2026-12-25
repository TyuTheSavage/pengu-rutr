use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use pengvin_probe::facts::{Piece, PieceUse, TurnKind};
use serde::{Deserialize, Serialize};

use super::{HELD, NAMES, live, names_it, set_live};
use crate::bench_stats::Segment;

const BLOCK: u64 = 12;
const BLOCKS: u64 = 5;
const ORDER: [TurnKind; 8] = [
    TurnKind::Clean,
    TurnKind::Pieces,
    TurnKind::Pieces,
    TurnKind::Recorded,
    TurnKind::Clean,
    TurnKind::Pieces,
    TurnKind::Clean,
    TurnKind::Pieces,
];
const REHEARSAL: std::ops::Range<u64> = 8..10;
const ONE_IN: usize = 3;
const STRANGERS: u64 = 1 << 32;

const IDLE: u8 = 0;
const WARMING: u8 = 1;
const MEASURING: u8 = 2;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Lap {
    pub pieces: Option<Vec<String>>,
}

struct Turns {
    pieces: Vec<u32>,
    rest: u128,
    began: Option<u64>,
    warmed: u64,
    block: Option<u64>,
    pool: Vec<usize>,
    seed: u64,
}

static LAP: OnceLock<Lap> = OnceLock::new();
static PHASE: AtomicU8 = AtomicU8::new(IDLE);
static TURNS: Mutex<Option<Turns>> = Mutex::new(None);

pub fn plan(lap: Lap) {
    let _ = LAP.set(lap);
}

pub fn flying(segment: Option<Segment>) {
    let phase = match segment {
        Some(Segment::Warmup) => WARMING,
        Some(Segment::Measured) => MEASURING,
        Some(Segment::Cooldown) | None => IDLE,
    };
    PHASE.store(phase, Ordering::Release);
}

pub(super) fn present(frame: u64) -> bool {
    let Some(lap) = LAP.get() else {
        return false;
    };
    let mut slot = TURNS.lock().unwrap_or_else(|e| e.into_inner());
    match (PHASE.load(Ordering::Acquire), slot.as_mut()) {
        (IDLE, None) => return false,
        (IDLE, Some(_)) => {
            if let Some(turns) = slot.take() {
                turns.end(frame);
            }
        }
        (_, None) => *slot = Some(Turns::new(lap, frame)),
        (WARMING, Some(turns)) => turns.rehearse(frame),
        (_, Some(turns)) => turns.step(frame),
    }
    true
}

fn used(lap: &Lap, name: &str, bit: u32, held: u128, live: u128) -> PieceUse {
    if held >> bit & 1 != 0 {
        PieceUse::Held
    } else if live >> bit & 1 == 0 {
        PieceUse::Off
    } else if lap.pieces.as_ref().is_some_and(|asked| !asked.iter().any(|asked| names_it(asked, name))) {
        PieceUse::Left
    } else {
        PieceUse::Turns
    }
}

fn tell(id: u64, name: &str, used: PieceUse) {
    pengvin_probe::name(u32::from(Piece::CODE), id, name);
    pengvin_probe::emit!(Piece { id, used });
}

impl Turns {
    fn new(lap: &Lap, frame: u64) -> Self {
        let names = NAMES.lock().unwrap().clone();
        let (held, rest) = (HELD.lock().unwrap().bits, live());
        let mut pieces = Vec::new();
        for &(name, bit) in &names {
            let used = used(lap, name, bit, held, rest);
            tell(u64::from(bit), name, used);
            if used == PieceUse::Turns {
                pieces.push(bit);
            }
        }
        let strangers = lap.pieces.iter().flatten().filter(|asked| asked.as_str() != "none" && !names.iter().any(|(name, _)| names_it(asked, name)));
        for (at, asked) in strangers.enumerate() {
            tracing::warn!(piece = asked, "no piece of this run has that name");
            tell(STRANGERS + at as u64, asked, PieceUse::Unknown);
        }
        tracing::info!(pieces = pieces.len(), "the lap's pieces take turns");
        Self { pieces, rest, began: None, warmed: frame / BLOCK, block: None, pool: Vec::new(), seed: 0x2545_f491_4f6c_dd1d }
    }

    fn rehearse(&mut self, frame: u64) {
        let block = frame / BLOCK;
        if self.block.replace(block) == Some(block) {
            return;
        }
        let all: Vec<usize> = (0..self.pieces.len()).collect();
        self.drop_pieces(if REHEARSAL.contains(&(block - self.warmed)) { &all } else { &[] });
    }

    fn step(&mut self, frame: u64) {
        let block = frame / BLOCK;
        let first = self.began.unwrap_or(block);
        if self.began.replace(first).is_some() && self.block == Some(block) {
            return;
        }
        self.block = Some(block);
        let kind = match ORDER[((block - first) / BLOCKS) as usize % ORDER.len()] {
            TurnKind::Pieces if self.pieces.is_empty() => TurnKind::Clean,
            kind => kind,
        };
        let off = if kind == TurnKind::Pieces { self.draw() } else { Vec::new() };
        self.drop_pieces(&off);
        pengvin_probe::heavy(kind == TurnKind::Recorded);
        let off: Vec<u64> = off.iter().map(|&at| u64::from(self.pieces[at])).collect();
        pengvin_probe::emit!(Turn { kind, frame }, &off);
    }

    fn end(self, frame: u64) {
        set_live(self.rest);
        pengvin_probe::heavy(false);
        if self.began.is_some() {
            pengvin_probe::emit!(Turn { kind: TurnKind::Over, frame }, &[0u64; 0]);
        }
    }

    fn drop_pieces(&self, off: &[usize]) {
        set_live(off.iter().fold(self.rest, |live, &at| live & !(1 << self.pieces[at])));
    }

    fn random(&mut self) -> u64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.seed
    }

    fn draw(&mut self) -> Vec<usize> {
        let share = self.pieces.len().div_ceil(ONE_IN);
        let (mut off, mut again) = (Vec::with_capacity(share), Vec::new());
        while off.len() < share {
            let Some(piece) = self.pool.pop() else {
                self.pool.extend(0..self.pieces.len());
                for last in (1..self.pool.len()).rev() {
                    let other = (self.random() % (last as u64 + 1)) as usize;
                    self.pool.swap(last, other);
                }
                continue;
            };
            if off.contains(&piece) { again.push(piece) } else { off.push(piece) }
        }
        self.pool.append(&mut again);
        off
    }
}
