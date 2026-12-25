use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

use cac_core::{Appearance, Catalog, Outfit, Piece, SaveWait, ShowOutcome, TryOn, TryOnCommand, TryOnInput};
use cac_ui::backend::{Backend, Controls, ControlsApi, View};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    Show { item: u32, style: u32 },
    Clear(Option<u32>),
    Keep { item: u32, style: u32, combine: bool },
    Remove(u32),
    Undo,
    Redo,
    Reset,
    Worn,
    Refresh,
    PreviewOff(Option<u32>),
    KindChange(Vec<u32>, Vec<(u32, u32)>),
    ApplyLook(Vec<u32>, Vec<(u32, u32)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    Shown,
    Kept,
    Refused,
    Off,
    Clean,
    Replaced,
    Stale,
}

impl Seen {
    pub fn finished_keep(self) -> Option<bool> {
        match self {
            Seen::Kept => Some(true),
            Seen::Refused | Seen::Replaced | Seen::Stale => Some(false),
            _ => None,
        }
    }

    fn outcome(self) -> ShowOutcome {
        match self {
            Seen::Shown | Seen::Kept | Seen::Off => ShowOutcome::Applied,
            Seen::Clean => ShowOutcome::Clean,
            Seen::Refused => ShowOutcome::Failed,
            Seen::Replaced | Seen::Stale => ShowOutcome::Cancelled,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ask {
    pub id: u32,
    pub epoch: u32,
    pub op: Op,
}

const ASKS_MAX: usize = 64;
const SEEN_MAX: usize = 256;

pub use crate::player_wear::session;
static NEXT: AtomicU32 = AtomicU32::new(1);
static PICK: AtomicU64 = AtomicU64::new(0);
static REBASE: AtomicBool = AtomicBool::new(false);
static ASKS: Mutex<Vec<Ask>> = Mutex::new(Vec::new());
static SEEN: Mutex<VecDeque<(u32, Seen)>> = Mutex::new(VecDeque::new());

pub fn ask(op: Op) -> u32 {
    ask_in(session(), op)
}

pub fn ask_in(epoch: u32, op: Op) -> u32 {
    let id = NEXT.fetch_add(1, SeqCst).max(1);
    if let Op::Show { item, .. } | Op::Keep { item, .. } = op {
        PICK.store((u64::from(id) << 32) | u64::from(item), SeqCst);
    }
    let mut q = ASKS.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() < ASKS_MAX {
        q.push(Ask { id, epoch, op });
    } else {
        drop(q);
        tell(&[(id, Seen::Stale)]);
    }
    id
}

pub fn refresh() {
    ask(Op::Refresh);
}

pub fn rebase() {
    REBASE.store(true, SeqCst);
}

pub fn picked() -> Option<u32> {
    Some(PICK.load(SeqCst) as u32).filter(|i| *i != 0)
}

pub fn forget_pick() {
    PICK.fetch_and(!u64::from(u32::MAX), SeqCst);
}

pub fn pick_word() -> u64 {
    PICK.load(SeqCst)
}

pub fn take_rebase() -> bool {
    REBASE.swap(false, SeqCst)
}

pub fn take_asks() -> Vec<Ask> {
    ASKS.try_lock().map(|mut q| std::mem::take(&mut *q)).unwrap_or_default()
}

pub fn tell(seen: &[(u32, Seen)]) {
    if seen.is_empty() {
        return;
    }
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    s.extend(seen.iter().copied());
    while s.len() > SEEN_MAX {
        s.pop_front();
    }
}

pub fn take_seen(mine: impl Fn(u32) -> bool) -> Vec<(u32, Seen)> {
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    s.retain(|&(id, seen)| {
        let take = mine(id);
        if take {
            out.push((id, seen));
        }
        !take
    });
    out
}

const WARM_PACKS: [u32; 4] = [0x1a63_cd8e, 0xed18_ae9d, 0x6515_cecd, 0xae55_c064];

pub struct TitleBackend {
    controls: Box<dyn ControlsApi>,
    session: TryOn,
    epoch: u32,
    flights: Vec<(u32, u64)>,
    shown: u32,
    hover: Option<(Piece, u32)>,
    style: Option<(u32, Option<u32>)>,
    now: u64,
}

impl TitleBackend {
    pub fn new(catalog: Arc<Catalog>, controls: Box<dyn ControlsApi>) -> TitleBackend {
        let session = TryOn::new(catalog, Appearance::new()).for_host(0);
        TitleBackend { controls, session, epoch: 0, flights: Vec::new(), shown: 0, hover: None, style: None, now: 0 }
    }

    fn renew(&mut self, epoch: u32) {
        let mut look = Appearance::new();
        if let Some(pieces) = crate::player_wear::published_pairs(epoch) {
            look.outfit = Outfit::from_pieces(pieces);
        }
        self.session = TryOn::new(self.session.catalog().clone(), look).for_host(0);
        self.epoch = epoch;
        self.flights.clear();
        self.shown = 0;
        if let Some((p, _)) = self.hover.filter(|_| epoch != 0) {
            self.feed(TryOnInput::Hover(p));
        }
    }

    fn feed(&mut self, input: TryOnInput) {
        let c = self.session.input(input, self.now);
        self.run(c);
        let c = self.session.tick(self.now);
        self.run(c);
    }

    fn run(&mut self, cmds: Vec<TryOnCommand>) {
        for c in cmds {
            let TryOnCommand::Show { generation, look } = c else { continue };
            let op = match self.session.preview_piece() {
                Some(p) if look != *self.session.committed() => Op::Show { item: p.item, style: self.hover.filter(|(h, _)| *h == p).map_or(0, |(_, s)| s) },
                _ => Op::Clear(Some(self.shown)),
            };
            let show = matches!(op, Op::Show { .. });
            let id = ask_in(self.epoch, op);
            if show {
                self.shown = id;
            }
            self.flights.push((id, generation));
        }
    }
}

impl Backend for TitleBackend {
    fn catalog(&self) -> &Arc<Catalog> {
        self.session.catalog()
    }

    fn view(&self) -> View {
        let actual = crate::player_wear::published_pairs(self.epoch);
        View {
            status: self.session.status(),
            preview: self.session.preview_piece(),
            committed: self.session.committed().clone(),
            safe_to_save: self.session.safe_to_save() && actual.as_deref() == Some(self.session.committed().outfit.pieces()),
            actual: actual.unwrap_or_default(),
        }
    }

    fn send(&mut self, input: TryOnInput) {
        match &input {
            TryOnInput::Hover(p) => {
                match cac_core::mat_override::preset_pairs(p.item) {
                    Some(pairs) => crate::pack_hold::note_hover_many(pairs.into_iter().map(|(it, _)| it)),
                    None => crate::pack_hold::note_hover(p.item),
                }
                let style = self.style.take().filter(|(i, _)| *i == p.item).and_then(|(_, v)| v).unwrap_or(0);
                self.hover = Some((*p, style));
            }
            TryOnInput::HoverEnd | TryOnInput::Discard | TryOnInput::Interrupt(_) => self.hover = None,
            _ => {}
        }
        if self.epoch != 0 {
            self.feed(input);
        }
    }

    fn style_hint(&mut self, item: u32, chosen: Option<u32>) {
        self.style = Some((item, chosen));
    }

    fn set_committed(&mut self, look: Appearance) {
        crate::pack_hold::note_look(look.outfit.pieces().iter().map(|p| p.item).chain(WARM_PACKS));
        if self.epoch == 0 {
            self.session = TryOn::new(self.session.catalog().clone(), look).for_host(0);
        } else {
            let c = self.session.set_committed(look);
            self.run(c);
        }
    }

    fn try_save(&mut self) -> Result<Appearance, SaveWait> {
        let worn = crate::player_wear::published_pairs(self.epoch).ok_or(SaveWait::NotReady)?;
        let (gate, c) = self.session.request_save(&worn, self.now);
        self.run(c);
        gate
    }

    fn advance(&mut self, dt_ms: u32) {
        self.now += u64::from(dt_ms);
        let epoch = session();
        if epoch != self.epoch {
            self.renew(epoch);
        }
        for (id, seen) in take_seen(|id| self.flights.iter().any(|f| f.0 == id)) {
            let Some(i) = self.flights.iter().position(|f| f.0 == id) else { continue };
            let generation = self.flights.swap_remove(i).1;
            let c = self.session.completed(generation, seen.outcome(), self.now);
            self.run(c);
        }
        let c = self.session.tick(self.now);
        self.run(c);
    }

    fn controls(&self) -> Controls {
        self.controls.read()
    }

    fn controls_mut(&mut self) -> &mut dyn ControlsApi {
        &mut *self.controls
    }
}
