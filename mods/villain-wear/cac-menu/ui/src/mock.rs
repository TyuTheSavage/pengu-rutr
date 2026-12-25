use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use cac_core::{Appearance, Catalog, Gender, Outfit, Piece, SaveWait, ShowOutcome, TryOn, TryOnCommand, TryOnInput};

use crate::backend::{Backend, CommitInfo, Controls, ControlsApi, FrameWork, HookState, View, WardrobeMode, LOOKS};

const TICK_MS: u32 = 16;

const QUEUE: usize = 64;

enum Change {
    Load(Piece),
    Wear(Piece),
    TakeOff(u32),
    Settle,
}

struct Dressing {
    changes: VecDeque<Change>,
    next: u64,
    deadline: u64,
    visible: bool,
    outcome: ShowOutcome,
}

enum Request {
    Queued(Appearance),
    Dressing(Dressing),
    Cancelled,
}

impl Request {
    fn cancel(&mut self) {
        if !matches!(self, Self::Dressing(job) if job.visible) {
            *self = Self::Cancelled;
        }
    }
}

/// The look controls in memory (the prototype and the tests).
pub struct MockControls {
    pub state: Controls,
    pub fail_put_on: Option<String>,
}

impl MockControls {
    pub fn new() -> MockControls {
        MockControls {
            state: Controls {
                mod_on: true,
                look: 13,
                look_count: LOOKS,
                wardrobe: WardrobeMode::Off,
                saved_pieces: 0,
                commit: Some(CommitInfo { pieces: 41, body_added: 14, left_out: 2, acted: 6, left_alone: 190 }),
                hooks: HookState::Placed,
                frame_work: FrameWork::Off,
            },
            fail_put_on: None,
        }
    }
}

impl Default for MockControls {
    fn default() -> Self {
        MockControls::new()
    }
}

impl ControlsApi for MockControls {
    fn read(&self) -> Controls {
        self.state.clone()
    }
    fn set_mod_on(&mut self, on: bool) {
        self.state.mod_on = on;
    }
    fn set_look(&mut self, look: usize) -> bool {
        let cap = self.state.look_count.max(1);
        self.state.look = look.min(cap - 1);
        false
    }
    fn set_wardrobe(&mut self, mode: WardrobeMode) {
        self.state.wardrobe = mode;
    }
    fn save_outfit(&mut self) -> Result<usize, String> {
        self.state.saved_pieces = self.state.commit.as_ref().map_or(0, |c| c.pieces);
        if self.state.saved_pieces == 0 {
            return Err("Nothing to save yet: change something in the title's wardrobe first".into());
        }
        Ok(self.state.saved_pieces)
    }
    fn clear_outfit(&mut self) {
        self.state.saved_pieces = 0;
    }
    fn put_on_now(&mut self) -> Result<(), String> {
        if let Some(e) = &self.fail_put_on {
            return Err(e.clone());
        }
        if self.state.frame_work != FrameWork::On {
            return Err("Not available yet: it needs the in-title thread test".into());
        }
        if self.state.saved_pieces == 0 {
            return Err("No outfit is saved".into());
        }
        Ok(())
    }
}

pub struct MockBackend {
    controls: Box<dyn ControlsApi>,
    session: TryOn,
    jobs: VecDeque<(u64, Request)>,
    prefetch: VecDeque<Piece>,
    worn: Vec<Piece>,
    arrivals: Vec<(Piece, u64)>,
    ready_at: HashMap<Piece, u64>,
    clock: u64,
    body: Gender,
    pub slow: bool,
    acc_ms: u32,
}

/// Item ids that stand for body and base pieces: worn, never in the catalog, never removable.
pub const BASE_PIECES: [u32; 3] = [0xB0D1_0001, 0xB0D1_0002, 0xB0D1_0003];

impl MockBackend {
    /// `start` are catalog items the character wears at the start, in addition to the base pieces.
    pub fn new(catalog: Arc<Catalog>, start: &[u32], body: Gender) -> MockBackend {
        let mut pieces: Vec<Piece> = BASE_PIECES.iter().map(|&i| Piece::new(i)).collect();
        pieces.extend(start.iter().map(|&i| Piece::new(i)));
        let mut look = Appearance::new();
        look.outfit = Outfit::from_pieces(pieces.iter().copied());
        MockBackend {
            controls: Box::new(MockControls::new()),
            session: TryOn::new(catalog, look),
            jobs: VecDeque::new(),
            prefetch: VecDeque::new(),
            ready_at: pieces.iter().map(|p| (*p, 0)).collect(),
            arrivals: Vec::new(),
            worn: pieces,
            body,
            clock: 0,
            slow: true,
            acc_ms: 0,
        }
    }

    /// Replaces the look controls (the DLL passes its own).
    pub fn with_controls(mut self, controls: Box<dyn ControlsApi>) -> MockBackend {
        self.controls = controls;
        self
    }

    fn load_frames(&self, p: Piece) -> u64 {
        if !self.slow {
            return 2;
        }
        // 8..70 frames (0.13 s .. 1.1 s), with an occasional cold one near 3 s
        let h = (p.item.wrapping_mul(2654435761) >> 7) % 100;
        if h < 6 {
            180
        } else {
            8 + (h as u64 * 62) / 100
        }
    }

    fn load(&mut self, piece: Piece) -> u64 {
        let at = self.clock + self.load_frames(piece);
        *self.ready_at.entry(piece).or_insert(at)
    }

    fn accept(&mut self, commands: Vec<TryOnCommand>) {
        for command in commands {
            match command {
                TryOnCommand::Show { generation, look } if self.jobs.len() < QUEUE => {
                    self.jobs.push_back((generation, Request::Queued(look)));
                }
                TryOnCommand::Show { generation, .. } => {
                    let more = self.session.refused(generation, self.now());
                    self.accept(more);
                }
                TryOnCommand::Cancel { generation } => {
                    if let Some((_, request)) = self.jobs.iter_mut().find(|(id, _)| *id == generation) {
                        request.cancel();
                    }
                }
                TryOnCommand::Prefetch(pieces) => {
                    self.prefetch.extend(pieces);
                    self.prefetch.drain(..self.prefetch.len().saturating_sub(QUEUE));
                }
            }
        }
    }

    fn plan(&self, look: Appearance) -> Dressing {
        let category = |item| self.session.catalog().get(item).map(|i| i.category.as_str()).filter(|s| !s.is_empty());
        let mut refused = Vec::new();
        let mut wanted = Vec::new();
        for &piece in look.outfit.pieces() {
            if let Some(item) = self.session.catalog().get(piece.item).filter(|i| !i.gender.fits(self.body)) {
                refused.push(item.category.as_str());
            } else {
                wanted.push(piece);
            }
        }
        let mut remove = Vec::new();
        for p in &self.worn {
            if !wanted.contains(p) && !remove.contains(&p.item) && self.session.catalog().get(p.item).is_some()
                && !category(p.item).is_some_and(|c| refused.contains(&c))
            {
                remove.push(p.item);
            }
        }
        let mut add: Vec<_> = wanted.iter().copied().filter(|p| !self.worn.contains(p)).collect();
        add.extend(wanted.into_iter().filter(|p| self.worn.contains(p) && self.worn.iter().any(|w| w.item == p.item && w != p)));
        let mut changes: VecDeque<_> = add.iter().copied().map(Change::Load).collect();
        for piece in add {
            let repack = remove.contains(&piece.item);
            if repack {
                remove.retain(|&id| id != piece.item);
                changes.push_back(Change::TakeOff(piece.item));
            }
            changes.push_back(Change::Wear(piece));
            if let Some(slot) = category(piece.item) {
                changes.extend(remove.extract_if(.., |id| category(*id) == Some(slot)).map(Change::TakeOff));
            }
            if repack {
                changes.push_back(Change::Settle);
            }
        }
        changes.extend(remove.into_iter().map(Change::TakeOff));
        let outcome = if !refused.is_empty() {
            ShowOutcome::Failed
        } else if changes.is_empty() {
            ShowOutcome::Clean
        } else {
            ShowOutcome::Applied
        };
        changes.extend((0..look.sliders().len() + usize::from(look.height_cm.is_some())).map(|_| Change::Settle));
        Dressing { changes, next: self.clock, deadline: self.clock + 6000, visible: false, outcome }
    }

    fn now(&self) -> u64 {
        self.clock * u64::from(TICK_MS)
    }

    fn frame(&mut self) {
        self.clock += 1;
        self.worn.extend(self.arrivals.extract_if(.., |(_, at)| *at <= self.clock).map(|(p, _)| p));
        let commands = self.session.tick(self.now());
        self.accept(commands);
        for _ in 0..2 {
            let Some(piece) = self.prefetch.pop_front() else { break };
            self.load(piece);
        }
        let Some((generation, request)) = self.jobs.pop_front() else { return };
        let mut job = match request {
            Request::Queued(look) => self.plan(look),
            Request::Dressing(job) => job,
            Request::Cancelled => return self.finish(generation, ShowOutcome::Cancelled),
        };
        if job.next <= self.clock {
            let Some(change) = job.changes.pop_front() else { return self.finish(generation, job.outcome) };
            job.visible |= !matches!(change, Change::Load(_));
            job.next = match change {
                Change::Load(piece) => self.load(piece).max(self.clock + 1) + 1,
                Change::TakeOff(id) => {
                    self.worn.retain(|p| p.item != id);
                    self.clock + 2
                }
                Change::Wear(piece) => {
                    self.arrivals.push((piece, self.clock + 4));
                    self.clock + if self.worn.iter().any(|p| p.item == piece.item) { 2 } else { 5 }
                }
                Change::Settle => self.clock + 1,
            };
        }
        if self.clock < job.deadline {
            self.jobs.push_front((generation, Request::Dressing(job)));
        } else {
            self.finish(generation, ShowOutcome::Uncertain);
        }
    }

    fn finish(&mut self, generation: u64, outcome: ShowOutcome) {
        let commands = self.session.completed(generation, outcome, self.now());
        self.accept(commands);
    }
}

impl Backend for MockBackend {
    fn catalog(&self) -> &Arc<Catalog> {
        self.session.catalog()
    }

    fn view(&self) -> View {
        View {
            status: self.session.status(),
            preview: self.session.preview_piece(),
            committed: self.session.committed().clone(),
            actual: self.worn.clone(),
            safe_to_save: self.session.safe_to_save(),
        }
    }

    fn send(&mut self, input: TryOnInput) {
        let commands = self.session.input(input, self.now());
        self.accept(commands);
    }

    fn set_committed(&mut self, look: Appearance) {
        let commands = self.session.set_committed(look);
        self.accept(commands);
    }

    fn try_save(&mut self) -> Result<Appearance, SaveWait> {
        let (gate, commands) = self.session.request_save(&self.worn, self.now());
        self.accept(commands);
        gate
    }

    fn controls(&self) -> Controls {
        self.controls.read()
    }

    fn controls_mut(&mut self) -> &mut dyn ControlsApi {
        &mut *self.controls
    }

    fn advance(&mut self, dt_ms: u32) {
        self.acc_ms += dt_ms.min(250);
        while self.acc_ms >= TICK_MS {
            self.acc_ms -= TICK_MS;
            self.frame();
        }
    }
}
