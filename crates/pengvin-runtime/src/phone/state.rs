//! What the phone's home screen is doing and what PengVIn does about it: plain state, no title
//! memory. The title layer reads the phone, hands what it saw here and carries out the answer.

/// The first tile id of PengVIn's apps; the title's own ids are text hashes far from these.
pub(super) const FIRST_ID: u32 = 0x5056_4101;
/// The most folders.
pub(super) const MAX_FOLDERS: u32 = 8;
/// The tile id of folder 0; the others' follow it.
const FIRST_FOLDER: u32 = FIRST_ID - 0x10;
/// The app id of the window that changes the home screen, which has no tile.
pub(super) const EDIT_ID: u32 = FIRST_ID - 1;
/// The tile id of one made ahead and not in use.
pub(super) const SPARE_ID: u32 = FIRST_ID - 2;
/// The most apps PengVIn adds to the phone.
pub(super) const MAX_APPS: usize = 64;

/// The tile id of folder `number`.
pub(super) fn folder_id(number: u32) -> u32 {
    FIRST_FOLDER + number
}

/// The number of the folder whose tile id is `id`.
pub(super) fn folder_number(id: u32) -> Option<u32> {
    id.checked_sub(FIRST_FOLDER).filter(|&n| n < MAX_FOLDERS)
}

/// Whether app `id` is one of PengVIn's own windows, which show the home round them.
pub(super) fn is_window(id: u32) -> bool {
    id == EDIT_ID || folder_number(id).is_some()
}

/// The home's event kinds and parameters.
pub(super) const FOCUS: u32 = 0x9847_50E7;
pub(super) const FOCUS_LOST: u32 = 0xDA4D_50F6;
pub(super) const SELECT: u32 = 0xB841_988C;
pub(super) const LAUNCH: u32 = 0xE15D_E0A1;
pub(super) const EXIT: u32 = 0xDE4D_21CB;
/// The id of what has none: a row of an app, or a tile of a view that is still being built.
const NO_ID: u32 = 0;

/// The grid list's field in the home.
pub(super) const GRID_FIELD: u64 = 0x28;

/// One record of the home's event queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Event {
    pub kind: u32,
    pub index: u32,
    pub param: u32,
}

/// The home's name pill and Select state: the focused label, its narration, whether the name
/// shows and whether Select opens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Pill(pub [u32; 4]);

impl Pill {
    /// What the pill shows while one of PengVIn's apps has the focus.
    pub(super) fn of(label: u32) -> Self {
        Self([label, label, 1, 1])
    }

    /// The same for an app that cannot be opened now: the title's own words for that.
    pub(super) const LOCKED: Self = Self([0x29A9_13F4, 0xFF45_52BE, 1, 0]);

    pub(super) fn label(self) -> u32 {
        self.0[0]
    }
}

/// One of PengVIn's apps holding the focus, and the pill the title had before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Focus {
    pub app: u32,
    pub slot: u32,
    pub shown: Pill,
    pub kept: Pill,
}

/// A tile of PengVIn's that took the focus: the title layer reads the pill, then calls
/// [`Phone::focused`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Take {
    pub app: u32,
    pub slot: u32,
    pub pill: Pill,
}

/// What an event asks of the title layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Reaction {
    /// The script must not see the event: its kind becomes 0.
    pub consume: bool,
    /// The pill goes back to what the title had.
    pub restore: Option<Focus>,
    /// One of PengVIn's tiles takes the focus.
    pub take: Option<Take>,
    /// The app the player opened.
    pub launched: Option<u32>,
    /// Back, for the app that is open.
    pub back: bool,
    /// The tile of the loan gets its own id back.
    pub settle: Option<Loan>,
}

/// One of the title's apps, opened from a tile of PengVIn's: that stands for it, and the script
/// gets the two events a tile of its own would have made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Loan {
    /// The id of the tile: a folder's, or that of an app that stands for the title's.
    pub tile: u32,
    /// The title's app.
    pub app: u32,
    /// The tile's place on the grid.
    pub slot: u32,
}

/// A grid whose view was built anew has the focus on its first tile, or on the one it was to land
/// on, which the title does not always tell.
#[derive(Clone, Copy, Debug)]
struct First {
    slot: u32,
    id: u32,
    /// The tile it was to land on, and whether it did.
    land: (u32, u32),
    landed: bool,
    /// As in [`Lent`].
    shown: bool,
    reads: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Focus,
    Launch,
    /// The script has both; `away` once the home took no input since.
    Open {
        away: bool,
    },
}

#[derive(Clone, Copy, Debug)]
struct Lent {
    loan: Loan,
    step: Step,
    /// The script's last read of the queue gave it an event of ours, which it has yet to pop.
    shown: bool,
    /// Reads of the queue in this step.
    reads: u32,
}

/// What an empty read of the event queue gives the script instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Made {
    /// The tile of the loan takes the focus as the title's app; first the pill goes back.
    Focus(Loan, Option<Focus>),
    Launch,
    /// The tile `id` at `slot`, one of the title's, has the focus; first the pill goes back.
    First {
        slot: u32,
        id: u32,
        restore: Option<Focus>,
    },
    /// Nobody told where the focus is: the pill goes back.
    Lost(Focus),
    /// It is over, and its tile has the focus again; `opened` when the app was there.
    Over {
        loan: Loan,
        take: Option<Take>,
        opened: bool,
    },
}

/// Reads of the queue the script may make before it pops an event of ours.
const MOST_READS: u32 = 64;
/// Reads after a launch the script made nothing of: a second or so.
const MOST_WAITS: u32 = 60;
/// Reads after the grid was built anew in which the title tells of the focus itself.
const FOCUS_WAITS: u32 = 30;
/// The same once the focus is known to have landed.
const LANDED_WAITS: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Accept {
    record: u64,
    app: u32,
    index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct App {
    pub id: u32,
    pub label: u32,
    /// It cannot be opened now.
    pub locked: bool,
    /// On the grid the title shows now.
    pub added: bool,
}

impl App {
    /// What the pill shows while it has the focus.
    fn pill(&self) -> Pill {
        match self.locked {
            true => Pill::LOCKED,
            false => Pill::of(self.label),
        }
    }
}

/// The title's home object. The collector of its scripts moves it now and then; the number stays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Home {
    /// Where it was last, 0 for no home.
    pub at: u64,
    /// The collector's number for it, 0 for none known.
    pub number: u32,
}

#[derive(Debug)]
pub(super) struct Phone {
    home: Home,
    fill_open: bool,
    apps: Vec<App>,
    /// The id of the next app: one that is gone never comes back as another.
    next: u32,
    folders: [App; MAX_FOLDERS as usize],
    /// The ids of the tiles on the grid.
    grid: Vec<u32>,
    /// The title was told to open an app, and the reads of the queue left in which it can come up.
    launching: u32,
    /// One of the title's apps is over its home, which goes on reading events, the app's too: only
    /// a focus on one of its tiles says that it is back.
    covered: bool,
    /// The tile that has the focus changed and the pill does not show it yet.
    changed: bool,
    /// The tile that has the focus, by its slot and id.
    at: Option<(u32, u32)>,
    lent: Option<Lent>,
    first: Option<First>,
    focus: Option<Focus>,
    accept: Option<Accept>,
    /// The Back an open app got, by record and index: the script peeks it until it pops it.
    back: Option<(u64, u32)>,
}

impl Phone {
    pub(super) fn new() -> Self {
        Self {
            home: Home::default(),
            fill_open: false,
            apps: Vec::new(),
            next: FIRST_ID,
            folders: std::array::from_fn(|number| App {
                id: folder_id(number as u32),
                label: 0,
                locked: false,
                added: false,
            }),
            grid: Vec::new(),
            launching: 0,
            covered: false,
            changed: false,
            at: None,
            lent: None,
            first: None,
            focus: None,
            accept: None,
            back: None,
        }
    }

    /// Every tile of PengVIn's.
    fn tiles(&self) -> impl Iterator<Item = &App> {
        self.apps.iter().chain(&self.folders)
    }

    /// A new app with text `label`; none past [`MAX_APPS`].
    pub(super) fn add(&mut self, label: u32) -> Option<u32> {
        if self.apps.len() >= MAX_APPS {
            return None;
        }
        let id = self.next;
        self.next += 1;
        self.apps.push(App {
            id,
            label,
            locked: false,
            added: false,
        });
        Some(id)
    }

    /// App `id` is no more. Its tile stays on the grid until that is changed, and does nothing.
    pub(super) fn remove(&mut self, id: u32) {
        self.apps.retain(|a| a.id != id);
        if self.accept.is_some_and(|a| a.app == id) {
            self.accept = None;
        }
    }

    /// Tile `id` has the text `label` from now on, and is `locked` or not.
    pub(super) fn change(&mut self, id: u32, label: u32, locked: bool) {
        let mut tiles = self.apps.iter_mut().chain(&mut self.folders);
        let Some(app) = tiles.find(|a| a.id == id) else {
            return;
        };
        (app.label, app.locked) = (label, locked);
        let pill = app.pill();
        if let Some(focus) = self.focus.as_mut().filter(|f| f.app == id) {
            focus.shown = pill;
            self.changed = true;
        }
    }

    pub(super) fn home(&self) -> Home {
        self.home
    }

    /// The home is at `at` now, with all it had.
    pub(super) fn moved(&mut self, at: u64) -> Home {
        self.home.at = at;
        self.home
    }

    pub(super) fn app(&self, id: u32) -> Option<App> {
        self.tiles().copied().find(|a| a.id == id)
    }

    /// The home object came up as `home`. A different home has none of the apps on its grid.
    pub(super) fn registered(&mut self, home: Home) -> bool {
        if self.home == home {
            return false;
        }
        self.change_home(home);
        true
    }

    /// The script let go of `object`; true when it was the home.
    pub(super) fn unregistered(&mut self, object: u64) -> bool {
        if self.home.at == 0 || object != self.home.at.wrapping_sub(8) {
            return false;
        }
        self.change_home(Home::default());
        self.fill_open = false;
        true
    }

    /// The home is `home` now, none once the phone is away: what was over the last one, or about to
    /// be, went with it.
    fn change_home(&mut self, home: Home) {
        self.home = home;
        self.launching = 0;
        self.covered = false;
        self.forget_grid();
    }

    /// The script cleared the list at `field`. When it is the grid, the grid is about to be filled
    /// again: the answer is the focus whose pill goes back.
    pub(super) fn cleared(&mut self, field: u64) -> Option<Option<Focus>> {
        if self.home.at == 0 || field != self.home.at + GRID_FIELD {
            return None;
        }
        self.fill_open = true;
        let focus = self.focus.take();
        self.forget_grid();
        Some(focus)
    }

    /// The script's fill of the grid ends: true once after the grid was cleared.
    pub(super) fn filled(&mut self) -> bool {
        std::mem::take(&mut self.fill_open) && self.home.at != 0
    }

    /// The grid shows the tiles `ids`; `anew` when its view was built again, which then says where
    /// the focus is: it was to land on the tile at that place. The pill stays as it is until then.
    pub(super) fn shows(&mut self, ids: &[u32], anew: Option<usize>) {
        for app in self.apps.iter_mut().chain(&mut self.folders) {
            app.added = ids.contains(&app.id);
        }
        self.grid = ids.to_vec();
        let Some(land) = anew else { return };
        self.accept = None;
        self.at = None;
        self.first = ids.first().map(|&id| First {
            slot: 0,
            id,
            land: ids.get(land).map_or((0, id), |&id| (land as u32, id)),
            landed: false,
            shown: false,
            reads: 0,
        });
    }

    /// The focus went to the tile it was to land on.
    pub(super) fn landed(&mut self) {
        if let Some(first) = self.first.as_mut().filter(|f| !f.landed) {
            (first.slot, first.id) = first.land;
            (first.landed, first.reads) = (true, 0);
        }
    }

    /// Where the focus is, or is about to land.
    fn on(&self) -> Option<(u32, u32)> {
        self.at.or(self.first.map(|f| f.land))
    }

    /// The id of the tile that has the focus.
    pub(super) fn selected(&self) -> Option<u32> {
        self.on().map(|(_, id)| id)
    }

    /// The place on the grid of the tile that has the focus.
    pub(super) fn slot(&self) -> Option<u32> {
        self.on().map(|(slot, _)| slot)
    }

    /// The event queue read empty: the next Accept is a new tap, even in the same record. The
    /// answer is what the pill must show from now on, if that changed.
    pub(super) fn queue_empty(&mut self) -> Option<Pill> {
        self.launching = self.launching.saturating_sub(1);
        self.accept = None;
        self.back = None;
        let changed = std::mem::take(&mut self.changed);
        self.focus.filter(|_| changed).map(|f| f.shown)
    }

    /// The player opens the title's app `app` from tile `tile` of PengVIn's, else from the folder
    /// that has the focus; false when that tile has none.
    pub(super) fn lend(&mut self, app: u32, tile: Option<u32>) -> bool {
        let from = match tile {
            // After an app of the title's it can have the focus with the pill not its own yet.
            Some(tile) => self.at.filter(|&(_, id)| id == tile),
            None => self.focus.map(|f| (f.slot, f.app)),
        };
        let from = from.filter(|&(_, id)| tile.is_some() || folder_number(id).is_some());
        if let Some((slot, tile)) = from.filter(|_| self.lent.is_none()) {
            self.lent = Some(Lent {
                loan: Loan { tile, app, slot },
                step: Step::Focus,
                shown: false,
                reads: 0,
            });
            return true;
        }
        false
    }

    /// Whether one of the title's apps is over its home.
    pub(super) fn covered(&self) -> bool {
        self.covered
    }

    /// The title put up a screen that is not the home, that of a `call` or another.
    pub(super) fn put_up(&mut self, call: bool) {
        self.covered |= call || std::mem::take(&mut self.launching) != 0;
    }

    /// Whether what has the focus is a tile of the home's; none when that cannot be told.
    fn on_grid(&self, slot: u32, id: u32) -> Option<bool> {
        let lent = self.lent.is_some_and(|l| l.loan.app == id);
        if lent || self.grid.contains(&id) {
            return Some(true);
        }
        // Another mod may have tiles past those that are known.
        (id != NO_ID && (slot as usize) < self.grid.len()).then_some(false)
    }

    /// Whether one of the title's apps is open from a tile of PengVIn's, or about to be.
    pub(super) fn lending(&self) -> bool {
        self.lent.is_some()
    }

    /// Gives up the loan; the answer is the one there was.
    pub(super) fn settle(&mut self) -> Option<Loan> {
        self.lent.take().map(|l| l.loan)
    }

    /// The script read the queue and found it empty; `inputs` is whether the home takes input.
    pub(super) fn make(&mut self, inputs: bool) -> Option<Made> {
        let Some(mut lent) = self.lent else {
            return self.make_first(inputs);
        };
        lent.shown = false;
        let mut made = None;
        match &mut lent.step {
            // The home waits for the folder's window to go.
            Step::Focus | Step::Launch if !inputs => {}
            Step::Focus | Step::Launch => {
                lent.reads += 1;
                if lent.reads > MOST_READS {
                    self.lent = None;
                    return Some(Made::Over {
                        loan: lent.loan,
                        take: None,
                        opened: false,
                    });
                }
                lent.shown = true;
                made = Some(if lent.step == Step::Focus {
                    Made::Focus(lent.loan, self.focus.take())
                } else {
                    self.launching = MOST_WAITS;
                    Made::Launch
                });
            }
            Step::Open { away } => {
                *away |= !inputs;
                lent.reads += u32::from(!*away);
                let opened = *away;
                if inputs && (opened || lent.reads > MOST_WAITS) {
                    self.lent = None;
                    let loan = lent.loan;
                    let take = self.at.and_then(|(slot, _)| self.take(slot, loan.tile));
                    return Some(Made::Over { loan, take, opened });
                }
            }
        }
        self.lent = Some(lent);
        made
    }

    /// The focus on the tile it landed on, once the title had its time to tell of it.
    fn make_first(&mut self, inputs: bool) -> Option<Made> {
        let mut first = self.first.take()?;
        first.reads += u32::from(inputs);
        let waits = if first.landed {
            LANDED_WAITS
        } else {
            FOCUS_WAITS
        };
        first.shown = inputs && first.reads > waits;
        if first.reads > waits + MOST_READS {
            return self.focus.take().map(Made::Lost);
        }
        if first.shown && self.take(first.slot, first.id).is_some() {
            // One of PengVIn's: [`Phone::missed`] has it.
            self.at = Some((first.slot, first.id));
            return None;
        }
        self.first = Some(first);
        first.shown.then(|| Made::First {
            slot: first.slot,
            id: first.id,
            restore: self.focus.take(),
        })
    }

    /// The tile of PengVIn's that has the focus and did not take it, as when the title told of it
    /// before the home took input.
    pub(super) fn missed(&self, inputs: bool) -> Option<Take> {
        let (slot, id) = self.at.filter(|_| inputs && self.lent.is_none())?;
        if self.focus.is_some_and(|f| (f.slot, f.app) == (slot, id)) {
            return None;
        }
        self.take(slot, id)
    }

    /// The script pops an event; true when it is one of ours, which the queue does not have.
    pub(super) fn popped(&mut self) -> bool {
        if let Some(first) = self.first.filter(|f| f.shown) {
            self.first = None;
            self.at = Some((first.slot, first.id));
            return true;
        }
        let Some(lent) = self.lent.as_mut().filter(|l| l.shown) else {
            return false;
        };
        lent.shown = false;
        lent.reads = 0;
        lent.step = match lent.step {
            Step::Focus => Step::Launch,
            _ => Step::Open { away: false },
        };
        true
    }

    /// The tile `id` of ours at `slot` taking the focus, if it is on the grid.
    fn take(&self, slot: u32, id: u32) -> Option<Take> {
        let app = self.tiles().find(|a| a.added && a.id == id)?;
        Some(Take {
            app: app.id,
            slot,
            pill: app.pill(),
        })
    }

    /// What `event` does to a loan: a new focus or tap ends it, and what the lent tile makes as the
    /// title's app is its own.
    fn event_of_loan(&mut self, event: &mut Event, r: &mut Reaction) {
        let Some(lent) = &self.lent else { return };
        let tap = event.kind == SELECT && event.param == LAUNCH;
        if tap && matches!(lent.step, Step::Open { .. }) {
            // The focus did not move since: the tap is on the tile that was lent.
            r.launched = Some(lent.loan.tile);
            r.consume = true;
        } else if event.kind != FOCUS && event.kind != FOCUS_LOST && event.param != EXIT && !tap {
            return;
        }
        if event.param == lent.loan.app {
            event.param = lent.loan.tile;
        }
        r.settle = self.settle();
    }

    /// The script read `event` from its queue into `record`; `inputs` is whether the home takes
    /// input, `open` whether one of PengVIn's apps is open over it.
    pub(super) fn event(
        &mut self,
        record: u64,
        mut event: Event,
        inputs: bool,
        open: bool,
    ) -> Reaction {
        let mut r = Reaction::default();
        // The script pops this one, not one of ours it read before.
        if let Some(lent) = &mut self.lent {
            lent.shown = false;
        }
        if let Some(first) = &mut self.first {
            first.shown = false;
        }
        if event.kind == FOCUS
            && let Some(tile) = self.on_grid(event.index, event.param)
        {
            self.covered = !tile;
        }
        if self.covered {
            // The app's own.
            return r;
        }
        if event.kind == FOCUS {
            self.first = None;
        }
        if inputs && event.kind != 0 {
            self.event_of_loan(&mut event, &mut r);
            if r.launched.is_some() {
                self.accept = None;
                return r;
            }
        }
        if inputs && event.param == EXIT {
            let back = Some((record, event.index));
            if open || self.back == back {
                r.consume = true;
                r.back = std::mem::replace(&mut self.back, back) != back;
                return r;
            }
        }
        if event.kind != 0 {
            self.back = None;
        }
        if !inputs || event.param == EXIT {
            self.accept = None;
            self.moved_unseen(event);
            r.restore = self.focus.take();
            return r;
        }
        if event.kind == SELECT && event.param == LAUNCH {
            let ours = self
                .focus
                .filter(|_| self.first.is_none())
                .and_then(|f| self.tiles().find(|a| a.added && a.id == f.app));
            let Some(app) = ours.map(|a| a.id) else {
                self.accept = None;
                // The script would open what had the focus before the grid was built anew, or before
                // an app that is gone.
                r.consume = open || self.first.is_some() || self.focus.is_some();
                if !r.consume {
                    self.launching = MOST_WAITS;
                }
                return r;
            };
            r.consume = true;
            let tap = Accept {
                record,
                app,
                index: event.index,
            };
            // The script peeks one record again and again until it pops it: one tap.
            if self.accept != Some(tap) {
                self.accept = Some(tap);
                r.launched = Some(app);
            }
            return r;
        }
        if event.kind == 0 {
            return r;
        }
        let same_tile = event.kind == FOCUS
            && self.focus.is_some_and(|f| {
                f.slot == event.index
                    && f.app == event.param
                    && self.accept.is_some_and(|a| a.app == f.app)
            });
        if !same_tile {
            self.accept = None;
        }
        match event.kind {
            FOCUS_LOST => {
                if self.at == Some((event.index, event.param)) {
                    self.at = None;
                }
                if self
                    .focus
                    .is_some_and(|f| f.slot == event.index && f.app == event.param)
                {
                    r.restore = self.focus.take();
                }
            }
            FOCUS => {
                r.restore = self.focus.take();
                self.at = Some((event.index, event.param));
                r.take = self.take(event.index, event.param);
            }
            _ => {}
        }
        r
    }

    /// Where the focus is after `event`, which came while the home took no input or closes it.
    fn moved_unseen(&mut self, event: Event) {
        let id = match self.lent {
            Some(Lent { loan, .. }) if loan.app == event.param => loan.tile,
            _ => event.param,
        };
        match event.kind {
            _ if event.param == EXIT => self.at = None,
            FOCUS => self.at = Some((event.index, id)),
            FOCUS_LOST if self.at == Some((event.index, id)) => self.at = None,
            _ => {}
        }
    }

    /// `take` holds the focus; `kept` is the pill now, which is the title's when none held it.
    pub(super) fn focused(&mut self, take: Take, kept: Pill) -> Focus {
        let focus = Focus {
            app: take.app,
            slot: take.slot,
            shown: take.pill,
            kept: self.focus.map_or(kept, |f| f.kept),
        };
        self.focus = Some(focus);
        focus
    }

    pub(super) fn focus(&self) -> Option<Focus> {
        self.focus
    }

    /// Whether the focus is about to land on a tile, with the pill as it was before.
    pub(super) fn lands(&self) -> bool {
        self.first.is_some()
    }

    /// The script wrote pill field `which` as `value`
    /// while one of PengVIn's apps has the focus: that is what goes back later. The answer is what
    /// the pill must show, if it differs.
    pub(super) fn script_wrote(&mut self, which: usize, value: u32) -> Option<u32> {
        let focus = self.focus.as_mut()?;
        *focus.kept.0.get_mut(which)? = value;
        let shown = focus.shown.0[which];
        (value != shown).then_some(shown)
    }

    fn forget_grid(&mut self) {
        self.focus = None;
        self.accept = None;
        self.at = None;
        self.lent = None;
        self.first = None;
        self.grid.clear();
        for app in self.apps.iter_mut().chain(&mut self.folders) {
            app.added = false;
        }
    }
}
