mod branches;
mod native;
mod tail;
mod trail;
pub(in crate::d3d12x) use trail::Trail;

use super::super::backend;
use super::super::object_store::catalog::History;
use super::super::objects::warm;
use super::*;

const LEAD: usize = 512;
const WAVE: usize = 32;
const BUNDLED: usize = 4;
const TRACKS: usize = BUNDLED + 1;
const REFRESH: Duration = Duration::from_millis(125);
pub(in crate::d3d12x) const FIRST_PASS: usize = 4 * LEAD;

#[derive(Default)]
struct Routes {
    anchors: HashMap<first_use::Request, (usize, [Option<usize>; TRACKS])>,
    tracks: [Vec<(usize, usize)>; TRACKS],
    next: VecDeque<usize>,
    exits: HashMap<first_use::Request, Vec<usize>>,
    advanced: HashSet<usize>,
    overtaken: usize,
    rerouted: usize,
    matched: usize,
    reported: bool,
}

impl Routes {
    fn add(&mut self, id: first_use::Request, index: usize, positions: [Option<usize>; TRACKS]) {
        self.anchors.insert(id, (index, positions));
        for (track, position) in self.tracks.iter_mut().zip(positions) {
            if let Some(at) = position {
                track.push((at, index));
            }
        }
    }

    fn promote(&mut self, index: usize) {
        if let Some(old) = self.next.iter().position(|&j| j == index) {
            self.next.remove(old);
        }
        self.next.push_front(index);
        self.next.truncate(WAVE);
    }

    fn follow(&mut self, id: first_use::Request, jobs: &mut [Option<Job>], cursor: usize, replayed: usize) {
        if let Some(exits) = self.exits.remove(&id) {
            for i in exits.into_iter().rev() {
                if jobs[i].is_some() {
                    self.promote(i);
                }
            }
        }
        let Some((index, positions)) = self.anchors.remove(&id) else { return };
        let matched = self.advanced.remove(&index);
        self.matched += usize::from(matched);
        let covered = jobs[index].is_none() && !matched;
        if covered && index + LEAD / 2 < replayed {
            return;
        }
        self.overtaken += usize::from(jobs[index].take().is_some());
        let bridge = covered && index + WAVE < replayed;
        let span = if matched { WAVE } else { WAVE / 2 };
        let mut nearby = Vec::new();
        for (lane, (track, position)) in self.tracks.iter().zip(positions).enumerate() {
            let Some(at) = position else { continue };
            if bridge && (lane != BUNDLED || !(replayed..FIRST_PASS).contains(&at)) {
                continue;
            }
            let start = track.partition_point(|&(p, _)| p <= at);
            for &(p, i) in track[start..].iter().take(span) {
                if p - at > span {
                    break;
                }
                if jobs[i].is_some() {
                    nearby.push((p - at, i));
                }
            }
        }
        if !self.reported && index >= cursor.saturating_add(LEAD) && !nearby.is_empty() {
            self.reported = true;
            tracing::info!(cursor, predicted = index, "NVK draw or dispatch jumped ahead of the shader queue");
        }
        nearby.sort_unstable();
        for (_, i) in nearby.into_iter().rev() {
            self.promote(i);
        }
    }
}

#[derive(Default)]
struct Forecast {
    routes: Routes,
    tail: tail::Plan,
    priority: VecDeque<(usize, usize)>,
    jobs: Vec<Option<Job>>,
    timeline: Vec<usize>,
    stalls: VecDeque<usize>,
    rebuilding: bool,
    large: VecDeque<usize>,
    alternates: VecDeque<usize>,
    predictions: HashMap<Job, first_use::Request>,
    aliases: HashSet<Job>,
    sized: VecDeque<usize>,
    charges: HashMap<Job, u64>,
    started_large: usize,
    bypassed: usize,
    cursor: usize,
    scout: usize,
    prefetched: usize,
    pulled: usize,
    checked: usize,
    revalidated: usize,
    replayed: usize,
    inferred: usize,
    bundled: usize,
    explored: usize,
}

impl Forecast {
    fn frontier(&self) -> usize {
        self.replayed + self.inferred
    }

    fn limit(&self, position: usize) -> usize {
        let end = position.saturating_add(LEAD).min(self.jobs.len());
        let trusted = self.frontier();
        if trusted < LEAD { end.min(trusted + self.bundled) } else { end.min(trusted) }
    }

    fn nearby(&mut self, position: usize) -> Option<Job> {
        let end = self.limit(position);
        while self.cursor < end {
            let job = self.jobs[self.cursor].take();
            self.cursor += 1;
            if job.is_some() {
                return job;
            }
        }
        None
    }

    fn prefetch(&mut self, position: usize, explore: bool) -> Option<Job> {
        let bound = self.frontier() + if explore { self.bundled } else { 0 };
        let end = bound.min(position.saturating_add(FIRST_PASS + LEAD));
        self.scout = self.scout.max(self.cursor);
        while self.scout < end {
            let index = self.scout;
            self.scout += 1;
            if let Some(job) = self.jobs[index].take() {
                self.prefetched += 1;
                self.explored += usize::from(index >= self.frontier());
                return Some(job);
            }
        }
        None
    }

    fn check_one(&mut self, position: usize, programs: &Programs, shared: &Predictions) -> bool {
        self.checked = self.checked.max(self.cursor);
        let end = if self.rebuilding {
            self.frontier()
        } else {
            self.limit(position).min(self.cursor + 2 * WAVE)
        };
        while self.checked < end {
            let index = self.checked;
            self.checked += 1;
            let Some(job) = self.jobs[index] else { continue };
            if let Some(check) = shared.probe(programs, job, false) {
                self.aliases.remove(&job);
                match check {
                    Check::Ready => {
                        self.jobs[index] = None;
                        self.revalidated += 1;
                    }
                    Check::Deferred => self.jobs[index] = None,
                    Check::Missing(words, heavy) if self.rebuilding && words != 0 => {
                        self.size(job, words, heavy);
                        self.sized.push_back(index);
                    }
                    Check::Missing(..) => {}
                }
            }
            return true;
        }
        false
    }

    fn redirect(&mut self, room: HeavyRoom, follow: bool, predict: bool) -> Option<Job> {
        let jobs = &mut self.jobs;
        let charges = &self.charges;
        let mut take = |queue: &mut VecDeque<usize>| {
            queue.retain(|&i| jobs[i].is_some());
            let at = queue.iter().position(|&i| {
                jobs[i].is_some_and(|job| room.fits(charges.get(&job).copied().unwrap_or_default()))
            })?;
            let i = queue.remove(at)?;
            Some((i, jobs[i].take()?))
        };
        if follow && let Some((i, job)) = take(&mut self.routes.next) {
            self.routes.advanced.insert(i);
            self.routes.rerouted += 1;
            return Some(job);
        }
        if predict && let Some((_, job)) = take(&mut self.alternates) {
            return Some(job);
        }
        None
    }

    fn large(&mut self) -> Option<Job> {
        while let Some(i) = self.large.pop_front() {
            if let Some(job) = self.jobs[i].take() {
                self.started_large += 1;
                return Some(job);
            }
        }
        None
    }

    fn size(&mut self, job: Job, words: usize, heavy: bool) {
        let charge = if heavy { compiler::HeavyCharge::of_policy(backend::compile_policy()).of(words) } else { 0 };
        self.charges.insert(job, charge);
    }

    fn charge(&self, job: Job) -> u64 {
        self.charges.get(&job).copied().unwrap_or_default()
    }

    fn fitting(&mut self, room: HeavyRoom) -> Option<Job> {
        let mut at = 0;
        while let Some(&i) = self.sized.get(at) {
            let Some(job) = self.jobs[i] else {
                self.sized.remove(at);
                continue;
            };
            let charge = self.charge(job);
            if charge == 0 || room.fits(charge) {
                self.sized.remove(at);
                self.bypassed += 1;
                return self.jobs[i].take();
            }
            at += 1;
        }
        None
    }

    fn critical(&mut self, at: usize) -> Option<Job> {
        let edge = self.cursor.max(at).saturating_add(WAVE);
        while let Some(&(deadline, index)) = self.priority.front() {
            if deadline > edge {
                break;
            }
            self.priority.pop_front();
            if let Some(job) = self.jobs[index].take() {
                self.pulled += 1;
                return Some(job);
            }
        }
        None
    }

    fn expensive(&mut self) -> Option<Job> {
        while self.pulled < LEAD / 4 {
            let i = self.stalls.pop_front()?;
            if let Some(job) = self.jobs[i].take() {
                self.pulled += 1;
                return Some(job);
            }
        }
        None
    }
}

struct Candidate {
    job: Job,
    id: first_use::Request,
    bundle: Option<usize>,
    positions: [Option<usize>; 3],
    past: Option<History>,
}

impl Candidate {
    fn first(&self) -> Option<usize> {
        self.positions.into_iter().flatten().min()
    }
}

fn forecast(
    uses: &[Use],
    jobs: &[Option<Job>],
    history: &HashMap<[u8; 32], History>,
    costs: &HashMap<[u8; 32], u64>,
    playback: first_use::Playback,
) -> Forecast {
    let bundle = first_use::bundled_requests(&playback);
    let latest = playback[0].len().max(playback[1].len());
    let frontier = latest.max(playback[2].len());
    let mut index = HashMap::new();
    let mut ranked = Vec::new();
    for (u, job) in uses.iter().zip(jobs) {
        let (Some(id), Some(job)) = (u.request(), *job) else { continue };
        let i = *index.entry(id).or_insert_with(|| {
            let bundle = bundle.get(&id).copied();
            let positions = std::array::from_fn(|i| {
                playback[i].get(&id).copied().filter(|&at| i < 2 || at + 4 * WAVE >= latest)
            });
            ranked.push(Candidate { job, id, bundle, positions, past: None });
            ranked.len() - 1
        });
        if u.key != [0; 32] && let Some(mut h) = history.get(&u.key).copied() {
            h.waits = h.waits.max(costs.get(&u.key).copied().unwrap_or(0));
            ranked[i].past.get_or_insert(h).merge(h);
        }
    }
    let observations = || ranked.iter().filter_map(|c| c.past);
    let opening = observations().filter(|h| h.position <= WAVE).map(|h| h.used).max();
    let preceding = opening.map(|opening| {
        observations()
            .filter(|h| h.position > 4 * WAVE && h.used < opening)
            .map(|h| h.used)
            .max()
            .unwrap_or(i64::MIN)
    });
    let recent = |h: History| preceding.is_some_and(|before| h.used > before);
    let continuation = |h: History| {
        frontier != 0 && h.runs >= 2 && h.position.saturating_add(4 * WAVE) >= frontier
    };
    let seed = |at: usize| frontier < FIRST_PASS && at < FIRST_PASS;
    ranked.sort_by_key(|c| match (c.first(), c.past, c.bundle) {
        (Some(i), _, _) => (0, 0, i, Reverse(0)),
        (_, Some(h), _) if continuation(h) => (1, 0, h.position / WAVE, Reverse(h.priority(0))),
        (_, Some(h), _) if recent(h) => (2, h.used, h.position, Reverse(h.priority(0))),
        (_, _, Some(at)) if seed(at) => (3, 0, at, Reverse(0)),
        (_, Some(h), _) => (4, 0, h.position / WAVE, Reverse(h.priority(0))),
        _ => (5, 0, usize::MAX, Reverse(0)),
    });
    let mut seen = HashSet::new();
    let mut jobs = Vec::new();
    let mut stalls = Vec::new();
    let mut replayed = 0;
    let mut inferred = 0;
    let mut bundled = 0;
    let mut routes = Routes::default();
    let unique = ranked.into_iter().filter(|c| seen.insert(c.job));
    for c in unique {
        let position = c.first();
        let Candidate { job, id, bundle, positions: [latest, earlier, longest], past } = c;
        if position.is_some() {
            replayed += 1;
        } else if past.is_some_and(|h| continuation(h) || recent(h)) {
            inferred += 1;
        } else if bundle.is_some_and(seed) {
            bundled += 1;
        }
        routes.add(id, jobs.len(), [latest, earlier, longest, past.map(|h| h.position), bundle]);
        if let Some(h) = past
            && (h.waits >= 200_000 || (h.phase >= 2 && h.waits >= 16_000))
        {
            stalls.push((h.phase >= 3, jobs.len() / (LEAD / 2), Reverse(h.priority(0)), jobs.len()));
        }
        jobs.push(Some(job));
    }
    stalls.sort_unstable();
    let stalls = stalls.into_iter().map(|(_, _, _, i)| i).collect();
    for track in &mut routes.tracks {
        track.sort_unstable();
    }
    Forecast {
        routes,
        jobs,
        stalls,
        replayed,
        inferred,
        bundled,
        ..Forecast::default()
    }
}

enum Check {
    Ready,
    Deferred,
    Missing(usize, bool),
}

#[derive(Default)]
struct Predictions {
    native: native::Native,
    alternates: HashMap<Job, (first_use::Request, std::sync::OnceLock<[u8; 32]>)>,
    attempted: Mutex<HashSet<[u8; 32]>>,
    blocked: HashMap<[u8; 32], Outcome>,
    rebuilding: bool,
    loaded: AtomicUsize,
    imported: AtomicUsize,
    prior: AtomicUsize,
    recovered: AtomicUsize,
    compiled: AtomicUsize,
    restored: AtomicUsize,
    failed: AtomicUsize,
}

impl Predictions {
    fn identify(&self, job: Job, ready: &Ready) -> Option<[u8; 32]> {
        let key = ready.key()?;
        if let Some((_, variant)) = self.alternates.get(&job) {
            let _ = variant.set(key);
        }
        Some(key)
    }

    fn probe(&self, programs: &Programs, job: Job, live_only: bool) -> Option<Check> {
        let check = || warm::prefetch(|| self.inspect(programs, job, live_only));
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(check)).ok().flatten()
    }

    fn inspect(&self, programs: &Programs, job: Job, live_only: bool) -> Option<Check> {
        let vk = backend::initialized().filter(|v| v.keeps_objects())?;
        let ready = prepare(programs, job).ok()?;
        let key = self.identify(job, &ready)?;
        if self.blocked.contains_key(&key) || ready.covered_by_group(vk) {
            return None;
        }
        let (restored, mut scan) = self.restore(vk, &ready, &key, self.alternates.contains_key(&job), live_only);
        if restored {
            Some(Check::Ready)
        } else if !scan.fallback && scan.work.is_empty() && !scan.waiting.is_empty() {
            self.native.defer(key, &mut scan);
            Some(Check::Deferred)
        } else {
            Some(Check::Missing(scan.missing, scan.heavy))
        }
    }

    fn restore(
        &self,
        vk: &backend::VkBackend,
        ready: &Ready,
        key: &[u8; 32],
        predicted: bool,
        live_only: bool,
    ) -> (bool, warm::Inspection) {
        let mut scan = warm::Inspection {
            live_only,
            flights: backend::shader_target().nvk_ir.then(|| self.native.flights.clone()),
            ..warm::Inspection::default()
        };
        let restored = match ready {
            Ready::Shipped(shipped) => shipped.revalidate(vk, &mut scan),
            Ready::Variant(pso, targets) => pso.revalidate_variant(vk, targets, &mut scan),
            Ready::Compute(cs, counted) => pipeline::revalidate_compute(vk, cs, *counted, &mut scan),
            Ready::Merged(..) | Ready::Family(_) => false,
        };
        self.loaded.fetch_add(scan.loaded, Ordering::Relaxed);
        self.imported.fetch_add(scan.imported, Ordering::Relaxed);
        self.prior.fetch_add(scan.prior, Ordering::Relaxed);
        self.recovered.fetch_add(scan.recovered, Ordering::Relaxed);
        self.native.shared.fetch_add(scan.shared, Ordering::Relaxed);
        if restored && (scan.recovered != 0 || scan.shared != 0 || predicted)
            && !scan.inputs.is_empty()
            && let Some(catalog) = &vk.object_store.catalog
            && scan.inputs.iter().all(|key| vk.object_is_stored(key))
        {
            catalog.job(key, &scan.inputs, 0, Outcome::Ready);
        }
        (restored, scan)
    }

    fn prepare(&self, programs: &Programs, job: Job) {
        if let Ok(ready) = prepare(programs, job) && let Some(key) = self.identify(job, &ready) {
            let _ = self.prepare_ready(key, ready, self.alternates.contains_key(&job));
        }
    }

    fn prepare_ready(&self, key: [u8; 32], ready: Ready, predicted: bool) -> Option<[u8; 32]> {
        let vk = backend::initialized().filter(|v| v.keeps_objects())?;
        let catalog = vk.object_store.catalog.as_ref()?;
        let fresh = self.attempted.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
        if !fresh || self.blocked.contains_key(&key) || ready.covered_by_group(vk) {
            return None;
        }
        let inspect = self.rebuilding || predicted || backend::shader_target().nvk_ir || catalog.covered(&key);
        let scan = if inspect {
            let (restored, scan) = self.restore(vk, &ready, &key, predicted, false);
            if restored {
                return Some(key);
            }
            Some(scan)
        } else {
            None
        };
        let result = match scan {
            Some(scan) if !scan.fallback && (!scan.work.is_empty() || !scan.waiting.is_empty()) => {
                self.native.build(vk, catalog, key, scan)
            }
            _ => ready.retain(catalog, &key),
        }?;
        let count = match result {
            Built::Compiled => &self.compiled,
            Built::Cached => &self.restored,
            Built::Failed => &self.failed,
        };
        count.fetch_add(1, Ordering::Relaxed);
        if result == Built::Failed {
            return None;
        }
        compiler::built(true, result == Built::Cached);
        Some(key)
    }
}

struct Admission {
    width: usize,
    slots: usize,
    peak: usize,
    continuing: usize,
    refresh: Instant,
    crew: compiler::LoadingCrew,
}

impl Admission {
    fn new(width: usize) -> Self {
        Self { width, slots: 0, peak: 0, continuing: 0, refresh: Instant::now(), crew: compiler::LoadingCrew::default() }
    }

    fn limit(&mut self, cold: bool, opening: bool) -> usize {
        let now = Instant::now();
        if now < self.refresh {
            return self.slots;
        }
        self.refresh = now + REFRESH;
        let system = warm::available().saturating_sub(4 << 30);
        let free = pengvin_linux::mem::available();
        let stalled = warm::loading();
        let loading = self.crew.allowed() && (opening || cold && stalled);
        let room = free.saturating_sub(512 << 20) / (192 << 20);
        let base = self.width.min(room.max(1));
        let spare = free.saturating_sub(1_536 << 20) / (384 << 20);
        let spare = if stalled { spare } else { spare.min(self.width.div_ceil(2)) };
        let extra = if loading { self.crew.lend(spare) } else { 0 };
        self.slots = if free < 512 << 20 { 0 } else { (base + extra).min((system >> 29) as usize) };
        self.continuing = if system >= 2 << 30 && free >= 1024 << 20 {
            self.slots.saturating_sub(1).min(tail::WIDTH)
        } else {
            0
        };
        self.crew.heavy_limit(if loading { self.slots } else { 0 });
        if self.slots > self.peak {
            self.peak = self.slots;
            if extra != 0 && self.slots > self.width {
                tracing::info!(width = self.slots, free_mib = free >> 20, stalled, "NVK loading shaders before gameplay");
            }
        }
        self.slots
    }
}

struct Ticket<T: Copy>(mpsc::Sender<T>, T);

impl<T: Copy> Drop for Ticket<T> {
    fn drop(&mut self) {
        let _ = self.0.send(self.1);
    }
}

pub(super) fn run(
    programs: &Arc<Programs>,
    jobs: &[Option<Job>],
    history: &HashMap<[u8; 32], History>,
    costs: &HashMap<[u8; 32], u64>,
    playback: first_use::Playback,
) {
    let events = first_use::live_requests(HashSet::new());
    let forecast = forecast(&programs.uses, jobs, history, costs, playback);
    issue(Arc::clone(programs), forecast, events);
}

#[derive(Default)]
struct Occupancy {
    active: usize,
    following: usize,
    reserved: u64,
}

impl Occupancy {
    fn enter(&mut self, charge: u64, following: bool) -> (u64, bool) {
        self.active += 1;
        self.following += usize::from(following);
        self.reserved += charge;
        (charge, following)
    }

    fn leave(&mut self, (charge, following): (u64, bool)) {
        self.active -= 1;
        self.following -= usize::from(following);
        self.reserved -= charge;
    }
}

fn issue(programs: Arc<Programs>, mut forecast: Forecast, events: first_use::LiveRequests) {
    let Some(vk) = backend::initialized() else { return };
    let Some(catalog) = &vk.object_store.catalog else { return };
    let width = compiler::workers().saturating_sub(1).clamp(1, 8);
    let mut admission = Admission::new(width);
    let reserve = forecast.rebuilding || !forecast.alternates.is_empty();
    let shared = Arc::new(Predictions {
        alternates: forecast.predictions.drain().map(|(job, id)| (job, (id, Default::default()))).collect(),
        blocked: catalog.blocked(),
        rebuilding: forecast.rebuilding,
        ..Predictions::default()
    });
    let (tx, rx) = mpsc::channel();
    let mut occupied = Occupancy::default();
    let mut continued = 0;
    let mut deferred: Option<(Job, bool)> = None;
    let mut fill_until = 0;
    let mut sent = 0;
    let started = Instant::now();
    let mut last = started;
    tracing::info!(
        predicted = forecast.frontier() + forecast.bundled,
        bundled = forecast.bundled,
        replayed = forecast.replayed,
        inferred = forecast.inferred,
        stalls = forecast.stalls.len() + forecast.priority.len(),
        width,
        "NVK shader lookahead started"
    );
    let mut completed_paths = 0;
    let mut bypassed_paths = 0;
    while forecast.cursor < forecast.jobs.len()
        || deferred.is_some()
        || occupied.active != 0 && forecast.tail.upcoming()
    {
        let Some(position) = warm::progress() else { break };
        let at = forecast.timeline.get(position).or_else(|| forecast.timeline.last()).copied().unwrap_or(position);
        let opening = forecast.large.len() >= width && at < FIRST_PASS
            || at < WAVE && forecast.priority.len() >= width
                && forecast.priority.front().is_some_and(|&(deadline, _)| deadline <= WAVE);
        let slots = admission.limit(shared.compiled.load(Ordering::Relaxed) >= width, opening);
        if !super::super::object_store::ObjectStore::keeps() {
            break;
        }
        if slots == 0 {
            if last.elapsed() > Duration::from_secs(5) {
                break;
            }
            std::thread::park_timeout(REFRESH);
            continue;
        }
        completed_paths += shared.native.flush(vk, catalog);
        for id in events.pending() {
            forecast.tail.follow(id);
            forecast.routes.follow(id, &mut forecast.jobs, forecast.cursor, forecast.replayed);
        }
        while let Ok(done) = rx.try_recv() {
            occupied.leave(done);
        }
        let active = occupied.active;
        if active >= slots {
            let stalled = last.elapsed() >= Duration::from_millis(8);
            if stalled && slots > 1 && forecast.check_one(at, &programs, &shared) {
                continue;
            }
            match rx.recv_timeout(if stalled { REFRESH } else { Duration::from_millis(8) }) {
                Ok(done) => occupied.leave(done),
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            continue;
        }
        let follow = sent % 2 == 0 || forecast.cursor >= forecast.limit(at);
        let predict = sent % WAVE == WAVE / 2;
        let explore = forecast.frontier() < LEAD || (active < (slots / 3).max(1) && warm::loading());
        let guarded = active > 0 && (reserve || occupied.following != 0);
        let room = if guarded {
            compiler::loading_room(occupied.reserved)
        } else {
            HeavyRoom::Any
        };
        let queued = room == HeavyRoom::Full || deferred.is_some_and(|(job, _)| !room.fits(forecast.charge(job)));
        let mut following = false;
        let (job, distant) = if queued {
            let spare = if deferred.is_some() && sent >= fill_until { HeavyRoom::Full } else { room };
            if let Some(job) = forecast.fitting(spare) {
                (job, false)
            } else {
                if !forecast.check_one(at, &programs, &shared)
                    && let Ok(done) = rx.recv_timeout(Duration::from_millis(8))
                {
                    occupied.leave(done);
                }
                continue;
            }
        } else if let Some(work) = deferred.take() {
            work
        } else if let Some(job) = forecast.redirect(room, follow, predict) {
            (job, false)
        } else if occupied.following < admission.continuing
            && forecast.tail.upcoming()
            && warm::can_follow()
            && let Some(job) = forecast.tail.advance(
                if guarded { room } else { compiler::loading_room(occupied.reserved) },
                &forecast.charges,
            )
        {
            following = true;
            (job, false)
        } else if sent % 3 == 1 && let Some(job) = forecast.large() {
            (job, false)
        } else if sent % 3 != 0 && let Some(job) = forecast.critical(at) {
            (job, false)
        } else if let Some(job) = forecast.nearby(at) {
            (job, false)
        } else if active < slots.saturating_sub(1).max(1)
            && let Some(job) = forecast.prefetch(at, explore)
        {
            if forecast.prefetched == 1 {
                tracing::info!(cursor = forecast.cursor, frontier = forecast.frontier(), "NVK extending the loading queue in idle slots");
            }
            (job, true)
        } else if forecast.replayed < LEAD && active < (slots / 3).max(1) && let Some(job) = forecast.expensive() {
            (job, true)
        } else {
            if active == 0 && (last.elapsed() > Duration::from_secs(30)
                || forecast.jobs[forecast.cursor..].iter().all(Option::is_none))
            {
                break;
            }
            if let Ok(done) = rx.recv_timeout(Duration::from_millis(100)) {
                occupied.leave(done);
            }
            continue;
        };
        if forecast.aliases.remove(&job)
            && matches!(shared.probe(&programs, job, true), Some(Check::Ready | Check::Deferred))
        {
            bypassed_paths += 1;
            continue;
        }
        let charge = forecast.charge(job);
        if charge != 0 && !room.fits(charge) {
            deferred = Some((job, distant));
            fill_until = sent + slots;
            continue;
        }
        continued += usize::from(following);
        let ticket = Ticket(tx.clone(), occupied.enter(charge, following));
        let programs = Arc::clone(&programs);
        let shared = Arc::clone(&shared);
        let work = move || {
            let _ticket = ticket;
            warm::prefetch(|| shared.prepare(&programs, job));
        };
        if slots > width {
            admission.crew.submit(work);
        } else if following {
            compiler::follow(work);
        } else if distant {
            compiler::submit_later(work);
        } else {
            compiler::submit(work);
        }
        last = Instant::now();
        sent += 1;
    }
    drop(tx);
    while occupied.active > 0 && forecast.rebuilding && warm::progress().is_some() && warm::loading() {
        admission.limit(true, false);
        match rx.recv_timeout(REFRESH) {
            Ok(done) => occupied.leave(done),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
    admission.crew.heavy_limit(0);
    for _ in rx {}
    drop(admission.crew);
    completed_paths += shared.native.flush(vk, catalog);
    let variants: Vec<_> = shared.alternates.values().filter_map(|(id, key)| Some((*id, *key.get()?))).collect();
    let alternatives_ready = catalog.remember_predictions(vk.ctx.host().shader_facts.nvk_shader_version, &variants);
    tracing::info!(
        alternatives_ready,
        continued,
        completed_paths,
        bypassed_paths,
        sm120_imports = shared.imported.load(Ordering::Relaxed),
        native_builds = shared.native.built.load(Ordering::Relaxed),
        native_shared = shared.native.shared.load(Ordering::Relaxed),
        native_joined = shared.native.joined.load(Ordering::Relaxed),
        sent,
        peak_width = admission.peak,
        prefetched = forecast.prefetched,
        explored = forecast.explored,
        pulled = forecast.pulled,
        overtaken = forecast.routes.overtaken,
        rerouted = forecast.routes.rerouted,
        matched = forecast.routes.matched,
        revalidated = forecast.revalidated,
        large = forecast.started_large,
        bypassed = forecast.bypassed,
        binaries = shared.loaded.load(Ordering::Relaxed),
        prior_binaries = shared.prior.load(Ordering::Relaxed),
        by_spirv = shared.recovered.load(Ordering::Relaxed),
        compiled = shared.compiled.load(Ordering::Relaxed),
        restored = shared.restored.load(Ordering::Relaxed),
        failed = shared.failed.load(Ordering::Relaxed),
        seconds = started.elapsed().as_secs_f64(),
        "NVK shader lookahead finished"
    );
    let mut tail = std::mem::take(&mut forecast.tail);
    let remaining = deferred.into_iter().map(|(job, _)| job).chain(forecast.jobs.iter().flatten().copied());
    tail.inherit(&forecast.routes, remaining);
    drop(forecast);
    tail.run(Some(programs), shared, events);
}
