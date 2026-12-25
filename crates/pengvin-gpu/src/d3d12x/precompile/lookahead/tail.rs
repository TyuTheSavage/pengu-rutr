use super::super::super::object_store::catalog::WarmPaths;
use super::*;
use first_use::{LiveRequests, Request, Visit};

const REMEMBERED: usize = LEAD / 2;
const DISCOVERY: usize = WAVE;
const MAX_CODE: usize = 32 << 20;
pub(super) const WIDTH: usize = 2;

struct Target {
    rank: usize,
    earliest: usize,
    distance: usize,
    confirmations: usize,
    bundled: bool,
    job: Option<Job>,
    recipe: Option<Ready>,
}

impl Target {
    fn new(rank: usize, earliest: usize, bundled: bool) -> Self {
        Self {
            rank,
            earliest,
            distance: usize::MAX,
            confirmations: 0,
            bundled,
            job: None,
            recipe: None,
        }
    }

    fn due(&self, at: usize) -> bool {
        if self.bundled {
            self.confirmations >= 2
        } else {
            self.confirmations != 0 || at >= self.earliest
        }
    }
}

#[derive(Default)]
pub(super) struct Plan {
    pub(super) live: Option<LiveRequests>,
    targets: HashMap<Request, Target>,
    opening: HashMap<Job, Request>,
    exits: HashMap<Request, Vec<(Request, usize)>>,
}

fn normalize(visit: &Visit) -> Option<Request> {
    let mut u = Use::from_request(visit.id)?;
    first_use::to_host(std::slice::from_mut(&mut u));
    u.request()
}

impl Plan {
    pub(super) fn read(
        runs: &[Vec<Visit>],
        opening: &HashSet<Request>,
        history: &HashMap<[u8; 32], History>,
        bundle: HashMap<Request, usize>,
        paths: &mut WarmPaths<'_>,
        mut restored: impl FnMut(&[[u8; 32]]),
    ) -> Self {
        let mut plan = Self::default();
        let mut observed = HashSet::new();
        let mut landmarks = HashSet::new();
        let mut later = Vec::new();
        for (lane, run) in runs.iter().enumerate() {
            for (position, visit) in run.iter().enumerate() {
                let Some(id) = normalize(visit) else { continue };
                observed.insert(id);
                let Some((_, phase)) = visit.moment else {
                    continue;
                };
                let late = phase == 2 && run.len() >= LEAD && position + WAVE >= run.len();
                if phase < 3 && !late {
                    continue;
                }
                if !landmarks.insert(id) || opening.contains(&id) {
                    continue;
                }
                let wait = history.get(&visit.key).map_or(0, |past| past.waits);
                later.push((
                    wait < 250_000,
                    lane,
                    position / WAVE,
                    Reverse(wait),
                    position,
                    id,
                ));
            }
        }
        later.sort_unstable();
        for (i, &(_, lane, _, _, position, id)) in later.iter().enumerate() {
            if plan.targets.len() >= REMEMBERED {
                break;
            }
            if i.is_multiple_of(WAVE) {
                paths.load(later[i..].iter().take(WAVE).map(|entry| entry.5));
            }
            if let Some(inputs) = paths.get(&id) {
                restored(inputs);
                continue;
            }
            let earliest = if lane == 0 {
                position.saturating_sub(WAVE)
            } else {
                usize::MAX
            };
            plan.targets
                .insert(id, Target::new(plan.targets.len(), earliest, false));
        }
        if landmarks.is_empty() {
            return plan;
        }
        for run in runs {
            if plan.targets.is_empty() {
                break;
            }
            let mut anchors = VecDeque::new();
            for visit in run {
                let Some(id) = normalize(visit) else { continue };
                if plan.targets.contains_key(&id) {
                    for (distance, &anchor) in anchors.iter().rev().enumerate() {
                        plan.exits
                            .entry(anchor)
                            .or_default()
                            .push((id, distance + 1));
                    }
                }
                anchors.push_back(id);
                if anchors.len() > WAVE {
                    anchors.pop_front();
                }
            }
        }
        let mut anchors: Vec<_> = landmarks
            .iter()
            .filter_map(|id| Some((*bundle.get(id)?, *id)))
            .collect();
        anchors.sort_unstable();
        let mut unknown = Vec::new();
        for (id, position) in bundle {
            if id[32] == first_use::GRAPHICS || observed.contains(&id) || opening.contains(&id) {
                continue;
            }
            let end = anchors.partition_point(|&(at, _)| at < position);
            if end >= 2 && position - anchors[end - 2].0 <= WAVE {
                unknown.push((position - anchors[end - 2].0, position, id, end));
            }
        }
        unknown.sort_unstable();
        let mut discovered = 0;
        for (i, &(_, position, id, end)) in unknown.iter().enumerate() {
            if discovered >= DISCOVERY {
                break;
            }
            if i.is_multiple_of(WAVE) {
                paths.load(unknown[i..].iter().take(WAVE).map(|entry| entry.2));
            }
            if let Some(inputs) = paths.get(&id) {
                restored(inputs);
                continue;
            }
            discovered += 1;
            plan.targets
                .insert(id, Target::new(plan.targets.len(), usize::MAX, true));
            for &(at, anchor) in anchors[..end]
                .iter()
                .rev()
                .take_while(|&&(at, _)| position - at <= WAVE)
            {
                plan.exits
                    .entry(anchor)
                    .or_default()
                    .push((id, position - at));
            }
        }
        plan
    }

    pub(super) fn arm(&mut self) -> bool {
        if self.targets.is_empty() {
            return false;
        }
        if self.targets.values().all(|target| target.bundled) {
            let sources = self
                .targets
                .keys()
                .map(|id| id[..32].try_into().unwrap())
                .collect();
            self.live = Some(first_use::live_requests(sources));
        }
        true
    }

    pub(super) fn append(&self, uses: &mut Vec<Use>) {
        let mut ordered: Vec<_> = self.targets.iter().map(|(&id, t)| (t.rank, id)).collect();
        ordered.sort_unstable();
        uses.extend(
            ordered
                .into_iter()
                .filter_map(|(_, id)| Use::from_request(id)),
        );
    }

    pub(super) fn bind(&mut self, uses: &[Use], jobs: &[Option<Job>]) {
        for (u, job) in uses.iter().zip(jobs) {
            if let Some(target) = u.request().and_then(|id| self.targets.get_mut(&id)) {
                target.job = *job;
            }
        }
        self.targets.retain(|_, target| target.job.is_some());
    }

    pub(super) fn track(&mut self, job: Job, id: Request) {
        self.opening.insert(job, id);
    }

    pub(super) fn inherit(&mut self, routes: &Routes, remaining: impl Iterator<Item = Job>) {
        let opening = std::mem::take(&mut self.opening);
        for (index, job) in remaining.take(WAVE).enumerate() {
            let Some(&id) = opening.get(&job) else {
                continue;
            };
            if !routes.anchors.contains_key(&id) {
                continue;
            }
            let mut target = Target::new(REMEMBERED + DISCOVERY + index, 0, false);
            target.distance = 0;
            target.job = Some(job);
            self.targets.insert(id, target);
        }
    }

    pub(super) fn follow(&mut self, id: Request) {
        self.targets.remove(&id);
        if let Some(exits) = self.exits.remove(&id) {
            for (next, distance) in exits {
                if let Some(target) = self.targets.get_mut(&next) {
                    target.distance = target.distance.min(distance);
                    target.confirmations += 1;
                }
            }
        }
    }

    fn detach(&mut self, programs: &Programs) {
        let mut ordered: Vec<_> = self.targets.values_mut().collect();
        ordered.sort_unstable_by_key(|target| (target.distance, target.rank));
        let mut budget = MAX_CODE;
        for target in ordered {
            let Some(job) = target.job else { continue };
            let Ok(Ok(recipe)) =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(programs, job)))
            else {
                continue;
            };
            let size = match &recipe {
                Ready::Compute(cs, _) => cs.code.len(),
                Ready::Variant(pso, _) => {
                    let Some(stages) = pso.graphics_programs() else {
                        continue;
                    };
                    stages.iter().map(|(_, code, _)| code.raw_len()).sum()
                }
                _ => continue,
            };
            let Some(left) = budget.checked_sub(size) else {
                continue;
            };
            budget = left;
            target.recipe = Some(recipe);
        }
        self.targets.retain(|_, target| target.recipe.is_some());
    }

    fn next(&self, available: impl Fn(&Request, &Target) -> bool) -> Option<Request> {
        let at = first_use::requested();
        self.targets
            .iter()
            .filter(|(id, target)| target.due(at) && available(id, target))
            .min_by_key(|(_, target)| (target.distance.div_ceil(8), target.bundled, target.rank))
            .map(|(&id, _)| id)
    }

    pub(super) fn upcoming(&self) -> bool {
        !self.targets.is_empty()
    }

    pub(super) fn advance(&mut self, room: HeavyRoom, charges: &HashMap<Job, u64>) -> Option<Job> {
        let id = self.next(|_, target| {
            target.confirmations != 0
                && target
                    .job
                    .is_some_and(|job| room.fits(charges.get(&job).copied().unwrap_or_default()))
        })?;
        self.targets.remove(&id)?.job
    }

    pub(super) fn run(
        mut self,
        programs: Option<Arc<Programs>>,
        shared: Arc<Predictions>,
        events: LiveRequests,
    ) {
        if self.targets.is_empty() || warm::available() < 6 << 30 {
            return;
        }
        let Some(vk) = backend::initialized() else {
            return;
        };
        let Some(catalog) = &vk.object_store.catalog else {
            return;
        };
        for id in events.pending() {
            self.follow(id);
        }
        if let Some(programs) = programs {
            self.detach(&programs);
        }
        if self.targets.is_empty() {
            return;
        }
        let generation = vk.ctx.host().shader_facts.nvk_shader_version;
        let mut last = Instant::now();
        let (tx, rx) = mpsc::channel::<Option<(Request, [u8; 32])>>();
        let mut variants = Vec::new();
        let mut remembered = 0;
        let mut active = 0;
        let mut sent = 0;
        let mut discovered = 0;
        let mut overtaken = 0;
        tracing::info!(
            retained = self.targets.len(),
            "NVK following shader requests in gameplay"
        );
        while !self.targets.is_empty() && vk.keeps_objects() {
            let before = self.targets.len();
            for id in events.pending() {
                self.follow(id);
                last = Instant::now();
            }
            overtaken += before - self.targets.len();
            while let Ok(variant) = rx.try_recv() {
                active -= 1;
                variants.extend(variant);
            }
            shared.native.flush(vk, catalog);
            if self.targets.is_empty() || last.elapsed() > Duration::from_secs(1200) {
                break;
            }
            let next =
                self.next(|id, target| target.recipe.is_some() || events.program(id).is_some());
            if variants.len() >= WAVE || (!variants.is_empty() && next.is_none() && active == 0) {
                remembered += catalog.remember_predictions(generation, &variants);
                variants.clear();
            }
            if active < WIDTH
                && let Some(id) = next
                && warm::can_follow()
                && warm::available() >= 6 << 30
                && pengvin_linux::mem::available() >= 1024 << 20
                && compiler::loading_room(0) != HeavyRoom::Full
                && let Some(target) = self.targets.remove(&id)
            {
                sent += 1;
                active += 1;
                discovered += usize::from(target.bundled);
                let shared = Arc::clone(&shared);
                let program = events.program(&id);
                let ticket = Ticket(tx.clone(), None);
                compiler::follow(move || {
                    let mut done = ticket;
                    done.1 = warm::prefetch(|| {
                        let ready = match target.recipe {
                            Some(ready) => ready,
                            None => {
                                let cs = program?
                                    .upgrade()?
                                    .as_ref()
                                    .clone()
                                    .map_code(|blob| blob.bytes().into_owned());
                                Ready::Compute(Box::new(cs), id[32] == first_use::COUNTED)
                            }
                        };
                        shared
                            .prepare_ready(ready.key()?, ready, true)
                            .map(|key| (id, key))
                    });
                });
                continue;
            }
            let timeout = if next.is_some() || active != 0 {
                REFRESH
            } else {
                Duration::from_secs(5)
            };
            match events.wait(timeout) {
                Ok(request) => {
                    if let Some(id) = request {
                        let before = self.targets.len();
                        self.follow(id);
                        overtaken += before - self.targets.len();
                    }
                    last = Instant::now();
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        drop(tx);
        variants.extend(rx.into_iter().flatten());
        shared.native.flush(vk, catalog);
        remembered += catalog.remember_predictions(generation, &variants);
        tracing::info!(
            sent,
            discovered,
            overtaken,
            remembered,
            "NVK gameplay shader queue finished"
        );
    }
}
