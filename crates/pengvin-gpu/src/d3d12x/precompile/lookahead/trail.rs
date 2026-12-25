use super::*;
use super::super::super::object_store::catalog::Catalog;

pub(in crate::d3d12x) struct Trail {
    uses: Vec<Use>,
    times: Vec<(usize, u64, u64)>,
    alternatives: Vec<branches::Branch>,
    tail: tail::Plan,
    rebuilding: bool,
    measured: usize,
    continued: usize,
    stages: HashSet<[u8; 32]>,
    direct: HashSet<[u8; 32]>,
    anchors: HashMap<usize, first_use::Request>,
    late: HashMap<[u8; 32], usize>,
    aliases: HashMap<[u8; 32], Vec<[u8; 32]>>,
}

#[derive(Default)]
struct Burst {
    first: usize,
    frame: Option<u64>,
    end: Option<i64>,
}

impl Burst {
    fn deadline(&mut self, at: usize, frame: Option<u64>, past: Option<History>) -> usize {
        if let Some(frame) = frame {
            if self.frame != Some(frame) {
                self.first = at;
                self.frame = Some(frame);
            }
        } else if let Some(h) = past {
            let start = h.used.saturating_sub(h.waits.min(120_000_000).div_ceil(1_000_000) as i64);
            if self.end.is_none_or(|end| start > end.saturating_add(1)) {
                self.first = at;
            }
            self.end = Some(self.end.map_or(h.used, |end| end.max(h.used)));
        }
        self.first
    }
}

impl Trail {
    pub(in crate::d3d12x) fn read(catalog: &Catalog, generation: u32, listed: &[StageInput]) -> Option<Self> {
        let (runs, current) = catalog.visits(Some(generation));
        let longest = runs.iter().map(Vec::len).max()?;
        let full = longest.min(FIRST_PASS).saturating_sub(4 * WAVE).max(LEAD);
        let last = runs.iter().position(|run| {
            run.len() >= full || (run.len() >= WAVE && run.iter().any(|v| v.moment.is_some_and(|(_, phase)| phase >= 3)))
        })?;
        let history = catalog.history();
        let memory = branches::Memory::read(&history, &runs);
        let mut seen = HashSet::new();
        let mut trail = Self {
            uses: Vec::new(),
            times: Vec::new(),
            alternatives: Vec::new(),
            tail: tail::Plan::default(),
            rebuilding: !current[0],
            measured: 0,
            continued: 0,
            stages: HashSet::new(),
            direct: HashSet::new(),
            anchors: HashMap::new(),
            late: HashMap::new(),
            aliases: HashMap::new(),
        };
        let mut prefix = 0usize;
        for (lane, run) in runs.iter().take(last + 1).enumerate() {
            let mut burst = Burst { first: trail.uses.len(), ..Burst::default() };
            let skip = prefix.saturating_sub(4 * WAVE);
            prefix = prefix.max(run.len());
            let mut playing = 0;
            for visit in run.iter().skip(skip) {
                if visit.moment.is_some_and(|(_, phase)| phase >= 3) {
                    playing += 1;
                    if playing > WAVE {
                        break;
                    }
                }
                let Some(mut u) = Use::from_request(visit.id) else { continue };
                first_use::to_host(std::slice::from_mut(&mut u));
                let Some(id) = u.request() else { continue };
                if !seen.insert(id) {
                    continue;
                }
                u.key = if visit.key == [0; 32] { memory.key(&id) } else { visit.key };
                let past = history.get(&u.key).copied();
                let frame = visit.moment.map(|(frame, _)| frame);
                let deadline = burst.deadline(trail.uses.len(), frame, past);
                trail.measured += usize::from(frame.is_some() && visit.id == id);
                trail.continued += usize::from(lane != 0);
                trail.times.push((deadline, past.map_or(0, |h| h.waits), 0));
                trail.uses.push(u);
            }
        }
        if trail.uses.len() < WAVE {
            return None;
        }
        let mut known = catalog.predicted_variants(generation);
        for (run, same_compiler) in runs.iter().zip(current).rev() {
            if same_compiler {
                for visit in run {
                    if visit.moment.is_some() && visit.key != [0; 32] {
                        known.insert(visit.id, visit.key);
                    }
                }
            }
        }
        let mut paths = catalog.warm_paths(known, listed);
        paths.load(trail.uses.iter().filter_map(Use::request));
        for (i, u) in trail.uses.iter_mut().enumerate() {
            let Some(id) = u.request() else { continue };
            let Some(inputs) = paths.get(&id) else { continue };
            trail.direct.extend(inputs.iter().copied());
            trail.anchors.insert(i, id);
            u.origin = None;
        }
        let bundle = first_use::bundled_requests(&Default::default());
        trail.alternatives = memory.branches(&seen, &bundle);
        seen.extend(trail.alternatives.iter().map(|branch| branch.id));
        paths.load(trail.alternatives.iter().map(|branch| branch.id));
        let mut restored = |inputs: &[[u8; 32]]| {
            for &input in inputs {
                let rank = trail.late.len();
                trail.late.entry(input).or_insert(rank);
            }
        };
        trail.alternatives.retain(|branch| {
            let Some(inputs) = paths.get(&branch.id) else { return true };
            restored(inputs);
            false
        });
        trail.tail = tail::Plan::read(&runs, &seen, &history, bundle, &mut paths, restored);
        drop(paths);
        let variants = trail.uses.iter().filter(|u| u.origin.is_some()).map(|u| u.key).filter(|key| *key != [0; 32]);
        let (stages, costs, aliases) = catalog.requested_stages(variants);
        trail.stages = stages;
        trail.aliases = aliases;
        if let Some(vk) = backend::initialized() {
            trail.rebuilding |= trail.continued >= WAVE
                || trail.stages.iter().filter(|key| !vk.object_is_stored(key)).nth(WAVE - 1).is_some();
        }
        trail.stages.extend(trail.direct.iter().copied());
        let mut waits = HashMap::<_, u64>::new();
        for (u, &(_, wait, _)) in trail.uses.iter().zip(&trail.times) {
            if let Some(owners) = trail.aliases.get(&u.key) {
                for &owner in owners {
                    let delay = waits.entry(owner).or_default();
                    *delay = (*delay).max(wait);
                }
            }
        }
        for (u, (_, wait, cost)) in trail.uses.iter().zip(&mut trail.times) {
            *cost = costs.get(&u.key).copied().unwrap_or_default();
            *wait = (*wait).max(waits.get(&u.key).copied().unwrap_or_default());
        }
        Some(trail)
    }

    pub(in crate::d3d12x) fn stages(&self) -> &HashSet<[u8; 32]> {
        &self.stages
    }

    pub(in crate::d3d12x) fn late_rank(&self, key: &[u8; 32]) -> Option<usize> {
        self.late.get(key).copied()
    }

    pub(in crate::d3d12x) fn direct(&self, key: &[u8; 32]) -> bool {
        self.direct.contains(key)
    }

    pub(in crate::d3d12x) fn remaining(&self) -> usize {
        self.uses.len() - self.anchors.len()
    }

    pub(in crate::d3d12x) fn retain_missing(&mut self) -> bool {
        if self.remaining() == 0 {
            self.uses.clear();
            self.times.clear();
            self.anchors.clear();
            self.measured = 0;
        }
        !self.uses.is_empty() || !self.alternatives.is_empty() || self.tail.arm()
    }

    pub(in crate::d3d12x) fn run(mut self, game: &Path) -> Result<(), String> {
        if let Some(events) = self.tail.live.take() {
            if let Some(catalog) = backend::initialized().and_then(|vk| vk.object_store.catalog.as_ref()) {
                let shared = Predictions { blocked: catalog.blocked(), ..Predictions::default() };
                self.tail.run(None, Arc::new(shared), events);
            }
            return Ok(());
        }
        let events = first_use::live_requests(HashSet::new());
        let observed = self.uses.len();
        let mut exits = HashMap::new();
        for branch in self.alternatives {
            if let Some(u) = Use::from_request(branch.id) {
                exits.insert(branch.id, branch.anchors);
                self.uses.push(u);
            }
        }
        let immediate = self.uses.len();
        self.tail.append(&mut self.uses);
        let programs = Programs::prediction(game, self.uses, true)?;
        let (_, jobs, _) = plan_jobs(&programs, true);
        self.tail.bind(&programs.uses[immediate..], &jobs[immediate..]);
        let mut forecast = Forecast { rebuilding: self.rebuilding, tail: self.tail, ..Forecast::default() };
        let mut urgent = Vec::new();
        let mut work = Vec::new();
        let mut rates = Vec::new();
        let mut owners = HashSet::new();
        let mut seen = HashSet::new();
        for (i, job) in jobs.into_iter().enumerate() {
            if i < observed {
                forecast.timeline.push(forecast.jobs.len());
            }
            let Some(job) = job.filter(|job| seen.insert(*job)) else { continue };
            let Some(id) = programs.uses[i].request() else { continue };
            if i >= observed {
                let estimate = classify_job(&programs, job);
                forecast.size(job, estimate.estimated_spirv_words, estimate.weight == JobWeight::Heavy);
                forecast.predictions.insert(job, id);
                if i >= immediate {
                    continue;
                }
            }
            let index = forecast.jobs.len();
            let mut positions = [None; TRACKS];
            positions[0] = (i < observed).then_some(i);
            forecast.routes.add(id, index, positions);
            forecast.tail.track(job, id);
            forecast.jobs.push(Some(job));
            if i >= observed {
                for anchor in exits.remove(&id).into_iter().flatten() {
                    forecast.routes.exits.entry(anchor).or_default().push(index);
                }
                forecast.alternates.push_back(index);
                continue;
            }
            for at in i.saturating_sub(WAVE / 2)..i {
                if let Some(&signal) = self.anchors.get(&at) {
                    forecast.routes.exits.entry(signal).or_default().push(index);
                }
            }
            let key = programs.uses[i].key;
            let duplicate = key != [0; 32] && !owners.insert(key);
            if duplicate || self.aliases.get(&key).is_some_and(|keys| keys.iter().all(|owner| owners.contains(owner))) {
                if self.rebuilding && programs.uses[i].kind != first_use::GRAPHICS {
                    let estimate = classify_job(&programs, job);
                    forecast.size(job, estimate.estimated_spirv_words, estimate.weight == JobWeight::Heavy);
                }
                forecast.aliases.insert(job);
                continue;
            }
            let (deadline, wait, cost) = self.times[i];
            let deadline = forecast.timeline[deadline];
            if self.rebuilding {
                let words = if programs.uses[i].kind == first_use::GRAPHICS {
                    0
                } else {
                    let estimate = classify_job(&programs, job);
                    forecast.size(job, estimate.estimated_spirv_words, estimate.weight == JobWeight::Heavy);
                    estimate.estimated_spirv_words
                };
                if words >= compiler::HEAVY_SPIRV_WORDS_THRESHOLD && cost > 0 {
                    rates.push(cost.div_ceil(words as u64));
                }
                work.push((index, deadline, cost.max(wait), words));
            }
            let wait = wait.max(cost / 8);
            if wait >= 16_000 {
                urgent.push((deadline, Reverse(wait), index));
            }
        }
        rates.sort_unstable();
        let rate = rates.get(rates.len() / 2).copied().unwrap_or_default();
        let mut large = Vec::new();
        for (index, deadline, recorded, words) in work {
            let estimate = recorded.max((words as u64).saturating_mul(rate));
            if estimate >= 1_000_000 || words >= 4 * compiler::HEAVY_SPIRV_WORDS_THRESHOLD {
                large.push((deadline / (LEAD / 2), Reverse(estimate), deadline, index));
            }
        }
        large.sort_unstable();
        forecast.large = large.into_iter().map(|(_, _, _, i)| i).collect();
        urgent.sort_unstable();
        forecast.priority = urgent.into_iter().map(|(deadline, _, i)| (deadline, i)).collect();
        forecast.inferred = forecast.alternates.len();
        forecast.replayed = forecast.jobs.len() - forecast.inferred;
        forecast.timeline.push(forecast.replayed);
        tracing::info!(
            observed,
            direct_paths = self.anchors.len(),
            shared_paths = forecast.aliases.len(),
            alternatives = forecast.inferred,
            framed = self.measured,
            continued = self.continued,
            urgent = forecast.priority.len(),
            rebuilding = self.rebuilding,
            large = forecast.large.len(),
            "NVK preparing only the title's path to gameplay"
        );
        issue(Arc::new(programs), forecast, events);
        Ok(())
    }
}
