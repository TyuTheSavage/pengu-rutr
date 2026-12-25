use super::{
    Recording,
    facts::Rows,
    path::{self, Part, Timeline},
};
use crate::schema::SWITCH_IN;
use serde_json::json;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

#[derive(Default)]
struct Stats {
    calls: u64,
    work: u64,
    cpu: u64,
    queued: u64,
    critical: u64,
    missing: u64,
    releases: u64,
    objects: u64,
    reused: u64,
    retried: u64,
    workers: BTreeMap<u32, u64>,
    savings: Savings,
}

#[derive(Default)]
struct Savings {
    half: i64,
    removed: i64,
    balanced: i64,
}

impl Savings {
    fn account(&mut self, graph: &Graph, selected: impl Fn(u64) -> bool) {
        self.half += graph.replay(&selected, 2, false);
        self.removed += graph.replay(&selected, u64::MAX, false);
        self.balanced += graph.replay(&selected, 1, true);
    }

    fn json(&self) -> serde_json::Value {
        json!({ "twice_as_fast": self.half, "removed": self.removed, "balanced": self.balanced })
    }
}

#[derive(Clone, Copy)]
struct Release {
    task: usize,
    at: u64,
    tail_cpu: u64,
}

struct Finish {
    at: u64,
    divisor: u64,
}

impl Release {
    fn shifted(&self, graph: &Graph, simulated: &[Finish]) -> u64 {
        let finish = &simulated[self.task];
        let end = graph.tasks[self.task].end;
        let tail = end.saturating_sub(self.at);
        let saved = self.tail_cpu - self.tail_cpu / finish.divisor;
        finish.at.saturating_sub(tail.saturating_sub(saved)) + self.at.saturating_sub(end)
    }
}

struct Task {
    family: u64,
    worker: usize,
    queue: usize,
    ready: u64,
    begin: u64,
    end: u64,
    parents: Vec<Release>,
    critical: u64,
    running: u64,
    published: bool,
    from_main: bool,
}

#[derive(Default)]
struct Graph {
    tasks: Vec<Task>,
    workers: Vec<u32>,
    pools: Vec<Vec<usize>>,
    missing: usize,
    edges: usize,
    exits: BTreeMap<(u64, u64), Release>,
}

impl Graph {
    fn replay(&self, select: impl Fn(u64) -> bool, divisor: u64, balance: bool) -> i64 {
        let mut ends = vec![0u64; self.workers.len()];
        let mut simulated = Vec::with_capacity(self.tasks.len());
        let mut observed = vec![0; self.workers.len()];
        let mut progress = Vec::<(u64, i64)>::with_capacity(self.exits.len());
        let mut waits = self.exits.iter().peekable();
        let advance = |progress: &mut Vec<(u64, i64)>,
                       &(from, to): &(u64, u64),
                       release: &Release,
                       simulated: &[Finish]| {
            let last = progress.last().map_or(0, |&(_, delta)| delta);
            let shifted = release.shifted(self, simulated);
            let delta = release.at as i64 - shifted as i64;
            progress.push((to, delta.min(last + (release.at - from) as i64)));
        };
        for task in &self.tasks {
            while let Some((key, release)) = waits.next_if(|(span, _)| span.1 <= task.begin) {
                advance(&mut progress, key, release, &simulated);
            }
            let published = task
                .parents
                .iter()
                .map(|p| p.at)
                .max()
                .unwrap_or(task.ready);
            let after_parents = task
                .parents
                .iter()
                .map(|p| p.shifted(self, &simulated))
                .max()
                .map(|t| t + task.ready.saturating_sub(published));
            let ready = if task.from_main {
                let n = progress.partition_point(|&(end, _)| end <= task.ready);
                let gain = progress[..n].last().map_or(0, |&(_, delta)| delta);
                task.ready
                    .saturating_add_signed(-gain)
                    .max(after_parents.unwrap_or(0))
            } else {
                after_parents.unwrap_or(task.ready)
            };
            let mut worker = task.worker;
            let selected = select(task.family);
            if balance && selected {
                for &other in &self.pools[task.queue] {
                    if ends[other].max(ready) < ends[worker].max(ready) {
                        worker = other;
                    }
                }
            }
            let gap = task
                .begin
                .saturating_sub(task.ready.max(observed[task.worker]));
            let begin = ends[worker].max(ready).saturating_add(gap);
            let divisor = if selected { divisor } else { 1 };
            let cost = task.end - task.begin - task.running + task.running / divisor;
            let end = begin + cost;
            ends[worker] = end;
            observed[task.worker] = task.end;
            simulated.push(Finish { at: end, divisor });
        }
        for (key, release) in waits {
            advance(&mut progress, key, release, &simulated);
        }
        progress.last().map_or(0, |&(_, delta)| delta)
    }
}

struct Critical {
    main: u32,
    on_path: Vec<Vec<(u64, u64)>>,
    running: Vec<Vec<(u64, u64)>>,
    waits: Vec<(u64, u64)>,
}

impl Critical {
    fn samples(
        &self,
        recording: &Recording,
        frames: Option<(u64, u64)>,
        intervals: &[Vec<(u64, u64)>],
        limit: usize,
        text: &mut String,
    ) -> Result<(u64, Vec<serde_json::Value>), String> {
        let (from, to) = recording.window(frames)?;
        let symbols = recording.symbols();
        let sampled = recording.sampled_by(from, to, |at, stream, sample| {
            let id = stream as usize;
            if sample < 2 || !path::inside(intervals.get(id)?, at) {
                return None;
            }
            Some((
                symbols.path_function[sample as usize],
                path::inside(&self.on_path[id], at),
            ))
        });
        let mut functions = HashMap::<u32, (u64, u64)>::new();
        for ((function, critical), count) in sampled {
            let entry = functions.entry(function).or_default();
            entry.0 += count;
            if critical {
                entry.1 += count;
            }
        }
        let total: u64 = functions.values().map(|f| f.0).sum();
        let mut functions = functions.into_iter().collect::<Vec<_>>();
        functions.sort_unstable_by_key(|&(key, (samples, _))| (std::cmp::Reverse(samples), key));
        if total > 0 {
            let _ = writeln!(
                text,
                "{total} samples in this family: where the worker was running"
            );
        }
        let mut details = Vec::new();
        for (id, (samples, critical)) in functions.into_iter().take(limit) {
            let share = 100. * samples as f64 / total as f64;
            let _ = writeln!(
                text,
                "{share:5.1}% {samples:6} {critical:6} on path  {}",
                symbols.short(id)
            );
            details.push(json!({"function":symbols.name(id),"module":symbols.module(id),"samples":samples,"critical_samples":critical}));
        }
        Ok((total, details))
    }

    fn load(recording: &Recording, frames: Option<(u64, u64)>) -> Result<Self, String> {
        let (from, to) = recording.window(frames)?;
        let inside = recording.frames_in(from, to);
        let first = inside.first().ok_or_else(|| "no frames here".to_owned())?;
        let last = inside.last().unwrap();
        let n = recording.threads.len();
        let main = (0..n as u32)
            .find(|&id| recording.label(id) == "title main")
            .ok_or_else(|| "no main thread in this recording".to_owned())?;
        let timeline = Timeline::load(recording, first.at, last.at + last.took);
        let followed = timeline.followed(recording, main, inside);
        let on_path = path::spans(
            &followed.segs,
            n,
            |seg| matches!(seg.part, Part::Run(id) if id != main),
        );
        let mut waits: Vec<_> = followed
            .waits
            .into_iter()
            .filter_map(|(id, lo, hi)| (id == main).then_some((lo, hi)))
            .collect();
        waits.sort_unstable();
        let running = timeline
            .switches
            .iter()
            .map(|changes| {
                let mut runs = Vec::new();
                let mut since = changes
                    .first()
                    .and_then(|&(_, how)| (how != SWITCH_IN).then_some(first.at));
                for &(at, how) in changes {
                    if how == SWITCH_IN {
                        since = Some(at);
                    } else if let Some(lo) = since.take()
                        && lo < at
                    {
                        runs.push((lo, at));
                    }
                }
                if let Some(lo) = since {
                    runs.push((lo, last.at + last.took));
                }
                runs
            })
            .collect();
        Ok(Self {
            main,
            on_path,
            running,
            waits,
        })
    }
}

fn column(rows: &Rows, i: usize, row: usize) -> u64 {
    rows.columns[i][row]
}

fn visit(
    recording: &Recording,
    frames: Option<(u64, u64)>,
    path: &Critical,
    mut consume: impl FnMut(&Graph, &Rows, &[usize]),
) -> Result<(), String> {
    let (from, to) = recording.window(frames)?;
    let inside = recording.frames_in(from, to);
    for chunk in inside.chunks(64) {
        let lo = chunk[0].at;
        let last = chunk.last().unwrap();
        let hi = last.at + last.took;
        let read = |name| {
            recording
                .table(name, lo, hi)
                .ok_or_else(|| "this recording has no worker graph".to_owned())
        };
        let runs = recording
            .table("worker tasks", lo, hi.saturating_add(30_000_000))
            .ok_or_else(|| "this recording has no worker graph".to_owned())?;
        let ready = recording
            .table("ready tasks", lo.saturating_sub(30_000_000), hi)
            .ok_or_else(|| "this recording has no ready times".to_owned())?;
        let edges = read("task edges")?;
        if runs.is_empty() {
            continue;
        }
        let mut order: Vec<usize> = (0..runs.len()).collect();
        order.sort_unstable_by_key(|&i| column(&runs, 2, i));
        let mut start = 0;
        let mut publication = 0;
        let mut edge = 0;
        let mut pending = HashMap::<u64, Vec<Release>>::new();
        let mut published = HashMap::<u64, (u64, Option<usize>, bool)>::new();
        let mut active = HashMap::<(u32, u64), usize>::new();
        for frame in chunk {
            let until = frame.at + frame.took;
            let mut graph = Graph::default();
            let mut retry = HashMap::<u64, usize>::new();
            pending.clear();
            published.retain(|_, (at, parent, from_main)| {
                *from_main = false;
                *parent = None;
                *at + 100_000_000 > frame.at
            });
            active.clear();
            while start < order.len() && column(&runs, 2, order[start]) < frame.at {
                start += 1;
            }
            let release = |graph: &Graph, task: usize, at: u64| {
                let t = &graph.tasks[task];
                let tail_cpu = if at < t.end {
                    let runs = &path.running[graph.workers[t.worker] as usize];
                    path::overlap(runs, at.max(t.begin), t.end).min(t.running)
                } else {
                    0
                };
                Release { task, at, tail_cpu }
            };
            let first = start;
            while start < order.len() {
                let row = order[start];
                let begin = column(&runs, 2, row);
                if begin >= until {
                    break;
                }
                start += 1;
                while edge < edges.len() && edges.t[edge] <= begin {
                    let key = (edges.stream[edge], column(&edges, 0, edge));
                    if let Some(&parent) = active.get(&key) {
                        pending
                            .entry(column(&edges, 1, edge))
                            .or_default()
                            .push(release(&graph, parent, edges.t[edge]));
                    }
                    edge += 1;
                }
                while publication < ready.len() && ready.t[publication] <= begin {
                    let id = column(&ready, 0, publication);
                    let parent = active
                        .get(&(ready.stream[publication], column(&ready, 1, publication)))
                        .copied();
                    published.insert(
                        id,
                        (
                            ready.t[publication],
                            parent,
                            ready.stream[publication] == path.main,
                        ),
                    );
                    publication += 1;
                }
                let task = column(&runs, 0, row);
                let mut parents = pending.remove(&task).unwrap_or_default();
                let previous = retry.remove(&task);
                let (published_at, from_main) =
                    if let Some((at, parent, main)) = published.remove(&task) {
                        if let Some(parent) = parent.or(previous) {
                            if let Some(t) = parents.iter_mut().find(|p| p.task == parent) {
                                *t = release(&graph, parent, at);
                            } else {
                                parents.push(release(&graph, parent, at));
                            }
                        }
                        (Some(at.max(frame.at)), main)
                    } else {
                        graph.missing += 1;
                        parents.clear();
                        (None, false)
                    };
                let stream = runs.stream[row];
                let worker = graph
                    .workers
                    .iter()
                    .position(|&w| w == stream)
                    .unwrap_or_else(|| {
                        graph.workers.push(stream);
                        graph.workers.len() - 1
                    });
                let queue = column(&runs, 3, row) as usize;
                if graph.pools.len() <= queue {
                    graph.pools.resize_with(queue + 1, Vec::new);
                }
                if !graph.pools[queue].contains(&worker) {
                    graph.pools[queue].push(worker);
                }
                if column(&runs, 5, row) == 0 {
                    retry.insert(task, graph.tasks.len());
                }
                active.insert((stream, task), graph.tasks.len());
                graph.edges += parents.len();
                let end = runs.t[row].min(until).max(begin);
                let critical = path::overlap(&path.on_path[stream as usize], begin, end);
                let running =
                    path::overlap(&path.running[stream as usize], begin, end).min(end - begin);
                graph.tasks.push(Task {
                    family: column(&runs, 1, row),
                    worker,
                    queue,
                    ready: published_at.unwrap_or(begin),
                    published: published_at.is_some(),
                    from_main,
                    critical,
                    running,
                    begin,
                    end,
                    parents,
                });
                if critical > 0 {
                    let id = graph.tasks.len() - 1;
                    let spans = &path.on_path[stream as usize];
                    let first = path.waits.partition_point(|&(_, to)| to <= begin);
                    for &(from, to) in path.waits[first..]
                        .iter()
                        .take_while(|&&(from, _)| from < end)
                    {
                        let limit = end.min(to);
                        let stop = spans.partition_point(|&(start, _)| start < limit);
                        if stop == 0 {
                            continue;
                        }
                        let at = spans[stop - 1].1.min(limit);
                        if at <= begin.max(from) {
                            continue;
                        }
                        let key = (from.max(frame.at), to.min(until));
                        if graph.exits.get(&key).is_none_or(|prior| prior.at < at) {
                            graph.exits.insert(key, release(&graph, id, at));
                        }
                    }
                }
            }
            consume(&graph, &runs, &order[first..start]);
        }
    }
    Ok(())
}

pub fn show(
    recording: &Recording,
    frames: Option<(u64, u64)>,
    family: Option<u64>,
    limit: usize,
    as_json: bool,
) -> Result<String, String> {
    let path = Critical::load(recording, frames)?;
    let mut all = HashMap::<u64, Stats>::new();
    let mut intervals = vec![Vec::new(); recording.threads.len()];
    let (mut total, mut missing, mut count, mut links) = (0usize, 0, 0, 0);
    visit(recording, frames, &path, |graph, rows, order| {
        if graph.tasks.is_empty() {
            return;
        }
        count += 1;
        missing += graph.missing;
        links += graph.edges;
        total += graph.tasks.len();
        for (task, &r) in graph.tasks.iter().zip(order) {
            if Some(task.family) == family {
                let stream = graph.workers[task.worker] as usize;
                intervals[stream].push((task.begin, task.end));
            }
            let stat = all.entry(task.family).or_default();
            stat.calls += 1;
            stat.work += task.end - task.begin;
            stat.cpu += task.running;
            stat.queued += task.begin - task.ready;
            stat.critical += task.critical;
            stat.missing += u64::from(!task.published);
            stat.retried += u64::from(column(rows, 5, r) == 0);
            stat.objects += column(rows, 6, r);
            stat.reused += column(rows, 7, r);
            *stat.workers.entry(graph.workers[task.worker]).or_default() += 1;
            if let Some(parent) = task.parents.iter().max_by_key(|p| p.at) {
                all.entry(graph.tasks[parent.task].family)
                    .or_default()
                    .releases += 1;
            }
        }
    })?;
    if count == 0 {
        return Err("no worker tasks in these frames".to_owned());
    }
    let mut selected: Vec<_> = all
        .into_iter()
        .filter(|(key, _)| family.is_none_or(|f| *key == f))
        .collect();
    selected.sort_unstable_by_key(|&(f, ref s)| (std::cmp::Reverse((s.critical, s.cpu)), f));
    selected.truncate(limit);
    let kinds: HashSet<_> = selected.iter().map(|&(key, _)| key).collect();
    let mut together = Savings::default();
    visit(recording, frames, &path, |graph, _, _| {
        if kinds.len() > 1 {
            together.account(graph, |kind| kinds.contains(&kind));
        }
        for (key, stats) in &mut selected {
            if !graph.tasks.iter().any(|task| task.family == *key) {
                continue;
            }
            stats.savings.account(graph, |kind| kind == *key);
        }
    })?;
    let mut text = format!(
        "{total} tasks in {count} frames, {links} dependencies, {missing} without a ready time\nms per frame: task durations, time on the simulation path, then modeled savings at its last tracked wait\n    family     calls  duration       cpu     queue      path  releases    objects    reused       2x    remove   balance\n"
    );
    let mut rows = Vec::new();
    let ms = |n: u64| n as f64 / (count as f64 * 1e6);
    let delta = |n: i64| n as f64 / (count as f64 * 1e6);
    for (kind, s) in selected {
        let _ = writeln!(
            text,
            "{kind:10x} {:9} {:9.3} {:9.3} {:9.3} {:9.3} {:9} {:10} {:9} {:8.3} {:9.3} {:9.3}",
            s.calls,
            ms(s.work),
            ms(s.cpu),
            ms(s.queued),
            ms(s.critical),
            s.releases,
            s.objects,
            s.reused,
            delta(s.savings.half),
            delta(s.savings.removed),
            delta(s.savings.balanced)
        );
        let mut row = json!({
            "family": format!("{kind:x}"),
            "calls": s.calls,
            "worker_ns": s.work,
            "cpu_ns": s.cpu,
            "critical_ns": s.critical,
            "missing_ready": s.missing,
            "queued_ns": s.queued,
            "releases": s.releases,
            "objects": s.objects,
            "reused": s.reused,
            "retried": s.retried,
            "workers": s.workers,
            "modeled_ns": s.savings.json()
        });
        if family.is_some() {
            let (total, details) = path.samples(recording, frames, &intervals, limit, &mut text)?;
            row["samples"] = json!(total);
            row["functions"] = json!(details);
        }
        rows.push(row);
    }
    let mut summary = json!({"frames":count,"tasks":total,"missing_ready":missing,"dependencies":links,"families":rows});
    if kinds.len() > 1 {
        let _ = writeln!(
            text,
            "these {} families together: 2x {:.3} ms, remove {:.3} ms, balance {:.3} ms",
            kinds.len(),
            delta(together.half),
            delta(together.removed),
            delta(together.balanced)
        );
        summary["together_ns"] = together.json();
    }
    Ok(if as_json { summary.to_string() } else { text })
}
