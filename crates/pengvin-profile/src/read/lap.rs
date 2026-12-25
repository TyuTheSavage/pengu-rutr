mod effect;

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::ops::Range;

use pengvin_probe::facts::{PieceUse, TurnKind};
use serde_json::{Value, json};

use super::gpu::{self, Groups};
use super::stretch::{self, Kind};
use super::text::{clock, grouped, joined, ms, percent};
use super::{FrameTime, Recording, context, holds, path};
use effect::{Block as Measured, Effect, effects};

const SETTLES: usize = 5;
const LEAST: usize = 5;
const RATED: usize = 60;
const TOP: usize = 8;
const LISTED: usize = 10;
const SURE: f64 = 3.0;
const HINT: f64 = 2.0;
const MARGIN: f64 = 1.96;
const STALLED: f64 = 0.01;
const CARD: &str = "the card's graphics engine";
const TIMES: [fn(&Shown) -> u64; 3] = [|frame| frame.took, |frame| frame.card, |frame| frame.cpu];

struct Shown {
    at: u64,
    took: u64,
    cpu: u64,
    card: u64,
    draws: u64,
    urgent: u64,
}

struct Block {
    kind: TurnKind,
    from: u64,
    to: u64,
    off: Vec<u64>,
    frames: Range<usize>,
    counted: Range<usize>,
    dirty: Vec<String>,
}

impl Block {
    fn clean(&self) -> bool {
        self.kind == TurnKind::Clean && self.dirty.is_empty()
    }
}

struct Piece {
    id: u64,
    name: String,
    used: Option<PieceUse>,
    times: usize,
    frame: Option<Effect>,
    card: Option<Effect>,
    cpu: Option<Effect>,
}

#[derive(Default)]
struct Rate {
    name: String,
    frames: usize,
    counted: u64,
    length: u64,
    low: Option<f64>,
    cpu: Option<f64>,
    card: Option<f64>,
}

impl Rate {
    fn mean(&self) -> Option<f64> {
        (self.frames >= RATED).then(|| self.counted as f64 / 1e6 / self.frames as f64)
    }
}

struct Dirty {
    from: u64,
    to: u64,
    frames: usize,
    took: u64,
    why: Vec<String>,
}

struct Lap {
    from: u64,
    to: u64,
    over: bool,
    scenes: Vec<(String, u64, u64)>,
    shown: Vec<Shown>,
    blocks: Vec<Block>,
}

fn shown(recording: &Recording) -> Vec<Shown> {
    let Some(rows) = recording.table_unsorted("shown frames") else {
        return Vec::new();
    };
    let get = |name: &str| recording.column("shown frames", &rows, name);
    let (ago, cpu, card, draws, urgent) = (get("ago"), get("cpu"), get("card"), get("draws"), get("urgent"));
    let mut out: Vec<Shown> = (0..rows.len())
        .map(|i| Shown { at: rows.t[i].saturating_sub(ago[i]), took: 0, cpu: cpu[i], card: card[i], draws: draws[i], urgent: urgent[i] })
        .collect();
    out.sort_unstable_by_key(|frame| frame.at);
    for i in 1..out.len() {
        out[i].took = out[i].at - out[i - 1].at;
    }
    out
}

fn grown(counter: &[(u64, u64)], from: u64, to: u64) -> f64 {
    let at = |t: u64| -> f64 {
        let next = counter.partition_point(|&(at, _)| at <= t);
        let Some(&(before, low)) = next.checked_sub(1).and_then(|at| counter.get(at)) else {
            return counter.first().map_or(0.0, |&(_, value)| value as f64);
        };
        match counter.get(next) {
            Some(&(after, high)) => low as f64 + (high as f64 - low as f64) * (t - before) as f64 / (after - before).max(1) as f64,
            None => low as f64,
        }
    };
    (at(to) - at(from)).max(0.0)
}

impl Lap {
    fn read(recording: &Recording) -> Result<Self, String> {
        let turns = recording.table("turns", 0, u64::MAX).filter(|rows| !rows.is_empty()).ok_or_else(|| {
            if !recording.in_turns() {
                return "no lap in this recording: make one with cargo profiling benchmark --profiling".to_owned();
            }
            format!("{} {:.0} s after it opened, before the lap began{}", went(recording), recording.ended as f64 / 1e9, code(recording))
        })?;
        let kinds = recording.column("turns", &turns, "kind");
        let shown = shown(recording);
        let last = shown.last().map_or(recording.ended, |frame| frame.at);
        let instruments = recording.instruments();
        let mut blocks: Vec<Block> = Vec::new();
        let (mut to, mut over) = (last.max(turns.t[0]), false);
        for (i, &from) in turns.t.iter().enumerate() {
            let Some(kind) = TurnKind::from_value(kinds[i]) else {
                continue;
            };
            if kind == TurnKind::Over {
                (to, over) = (from, true);
                break;
            }
            let end = turns.t.get(i + 1).copied().unwrap_or(last).max(from);
            let frames = shown.partition_point(|frame| frame.at <= from)..shown.partition_point(|frame| frame.at <= end);
            let steady = kind == TurnKind::Clean && blocks.last().is_some_and(|before| before.kind == TurnKind::Clean);
            let mut first = frames.start + if steady { 0 } else { SETTLES };
            for &(_, _, turned) in instruments.iter().filter(|&&(_, began, turned)| began <= end && turned >= from) {
                first = first.max(shown.partition_point(|frame| frame.at < turned) + 1);
            }
            let counted = if kind == TurnKind::Recorded { frames.end..frames.end } else { first.min(frames.end)..frames.end };
            blocks.push(Block { kind, from, to: end, off: turns.list(i).to_vec(), frames, counted, dirty: Vec::new() });
        }
        let from = turns.t[0];
        let scenes = stretch::stops(recording)
            .into_iter()
            .filter(|(.., kind)| *kind == Kind::At)
            .map(|(began, ended, _, name, _)| (name, began, ended.min(to)))
            .filter(|&(_, began, ended)| began < ended)
            .collect();
        let mut lap = Self { from, to, over, scenes, shown, blocks };
        lap.judge(recording);
        Ok(lap)
    }

    fn judge(&mut self, recording: &Recording) {
        let system = recording.system();
        let counter = |name: &str| system.iter().find(|(found, ..)| found == name).map(|(.., values)| values.as_slice());
        let threads = recording.meta.get("machine.threads").and_then(|text| text.parse::<f64>().ok()).unwrap_or(0.0);
        let most = (threads / 10.0).max(1.0);
        for block in self.blocks.iter_mut().filter(|block| block.kind != TurnKind::Recorded) {
            let urgent: u64 = self.shown[block.frames.clone()].iter().map(|frame| frame.urgent).sum();
            if urgent > 0 {
                block.dirty.push("the title waited for shaders to compile".to_owned());
            }
            let length = (block.to - block.from).max(1) as f64;
            if let (Some(all), Some(title), Some(ours)) = (counter("machine cpu"), counter("title process cpu"), counter("recorder cpu")) {
                let others = grown(all, block.from, block.to) - grown(title, block.from, block.to) - grown(ours, block.from, block.to);
                if others * 1000.0 / length > most {
                    block.dirty.push(format!("other programs used more than {most:.1} cores"));
                }
            }
            if counter("memory pressure").is_some_and(|stalled| grown(stalled, block.from, block.to) * 1000.0 / length > STALLED) {
                block.dirty.push("the computer was short of memory".to_owned());
            }
        }
    }

    fn rate(&self, name: &str, from: u64, to: u64) -> Rate {
        let inside: Vec<&Shown> = self
            .blocks
            .iter()
            .filter(|block| block.clean() && block.from < to && block.to > from)
            .flat_map(|block| &self.shown[block.counted.clone()])
            .filter(|frame| frame.took > 0 && frame.at > from && frame.at <= to)
            .collect();
        let mut took: Vec<u64> = inside.iter().map(|frame| frame.took).collect();
        took.sort_unstable();
        let slowest = took.len().div_ceil(100);
        let mean = |value: fn(&Shown) -> u64| {
            let known: Vec<u64> = inside.iter().map(|frame| value(frame)).filter(|&value| value > 0).collect();
            (known.len() >= RATED).then(|| known.iter().sum::<u64>() as f64 / 1e6 / known.len() as f64)
        };
        Rate {
            name: name.to_owned(),
            frames: took.len(),
            counted: took.iter().sum(),
            length: to.saturating_sub(from),
            low: (took.len() >= 100).then(|| 1e9 * slowest as f64 / took[took.len() - slowest..].iter().sum::<u64>() as f64),
            cpu: mean(|frame| frame.cpu),
            card: mean(|frame| frame.card),
        }
    }

    fn rates(&self) -> Vec<Rate> {
        let scenes = self.scenes.iter().map(|(name, from, to)| self.rate(name, *from, *to));
        scenes.chain([self.rate("the lap", self.from, self.to)]).collect()
    }

    fn dirty(&self) -> Vec<Dirty> {
        let mut out: Vec<Dirty> = Vec::new();
        for block in self.blocks.iter().filter(|block| !block.dirty.is_empty()) {
            let frames = &self.shown[block.frames.clone()];
            let (count, took) = (frames.len(), frames.iter().map(|frame| frame.took).sum::<u64>());
            match out.last_mut() {
                Some(last) if last.to == block.from && last.why == block.dirty => {
                    last.to = block.to;
                    last.frames += count;
                    last.took += took;
                }
                _ => out.push(Dirty { from: block.from, to: block.to, frames: count, took, why: block.dirty.clone() }),
            }
        }
        out
    }

    fn pieces(&self, recording: &Recording) -> Vec<Piece> {
        let Some(rows) = recording.table("pieces", 0, u64::MAX) else {
            return Vec::new();
        };
        let code = recording.facts.get("pieces").map_or(0, |def| def.code);
        let (ids, used) = (recording.column("pieces", &rows, "id"), recording.column("pieces", &rows, "used"));
        let mut by: BTreeMap<u64, Option<PieceUse>> = BTreeMap::new();
        for (&id, &used) in ids.iter().zip(used) {
            by.insert(id, PieceUse::from_value(used));
        }
        let turned: Vec<u64> = by.iter().filter(|(_, used)| **used == Some(PieceUse::Turns)).map(|(&id, _)| id).collect();
        let mut fits = [(); 3].map(|()| Vec::new());
        for (index, block) in self.blocks.iter().enumerate() {
            let frames = &self.shown[block.counted.clone()];
            if block.kind == TurnKind::Recorded || !block.dirty.is_empty() || frames.len() < LEAST {
                continue;
            }
            let trimmed = |value: fn(&Shown) -> u64| {
                let mut known: Vec<u64> = frames.iter().map(value).filter(|&value| value > 0).collect();
                known.sort_unstable();
                let drop = known.len() / 10;
                let kept = &known[drop..known.len() - drop];
                if kept.len() < LEAST { f64::NAN } else { kept.iter().sum::<u64>() as f64 / 1e6 / kept.len() as f64 }
            };
            let guide = frames.iter().map(|frame| frame.draws).sum::<u64>() as f64 / 1e3 / frames.len() as f64;
            let off: Vec<bool> = turned.iter().map(|id| block.off.contains(id)).collect();
            for (fit, value) in fits.iter_mut().zip(TIMES) {
                fit.push(Measured { at: index as u64, off: off.clone(), guide, took: trimmed(value) });
            }
        }
        let times: HashMap<u64, usize> = turned.iter().enumerate().map(|(at, &id)| (id, fits[0].iter().filter(|block| block.off[at]).count())).collect();
        let [frame, card, cpu] = fits.map(|fit| effects(fit, turned.len()));
        let mut out: Vec<Piece> = by
            .into_iter()
            .map(|(id, used)| {
                let at = turned.iter().position(|&turned| turned == id);
                let effect = |of: &[Option<Effect>]| at.and_then(|at| of[at]);
                Piece {
                    id,
                    name: recording.entity_name(code, id).unwrap_or_else(|| format!("piece {id}")),
                    used,
                    times: times.get(&id).copied().unwrap_or(0),
                    frame: effect(&frame),
                    card: effect(&card),
                    cpu: effect(&cpu),
                }
            })
            .collect();
        out.sort_by(|a, b| {
            let value = |piece: &Piece| piece.frame.map_or(f64::NEG_INFINITY, |effect| effect.value);
            verdict(b).0.cmp(&verdict(a).0).then_with(|| value(b).total_cmp(&value(a))).then_with(|| a.name.cmp(&b.name))
        });
        out
    }

    fn recorded(&self, recording: &Recording) -> Vec<FrameTime> {
        recording
            .frames_in(self.from, self.to)
            .iter()
            .filter(|frame| frame.at + frame.took <= self.to && recording.steady_stamps(frame.frame).is_some())
            .copied()
            .collect()
    }
}

struct Spent {
    name: String,
    took: Vec<u64>,
    with: Vec<(String, u64)>,
    waits: Vec<(String, u64)>,
}

struct Places {
    frames: Vec<u64>,
    length: Vec<u64>,
    stages: Vec<Spent>,
    functions: Vec<(String, String, u64)>,
    sampled: u64,
    unsampled: Option<String>,
    passes: Vec<(String, u64)>,
    programs: Vec<(String, u64)>,
    drawn: u64,
}

fn ranked(by: HashMap<String, u64>) -> Vec<(String, u64)> {
    let mut all: Vec<(String, u64)> = by.into_iter().collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    all
}

fn places(recording: &Recording, lap: &Lap) -> Result<Places, String> {
    let frames = lap.recorded(recording);
    if frames.is_empty() {
        return Err("the lap has no recorded stretch".to_owned());
    }
    let held = holds::over(recording, &frames)?;
    let scene = |at: u64| lap.scenes.iter().position(|&(_, from, to)| from <= at && at < to);
    let split = |by_frame: &[u64]| {
        let mut out = vec![0; lap.scenes.len() + 1];
        for (frame, took) in held.inside.iter().zip(by_frame) {
            if let Some(scene) = scene(frame.at) {
                out[scene] += took;
            }
            out[lap.scenes.len()] += took;
        }
        out
    };
    let waits = |list: &[(String, u64, Vec<(String, u64)>)]| list.iter().map(|(who, took, _)| (who.clone(), *took)).collect();
    let mut stages: Vec<Spent> = held
        .stages
        .iter()
        .map(|stage| Spent {
            name: stage.what.split(':').next().unwrap_or(&stage.what).to_owned(),
            took: split(&stage.by_frame),
            with: stage.parts.clone(),
            waits: waits(&stage.waits),
        })
        .collect();
    if let Some(card) = &held.card {
        stages.push(Spent { name: CARD.to_owned(), took: split(&card.by_frame), with: card.owners.clone(), waits: waits(&card.waits) });
    }
    let last = lap.scenes.len();
    stages.sort_by_key(|stage| std::cmp::Reverse(stage.took[last]));
    let runs = holds::runs(&held.inside);
    let (from, to) = (runs.first().map_or(0, |run| run.0), runs.last().map_or(0, |run| run.1));
    let symbols = recording.symbols();
    let mut functions: HashMap<u32, u64> = HashMap::new();
    for (stack, samples) in recording.sampled_by(from, to, |at, _, stack| path::inside(&runs, at).then_some(stack)) {
        *functions.entry(symbols.path_function[stack as usize]).or_default() += samples * recording.period();
    }
    let sampled: u64 = functions.values().sum();
    let unsampled = (sampled == 0).then(|| {
        stages.retain(|stage| stage.name == CARD);
        let off = recording.summary.get("sampler").filter(|sampler| sampler.starts_with("off"));
        off.map_or_else(|| "the sampler saw none of the title's threads".to_owned(), |off| format!("the sampler was {off}"))
    });
    let mut functions: Vec<(String, String, u64)> =
        functions.into_iter().map(|(function, took)| (symbols.short(function), symbols.module(function).to_owned(), took)).collect();
    functions.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let card = recording.card();
    let (mut passes, mut programs) = (Groups::new(recording, gpu::By::Pass), Groups::new(recording, gpu::By::Shader));
    let (mut by_pass, mut by_program, mut drawn) = (HashMap::<u32, u64>::new(), HashMap::<u32, u64>::new(), 0);
    card.commands(recording, from, to, |command| {
        let took = path::overlap(&runs, command.began, command.ended);
        if took > 0 && !command.isolated {
            *by_pass.entry(passes.of(command)).or_default() += took;
            *by_program.entry(programs.of(command)).or_default() += took;
            drawn += took;
        }
    });
    let named = |by: HashMap<u32, u64>, labels: &[String]| ranked(by.into_iter().map(|(group, took)| (labels[group as usize].clone(), took)).collect());
    Ok(Places {
        frames: split(&vec![1; held.inside.len()]),
        length: split(&held.inside.iter().map(|frame| frame.took).collect::<Vec<_>>()),
        stages,
        functions,
        sampled,
        unsampled,
        passes: named(by_pass, &passes.labels),
        programs: named(by_program, &programs.labels),
        drawn,
    })
}

fn verdict(piece: &Piece) -> (u8, String) {
    if piece.frame.is_none() {
        return (0, "too few turns to tell".to_owned());
    }
    for (sure, least, saves, costs) in [(2, SURE, "saves", "costs"), (1, HINT, "may save", "may cost")] {
        for (effect, what) in [(piece.frame, "frame time"), (piece.card, "card time"), (piece.cpu, "cpu time")] {
            if let Some(Effect { value, error }) = effect
                && value.abs() >= least * error
            {
                return (sure, format!("{} {what}", if value > 0.0 { saves } else { costs }));
            }
        }
    }
    (0, "within the margin".to_owned())
}

fn signed(effect: Option<Effect>) -> String {
    effect.map_or_else(|| "-".to_owned(), |effect| format!("{:+.2} ±{:.2}", effect.value, MARGIN * effect.error))
}

fn number(value: Option<f64>, digits: usize) -> String {
    value.map_or_else(|| "-".to_owned(), |value| format!("{value:.digits$}"))
}

fn named(pieces: &[Piece], used: PieceUse) -> Vec<&str> {
    pieces.iter().filter(|piece| piece.used == Some(used)).map(|piece| piece.name.as_str()).collect()
}

fn opened(recording: &Recording) -> Vec<String> {
    let mut out: Vec<String> = context::context(recording)
        .into_iter()
        .filter_map(|(key, value)| {
            let read_once = key.starts_with("experiments.") || ["title.console", "title.affinity", "title.fast_simulation", "title.fast_lighting"].contains(&key.as_str());
            read_once.then(|| format!("{}={value}", key.split_once('.').map_or(key.as_str(), |(_, name)| name)))
        })
        .collect();
    out.sort();
    out
}

fn wrapped(out: &mut String, head: &str, names: &[impl AsRef<str>]) {
    const WIDTH: usize = 118;
    let mut line = format!("  {head}: ");
    for (at, name) in names.iter().enumerate() {
        let name = name.as_ref();
        if line.chars().count() + name.chars().count() + 1 > WIDTH {
            let _ = writeln!(out, "{}", line.trim_end());
            line = "    ".to_owned();
        }
        line.push_str(name);
        line.push_str(if at + 1 < names.len() { ", " } else { "" });
    }
    let _ = writeln!(out, "{line}");
}

fn code(recording: &Recording) -> String {
    recording.summary.get("exit_code").map_or_else(String::new, |code| format!(", exit code {code}"))
}

fn went(recording: &Recording) -> &'static str {
    match recording.summary.get("outcome").map(String::as_str) {
        None => "the recording was cut short",
        Some("device_lost") => "the title lost the card",
        Some("exited") => "the title closed",
        Some(_) => "the title went down",
    }
}

fn ending(recording: &Recording, lap: &Lap) -> Option<String> {
    let into = (lap.to - lap.from) as f64 / 1e9;
    (!lap.over).then(|| format!("{} {into:.1} s into the lap{}: what it flew until then is below", went(recording), code(recording)))
}

pub fn lap(recording: &Recording, as_json: bool) -> Result<String, String> {
    let lap = Lap::read(recording)?;
    let (rates, dirty, pieces) = (lap.rates(), lap.dirty(), lap.pieces(recording));
    let places = places(recording, &lap);
    let ending = ending(recording, &lap);
    let turned: Vec<&Piece> = pieces.iter().filter(|piece| piece.used == Some(PieceUse::Turns)).collect();
    let opened = opened(recording);
    if as_json {
        return Ok(format!("{}\n", told(&lap, &rates, &dirty, &pieces, &places, ending.as_deref(), &recording.losses(), &opened)));
    }
    let mut out = context::header(recording);
    if let Some(why) = &ending {
        let _ = writeln!(out, "! {why}");
    }
    for lost in recording.losses() {
        let _ = writeln!(out, "! {lost}");
    }
    let whole = rates.last().filter(|rate| rate.mean().is_some());
    let _ = writeln!(out, "\nframe rate, from stretches with every piece on and nothing recording");
    let _ = writeln!(out, "  {:<12} {:>7} {:>7} {:>8} {:>7} {:>8} {:>10}", "scene", "fps", "1% low", "frame ms", "cpu ms", "card ms", "seconds");
    for rate in &rates {
        let seconds = format!("{:.1}/{:.0}", rate.counted as f64 / 1e9, rate.length as f64 / 1e9);
        let _ = writeln!(
            out,
            "  {:<12} {:>7} {:>7} {:>8} {:>7} {:>8} {:>10}",
            rate.name,
            number(rate.mean().map(|mean| 1e3 / mean), 1),
            number(rate.low, 1),
            number(rate.mean(), 2),
            number(rate.cpu, 2),
            number(rate.card, 2),
            seconds,
        );
    }
    if whole.is_none() {
        let _ = writeln!(out, "  too few clean frames for a rate: the dirty stretches are below, each with its own");
    }
    if !dirty.is_empty() {
        let (count, took) = (dirty.iter().map(|dirty| dirty.frames).sum::<usize>(), dirty.iter().map(|dirty| dirty.to - dirty.from).sum::<u64>());
        let _ = writeln!(out, "\ndirty stretches, out of the frame rate and of the pieces: {:.1} s, {} frames", took as f64 / 1e9, grouped(count as u64));
        let _ = writeln!(out, "  {:>8} {:>8} {:>7}  why", "at s", "for s", "fps");
        let mut worst: Vec<&Dirty> = dirty.iter().collect();
        worst.sort_by_key(|dirty| std::cmp::Reverse(dirty.to - dirty.from));
        worst.truncate(LISTED);
        worst.sort_by_key(|dirty| dirty.from);
        for dirty in &worst {
            let fps = dirty.frames as f64 * 1e9 / dirty.took.max(1) as f64;
            let _ = writeln!(out, "  {:>8.1} {:>8.1} {:>7.1}  {}", (dirty.from - lap.from) as f64 / 1e9, (dirty.to - dirty.from) as f64 / 1e9, fps, dirty.why.join("; "));
        }
        if dirty.len() > worst.len() {
            let _ = writeln!(out, "  {} shorter ones more", dirty.len() - worst.len());
        }
    }
    match &places {
        Ok(places) => spent(&mut out, &lap, places, whole),
        Err(why) => {
            let _ = writeln!(out, "\nwhere the time goes: {why}");
        }
    }
    if turned.is_empty() {
        let _ = writeln!(out, "\nwhat each piece costs: no piece took turns in this lap");
    } else {
        let _ = writeln!(out, "\nwhat each piece saves, in ms a frame, with the part of the others taken out: a minus is what it costs, and ± covers 95%");
        let _ = writeln!(out, "  {:<24} {:>14} {:>14} {:>14} {:>9}", "piece", "frame", "card", "cpu", "times off");
        for piece in &turned {
            let _ = writeln!(out, "  {:<24} {:>14} {:>14} {:>14} {:>9}  {}", piece.name, signed(piece.frame), signed(piece.card), signed(piece.cpu), piece.times, verdict(piece).1);
        }
    }
    let left = [
        ("off until compared in the title", PieceUse::Off),
        ("held by dev.cuts", PieceUse::Held),
        ("left on, as --pieces asked", PieceUse::Left),
        ("asked for, and no piece here", PieceUse::Unknown),
    ];
    let _ = writeln!(out, "\nnot switched in this lap");
    for (head, used) in left {
        let names = named(&pieces, used);
        if !names.is_empty() {
            wrapped(&mut out, head, &names);
        }
    }
    wrapped(&mut out, "read once, when the title opens", &opened);
    Ok(out)
}

fn spent(out: &mut String, lap: &Lap, places: &Places, whole: Option<&Rate>) {
    let last = lap.scenes.len();
    let count = places.frames[last].max(1);
    let mean = places.length[last] / count;
    let cost = whole.and_then(Rate::mean).map_or_else(String::new, |clean| format!("; recording made the frame {:+.1} ms longer", mean as f64 / 1e6 - clean));
    let _ = writeln!(out, "\nwhere the time goes, in ms a frame, from {} recorded frames{cost}", grouped(count));
    let _ = write!(out, "  {:<28} {:>7}", "", "the lap");
    for (name, ..) in &lap.scenes {
        let _ = write!(out, " {name:>8}");
    }
    let _ = writeln!(out);
    let mut row = |name: &str, took: &[u64]| {
        let each = |at: usize| if places.frames[at] == 0 { "-".to_owned() } else { ms(took[at] / places.frames[at]) };
        let _ = write!(out, "  {name:<28} {:>7}", each(last));
        for at in 0..last {
            let _ = write!(out, " {:>8}", each(at));
        }
        let _ = writeln!(out);
    };
    row("the whole frame", &places.length);
    for stage in &places.stages {
        row(&stage.name, &stage.took);
    }
    let list = |of: &[(String, u64)], most: usize| {
        let shown: Vec<String> = of.iter().filter(|(_, took)| took * 100 >= places.length[last]).map(|(what, took)| format!("{what} {}", ms(took / count))).collect();
        joined(&shown, most)
    };
    for stage in &places.stages {
        let (with, waits) = (list(&stage.with, 3), list(&stage.waits, 3));
        if !with.is_empty() {
            let _ = writeln!(out, "  {}: {with}", stage.name);
        }
        if !waits.is_empty() {
            let _ = writeln!(out, "  {} waits for {waits}", stage.name);
        }
    }
    if let Some(why) = &places.unsampled {
        let _ = writeln!(out, "  no cpu time in this lap: {why}");
    }
    if !places.functions.is_empty() {
        let _ = writeln!(out, "\n  {:>7} {:>5}  functions on the cpu, over every thread", "ms", "");
        for (name, module, took) in places.functions.iter().take(TOP) {
            let _ = writeln!(out, "  {:>7} {:>5}  {name}  [{module}]", ms(took / count), percent(*took, places.sampled));
        }
    }
    for (head, rows) in [("passes on the card", &places.passes), ("programs on the card", &places.programs)] {
        if rows.is_empty() {
            continue;
        }
        let _ = writeln!(out, "\n  {:>7} {:>5}  {head}", "ms", "");
        for (name, took) in rows.iter().take(TOP) {
            let _ = writeln!(out, "  {:>7} {:>5}  {name}", ms(took / count), percent(*took, places.drawn));
        }
    }
    let _ = writeln!(out, "\n  deeper: profiling holds, cpu and gpu read the recorded stretches, one scene of them with --at");
}

fn told(lap: &Lap, rates: &[Rate], dirty: &[Dirty], pieces: &[Piece], places: &Result<Places, String>, ending: Option<&str>, losses: &[String], opened: &[String]) -> Value {
    let effect = |effect: Option<Effect>| effect.map(|effect| json!({"ms": effect.value, "margin_ms": MARGIN * effect.error}));
    let seconds = |nanos: u64| nanos as f64 / 1e9;
    json!({
        "seconds": seconds(lap.to - lap.from),
        "whole": lap.over,
        "ended": ending,
        "losses": losses,
        "from": clock(lap.from),
        "rates": rates.iter().map(|rate| json!({
            "scene": rate.name,
            "frames": rate.frames,
            "clean_s": seconds(rate.counted),
            "of_s": seconds(rate.length),
            "fps": rate.mean().map(|mean| 1e3 / mean),
            "low_1_percent_fps": rate.low,
            "frame_ms": rate.mean(),
            "cpu_ms": rate.cpu,
            "card_ms": rate.card,
        })).collect::<Vec<_>>(),
        "dirty": dirty.iter().map(|dirty| json!({
            "at_s": seconds(dirty.from - lap.from),
            "for_s": seconds(dirty.to - dirty.from),
            "frames": dirty.frames,
            "fps": dirty.frames as f64 * 1e9 / dirty.took.max(1) as f64,
            "why": dirty.why,
        })).collect::<Vec<_>>(),
        "places": match places {
            Err(why) => json!({"none": why}),
            Ok(places) => {
                let each = |took: &[u64]| -> Vec<Option<f64>> { took.iter().zip(&places.frames).map(|(&took, &frames)| (frames > 0).then(|| took as f64 / 1e6 / frames as f64)).collect() };
                let count = places.frames[lap.scenes.len()].max(1) as f64;
                let list = |of: &[(String, u64)]| of.iter().take(TOP).map(|(what, took)| json!({"what": what, "ms_a_frame": *took as f64 / 1e6 / count})).collect::<Vec<_>>();
                json!({
                    "columns": lap.scenes.iter().map(|(name, ..)| name.as_str()).chain(["the lap"]).collect::<Vec<_>>(),
                    "recorded_frames": places.frames,
                    "frame_ms": each(&places.length),
                    "stages": places.stages.iter().map(|stage| json!({"stage": stage.name, "ms_a_frame": each(&stage.took), "busy_with": list(&stage.with), "waits_for": list(&stage.waits)})).collect::<Vec<_>>(),
                    "no_cpu_time": places.unsampled,
                    "functions": places.functions.iter().take(TOP).map(|(name, module, took)| json!({"function": name, "module": module, "ms_a_frame": *took as f64 / 1e6 / count})).collect::<Vec<_>>(),
                    "passes": list(&places.passes),
                    "programs": list(&places.programs),
                })
            }
        },
        "pieces": pieces.iter().map(|piece| json!({
            "piece": piece.name,
            "id": piece.id,
            "in_this_lap": piece.used.map(PieceUse::name),
            "times_off": piece.times,
            "frame": effect(piece.frame),
            "card": effect(piece.card),
            "cpu": effect(piece.cpu),
            "verdict": (piece.used == Some(PieceUse::Turns)).then(|| verdict(piece).1),
        })).collect::<Vec<_>>(),
        "read_when_the_title_opens": opened,
    })
}
