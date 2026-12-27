use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use pengvin_core::measurement::instruments::Reading;
use pengvin_core::switch;
use serde::{Deserialize, Serialize};

use super::launcher::{ONE_QUEUE, TURNS, TURNS_ON_GRAPHICS};
use super::missing::Gap;
use super::older::Older;
use super::valid::{self, Judged};
use super::{Cell, Compute, End, Launch, Note, Pass, Passes, Queues, Round, Runaway, Scratch, Verdict};

const SMALL: (u32, u32) = (480, 270);
const SHOWN: (u32, u32) = (960, 540);
const TILE: u32 = 30;
const SHOWN_OLDER: usize = 60;
const MOVED_MS: f64 = 0.1;
const FROZE_MS: f64 = 250.0;
const NO_ROOM: &str = "the clock ran out of room";
const TITLE_SET: &str = "dev.title_set";

static HIDDEN: OnceLock<Vec<String>> = OnceLock::new();

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Picture {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pixels: Option<PixelsChanged>,
    pub mean: f64,
    pub worst: f64,
    pub noise_mean: f64,
    pub noise_worst: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub after: Option<String>,
}

impl Picture {
    pub(crate) fn changed(&self) -> bool {
        self.pixels.as_ref().is_some_and(|p| p.blocks > 0) || self.worst > 3.0 * self.noise_worst + 3.0 || self.mean > 3.0 * self.noise_mean + 1.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PixelsChanged {
    size: [u32; 2],
    xy: [u32; 2],
    rgb8_offset: u64,
    before: [u8; 3],
    changed: [u8; 3],
    restored: [u8; 3],
    pixels: u64,
    blocks: u64,
    by_channel: [u64; 3],
}

fn differences(before: &image::DynamicImage, changed: &image::DynamicImage, restored: &image::DynamicImage) -> Option<PixelsChanged> {
    use image::GenericImageView as _;
    let (width, height) = before.dimensions();
    if changed.dimensions() != (width, height) || restored.dimensions() != (width, height) {
        return None;
    }
    let mut first = None;
    let mut hits = vec![0u8; width.div_ceil(4) as usize];
    for y in 0..height {
        if y % 4 == 0 {
            hits.fill(0);
        }
        for x in 0..width {
            let [a, b, c] = [before, changed, restored].map(|image| {
                let [r, g, b, _] = image.get_pixel(x, y).0;
                [r, g, b]
            });
            let mut counted = false;
            for k in 0..3 {
                if a[k].abs_diff(c[k]) > 3 || b[k].abs_diff(a[k]).min(b[k].abs_diff(c[k])) <= 12 {
                    continue;
                }
                let point = first.get_or_insert_with(|| PixelsChanged {
                    size: [width, height], xy: [x, y], rgb8_offset: (u64::from(y) * u64::from(width) + u64::from(x)) * 3 + k as u64,
                    before: a, changed: b, restored: c, pixels: 0, blocks: 0, by_channel: [0; 3],
                });
                point.by_channel[k] += 1;
                if !counted {
                    point.pixels += 1;
                    let stripe = &mut hits[x as usize / 4];
                    *stripe += 1;
                    point.blocks += u64::from(*stripe == 8);
                    counted = true;
                }
            }
        }
    }
    first
}

fn apart(a: &image::GrayImage, b: &image::GrayImage) -> (f64, f64) {
    let (wide, high) = (SMALL.0 / TILE, SMALL.1 / TILE);
    let mut tiles = vec![0u64; (wide * high) as usize];
    let mut sum = 0u64;
    for (x, y, pixel) in a.enumerate_pixels() {
        let off = u64::from(pixel.0[0].abs_diff(b.get_pixel(x, y).0[0]));
        sum += off;
        tiles[((y / TILE).min(high - 1) * wide + (x / TILE).min(wide - 1)) as usize] += off;
    }
    let worst = tiles.into_iter().max().unwrap_or(0) as f64 / f64::from(TILE * TILE);
    (sum as f64 / f64::from(SMALL.0 * SMALL.1), worst)
}

fn jpeg(picture: &image::DynamicImage) -> Option<String> {
    let shown = picture.resize(SHOWN.0, SHOWN.1, image::imageops::FilterType::Triangle).to_rgb8();
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 82).encode_image(&shown).ok()?;
    Some(STANDARD.encode(bytes))
}

pub(crate) fn compare(folder: &Path, cells: &mut [Cell]) {
    let open = |cell: &Cell| {
        let picture = image::open(folder.join(cell.photo.as_ref()?)).ok()?;
        let small = picture.resize_exact(SMALL.0, SMALL.1, image::imageops::FilterType::Triangle).to_luma8();
        Some((picture, small))
    };
    let mut before: Option<(u8, image::DynamicImage, image::GrayImage)> = None;
    let mut at = 0;
    while at < cells.len() {
        let taken = open(&cells[at]);
        if cells[at].flipped.is_none() {
            if let Some((picture, small)) = taken {
                if before.as_ref().is_none_or(|(stop, ..)| *stop != cells[at].stop) {
                    cells[at].picture = Some(Picture { before: jpeg(&picture), ..Picture::default() });
                }
                before = Some((cells[at].stop, picture, small));
            }
            at += 1;
            continue;
        }
        let after = cells.get(at + 1).filter(|next| next.flipped.is_none() && next.stop == cells[at].stop).and_then(&open);
        if let (Some((picture, small)), Some((stop, was, first)), Some((restored, last))) = (taken, &before, &after)
            && *stop == cells[at].stop
        {
            let ((a, a_worst), (b, b_worst)) = (apart(&small, first), apart(&small, last));
            let (noise_mean, noise_worst) = apart(first, last);
            let mut shown = Picture { mean: a.min(b), worst: a_worst.min(b_worst), noise_mean, noise_worst, ..Picture::default() };
            shown.pixels = differences(was, &picture, restored);
            if shown.changed() {
                shown.before = jpeg(was);
                shown.after = jpeg(&picture);
            }
            cells[at].picture = Some(shown);
        }
        at += 1;
    }
}

pub(crate) fn hide(places: impl Iterator<Item = PathBuf>) {
    let mut hidden: Vec<String> = places
        .flat_map(|place| place.ancestors().map(|folder| folder.to_string_lossy().into_owned()).collect::<Vec<_>>())
        .filter(|folder| folder.len() > 1 && folder.starts_with('/'))
        .collect();
    hidden.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    hidden.dedup();
    let _ = HIDDEN.set(hidden);
}

pub(crate) fn shareable(settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let switches = switch::all();
    let known = |key: &str| !key.starts_with(switch::PREFIX) || switches.iter().any(|switch| switch.key() == key);
    settings
        .iter()
        .filter(|(key, _)| known(key))
        .map(|(key, value)| (key.clone(), if key == TITLE_SET { "set".to_owned() } else { value.clone() }))
        .collect()
}

pub(crate) fn clean(text: &str) -> String {
    let secrets = crate::benchmark::provenance::identity_secrets();
    let text = HIDDEN.get().into_iter().flatten().fold(text.to_owned(), |text, folder| text.replace(folder.as_str(), "/"));
    let mut out = String::new();
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        let lower = word.to_ascii_lowercase();
        if word.contains(['/', '\\']) {
            out.push_str("[path]");
        } else if secrets.iter().any(|secret| lower.contains(secret.as_str())) {
            out.push_str("[withheld]");
        } else {
            out.extend(word.chars().filter(|c| !c.is_control()));
        }
        if out.len() > 240 {
            out.truncate(out.floor_char_boundary(240));
            break;
        }
    }
    out
}

fn programs(ids: [u32; 4]) -> String {
    ids.iter().filter(|id| **id != 0).map(|id| format!("{id:08x}")).collect::<Vec<_>>().join("/")
}

fn stuck(launch: &Launch) -> Option<String> {
    let last = launch.stuck.iter().max_by_key(|stuck| stuck.seconds)?;
    let what = match &last.site {
        Some(site) => site.clone(),
        None => format!("{} {}", last.kind, programs(last.programs)),
    };
    let phase = last.phase.as_deref().map(|phase| format!(", {phase}")).unwrap_or_default();
    let args = last.args_at.map(|at| format!(", arguments at {at:#x}")).unwrap_or_default();
    let before = Some(programs(last.before)).filter(|ids| !ids.is_empty()).map(|ids| format!(", right after {ids}"));
    let draw = launch.stuck.iter().rev().find_map(|stuck| stuck.draw.as_ref()).map(|draw| {
        let phase = draw.phase.as_deref().map(|phase| format!(", {phase}")).unwrap_or_default();
        format!("; last draw: {} {}{phase}, {}", draw.kind, programs(draw.programs), if draw.ended { "ended" } else { "not ended" })
    });
    Some(format!("{what}{phase}{args}{}, {} s without ending{}", before.unwrap_or_default(), last.seconds, draw.unwrap_or_default()))
}

const TRAIL: &str = "gpu trail: ";

fn told(text: &str) -> Option<&str> {
    text.lines().last()?.strip_prefix(TRAIL)?.strip_prefix("verdict: ")
}

fn trail(launch: &Launch) -> Option<&str> {
    let when = |text: &&String| {
        let when = text.lines().next().unwrap_or_default();
        (when.contains("a call has stood"), when.contains("device lost"))
    };
    launch.trail.iter().max_by_key(when).map(String::as_str)
}

const PACES: [&str; 3] = ["lane", "wave", "group"];

fn runaway(ended: &Runaway) -> String {
    let place = if ended.at == u32::MAX { "ray query".to_owned() } else { format!("loop at {:#x}", ended.at) };
    let pace = PACES.get(ended.pace as usize).copied().unwrap_or("?");
    let [left, right] = ended.compared;
    format!("{:08x} {place} (per {pace}, {left:#x} against {right:#x}, seen {}x)", ended.program, ended.times)
}

pub(super) fn things(count: usize) -> String {
    format!("{count} shader{0} or draw{0}", if count == 1 { "" } else { "s" })
}

fn worst(one: Option<bool>, other: Option<bool>) -> Option<bool> {
    match (one, other) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

pub(crate) fn sides<'a>(set: impl Iterator<Item = (&'a str, bool)>) -> String {
    let means = |key: &str, on: bool| match (key, on) {
        (TURNS, true) => " (compute never beside graphics)",
        (TURNS, false) => " (compute may run beside graphics)",
        _ => "",
    };
    set.map(|(key, on)| format!("`{key}` {}{}", if on { "on" } else { "off" }, means(key, on))).collect::<Vec<_>>().join(", ")
}

fn fps(cell: &Cell) -> String {
    if cell.frames == 0 { "-".to_owned() } else { format!("{:.1}", (10_000.0 / cell.frame_ms.max(0.001)).floor() / 10.0) }
}

fn rates(cell: &Cell) -> String {
    let query = format!("{} fps with frame timestamps", fps(cell));
    let Some(free) = cell.free.as_ref() else { return query };
    if !free.clean() {
        return format!("{query}; no clean unclocked sample");
    }
    let low = free.summary.low_1_percent_fps.map_or_else(String::new, |low| format!(", {low:.1} fps 1% low"));
    format!("{:.1} fps without timestamps{low}; {query}", free.summary.mean_fps)
}

fn place(round: &Round, cell: &Cell) -> String {
    let name = round.stops.get(usize::from(cell.stop)).map_or("?", |stop| stop.name.as_str());
    match cell.walked_m {
        Some([a, b]) => format!("{name} on foot ({:.1} m)", a + b),
        None => name.to_owned(),
    }
}

pub(crate) fn measured(round: &Round, cell: &Cell) -> String {
    let (name, judged) = (place(round, cell), valid::window(cell));
    if judged.counts() == Some(false) {
        return format!("  {name}: no valid FPS, {}", judged.why().join(", "));
    }
    format!("  {name}: {} (partial: the draws and the loading are checked when the title closes)", rates(cell))
}

pub(crate) fn checked(round: &Round, launch: &Launch) -> String {
    let lines = launch.cells.iter().filter(|cell| !cell.frozen).map(|cell| {
        let (name, judged) = (place(round, cell), valid::stop(launch, cell));
        let why = judged.why().join(", ");
        match judged.counts() {
            Some(true) => format!("  {name}: {}, confirmed", rates(cell)),
            Some(false) => format!("  {name}: no valid FPS, {why}"),
            None => format!("  {name}: {}, not confirmed: {why}", rates(cell)),
        }
    });
    let walk = unwalked(launch).map(|why| format!("  the walk: no valid FPS, {why}"));
    let broke = valid::only_the_walk_fails(launch).then(|| "  the stops count, but the round is not valid: the walk does not".to_owned());
    lines.chain(walk).chain(broke).collect::<Vec<_>>().join("\n")
}

fn unwalked(launch: &Launch) -> Option<&'static str> {
    let walked = launch.cells.iter().any(|cell| cell.walked_m.is_some());
    (launch.on_foot && !walked).then_some(match launch.end {
        End::Lost | End::Froze => "the card stopped",
        End::Broke => "the title ended early",
        End::Held | End::Caught | End::Stopped => "it was cut short",
    })
}

pub(crate) fn ended(launch: &Launch) -> String {
    let mut line = match launch.end {
        End::Held => format!("held for {:.0} s", launch.alive_s),
        End::Caught => format!("held for {:.0} s because runaway shader loops were ended", launch.alive_s),
        End::Lost => format!("the card was lost {:.0} s after load-in", launch.alive_s),
        End::Froze => format!("no more frames {:.0} s after load-in", launch.alive_s),
        End::Broke => "the title ended early".to_owned(),
        End::Stopped => "closed".to_owned(),
    };
    if !launch.xids.is_empty() {
        let xids: Vec<String> = launch.xids.iter().map(u32::to_string).collect();
        let _ = write!(line, ", Xid {}", xids.join(", "));
    }
    if !launch.runaways.is_empty() {
        let _ = write!(line, "; runaway: {}", launch.runaways.iter().map(runaway).collect::<Vec<_>>().join("; "));
    }
    if !launch.gaps.is_empty() {
        let _ = write!(line, "; {} missing", things(launch.gaps.len()));
    }
    if let Some(said) = trail(launch).and_then(told).filter(|_| !launch.lived()) {
        let _ = write!(line, "; its shaders: {said}");
    }
    if let Some(stuck) = stuck(launch).filter(|_| !launch.lived()) {
        let _ = write!(line, "; last call: {stuck}");
    } else if let Some(reason) = launch.reason.as_ref().filter(|_| !launch.lived()) {
        let _ = write!(line, " ({reason})");
    }
    line
}

struct Effect<'a> {
    key: &'a str,
    was_on: bool,
    gain: Vec<f64>,
    gpu: Vec<f64>,
    noise: f64,
    before: f64,
    changed: Option<bool>,
    clean: bool,
    moved: Result<Vec<(u32, f64)>, String>,
    complete: Option<bool>,
    missing: [usize; 2],
    doubt: Option<Doubt>,
    way: Option<String>,
}

struct Doubt {
    why: String,
    spoils: bool,
}

#[derive(Clone, Copy)]
struct Ran {
    queues: Option<Queues>,
    scratch: Option<[Scratch; 2]>,
}

impl From<&Cell> for Ran {
    fn from(cell: &Cell) -> Self {
        Self { queues: cell.queues, scratch: cell.scratch }
    }
}

impl From<&Passes> for Ran {
    fn from(passes: &Passes) -> Self {
        Self { queues: passes.queues, scratch: passes.scratch }
    }
}

fn by_program(launch: &Launch) -> Option<&Passes> {
    launch.passes.iter().find(|passes| passes.programs && passes.stop == 0 && !passes.rows.is_empty())
}

fn costs(passes: &Passes) -> BTreeMap<u32, f64> {
    let mut costs = BTreeMap::new();
    for row in &passes.rows {
        *costs.entry(row.program.unwrap_or_default()).or_default() += row.ms;
    }
    costs
}

fn moved(key: &str, launch: &Launch, base: &Launch, other: &Launch) -> Result<Vec<(u32, f64)>, String> {
    let (Some(now), Some(was), Some(also)) = (by_program(launch), by_program(base), by_program(other)) else { return Ok(Vec::new()) };
    if [now, was, also].iter().any(|passes| passes.queues.is_none()) {
        return Err("the file does not say which queues it ran on".to_owned());
    }
    if [now, was, also].iter().any(|passes| passes.full) {
        return Err(NO_ROOM.to_owned());
    }
    if let Some(doubt) = doubt(key, now.into(), &[was.into(), also.into()]).filter(|doubt| doubt.spoils) {
        return Err(doubt.why);
    }
    let [now, was, also] = [now, was, also].map(costs);
    let of = |costs: &BTreeMap<u32, f64>, id: u32| costs.get(&id).copied().unwrap_or(0.0);
    let ids: BTreeSet<u32> = now.keys().chain(was.keys()).copied().filter(|id| *id != 0).collect();
    let mut moved: Vec<(u32, f64)> = ids
        .into_iter()
        .map(|id| (id, of(&now, id) - of(&was, id), (of(&was, id) - of(&also, id)).abs()))
        .filter(|(_, by, noise)| by.abs() >= MOVED_MS && by.abs() > 3.0 * noise)
        .map(|(id, by, _)| (id, by))
        .collect();
    moved.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    Ok(moved)
}

fn steady(cell: &Cell) -> bool {
    let whole = valid::window(cell).counts() == Some(true) && cell.loaded != Some(false);
    whole && cell.frames >= 10 && cell.moved_m < 0.1 && cell.turned < 0.01
}

fn unsettled(ran: &Ran) -> bool {
    ran.scratch.is_some_and(|[before, after]| (before.in_ram, before.moves) != (after.in_ram, after.moves))
}

fn idle(ran: &Ran) -> bool {
    ran.queues.is_some_and(|queues| queues.compute_queue && queues.asked != Compute::Single && queues.ran == Some(Compute::Single))
}

fn picks_queues(key: &str) -> bool {
    key == TURNS || [ONE_QUEUE, TURNS_ON_GRAPHICS].iter().any(|name| key.strip_prefix(switch::PREFIX) == Some(*name))
}

fn rerouted(key: &str, was: Ran, now: Ran) -> Option<String> {
    let (was, now) = (was.queues?.ran?, now.queues?.ran?);
    (picks_queues(key) && was != now).then(|| format!("{} instead of {}", way(now), way(was)))
}

fn doubt(key: &str, now: Ran, usual: &[Ran]) -> Option<Doubt> {
    let spoiled = |why: &str| Some(Doubt { why: why.to_owned(), spoils: true });
    let ran = |of: &Ran| of.queues.and_then(|queues| queues.ran);
    let in_ram = |of: &Ran| of.scratch.map(|[_, after]| after.in_ram);
    let all: Vec<Ran> = usual.iter().copied().chain([now]).collect();
    let same = usual.iter().all(|other| ran(other) == ran(&now));
    let picks = picks_queues(key);
    if !picks && !same {
        return spoiled("the queues in use changed too");
    }
    if picks && usual.windows(2).any(|pair| ran(&pair[0]) != ran(&pair[1])) {
        return spoiled("the queues it is compared with changed meanwhile");
    }
    if picks && same {
        let told = ran(&now).is_some();
        return spoiled(if told { "the card used the same queues" } else { "nothing says which queues the card used" });
    }
    if picks && all.iter().any(idle) {
        return spoiled("nothing went to the compute queue in part of it");
    }
    if all.iter().any(unsettled) {
        return spoiled("the shader scratch went in or out of RAM in the middle of it");
    }
    if usual.iter().any(|other| in_ram(other) != in_ram(&now)) {
        return spoiled("the shader scratch in RAM changed too");
    }
    let single = all.iter().filter_map(|ran| ran.queues).filter(|queues| queues.asked == Compute::Single);
    let left = single.filter_map(|queues| queues.sends).fold(0.0, f64::max);
    (picks && key != TURNS && left >= 0.05).then(|| Doubt { why: format!("{left:.1} sends a frame still went to the compute queue"), spoils: false })
}

fn effects(round: &Round) -> Vec<Effect<'_>> {
    let mut all: BTreeMap<(&str, Option<bool>), Effect<'_>> = BTreeMap::new();
    for launch in round.launches.iter().filter(|launch| launch.lived()) {
        for (at, cell) in launch.cells.iter().enumerate() {
            let Some(name) = &cell.flipped else { continue };
            let Some(arm) = round.arms.iter().find(|arm| arm.key.ends_with(name.as_str()) && arm.key.len() == name.len() + 8) else { continue };
            let beside = |other: Option<&Cell>| other.filter(|c| c.flipped.is_none() && c.stop == cell.stop).cloned();
            let (Some(before), Some(after)) = (at.checked_sub(1).and_then(|at| beside(launch.cells.get(at))), beside(launch.cells.get(at + 1))) else {
                continue;
            };
            let usual = (before.frame_ms + after.frame_ms) / 2.0;
            let effect = all.entry((&arm.key, launch.complete)).or_insert(Effect {
                key: &arm.key,
                was_on: arm.on,
                gain: Vec::new(),
                gpu: Vec::new(),
                noise: 0.0,
                before: 0.0,
                changed: None,
                clean: true,
                moved: Ok(Vec::new()),
                complete: launch.complete,
                missing: [launch.missing(); 2],
                doubt: None,
                way: None,
            });
            effect.way = effect.way.take().or_else(|| rerouted(&arm.key, (&before).into(), cell.into()));
            effect.gain.push(cell.frame_ms - usual);
            if let (Some(a), Some(b), Some(c)) = (before.gpu_ms, cell.gpu_ms, after.gpu_ms) {
                effect.gpu.push(b - (a + c) / 2.0);
            }
            effect.noise = effect.noise.max((before.frame_ms - after.frame_ms).abs());
            effect.before = effect.before.max(usual);
            let doubt = doubt(&arm.key, cell.into(), &[(&before).into(), (&after).into()]);
            effect.clean &= steady(cell) && steady(&before) && steady(&after) && doubt.as_ref().is_none_or(|doubt| !doubt.spoils);
            let worse = |new: &Doubt| effect.doubt.as_ref().is_none_or(|known| new.spoils && !known.spoils);
            if doubt.as_ref().is_some_and(worse) {
                effect.doubt = doubt;
            }
            if let Some(picture) = &cell.picture {
                effect.changed = Some(effect.changed.unwrap_or(false) | picture.changed());
            }
        }
    }
    let first = |launch: &Launch| launch.cells.iter().find(|cell| cell.stop == 0 && cell.frozen && cell.flipped.is_none()).cloned();
    let tour = round.launches.iter().find(|launch| launch.whole && launch.lived() && !launch.target);
    if let Some((tour, toured)) = tour.and_then(|tour| Some((tour, first(tour)?))) {
        let repeated = round.launches.iter().find(|l| l.lived() && l.why == super::launcher::AGAIN && first(l).is_some());
        let again = repeated.and_then(first);
        let noise = again.as_ref().map_or(0.0, |again| (again.frame_ms - toured.frame_ms).abs()).max(0.02 * toured.frame_ms);
        let base = again.unwrap_or(toured);
        for launch in round.launches.iter().filter(|l| l.lived() && l.why == super::launcher::ONE_OPTION) {
            let Some(arm) = (0..round.arms.len()).find(|&id| launch.set.get(id) != tour.set.get(id)).map(|id| &round.arms[id]) else { continue };
            let Some(cell) = first(launch) else { continue };
            let complete = worst(worst(tour.complete, repeated.map_or(tour.complete, |again| again.complete)), launch.complete);
            let doubt = doubt(&arm.key, (&cell).into(), &[(&base).into()]);
            all.insert((&arm.key, complete), Effect {
                key: &arm.key,
                was_on: arm.on,
                gain: vec![cell.frame_ms - base.frame_ms],
                gpu: cell.gpu_ms.zip(base.gpu_ms).map(|(b, a)| b - a).into_iter().collect(),
                noise,
                before: base.frame_ms,
                changed: None,
                clean: steady(&cell) && steady(&base) && doubt.as_ref().is_none_or(|doubt| !doubt.spoils),
                moved: repeated.map_or_else(|| Ok(Vec::new()), |again| moved(&arm.key, launch, again, tour)),
                complete,
                missing: [repeated.unwrap_or(tour).missing(), launch.missing()],
                doubt,
                way: rerouted(&arm.key, (&base).into(), (&cell).into()),
            });
        }
    }
    let mut all: Vec<_> = all.into_values().collect();
    all.sort_by(|a, b| mean(&b.gain).abs().total_cmp(&mean(&a.gain).abs()));
    all
}

pub(super) fn faster(round: &Round, key: &str) -> bool {
    effects(round).iter().any(|effect| {
        effect.key == key && effect.clean && mean(&effect.gain) < -effect.noise.max(0.02 * effect.before)
    })
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() { 0.0 } else { values.iter().sum::<f64>() / values.len() as f64 }
}

fn setup(round: &Round, launch: &Launch) -> String {
    let ([wide, high], [w, h]) = (launch.output, launch.render);
    let target = if launch.target { format!(", {} {}, Series S", round.upscaler, if launch.quick { "Performance" } else { "Quality" }) } else { String::new() };
    let changed = launch.changed(&round.arms);
    let with = match changed.len() {
        0 => String::new(),
        1..=3 => format!(", with {}", sides(changed.into_iter())),
        many => format!(", with {many} options turned around"),
    };
    format!("{wide}x{high} from {w}x{h}{target}{with}")
}

fn labelled(round: &Round, launch: &Launch) -> String {
    let doubt = match launch.complete {
        Some(true) => "",
        Some(false) => ", part of the picture missing",
        None => ", not confirmed whole",
    };
    setup(round, launch) + doubt
}

fn ms(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1}"))
}

fn gib(value: Option<u64>) -> String {
    value.map_or_else(|| "-".to_owned(), |mib| format!("{:.1}", mib as f64 / 1024.0))
}

fn stage(name: &str) -> &str {
    match name {
        "1" | "Vs" => "vertex",
        "8" | "Gs" => "geometry",
        "16" | "Ps" => "pixel",
        "32" | "Cs" => "compute",
        "64" | "As" => "amplification",
        "128" | "Ms" => "mesh",
        _ => name,
    }
}

fn gaps(out: &mut String, round: &Round) {
    let mut all: Vec<(&Gap, Vec<String>)> = Vec::new();
    for (at, launch) in round.launches.iter().enumerate().filter(|(_, launch)| !launch.waves) {
        for gap in &launch.gaps {
            let same = |known: &Gap| (&known.programs, &known.stage, &known.why) == (&gap.programs, &gap.stage, &gap.why);
            match all.iter_mut().find(|(known, _)| same(known)) {
                Some((known, launches)) => {
                    if known.stop.is_none() {
                        *known = gap;
                    }
                    launches.push((at + 1).to_string());
                }
                None => all.push((gap, vec![(at + 1).to_string()])),
            }
        }
    }
    if all.is_empty() {
        return;
    }
    let _ = writeln!(out, "**The title asked for {} that never reached the picture:**\n", things(all.len()));
    let _ = writeln!(out, "| Missing | Launches | From | Why |\n|---|---|---|---|");
    for (gap, launches) in all.iter().take(SHOWN_OLDER) {
        let ids = gap.programs.iter().map(|id| format!("`{id:08x}`")).collect::<Vec<_>>().join(" ");
        let what = if ids.is_empty() { "draws".to_owned() } else { ids };
        let kind = gap.stage.as_ref().map(|name| format!(" {}", stage(name))).unwrap_or_default();
        let from = match gap.stop {
            Some(stop) => {
                let name = round.stops.get(usize::from(stop)).map_or("?", |stop| stop.name.as_str());
                format!("{name}{}", if gap.on_foot { " on foot" } else { "" })
            }
            None => "not while measuring".to_owned(),
        };
        let _ = writeln!(out, "| {what}{kind} | {} | {from} | {} |", launches.join(", "), gap.why.replace('|', "/"));
    }
    if all.len() > SHOWN_OLDER {
        let _ = writeln!(out, "\n{} more are in the file.", all.len() - SHOWN_OLDER);
    }
    out.push('\n');
}

fn way(compute: Compute) -> &'static str {
    match compute {
        Compute::Beside => "compute beside graphics",
        Compute::Turns => "compute in turns with graphics",
        Compute::Single => "compute on the graphics queue",
    }
}

fn queues(out: &mut String, round: &Round) {
    if !round.machine.contains_key("nouveau") {
        return;
    }
    let mut all: Vec<(Queues, Vec<String>)> = Vec::new();
    for (at, launch) in round.launches.iter().enumerate() {
        let Some(used) = launch.used() else { continue };
        let same = |known: &Queues| (known.asked, known.ran, known.compute_queue) == (used.asked, used.ran, used.compute_queue);
        match all.iter_mut().find(|(known, _)| same(known)) {
            Some((_, launches)) => launches.push((at + 1).to_string()),
            None => all.push((used, vec![(at + 1).to_string()])),
        }
    }
    for (used, launches) in &all {
        let who = match launches.len() {
            count if count == round.launches.len() => "Every launch".to_owned(),
            1 => format!("Launch {}", launches[0]),
            _ => format!("Launches {}", launches.join(", ")),
        };
        let asked = way(used.asked);
        let _ = match used.ran {
            Some(ran) if ran == used.asked => writeln!(out, "{who} ran {asked}, as asked.\n"),
            Some(ran) => {
                let why = match (used.compute_queue, ran) {
                    (false, _) => " The driver offered no compute queue.",
                    (true, Compute::Single) => " Nothing was sent to the compute queue.",
                    (true, _) => "",
                };
                writeln!(out, "**{who} ran {}, though asked for {asked}.**{why}\n", way(ran))
            }
            None => writeln!(out, "{who}: the driver did not say whether compute ran beside graphics. It was asked for {asked}.\n"),
        };
    }
}

fn scratch(both: Option<[Scratch; 2]>) -> Option<String> {
    let [before, after] = both?;
    let most = if before.outside() > after.outside() { before } else { after };
    let (outside, all) = (most.outside() >> 20, most.pools.iter().sum::<u64>() >> 20);
    let moved = after.moves.iter().zip(before.moves).any(|(after, before)| *after > before);
    match (outside, moved) {
        (0, false) => None,
        (0, true) => Some("shader scratch went to RAM and back to the card meanwhile".to_owned()),
        (_, true) => {
            let back = if after.outside() == 0 { "all" } else { "some" };
            Some(format!("{outside} of {all} MiB of shader scratch in RAM, {back} moved back to the card meanwhile"))
        }
        (_, false) => Some(format!("{outside} of {all} MiB of shader scratch in RAM")),
    }
}

fn clocked(launch: &Launch, passes: &Passes) -> String {
    let mut notes = vec![format!("{:.1} ms a frame with the clock on", passes.frame_ms)];
    let ran = passes.queues.and_then(|queues| queues.ran);
    notes.extend(ran.filter(|_| ran != launch.used().and_then(|used| used.ran)).map(|ran| way(ran).to_owned()));
    notes.extend(scratch(passes.scratch));
    notes.extend(passes.full.then(|| NO_ROOM.to_owned()));
    notes.join(", ")
}

fn older(out: &mut String, round: &Round, toured: &Launch) {
    if round.older.is_empty() {
        if round.machine.contains_key("nouveau") {
            let _ = writeln!(out, "Every program got the shader meant for this card.\n");
        }
        return;
    }
    let mut costs: BTreeMap<u32, f64> = BTreeMap::new();
    for row in toured.passes.iter().filter(|passes| passes.programs).flat_map(|passes| &passes.rows) {
        let cost = costs.entry(row.program.unwrap_or_default()).or_default();
        *cost = cost.max(row.ms);
    }
    let cost = |older: &Older| older.programs.iter().filter_map(|id| costs.get(id)).sum::<f64>();
    let told = round.launches.iter().any(|launch| launch.complete.is_some());
    let gone = round.launches.iter().flat_map(|launch| &launch.gaps).map(|gap| gap.programs.as_slice());
    let gone: BTreeSet<&[u32]> = gone.filter(|programs| !programs.is_empty()).collect();
    let stood: BTreeSet<&[u32]> = round.launches.iter().flat_map(|launch| &launch.replaced).map(|older| older.programs.as_slice()).collect();
    let mut all: Vec<&Older> = round.older.iter().filter(|older| !told || !gone.contains(older.programs.as_slice())).collect();
    all.sort_by(|a, b| cost(b).total_cmp(&cost(a)));
    let known: BTreeSet<u32> = all.iter().flat_map(|older| older.programs.iter().copied()).collect();
    let took: f64 = known.iter().filter_map(|id| costs.get(id)).sum();
    if known.is_empty() {
        return;
    }
    if told {
        let _ = writeln!(out, "{} more programs were refused with nothing missing from the picture, {took:.1} ms of a frame.\n", known.len());
    } else {
        let _ = writeln!(out, "**{} programs got no shader, or not the one meant for this card**, {took:.1} ms of a frame.\n", known.len());
    }
    let _ = writeln!(out, "<details><summary>Which ones and why</summary>\n\n| Program | ms | In the picture | Why |\n|---|---|---|---|");
    for older in all.iter().take(SHOWN_OLDER) {
        let ids = older.programs.iter().map(|id| format!("`{id:08x}`")).collect::<Vec<_>>().join(" ");
        let kind = older.stage.as_ref().map(|name| format!(" {}", stage(name))).unwrap_or_default();
        let drawn = match (told, older.programs.is_empty() || stood.contains(older.programs.as_slice())) {
            (false, _) => "not known",
            (true, true) => "drawn another way",
            (true, false) => "not asked for while the title ran",
        };
        let _ = writeln!(out, "| {ids}{kind} | {:.2} | {drawn} | {} |", cost(older), older.why.replace('|', "/"));
    }
    if all.len() > SHOWN_OLDER {
        let _ = writeln!(out, "\n{} more are in the file.", all.len() - SHOWN_OLDER);
    }
    let _ = writeln!(out, "\n</details>\n");
}

fn drawing(passes: &Passes, [wide, high]: [u32; 2]) -> Option<String> {
    let pixels = passes.pixels.filter(|pixels| pixels.shaded > 0.0)?;
    let drawn = || passes.rows.iter().filter(|row| row.shaded.is_some_and(|shaded| shaded > 0.0));
    let ms: f64 = drawn().map(|row| row.ms).sum();
    let beside: f64 = drawn().map(|row| row.beside_ms).sum();
    let screens = pixels.shaded / f64::from(wide * high).max(1.0);
    let missed = match (pixels.full, pixels.skipped) {
        (true, _) => Some("it ran out of room".to_owned()),
        (_, skipped) if skipped >= 1.0 => Some(format!("{skipped:.0} draws not counted")),
        _ if pixels.lost > 0 => Some(format!("{} counts lost", pixels.lost)),
        _ => None,
    };
    let checks: Vec<String> = missed.into_iter().chain(scratch(passes.scratch)).collect();
    let checks = if checks.is_empty() { "ok".to_owned() } else { checks.join(", ") };
    Some(format!(
        "{ms:.1} | {:.1} | {screens:.1} | {:.0}% | {beside:.1} | {:.2} | {checks}",
        pixels.shaded / 1e6,
        100.0 * (1.0 - pixels.shown / pixels.shaded),
        1e6 * ms / pixels.shaded,
    ))
}

fn pixel_columns(row: &Pass) -> String {
    match row.shaded.zip(row.shown) {
        Some((shaded, shown)) if shaded >= 1.0 => {
            let hidden = 100.0 * (1.0 - (shown / shaded).min(1.0));
            format!("{:.0} | {hidden:.0}% | {:.2}", shaded / 1e3, 1e6 * row.ms / shaded)
        }
        _ => "- | - | -".to_owned(),
    }
}

fn table(out: &mut String, round: &Round, cells: &[(&Cell, Judged)], raw: bool) {
    let named = if raw { "raw ms | raw fps" } else { "ms | fps" };
    if cells.iter().any(|(cell, _)| cell.free.is_some()) {
        let _ = writeln!(out, "Base presents without timestamps, then a separate window with frame timestamps. No times are scaled.\n\n| Stop | intervals | ms | fps | 1% low | p99 ms | ms with frame timestamps | checks |\n|---|---:|---:|---:|---:|---:|---:|---|");
        for (cell, judged) in cells {
            let Some(free) = &cell.free else { continue };
            let good = free.clean();
            let value = |number: Option<f64>| number.map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"));
            let reason = if !good { "rejected" } else if raw || judged.counts() != Some(true) { "unconfirmed" } else { "passed" };
            let _ = writeln!(out, "| {} | {} | {:.2} | {} | {} | {} | {:.2} | {reason} |", place(round, cell), free.summary.interval_count, free.mean_ms(),
                value(good.then_some(free.summary.mean_fps)), value(free.summary.low_1_percent_fps.filter(|_| good)), value(free.summary.p99_frame_ms), cell.frame_ms);
        }
        out.push('\n');
    }
    let _ = writeln!(out, "With frame timestamps:\n");
    let _ = writeln!(out, "| Stop | {named} | p99 | card ms | CPU ms | card GiB | RAM GiB | checks |\n|---|---|---|---|---|---|---|---|---|");
    for (cell, judged) in cells {
        let mut checks = judged.why();
        if cell.longest_ms >= FROZE_MS {
            checks.push(format!("one frame took {:.1} s", cell.longest_ms / 1e3));
        }
        if cell.walked_m.is_none() && (cell.moved_m >= 0.1 || cell.turned >= 0.01) {
            checks.push("the camera moved".to_owned());
        }
        checks.extend(scratch(cell.scratch));
        let memory = cell.memory.unwrap_or_default();
        let _ = writeln!(
            out,
            "| {} | {:.2} | {} | {:.1} | {} | {} | {} | {} | {} |",
            place(round, cell),
            cell.frame_ms,
            fps(cell),
            cell.p99_ms,
            ms(cell.gpu_ms),
            ms(cell.cpu_ms),
            gib(memory.card_mib),
            gib(memory.ram_mib),
            if checks.is_empty() { "ok".to_owned() } else { checks.join(", ") },
        );
    }
    out.push('\n');
}

pub(crate) fn summary(round: &Round) -> String {
    let mut out = String::new();
    let fact = |key: &str| round.machine.get(key).map(String::as_str).unwrap_or("-");
    let _ = writeln!(out, "{} · {} · {} · {} RAM", fact("gpu"), fact("driver"), fact("cpu"), fact("ram"));
    let _ = writeln!(out, "`{}` · output {} · render {} · {:.0} min, {} launches\n", &round.commit[..round.commit.len().min(9)], fact("output"), fact("render"), round.minutes, round.launches.len());
    let more = [("kernel", "kernel"), ("nouveau", "nouveau module"), ("env", "with"), ("save", "from")];
    let more: Vec<String> = more.iter().filter_map(|(key, name)| Some(format!("{name} {}", round.machine.get(*key)?))).collect();
    if !more.is_empty() {
        let _ = writeln!(out, "{}\n", more.join(" · "));
    }
    if let Some(before) = &round.before {
        let _ = writeln!(out, "The round before this one, in `{}`, was cut short during \"{}\".\n", before.file, before.during);
        if !before.kernel.is_empty() {
            let _ = writeln!(out, "<details><summary>What the kernel said from there on</summary>\n\n```\n{}\n```\n</details>\n", before.kernel.join("\n"));
        }
    }
    let stops = |keys: &[String]| {
        let fix = |key: &String| round.arms.iter().any(|arm| arm.key == *key && arm.fix);
        sides(keys.iter().map(|key| (key.as_str(), !fix(key))))
    };
    let last = round.launches.iter().rev().find(|launch| launch.died()).and_then(Launch::used);
    let turns = last.is_some_and(|used| used.ran == Some(Compute::Turns));
    let _ = writeln!(out, "**{}**\n", match &round.verdict {
        Verdict::Held => "The card never stopped.".to_owned(),
        Verdict::Culprits { keys, toured: true } => format!("The card stops with {}. The other way around the whole tour runs.", stops(keys)),
        Verdict::Culprits { keys, toured: false } => format!("The card stops with {}.", stops(keys)),
        Verdict::Among { keys } => format!("The card stops with one of these: {}.", stops(keys)),
        Verdict::Elsewhere => format!(
            "It still happens with every option on its safe side: the cause is outside the list.{}",
            if turns { " Compute still had its own queue there, in turns with graphics." } else { "" },
        ),
        Verdict::Unfinished { why } => format!("Not finished: {why}."),
    });
    if round.launches.iter().any(|launch| launch.end != End::Held) || !matches!(round.verdict, Verdict::Held) {
        let _ = writeln!(out, "| Launch | Changed | What happened |\n|---|---|---|");
        for (at, launch) in round.launches.iter().enumerate() {
            let changed = sides(launch.changed(&round.arms).into_iter());
            let _ = writeln!(out, "| {} | {} | {} |", at + 1, if changed.is_empty() { "nothing" } else { &changed }, ended(launch));
        }
        out.push('\n');
    }
    for (at, text) in round.launches.iter().enumerate().filter_map(|(at, launch)| Some((at, trail(launch)?))) {
        let mut lines = vec![text.replace(TRAIL, "")];
        lines.extend(round.launches[at].trail.iter().filter(|line| line.as_str() != text && !line.starts_with(TRAIL)).cloned());
        let _ = writeln!(out, "<details><summary>Where the shaders of launch {} stood</summary>\n\n```\n{}\n```\n</details>\n", at + 1, lines.join("\n"));
    }
    for (at, launch) in round.launches.iter().enumerate().filter(|(_, launch)| !launch.kernel.is_empty()) {
        let _ = writeln!(out, "<details><summary>What the kernel said during launch {}</summary>\n\n```\n{}\n```\n</details>\n", at + 1, launch.kernel.join("\n"));
    }
    for (index, launch) in round.launches.iter().enumerate() {
        let reads = launch.cells.iter().filter_map(|cell| cell.readback.as_deref());
        let (windows, targets, matched, stable) = reads.fold((0, 0, 0, 0), |(n, t, m, b), r| (n + 1, t + r.targets, m + r.matched, b + r.stable));
        if windows > 0 {
            let _ = writeln!(out, "Launch {}: {windows} readback comparisons, {matched} of {targets} sampled targets matched both controls, {stable} stable bytes. At most the first 64 KiB of 32 targets per window, excluding row padding.\n", index + 1);
        }
        for cell in &launch.cells {
            let Some(readback) = &cell.readback else { continue };
            let Some(first) = &readback.first else { continue };
            let _ = writeln!(out, "Launch {}: first sampled readback difference at {}, `{}`, image {:?}, texel {:?}, {:#x} + {} bytes. Both controls supplied {:#04x}, the change supplied {:#04x}. {} of {} stable bytes differed across {} matching targets.\n",
                index + 1, place(round, cell), readback.key, first.size, first.xy, first.va, first.offset, first.before, first.changed, readback.changed, readback.stable, readback.matched);
            break;
        }
        let Some((cell, key, p)) = launch.cells.iter().find_map(|cell| {
            Some((cell, cell.flipped.as_ref()?, cell.picture.as_ref()?.pixels.as_ref()?))
        }) else { continue };
        let _ = writeln!(out, "Launch {}: first stable RGB difference at {}, `{key}`, pixel {:?} of {:?}, byte {} in packed RGB8. Before {:?}, changed {:?}, restored {:?}. {} pixels outside both controls, {} blocks of 4×4 with at least eight.\n",
            index + 1, place(round, cell), p.xy, p.size, p.rgb8_offset, p.before, p.changed, p.restored, p.pixels, p.blocks);
    }
    gaps(&mut out, round);
    queues(&mut out, round);
    pages(&mut out, round);
    let fullest = |target: bool, quick: bool| {
        let measured = round.launches.iter().filter(move |l| !l.waves && (l.target, l.quick) == (target, quick) && (l.lived() || !l.cells.is_empty()));
        measured.max_by_key(|l| (l.lived() && !l.cells.is_empty(), l.cells.len()))
    };
    let (Some(toured), target, quick) = (fullest(false, false), fullest(true, false), fullest(true, true)) else { return out };
    for launch in [Some(toured), target, quick].into_iter().flatten() {
        let setup = setup(round, launch);
        if let Some(why) = unwalked(launch) {
            let _ = writeln!(out, "{setup}: {why} on the walk, after every stop was measured.\n");
        } else if !launch.lived() {
            let _ = writeln!(out, "{setup} ended early, so this is only what it had measured by then.\n");
        }
        if valid::only_the_walk_fails(launch) {
            let _ = writeln!(out, "**The walk does not count, so this round is not valid.** The FPS of its stops count: they were measured before it.\n");
        }
        let judged = launch.cells.iter().filter(|cell| !cell.frozen).map(|cell| (cell, valid::stop(launch, cell)));
        let (counted, raw): (Vec<_>, Vec<_>) = judged.partition(|(_, judged)| judged.counts() == Some(true));
        if !counted.is_empty() {
            let _ = writeln!(out, "{setup}, with every shader and draw in place and nothing compiled meanwhile\n");
            table(&mut out, round, &counted, false);
        }
        for cell in &launch.cells {
            if let Some(idle) = &cell.idle {
                let _ = writeln!(out, "<details><summary>Where the card stood still, {}</summary>", place(round, cell));
                idle.describe(&mut out, cell.gpu_ms, None);
                let _ = writeln!(out, "\n</details>\n");
            }
        }
        if raw.is_empty() {
            continue;
        }
        let names: Vec<String> = raw.iter().map(|(cell, _)| place(round, cell)).collect();
        let which = if counted.is_empty() { setup } else { format!("{setup}, {}", names.join(", ")) };
        let _ = if launch.complete == Some(false) {
            writeln!(
                out,
                "**{which}: this is not a performance result.** Part of the picture was missing, so the card did less than the title asked for.\n\n\
                 <details><summary>Raw numbers, only to find out why</summary>\n"
            )
        } else if raw.iter().any(|(_, judged)| judged.counts() == Some(false)) {
            writeln!(
                out,
                "**{which}: this is not a performance result.** The checks say what spoiled it.\n\n\
                 <details><summary>Raw numbers, only to find out why</summary>\n"
            )
        } else {
            writeln!(
                out,
                "**{which}: not confirmed as a performance result.** The checks say what is not known.\n\n\
                 <details><summary>Raw numbers</summary>\n"
            )
        };
        table(&mut out, round, &raw, true);
        out.push_str("</details>\n\n");
    }
    let drawn: Vec<String> = [Some(toured), target, quick]
        .into_iter()
        .flatten()
        .flat_map(|launch| launch.passes.iter().filter(|passes| passes.programs).map(move |passes| (launch, passes)))
        .filter_map(|(launch, passes)| {
            let name = round.stops.get(usize::from(passes.stop)).map_or("?", |stop| stop.name.as_str());
            Some(format!("| {name}, {} | {} |", labelled(round, launch), drawing(passes, launch.render)?))
        })
        .collect();
    if !drawn.is_empty() {
        let _ = writeln!(
            out,
            "Draws that shade pixels, standing still:\n\n| Stop | card ms | million pixels shaded | screens | shaded in vain | ms with other work beside | ns a pixel | checks |\n|---|---|---|---|---|---|---|---|\n{}\n",
            drawn.join("\n"),
        );
    }
    older(&mut out, round, toured);
    let (counted, raw): (Vec<_>, Vec<_>) = effects(round).into_iter().partition(|effect| effect.complete == Some(true));
    for (effects, raw) in [(counted, false), (raw, true)] {
        if effects.is_empty() {
            continue;
        }
        if raw {
            let _ = writeln!(out, "\n<details><summary>Options turned while part of the picture was missing, or may have been: not a gain or a loss</summary>");
        }
        let more = if raw { (" Missing before and after |", "---|") } else { ("", "") };
        let _ = writeln!(out, "\n| Option | Turned | ms per frame | card ms | noise | Picture | Shaders it moved, ms |{}\n|---|---|---|---|---|---|---|{}", more.0, more.1);
        for effect in effects {
            let missing = match (raw, effect.complete, effect.missing) {
                (false, ..) => String::new(),
                (true, None, _) => " not known |".to_owned(),
                (true, _, [before, after]) => format!(" {before} and {after} |"),
            };
            let _ = writeln!(
                out,
                "| `{}` | {}{}{} | {:+.2} ({:+.1}%){} | {} | {:.2} | {} | {} |{missing}",
                effect.key,
                if effect.was_on { "off" } else { "on" },
                effect.way.as_ref().map(|way| format!(" ({way})")).unwrap_or_default(),
                effect.doubt.as_ref().map(|doubt| format!(", but {}", doubt.why)).unwrap_or_default(),
                mean(&effect.gain),
                100.0 * mean(&effect.gain) / effect.before.max(0.001),
                if effect.clean { "" } else { " ?" },
                if effect.gpu.is_empty() { "-".to_owned() } else { format!("{:+.2}", mean(&effect.gpu)) },
                effect.noise,
                match effect.changed {
                    Some(true) => "changed",
                    Some(false) => "same",
                    None => "-",
                },
                match &effect.moved {
                    Err(why) => format!("not counted: {why}"),
                    Ok(moved) if moved.is_empty() => "-".to_owned(),
                    Ok(moved) => moved.iter().take(4).map(|(id, by)| format!("`{id:08x}` {by:+.2}")).collect::<Vec<_>>().join(", "),
                },
            );
        }
        if raw {
            let _ = writeln!(out, "\n</details>");
        }
    }
    for launch in [Some(toured), target, quick].into_iter().flatten() {
        for passes in launch.passes.iter().filter(|passes| !passes.rows.is_empty()) {
            let what = if passes.programs { "shader" } else { "pass" };
            let name = round.stops.get(usize::from(passes.stop)).map_or("?", |stop| stop.name.as_str());
            let _ = writeln!(
                out,
                "\n<details><summary>Card time by {what}, {name}, {} ({})</summary>\n\n| {what} | ms | with other work beside |{}",
                labelled(round, launch),
                clocked(launch, passes),
                if passes.programs { " thousand pixels | in vain | ns a pixel |\n|---|---|---|---|---|---|" } else { "\n|---|---|---|" },
            );
            for row in passes.rows.iter().take(40) {
                let program = row.program.map(|id| format!("`{id:08x}` ")).unwrap_or_default();
                let pixels = if passes.programs { format!(" {} |", pixel_columns(row)) } else { String::new() };
                let _ = writeln!(out, "| {program}{} | {:.2} | {:.2} |{pixels}", row.name, row.ms, row.beside_ms);
            }
            super::limits::describe(&mut out, round, launch, passes);
            let _ = writeln!(out, "\n</details>");
        }
    }
    waves(&mut out, round);
    out
}

const SHOWN_WAVES: usize = 40;
const OTHER_WAVES: usize = 12;
const SHOWN_PAGES: usize = 25;

struct Costly<'a> {
    programs: &'a [u32],
    pass: &'a str,
    stage: &'a str,
    ms: Option<f64>,
    beside_ms: f64,
    vain: Option<f64>,
    waves: f64,
    lanes: f64,
    helpers: f64,
    lost: f64,
    cycles: f64,
    running: Option<f64>,
    fits: u32,
    registers: u32,
}

impl Costly<'_> {
    fn busy(&self) -> f64 {
        self.waves * self.cycles
    }

    fn named(&self) -> String {
        let more = self.programs.len().saturating_sub(1);
        let first = self.programs.first().copied().unwrap_or_default();
        format!("`{first:08x}`{} {}", if more > 0 { format!(" and {more} more") } else { String::new() }, self.pass)
    }
}

fn costly<'a>(passes: &'a Passes, waves: &'a super::Waves) -> Vec<Costly<'a>> {
    let shares = |wave: &super::Wave, id: u32| wave.programs.contains(&id);
    let mut all: Vec<Costly<'a>> = waves
        .rows
        .iter()
        .map(|wave| {
            let timed: Vec<&Pass> = passes.rows.iter().filter(|row| row.program.is_some_and(|id| shares(wave, id))).collect();
            let first = |other: &super::Wave| other.programs.iter().any(|id| shares(wave, *id)) && other.waves * other.cycles > wave.waves * wave.cycles;
            let own = !timed.is_empty() && !waves.rows.iter().any(first);
            let ms = own.then(|| timed.iter().map(|row| row.ms).sum::<f64>()).filter(|ms| *ms > 0.0);
            let sum = |pick: fn(&Pass) -> Option<f64>| timed.iter().filter_map(|row| pick(row)).sum::<f64>();
            let (shaded, shown) = (sum(|row| row.shaded), sum(|row| row.shown));
            let ended = (wave.waves - wave.lost).max(0.0);
            let running = ms.zip(waves.mhz).filter(|_| ended > 0.0 && waves.sms > 0)
                .map(|(ms, mhz)| ended * wave.cycles / (ms * 1e3 * mhz * f64::from(waves.sms)));
            Costly {
                programs: &wave.programs,
                pass: timed.iter().max_by(|a, b| a.ms.total_cmp(&b.ms)).map_or("", |row| row.name.as_str()),
                stage: &wave.stage,
                ms,
                beside_ms: if own { timed.iter().map(|row| row.beside_ms).sum() } else { 0.0 },
                vain: (own && shaded >= 1.0).then(|| 100.0 * (1.0 - (shown / shaded).min(1.0))),
                waves: wave.waves,
                lanes: wave.lanes,
                helpers: wave.helpers,
                lost: wave.lost,
                cycles: wave.cycles,
                running,
                fits: wave.fits,
                registers: wave.registers,
            }
        })
        .collect();
    all.sort_by(|a, b| b.ms.unwrap_or(0.0).total_cmp(&a.ms.unwrap_or(0.0)).then_with(|| b.busy().total_cmp(&a.busy())));
    all
}

fn clock_checks(passes: &Passes, waves: &super::Waves) -> Vec<String> {
    let (all, lost, counted) = passes.evidence.as_ref().and_then(|e| e.activity.as_ref()).map(|p| p.coverage()).unwrap_or_else(|| {
        waves.rows.iter().fold((0.0, 0.0, 0.0), |(all, lost, lanes), row| {
            (all + row.waves, lost + row.lost.max(0.0), lanes + if row.stage == "pixel" { row.lanes } else { 0.0 })
        })
    });
    let mut checks = Vec::new();
    if waves.mhz.is_none() {
        checks.push("the card's clock could not be read, so nothing says how many waves ran at once".to_owned());
    }
    if waves.sms != waves.busy_sms && waves.busy_sms > 0 {
        checks.push(format!("{} of {} SMs ran waves", waves.busy_sms, waves.sms));
    }
    if lost > 0.005 * all {
        checks.push(format!("{:.1}% of the waves ended without being timed", 100.0 * lost / all.max(1.0)));
    }
    if waves.missed > waves.refused {
        checks.push(format!("shaders without a complete clock sample: {}", waves.missed - waves.refused));
    }
    if waves.refused > 0 {
        checks.push(format!("{} shaders had no room for a count of their own and are left out", waves.refused));
    }
    if let Some(pixels) = passes.pixels {
        if pixels.full || pixels.lost != 0 || pixels.skipped != 0.0 {
            checks.push("pixel counts are incomplete".to_owned());
        } else if pixels.shaded >= 1.0 && (counted / pixels.shaded - 1.0).abs() > 0.05 {
            checks.push(format!("live pixel lanes account for {:.0}% of the separate pixel count", 100.0 * counted / pixels.shaded));
        }
    }
    checks.extend(passes.full.then(|| NO_ROOM.to_owned()));
    checks
}

fn waves(out: &mut String, round: &Round) {
    let clocked = |small: bool| round.launches.iter().find(move |launch| launch.waves && launch.small_pages == small);
    let Some(large) = clocked(false) else { return };
    let _ = writeln!(
        out,
        "\n**Warp activity by shader**, standing still, {}. A clock in every shader makes this launch slower, so none of it is a performance result.\n\n\
         Running waves are estimated from completed warp cycles, the sampled clock and the assigned time window. Capacity and registers describe the busiest variant by warp count. These are not stall counters.{}",
        setup(round, large),
        if large.complete == Some(false) { " **Part of the picture was missing in this launch.**" } else { "" },
    );
    if !large.passes.iter().any(|passes| passes.waves.is_some()) {
        let _ = writeln!(out, "\nNothing was timed: {}.", if large.lived() { "the driver gave no wave clock".to_owned() } else { ended(large) });
        return;
    }
    for passes in &large.passes {
        let Some(taken) = &passes.waves else { continue };
        let name = round.stops.get(usize::from(passes.stop)).map_or("?", |stop| stop.name.as_str());
        let mhz = taken.mhz.map(|mhz| format!(" at {mhz:.0} MHz")).unwrap_or_default();
        if let Some(profile) = passes.evidence.as_ref().and_then(|e| e.activity.as_ref()) {
            profile.describe(out, name);
        }
        let mut split: Vec<_> = taken.rows.iter().filter(|row| row.branch_samples > 0 && row.splits <= row.branch_samples).collect();
        split.sort_by_key(|row| std::cmp::Reverse(row.splits));
        if !split.is_empty() {
            let _ = writeln!(out, "\n<details><summary>Warp splits, {name}</summary>\n\nFirst three potentially divergent branches outside loops per shader. Counts exclude helper lanes.\n\n| shader | stage | sampled branches | split |\n|---|---|---:|---:|");
            for row in split.iter().take(20) {
                let first = row.programs.first().copied().unwrap_or_default();
                let _ = writeln!(out, "| `{first:08x}` | {} | {} | {:.1}% |", row.stage, row.branch_samples, 100.0 * row.splits as f64 / row.branch_samples as f64);
            }
            let _ = writeln!(out, "\n</details>");
        }
        let checks = clock_checks(passes, taken);
        let all = costly(passes, taken);
        let (timed, others): (Vec<_>, Vec<_>) = all.iter().partition(|row| row.ms.is_some());
        let _ = writeln!(
            out,
            "\n<details{}><summary>Waves by shader, {name}: {} SMs{mhz}, {:.1} ms a frame with the clock on, {} frames{}</summary>\n\n\
             | shader | stage | ms | thousand pixels or lanes | in vain | waves | lanes a wave | helpers a wave | cycles a wave | est. waves per SM | capacity | registers | not timed |\n\
             |---|---|---|---|---|---|---|---|---|---|---|---|---|",
            if passes.stop == 0 { " open" } else { "" },
            taken.sms,
            passes.frame_ms,
            taken.frames,
            if checks.is_empty() { String::new() } else { format!(" ({})", checks.join(", ")) },
        );
        for row in timed.iter().take(SHOWN_WAVES).chain(others.iter().take(OTHER_WAVES)) {
            let each = row.waves.max(1.0);
            let _ = writeln!(
                out,
                "| {} | {} | {}{} | {:.0} | {} | {:.0} | {:.1} | {} | {:.0} | {} | {} | {} | {} |",
                row.named(),
                row.stage,
                row.ms.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.2}")),
                if row.beside_ms > 0.05 { format!(" ({:.2} beside other work)", row.beside_ms) } else { String::new() },
                row.lanes / 1e3,
                row.vain.map_or_else(|| "-".to_owned(), |vain| format!("{vain:.0}%")),
                row.waves,
                row.lanes / each,
                if row.stage == "pixel" { format!("{:.1}", row.helpers / each) } else { "-".to_owned() },
                row.cycles,
                row.running.map_or_else(|| "-".to_owned(), |running| format!("{running:.1}")),
                row.fits,
                row.registers,
                if row.lost > 0.005 * row.waves { format!("{:.0}%", 100.0 * row.lost / each) } else { "0%".to_owned() },
            );
        }
        let _ = writeln!(out, "\n</details>");
    }
    if let Some(small) = clocked(true) {
        by_page_size(out, round, large, small);
    }
}

fn by_page_size(out: &mut String, round: &Round, large: &Launch, small: &Launch) {
    let share = |launch: &Launch| launch.pages().map(|[huge, big, least]| 100.0 * (huge + big) as f64 / (huge + big + least).max(1) as f64);
    let told = |share: Option<f64>| share.map_or_else(|| "the module does not say".to_owned(), |share| format!("{share:.0}%"));
    let _ = writeln!(
        out,
        "\n**Large pages against 4 KiB pages**, the same launch twice. Memory in large pages: {} against {}.{}",
        told(share(large)),
        told(share(small)),
        match (share(large), share(small)) {
            (Some(a), Some(b)) if b < 10.0 && a > 50.0 => "",
            (Some(_), Some(_)) => " **The page size did not change the way it should, so this comparison says nothing.**",
            _ => " **Nothing proves the page size changed.**",
        },
    );
    if !small.passes.iter().any(|passes| passes.waves.is_some()) {
        let _ = writeln!(out, "\nNothing was timed with 4 KiB pages: {}.", ended(small));
        return;
    }
    for passes in &large.passes {
        let other = small.passes.iter().find(|other| other.stop == passes.stop);
        let Some((other, (now, then))) = other.and_then(|other| Some((other, passes.waves.as_ref().zip(other.waves.as_ref())?))) else { continue };
        let name = round.stops.get(usize::from(passes.stop)).map_or("?", |stop| stop.name.as_str());
        let (now, then) = (costly(passes, now), costly(other, then));
        let mut pairs: Vec<(&Costly<'_>, &Costly<'_>, f64)> = now
            .iter()
            .filter_map(|a| {
                let b = then.iter().find(|b| (b.programs, b.stage) == (a.programs, a.stage))?;
                Some((a, b, b.ms? - a.ms?))
            })
            .collect();
        let (with, without) = pairs.iter().fold((0.0, 0.0), |(a, b), pair| (a + pair.0.ms.unwrap_or(0.0), b + pair.1.ms.unwrap_or(0.0)));
        pairs.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
        let _ = writeln!(
            out,
            "\n<details{}><summary>{name}: {:.1} ms a frame with large pages, {:.1} with 4 KiB pages; {with:.1} against {without:.1} ms in the shaders both have</summary>\n\n\
             | shader | stage | ms, large | ms, 4 KiB | more with 4 KiB | cycles a wave, large | cycles a wave, 4 KiB | more with 4 KiB |\n|---|---|---|---|---|---|---|---|",
            if passes.stop == 0 { " open" } else { "" },
            passes.frame_ms,
            other.frame_ms,
        );
        for (a, b, by) in pairs.iter().take(SHOWN_PAGES) {
            let more = |a: f64, b: f64| 100.0 * (b / a.max(0.001) - 1.0);
            let (large, small) = (a.ms.unwrap_or(0.0), b.ms.unwrap_or(0.0));
            let _ = writeln!(
                out,
                "| {} | {} | {large:.2} | {small:.2} | {by:+.2} ({:+.0}%) | {:.0} | {:.0} | {:+.0}% |",
                a.named(),
                a.stage,
                more(large, small),
                a.cycles,
                b.cycles,
                more(a.cycles, b.cycles),
            );
        }
        let _ = writeln!(out, "\n</details>");
    }
}

fn pages(out: &mut String, round: &Round) {
    let known: Vec<(usize, [u64; 3])> = round.launches.iter().enumerate().filter_map(|(at, launch)| Some((at + 1, launch.pages()?))).collect();
    if known.is_empty() {
        return;
    }
    let _ = writeln!(out, "| Launch | card memory in 2 MiB pages, GiB | in 64 KiB | in 4 KiB |\n|---|---|---|---|");
    for (launch, sizes) in known {
        let [huge, big, small] = sizes.map(|bytes| bytes as f64 / f64::from(1 << 30));
        let _ = writeln!(out, "| {launch} | {huge:.1} | {big:.1} | {small:.1} |");
    }
    out.push('\n');
}

const KINDS: [&str; 8] = ["unknown", "draw", "indexed", "mesh", "indirect_draw", "dispatch", "indirect_dispatch", "internal"];
const SECOND: u64 = 1_000_000;

struct Rows<'a> {
    rows: Vec<Reading>,
    launch: u64,
    order: u64,
    asked: &'a [String],
}

impl Rows<'_> {
    fn add(&mut self, name: &str, subject: u32, value: f64) {
        let Some(metric) = self.asked.iter().position(|metric| metric == name) else { return };
        self.order += 1;
        self.rows.push(Reading {
            metric: metric as u16,
            at_us: self.launch * SECOND + self.order,
            subject: Some(subject),
            value: if value.is_finite() { value } else { 0.0 },
        });
    }

    fn may(&mut self, name: &str, subject: u32, value: Option<f64>) {
        if let Some(value) = value {
            self.add(name, subject, value);
        }
    }
}

fn code(end: End) -> f64 {
    match end {
        End::Held => 0.0,
        End::Lost => 1.0,
        End::Froze => 2.0,
        End::Broke => 3.0,
        End::Stopped => 4.0,
        End::Caught => 5.0,
    }
}

fn arm(round: &Round, key: &str) -> Option<u32> {
    round.arms.iter().position(|arm| arm.key == key || arm.key.strip_prefix(pengvin_core::switch::PREFIX) == Some(key)).map(|at| at as u32)
}

pub(crate) fn rows(round: &Round, launch: &Launch, asked: &[String]) -> Vec<Reading> {
    let mut out = Rows { rows: Vec::new(), launch: round.launches.len() as u64, order: 0, asked };
    out.add("round.end", 0, code(launch.end));
    out.add("round.alive", 0, launch.alive_s);
    out.add("round.total", 0, launch.total_s);
    out.add("round.marks", 0, f64::from(u8::from(launch.marks)));
    for (name, [x, y]) in [("render", launch.render), ("output", launch.output)] {
        if x != 0 && y != 0 {
            out.add(&format!("round.{name}_width"), 0, f64::from(x));
            out.add(&format!("round.{name}_height"), 0, f64::from(y));
        }
    }
    out.may("round.reached", 0, launch.reached.map(f64::from));
    out.add("round.prepared", 0, launch.prepared_s);
    out.add("round.target", 0, f64::from(u8::from(launch.target) + u8::from(launch.quick)));
    out.may("round.complete", 0, launch.complete.map(|complete| f64::from(u8::from(complete))));
    for (at, gap) in launch.gaps.iter().enumerate() {
        let at = at as u32;
        out.add("round.missing_from", at, gap.from_s);
        out.may("round.missing_stop", at, gap.stop.map(f64::from));
        for (slot, program) in gap.programs.iter().take(4).enumerate() {
            out.add("round.missing_program", at * 4 + slot as u32, f64::from(*program));
        }
    }
    for (name, [wide, high]) in [("round.render", launch.render), ("round.output", launch.output)] {
        out.add(name, 0, f64::from(wide << 16 | high));
    }
    for (id, on) in launch.set.iter().enumerate() {
        out.add("round.arm", id as u32, f64::from(u8::from(*on)));
    }
    for (at, ended) in launch.runaways.iter().enumerate() {
        for (name, value) in [
            ("round.runaway", ended.times),
            ("round.runaway_program", ended.program),
            ("round.runaway_at", ended.at),
            ("round.runaway_pace", ended.pace),
            ("round.runaway_x", ended.group[0]),
            ("round.runaway_y", ended.group[1]),
            ("round.runaway_z", ended.group[2]),
            ("round.runaway_left", ended.compared[0]),
            ("round.runaway_right", ended.compared[1]),
        ] {
            out.add(name, at as u32, f64::from(value));
        }
    }
    for (at, xid) in launch.xids.iter().enumerate() {
        out.add("round.xid", at as u32, f64::from(*xid));
    }
    for (at, stuck) in launch.stuck.iter().enumerate() {
        let at = at as u32;
        out.add("round.stuck", at, f64::from(stuck.seconds));
        out.add("round.stuck_kind", at, KINDS.iter().position(|kind| *kind == stuck.kind).unwrap_or(0) as f64);
        for (slot, program) in stuck.programs.iter().enumerate().filter(|(_, program)| **program != 0) {
            out.add("round.stuck_program", at * 4 + slot as u32, f64::from(*program));
        }
        for (name, value) in ["round.stuck_x", "round.stuck_y", "round.stuck_z"].into_iter().zip(stuck.groups) {
            out.add(name, at, f64::from(value));
        }
        if let Some(phase) = stuck.phase_id {
            out.add("round.stuck_phase", at, f64::from(phase));
        }
    }
    for note in &launch.settled {
        if let Note::Settled { stop, seconds, left, .. } = note {
            out.add("round.settled", u32::from(*stop), *seconds);
            out.add("round.left", u32::from(*stop), *left as f64);
        }
    }
    for cell in &launch.cells {
        let flipped = cell.flipped.as_ref().and_then(|key| arm(round, key)).map_or(0, |at| at + 1);
        let subject = u32::from(cell.stop) << 24 | u32::from(cell.walked_m.is_some()) << 21 | u32::from(cell.frozen) << 20 | flipped << 10 | cell.turn.min(1023);
        for (name, value) in [
            ("round.frame", cell.frame_ms),
            ("round.median", cell.median_ms),
            ("round.p99", cell.p99_ms),
            ("round.frames", f64::from(cell.frames)),
            ("round.draws", cell.draws),
            ("round.builds", (cell.builds + cell.urgent) as f64),
            ("round.dropped", cell.dropped as f64),
            ("round.moved", f64::from(cell.moved_m)),
            ("round.turned", f64::from(cell.turned)),
        ] {
            out.add(name, subject, value);
        }
        if let Some(free) = cell.free.as_ref().filter(|free| free.clean()) {
            out.add("round.free_ms", subject, free.mean_ms());
            out.add("round.free_fps", subject, free.summary.mean_fps);
            out.may("round.free_low_1", subject, free.summary.low_1_percent_fps);
            out.may("round.free_p99", subject, free.summary.p99_frame_ms);
            out.add("round.free_intervals", subject, free.summary.interval_count as f64);
        }
        if let Some(idle) = &cell.idle {
            idle.emit(|name, value| out.add(name, subject, value));
        }
        if let Some(check) = &cell.readback {
            let id = arm(round, &check.key).map_or(0, |at| at + 1);
            let control = u32::from(cell.stop) << 24 | 1 << 20 | id << 10 | cell.turn.saturating_sub(1).min(1023);
            out.add("round.readback_matched", control, check.matched as f64);
            out.add("round.readback_stable", control, check.stable as f64);
            out.add("round.readback_changed", control, check.changed as f64);
            if let Some(first) = &check.first {
                out.add("round.readback_first", control, first.offset as f64);
            }
        }
        for (name, value) in [("round.gpu", cell.gpu_ms), ("round.span", cell.span_ms), ("round.gfx", cell.gfx_ms), ("round.cpu", cell.cpu_ms)] {
            out.may(name, subject, value);
        }
        for (call, name) in ["round.driver_begin", "round.driver_end", "round.driver_submit"].into_iter().enumerate() {
            out.may(name, subject, cell.driver_ms.map(|calls| calls[call]));
        }
        if let Some(memory) = &cell.memory {
            for (name, value) in [
                ("round.card", memory.card_mib),
                ("round.ours", memory.ours_mib),
                ("round.ram", memory.ram_mib),
                ("round.shared", memory.shared_mib),
            ] {
                out.may(name, subject, value.map(|mib| mib as f64));
            }
        }
        if let Some(picture) = cell.picture.as_ref().filter(|_| cell.flipped.is_some()) {
            out.add("round.picture", subject, picture.worst);
            out.add("round.picture_noise", subject, picture.noise_worst);
        }
    }
    for passes in &launch.passes {
        if !launch.waves {
            by_pass(&mut out, passes);
            if let Some(stops) = super::limits::stops(launch, passes) {
                let subject = u32::from(passes.stop) << 24;
                out.add("round.clock_us", subject, stops.each_us);
                out.may("round.waits_estimate_ms", subject, stops.all_ms());
            }
            continue;
        }
        let stop = u32::from(passes.stop) << 24;
        if let Some(profile) = passes.evidence.as_ref().and_then(|e| e.activity.as_ref()) {
            profile.emit(|name, value| out.add(name, stop, value));
        }
        let Some(waves) = &passes.waves else { continue };
        out.add("round.wave_sms", stop, f64::from(waves.busy_sms));
        out.may("round.wave_mhz", stop, waves.mhz);
        for wave in &waves.rows {
            let Some(program) = wave.programs.first() else { continue };
            out.add("round.wave_count", *program, wave.waves);
            out.add("round.wave_lanes", *program, wave.lanes);
            out.add("round.wave_cycles", *program, wave.cycles);
        }
    }
    out.rows
}

fn by_pass(out: &mut Rows<'_>, passes: &Passes) {
    let stop = u32::from(passes.stop) << 24;
    if let Some(evidence) = &passes.evidence {
        evidence.rows(passes, |name, subject, value| out.add(name, subject, value));
    }
    if !passes.programs {
        out.add("round.pass_frame", stop, passes.frame_ms);
        out.add("round.pass_lost", stop, f64::from(passes.lost) + if passes.full { 1e6 } else { 0.0 });
    }
    for row in &passes.rows {
        match row.program {
            Some(program) => {
                out.add("round.program", program, row.ms);
                out.add("round.program_beside", program, row.beside_ms);
                out.may("round.program_shaded", program, row.shaded);
                out.may("round.program_shown", program, row.shown);
            }
            None => {
                let pass = pengvin_gpu::d3d12x::pass_time::number(&row.name).map(u32::from);
                out.add("round.pass", stop | pass.unwrap_or(0xff), row.ms);
            }
        }
    }
}

pub(crate) fn words(round: &Round) -> Vec<(String, String)> {
    let short = |text: String| -> String { text.chars().filter(|c| !c.is_control()).take(100).collect() };
    let verdict = match &round.verdict {
        Verdict::Held => "held".to_owned(),
        Verdict::Culprits { keys, toured } => format!("{}: {}", if *toured { "culprit, toured" } else { "culprit" }, keys.join(" ")),
        Verdict::Among { keys } => format!("among {}", keys.len()),
        Verdict::Elsewhere => "elsewhere".to_owned(),
        Verdict::Unfinished { why } => format!("unfinished: {why}"),
    };
    let live = |launch: &Launch| -> Vec<Option<bool>> {
        let measured = launch.cells.iter().filter(|cell| !cell.frozen).map(|cell| valid::stop(launch, cell).counts());
        measured.chain(unwalked(launch).map(|_| Some(false))).collect()
    };
    let all: Vec<Option<bool>> = round.launches.iter().flat_map(live).collect();
    let performance = match all.iter().copied().reduce(worst) {
        Some(Some(true)) => "yes".to_owned(),
        Some(Some(false)) => format!("no: {} of {} stops count", all.iter().filter(|counts| **counts == Some(true)).count(), all.len()),
        _ => "not confirmed".to_owned(),
    };
    let mut words = vec![("round.verdict".to_owned(), short(verdict)), ("round.performance".to_owned(), performance)];
    words.extend(round.stops.iter().enumerate().map(|(at, stop)| (format!("round.stop.{at}"), short(stop.name.clone()))));
    words.extend(round.arms.iter().enumerate().map(|(at, arm)| {
        let state = format!("{} {} {}", arm.key, if arm.on { "on" } else { "off" }, if arm.live { "live" } else { "launch" });
        (format!("round.arm.{at}"), short(state + match (arm.marked, arm.fix) {
            (true, true) => " suspect fix",
            (true, false) => " suspect",
            (false, true) => " fix",
            (false, false) => "",
        }))
    }));
    words.extend(round.launches.iter().enumerate().map(|(at, launch)| (format!("round.launch.{}", at + 1), short(ended(launch)))));
    words
}
