use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use super::write::{At, ENDED, HEAD, LANES, LOOPS, LOOPS_KEPT, MEMORY, Meta, Place, SLOT, STAGES};

const PROGRAMS: usize = 10;
const GROUPS: usize = 8;
const PLACES: usize = 6;
const JUST: u32 = 100_000;
const MOST_GROUPS: u64 = 1 << 22;
const MOST_ALONG: u32 = 1 << 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warp {
    pub sm: u16,
    pub slot: u16,
    pub program: u32,
    pub meta: Meta,
    pub size: u32,
    pub who: [u32; 4],
    pub asked: [u32; 4],
    pub lanes: [At; LANES],
    pub loops: Vec<Loop>,
    pub accesses: Vec<Access>,
    pub began: u32,
    pub ended: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    pub lane: u32,
    pub address: u64,
    pub site: u32,
    pub op: u32,
    pub align: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop {
    pub turns: u32,
    pub limit: u32,
}

impl Warp {
    pub fn read(sm: usize, slot: usize, words: &[u32; SLOT / 4]) -> Option<Self> {
        let four = |at: usize| -> [u32; 4] { std::array::from_fn(|k| words[at / 4 + k]) };
        let [program, meta, size, began] = four(HEAD);
        if meta == 0 && program == 0 {
            return None;
        }
        let meta = Meta::of(meta);
        Some(Self {
            sm: sm as u16,
            slot: slot as u16,
            program,
            meta,
            size,
            who: four(HEAD + 16),
            asked: four(HEAD + 32),
            lanes: std::array::from_fn(|lane| At::of(words[lane])),
            accesses: (0..LANES).filter(|&lane| At::of(words[lane]).runs()).filter_map(|lane| {
                let [lo, hi, site, detail] = four(MEMORY + lane * 16);
                let address = u64::from(lo) | u64::from(hi) << 32;
                let align = 1u32.checked_shl(detail >> 16)?;
                (site != 0).then_some(Access { lane: lane as u32, address, site, op: detail & 0xffff, align })
            }).collect(),
            loops: words[LOOPS / 4..][..2 * (meta.loops as usize).min(LOOPS_KEPT)]
                .chunks(2)
                .map(|cell| Loop { turns: cell[0], limit: cell[1] })
                .collect(),
            began,
            ended: words[ENDED / 4],
        })
    }

    pub fn runs(&self) -> bool {
        self.lanes.iter().any(|at| at.runs())
    }

    fn demoted(&self) -> bool {
        !self.runs() && self.lanes.iter().any(|at| at.place == Place::Demoted)
    }

    pub fn is(&self, other: &Self) -> bool {
        (self.sm, self.slot, self.program, self.meta, self.who, self.asked)
            == (other.sm, other.slot, other.program, other.meta, other.who, other.asked)
            && self.began == other.began
    }

    fn last(&self) -> u32 {
        if self.runs() || self.demoted() { self.began } else { self.ended }
    }

    fn half(&self) -> u32 {
        self.who[3] / LANES as u32
    }

    fn left(&self) -> u32 {
        self.lanes[self.who[3] as usize % LANES].passed
    }

    fn running(&self) -> impl Iterator<Item = At> + '_ {
        self.lanes.iter().copied().filter(|at| at.runs())
    }
}

#[derive(Clone, Copy)]
struct Span(u32, u32);

impl Span {
    fn of(values: impl Iterator<Item = u32>) -> Option<Self> {
        values.fold(None, |span, value| match span {
            None => Some(Self(value, value)),
            Some(Self(low, high)) => Some(Self(low.min(value), high.max(value))),
        })
    }
}

impl std::fmt::Display for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0 == self.1 { write!(f, "{}", self.0) } else { write!(f, "{}-{}", self.0, self.1) }
    }
}

pub struct Look<'a> {
    pub when: &'a str,
    pub warps: &'a [Warp],
    pub before: Option<(&'a [Warp], f32)>,
    pub call: [u32; 4],
    pub name: &'a dyn Fn(u32) -> Option<String>,
}

fn place(at: At, meta: Meta) -> String {
    let (nth, barriers, loops) = (at.nth, meta.barriers, meta.loops);
    match at.place {
        Place::Start => "at the start".into(),
        Place::Barrier => format!("waiting at barrier {nth}/{barriers}"),
        Place::Past => format!("after barrier {nth}/{barriers}"),
        Place::Loop => format!("in loop {nth}/{loops}"),
        Place::Ray => format!("at ray query {nth}"),
        Place::Out | Place::Demoted => "out".into(),
    }
}

fn places(warp: &Warp) -> String {
    let mut lanes: BTreeMap<(Place, u32), (u32, Vec<u32>)> = BTreeMap::new();
    for at in warp.running() {
        let (count, passed) = lanes.entry((at.place, at.nth)).or_default();
        *count += 1;
        passed.push(at.passed);
    }
    let alone = lanes.len() == 1;
    let parts = lanes.into_iter().map(|((of, nth), (count, passed))| {
        let text = place(At { place: of, nth, passed: 0 }, warp.meta);
        let passed = Span::of(passed.into_iter()).unwrap_or(Span(0, 0));
        if alone { format!("{text}, {passed} passed") } else { format!("{count} lanes {text}, {passed} passed") }
    });
    parts.collect::<Vec<_>>().join(" + ")
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Fit {
    Apart,
    Split,
    Looped,
    Missing,
    Even,
}

type Group<'a> = ((u32, u16, [u32; 4], [u32; 3]), Vec<&'a Warp>);

fn fit(warps: &[&Warp]) -> Fit {
    let here: BTreeSet<u32> = warps.iter().filter(|w| w.runs()).map(|w| w.half()).collect();
    let passed = Span::of(warps.iter().flat_map(|w| w.running().map(|at| at.passed)));
    let waits = warps.iter().flat_map(|w| w.running()).any(|at| at.place == Place::Barrier);
    let left = Span::of(warps.iter().filter(|w| !here.contains(&w.half())).map(|w| w.left()));
    let Some(Span(low, high)) = passed else { return Fit::Even };
    if low != high || waits && left.is_some_and(|left| left.0 <= high) {
        return Fit::Apart;
    }
    if !waits {
        return Fit::Even;
    }
    let places = |w: &Warp| w.running().map(|at| (at.place, at.nth)).collect::<BTreeSet<_>>().len();
    if warps.iter().any(|w| places(w) > 1) {
        return Fit::Split;
    }
    if warps.iter().flat_map(|w| w.running()).any(|at| at.place != Place::Barrier) {
        return Fit::Looped;
    }
    if here.len() < warps[0].size.div_ceil(LANES as u32) as usize { Fit::Missing } else { Fit::Even }
}

fn groups<'a>(warps: &'a [Warp], held: &[&Warp]) -> Vec<Group<'a>> {
    let holds = |warp: &Warp| held.iter().any(|held| std::ptr::eq(*held, warp));
    let mut groups: BTreeMap<_, Vec<&Warp>> = BTreeMap::new();
    for warp in warps.iter().filter(|w| w.meta.grouped() && w.meta.barriers != 0 && !w.demoted()) {
        let [x, y, z, _] = warp.who;
        groups.entry((warp.program, warp.sm, warp.asked, [x, y, z])).or_default().push(warp);
    }
    groups.into_iter().filter(|(_, warps)| warps.iter().any(|w| w.runs()) && warps.iter().all(|w| !w.runs() || holds(w))).collect()
}

fn wrong(asked: [u32; 4]) -> bool {
    let [x, y, z, _] = asked;
    let all = u64::from(x).saturating_mul(y.into()).saturating_mul(z.into());
    all > MOST_GROUPS || [x, y, z].iter().any(|&along| along >= MOST_ALONG)
}

fn named(warp: &Warp, look: &Look<'_>) -> String {
    let id = warp.program;
    let stage = STAGES[warp.meta.model as usize % STAGES.len()];
    (look.name)(id).map_or_else(|| format!("{id:08x} {stage}"), |name| format!("{name} ({id:08x}) {stage}"))
}

fn ago(now: u32, then: u32) -> f32 {
    now.wrapping_sub(then) as f32 * 1.024e-3
}

fn counts(of: &[&Warp], meta: Meta, out: &mut Vec<String>) {
    if !meta.grouped() {
        if meta.model == 4 {
            let along = |axis: usize| Span::of(of.iter().map(|w| w.who[axis])).unwrap_or(Span(0, 0));
            out.push(format!("  pixels {} {}", along(0), along(1)));
        }
        return;
    }
    let asked: BTreeSet<[u32; 4]> = of.iter().map(|w| w.asked).collect();
    for [x, y, z, draw] in asked.iter().take(3).copied() {
        let mine = || of.iter().filter(move |w| w.asked == [x, y, z, draw]);
        let along = |axis: usize| Span::of(mine().map(|w| w.who[axis])).unwrap_or(Span(0, 0));
        let draw = if meta.model == 5 { String::new() } else { format!(" for draw {draw}") };
        let over = if wrong([x, y, z, 0]) { ", more than a card may run" } else { "" };
        out.push(format!("  the card read {x}x{y}x{z} groups{draw}{over}; these are {} {} {}", along(0), along(1), along(2)));
    }
    if asked.len() > 3 {
        out.push(format!("  and {} more counts", asked.len() - 3));
    }
}

fn program(of: &[&Warp], ended: usize, now: u32, look: &Look<'_>, out: &mut Vec<String>) {
    let first = of[0];
    let meta = first.meta;
    let mut stands: BTreeMap<(Place, u32), (BTreeSet<(u16, u16)>, Vec<u32>)> = BTreeMap::new();
    for warp in of {
        for at in warp.running() {
            let (warps, passed) = stands.entry((at.place, at.nth)).or_default();
            warps.insert((warp.sm, warp.slot));
            passed.push(at.passed);
        }
    }
    let mut stands: Vec<_> = stands.into_iter().collect();
    stands.sort_by_key(|(_, (warps, _))| std::cmp::Reverse(warps.len()));
    let more = stands.len().saturating_sub(PLACES);
    let stood = look.before.map(|(before, _)| of.iter().filter(|w| before.iter().any(|b| b.is(w))).count());
    let stood = stood.map_or_else(String::new, |stood| format!(", {stood} the same as before"));
    let ages = Span::of(of.iter().map(|w| ago(now, w.began) as u32)).unwrap_or(Span(0, 0));
    out.push(format!("{}: {} warps began and did not end{stood}; {ended} ended before them", named(first, look), of.len()));
    out.push(format!("  they began {ages} ms before the newest record"));
    for ((of, nth), (warps, passed)) in stands.into_iter().take(PLACES) {
        let mut text = format!("  {} {}", warps.len(), place(At { place: of, nth, passed: 0 }, meta));
        if let Some(passed) = Span::of(passed.into_iter()).filter(|_| meta.barriers != 0) {
            let _ = write!(text, " ({passed} passed)");
        }
        out.push(text);
    }
    if more != 0 {
        out.push(format!("  and {more} more places"));
    }
    let cells = (0..first.loops.len()).filter_map(|k| {
        let reached = || of.iter().map(move |w| w.loops[k]).filter(|cell| cell.turns != 0);
        let turns = Span::of(reached().map(|cell| cell.turns))?;
        let limit = Span::of(reached().map(|cell| cell.limit)).filter(|limit| limit.1 != 0);
        let limit = limit.map_or_else(String::new, |limit| format!(" of {limit}"));
        let moved = look.before.is_some_and(|(before, _)| {
            of.iter().any(|w| before.iter().any(|b| b.is(w) && b.loops[k].turns != w.loops[k].turns))
        });
        let moved = if look.before.is_none() { "" } else if moved { ", still turning" } else { ", not turning" };
        Some(format!("  loop {}/{} reached {turns}{limit} turns{moved}", k + 1, meta.loops))
    });
    out.extend(cells.take(PLACES));
    counts(of, meta, out);
}

fn finished(of: &[&Warp], now: u32, look: &Look<'_>, out: &mut Vec<String>) {
    let first = of[0];
    let last = of.iter().map(|w| ago(now, w.last())).fold(f32::MAX, f32::min);
    out.push(format!("{}: none running, the last of {} ended {last:.1} ms before the newest record", named(first, look), of.len()));
    counts(of, first.meta, out);
}

fn halves(((id, sm, _, [x, y, z]), warps): &Group<'_>, fit: Fit) -> String {
    let count = warps[0].size.div_ceil(LANES as u32).max(warps.iter().map(|w| w.half() + 1).max().unwrap_or(0));
    let mut parts = Vec::new();
    for half in 0..count.min(8) {
        let mine: Vec<_> = warps.iter().filter(|w| w.half() == half).collect();
        let running: Vec<_> = mine.iter().filter(|w| w.runs()).map(|w| places(w)).collect();
        parts.push(match (running.is_empty(), mine.iter().min_by_key(|w| w.left())) {
            (false, _) => format!("half {half} {}", running.join(" and ")),
            (true, Some(left)) => format!("half {half} left, {} passed", left.left()),
            (true, None) => format!("half {half} never seen"),
        });
    }
    let fit = match fit {
        Fit::Apart => "halves apart",
        Fit::Split => "one half split",
        Fit::Looped => "one half elsewhere",
        Fit::Missing => "a half missing",
        Fit::Even => "even",
    };
    format!("group {x},{y},{z} of {id:08x} on sm {sm}: {}: {fit}", parts.join(" | "))
}

fn verdict(held: &[&Warp], fits: &BTreeMap<Fit, usize>) -> String {
    if let Some(warp) = held.iter().find(|w| w.meta.grouped() && wrong(w.asked)) {
        let [x, y, z, _] = warp.asked;
        return format!("arguments, {:08x} was started with {x}x{y}x{z} groups", warp.program);
    }
    let count = |fit| fits.get(&fit).copied().unwrap_or(0);
    let (apart, split, looped, missing) = (count(Fit::Apart), count(Fit::Split), count(Fit::Looped), count(Fit::Missing));
    let loops = held.iter().filter(|w| w.running().any(|at| at.place == Place::Loop)).count();
    let waits = held.iter().filter(|w| w.running().any(|at| at.place == Place::Barrier)).count();
    if apart != 0 {
        format!("barrier, the halves of {apart} groups passed different counts of them")
    } else if split != 0 {
        format!("barrier, part of a warp waits alone in {split} groups")
    } else if looped != 0 {
        format!("{}, {looped} groups wait at a barrier for a half that is elsewhere", if loops != 0 { "loop" } else { "barrier" })
    } else if missing != 0 {
        format!("start, {missing} groups wait at a barrier for a half that never started")
    } else if loops == held.len() {
        "loop, every running warp is in one".into()
    } else if waits != 0 {
        format!("barrier, {waits} warps wait with all halves there")
    } else {
        "none, no barrier or long loop holds these warps".into()
    }
}

type Programs<'a> = BTreeMap<(u32, u32), Vec<&'a Warp>>;

fn by_program<'a>(warps: &[&'a Warp]) -> Programs<'a> {
    let mut programs = Programs::new();
    for &warp in warps {
        programs.entry((warp.program, warp.meta.model)).or_default().push(warp);
    }
    programs
}

fn called(call: [u32; 4], running: &Programs<'_>, ended: &Programs<'_>) -> Option<String> {
    let of = |of: &Programs<'_>, id: u32| of.iter().filter(|((program, _), _)| *program == id).map(|(_, w)| w.len()).sum::<usize>();
    let parts: Vec<String> = call
        .iter()
        .filter(|&&id| id != 0)
        .map(|&id| format!("{id:08x} {} running, {} ended", of(running, id), of(ended, id)))
        .collect();
    (!parts.is_empty()).then(|| format!("the call that stands: {}", parts.join("; ")))
}

pub fn tell(look: &Look<'_>) -> Vec<String> {
    let (running, ended): (Vec<&Warp>, Vec<&Warp>) = look.warps.iter().partition(|w| w.runs());
    let now = ended.iter().chain(&running).map(|w| w.last()).reduce(|now, then| if then.wrapping_sub(now) < 1 << 31 { then } else { now });
    let now = now.unwrap_or(0);
    let (programs, done) = (by_program(&running), by_program(&ended));
    let call = called(look.call, &programs, &done);
    let mut last: Vec<_> = done.iter().filter(|(id, _)| !programs.contains_key(id)).map(|(_, warps)| warps).collect();
    let newest = |warps: &Vec<&Warp>| warps.iter().map(|w| now.wrapping_sub(w.last())).min().unwrap_or(u32::MAX);
    last.retain(|warps| newest(warps) < JUST || look.call.contains(&warps[0].program));
    last.sort_by_key(|warps| (!look.call.contains(&warps[0].program), newest(warps)));
    if running.is_empty() {
        let mut out = vec![format!("{}: no warp is running", look.when)];
        out.extend(call);
        for warps in last.iter().take(PROGRAMS) {
            finished(warps, now, look, &mut out);
        }
        let unseen = ended.iter().filter(|w| w.demoted() && now.wrapping_sub(w.began) < JUST).count();
        let unseen = if unseen == 0 { String::new() } else { format!(", but {unseen} of dropped pixels, whose end this cannot see") };
        out.push(format!("verdict: not a shader of ours, every warp that began has ended{unseen}"));
        return out;
    }
    let before = look.before.map_or_else(String::new, |(_, seconds)| format!(", before is {seconds:.1} s ago"));
    let mut out = vec![format!("{}: {} warps of {} programs did not end{before}", look.when, running.len(), programs.len())];
    out.extend(call);
    let mut sorted: Vec<_> = programs.iter().collect();
    sorted.sort_by_key(|(_, warps)| std::cmp::Reverse(warps.len()));
    for (id, warps) in sorted.iter().take(PROGRAMS) {
        program(warps, done.get(id).map_or(0, Vec::len), now, look, &mut out);
    }
    if sorted.len() > PROGRAMS {
        out.push(format!("{} more programs", sorted.len() - PROGRAMS));
    }
    for warps in last.iter().filter(|warps| look.call.contains(&warps[0].program)) {
        finished(warps, now, look, &mut out);
    }
    let mut held = running.clone();
    if let Some((before, _)) = look.before {
        held.retain(|w| before.iter().any(|b| b.is(w)));
    }
    if held.is_empty() {
        held = running;
    }
    let groups = groups(look.warps, &held);
    let mut fits = BTreeMap::new();
    let mut sorted: Vec<_> = groups.iter().map(|group| (fit(&group.1), group)).collect();
    for (fit, _) in &sorted {
        *fits.entry(*fit).or_insert(0) += 1;
    }
    sorted.sort_by_key(|(fit, _)| *fit);
    for (fit, group) in sorted.iter().take(GROUPS) {
        out.push(halves(group, *fit));
    }
    if sorted.len() > GROUPS {
        let count = |fit| fits.get(&fit).copied().unwrap_or(0);
        out.push(format!(
            "of {} groups: {} with halves apart, {} with one half split, {} with one half elsewhere, {} with a half missing, {} even",
            sorted.len(),
            count(Fit::Apart),
            count(Fit::Split),
            count(Fit::Looped),
            count(Fit::Missing),
            count(Fit::Even)
        ));
    }
    out.push(format!("verdict: {}", verdict(&held, &fits)));
    out
}


pub(super) fn accesses(warps: &[Warp], call: [u32; 4], faults: &[(u64, u64)]) -> Vec<String> {
    let mut examples = BTreeMap::new();
    for warp in warps {
        for access in &warp.accesses {
            let at = access.address;
            let proximity = faults.iter().filter_map(|&(start, len)| {
                if at.wrapping_sub(start) < len {
                    Some(if len == 1 { 0 } else { 1 })
                } else {
                    (start >> 12 == at >> 12).then_some(2)
                }
            }).min();
            if !faults.is_empty() && proximity.is_none() {
                continue;
            }
            let aligned = at.is_multiple_of(u64::from(access.align));
            let priority = (proximity, aligned, !call.contains(&warp.program), warp.program, access.site);
            let (count, _, _) = examples.entry(priority).or_insert((0u32, warp, access));
            *count += 1;
        }
    }
    examples.into_iter().take(16).map(|((proximity, ..), (count, warp, access))| {
        let what = match access.op { 61 => "load", 62 => "store", _ => "atomic" };
        let at = access.address;
        let address = match proximity {
            Some(0) => ", fault address",
            Some(1) => ", within the fault range",
            Some(_) => ", same 4 KiB page as fault",
            None => "",
        };
        let alignment = if at.is_multiple_of(u64::from(access.align)) { "" } else { ", misaligned" };
        let stage = STAGES.get(warp.meta.model as usize).copied().unwrap_or("unknown");
        format!("last tracked access: {stage} {:08x}, SPIR-V instruction {} ({what}), {count} lanes, sample SM {} warp {} lane {} at {at:#x}, declared alignment {}{alignment}{address}",
            warp.program, access.site, warp.sm, warp.slot, access.lane, access.align)
    }).collect()
}
