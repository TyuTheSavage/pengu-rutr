mod ceu_ahead;
mod ceu_apart;
mod ceu_blur;
mod ceu_both;
mod ceu_copy;
mod ceu_early;
mod ceu_fixed;
mod ceu_fold;
mod ceu_hits;
mod ceu_lanes;
mod ceu_level;
mod ceu_list;
mod ceu_mail;
mod ceu_near;
mod ceu_nothing;
mod ceu_once;
mod ceu_reach;
mod ceu_rounds;
mod ceu_rows;
mod ceu_same;
mod ceu_spare;
mod ceu_spread;
mod ceu_sums;
mod ceu_words;
mod corpo_ahead;
mod corpo_counts;
mod corpo_echoes;
mod corpo_falls;
mod corpo_flat;
mod corpo_folds;
mod corpo_list;
mod corpo_products;
mod corpo_range;
mod corpo_rows;
mod corpo_slots;
mod corpo_sums;
mod corpo_tiles;
mod corpo_trees;
mod corpo_twice;
mod corpo_twins;
mod corpo_ways;
mod counters;
mod craft;
mod decode;
mod fios_append;
mod fios_back;
mod fios_keys;
mod fios_palette;
mod fios_tries;
mod fios_window;
mod halves;
mod idle;
mod loops;
mod luz_alike;
mod luz_flat;
mod luz_gates;
mod luz_late;
mod luz_list;
mod luz_rolls;
mod luz_scans;
mod luz_tables;
mod luz_unseen;
mod luz_votes;
mod masked;
mod quads;
mod scratch;
pub(super) mod sound;

use std::cell::{OnceCell, RefCell};
use crate::lane::maps::HashMap;

use super::graph::Graph;
use super::ir::*;
use super::pass::{self, Among};
use super::{Literals, Refused, meet, refuse};
use crate::spirv::{ShaderOptions, ShaderStage};

pub(super) use ceu_copy::split_sum;
pub(super) use ceu_lanes::Lanes;
pub(super) use corpo_ways::Ways;
pub(super) use craft::Craft;
pub(super) use loops::{Does, Place, Sum, Tally, Touch, Turns, touches};

const MOST_ROUNDS: usize = 8;
const MOST_IDLE: u32 = 2;
const MOST_TOLD: u32 = 48;

#[derive(Clone, Debug, Default)]
pub(super) struct Site {
    pub entry: At,
    pub exit: At,
    pub values: Vec<V>,
    pub words: Vec<u32>,
}

pub(super) trait Idiom: Sync {
    fn name(&self) -> &'static str;
    fn find(&self, seen: &Seen) -> Vec<Site>;
    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused>;
}

pub(super) trait Family: Sync {
    fn name(&self) -> &'static str;
    fn fits(&self, seen: &Seen) -> Option<Site>;
    fn make(&self, seen: &Seen, site: &Site) -> Result<Func, Refused>;
}

static FAMILIES: [&[&dyn Family]; 3] = [luz_list::FAMILIES, corpo_list::FAMILIES, ceu_list::FAMILIES];
static IDIOMS: [&[&dyn Idiom]; 5] = [OWN, luz_list::IDIOMS, corpo_list::IDIOMS, ceu_list::IDIOMS, luz_list::LAST];

const OWN: &[&dyn Idiom] = &[
    &decode::Decode,
    &fios_keys::Keys,
    &fios_back::Back,
    &fios_append::Append,
    &halves::Alone,
    &halves::Halves,
    &scratch::Scratch,
    &counters::Counters,
    &quads::Quads,
    &masked::Masked,
    &fios_tries::Tries,
    &fios_palette::Palette,
    &fios_window::Window,
];

#[derive(Default)]
pub(super) struct Uses {
    pub values: Vec<V>,
    pub ends: Vec<At>,
}

impl Uses {
    pub fn none(&self) -> bool {
        self.values.is_empty() && self.ends.is_empty()
    }
}

pub(super) struct Seen<'a> {
    pub f: &'a Func,
    pub opts: &'a ShaderOptions,
    pub graph: Graph,
    pub live: Vec<bool>,
    uses: OnceCell<Vec<Uses>>,
    early: OnceCell<Vec<At>>,
    after: OnceCell<Vec<At>>,
    wave: OnceCell<Vec<bool>>,
    group: OnceCell<Vec<bool>>,
    partial: OnceCell<Vec<bool>>,
    loops: OnceCell<Vec<Turns>>,
    touches: OnceCell<Vec<Touch>>,
    tallies: OnceCell<Vec<Tally>>,
    meets: OnceCell<bool>,
}

static UNUSED: Uses = Uses { values: Vec::new(), ends: Vec::new() };

impl<'a> Seen<'a> {
    pub fn of(f: &'a Func, opts: &'a ShaderOptions) -> Self {
        let graph = Graph::of(f);
        let live = pass::needed(f, &graph.order);
        Self {
            f,
            opts,
            graph,
            live,
            uses: OnceCell::new(),
            early: OnceCell::new(),
            after: OnceCell::new(),
            wave: OnceCell::new(),
            group: OnceCell::new(),
            partial: OnceCell::new(),
            loops: OnceCell::new(),
            touches: OnceCell::new(),
            tallies: OnceCell::new(),
            meets: OnceCell::new(),
        }
    }

    pub fn uses(&self, v: V) -> &Uses {
        let all = self.uses.get_or_init(|| {
            let mut all: Vec<Uses> = Vec::new();
            all.resize_with(self.f.insts.len(), Uses::default);
            for (k, inst) in self.f.insts.iter().enumerate() {
                if self.live[k] {
                    for &a in inst.args.iter().chain(&inst.guard) {
                        let users = &mut all[a.0 as usize].values;
                        if users.last() != Some(&V(k as u32)) {
                            users.push(V(k as u32));
                        }
                    }
                }
            }
            for &b in &self.graph.order {
                if let End::If(c, ..) = self.f.blocks[b as usize].end {
                    all[c.0 as usize].ends.push(b);
                }
            }
            all
        });
        all.get(v.0 as usize).unwrap_or(&UNUSED)
    }

    pub fn used(&self, v: V) -> bool {
        !self.uses(v).none()
    }

    pub fn early(&self, v: V) -> At {
        self.early.get_or_init(|| pass::earliest(self.f, &self.graph))[v.0 as usize]
    }

    pub fn after(&self, b: At) -> At {
        self.after.get_or_init(|| meet::after(self.f, &self.graph))[b as usize]
    }

    pub fn even(&self, v: V, among: Among) -> bool {
        let cell = if among == Among::Wave { &self.wave } else { &self.group };
        cell.get_or_init(|| pass::evenness(self.f, among, true))[v.0 as usize]
    }

    pub fn partial(&self, b: At) -> bool {
        self.partial.get_or_init(|| {
            self.even(V(0), Among::Wave);
            meet::partial(self.f, &self.graph, self.wave.get().unwrap())
        })[b as usize]
    }

    pub fn loops(&self) -> &[Turns] {
        self.loops.get_or_init(|| loops::turns(self))
    }

    pub fn touches(&self) -> &[Touch] {
        self.touches.get_or_init(|| loops::touches(self))
    }

    pub fn tallies(&self) -> &[Tally] {
        self.tallies.get_or_init(|| loops::tallies(self))
    }

    pub fn body(&self) -> impl Iterator<Item = (At, V)> + '_ {
        self.graph
            .order
            .iter()
            .flat_map(|&b| self.f.blocks[b as usize].body.iter().map(move |&v| (b, v)))
            .filter(|&(_, v)| self.live[v.0 as usize])
    }

    pub fn threads(&self) -> u32 {
        threads(self.f, self.opts)
    }

    pub fn lanes(&self) -> u32 {
        if self.f.paired { 64 } else { 32 }
    }
}

pub(super) fn straight(f: &Func, c: V) -> (V, bool) {
    let (mut c, mut on) = (c, true);
    while f.op(c) == Op::BNot {
        (c, on) = (f.args(c)[0], !on);
    }
    (c, on)
}

pub(super) fn group(f: &Func, opts: &ShaderOptions) -> [u32; 3] {
    let own = opts.workgroup_size.map(|n| n.max(1));
    f.size.unwrap_or_else(|| crate::spirv::flat_local_size(opts).map_or(own, |n| [n, 1, 1]))
}

pub(super) fn threads(f: &Func, opts: &ShaderOptions) -> u32 {
    group(f, opts).iter().product()
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Covered {
    pub family: Option<&'static str>,
    pub idioms: Vec<(&'static str, u32)>,
    pub refused: Vec<(&'static str, String)>,
}

impl Covered {
    pub fn is_empty(&self) -> bool {
        self.family.is_none() && self.idioms.is_empty() && self.refused.is_empty()
    }

    fn count(&mut self, name: &'static str) {
        match self.idioms.iter_mut().find(|held| held.0 == name) {
            Some(held) => held.1 += 1,
            None => self.idioms.push((name, 1)),
        }
    }

    fn refuse(&mut self, name: &'static str, why: Refused) {
        if !self.refused.iter().any(|held| held.0 == name && held.1 == why.0) {
            self.refused.push((name, why.0));
        }
    }
}

thread_local! {
    static COVERED: RefCell<Covered> = RefCell::default();
}

pub(super) fn report(covered: Covered) {
    COVERED.set(covered);
}

pub(super) fn regret(why: &Refused) {
    COVERED.with_borrow_mut(|covered| {
        covered.family = None;
        covered.idioms.clear();
        covered.refused.push(("every shape found", why.0.clone()));
    });
}

pub fn covered() -> Covered {
    COVERED.take()
}

pub(super) fn runs(opts: &ShaderOptions) -> bool {
    opts.target.nvidia_sm >= 75 && opts.target.tunes(super::FAMILIES)
}

pub(super) fn apply(mut f: Func, opts: &ShaderOptions, literals: &mut Literals, quads: bool) -> Func {
    let mut covered = Covered::default();
    if opts.stage == ShaderStage::Compute {
        f = coordinated(f, opts);
    }
    match whole(&f, opts, quads, &mut covered) {
        Some(made) => f = rewoven(made, opts, quads, &mut covered),
        None => {
            f = rewoven(f, opts, quads, &mut covered);
            if !covered.idioms.is_empty()
                && let Some(made) = whole(&f, opts, quads, &mut covered)
            {
                f = rewoven(made, opts, quads, &mut covered);
            }
        }
    }
    if own_samplers(&mut f, literals) != 0 {
        f = pass::clean(f);
    }
    report(covered);
    f
}

fn own_samplers(f: &mut Func, literals: &mut Literals) -> usize {
    let mut swaps = HashMap::default();
    for k in 0..f.insts.len() {
        let Op::Sampler { shadow } = f.insts[k].op else { continue };
        let words: Vec<u32> = f.insts[k].args.iter().take(4).filter_map(|&w| f.constant(w)).collect();
        if let [a, b, c, d] = words[..]
            && let Ok(own) = pass::interned(f, literals, ([a, b, c, d], shadow))
        {
            swaps.insert(V(k as u32), own);
        }
    }
    super::flow::swap_values(f, &swaps);
    swaps.len()
}

pub(super) struct Told {
    facts: pass::Facts,
    memo: HashMap<V, V>,
}

impl Told {
    pub fn of(facts: pass::Facts) -> Self {
        Self { facts, memo: HashMap::default() }
    }

    pub fn here(&mut self, f: &mut Func, v: V) -> V {
        self.at(f, v, MOST_TOLD)
    }

    fn at(&mut self, f: &mut Func, v: V, depth: u32) -> V {
        if depth == 0 {
            return v;
        }
        if let Some(&made) = self.memo.get(&v) {
            return made;
        }
        let made = self.made(f, v, depth - 1);
        self.memo.insert(v, made);
        made
    }

    fn made(&mut self, f: &mut Func, v: V, depth: u32) -> V {
        let Inst { op, ty, args: old, guard, home, exact, .. } = f.insts[v.0 as usize].clone();
        if ty == Ty::Bool
            && let Some(&on) = self.facts.get(&v)
        {
            return f.yes(on);
        }
        if op == Op::First && guard.is_some_and(|guard| names_one(f, guard) && corpo_ways::holds(f, &self.facts, guard)) {
            return self.at(f, old[0], depth);
        }
        if home != NOWHERE || old.is_empty() {
            return v;
        }
        if op == Op::Select {
            let on = self.at(f, old[0], depth);
            if let Some(on) = f.constant(on) {
                return self.at(f, old[if on != 0 { 1 } else { 2 }], depth);
            }
        }
        let new: Args = old.iter().map(|&a| self.at(f, a, depth)).collect();
        if new == old {
            return v;
        }
        let was = std::mem::replace(&mut f.exact, exact);
        let made = f.pure(op, ty, &new);
        f.exact = was;
        made
    }
}

fn names_one(f: &Func, c: V) -> bool {
    match f.op(c) {
        Op::BAnd => f.args(c).iter().any(|&a| names_one(f, a)),
        Op::UCmp(Cmp::Eq) => f.constant(f.args(c)[1]).is_some() && matches!(f.op(f.args(c)[0]), Op::Input(Input::Index | Input::LaneInWave)),
        _ => false,
    }
}

pub(super) fn deepened(f: &Func) -> Func {
    let mut own = f.clone();
    told_by_guards(&mut own, true);
    own
}

fn told_by_guards(f: &mut Func, all: bool) -> usize {
    let mut known: HashMap<V, Told> = HashMap::default();
    let mut made = 0;
    for k in 0..f.insts.len() {
        let Some(guard) = f.insts[k].guard.filter(|_| f.insts[k].home != NOWHERE) else { continue };
        let told = known.entry(guard).or_insert_with(|| {
            let mut facts = pass::Facts::default();
            pass::learn(f, &mut facts, guard, true);
            Told::of(facts)
        });
        let old = f.insts[k].args.clone();
        let op = f.insts[k].op;
        let deep = matches!(op, Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_)) || all && !op.lanes();
        let new: Args = old.iter().map(|&a| if deep { told.here(f, a) } else { pass::under(f, &told.facts, a, 10) }).collect();
        if new != old {
            f.insts[k].args = new;
            made += 1;
        }
    }
    made
}

fn coordinated(mut f: Func, opts: &ShaderOptions) -> Func {
    if told_by_guards(&mut f, false) != 0 {
        f = pass::rebuild(&f);
    }
    let grid = super::coordinates::Grid::new(opts);
    if super::coordinates::recover(&mut f, &grid) != 0 {
        f = pass::rebuild(&f);
    }
    if super::warp::recover(&mut f, &grid) != 0 {
        f = pass::clean(f);
    }
    if super::collectives::recover(&mut f) != 0 {
        f = pass::rebuild(&f);
    }
    if f.paired && meet::whole_reductions(&mut f) != 0 {
        f = pass::rebuild(&f);
    }
    f
}

#[derive(Clone, Copy, Default)]
struct Spent {
    last: usize,
    idle: u32,
    quiet: u32,
}

impl Spent {
    fn goes_on(&mut self, sites: &[Site]) -> bool {
        let work = sites.iter().map(|site| 1 + site.values.len()).sum();
        let grows = self.last != 0 && work >= self.last;
        self.idle += u32::from(grows);
        self.last = work;
        self.idle < MOST_IDLE
    }
}

fn rewoven(mut f: Func, opts: &ShaderOptions, quads: bool, covered: &mut Covered) -> Func {
    let all: Vec<&dyn Idiom> = IDIOMS.iter().copied().flatten().copied().collect();
    let mut spent = vec![Spent::default(); all.len()];
    let (mut turn, mut still, mut done) = (0, 0, true);
    while turn < MOST_ROUNDS * all.len() {
        let seen = Seen::of(&f, opts);
        let mut next = None;
        while next.is_none() && still < all.len() {
            let k = turn % all.len();
            if done || spent[k].quiet < MOST_IDLE {
                next = tried(all[k], &seen, quads, covered, &mut spent[k]);
                spent[k].quiet = if next.is_some() { 0 } else { spent[k].quiet + 1 };
            }
            turn += 1;
            still += 1;
        }
        drop(seen);
        match next {
            Some(next) => {
                f = pass::rebuild(&next);
                done = false;
            }
            None if !done => {
                f = pass::clean(f);
                done = true;
            }
            None => return f,
        }
        still = 0;
    }
    if done { f } else { pass::clean(f) }
}

fn tried(idiom: &dyn Idiom, seen: &Seen, quads: bool, covered: &mut Covered, spent: &mut Spent) -> Option<Func> {
    if spent.idle >= MOST_IDLE {
        return None;
    }
    let sites = idiom.find(seen);
    if sites.is_empty() || !spent.goes_on(&sites) {
        return None;
    }
    let mut next = seen.f.clone();
    let all = sites.iter().try_for_each(|site| idiom.rewrite(&mut next, site, seen.opts)).and_then(|()| fair(&next, seen, quads));
    let made = match all {
        Ok(()) => sites.len(),
        Err(why) => {
            covered.refuse(idiom.name(), why);
            next = seen.f.clone();
            if sites.len() == 1 { 0 } else { one_by_one(idiom, seen, &sites, quads, &mut next) }
        }
    };
    (0..made).for_each(|_| covered.count(idiom.name()));
    (made != 0).then_some(next)
}

fn one_by_one(idiom: &dyn Idiom, seen: &Seen, sites: &[Site], quads: bool, f: &mut Func) -> usize {
    let mut made = 0;
    for site in sites {
        let mut next = f.clone();
        if idiom.rewrite(&mut next, site, seen.opts).and_then(|()| fair(&next, seen, quads)).is_ok() {
            *f = next;
            made += 1;
        }
    }
    made
}

pub(super) fn sloped(f: &Func) -> bool {
    let g = Graph::of(f);
    let live = pass::needed(f, &g.order);
    let asks = |op: Op| match op {
        Op::Sample(how) => how.gather.is_none() && matches!(how.lod, Lod::Implicit | Lod::Bias),
        op => matches!(op, Op::QueryLod(_) | Op::Slope { .. } | Op::QuadLane(_) | Op::QuadAny),
    };
    g.order.iter().flat_map(|&b| &f.blocks[b as usize].body).any(|&v| live[v.0 as usize] && asks(f.op(v)))
}

fn fair(next: &Func, seen: &Seen, quads: bool) -> Result<(), Refused> {
    if group(next, seen.opts) != group(seen.f, seen.opts) {
        if quads && sloped(next) {
            return refuse("a group of another size around slopes of its own");
        }
        if seen.opts.stage != ShaderStage::Compute || threads(next, seen.opts) > 1024 {
            return refuse("a group of a size the stage has no room for");
        }
    }
    sound::check(next)?;
    if !meet::meets(next, seen.opts) && *seen.meets.get_or_init(|| meet::meets(seen.f, seen.opts)) {
        return refuse("halves of a wave that could no longer meet");
    }
    Ok(())
}

fn whole(f: &Func, opts: &ShaderOptions, quads: bool, covered: &mut Covered) -> Option<Func> {
    let seen = Seen::of(f, opts);
    for family in FAMILIES.iter().copied().flatten().copied() {
        let Some(site) = family.fits(&seen) else { continue };
        let made = family.make(&seen, &site).and_then(|made| fair(&made, &seen, quads).map(|()| made));
        match made {
            Ok(made) => {
                covered.family = Some(family.name());
                return Some(pass::clean(made));
            }
            Err(why) => covered.refuse(family.name(), why),
        }
    }
    None
}
