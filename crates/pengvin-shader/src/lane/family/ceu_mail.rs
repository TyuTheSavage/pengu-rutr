use std::cell::RefCell;
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::ceu_lanes::Lanes;
use super::corpo_slots::shared;
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_TOUCHES: usize = 256;
const WARP: usize = 32;
const DEEP: u32 = 48;
const JOINED: u32 = 1;

pub(super) struct Mail;
pub(super) struct Quiet;

type When = (u32, usize);

struct Touch {
    v: V,
    op: Op,
    home: At,
    when: When,
    at: Vec<Option<u32>>,
    by: HashMap<u32, Vec<usize>>,
    loose: Vec<(V, bool)>,
}

struct Post<'l, 's, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
    lanes: RefCell<&'l mut Lanes<'s, 'a>>,
    levels: RefCell<HashMap<(V, usize), bool>>,
    list: Vec<Touch>,
    waits: Vec<(V, When)>,
}

impl<'l, 's, 'a> Post<'l, 's, 'a> {
    fn of(seen: &'s Seen<'a>, ways: &'s Ways<'s>, lanes: &'l mut Lanes<'s, 'a>) -> Option<Self> {
        let f = seen.f;
        let when = |v: V| {
            let (b, k) = ways.spot(v);
            (seen.graph.number[b as usize], k)
        };
        let (mut list, mut waits): (Vec<Touch>, Vec<(V, When)>) = (Vec::new(), Vec::new());
        for (home, v) in seen.body() {
            if matches!(f.op(v), Op::Barrier | Op::Abreast) {
                waits.push((v, when(v)));
            }
            if !shared(f.op(v)) {
                continue;
            }
            if list.len() == MOST_TOUCHES || seen.loops().iter().any(|l| l.has(home)) {
                return None;
            }
            let on = lanes.at(v);
            let row = lanes.row(f.args(v)[0]);
            let at: Vec<Option<u32>> = row.iter().zip(&on).map(|(told, &on)| told.filter(|_| on)).collect();
            if at.iter().zip(&on).any(|(told, &on)| on && told.is_none()) {
                return None;
            }
            let mut by: HashMap<u32, Vec<usize>> = HashMap::default();
            for (lane, at) in at.iter().enumerate() {
                if let Some(at) = at {
                    by.entry(*at).or_default().push(lane);
                }
            }
            let mut loose: Vec<(V, bool)> = ways.at(v).into_iter().filter(|(c, _)| lanes.row(*c).iter().any(Option::is_none)).collect();
            loose.sort_unstable();
            list.push(Touch { v, op: f.op(v), home, when: when(v), at, by, loose });
        }
        Some(Self { seen, ways, lanes: RefCell::new(lanes), levels: RefCell::default(), list, waits })
    }

    fn level(&self, v: V, by: usize, depth: u32) -> bool {
        if by == 0 || self.seen.even(v, Among::Group) {
            return true;
        }
        if let Some(&known) = self.levels.borrow().get(&(v, by)) {
            return known;
        }
        let row = self.lanes.borrow_mut().row(v);
        let inst = &self.seen.f.insts[v.0 as usize];
        let still = inst.home == NOWHERE || inst.op.fixed_read() || matches!(inst.op, Op::Memory { coherent: false, .. } | Op::Typed { stored: false, .. });
        let same = if row.iter().all(Option::is_some) {
            row.iter().enumerate().all(|(lane, told)| row.get(lane ^ by).is_none_or(|other| other == told))
        } else {
            depth != 0 && still && !inst.args.is_empty() && inst.args.iter().chain(&inst.guard).all(|&a| self.level(a, by, depth - 1))
        };
        self.levels.borrow_mut().insert((v, by), same);
        same
    }

    fn sure(&self, from: &Touch, to: &Touch, by: usize) -> bool {
        from.loose.iter().all(|cond| to.loose.contains(cond) && self.level(cond.0, by, DEEP))
    }

    fn parted(&self, from: &Touch, to: &Touch) -> bool {
        let g = &self.seen.graph;
        if from.when >= to.when {
            return false;
        }
        let waited = self.waits.iter().any(|&(wait, when)| {
            let home = self.seen.f.insts[wait.0 as usize].home;
            from.when < when && when < to.when && self.ways.follows(from.home, home) && g.dominates(home, to.home)
        });
        if waited || self.seen.threads() > self.seen.lanes() {
            return waited;
        }
        let mut b = to.home;
        while !self.ways.follows(from.home, b) {
            let top = g.idom[b as usize];
            if top == b || g.number[top as usize] < g.number[from.home as usize] {
                return false;
            }
            b = top;
        }
        true
    }

    fn after(&self, from: &Touch, to: &Touch, by: usize) -> bool {
        self.sure(from, to, by) && if by == 0 { from.when < to.when } else { self.parted(from, to) }
    }

    fn writer(&self, load: usize, lane: usize) -> Option<(usize, usize)> {
        let to = &self.list[load];
        let at = to.at[lane]?;
        let (k, from) = self.list[..load].iter().enumerate().rev().find(|(_, touch)| touch.op != Op::LoadShared && touch.by.contains_key(&at))?;
        let &[by] = &from.by[&at][..] else { return None };
        (from.op == Op::StoreShared && self.after(from, to, by ^ lane)).then_some((k, by ^ lane))
    }

    fn letter(&self, load: usize) -> Option<(usize, usize)> {
        let to = &self.list[load];
        let mut held = None;
        for lane in (0..to.at.len()).filter(|&lane| to.at[lane].is_some()) {
            let letter = self.writer(load, lane)?;
            if letter.1 >= WARP || held.is_some_and(|held| held != letter) {
                return None;
            }
            held = Some(letter);
        }
        held
    }

    fn heard(&self, k: usize) -> bool {
        let from = &self.list[k];
        self.list.iter().enumerate().skip(k + 1).any(|(far, to)| {
            let reads = to.op == Op::LoadShared || matches!(to.op, Op::SharedAtomic(_));
            reads
                && to.at.iter().enumerate().any(|(lane, at)| {
                    let Some(at) = at else { return false };
                    let Some(own) = from.by.get(at) else { return false };
                    !self.list[k + 1..far].iter().any(|next| {
                        let over = next.op == Op::StoreShared && next.by.get(at).is_some_and(|by| by.iter().any(|&by| self.after(next, to, by ^ lane)));
                        over && own.iter().all(|&one| next.by[at].iter().all(|&by| if by == one { from.when < next.when } else { self.parted(from, next) }))
                    })
                })
        })
    }
}

fn apart(a: &Touch, b: &Touch) -> bool {
    (a.op != Op::LoadShared || b.op != Op::LoadShared)
        && a.by.iter().any(|(at, lanes)| b.by.get(at).is_some_and(|others| lanes.iter().any(|lane| others.iter().any(|other| other != lane))))
}

impl Idiom for Mail {
    fn name(&self) -> &'static str {
        "group memory that only reaches a lane beside"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute || !seen.body().any(|(_, v)| f.op(v) == Op::LoadShared) {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let Some(mut lanes) = Lanes::of(seen, &ways) else { return Vec::new() };
        let Some(post) = Post::of(seen, &ways, &mut lanes) else { return Vec::new() };
        let mut out = Vec::new();
        for (k, to) in post.list.iter().enumerate().filter(|(_, touch)| touch.op == Op::LoadShared) {
            let Some((from, by)) = post.letter(k) else { continue };
            let from = &post.list[from];
            let (at, how) = if seen.graph.dominates(from.home, to.home) {
                (from.home, 0)
            } else {
                let End::Jump(join) = f.blocks[from.home as usize].end else { continue };
                if !seen.graph.dominates(join, to.home) {
                    continue;
                }
                (join, JOINED)
            };
            let here = post.lanes.borrow_mut().here(at);
            let all = to.at.iter().enumerate().filter(|(_, at)| at.is_some()).all(|(lane, _)| here[lane] && here[lane ^ by]);
            if all {
                out.push(Site { entry: at, values: vec![to.v, from.v], words: vec![by as u32, how], ..Site::default() });
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let (&[to, from], &[by, how]) = (&site.values[..], &site.words[..]) else { return refuse("a letter with no address") };
        let value = f.args(from)[1];
        let mut value = f.cast(value, Ty::U32);
        let mut spot = 0;
        if how == JOINED {
            let home = f.insts[from.0 as usize].home;
            let hole = f.undef(Ty::U32);
            let phi = f.phi(site.entry, Ty::U32);
            let args = f.blocks[site.entry as usize].preds.iter().map(|&p| if p == home { value } else { hole }).collect();
            f.insts[phi.0 as usize].args = args;
            value = phi;
        } else {
            let Some(place) = f.blocks[site.entry as usize].body.iter().position(|&v| v == from) else {
                return refuse("a letter nobody sent");
            };
            spot = place + 1;
        }
        if by != 0 {
            let got = f.raw(Op::LaneXor(by as u8), Ty::U32, Args::from_slice(&[value]), site.entry);
            f.blocks[site.entry as usize].body.insert(spot, got);
            value = got;
        }
        swap_values(f, &HashMap::from_iter([(to, value)]));
        Ok(())
    }
}

fn open_write(op: Op) -> bool {
    matches!(op, Op::StoreMemory { .. } | Op::StoreTyped { .. } | Op::BufferAtomic(_) | Op::ImageWrite { .. } | Op::ImageAtomic { .. })
}

fn open_read(op: Op) -> bool {
    matches!(
        op,
        Op::Memory { fixed: false, .. } | Op::Typed { stored: true, .. } | Op::ImageRead { .. } | Op::BufferAtomic(_) | Op::ImageAtomic { .. }
    )
}

impl Idiom for Quiet {
    fn name(&self) -> &'static str {
        "group memory and waits nobody needs"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute || !seen.body().any(|(_, v)| f.op(v) == Op::StoreShared) {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let Some(mut lanes) = Lanes::of(seen, &ways) else { return Vec::new() };
        let Some(mut post) = Post::of(seen, &ways, &mut lanes) else { return Vec::new() };
        let mut values: Vec<V> = Vec::new();
        loop {
            let gone: HashSet<V> =
                (0..post.list.len()).filter(|&k| post.list[k].op == Op::StoreShared && !post.heard(k)).map(|k| post.list[k].v).collect();
            if gone.is_empty() {
                break;
            }
            post.list.retain(|touch| !gone.contains(&touch.v));
            values.extend(gone);
        }
        values.sort_unstable();
        let when = |v: V| {
            let (b, k) = ways.spot(v);
            (seen.graph.number[b as usize], k)
        };
        let reads: Vec<When> = seen.body().filter(|&(_, v)| open_read(f.op(v))).map(|(_, v)| when(v)).collect();
        let writes: Vec<When> = seen.body().filter(|&(_, v)| open_write(f.op(v))).map(|(_, v)| when(v)).collect();
        let crossed = |a: &[When], b: &[When], when: When| a.iter().any(|&a| a < when) && b.iter().any(|&b| when < b);
        let mut pairs: Vec<(When, When)> = Vec::new();
        for (k, a) in post.list.iter().enumerate() {
            pairs.extend(post.list[k + 1..].iter().filter(|b| apart(a, b)).map(|b| (a.when, b.when)));
        }
        let mut kept: Vec<When> = post.waits.iter().map(|wait| wait.1).collect();
        for &(wait, when) in &post.waits {
            if seen.loops().iter().any(|l| l.has(f.insts[wait.0 as usize].home)) || crossed(&reads, &writes, when) || crossed(&writes, &reads, when) {
                continue;
            }
            let spare = |&(a, b): &(When, When)| {
                !(a < when && when < b) || kept.iter().any(|&other| other != when && a < other && other < b)
            };
            if pairs.iter().all(spare) {
                kept.retain(|&other| other != when);
                values.push(wait);
            }
        }
        if values.is_empty() { Vec::new() } else { vec![Site { values, ..Site::default() }] }
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        for &v in &site.values {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|&held| held != v);
        }
        Ok(())
    }
}
