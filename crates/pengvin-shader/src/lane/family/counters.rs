use crate::lane::maps::{HashMap, HashSet};

use super::super::collectives::prefix;
use super::super::flow::swap_uses;
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const READ: u32 = 1;
const EVEN: u32 = 2;

pub(super) struct Counters;

fn merged(op: Atomic) -> Option<(Reduce, u32)> {
    Some(match op {
        Atomic::Add | Atomic::Sub => (Reduce::Add, 0),
        Atomic::UMin => (Reduce::UMin, u32::MAX),
        Atomic::UMax => (Reduce::UMax, 0),
        Atomic::SMin => (Reduce::SMin, i32::MAX as u32),
        Atomic::SMax => (Reduce::SMax, i32::MIN as u32),
        Atomic::And => (Reduce::And, u32::MAX),
        Atomic::Or => (Reduce::Or, 0),
        Atomic::Xor => (Reduce::Xor, 0),
        _ => return None,
    })
}

fn sums(op: Atomic) -> bool {
    matches!(op, Atomic::Add | Atomic::Sub)
}

fn one_lane(f: &Func, c: V) -> bool {
    let place = |v: V| {
        let v = if f.op(v) == Op::And { f.args(v)[0] } else { v };
        matches!(f.op(v), Op::Input(Input::LaneInWave | Input::Index | Input::LocalId(_)) | Op::Prefix)
    };
    match f.op(c) {
        Op::UCmp(Cmp::Eq) => f.args(c).iter().any(|&a| place(a)),
        Op::LaneBit => true,
        _ => false,
    }
}

impl Idiom for Counters {
    fn name(&self) -> &'static str {
        "a counter every lane adds to"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if f.paired || seen.opts.stage != ShaderStage::Compute || seen.threads() == 1 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for tally in seen.tallies() {
            if !tally.one_place || !matches!(f.op(tally.by), Op::BufferAtomic(_)) || merged(tally.op).is_none() {
                continue;
            }
            let even = seen.even(tally.value, Among::Wave);
            if tally.read && !(even && sums(tally.op)) {
                continue;
            }
            let words = vec![u32::from(tally.read) * READ | u32::from(even) * EVEN];
            out.push(Site { values: vec![tally.by], words, ..Site::default() });
        }
        if !out.is_empty() {
            let ways = Ways::of(seen);
            out.retain(|site| !ways.at(site.values[0]).iter().any(|(&c, &on)| on && one_lane(f, c)));
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let v = site.values[0];
        let Inst { op, args, guard, home, .. } = f.insts[v.0 as usize].clone();
        let Op::BufferAtomic(kind) = op else { return refuse("a counter that is no atomic") };
        let Some((how, idle)) = merged(kind) else { return refuse("a counter no warp can add up") };
        let Some(spot) = f.blocks[home as usize].body.iter().position(|&x| x == v) else {
            return refuse("a counter nobody adds to");
        };
        let on = guard.unwrap_or_else(|| f.yes(true));
        let (value, even) = (args[2], site.words[0] & EVEN != 0);
        let word = f.raw(Op::HalfMask, Ty::U32, Args::from_slice(&[on]), home);
        let mut before = vec![word];
        let total = if even && sums(kind) {
            let count = f.u(Op::BitCount, &[word]);
            f.u(Op::IMul, &[count, value])
        } else if even && kind != Atomic::Xor {
            value
        } else {
            let idle = f.word(idle);
            let own = f.select(on, value, idle);
            let all = f.raw(Op::Reduce(how), Ty::U32, Args::from_slice(&[own]), home);
            before.push(all);
            all
        };
        let (lane, last) = (f.u(Op::Input(Input::LaneInWave), &[]), f.word(31));
        let lane = f.u(Op::And, &[lane, last]);
        let first = f.u(Op::LowBit, &[word]);
        let lead = f.b(Op::UCmp(Cmp::Eq), &[first, lane]);
        let lead = f.and(on, lead);
        f.insts[v.0 as usize].args[2] = total;
        f.insts[v.0 as usize].guard = Some(lead);
        let after = spot + before.len() + 1;
        f.blocks[home as usize].body.splice(spot..spot, before);
        if site.words[0] & READ != 0 {
            let base = f.raw(Op::First, Ty::U32, Args::from_slice(&[v]), home);
            f.insts[base.0 as usize].guard = guard;
            f.blocks[home as usize].body.insert(after, base);
            let rank = prefix(f, word);
            let ahead = f.u(Op::IMul, &[rank, value]);
            let own = f.u(if kind == Atomic::Sub { Op::ISub } else { Op::IAdd }, &[base, ahead]);
            swap_uses(f, &HashMap::from_iter([(v, own)]), |_| true, &HashSet::default());
            f.insts[base.0 as usize].args = Args::from_slice(&[v]);
        }
        Ok(())
    }
}
