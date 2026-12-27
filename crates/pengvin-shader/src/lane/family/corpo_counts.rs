use crate::lane::maps::{HashMap, HashSet};

use super::super::collectives::prefix;
use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::straight;
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const FEWEST: usize = 3;
const BYTE: u32 = 8;

pub(super) struct Counts;

type Key = (V, bool);

fn key(f: &Func, on: V) -> Option<Key> {
    let on = straight(f, on);
    f.constant(on.0).is_none().then_some(on)
}

pub(super) fn counted(f: &Func, v: V) -> Option<Key> {
    let of = f.args(v);
    match f.op(v) {
        Op::Prefix => key(f, of[0]),
        Op::Reduce(Reduce::Add) if f.op(of[0]) == Op::Select => {
            let &[on, a, b] = f.args(of[0]) else { return None };
            let (on, sign) = key(f, on)?;
            if f.is(a, 1) && f.is(b, 0) {
                Some((on, sign))
            } else if f.is(a, 0) && f.is(b, 1) {
                Some((on, !sign))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn swapped(f: &Func, v: V) -> Option<Key> {
    let of = f.args(v);
    match f.op(v) {
        Op::AnyLane | Op::MaskWord(_) => key(f, of[0]),
        Op::First => key(f, f.insts[v.0 as usize].guard?),
        Op::Reduce(Reduce::UMin) if f.op(of[0]) == Op::Select => key(f, f.args(of[0])[0]),
        _ => None,
    }
}

struct Class {
    on: Key,
    asks: Vec<V>,
}

impl Idiom for Counts {
    fn name(&self) -> &'static str {
        "classes counted together"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if !f.paired || seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let mut classes: Vec<Class> = Vec::new();
        let mut places: HashMap<Key, usize> = HashMap::default();
        let mut shared: HashSet<V> = HashSet::default();
        for (b, v) in seen.body() {
            shared.extend(swapped(f, v).map(|on| on.0));
            let Some(on) = counted(f, v) else { continue };
            if seen.partial(b) {
                shared.insert(on.0);
                continue;
            }
            let place = *places.entry(on).or_insert_with(|| {
                classes.push(Class { on, asks: Vec::new() });
                classes.len() - 1
            });
            classes[place].asks.push(v);
        }
        classes.retain(|class| !shared.contains(&class.on.0) && class.asks.iter().any(|&v| f.op(v) != Op::Prefix));
        if classes.len() < FEWEST {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let mut groups: Vec<Vec<Class>> = Vec::new();
        for class in classes {
            let fits = |group: &Vec<Class>| {
                let lead = ways.spot(group[0].asks[0]);
                ways.ready(class.on.0, lead)
                    && class.asks.iter().all(|&v| {
                        let (home, spot) = ways.spot(v);
                        if home == lead.0 { spot >= lead.1 } else { ways.beside(lead.0, home) }
                    })
            };
            match groups.iter().position(fits) {
                Some(k) => groups[k].push(class),
                None => groups.push(vec![class]),
            }
        }
        groups
            .into_iter()
            .filter(|group| group.len() >= FEWEST)
            .map(|group| Site {
                words: group.iter().map(|class| class.asks.len() as u32).collect(),
                values: group.into_iter().flat_map(|class| class.asks).collect(),
                ..Site::default()
            })
            .collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let mut classes: Vec<(Key, &[V])> = Vec::with_capacity(site.words.len());
        let mut rest = &site.values[..];
        for &count in &site.words {
            let (asks, more) = rest.split_at(count as usize);
            rest = more;
            let on = counted(f, asks[0]).filter(|&on| asks.iter().all(|&v| counted(f, v) == Some(on)));
            let Some(on) = on else { return refuse("a class counted two ways") };
            classes.push((on, asks));
        }
        let lead = site.values[0];
        let home = f.insts[lead.0 as usize].home;
        let Some(mut spot) = f.blocks[home as usize].body.iter().position(|&v| v == lead) else {
            return refuse("a class no longer counted");
        };
        let zero = f.word(0);
        let byte = f.word(BYTE);
        let mut swaps = HashMap::default();
        for some in classes.chunks(4) {
            let mut lane = zero;
            let mut masks = Vec::with_capacity(some.len());
            for (k, &((on, sign), _)) in (0..).zip(some) {
                let on = if sign { on } else { f.not(on) };
                let bit = f.word(1 << (BYTE * k));
                let own = f.select(on, bit, zero);
                lane = f.u(Op::Or, &[lane, own]);
                masks.push(on);
            }
            let total = f.raw(Op::Reduce(Reduce::Add), Ty::U32, Args::from_slice(&[lane]), home);
            f.blocks[home as usize].body.insert(spot, total);
            spot += 1;
            for ((k, &(_, asks)), &on) in (0..).zip(some).zip(&masks) {
                let from = f.word(BYTE * k);
                let count = f.u(Op::UBits, &[total, from, byte]);
                for &v in asks {
                    if f.op(v) != Op::Prefix {
                        swaps.insert(v, count);
                        continue;
                    }
                    let at = f.insts[v.0 as usize].home;
                    let word = f.raw(Op::HalfMask, Ty::U32, Args::from_slice(&[on]), at);
                    let body = &mut f.blocks[at as usize].body;
                    let place = body.iter().position(|&x| x == v).unwrap_or(body.len());
                    body.insert(place, word);
                    spot += usize::from(at == home && place < spot);
                    let below = prefix(f, word);
                    let mine = f.u(Op::BitCount, &[word]);
                    let other = f.u(Op::ISub, &[count, mine]);
                    let upper = f.b(Op::Input(Input::Upper), &[]);
                    let before = f.select(upper, other, zero);
                    swaps.insert(v, f.u(Op::IAdd, &[below, before]));
                }
            }
        }
        for v in &site.values {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|x| x != v);
        }
        swap_values(f, &swaps);
        Ok(())
    }
}
