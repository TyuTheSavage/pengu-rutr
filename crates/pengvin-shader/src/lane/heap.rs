use crate::lane::maps::{HashMap, HashSet};

use super::flow::{Swap, swap_values};
use super::graph::Graph;
use super::ir::*;
use super::pass::{comes_from_a_table, interned, needed, sibling, told};
use super::{Literals, Refused};
use crate::spirv::indexed_abi::{HEADER_MARK, HEADER_STAMP, HEAP_SAMPLER_BASE, HEAP_SAMPLERS};

const IMAGE_SLOT: u32 = 5;
const SAMPLER_SLOT: u32 = 4;
const WORDS: i32 = 8;
const HALF: i32 = 4;
const KIND_WORD: i32 = 3;

type Slot = (Args, i32);

fn place(f: &Func, word: V) -> Option<Slot> {
    let Op::Part(k) = f.op(word) else { return None };
    let load = f.args(word)[0];
    let Op::Title { offset, .. } = f.op(load) else { return None };
    Some((Args::from_slice(f.args(load)), offset + 4 * i32::from(k)))
}

fn slot_of(f: &Func, word: V) -> Option<(Slot, i32)> {
    let (table, byte) = place(f, word)?;
    let k = byte.rem_euclid(4 * WORDS) / 4;
    Some(((table, byte - 4 * k), k))
}

fn in_heap(f: &Func, word: V, slot: u32, seen: &mut HashSet<V>) -> bool {
    if !seen.insert(word) {
        return true;
    }
    match f.op(word) {
        Op::Undef => true,
        Op::Select => f.args(word)[1..].iter().all(|&a| in_heap(f, a, slot, seen)),
        Op::Phi => f.args(word).iter().all(|&a| in_heap(f, a, slot, seen)),
        _ => place(f, word).is_some_and(|(table, byte)| f.is(table[1], 0) && byte % (1 << slot) == 0),
    }
}

fn leaves(f: &Func, word: V, seen: &mut HashSet<V>, out: &mut Vec<V>) -> bool {
    if !seen.insert(word) {
        return false;
    }
    match f.op(word) {
        Op::Select => {
            let of = f.args(word);
            leaves(f, of[1], seen, out) | leaves(f, of[2], seen, out)
        }
        Op::Phi => {
            f.args(word).iter().for_each(|&a| {
                leaves(f, a, seen, out);
            });
            true
        }
        _ => {
            out.push(word);
            false
        }
    }
}

fn picked_by_index(f: &Func, word: V, tables: &HashSet<V>) -> bool {
    let mut words = Vec::new();
    leaves(f, word, &mut HashSet::default(), &mut words);
    words.into_iter().filter(|&w| !f.undefined(w)).all(|w| {
        place(f, w).is_some_and(|(table, _)| table.len() == 3 && !tables.contains(&table[0]))
    })
}

fn measured(f: &Func, v: V) -> Option<i32> {
    let known = |k: usize| f.args(v).get(k).and_then(|&a| f.constant(a));
    match f.op(v) {
        Op::UBits if matches!(known(1), Some(12 | 16)) && known(2) == Some(4) => Some(3),
        Op::Shr if known(1) == Some(30) => Some(1),
        _ => None,
    }
}

fn title_words(f: &Func, every: &[V]) -> HashSet<V> {
    let mut held: HashSet<Slot> = HashSet::default();
    let mut raw: HashSet<Slot> = HashSet::default();
    let mut asked: HashSet<V> = HashSet::default();
    for &v in every {
        let of = f.args(v);
        match f.op(v) {
            Op::Image | Op::Twin => {
                let mut words = Vec::new();
                let mut seen = HashSet::default();
                let turns = of.iter().fold(false, |any, &w| leaves(f, w, &mut seen, &mut words) | any);
                let whole = in_heap(f, of[0], IMAGE_SLOT, &mut HashSet::default())
                    || !turns && slot_of(f, of[0]).is_some_and(|(_, k)| k == 0);
                let slots = words.into_iter().filter_map(|w| slot_of(f, w)).map(|(slot, _)| slot);
                if whole { held.extend(slots) } else { raw.extend(slots) }
            }
            Op::Kind | Op::Sampler { .. } => {}
            _ => {
                asked.extend(of);
                if let Some(k) = measured(f, v) {
                    let mut words = Vec::new();
                    leaves(f, of[0], &mut HashSet::default(), &mut words);
                    held.extend(words.into_iter().filter_map(|w| slot_of(f, w)).filter(|(_, at)| *at == k).map(|(slot, _)| slot));
                }
            }
        }
    }
    asked.retain(|&v| slot_of(f, v).is_some_and(|(slot, k)| k != 0 && held.contains(&slot) && !raw.contains(&slot)));
    asked
}

pub(super) fn homes(f: &Func, image: V) -> [bool; 2] {
    let (mut seen, mut stack, mut found) = (HashSet::default(), vec![image], [false; 2]);
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        match f.op(v) {
            Op::Own => found[0] = true,
            Op::Undef | Op::Const(0) => {}
            Op::Select => stack.extend(&f.args(v)[1..]),
            Op::Phi => stack.extend(f.args(v)),
            _ => found[1] = true,
        }
    }
    found
}

fn index(f: &mut Func, (table, byte): &Slot, slot: u32) -> V {
    let n = f.word(slot);
    let low = (1 << slot) - 1;
    let at = match table.get(2).copied() {
        None => f.u(Op::Shr, &[table[0], n]),
        Some(more) if f.zeros(more, 8) & low == low => {
            let at = f.u(Op::Shr, &[table[0], n]);
            let more = f.u(Op::Shr, &[more, n]);
            f.u(Op::IAdd, &[at, more])
        }
        Some(more) => {
            let at = f.u(Op::IAdd, &[table[0], more]);
            f.u(Op::Shr, &[at, n])
        }
    };
    let first = f.word((byte >> slot) as u32);
    f.u(Op::IAdd, &[at, first])
}

fn marked(f: &mut Func, mark: V, number: V) -> V {
    let none = f.word(0);
    let image = f.b(Op::SCmp(Cmp::Lt), &[mark, none]);
    f.select(image, number, none)
}

fn numbered(f: &mut Func, word: V, slot: u32, sure: bool, memo: &mut HashMap<V, V>) -> V {
    if let Some(&to) = memo.get(&word) {
        return to;
    }
    let to = match f.op(word) {
        Op::Select => {
            let of = Args::from_slice(f.args(word));
            let yes = numbered(f, of[1], slot, sure, memo);
            let no = numbered(f, of[2], slot, sure, memo);
            f.select(of[0], yes, no)
        }
        Op::Phi => {
            let Inst { home, uniform, args, .. } = f.insts[word.0 as usize].clone();
            let to = f.phi(home, Ty::U32);
            f.insts[to.0 as usize].uniform = uniform;
            memo.insert(word, to);
            let mut from = Args::new();
            for a in args {
                from.push(numbered(f, a, slot, sure, memo));
            }
            f.insts[to.0 as usize].args = from;
            return to;
        }
        _ => match place(f, word) {
            Some(at) => {
                let number = index(f, &at, slot);
                let mark = if sure { None } else { sibling(f, word, 4 * HEADER_MARK as i32, 1, &mut HashMap::default()) };
                match mark {
                    Some(mark) => {
                        let mark = f.part(mark, 0);
                        marked(f, mark, number)
                    }
                    None => number,
                }
            }
            None => f.undef(Ty::U32),
        },
    };
    memo.insert(word, to);
    to
}

fn bare(f: &mut Func, swap: &mut Swap<'_>, word: V) -> V {
    match f.op(word) {
        Op::Part(k) => {
            let load = f.args(word)[0];
            let load = swap.map(f, load);
            f.part(load, k)
        }
        Op::Select => {
            let of = Args::from_slice(f.args(word));
            let on = swap.map(f, of[0]);
            let (yes, no) = (bare(f, swap, of[1]), bare(f, swap, of[2]));
            f.select(on, yes, no)
        }
        _ => swap.map(f, word),
    }
}

fn stamped(f: &mut Func, words: &[V], sure: bool) -> V {
    let mut number = f.word(0);
    for (word, from, bits, to) in HEADER_STAMP {
        let (from, bits, to) = (f.word(from), f.word(bits), f.word(to));
        let part = f.u(Op::UBits, &[words[word], from, bits]);
        let part = f.u(Op::Shl, &[part, to]);
        number = f.u(Op::Or, &[number, part]);
    }
    if !sure {
        number = marked(f, words[HEADER_MARK], number);
    }
    f.u(Op::Own, &[number])
}

fn own_number(f: &mut Func, swap: &mut Swap<'_>, word: V, sure: bool) -> Option<V> {
    let mut words = Args::new();
    for first in [0, HALF] {
        let row = sibling(f, word, 4 * first, HALF as u8, &mut HashMap::default())?;
        let row = swap.map(f, row);
        words.extend((0..HALF as u8).map(|k| f.part(row, k)));
    }
    Some(stamped(f, &words, sure))
}

fn title_word(f: &mut Func, row: V, k: i32) -> V {
    let field = |f: &mut Func, part: u8, from: u32, bits: u32, to: u32| {
        let word = f.part(row, part);
        let (from, bits, to) = (f.word(from), f.word(bits), f.word(to));
        let v = f.u(Op::UBits, &[word, from, bits]);
        f.u(Op::Shl, &[v, to])
    };
    let (a, b) = match k {
        1 => (field(f, 0, 0, 2, 30), field(f, 0, 17, 1, 0)),
        2 => (field(f, 0, 2, 12, 0), field(f, 1, 0, 14, 14)),
        3 => return field(f, 3, 0, 8, 12),
        4 => return field(f, 1, 17, 15, 0),
        _ => return f.word(0),
    };
    f.u(Op::Or, &[a, b])
}

pub(super) fn settle(f: &mut Func, literals: &mut Literals, short: bool, sure: bool) -> Result<usize, Refused> {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let every: Vec<V> = (0..live.len() as u32).map(V).filter(|v| live[v.0 as usize]).collect();
    let words = title_words(f, &every);
    let tables: HashSet<V> = every
        .iter()
        .filter(|&&v| matches!(f.op(v), Op::Title { .. }) && f.args(v).len() == 2)
        .map(|&v| f.args(v)[0])
        .collect();
    let none = HashMap::default();
    let mut swap = Swap::new(&none);
    let mut swaps: HashMap<V, V> = HashMap::default();
    let mut memos = [HashMap::default(), HashMap::default()];
    let mut cells = HashMap::default();
    for v in every {
        let of = Args::from_slice(f.args(v));
        let to = match f.op(v) {
            Op::Part(_) if words.contains(&v) => {
                let Some((_, k)) = slot_of(f, v) else { continue };
                let Some(row) = sibling(f, v, 4 * (HALF - k), 4, &mut HashMap::default()) else { continue };
                let row = swap.map(f, row);
                title_word(f, row, k)
            }
            Op::Image if in_heap(f, of[0], IMAGE_SLOT, &mut HashSet::default()) => {
                let near = f.uniform(v) || picked_by_index(f, of[0], &tables);
                let own = if near { None } else { own_number(f, &mut swap, of[0], sure) };
                match own {
                    Some(number) => number,
                    None => {
                        let at = numbered(f, of[0], IMAGE_SLOT, sure, &mut memos[0]);
                        swap.map(f, at)
                    }
                }
            }
            Op::Twin if in_heap(f, of[0], IMAGE_SLOT, &mut HashSet::default()) => {
                let Some(number) = own_number(f, &mut swap, of[0], sure) else {
                    return Err(Refused(format!("an image for atomics built by the program: {}", told(f, of[0], 4))));
                };
                number
            }
            Op::Image | Op::Twin => {
                let words: Args = of.iter().map(|&w| bare(f, &mut swap, w)).collect();
                stamped(f, &words, sure)
            }
            Op::Kind => {
                let whole = in_heap(f, of[0], IMAGE_SLOT, &mut HashSet::default());
                let row = if whole { sibling(f, of[0], 4 * KIND_WORD, 1, &mut HashMap::default()) } else { None };
                let word = match row {
                    Some(row) => {
                        let row = swap.map(f, row);
                        f.part(row, 0)
                    }
                    None => bare(f, &mut swap, of[KIND_WORD as usize]),
                };
                let (from, bits) = (f.word(12), f.word(4));
                f.u(Op::UBits, &[word, from, bits])
            }
            Op::Sampler { shadow } => {
                let fixed: Vec<u32> = of[..4].iter().filter_map(|&w| f.constant(w)).collect();
                if let [a, b, c, d] = fixed[..] {
                    interned(f, literals, ([a, b, c, d], shadow))?
                } else {
                    let image = swap.map(f, of[4]);
                    let mut at = None;
                    if !short && f.uniform(image) && in_heap(f, of[0], SAMPLER_SLOT, &mut HashSet::default()) {
                        let found = numbered(f, of[0], SAMPLER_SLOT, true, &mut memos[1]);
                        at = Some(swap.map(f, found)).filter(|&at| f.uniform(at));
                    }
                    match at {
                        Some(at) => at,
                        None if comes_from_a_table(f, of[1], &mut HashSet::default()) => {
                            let slot = swap.map(f, of[1]);
                            let (last, first) = (f.word(HEAP_SAMPLERS - 1), f.word(HEAP_SAMPLER_BASE));
                            let slot = f.u(Op::And, &[slot, last]);
                            f.u(Op::IAdd, &[slot, first])
                        }
                        None => return Err(Refused(format!("a sampler built by the program: {}", told(f, of[1], 4)))),
                    }
                }
            }
            Op::Cell(at) => {
                let Some(row) = sibling(f, of[0], 16, 4, &mut cells) else {
                    return Err(Refused(format!("a typed buffer built by the program: {}", told(f, of[0], 4))));
                };
                let row = swap.map(f, row);
                f.part(row, at)
            }
            _ => continue,
        };
        swap.keep(v, to);
        swaps.insert(v, to);
    }
    swap_values(f, &swaps);
    Ok(swaps.len())
}
