use crate::spirv::{TITLE_HIGH_WORD, format_bytes, format_channels, gfx11_buffer_format};

use super::images::{restore_scc, save_scc};
use super::live::{Free, Set};
use super::origin::{FROM_ELSEWHERE, FROM_MEMORY, Origins};
use super::scalars::{AND, BFE, Bits, OR, PACK_LL, SELECT, evaluate, is_move, is_select, lane_masks};
use super::*;

const ADDRESS_BIT: u32 = 14;
const LEVEL: u32 = 1 << 24;
const FORMAT: u32 = 0x7f << 12;
const SWIZZLE: u32 = 3 << 30;
const STRIDE: u32 = 16 | 14 << 16;
const SAME_FORMATS: u32 = 30;
const IN_ORDER: u32 = 0xfac;
const LOAD_HIGH_HALF: u16 = 0x26;
const CHOOSE: u16 = 1;
const READ_FIRST_LANE: u16 = 2;

#[derive(Clone, PartialEq)]
struct State {
    marked: Set,
    moved: Set,
    loaded: Set,
    plain_base: Set,
    plain_kind: Set,
    card: Set,
    title: Set,
    /// Upper halves of code addresses that may have lost their sign, as a buffer's word needs them.
    bare: Set,
    card_vectors: Set,
    title_vectors: Set,
    held_code: Set,
    bits: Vec<Option<Bits>>,
    low: Vec<Option<u8>>,
    reach: [u16; 128],
    lanes: Option<BTreeMap<(u16, u32), ([bool; 8], Bits)>>,
    origins: Option<Origins>,
}

impl State {
    fn unseen() -> Self {
        Self {
            marked: Set::ALL,
            moved: Set::ALL,
            loaded: Set::ALL,
            plain_base: Set::ALL,
            plain_kind: Set::ALL,
            card: Set::default(),
            title: Set::default(),
            bare: Set::default(),
            card_vectors: Set::default(),
            title_vectors: Set::default(),
            held_code: Set::default(),
            bits: vec![None; 256],
            low: vec![None; 512],
            reach: [u16::MAX; 128],
            lanes: None,
            origins: None,
        }
    }

    fn start(inputs: &[Input], wave64: bool) -> Self {
        let mut state = Self {
            marked: Set::default(),
            moved: Set::default(),
            loaded: Set::default(),
            plain_base: Set::ALL,
            plain_kind: Set::default(),
            card: Set::default(),
            title: Set::ALL,
            bare: Set::default(),
            card_vectors: Set::default(),
            title_vectors: Set::ALL,
            held_code: Set::default(),
            bits: vec![Some(Bits::UNKNOWN); 256],
            low: vec![Some(0); 512],
            reach: [0; 128],
            lanes: Some(BTreeMap::new()),
            origins: Some(Origins::start(wave64)),
        };
        for i in inputs.iter().filter(|i| matches!(i.source, Source::PushAddress | Source::AttributeRing)) {
            for r in i.to.sgprs() {
                state.card.put(r);
                state.title.cut(r);
            }
            if i.source == Source::AttributeRing {
                i.to.sgprs().skip(3).for_each(|r| state.plain_kind.put(r));
            }
        }
        state
    }

    fn join(&mut self, other: &Self) {
        self.marked.meet(&other.marked);
        self.moved.meet(&other.moved);
        self.loaded.meet(&other.loaded);
        self.plain_base.meet(&other.plain_base);
        self.plain_kind.meet(&other.plain_kind);
        self.card.join(&other.card);
        self.title.join(&other.title);
        self.bare.join(&other.bare);
        self.card_vectors.join(&other.card_vectors);
        self.title_vectors.join(&other.title_vectors);
        self.held_code.join(&other.held_code);
        self.lanes = match (self.lanes.take(), &other.lanes) {
            (Some(mut own), Some(theirs)) => {
                own.retain(|place, (flags, bits)| {
                    let Some((others, known)) = theirs.get(place) else { return false };
                    for (i, (flag, other)) in flags.iter_mut().zip(others).enumerate() {
                        *flag = if i < 5 { *flag && *other } else { *flag || *other };
                    }
                    *bits = bits.meet(*known);
                    true
                });
                Some(own)
            }
            (own, theirs) => own.or_else(|| theirs.clone()),
        };
        self.join_origins(other);
        for (a, b) in self.reach.iter_mut().zip(other.reach) {
            *a = (*a).min(b);
        }
        for (a, b) in self.bits.iter_mut().zip(&other.bits) {
            *a = match (*a, *b) {
                (Some(x), Some(y)) => Some(x.meet(y)),
                (x, y) => x.or(y),
            };
        }
        for r in self.moved.members() {
            if self.bits[usize::from(r)].is_some_and(|bits| bits.value().is_none()) {
                self.moved.cut(r);
            }
        }
        for (a, b) in self.low.iter_mut().zip(&other.low) {
            *a = match (*a, *b) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (x, y) => x.or(y),
            };
        }
    }

    fn join_origins(&mut self, other: &Self) {
        match (&mut self.origins, &other.origins) {
            (Some(own), Some(theirs)) => own.join(theirs),
            (own @ None, theirs) => own.clone_from(theirs),
            _ => {}
        }
    }

    fn bits_of(&self, a: &Arg, word: u16) -> Bits {
        match *a {
            Arg::Reg(r, n) if r < 128 && word < u16::from(n) => self.bits[usize::from(r + word)].unwrap_or(Bits::UNKNOWN),
            Arg::Value(x, _) => Bits::exact((x >> (32 * word)) as u32),
            _ => Bits::UNKNOWN,
        }
    }

    fn origin(&self, a: &Arg) -> (bool, bool) {
        let scalars = a.sgprs().map(|r| (self.card.has(r), self.title.has(r)));
        let vectors = a.vgprs().map(|r| (self.card_vectors.has(r), self.title_vectors.has(r)));
        scalars.chain(vectors).fold((false, false), |(card, title), one| (card || one.0, title || one.1))
    }

    fn origin_of(&self, x: &Inst) -> (bool, bool) {
        if matches!(x.format, Format::Smem | Format::Mubuf | Format::Mtbuf | Format::Mimg | Format::Global | Format::LdsDirect) {
            return (false, true);
        }
        let either = x.is(Format::Vop2, CHOOSE) || x.is(Format::Vop3, 0x100 + CHOOSE);
        let args = if either { &x.args[..2] } else { &x.args[..] };
        let from = args.iter().map(|a| self.origin(a)).collect::<SmallVec<[_; 8]>>();
        let card = from.iter().any(|one| one.0);
        let title = if either { from.iter().any(|one| !one.0) } else { !card };
        (card, title || from.iter().any(|one| one.0 && one.1))
    }

    fn low_of(&self, a: &Arg) -> u8 {
        match a.vgpr() {
            Some(r) => self.low[usize::from(r)].unwrap_or(0),
            None => self.bits_of(a, 0).zero.trailing_ones() as u8,
        }
    }
}

fn aligned(x: &Inst, state: &State) -> u8 {
    let low = |i: usize| x.args.get(i).map_or(0, |a| state.low_of(a));
    let shift = |i: usize| x.args.get(i).and_then(|a| state.bits_of(a, 0).value()).map(|n| (n & 31) as u8);
    if x.extra.0 != [0; 3] {
        return 0;
    }
    if x.named("v_mov_b32") {
        return low(0);
    }
    if x.named("v_lshlrev_b32") {
        return shift(0).unwrap_or(0) + low(1);
    }
    let Code::Console(code) = x.code else { return 0 };
    let bound = |n: u8| n.min(32);
    match (x.format, code) {
        (Format::Vop2, 0x1a) => bound(shift(0).unwrap_or(0) + low(1)),
        (Format::Vop2, 0x1b) => low(0).max(low(1)),
        (Format::Vop2, 0x1c | 0x1d | 0x25 | 0x26 | 0x27) => low(0).min(low(1)),
        (Format::Vop2, 0x0b) | (Format::Vop3, 0x169) => bound(low(0) + low(1)),
        (Format::Vop3, 0x143) => bound(low(0) + low(1)).min(low(2)),
        (Format::Vop3, 0x346) => bound(low(0) + shift(1).unwrap_or(0)).min(low(2)),
        (Format::Vop3, 0x347) => bound(low(0).min(low(1)) + shift(2).unwrap_or(0)),
        (Format::Vop3, 0x36d) => low(0).min(low(1)).min(low(2)),
        (Format::Vop3, 0x36f) => bound(low(0) + shift(1).unwrap_or(0)).min(low(2)),
        (Format::Vop3, 0x371) => low(0).max(low(1)).min(low(2)),
        _ => 0,
    }
}

fn widens(x: &Inst) -> bool {
    let to_exec = x.defs.iter().any(|d| d.sgpr() == Some(EXEC));
    if !to_exec || x.format == Format::Vopc {
        return false;
    }
    let from_exec = x.args.iter().any(|a| a.sgpr() == Some(EXEC));
    let narrows = match x.code {
        Code::Console(c) => match x.format {
            Format::Sop2 => matches!(c, 14 | 15 | 20 | 21),
            Format::Sop1 => matches!(c, 0x24 | 0x3c),
            _ => false,
        },
        Code::Card(_) => false,
    };
    !(from_exec && narrows)
}

fn transfer(x: &Inst, state: &mut State) {
    let copies = if is_move(x) { 1 } else if is_select(x) { 2 } else { 0 };
    let mut changes: Vec<(u16, [bool; 8], Bits)> = vec![];
    let lane = x.args.get(1).and_then(Arg::constant);
    let origin = state.origin_of(x);
    let picks_lane = x.is(Format::Vop3, READ_LANE) || x.is(Format::Vop1, READ_FIRST_LANE) || x.is(Format::Vop3, 0x180 + READ_FIRST_LANE);
    let kept = if x.is(Format::Vop3, READ_LANE) {
        let place = x.args[0].vgpr().zip(lane);
        place.and_then(|place| state.lanes.as_ref()?.get(&place)).copied()
    } else {
        None
    };
    for d in &x.defs {
        for (q, r) in d.sgprs().enumerate() {
            let q = q as u16;
            let bits = match &kept {
                Some((_, bits)) => *bits,
                None if q < 2 => evaluate(x, |a, w| state.bits_of(a, w), q),
                None => Bits::UNKNOWN,
            };
            let mut flags = [false; 8];
            if copies > 0 {
                flags = [true, true, true, true, true, false, false, false];
                for a in &x.args[..copies] {
                    let from = match *a {
                        Arg::Reg(f, n) if f < V0 && q < u16::from(n) => {
                            let f = f + q;
                            let sets = [
                                &state.marked,
                                &state.moved,
                                &state.loaded,
                                &state.plain_base,
                                &state.plain_kind,
                                &state.card,
                                &state.title,
                                &state.bare,
                            ];
                            sets.map(|set| set.has(f))
                        }
                        _ => {
                            let own = state.bits_of(a, q);
                            [false, false, false, own.clear(SWIZZLE), plain_kind(own), false, true, false]
                        }
                    };
                    for (i, (flag, one)) in flags.iter_mut().zip(from).enumerate() {
                        *flag = if i < 5 { *flag && one } else { *flag || one };
                    }
                }
            } else if x.format == Format::Smem {
                flags = [false, false, true, true, true, false, true, false];
            } else if let Some(&(own, _)) = kept.as_ref() {
                flags = own;
            } else if x.is(Format::Vop1, READ_FIRST_LANE) {
                let from = |r| state.origins.as_ref().map_or(0, |o| o.of(r));
                flags[2] = x.args[0].vgpr().is_some_and(|r| from(r) & FROM_ELSEWHERE == 0);
                flags[5] = origin.0;
                flags[6] = !origin.0 || origin.1;
            } else if x.format == Format::CodeAddress {
                flags = [false, false, false, false, false, true, false, false];
            } else {
                let has = |set: &Set| x.args.iter().any(|a| a.sgprs().any(|f| set.has(f)));
                let scalar = x.format.scalar();
                let from_code = (scalar || picks_lane) && origin.0;
                let through = |set: &Set, clear: u32| {
                    let keeps = |a: &Arg| match *a {
                        Arg::Reg(f, _) if f < V0 => set.has(f + q),
                        ref a => state.bits_of(a, q).clear(clear),
                    };
                    match x.code {
                        Code::Console(AND | 15) if x.format == Format::Sop2 => x.args[..2].iter().any(keeps),
                        Code::Console(OR | 17) if x.format == Format::Sop2 => x.args[..2].iter().all(keeps),
                        _ => false,
                    }
                };
                let mut both = state.card;
                both.meet(&state.plain_base);
                flags[3] = bits.clear(SWIZZLE) || through(&state.plain_base, SWIZZLE) || scalar && has(&both);
                flags[4] = plain_kind(bits) || through(&state.plain_kind, LEVEL | FORMAT);
                flags[5] = from_code;
                flags[6] = !from_code || origin.1;
                flags[7] = scalar && has(&state.bare);
            }
            changes.push((r, flags, bits));
        }
    }
    let low = aligned(x, state);
    if let Some(origins) = &mut state.origins {
        let loaded = state.loaded;
        origins.step(x, |r| if loaded.has(r) { FROM_MEMORY } else { FROM_MEMORY | FROM_ELSEWHERE });
    }
    for (r, flags, bits) in changes {
        let sets = [
            &mut state.marked,
            &mut state.moved,
            &mut state.loaded,
            &mut state.plain_base,
            &mut state.plain_kind,
            &mut state.card,
            &mut state.title,
            &mut state.bare,
        ];
        for (set, on) in sets.into_iter().zip(flags) {
            if on { set.put(r) } else { set.cut(r) }
        }
        state.bits[usize::from(r)] = Some(bits);
        if r < 131 {
            for base in r.saturating_sub(2)..=r.min(127) {
                state.reach[usize::from(base)] = 0;
            }
        }
    }
    let writes_lane = x.is(Format::Vop3, WRITE_LANE);
    let put = match (writes_lane, x.defs.first().and_then(Arg::vgpr).zip(lane), x.args.first()) {
        (true, Some(place), Some(&Arg::Reg(r, _))) if r < V0 => {
            let sets = [&state.marked, &state.moved, &state.loaded, &state.plain_base, &state.plain_kind, &state.card, &state.title, &state.bare];
            Some((place, (sets.map(|set| set.has(r)), state.bits_of(&x.args[0], 0))))
        }
        _ => None,
    };
    if let Some(lanes) = &mut state.lanes {
        for r in x.defs.iter().flat_map(Arg::vgprs) {
            lanes.retain(|place, _| place.0 != r || writes_lane && lane.is_some_and(|lane| lane != place.1));
        }
        lanes.extend(put);
    }
    if widens(x) {
        state.low.fill(Some(0));
        state.title_vectors = Set::ALL;
        let held = state.held_code;
        state.card_vectors.join(&held);
    }
    let partly = writes_lane || x.extra.0 != [0; 3];
    for d in &x.defs {
        for r in d.vgprs() {
            for (set, on) in [(&mut state.card_vectors, origin.0), (&mut state.title_vectors, origin.1)] {
                if on {
                    set.put(r);
                } else if !partly {
                    set.cut(r);
                }
            }
            if origin.0 {
                state.held_code.put(r);
            }
            state.low[usize::from(r)] = Some(if x.format.vector() && d.dwords() == 1 { low } else { 0 });
        }
    }
}

fn plain_kind(bits: Bits) -> bool {
    let format = bits.one >> 12 & 0x7f;
    let known = (bits.zero | bits.one) & FORMAT == FORMAT;
    bits.clear(LEVEL) && known && format < SAME_FORMATS
}

fn card_sampler(w: [u32; 4]) -> [u32; 4] {
    let border = (w[3] & 0xfff) << 18 | w[3] & 0xC000_0000;
    [
        w[0],
        w[1] & 0xF000_0FFF | (w[1] & 0x00FF_F000) << 1,
        w[2] & 0x2FFF_FFFF | (w[1] & 0x0300_0000) << 6,
        (w[1] & 0x0C00_0000) >> 26 | border,
    ]
}

fn checks_stride(x: &Inst) -> bool {
    let [offset, flags, _] = x.extra.0;
    flags & IDXEN != 0 && typed_size(x).is_some() && (x.format == Format::Mtbuf || offset != 0)
}

fn furthest(insts: &[Inst], at: usize) -> u32 {
    let x = &insts[at];
    if !matches!(x.format, Format::Mubuf | Format::Mtbuf) || !checks_stride(x) {
        return 0;
    }
    let base = x.args[0].sgpr().unwrap_or(0);
    let mut most = 0;
    for y in &insts[at..] {
        if matches!(y.format, Format::Mubuf | Format::Mtbuf) && y.args[0] == x.args[0] && checks_stride(y) {
            most = most.max(y.extra.0[0] + typed_size(y).unwrap_or(0));
        }
        if (base..base + 4).any(|r| y.writes(r)) {
            break;
        }
    }
    most
}

fn same_channels(kind: u32, format: u32, x: &Inst) -> bool {
    let has = format_channels(format);
    let names = |c: u32| kind >> (3 * c) & 7;
    if x.extra.0[1] & STORE != 0 {
        return (0..has).all(|c| names(c) == 4 + c) && (has != 2 || names(2) < 2);
    }
    let Code::Console(opcode) = x.code else { return false };
    let last = if opcode == LOAD_HIGH_HALF { 0 } else { u32::from(opcode & 3) };
    (0..=last).all(|c| names(c) < 4 + has)
}

fn typed_size(x: &Inst) -> Option<u32> {
    match x.format {
        Format::Mtbuf => Some(format_bytes(x.extra.0[2])),
        Format::Mubuf if x.extra.0[2] != 0 => Some(4),
        _ => None,
    }
}

struct Pass<'a> {
    card: Card,
    scratch: u16,
    held: &'a Set,
    vgprs: &'a mut u16,
    notes: &'a mut BTreeMap<&'static str, usize>,
    real: bool,
}

impl Pass<'_> {
    fn note(&mut self, what: &'static str) {
        if self.real {
            *self.notes.entry(what).or_default() += 1;
        }
    }

    fn mark(&mut self, out: &mut Vec<Inst>, state: &mut State, r: u16, high: u32, scc: bool, at: usize) {
        state.marked.put(r);
        let last = out.iter().rposition(|z| z.writes(r) || z.reads(r));
        if let Some(z) = last.map(|i| &mut out[i])
            && z.named("s_mov_b32")
            && z.defs[0] == s(r, 1)
            && let Some(x) = z.args[0].constant()
        {
            z.args[0] = k(x | 1 << ADDRESS_BIT);
            self.note("scalar addresses marked where they are set");
            return;
        }
        if state.bits[usize::from(r)].is_some_and(|bits| bits.clear(!high)) {
            self.note("scalar addresses known to be the title's");
        } else if scc {
            self.note("scalar addresses kept as they are");
        } else {
            out.push(Inst::new(Format::Sop2, Code::Console(AND), &[s(r, 1), s(SCC, 1)], &[s(r, 1), k(high)]).at(at));
        }
        out.push(Inst::card(Format::Sop1, "s_bitset1_b32", &[s(r, 1)], &[k(ADDRESS_BIT), s(r, 1)]).at(at));
        self.note("scalar addresses marked");
    }

    fn unmark(&mut self, out: &mut Vec<Inst>, state: &mut State, r: u16, at: usize) {
        state.marked.cut(r);
        out.push(Inst::card(Format::Sop1, "s_bitset0_b32", &[s(r, 1)], &[k(ADDRESS_BIT), s(r, 1)]).at(at));
        self.note("scalar addresses unmarked");
    }

    /// The driver keeps programs where an address has its upper bits set. In a buffer's second word those are its
    /// stride and swizzle, which the title, whose own are clear, never sets for a table in its code.
    fn code_buffer(&mut self, out: &mut Vec<Inst>, state: &mut State, r: u16, at: usize) {
        if !state.card.has(r) || state.plain_base.has(r) {
            return;
        }
        out.push(Inst::new(Format::Sop2, Code::Console(PACK_LL), &[s(r, 1)], &[s(r, 1), k(0)]).at(at));
        state.plain_base.put(r);
        state.bare.put(r);
        self.note("code addresses made buffers");
    }

    /// Gives a code address the sign [`Self::code_buffer`] took from it, for a use as an address.
    fn code_pointer(&mut self, out: &mut Vec<Inst>, state: &mut State, r: u16, at: usize) {
        if !state.card.has(r) || !state.bare.has(r) {
            return;
        }
        out.push(Inst::card(Format::Sop1, "s_sext_i32_i16", &[s(r, 1)], &[s(r, 1)]).at(at));
        state.plain_base.cut(r);
        state.bare.cut(r);
        self.note("code addresses made pointers again");
    }

    fn put_back(&mut self, out: &mut Vec<Inst>, state: &mut State, r: u16, at: usize) -> Result<(), Refused> {
        let Some(x) = state.bits[usize::from(r)].and_then(Bits::value) else {
            state.moved.cut(r);
            return if self.real { refuse(at, "a sampler's word is read again without its value") } else { Ok(()) };
        };
        state.moved.cut(r);
        out.push(mov(s(r, 1), k(x)).at(at));
        Ok(())
    }

    fn before(&mut self, x: &mut Inst, state: &mut State, after: &Set, ahead: u32, out: &mut Vec<Inst>) -> Result<(), Refused> {
        let at = x.at;
        if is_select(x) {
            for (a, b) in x.args[0].sgprs().zip(x.args[1].sgprs()) {
                for (one, other) in [(a, b), (b, a)] {
                    if state.marked.has(one) && !state.marked.has(other) {
                        self.unmark(out, state, one, at);
                    }
                    let same = state.moved.has(other) && state.bits[usize::from(one)] == state.bits[usize::from(other)];
                    if state.moved.has(one) && !same {
                        self.put_back(out, state, one, at)?;
                    }
                }
            }
            for (i, j) in [(0, 1), (1, 0)] {
                if x.args[j].sgpr().is_none() {
                    for r in x.args[i].sgprs() {
                        if state.marked.has(r) {
                            self.unmark(out, state, r, at);
                        }
                        if state.moved.has(r) {
                            self.put_back(out, state, r, at)?;
                        }
                    }
                }
            }
            return Ok(());
        }
        if is_move(x) || lane_masks(x) {
            return Ok(());
        }
        let skip = usize::from(matches!(x.format, Format::Smem | Format::Mubuf | Format::Mtbuf | Format::Mimg));
        let skip = if x.format == Format::Mimg { 2 } else { skip };
        for a in x.args.iter().skip(skip) {
            for r in a.sgprs() {
                if state.marked.has(r) {
                    self.unmark(out, state, r, at);
                }
                if state.moved.has(r) {
                    self.put_back(out, state, r, at)?;
                }
            }
        }
        if x.format.vector() || x.format == Format::Global {
            for r in x.args.iter().flat_map(Arg::sgprs) {
                self.code_pointer(out, state, r, at);
            }
        }
        match x.format {
            Format::Smem => {
                let base = x.args[0].sgpr().unwrap_or(0) + 1;
                if x.args[0].dwords() == 4 {
                    self.code_buffer(out, state, base, at);
                } else {
                    self.code_pointer(out, state, base, at);
                }
                match (state.card.has(base), state.title.has(base)) {
                    (true, true) => return refuse(at, "an address in the title's memory on one path and the card's on another"),
                    (false, _) if !state.marked.has(base) => {
                        let high = if x.args[0].dwords() == 4 { 0xffff_0000 | TITLE_HIGH_WORD } else { TITLE_HIGH_WORD };
                        self.mark(out, state, base, high, after.has(SCC), at);
                    }
                    _ => {}
                }
                Ok(())
            }
            Format::Mubuf | Format::Mtbuf => self.buffer(x, state, after, ahead, out),
            Format::Mimg => self.sampler(x, state, out),
            _ => Ok(()),
        }
    }

    fn sampler(&mut self, x: &Inst, state: &mut State, out: &mut Vec<Inst>) -> Result<(), Refused> {
        let texture = x.args[0].sgpr().unwrap_or(0);
        for w in [1, 3] {
            if state.marked.has(texture + w) {
                self.unmark(out, state, texture + w, x.at);
            }
        }
        if self.card != Card::Rdna4 {
            return Ok(());
        }
        if self.real && [1, 3].iter().any(|w| !state.loaded.has(texture + w)) {
            return refuse(x.at, "a texture made by the program");
        }
        let Some(q) = x.args[1].sgpr() else { return Ok(()) };
        if (0..4).all(|w| state.loaded.has(q + w)) {
            return Ok(());
        }
        if (0..4).any(|w| state.bits[usize::from(q + w)].is_none()) {
            return Ok(());
        }
        // The first word is the same on both cards, so its value does not have to be known.
        let value = |w: u16| state.bits[usize::from(q + w)].and_then(Bits::value);
        let (Some(b), Some(c), Some(d)) = (value(1), value(2), value(3)) else {
            return if self.real { refuse(x.at, "a sampler made by the program") } else { Ok(()) };
        };
        let was = [0, b, c, d];
        for (w, (now, was)) in card_sampler(was).into_iter().zip(was).enumerate() {
            let r = q + w as u16;
            if now != was && !state.moved.has(r) {
                out.push(mov(s(r, 1), k(now)).at(x.at));
                state.moved.put(r);
                self.note("samplers the program holds");
            }
        }
        Ok(())
    }

    fn buffer(&mut self, x: &mut Inst, state: &mut State, after: &Set, ahead: u32, out: &mut Vec<Inst>) -> Result<(), Refused> {
        let at = x.at;
        let r = x.args[0].sgpr().unwrap_or(0);
        if state.marked.has(r + 1) {
            self.unmark(out, state, r + 1, at);
        }
        self.code_buffer(out, state, r + 1, at);
        if self.card == Card::Rdna2 {
            return Ok(());
        }
        let flag = s(SCC, 1);
        let scc = x.args.contains(&flag) || after.has(SCC);
        let mut busy = *after;
        x.defs.iter().chain(&x.args).flat_map(Arg::sgprs).for_each(|r| busy.put(r));
        let mut free = Free::new(&busy, self.held, SGPRS);
        let none = || Refused::At { at, what: "no scalar register is free".into() };
        if !state.plain_base.has(r + 1) {
            for bit in [30, 31] {
                out.push(Inst::card(Format::Sop1, "s_bitset0_b32", &[s(r + 1, 1)], &[k(bit), s(r + 1, 1)]).at(at));
            }
            state.plain_base.put(r + 1);
            self.note("buffer strides cleaned");
        }
        let size = typed_size(x);
        if self.real && size.is_some() {
            let kind = state.bits[usize::from(r + 3)].and_then(Bits::value);
            let same = match x.format {
                Format::Mtbuf => same_channels(kind.unwrap_or(IN_ORDER), x.extra.0[2], x),
                _ => kind.is_none_or(|kind| same_channels(kind, kind >> 12 & 0x7f, x)),
            };
            if !same {
                return refuse(at, "a buffer format whose missing channels the card fills its own way");
            }
        }
        if !state.plain_kind.has(r + 3) {
            let bits = state.bits[usize::from(r + 3)].unwrap_or(Bits::UNKNOWN);
            if let Some(word) = bits.value() {
                let format = word >> 12 & 0x7f;
                let card = gfx11_buffer_format(format);
                let format = if card == 0 { 22 } else { card };
                out.push(mov(s(r + 3, 1), k(word & !(LEVEL | FORMAT) | format << 12)).at(at));
                state.plain_kind.put(r + 3);
                self.note("buffer kinds the program holds");
            } else {
                let kind = (bits.zero | bits.one) & FORMAT == FORMAT && bits.one >> 12 & 0x7f < SAME_FORMATS;
                if x.format == Format::Mubuf && size.is_some() && !kind && self.real {
                    return refuse(at, "a buffer format made by the program");
                }
                out.push(Inst::card(Format::Sop1, "s_bitset0_b32", &[s(r + 3, 1)], &[k(24), s(r + 3, 1)]).at(at));
                if self.card == Card::Rdna4 {
                    // On GFX12, SQ_BUF_RSRC_WORD3 bit 18 is STRIDE_SCALE[0] (4x stride), whereas on
                    // GFX10/11 it is FORMAT[6] (set for formats 64..77). Clear it for dynamic V#s.
                    out.push(Inst::card(Format::Sop1, "s_bitset0_b32", &[s(r + 3, 1)], &[k(18), s(r + 3, 1)]).at(at));
                }
                state.plain_kind.put(r + 3);
                self.note("buffer levels cleaned");
            }
        }
        let Some(size) = size else { return Ok(()) };
        let [offset, flags, _] = x.extra.0;
        let step = size.min(4);
        if step > 1 && offset % step != 0 {
            return refuse(at, "a typed access between its format's units");
        }
        let need = step.trailing_zeros() as u8;
        if state.low_of(&x.args[2]) < need {
            if self.real {
                return refuse(at, "a typed access from an unknown scalar offset");
            }
            return Ok(());
        }
        if flags & OFFEN != 0 {
            let first = x.args[1].vgpr().unwrap_or(0);
            let pair = flags & IDXEN != 0;
            let place = first + u16::from(pair);
            if state.low[usize::from(place)].unwrap_or(0) < need {
                let to = self.scratch + 16;
                *self.vgprs = (*self.vgprs).max(to + 1 + u16::from(pair));
                if pair {
                    out.push(mov(v(to, 1), v(first, 1)).at(at));
                }
                let and = Inst::new(Format::Vop2, Code::Console(0x1b), &[v(to + u16::from(pair), 1)], &[k(!(step - 1)), v(place, 1)]);
                out.push(and.at(at));
                x.args[1] = v(to, x.args[1].dwords());
                self.note("typed offsets rounded to their format");
            }
        }
        if checks_stride(x) {
            let reach = ahead.max(offset + size);
            if u32::from(state.reach[usize::from(r)]) < reach {
                let none = || none();
                let (part, own) = (free.one().ok_or_else(none)?, free.one().ok_or_else(none)?);
                let kept = if scc { Some(free.one().ok_or_else(none)?) } else { None };
                if let Some(kept) = kept {
                    out.push(save_scc(kept).at(at));
                }
                let two = |code: u16, d: u16, a: Arg, b: Arg| Inst::new(Format::Sop2, Code::Console(code), &[s(d, 1), flag], &[a, b]);
                let pick = |d: u16, a: Arg, b: Arg| Inst::new(Format::Sop2, Code::Console(SELECT), &[s(d, 1)], &[a, b, flag]);
                out.push(two(BFE, own, s(r + 1, 1), k(STRIDE)).at(at));
                if step > 1 {
                    out.push(two(OR, part, s(r, 1), s(own, 1)).at(at));
                    out.push(two(AND, part, s(part, 1), k(step - 1)).at(at));
                    out.push(pick(own, k(0), s(own, 1)).at(at));
                }
                out.push(two(AND, part, s(r + 1, 1), k(0xffff)).at(at));
                out.push(Inst::card(Format::Sopc, "s_cmp_ge_u32", &[flag], &[s(own, 1), k(reach)]).at(at));
                out.push(pick(r + 1, s(r + 1, 1), s(part, 1)).at(at));
                out.push(pick(r + 2, s(r + 2, 1), k(0)).at(at));
                if let Some(kept) = kept {
                    out.push(restore_scc(kept).at(at));
                }
                state.reach[usize::from(r)] = reach as u16;
                self.note("typed accesses checked against their stride");
            }
        }
        Ok(())
    }
}

fn settle_exit(out: &mut State, next: &[(&Set, &State)]) -> (Vec<u16>, Vec<u16>) {
    let lost = |own: Set, want: fn(&State) -> &Set| {
        let mut all = Set::default();
        for (live, state) in next {
            all.join(&live.without(want(state)));
        }
        all.meet(&own);
        all.members().take_while(|&r| r < 128).collect::<Vec<_>>()
    };
    let unmark = lost(out.marked, |s| &s.marked);
    let restore = lost(out.moved, |s| &s.moved);
    for &r in &unmark {
        out.marked.cut(r);
    }
    for &r in &restore {
        out.moved.cut(r);
    }
    (unmark, restore)
}

/// Whether no lane runs on the way from one block to another.
fn idle(blocks: &[Block], from: usize, to: usize) -> bool {
    let Some(last) = blocks[from].insts.last() else { return false };
    let taken = last.target == Some(to);
    let falls = blocks[from].next.iter().filter(|&&n| n == to).count() == 1 && blocks[from].next.len() == 2;
    falls && (last.named("s_cbranch_execz") && taken || last.named("s_cbranch_execnz") && !taken)
}

pub(crate) fn settle(program: &mut Program<'_>) -> Result<(), Refused> {
    let count = program.blocks.len();
    let lives = live::entries(&program.blocks, live::back);
    let preceding = live::preceding(&program.blocks);
    let after: Vec<Vec<Set>> = (0..count)
        .map(|b| live::after(&program.blocks[b].insts, live::exits(&program.blocks, &lives, b), live::back))
        .collect();
    let start = State::start(&program.inputs, program.wave64());
    let reached = live::reached(&program.blocks);
    let mut entry = vec![State::unseen(); count];
    entry[0] = start.clone();
    let mut exit = vec![State::unseen(); count];
    let held = program.taken_outside();
    let mut vgprs = program.vgprs;
    let mut notes = std::mem::take(&mut program.notes);
    let (card, scratch) = (program.card, program.scratch);
    let mut run = |b: usize, insts: &[Inst], state: &mut State, real: bool| -> Result<Vec<Inst>, Refused> {
        let mut pass = Pass { card, scratch, held: &held, vgprs: &mut vgprs, notes: &mut notes, real };
        let mut out = Vec::with_capacity(insts.len());
        for (i, x) in insts.iter().enumerate() {
            let mut x = x.clone();
            let ahead = furthest(insts, i);
            pass.before(&mut x, state, &after[b][i + 1], ahead, &mut out)?;
            transfer(&x, state);
            out.push(x);
        }
        Ok(out)
    };
    let mut again = true;
    let mut known = vec![false; count];
    let mut ran = vec![State::unseen(); count];
    let mut enters = vec![true; count];
    let mut leaves = vec![true; count];
    while again {
        again = false;
        for b in (0..count).filter(|&b| reached[b]) {
            let (entered, left) = (std::mem::take(&mut enters[b]), std::mem::take(&mut leaves[b]));
            if !entered && !(left && known[b]) {
                continue;
            }
            if entered {
                let mut state = if b == 0 { start.clone() } else { State::unseen() };
                for &p in preceding[b].iter().filter(|&&p| known[p]) {
                    let mut from = exit[p].clone();
                    if let Some(origins) = &mut from.origins {
                        origins.keep(&lives[b]);
                        if idle(&program.blocks, p, b) {
                            origins.stop();
                        }
                    }
                    state.join(&from);
                }
                if b != 0 && !preceding[b].iter().any(|&p| known[p]) {
                    continue;
                }
                // What the vector registers hold is only ever added to, so that this ends.
                state.join_origins(&entry[b]);
                if !known[b] || state != entry[b] {
                    entry[b] = state.clone();
                    run(b, &program.blocks[b].insts, &mut state, false)?;
                    ran[b] = state;
                    again = true;
                    preceding[b].iter().for_each(|&p| leaves[p] = true);
                }
            }
            let mut state = ran[b].clone();
            let next: Vec<_> = program.blocks[b].next.iter().map(|&n| (&lives[n], &entry[n])).collect();
            settle_exit(&mut state, &next);
            if !known[b] || state != exit[b] {
                known[b] = true;
                exit[b] = state;
                again = true;
                program.blocks[b].next.iter().for_each(|&n| enters[n] = true);
            }
        }
    }
    for b in (0..count).filter(|&b| reached[b]) {
        let insts = std::mem::take(&mut program.blocks[b].insts);
        let mut state = entry[b].clone();
        let mut out = run(b, &insts, &mut state, true)?;
        let next: Vec<_> = program.blocks[b].next.iter().map(|&n| (&lives[n], &entry[n])).collect();
        let bits = state.bits.clone();
        let (unmark, restore) = settle_exit(&mut state, &next);
        let place = out.len() - usize::from(out.last().is_some_and(|x| x.target.is_some()));
        let at = out.last().map_or(0, |x| x.at);
        let mut tail = vec![];
        for r in unmark {
            tail.push(Inst::card(Format::Sop1, "s_bitset0_b32", &[s(r, 1)], &[k(ADDRESS_BIT), s(r, 1)]).at(at));
        }
        for r in restore {
            let Some(x) = bits[usize::from(r)].and_then(Bits::value) else {
                return refuse(at, "a sampler's word is read again without its value");
            };
            tail.push(mov(s(r, 1), k(x)).at(at));
        }
        out.splice(place..place, tail);
        program.blocks[b].insts = out;
    }
    program.vgprs = vgprs;
    program.notes = notes;
    program.mark_taken();
    Ok(())
}

impl Program<'_> {
    fn taken_outside(&self) -> Set {
        let mut inside = Set::default();
        for x in self.blocks.iter().flat_map(|b| &b.insts) {
            x.defs.iter().chain(&x.args).flat_map(Arg::sgprs).for_each(|r| inside.put(r));
        }
        let mut held = self.taken;
        for (a, b) in held.0.iter_mut().zip(inside.0) {
            *a &= !b;
        }
        held
    }
}
