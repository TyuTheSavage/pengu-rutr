//! Skin tone, the pure part of the title side: how the tone and warmth pair travel together, the amount a zone gets, the
//! entries the sorter adds, the places of our preset records and the rebuild rate limit. The memory work is `skin_tone.rs`.
//!
//! Ported from Modmee skin.inc (KLVS, Z-ROX), GPL-3.0-or-later (Modmee Character Editor 0.38.1): `sk_pair`, `sk_warm`,
//! `sk_tone`, `sk_zpack`, `sk_zone_tone`, the list edit of `sk_sort_inner`, the placing of `sk_register_block` and
//! `sk_limit`.

/// The title's zones of a skin: 0 head, 1 upper body, 2 lower body, 3 hair and the like, 4 arms and hands.
pub const ZONES: usize = 5;
/// 0 darker, 1 lighter.
pub const KINDS: usize = 2;
/// Our presets in one block: a darker and a lighter one for every zone.
pub const N: usize = ZONES * KINDS;
/// The zones we add to (hair, zone 3, went grey).
pub const ZONE_MASK: u32 = 0x17;
/// The title's second mode-4 slot (12 holds the flush, 13 the pigment).
pub const SLOT_PIGMENT: u8 = 13;
pub const SLOT_FLUSH: u8 = 12;
/// Melanin shift at 100 % toward lighter. The shader's whole axis is 0.5, but its lightest end is a ghost-white with
/// grey shading and no skin the title uses: the lightest swatch stays inside the natural range.
pub const D_MEL_LIGHT: f32 = 0.26;
/// Melanin shift at 100 % toward darker: the full axis flattens the shading, so it stops short of it.
pub const D_MEL_DARK: f32 = 0.34;
/// The melanin shift of a preset of one block: kind 0 darker, 1 lighter.
pub fn mel_shift(kind: usize) -> f32 {
    if kind == 1 { -D_MEL_LIGHT } else { D_MEL_DARK }
}
/// Flush shift of the warm block at 100 % (the sign says warm or cool).
pub const D_FLUSH: f32 = 0.15;

pub const PRE: usize = 0x58;
pub const REF: usize = 0x80;
pub const LAY: usize = 0x60;
pub const MAT: usize = 0xB0;

pub fn clamp100(v: i32) -> i32 {
    v.clamp(-100, 100)
}

/// Tone and warmth as one number, as the sorter's table keeps them (a plain tone still means neutral warmth).
pub fn pair(tone: i32, warmth: i32) -> i32 {
    clamp100(tone) + 256 * clamp100(warmth)
}

pub fn warm_of(pair: i32) -> i32 {
    let v = pair.clamp(-25700, 25700);
    (v + if v >= 0 { 128 } else { -128 }) / 256
}

pub fn tone_of(pair: i32) -> i32 {
    clamp100(pair - warm_of(pair) * 256)
}

/// The three zone amounts (head, upper body, lower body) in one number, a signed byte each.
pub fn zpack(z: [i32; 3]) -> i32 {
    let mut out = 0;
    for (i, v) in z.iter().enumerate() {
        out |= (clamp100(*v) & 0xFF) << (8 * i);
    }
    out
}

pub fn zof(packed: i32, i: usize) -> i32 {
    i32::from(((packed >> (8 * i)) & 0xFF) as u8 as i8)
}

pub fn zone_extra(zones: i32, zone: usize) -> i32 {
    if zones == 0 {
        return 0;
    }
    match zone {
        0 => zof(zones, 0),
        1 | 4 => zof(zones, 1),
        2 => zof(zones, 2),
        _ => 0,
    }
}

/// What a zone gets of the tone: the one tone plus a body correction (arms and body) plus the zone's own amount.
pub fn zone_tone(tone: i32, shift: i32, zone: usize, zones: i32) -> i32 {
    let t = if matches!(zone, 1 | 2 | 4) { tone + shift } else { tone };
    if zones != 0 || t != tone {
        clamp100(t + zone_extra(zones, zone))
    } else {
        tone
    }
}

/// Which of the two blocks an entry is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Tone,
    Warmth,
}

/// One entry the sorter adds: its zone, its block and its signed amount.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Add {
    pub zone: usize,
    pub channel: Channel,
    pub amount: i32,
}

/// The entries for a pair and the zone amounts, zone by zone (tone, then warmth), for the zones in `mask`.
pub fn plan(pair_value: i32, shift: i32, zones: i32, mask: u32) -> Vec<Add> {
    let (tone, warmth) = (tone_of(pair_value), warm_of(pair_value));
    let mut v = Vec::new();
    for zone in 0..ZONES {
        if mask & (1 << zone) == 0 {
            continue;
        }
        let t = zone_tone(tone, shift, zone, zones);
        if t != 0 {
            v.push(Add { zone, channel: Channel::Tone, amount: t });
        }
        if warmth != 0 {
            v.push(Add { zone, channel: Channel::Warmth, amount: warmth });
        }
    }
    v
}

/// The index of an entry's preset in its block: darker is even, lighter odd.
pub fn preset_index(zone: usize, amount: i32) -> usize {
    zone * KINDS + usize::from(amount < 0)
}

/// Puts `adds` (hash, strength) ahead of the first `n0` entries of the two lists. The title pairs percents with presets
/// only when the lists are the same length: otherwise every preset gets 100 % first. `cap` is the room of the shorter
/// list; with too little the lists stay as they were and the result is `None`. Returns the new count.
pub fn insert_front(pres: &mut [u32], ops: &mut [u32], n0: usize, ops_count: usize, adds: &[(u32, u32)]) -> Option<usize> {
    let k = adds.len();
    let cap = pres.len().min(ops.len());
    if n0 > cap || k == 0 || k > cap - n0 {
        return None;
    }
    if ops_count != n0 {
        for o in ops.iter_mut().take(n0) {
            *o = 100;
        }
    }
    pres.copy_within(0..n0, k);
    ops.copy_within(0..n0, k);
    for (i, (h, a)) in adds.iter().enumerate() {
        pres[i] = *h;
        ops[i] = *a;
    }
    Some(n0 + k)
}

/// Where our preset records go: the first `k` with `base + k * PRE` at or after `from`, 8-aligned, with room for all of
/// them before `end` and an index that fits 32 bits. Returns (first record address, k).
pub fn place_records(base: usize, from: usize, end: usize) -> Option<(usize, usize)> {
    if from <= base {
        return None;
    }
    let mut k = (from - base + PRE - 1) / PRE;
    let mut first = base + k * PRE;
    for _ in 0..8 {
        if first & 7 == 0 {
            break;
        }
        k += 1;
        first = base + k * PRE;
    }
    (first & 7 == 0 && first + N * PRE <= end && (k + N) as u64 <= 0xFFFF_FFFF).then_some((first, k))
}

/// The most appearances rebuilt: one build every 0.12 s per appearance and the same tone at most 3 times in 10 s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Go {
    Now,
    Wait,
    GaveUp,
}

#[derive(Clone, Copy, Debug)]
pub struct Limit {
    pub app: usize,
    key: (i32, i32),
    n: u32,
    t0: f64,
    pub last: f64,
    pub said: bool,
}

impl Default for Limit {
    fn default() -> Limit {
        Limit { app: 0, key: (0, 0), n: 0, t0: 0.0, last: -1e9, said: false }
    }
}

pub struct Limits(pub [Limit; 48]);

impl Default for Limits {
    fn default() -> Limits {
        Limits([Limit::default(); 48])
    }
}

impl Limits {
    /// `key` is what was asked of the appearance (the pair and the zone amounts).
    pub fn check(&mut self, app: usize, key: (i32, i32), now: f64) -> Go {
        let at = match self.0.iter().position(|x| x.app == app) {
            Some(i) => i,
            None => {
                let i = (0..self.0.len()).min_by(|a, b| self.0[*a].last.total_cmp(&self.0[*b].last)).unwrap_or(0);
                self.0[i] = Limit { app, key, t0: now, ..Limit::default() };
                i
            }
        };
        let e = &mut self.0[at];
        if e.key != key || now - e.t0 > 10.0 {
            e.key = key;
            e.n = 0;
            e.t0 = now;
            e.said = false;
        }
        if now - e.last < 0.12 {
            return Go::Wait;
        }
        if e.n >= 3 {
            return Go::GaveUp;
        }
        e.n += 1;
        e.last = now;
        Go::Now
    }

    /// True once per appearance that was given up on (for one log line).
    pub fn first_giving_up(&mut self, app: usize) -> bool {
        match self.0.iter_mut().find(|x| x.app == app) {
            Some(e) if !e.said => {
                e.said = true;
                true
            }
            _ => false,
        }
    }
}

/// What the stacks of an appearance say about one zone: which of our entries stand there and whether they are what is wanted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZoneSeen {
    pub tone: Option<i32>,
    pub warmth: Option<i32>,
    /// Two of ours of the same channel, or one in the wrong zone.
    pub wrong: bool,
}

/// Adds an entry of ours read from a zone's stack: `index` is its place in its block, `percent` its strength.
pub fn note_ours(seen: &mut ZoneSeen, zone: usize, channel: Channel, index: usize, percent: i32) {
    let v = if index % KINDS == 1 { -percent } else { percent };
    let slot = match channel {
        Channel::Tone => &mut seen.tone,
        Channel::Warmth => &mut seen.warmth,
    };
    if index / KINDS != zone || slot.is_some() {
        seen.wrong = true;
    }
    *slot = Some(v);
}

/// Whether the zone must be built again: what stands there is not what is wanted.
pub fn zone_dirty(seen: &ZoneSeen, want_tone: i32, want_warmth: i32) -> bool {
    seen.wrong || seen.tone.unwrap_or(0) != want_tone || seen.warmth.unwrap_or(0) != want_warmth
}

/// The first 64 KiB-aligned address from `start` in each gap between the sorted mapped `ranges` where `len` bytes fit,
/// the block ending at or below `limit`.
pub fn free_slots(ranges: &[(usize, usize)], start: usize, len: usize, limit: usize) -> impl Iterator<Item = usize> + '_ {
    let up = |a: usize| (a + 0xFFFF) & !0xFFFF;
    let mut cursor = up(start);
    let mut rest = ranges.iter().copied().skip_while(move |&(_, hi)| hi <= cursor).peekable();
    std::iter::from_fn(move || loop {
        let end = cursor.checked_add(len).filter(|&e| e <= limit)?;
        match rest.next() {
            Some((lo, hi)) if lo < end => cursor = cursor.max(up(hi)),
            Some((_, hi)) => {
                let at = cursor;
                cursor = cursor.max(up(hi));
                return Some(at);
            }
            None => {
                let at = cursor;
                cursor = usize::MAX - len;
                return Some(at);
            }
        }
    })
}
