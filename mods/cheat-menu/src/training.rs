//! The leads' strength, cardio and focus levels: the story VM's physique record the phone's Fitness
//! app shows. The record is found through the VM's character map (key -> scoped owner -> physique)
//! in the arena the title image points at, searched a bounded slice per tick, and every write
//! compares the bytes it replaces first.

use std::time::{Duration, Instant};

use pengvin_mod::Host;
use pengvin_mod::hooks::Memory;

use crate::natives::{NativeWorld, World};
use crate::state::top_level;

const RVA_ARENA_BASE: usize = 0x0ABC_E178;
const RVA_ARENA_SIZE: usize = 0x0ABC_E1B0;
const RVA_MAP_TYPE: usize = 0x0ABC_4750;
const MAX_ARENA: usize = 64 << 20;
const CHUNK: usize = 0x10000;
const CHUNKS_PER_TICK: usize = 16;

/// The leads' character keys and the scopes their owners are filed under.
const CHARACTERS: [u32; 2] = [0x072B_3FF4, 0xD058_819F];
const SCOPES: [u32; 2] = [0x2535_0E5C, 0xB363_4B85];

const MAP_HEADER: usize = 40;
const ENTRY: usize = 24;
const OWNER: usize = 0x58;
const OWNER_PHYSIQUE: usize = 0x50;
/// The record after the physique's vtable: character, body, weight, weight points, weight change,
/// strength {level, points, workouts}, cardio {..}, focus level, focus points, update stamp.
const RECORD: usize = 56;
const REC_BODY: usize = 4;
const REC_WEIGHT: usize = 8;
const REC_SKILL: [usize; 3] = [20, 32, 44];

const H_IS_PLAYER_SWITCH_IN_PROGRESS: u64 = 0xAD68_86E2_12DF_34E0;
const H_IS_SCREEN_FADED_OUT: u64 = 0x20D0_07B8_0AB8_D37F;
const H_STAT_ID_IS_VALID: u64 = 0xE368_BC00_3B70_1E68;
const H_STAT_ID_GET_INT: u64 = 0x37FD_10C1_8980_43D5;
const H_STAT_ID_SET_INT: u64 = 0x6A19_A111_5B22_0A20;
const H_GET_PLAYER_INDEX: u64 = 0x26A8_372B_B81C_7A4F;
const H_GET_PLAYER_CHARACTER_HASH: u64 = 0x6BB6_83FC_651C_CE47;
const H_GET_ATTRIBUTE_RANK: u64 = 0xD6FB_F21F_5B37_1DC1;
const H_SET_ATTRIBUTE_BASE_RANK: u64 = 0xA2B8_2B1A_A25E_D1FD;
/// A lead's character id, and get / set an attribute's base rank on it (lead in play or not).
const H_CHARACTER_ID: u64 = 0x0CDE_8ACB_5D22_736D;
const H_CHARACTER_ATTRIBUTE: u64 = 0x5BEA_2E0B_9957_1F5A;
const H_SET_CHARACTER_ATTRIBUTE: u64 = 0xC944_1974_E6FA_0BD7;

const ATTR_MUSCLE: u64 = 29;
const ATTR_MAX_HEALTH: u64 = 30;
const ATTR_MAX_STAMINA: u64 = 31;
const ATTR_MAX: i32 = 1000;
/// One regular strength or cardio level is +10 max health or stamina.
const REWARD_PER_LEVEL: i32 = 10;
const TOP_REGULAR: u8 = 3;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Arena {
    base: usize,
    size: usize,
    map_type: u64,
}

impl Arena {
    fn contains(&self, at: usize, len: usize) -> bool {
        at >= self.base && len <= self.size && at - self.base <= self.size - len
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Binding {
    map: usize,
    slot: usize,
}

/// A skill's level, points toward the next, and completed workouts (none for focus).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Value {
    level: i32,
    points: i32,
    sessions: i32,
}

#[derive(Default)]
pub(crate) struct Training {
    arena: Arena,
    bound: [Binding; 2],
    found: [Binding; 2],
    ambiguous: [bool; 2],
    scan_offset: usize,
    missed: u32,
    retry_at: Option<Instant>,
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap_or_default())
}

fn i32_at(bytes: &[u8], at: usize) -> i32 {
    u32_at(bytes, at) as i32
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap_or_default())
}

fn skill_value(record: &[u8], skill: usize) -> Value {
    let at = REC_SKILL[skill];
    Value {
        level: i32_at(record, at),
        points: i32_at(record, at + 4),
        sessions: if skill == 2 {
            0
        } else {
            i32_at(record, at + 8)
        },
    }
}

fn allowed(who: usize, skill: usize, v: Value) -> bool {
    v.level >= 0
        && v.level <= i32::from(top_level(who, skill))
        && v.points >= 0
        && v.sessions >= 0
        && v.sessions <= if skill == 2 { 0 } else { 3 }
}

fn current_arena(host: Host) -> Arena {
    let base = host.title_base();
    let mem = host.memory();
    if base == 0 {
        return Arena::default();
    }
    // SAFETY: plain integers read through the host's guarded read.
    let (Some(at), Some(size)) = (
        unsafe { mem.read_val::<u64>(base + RVA_ARENA_BASE) },
        unsafe { mem.read_val::<u64>(base + RVA_ARENA_SIZE) },
    ) else {
        return Arena::default();
    };
    let (at, size) = (at as usize, size as usize);
    if at == 0 || !(4096..=MAX_ARENA).contains(&size) || at.checked_add(size).is_none() {
        return Arena::default();
    }
    Arena {
        base: at,
        size,
        map_type: (base + RVA_MAP_TYPE) as u64,
    }
}

impl Training {
    fn forget(&mut self) {
        *self = Self::default();
    }

    fn load(&self, mem: &Memory, at: usize, out: &mut [u8]) -> bool {
        self.arena.contains(at, out.len()) && mem.read(at, out)
    }

    fn map_header(&self, mem: &Memory, at: usize) -> Option<usize> {
        let mut h = [0u8; MAP_HEADER];
        if !self.load(mem, at, &mut h) {
            return None;
        }
        let (count, capacity) = (u32_at(&h, 8) as usize, u32_at(&h, 12) as usize);
        (u64_at(&h, 0) == self.arena.map_type
            && u64_at(&h, 16) == ENTRY as u64
            && count != 0
            && count <= capacity
            && capacity <= 256
            && self.arena.contains(at, MAP_HEADER + capacity * ENTRY))
        .then_some(capacity)
    }

    /// The lead's record (and its address) through a map slot, if every link checks out.
    fn resolve(&self, mem: &Memory, b: Binding, who: usize) -> Option<(usize, [u8; RECORD])> {
        if b.map == 0 || b.slot >= self.map_header(mem, b.map)? {
            return None;
        }
        let mut entry = [0u8; ENTRY];
        if !self.load(mem, b.map + MAP_HEADER + b.slot * ENTRY, &mut entry)
            || u64_at(&entry, 8) != u64::from(CHARACTERS[who])
        {
            return None;
        }
        let owner_at = u64_at(&entry, 16) as usize;
        let mut owner = [0u8; OWNER];
        if !self.load(mem, owner_at, &mut owner)
            || u32_at(&owner, 12) != CHARACTERS[who]
            || u32_at(&owner, 16) as usize != who
            || u32_at(&owner, 20) != SCOPES[who]
        {
            return None;
        }
        let field = (u64_at(&owner, OWNER_PHYSIQUE) as usize).checked_add(8)?;
        let mut r = [0u8; RECORD];
        if !self.load(mem, field, &mut r) {
            return None;
        }
        let top = i32::from(top_level(who, 0));
        let (body, weight) = (i32_at(&r, REC_BODY), i32_at(&r, REC_WEIGHT));
        let (focus, focus_points) = (i32_at(&r, REC_SKILL[2]), i32_at(&r, REC_SKILL[2] + 4));
        (u32_at(&r, 0) == CHARACTERS[who]
            && allowed(who, 0, skill_value(&r, 0))
            && allowed(who, 1, skill_value(&r, 1))
            && (0..=3).contains(&weight)
            && (0..=4 * top + 3).contains(&body)
            && (0..=3).contains(&focus)
            && focus_points >= 0)
            .then_some((field, r))
    }

    fn inspect_map(&mut self, mem: &Memory, at: usize) {
        let Some(capacity) = self.map_header(mem, at) else {
            return;
        };
        let mut entries = vec![0u8; capacity * ENTRY];
        if !mem.read(at + MAP_HEADER, &mut entries) {
            return;
        }
        for slot in 0..capacity {
            let key = u64_at(&entries, slot * ENTRY + 8);
            let Some(who) = CHARACTERS.iter().position(|&c| u64::from(c) == key) else {
                continue;
            };
            let candidate = Binding { map: at, slot };
            let Some((address, _)) = self.resolve(mem, candidate, who) else {
                continue;
            };
            if self.found[who].map != 0
                && self.resolve(mem, self.found[who], who).map(|(a, _)| a) != Some(address)
            {
                self.ambiguous[who] = true;
            }
            self.found[who] = candidate;
        }
    }

    /// Advances the search by one bounded slice; true once both leads' records are bound.
    pub(crate) fn tick(&mut self, host: Host, n: &NativeWorld) -> bool {
        let busy = |hash| n.call::<1>(hash, &[]).is_some_and(|r| r[0] & 0xFF != 0);
        if n.player() == [0, 0]
            || busy(H_IS_PLAYER_SWITCH_IN_PROGRESS)
            || busy(H_IS_SCREEN_FADED_OUT)
        {
            self.forget();
            return false;
        }
        let live = current_arena(host);
        if live != self.arena {
            self.forget();
            self.arena = live;
        }
        if self.arena.base == 0 {
            return false;
        }
        let mem = host.memory();
        let mut bound = 0;
        for who in 0..2 {
            if self.resolve(&mem, self.bound[who], who).is_some() {
                bound += 1;
            } else {
                self.bound[who] = Binding::default();
            }
        }
        if (self.scan_offset == 0 && bound == 2)
            || self.retry_at.is_some_and(|t| Instant::now() < t)
        {
            return bound == 2;
        }
        let mut chunk = vec![0u8; CHUNK];
        for _ in 0..CHUNKS_PER_TICK {
            if self.scan_offset >= self.arena.size {
                break;
            }
            let len = CHUNK.min(self.arena.size - self.scan_offset);
            let start = self.arena.base + self.scan_offset;
            if !mem.read(start, &mut chunk[..len]) {
                self.forget();
                return false;
            }
            for i in (0..len / 8 * 8).step_by(8) {
                if u64_at(&chunk, i) == self.arena.map_type {
                    self.inspect_map(&mem, start + i);
                }
            }
            self.scan_offset += len;
        }
        if self.scan_offset < self.arena.size {
            return false;
        }
        bound = 0;
        for who in 0..2 {
            self.bound[who] = if self.ambiguous[who] {
                Binding::default()
            } else {
                self.found[who]
            };
            if self.resolve(&mem, self.bound[who], who).is_some() {
                bound += 1;
            }
        }
        self.found = [Binding::default(); 2];
        self.ambiguous = [false; 2];
        self.scan_offset = 0;
        // A lead not found waits 2 s before the next full search, then up to 30 s.
        self.missed = if bound == 2 {
            0
        } else {
            (self.missed + 1).min(5)
        };
        let wait = 2u64 << self.missed.saturating_sub(1);
        self.retry_at = Some(Instant::now() + Duration::from_secs(wait.min(30)));
        bound == 2
    }

    pub(crate) fn levels(&self, host: Host) -> [[Option<u8>; 3]; 2] {
        let mem = host.memory();
        let mut out = [[None; 3]; 2];
        for (who, row) in out.iter_mut().enumerate() {
            if let Some((_, r)) = self.resolve(&mem, self.bound[who], who) {
                for (skill, level) in row.iter_mut().enumerate() {
                    *level = u8::try_from(skill_value(&r, skill).level).ok();
                }
            }
        }
        out
    }

    pub(crate) fn values(&self, host: Host, who: usize) -> Option<[Value; 3]> {
        let (_, r) = self.resolve(&host.memory(), self.bound[who], who)?;
        Some([0, 1, 2].map(|skill| skill_value(&r, skill)))
    }

    /// Sets a skill's level with no progress toward the next; the level it is at already keeps
    /// its progress.
    pub(crate) fn set_level(
        &mut self,
        host: Host,
        n: &NativeWorld,
        who: usize,
        skill: usize,
        level: u8,
    ) -> Result<(), &'static str> {
        if self
            .values(host, who)
            .is_some_and(|now| now[skill].level == i32::from(level))
        {
            return Ok(());
        }
        let desired = Value {
            level: i32::from(level),
            points: 0,
            sessions: 0,
        };
        self.set_value(host, n, who, skill, desired)
    }

    /// Writes a skill's exact value, and brings the stat, the body and the level rewards the
    /// title's own settlement would have changed along.
    pub(crate) fn set_value(
        &mut self,
        host: Host,
        n: &NativeWorld,
        who: usize,
        skill: usize,
        desired: Value,
    ) -> Result<(), &'static str> {
        let mem = host.memory();
        let level = u8::try_from(desired.level).map_err(|_level| "Training level out of range")?;
        if current_arena(host) != self.arena || !allowed(who, skill, desired) {
            return Err("Training levels unavailable right now");
        }
        let (field, r) = self
            .resolve(&mem, self.bound[who], who)
            .ok_or("Training levels unavailable right now")?;
        let old = skill_value(&r, skill);
        let at = field + REC_SKILL[skill];
        let bytes = |v: Value| {
            let mut out = Vec::with_capacity(12);
            out.extend_from_slice(&v.level.to_le_bytes());
            out.extend_from_slice(&v.points.to_le_bytes());
            if skill != 2 {
                out.extend_from_slice(&v.sessions.to_le_bytes());
            }
            out
        };
        let replace = |at: usize, before: &[u8], after: &[u8]| {
            let mut now = vec![0u8; before.len()];
            // SAFETY: a field of the validated physique record, only if it still holds `before`.
            mem.read(at, &mut now) && now == before && unsafe { mem.write(at, after) }
        };
        if old != desired && !replace(at, &bytes(old), &bytes(desired)) {
            return Err("Training level did not change");
        }
        if skill == 0 {
            // Body types 0..15 are four strength by four weight grades; Lucia's special fifth
            // strength grade has one presentation, type 16.
            let body = i32_at(&r, REC_BODY);
            let shape = (4 * i32::from(level) + i32_at(&r, REC_WEIGHT)).min(16);
            if shape != body
                && !replace(field + REC_BODY, &body.to_le_bytes(), &shape.to_le_bytes())
            {
                if old != desired {
                    replace(at, &bytes(desired), &bytes(old));
                }
                return Err("Training level did not change");
            }
        }
        let from = u8::try_from(old.level).unwrap_or(0);
        if from != level {
            sync_stat(n, who, skill, level);
            if skill == 0 {
                sync_muscle(n, who, level);
            }
            sync_rewards(n, who, skill, from, level);
        }
        match self.resolve(&mem, self.bound[who], who) {
            Some((_, r)) if skill_value(&r, skill) == desired => Ok(()),
            _ => Err("Training level did not change"),
        }
    }
}

fn sync_stat(n: &NativeWorld, who: usize, skill: usize, level: u8) {
    #[repr(C, align(16))]
    struct StatId([u32; 4]);
    let skill_hash = [0xBA36_579A, 0x151F_A137, 0xE391_E9E5][skill];
    let id = StatId([0x29BF_0DEE, skill_hash, SCOPES[who], u32::MAX]);
    let key = std::ptr::from_ref(&id) as u64;
    #[repr(C, align(16))]
    struct Out(i64);
    let mut old = Out(-1);
    let valid = n
        .call::<1>(H_STAT_ID_IS_VALID, &[key])
        .is_some_and(|r| r[0] & 0xFF != 0);
    let read = valid
        && n.call::<1>(
            H_STAT_ID_GET_INT,
            &[key, std::ptr::from_mut(&mut old) as u64],
        )
        .is_some_and(|r| r[0] & 0xFF != 0);
    if read && old.0 as i32 != i32::from(level) {
        n.call_void(H_STAT_ID_SET_INT, &[key, u64::from(level)]);
    }
}

fn character_id(n: &NativeWorld, who: usize) -> Option<u64> {
    if ![
        H_CHARACTER_ID,
        H_CHARACTER_ATTRIBUTE,
        H_SET_CHARACTER_ATTRIBUTE,
    ]
    .into_iter()
    .all(|h| n.exists(h))
    {
        return None;
    }
    let id = n.call::<1>(H_CHARACTER_ID, &[u64::from(CHARACTERS[who])])?[0] as i32;
    u64::try_from(id).ok()
}

fn attribute(n: &NativeWorld, id: u64, which: u64) -> Option<i32> {
    n.call::<1>(H_CHARACTER_ATTRIBUTE, &[id, which])
        .map(|r| r[0] as i32)
}

/// Sets a character attribute and, for the lead in play, the same rank on the live ped (the ped
/// reads its character's ranks only when it is built).
fn set_attribute(n: &NativeWorld, who: usize, id: u64, which: u64, rank: i32) {
    if attribute(n, id, which) != Some(rank) {
        n.call_void(H_SET_CHARACTER_ATTRIBUTE, &[id, which, rank as u64]);
    }
    let index = n.call::<1>(H_GET_PLAYER_INDEX, &[]).map_or(0, |r| r[0]);
    let playing = n
        .call::<1>(H_GET_PLAYER_CHARACTER_HASH, &[index])
        .is_some_and(|r| r[0] as u32 == CHARACTERS[who]);
    let ped = n.player();
    if playing
        && ped != [0, 0]
        && n.call::<1>(H_GET_ATTRIBUTE_RANK, &[ped[0], ped[1], which])
            .is_some_and(|r| r[0] as i32 != rank)
    {
        n.call_void(
            H_SET_ATTRIBUTE_BASE_RANK,
            &[ped[0], ped[1], which, rank as u64],
        );
    }
}

fn sync_muscle(n: &NativeWorld, who: usize, level: u8) {
    const LOOK: [i32; 5] = [40, 60, 80, 90, 100];
    let Some(id) = character_id(n, who) else {
        return;
    };
    let target = if who == 0 && level == TOP_REGULAR {
        100
    } else {
        LOOK[usize::from(level)]
    };
    if attribute(n, id, ATTR_MUSCLE).is_some_and(|old| (0..=100).contains(&old)) {
        set_attribute(n, who, id, ATTR_MUSCLE, target);
    }
}

/// A level set here skips the reward the title hands out per regular strength (max health) or
/// cardio (max stamina) level, so the difference is applied here.
fn sync_rewards(n: &NativeWorld, who: usize, skill: usize, from: u8, to: u8) {
    if skill == 2 {
        return;
    }
    let steps = i32::from(to.min(TOP_REGULAR)) - i32::from(from.min(TOP_REGULAR));
    let Some(id) = (steps != 0).then(|| character_id(n, who)).flatten() else {
        return;
    };
    let which = if skill == 0 {
        ATTR_MAX_HEALTH
    } else {
        ATTR_MAX_STAMINA
    };
    let Some(old) = attribute(n, id, which).filter(|old| (1..=ATTR_MAX).contains(old)) else {
        return;
    };
    let target = (old + steps * REWARD_PER_LEVEL).clamp(1, ATTR_MAX);
    set_attribute(n, who, id, which, target);
}
