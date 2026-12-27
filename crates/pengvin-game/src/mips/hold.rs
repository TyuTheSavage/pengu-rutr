use super::*;
use std::collections::VecDeque;
use std::time::Instant;

const APPLIED_TIER: usize = 0xD;
const GROUP_STRIDE: usize = 8;
const GROUP_COUNT: usize = 0xC;
const NO_USERS: u8 = 4;

const SAMPLE_EVERY: Duration = Duration::from_millis(100);
const GIVE_BACK: usize = 20;
const SURGE_HALVES: f64 = 60.0;
const FLOOR: u64 = 16;
const FEWEST: u32 = 8;

#[derive(Default)]
struct Surge {
    used: VecDeque<u64>,
    most: f64,
    sampled: Option<Instant>,
}

impl Surge {
    fn note(&mut self, now: Instant, used: u64) {
        let since = self.sampled.map(|at| now.duration_since(at));
        if since.is_some_and(|since| since < SAMPLE_EVERY) {
            return;
        }
        self.sampled = Some(now);
        if self.used.len() == GIVE_BACK {
            self.used.pop_front();
        }
        self.used.push_back(used);
        let low = self.used.iter().copied().min().unwrap_or(used);
        let fade = since.map_or(1.0, |since| 0.5f64.powf(since.as_secs_f64() / SURGE_HALVES));
        self.most = (self.most * fade).max((used - low) as f64);
    }

    fn need(&self, budget: u64) -> u64 {
        budget / FLOOR + self.most as u64
    }
}

#[derive(Clone, Copy, Default)]
struct Group {
    since: u32,
    seen: u32,
    returns: u8,
}

#[derive(Default)]
pub(super) struct Hold {
    groups: Vec<Group>,
    surge: Surge,
    tick: Option<u32>,
    walk: u32,
    held: u32,
    held_before: u32,
    oldest: u32,
    oldest_before: u32,
    pressure: f32,
    let_go_from: f32,
    quota: u32,
    stride: usize,
    stride_shift: u8,
    stride_mul: u64,
}

impl Hold {
    fn set_stride(&mut self, stride: usize) {
        self.stride = stride;
        if stride.is_power_of_two() {
            self.stride_shift = stride.trailing_zeros() as u8;
            self.stride_mul = 0;
        } else if stride >= 2 && stride <= (1usize << 31) {
            self.stride_shift = 0;
            self.stride_mul = (((1u128 << 64) + stride as u128 - 1) / stride as u128) as u64;
        } else {
            self.stride_shift = 0;
            self.stride_mul = 0;
        }
    }

    #[inline]
    fn group_index(&self, diff: usize) -> usize {
        if self.stride_mul != 0 && (diff as u64) <= u64::from(u32::MAX) {
            ((u128::from(diff as u64) * u128::from(self.stride_mul)) >> 64) as usize
        } else if self.stride_mul == 0 && self.stride.is_power_of_two() {
            diff >> self.stride_shift
        } else {
            diff / self.stride
        }
    }

    fn step(&mut self, now: Instant, used: u64, budget: u64, card: f32) {
        self.walk = self.walk.wrapping_add(1).max(1);
        self.held_before = std::mem::take(&mut self.held);
        self.oldest_before = std::mem::take(&mut self.oldest);
        self.measure(now, used, budget, card);
        self.let_go_from = self.oldest_before as f32 * (1.0 - self.pressure);
        self.quota = if self.pressure == 0.0 {
            0
        } else {
            FEWEST + (self.held_before as f32 * self.pressure / 32.0) as u32
        };
    }

    fn measure(&mut self, now: Instant, used: u64, budget: u64, card: f32) -> f32 {
        self.surge.note(now, used);
        let need = self.surge.need(budget).min(budget / 2).max(1);
        let free = budget.saturating_sub(used);
        let pool = need.saturating_mul(2).saturating_sub(free) as f32 / need as f32;
        self.pressure = pool.max(card).clamp(0.0, 1.0);
        self.pressure
    }

    fn keeps(&mut self, at: usize) -> bool {
        let Some(group) = self.groups.get_mut(at) else {
            return false;
        };
        if self.pressure >= 1.0 {
            *group = Group::default();
            return false;
        }
        let last = group.seen;
        group.seen = self.walk;
        if last == 0 || self.walk.wrapping_sub(last) > 1 {
            group.since = self.walk;
            group.returns = if last == 0 { 0 } else { group.returns.saturating_add(1) };
        }
        let span = self.walk.wrapping_sub(group.since);
        let age = if group.returns == 0 {
            span
        } else {
            span / (1 + u32::from(group.returns))
        };
        self.oldest = self.oldest.max(age);
        if self.quota > 0 && age as f32 >= self.let_go_from {
            self.quota -= 1;
            *group = Group::default();
            return false;
        }
        self.held += 1;
        true
    }
}

fn pool(t: &At) -> (u64, u64) {
    unsafe { (get(t.addr(t.m.globals.pool_used)), get(t.addr(t.m.globals.pool_budget))) }
}

pub(super) fn pressure(t: &At) -> f32 {
    let (used, budget) = pool(t);
    locked(&t.state.hold).measure(Instant::now(), used, budget, t.layer.crowding())
}

extern "win64" fn group_tier(group: u64) -> u8 {
    let t = at();
    let wanted: extern "win64" fn(u64) -> u8 =
        unsafe { std::mem::transmute(t.addr(t.m.group_tier.target())) };
    let wanted = wanted(group);
    let applied = unsafe { get::<u8>(group as usize + APPLIED_TIER) } >> 4 & 7;
    if wanted >= applied || wanted == NO_USERS || applied >= NO_USERS {
        return wanted;
    }
    if held(t, group as usize) { applied } else { wanted }
}

#[cold]
#[inline(never)]
fn advance_tick(t: &At, hold: &mut Hold, tick: u32, count: usize) {
    hold.tick = Some(tick);
    if hold.groups.len() != count {
        hold.groups.clear();
        hold.groups.resize(count, Group::default());
    }
    let (used, budget) = pool(t);
    hold.step(Instant::now(), used, budget, t.layer.crowding());
    pengvin_probe::tally!("streaming: groups kept in more detail than asked", u64::from(hold.held_before));
}

#[inline(never)]
fn held(t: &At, group: usize) -> bool {
    let mut hold = locked(&t.state.hold);
    let tick = t.tick();
    let (first, stride, count) = unsafe {
        let pool = get::<usize>(t.addr(t.m.globals.groups));
        (get::<usize>(pool), get::<u32>(pool + GROUP_STRIDE) as usize, get::<u32>(pool + GROUP_COUNT) as usize)
    };
    if hold.tick != Some(tick) {
        advance_tick(t, &mut hold, tick, count);
    }
    if stride == 0 {
        return false;
    }
    if hold.stride != stride {
        hold.set_stride(stride);
    }
    let diff = group.wrapping_sub(first);
    if diff >= count.saturating_mul(stride) {
        return false;
    }
    let idx = hold.group_index(diff);
    hold.keeps(idx)
}

pub(super) fn calls(m: &Mips) -> [(&'static str, &CallSite, usize); 1] {
    [("mips.group_tier", &m.group_tier, group_tier as *const () as usize)]
}
