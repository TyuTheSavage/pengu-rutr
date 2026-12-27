use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

use pengvin_core::measurement::metric;

use super::graph::{Frame, Recorded};
use super::schedule::{Planned, Turn};
use crate::vk::ffi::pass::{Stale, Units};

const AT_ONCE: usize = 1200;
const LISTS: u64 = 100;
const STEADY: u32 = 5;
const WAITS: usize = 4;

static WHEN: AtomicU64 = AtomicU64::new(0);
static SEEN: AtomicU32 = AtomicU32::new(0);
static HELD: Mutex<Held> = Mutex::new(Held { lists: None, order: Vec::new(), left: Vec::new() });

type Row = (&'static str, u32, f64);

struct Held {
    lists: Option<HashMap<u32, Vec<Row>>>,
    order: Vec<(u32, u32)>,
    left: Vec<Row>,
}

fn held() -> MutexGuard<'static, Held> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn taking() -> bool {
    let when = WHEN.load(Relaxed);
    when != 0 && crate::frame::current().abs_diff(when) <= 1
}

fn known(frame: &Frame, given: &Recorded, turn: &Turn) -> u64 {
    let mut out = 0;
    for pass in frame.played(given, turn) {
        let uses = &pass.uses;
        let unnamed = [uses.unnamed_constants, uses.unnamed_reads, uses.unnamed_writes];
        out |= unnamed.iter().zip(0..).fold(0, |all, (units, bit)| all | u64::from(!units.is_empty()) << bit);
    }
    out | u64::from(frame.guessed(turn)) << 3 | u64::from(turn.guard.is_some()) << 4 | u64::from(turn.crowded) << 5 | u64::from(turn.marks) << 6
}

pub(super) fn list(frame: &Frame, given: &Recorded, plan: &Planned, first: u32) {
    let mut rows = Vec::with_capacity(3 * plan.turns.len());
    for turn in &plan.turns {
        let program = match &turn.steps {
            Some(steps) => given.lead(steps).0,
            None => frame.node(turn.node).program,
        };
        let units = u64::from((turn.units.0 & Units::ALL.0) & 0x3ff);
        let told = program.unwrap_or(0) & 0xffff_ffff | (turn.kind as u64) << 32 | units << 35 | known(frame, given, turn) << 45;
        rows.push(("plan.turn", first + turn.node, told as f64));
        for waits in turn.waits.chunks(WAITS) {
            let packed = waits.iter().zip(0..).fold(0u64, |all, (wait, at)| {
                let back = if wait.pass == 0 { 0 } else { u64::from(turn.node - wait.pass.min(turn.node)).min(4095) };
                all | (back << 1 | u64::from(wait.stale != Stale::NONE)) << (13 * at)
            });
            rows.push(("plan.wait", first + turn.node, packed as f64));
        }
    }
    held().lists.get_or_insert_default().insert(first, rows);
}

pub(super) fn sent(first: u32, turns: u32) {
    if crate::frame::current() == WHEN.load(Relaxed) {
        held().order.push((first, turns));
    }
}

pub(in crate::d3d12x) fn report(lists: u64, frames: u64) {
    if metric("plan.turn").is_none() {
        return;
    }
    let when = WHEN.load(Relaxed);
    if when == 0 {
        let steady = lists / frames.max(1) >= LISTS;
        if !steady {
            SEEN.store(0, Relaxed);
        } else if SEEN.fetch_add(1, Relaxed) + 1 == STEADY {
            WHEN.store(crate::frame::current() + 2, Relaxed);
        }
        return;
    }
    if crate::frame::current() <= when + 2 {
        return;
    }
    let mut held = held();
    if let Some(mut lists) = held.lists.take() {
        let order = std::mem::take(&mut held.order);
        for (at, (first, turns)) in order.into_iter().enumerate() {
            held.left.push(("plan.order", at as u32, (u64::from(turns) << 32 | u64::from(first)) as f64));
            held.left.extend(lists.remove(&first).unwrap_or_default());
        }
        held.left.reverse();
    }
    let keep = held.left.len().saturating_sub(AT_ONCE);
    for (name, subject, value) in held.left.drain(keep..).rev() {
        if let Some(metric) = metric(name) {
            metric.record_of(subject, value);
        }
    }
}
