use std::sync::OnceLock;

use pengvin_core::diagnostics::gpu::{Execution, Operation, mib};
use pengvin_core::measurement::metric;

use super::frame::play;
use super::frame::stood::{self as passes, Left};
use super::{accounts, fault, last_binds, sends};
use crate::vk::stalls;

const FOLLOW: usize = 3;
const MOST: usize = 24;
const PLANNED: u32 = 0;
const RECORDED: u32 = 1;

static SEND: OnceLock<fn()> = OnceLock::new();

pub fn on_lost_measured(send: fn()) {
    let _ = SEND.set(send);
}

fn record(name: &str, subject: usize, value: impl Into<f64>) {
    if let Some(metric) = metric(name) {
        metric.record_of(subject as u32, value.into());
    }
}

pub(super) fn send() {
    if let Some(send) = SEND.get() {
        send();
    }
}

fn wanted() -> bool {
    metric("lost.program").is_some()
}

fn planned(at: usize, left: &Left) {
    let &Left { family, list, at: turn, of, started, passed } = left;
    record("lost.source", at, PLANNED);
    record("lost.started", at, started);
    record("lost.queue", at, family.map_or(-1.0, f64::from));
    record("lost.list", at, list);
    record("lost.pass", at, turn);
    record("lost.passes", at, of);
    record("lost.kind", at, passed.kind as u32);
    record("lost.program", at, passed.program);
    record("lost.call", at, passed.place.call);
}

pub(super) fn measure(why: Operation) {
    if !wanted() {
        return;
    }
    record("lost.why", 0, why as u32);
    let execution: Execution = fault::execution();
    record("lost.frame", 0, execution.presents as f64);
    record("lost.given_twice", 0, play::given_twice());
    for (lane, told) in execution.lanes.iter().enumerate() {
        record("lost.lane", lane, told.queue as u32);
        record("lost.submits_sent", lane, told.submitted as f64);
        record("lost.submits_done", lane, told.completed.map_or(-1.0, |done| done as f64));
    }
    let left = passes::left(FOLLOW, MOST);
    left.iter().enumerate().for_each(|(at, left)| planned(at, left));
    for (at, bind) in (left.len()..MOST).zip(last_binds::tell("the lost work", "for the measurements")) {
        let own = matches!(bind.programs, [0, name, _, 0] if name != 0);
        let program = if own { None } else { bind.programs.into_iter().find(|&id| id != 0) };
        record("lost.source", at, RECORDED);
        record("lost.started", at, bind.recording);
        record("lost.lanes", at, bind.unconfirmed_lanes.map_or(-1.0, f64::from));
        record("lost.list", at, u32::from(bind.list));
        record("lost.pass", at, bind.draws);
        record("lost.program", at, program.unwrap_or(0));
        if own {
            record("lost.own", at, bind.programs[1]);
            record("lost.part", at, bind.programs[2]);
        }
    }
    for (at, stuck) in stalls::nvk_stuck_passes().iter().filter(|stuck| stuck.waits()).enumerate() {
        let program = |pass| play::named(pass).map_or(0, |(program, _)| program);
        record("lost.waiter", at, program(stuck.pass));
        record("lost.awaited", at, program(stuck.awaited));
        record("lost.awaited_ended", at, stuck.ended);
        record("lost.awaited_jobs", at, stuck.jobs);
    }
    let card = accounts::refresh_budget_sample(std::time::Duration::ZERO);
    record("lost.card_used_mib", 0, mib(card.vram_used) as f64);
    record("lost.card_mib", 0, mib(card.vram_total) as f64);
    sends::settle();
    send();
}

pub(super) fn faults() {
    if !wanted() {
        return;
    }
    let half = |name: &str, at: usize, value: u64| {
        record(&format!("{name}_hi"), at, (value >> 32) as u32);
        record(&format!("{name}_lo"), at, value as u32);
    };
    let (addresses, vendors) = crate::vk::context::told_faults();
    for (at, (kind, address)) in addresses.into_iter().enumerate() {
        record("lost.fault_type", at, kind);
        half("lost.fault", at, address);
    }
    for (at, (code, data)) in vendors.into_iter().enumerate() {
        half("lost.vendor", at, code);
        half("lost.vendor_data", at, data);
    }
    send();
}
