use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwapOption;
use cac_core::{decode_position, GateFeed, GateInfo, RawSignals, StudioSample};

use crate::mem;
use crate::probe_logic::{GAME_PAUSED_BYTE, PED_RECORD, PLAYER_PED_PTR, REC_MODEL_KEY, VEHICLE_PTR};
use crate::wears_logic::{LogBudget, LogStep};

const PED_POS_PACKED: usize = 0x70;
const CLOCK_PAUSE_BYTE: usize = 0x0800_4560;
const CLOCK_HMS: usize = 0x0ab5_cdd0;
const MAX_LINES: usize = 5_000;

static SAMPLE: ArcSwapOption<StudioSample> = ArcSwapOption::const_empty();

pub fn sample() -> Option<Arc<StudioSample>> {
    SAMPLE.load_full()
}

fn emit(budget: &mut LogBudget, who: &str, msg: impl FnOnce() -> String) {
    match budget.next() {
        LogStep::Log => crate::log(&msg()),
        LogStep::LimitNotice => crate::log(&format!("{who}: log line limit reached, logging stopped (the pump keeps running)")),
        LogStep::Skip => {}
    }
}

fn read_raw(base: usize) -> RawSignals {
    let ped = mem::u64(base + PLAYER_PED_PTR).map(|p| if p < 0x1_0000 { 0 } else { p });
    let position = match ped {
        Some(p) if p != 0 => {
            let mut b = [0u8; 16];
            if mem::bytes((p as usize).checked_add(PED_POS_PACKED).unwrap_or(0), &mut b) { decode_position(&b) } else { None }
        }
        _ => None,
    };
    RawSignals { pause_byte: mem::u8(base + GAME_PAUSED_BYTE), vehicle_ptr: mem::u64(base + VEHICLE_PTR), ped_ptr: ped, position }
}

fn model_key(ped: u64) -> Option<u64> {
    let record = mem::u64((ped as usize).checked_add(PED_RECORD)?)?;
    if record < 0x1_0000 {
        return None;
    }
    mem::u64((record as usize).checked_add(REC_MODEL_KEY)?).filter(|k| *k != 0)
}

fn clock(base: usize) -> Option<[u32; 3]> {
    mem::u8(base + CLOCK_PAUSE_BYTE)?;
    let addr = base + CLOCK_HMS;
    Some([mem::u32(addr)?, mem::u32(addr + 4)?, mem::u32(addr + 8)?])
}

pub fn start(base: usize, trace: bool, studio: bool) {
    if !trace && !studio {
        return;
    }
    let spawned = std::thread::Builder::new().name("villain-wear-gate-feed".into()).spawn(move || {
        let res = std::panic::catch_unwind(|| run(base, trace, studio));
        SAMPLE.store(None);
        if res.is_err() {
            crate::log("gate_feed: the sampler PANICKED and stopped (read-only; nothing in the title was changed)");
        }
    });
    if let Err(e) = spawned {
        crate::log(&format!("gate_feed: not started ({e})"));
    }
}

fn run(base: usize, trace: bool, studio: bool) {
    let mut feed = GateFeed::new();
    let start = Instant::now();
    let mut last_gate = GateInfo::default();
    let mut last_model = None;
    let mut last_loading = false;
    let mut logs = LogBudget::new(MAX_LINES);
    let mut adapter_logs = LogBudget::new(MAX_LINES);
    while !crate::stopping() {
        let now_ms = start.elapsed().as_millis() as u64;
        let raw = read_raw(base);
        feed.pump(raw, now_ms);
        if studio {
            let sample = feed.studio_sample(now_ms, || clock(base));
            if SAMPLE.load().as_deref() != Some(&sample) {
                SAMPLE.store(Some(Arc::new(sample)));
            }
            if let Some(key) = raw.ped_ptr.filter(|&p| p != 0).and_then(model_key) {
                if let Some(prev) = last_model.replace(key).filter(|p| *p != key) {
                    emit(&mut adapter_logs, "studio_adapter", || format!("studio_adapter: model key changed {prev:#x} -> {key:#x}"));
                }
            }
        }
        if feed.loading() != last_loading {
            last_loading = feed.loading();
            let state = if last_loading { "STARTED" } else { "ENDED after the quiet window" };
            if trace {
                emit(&mut logs, "gate_feed", || format!("gate_feed: loading {state} (clock stale {})", feed.clock_stale()));
            }
            if studio {
                emit(&mut adapter_logs, "studio_adapter", || format!("studio_adapter: loading {state}"));
            }
        }
        if *feed.gate() != last_gate {
            last_gate = feed.gate().clone();
            if trace {
                emit(&mut logs, "gate_feed", || format!("gate_feed: gate {:?}; entry {:?}", last_gate, feed.entry_check().map_err(|r| r.gate)));
            }
            if studio {
                emit(&mut adapter_logs, "studio_adapter", || format!("studio_adapter: gate {last_gate:?}"));
            }
        }
        std::thread::park_timeout(Duration::from_millis(100));
    }
}
