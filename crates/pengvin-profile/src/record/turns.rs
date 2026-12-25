use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::{Acquire, Release};
use std::time::Duration;

use pengvin_probe::facts::Instrument;

use super::{Instruments, Sampled, Shared, kernel, pin, place, sampled};

const LOOK: Duration = Duration::from_millis(2);

fn asked(shared: &Shared) -> bool {
    shared.region.control().heavy.load(Acquire) != 0 && !shared.stop.load(Acquire)
}

pub(super) fn follow(shared: &Arc<Shared>, start: u64, instruments: &Instruments) -> Sampled {
    let quiet = &shared.region.control().quiet;
    let now = || pengvin_probe::raw_ns().saturating_sub(start);
    let turned = |on: bool, began: u64| shared.fact(Instrument::CODE, began, 0, &[u64::from(on), now().saturating_sub(began)], None);
    let (mut all, mut heard) = (Sampled::default(), kernel::Heard::default());
    while !shared.stop.load(Acquire) {
        if !asked(shared) {
            if let Some(modules) = shared.modules.get() {
                place(shared, modules);
            }
            std::thread::sleep(LOOK);
            continue;
        }
        let began = now();
        let (samples, held) = instruments.open(false);
        let opened = now();
        quiet.store(0, Release);
        turned(true, began);
        let over = AtomicBool::new(false);
        let (part, ended) = std::thread::scope(|scope| {
            let (over, heard) = (&over, &mut heard);
            if let Ok(held) = held {
                scope.spawn(move || {
                    pin();
                    kernel::run(shared, held, instruments.pid, &instruments.kept, heard, over);
                });
            }
            let sampling = samples.map(|samples| {
                scope.spawn(move || {
                    pin();
                    sampled(shared, samples, instruments.pid, start, over, Some(opened))
                })
            });
            while asked(shared) {
                std::thread::sleep(LOOK);
            }
            let ended = now();
            quiet.store(1, Release);
            over.store(true, Release);
            let part = match sampling {
                Ok(sampling) => sampling.join().unwrap_or_default(),
                Err(why) => Sampled { why_off: Some(why), ..Sampled::default() },
            };
            (part, ended)
        });
        turned(false, ended);
        all.join(part);
    }
    if let Some(modules) = shared.modules.get() {
        shared.write(&modules.top(), 0, 0, all.ended);
    }
    all
}
