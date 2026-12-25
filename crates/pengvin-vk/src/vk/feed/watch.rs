
use std::collections::BTreeSet;
use std::ops::Range;
use pengvin_probe::Mutex;

use pengvin_linux::mem::dirty::{self, Faults, Refusal};
use pengvin_linux::mem::Table;

use super::{Watch, WatchRun, Written};

static FEED_WATCHED: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Seen {
    Listed,
    Title,
    Refused,
}

#[derive(Debug)]
pub struct Dirty {
    faults: Faults,
    async_write_back: bool,
    watched: BTreeSet<usize>,
    batch_indices: Vec<usize>,
    batch_requests: Vec<(usize, usize, u64)>,
    blind_pages: usize,
    remapped_spans: usize,
    #[cfg(test)]
    skipped_clean_every: usize,
}

fn report_total(total: &mut usize, increment: usize, mut report: impl FnMut(usize)) {
    if increment == 0 {
        return;
    }
    // the profiler subtracts the first sample from the last.
    if *total == 0 {
        report(0);
    }
    *total += increment;
    report(*total);
}

impl Dirty {
    pub fn new(faults: Faults) -> Dirty {
        Dirty {
            faults,
            async_write_back: false,
            watched: BTreeSet::new(),
            batch_indices: Vec::new(),
            batch_requests: Vec::new(),
            blind_pages: 0,
            remapped_spans: 0,
            #[cfg(test)]
            skipped_clean_every: 0,
        }
    }

    pub(crate) fn arena(async_write_back: bool) -> Dirty {
        let mut watch = Self::new(Faults::Every);
        watch.async_write_back = async_write_back;
        watch
    }

    fn note_drain(&mut self, found: &dirty::Written) {
        if pengvin_probe::ON {
            report_total(&mut self.blind_pages, found.blind, |total| {
                pengvin_probe::total!("feed: pages reported blind", total);
            });
            report_total(&mut self.remapped_spans, found.remapped.len(), |total| {
                pengvin_probe::total!("feed: remapped spans", total);
            });
        }
    }

    fn seen(&mut self, base: usize, title_watches: bool, watch: impl FnOnce() -> bool) -> Seen {
        if title_watches {
            return Seen::Title;
        }
        if !self.watched.contains(&base) {
            if !watch() {
                return Seen::Refused;
            }
            self.watched.insert(base);
            FEED_WATCHED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(base);
        }
        Seen::Listed
    }

    fn lost(&mut self, base: usize) {
        self.watched.remove(&base);
        FEED_WATCHED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&base);
    }
}

impl Drop for Dirty {
    fn drop(&mut self) {
        if self.watched.is_empty() {
            return;
        }
        let mut global = FEED_WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        for base in &self.watched {
            global.remove(base);
        }
    }
}

fn write_back_store(held: &pengvin_linux::mem::Reservation) -> bool {
    use pengvin_linux::mem::{self, Owner};
    held.owner == Owner::Title
        && crate::um::asked_write_back(&held.range)
        && mem::query(held.range.start)
            .is_some_and(|info| info.run == held.range && info.source.shown())
}

impl WatchRun {
    fn listing(&self, pages: Vec<usize>, unwatched: Vec<Range<usize>>) -> Written {
        let pages = pages.into_iter().map(|page| page as u64).collect();
        if unwatched.is_empty() {
            return Written::Pages(pages);
        }
        if unwatched.iter().map(Range::len).sum::<usize>() as u64 == self.end - self.at {
            return Written::All;
        }
        let unwatched = unwatched
            .into_iter()
            .map(|r| r.start as u64..r.end as u64)
            .collect();
        Written::Partial { pages, unwatched }
    }
}

impl Watch for Dirty {
    fn written(&mut self, run: &mut WatchRun) -> Written {
        let (mut from, end) = (run.at as usize, run.end as usize);
        let watches = dirty::watches();
        if run.listed == Some(watches)
            && !dirty::maybe_written(from, end - from)
            && run.stores == Table::store_generation()
            && watches == dirty::watches()
        {
            return Written::Pages(Vec::new());
        }
        run.listed = None;
        let mut pages = Vec::new();
        let mut unwatched = Vec::new();
        let mut all_every = true;
        while from < end {
            let (held, is_every) = if self.async_write_back {
                pengvin_linux::mem::transact(|table| {
                    let is_every = matches!(table.watched(from), Some((_, Faults::Every)));
                    (table.reservation(from), is_every)
                })
            } else {
                (pengvin_linux::mem::reservation(from), false)
            };
            let Some(held) = held else {
                let stop = pengvin_linux::mem::next_reservation(from).unwrap_or(end).min(end);
                unwatched.push(from..stop);
                from = stop;
                continue;
            };
            let (base, stop) = (held.range.start, held.range.end.min(end));
            let title = pengvin_win32::watch::title_watches_shell(held.shell);
            let faults = self.faults;
            let async_write_back = self.async_write_back;
            let seen = self.seen(base, title, || {
                let mode = if async_write_back && write_back_store(&held) {
                    Faults::Afforded
                } else {
                    faults
                };
                match dirty::watch(base, mode) {
                    Ok(()) => true,
                    // A split or remap keeps the reservation's existing userfaultfd mode.
                    Err(Refusal::Watched(existing)) if existing != Faults::NotAfforded => {
                        dirty::watch(base, existing).is_ok()
                    }
                    Err(_) => false,
                }
            });
            if seen != Seen::Listed {
                unwatched.push(from..stop);
                from = stop;
                continue;
            }
            // In a mixed run maybe_written covers only Every reservations; Afforded pages are listed by the kernel.
            if is_every
                && !dirty::maybe_written(from, stop - from)
                && run.stores == Table::store_generation()
                && watches == dirty::watches()
            {
                #[cfg(test)]
                {
                    self.skipped_clean_every += 1;
                }
                from = stop;
                continue;
            }
            match dirty::drain(from, stop - from, run.stores) {
                Ok((found, every)) => {
                    all_every &= every;
                    self.note_drain(&found);
                    pages.extend(found.pages);
                    unwatched.extend(found.remapped);
                }
                Err(why) => {
                    if why == Refusal::NotWatched {
                        self.lost(base);
                    }
                    unwatched.push(from..stop);
                }
            }
            from = stop;
        }
        if all_every && unwatched.is_empty() && watches == dirty::watches() {
            run.listed = Some(watches);
        }
        run.listing(pages, unwatched)
    }

    fn written_batch(
        &mut self,
        runs: &mut [WatchRun],
        emit: &mut dyn FnMut(usize, Written),
    ) {
        let watches = dirty::watches();
        self.batch_indices.clear();
        self.batch_requests.clear();
        for (idx, run) in runs.iter_mut().enumerate() {
            let (from, end) = (run.at as usize, run.end as usize);
            if run.listed == Some(watches)
                && !dirty::maybe_written(from, end - from)
                && run.stores == Table::store_generation()
                && watches == dirty::watches()
            {
                continue;
            }
            run.listed = None;
            self.batch_indices.push(idx);
            self.batch_requests.push((from, end, run.stores));
        }
        if self.batch_requests.is_empty() {
            return;
        }
        let drained = dirty::drain_many(&self.batch_requests, |base, shell| {
            !pengvin_win32::watch::title_watches_shell(shell) && self.watched.contains(&base)
        });
        let indices = std::mem::take(&mut self.batch_indices);
        for (&run_idx, item) in indices.iter().zip(drained) {
            match item {
                dirty::DrainItem::Ok(found) => {
                    self.note_drain(&found);
                    let run = &mut runs[run_idx];
                    if found.remapped.is_empty() && watches == dirty::watches() {
                        run.listed = Some(watches);
                    }
                    if !found.pages.is_empty() || !found.remapped.is_empty() {
                        emit(run_idx, run.listing(found.pages, found.remapped));
                    }
                }
                dirty::DrainItem::Fallback => {
                    let listed = self.written(&mut runs[run_idx]);
                    emit(run_idx, listed);
                }
            }
        }
        self.batch_indices = indices;
    }
}

#[cfg(test)]
pub(crate) fn serial_watch_tests() -> pengvin_probe::MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::ffi::c_void;
    use pengvin_linux::mem::PAGE;
    use pengvin_win32::winmem as mem;

    const BYTES: usize = 4 << 20;

    fn reserve(kind: mem::VIRTUAL_ALLOCATION_TYPE) -> usize {
        use mem::GetCurrentProcess;
        let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: crate::um::SPACE.0 as *mut c_void,
            HighestEndingAddress: (0xE000_0000usize - 1) as *mut c_void,
            Alignment: crate::um::CELL,
        };
        let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        let kind = mem::MEM_RESERVE | mem::MEM_COMMIT | kind;
        let null = std::ptr::null_mut();
        let made = unsafe {
            let process = GetCurrentProcess();
            mem::VirtualAlloc2(
                process,
                null,
                BYTES,
                kind,
                mem::PAGE_READWRITE,
                &mut parameter,
                1,
            )
        };
        assert!(!made.is_null(), "{}", std::io::Error::last_os_error());
        made as usize
    }

    fn write(at: usize, offsets: &[usize]) {
        for &offset in offsets {
            unsafe { std::ptr::write_volatile((at + offset) as *mut u8, 7) };
        }
    }

    #[test]
    #[ignore = "kernel: needs userfaultfd SIGBUS write protection"]
    fn an_every_watch_lists_the_pages_written_after_a_reset() {
        let _serial = serial_watch_tests();
        let at = reserve(0);
        let mut run = WatchRun::new(at as u64, (at + BYTES) as u64);
        let mut dirty = Dirty::new(Faults::Every);
        let every: Vec<u64> = (run.at..run.end).step_by(PAGE).collect();
        assert_eq!(
            dirty.written(&mut run),
            Written::Pages(every),
            "pages committed before the watch read as written"
        );
        assert_eq!(dirty.written(&mut run), Written::Pages(Vec::new()));
        write(at, &[5, 3 * PAGE + 7, BYTES - 1]);
        let expected = [at, at + 3 * PAGE, at + BYTES - PAGE].map(|page| page as u64);
        assert_eq!(dirty.written(&mut run), Written::Pages(expected.to_vec()));
        assert_eq!(dirty.written(&mut run), Written::Pages(Vec::new()));
        unsafe { mem::VirtualFree(at as *mut c_void, 0, mem::MEM_RELEASE) };
    }

    #[test]
    #[ignore = "kernel: needs userfaultfd asynchronous and SIGBUS write protection"]
    fn only_enabled_write_back_stores_use_async_watches_in_a_mixed_run() {
        let _serial = serial_watch_tests();
        check_mixed_run(false, Faults::Every);
        check_mixed_run(true, Faults::Afforded);
    }

    fn check_mixed_run(async_write_back: bool, store_mode: Faults) {
        use pengvin_linux::mem::{self, Access, Owner, Place};

        let at = mem::reserve(Place::Anywhere, 2 * PAGE, 2 * PAGE, Owner::Title).unwrap();
        let store = mem::ram(2 * PAGE, false).unwrap();
        let second = at + PAGE;
        mem::transact(|table| table.split(at..second)).unwrap();
        mem::map(at, PAGE, store, 0, Access::ReadWrite).unwrap();
        mem::commit(second, PAGE, Access::ReadWrite).unwrap();
        crate::um::asked(at, PAGE, false, false);
        let mut run = WatchRun::new(at as u64, (second + PAGE) as u64);
        let mut dirty = Dirty::arena(async_write_back);
        assert_eq!(
            dirty.written(&mut run),
            Written::Pages(vec![at as u64, second as u64])
        );
        let modes = mem::transact(|table| [at, second].map(|page| table.watched(page).unwrap().1));
        assert_eq!(modes, [store_mode, Faults::Every]);
        assert_eq!(dirty.written(&mut run), Written::Pages(Vec::new()));
        assert_eq!(dirty.skipped_clean_every, usize::from(async_write_back));
        write(at, &[7]);
        assert_eq!(dirty.written(&mut run), Written::Pages(vec![at as u64]));
        assert_eq!(dirty.skipped_clean_every, 2 * usize::from(async_write_back));
        write(second, &[7]);
        assert_eq!(dirty.written(&mut run), Written::Pages(vec![second as u64]));
        assert_eq!(dirty.skipped_clean_every, 2 * usize::from(async_write_back));

        let mut stale = WatchRun::new(at as u64, second as u64);
        let mut unaffected = WatchRun::new(second as u64, run.end);
        mem::map(at, PAGE, store, PAGE as u64, Access::ReadWrite).unwrap();
        write(at, &[7]);
        write(second, &[7]);
        assert_eq!(dirty.written(&mut unaffected), Written::Pages(vec![second as u64]));

        if async_write_back {
            assert_eq!(dirty.written(&mut stale), Written::All);
        } else {
            let current = WatchRun::new(second as u64, run.end);
            let mut listed = Vec::new();
            dirty.written_batch(&mut [current, stale], &mut |i, pages| listed.push((i, pages)));
            assert_eq!(listed, [(1, Written::All)]);
        }
        let mut fresh = WatchRun::new(at as u64, second as u64);
        assert_eq!(
            dirty.written(&mut fresh),
            Written::Pages(vec![at as u64]),
            "{store_mode:?}: the stale view cleared the replacement's write"
        );

        let mut both = WatchRun::new(run.at, run.end);
        mem::map(second, PAGE, store, 0, Access::ReadWrite).unwrap();
        write(at, &[5]);
        write(second, &[5]);
        let mut listed = Vec::new();
        dirty.written_batch(std::slice::from_mut(&mut both), &mut |_, pages| listed.push(pages));
        assert_eq!(
            listed,
            [Written::Partial {
                pages: vec![at as u64],
                unwatched: vec![second as u64..run.end],
            }]
        );
        let mut fresh = WatchRun::new(run.at, run.end);
        assert_eq!(dirty.written(&mut fresh), Written::Pages(vec![second as u64]));
        crate::um::forget_asked(at..second);
        mem::unmap(at, 2 * PAGE).unwrap();
        mem::close(store).unwrap();
        mem::release(second).unwrap();
        mem::release(at).unwrap();
    }
}
