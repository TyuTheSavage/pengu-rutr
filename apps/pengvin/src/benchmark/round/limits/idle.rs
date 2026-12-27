mod threads;

use std::fmt::Write as _;

use pengvin_gpu::pager_vram;
use pengvin_gpu::vk::sent::idle;
use pengvin_linux::mem::far;
use pengvin_probe::Mutex;
use serde::{Deserialize, Serialize};

const SHOWN: usize = 8;
const KEYS: [&str; 5] = ["title", "queued", "prepared", "driver", "started"];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Gap {
    frame: u64,
    ns: u64,
    causes_ns: [u64; 5],
    during_ns: [u64; idle::WHATS],
    held_by: u8,
    next: String,
    queue: (u32, u32),
    waited: bool,
    after_last_frame: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct Pages {
    filled_bytes: u64,
    moved_bytes: u64,
    opened_bytes: u64,
    told_bytes: u64,
    found_bytes: u64,
    fault_ns: u64,
    written_there_bytes: u64,
    always_there_bytes: u64,
    kept_in_ram_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct Blocks {
    on_card: u64,
    empty: u64,
    shown: u64,
    taken_back: u64,
    slabs_made_loading: u64,
    show_ns: u64,
    slowest_show_ns: u64,
    sent_bytes: u64,
    by_cpu_bytes: u64,
    late_bytes: u64,
    title_calls: u64,
    title_wait_ns: u64,
    title_held_ns: u64,
}

struct BlocksBefore {
    card: pager_vram::Counts,
    late: [u64; 2],
    title: [u64; 3],
}

impl BlocksBefore {
    fn now() -> Self {
        use crate::stream_pager::vram;
        Self { card: pager_vram::counts(), late: vram::late_landings(), title: vram::title_lock_times() }
    }

    fn since(self) -> Option<Blocks> {
        let Self { card, late, title } = Self::now();
        let was = self.card;
        (card.slab_bytes != 0).then(|| Blocks {
            on_card: card.bound,
            empty: card.free,
            shown: card.binds - was.binds,
            taken_back: card.unbinds - was.unbinds,
            slabs_made_loading: card.slabs_made_in_bind - was.slabs_made_in_bind,
            show_ns: card.bind_ns - was.bind_ns,
            slowest_show_ns: card.slowest_bind_ns,
            sent_bytes: card.uploaded_bytes - was.uploaded_bytes,
            by_cpu_bytes: card.placed_cpu_bytes.saturating_sub(was.placed_cpu_bytes),
            late_bytes: late[1] - self.late[1],
            title_calls: title[0] - self.title[0],
            title_wait_ns: title[1] - self.title[1],
            title_held_ns: title[2] - self.title[2],
        })
    }
}

struct Before {
    blocks: BlocksBefore,
    pages: Option<far::Work>,
    threads: Option<threads::Before>,
}

struct After {
    blocks: Option<Blocks>,
    pages: Option<Pages>,
    threads: Vec<threads::Thread>,
}

static BEFORE: Mutex<Option<Before>> = Mutex::new(None);
static AFTER: Mutex<Option<After>> = Mutex::new(None);

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Idle {
    frames: u32,
    sends: u32,
    missed: u32,
    gaps: u32,
    span_ns: u64,
    busy_ns: u64,
    #[serde(default)]
    compute_ns: u64,
    #[serde(default)]
    both_ns: u64,
    #[serde(default)]
    switches: u32,
    causes_ns: [u64; 5],
    held_ns: [u64; 5],
    during_ns: [u64; idle::WHATS],
    after_wait_ns: u64,
    after_last_frame_ns: u64,
    kinds: Vec<(String, u32, u64)>,
    fences: u32,
    fence_ns: u64,
    slowest_fence_ns: u64,
    worst: Vec<Gap>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    blocks: Option<Blocks>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pages: Option<Pages>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    threads: Vec<threads::Thread>,
}

fn held<T>(place: &Mutex<T>) -> pengvin_probe::MutexGuard<'_, T> {
    place.lock().unwrap_or_else(|e| e.into_inner())
}

impl Pages {
    fn since(before: far::Work) -> Option<Self> {
        let work = far::work()?.since(before);
        let there = far::standing()?;
        let (page, unit) = (pengvin_linux::mem::PAGE as u64, far::UNIT as u64);
        Some(Self {
            filled_bytes: work.filled_pages * page,
            moved_bytes: work.moved_units * unit,
            opened_bytes: work.opened_pages * page,
            told_bytes: work.told_bytes,
            found_bytes: work.found_bytes,
            fault_ns: work.fault_ns,
            written_there_bytes: there.written_units * unit,
            always_there_bytes: there.direct_units * unit,
            kept_in_ram_bytes: there.written_pages * page,
        })
    }
}

pub(in crate::benchmark::round) fn start() -> bool {
    *held(&AFTER) = None;
    *held(&BEFORE) = None;
    if !idle::wanted() {
        return false;
    }
    let before = Before { threads: threads::Before::now(), pages: far::work(), blocks: BlocksBefore::now() };
    let started = idle::start();
    *held(&BEFORE) = started.then_some(before);
    started
}

pub(in crate::benchmark::round) fn stop() {
    if let Some(before) = held(&BEFORE).take() {
        *held(&AFTER) = Some(After {
            blocks: before.blocks.since(),
            pages: before.pages.and_then(Pages::since),
            threads: before.threads.map(threads::Before::busiest).unwrap_or_default(),
        });
    }
    idle::stop();
}

impl Idle {
    pub(in crate::benchmark::round) fn take(frames: u32) -> Option<Self> {
        stop();
        let After { blocks, pages, threads } = held(&AFTER).take().unwrap_or(After { blocks: None, pages: None, threads: Vec::new() });
        let taken = idle::take().filter(|taken| taken.sends > 0)?;
        Some(Self {
            frames,
            blocks,
            pages,
            threads,
            sends: taken.sends,
            missed: taken.missed,
            gaps: taken.gaps,
            span_ns: taken.span_ns,
            busy_ns: taken.busy_ns,
            compute_ns: taken.compute_ns,
            both_ns: taken.both_ns,
            switches: taken.switches,
            causes_ns: taken.causes,
            held_ns: taken.held,
            during_ns: taken.during,
            after_wait_ns: taken.after_wait_ns,
            after_last_frame_ns: taken.gated_ns,
            kinds: taken.kinds.into_iter().map(|(kind, count, ns)| (kind.to_owned(), count, ns)).collect(),
            fences: taken.fences,
            fence_ns: taken.fence_ns,
            slowest_fence_ns: taken.slowest_fence_ns,
            worst: taken.worst.into_iter().map(|gap| Gap {
                frame: gap.frame,
                ns: gap.ns,
                causes_ns: gap.causes,
                during_ns: gap.during,
                held_by: gap.held as u8,
                next: gap.next.to_owned(),
                queue: gap.queue,
                waited: gap.waited,
                after_last_frame: gap.gated,
            }).collect(),
        })
    }

    fn each(&self, ns: u64) -> f64 {
        ns as f64 / 1e6 / f64::from(self.frames.max(1))
    }

    pub(in crate::benchmark::round) fn emit(&self, mut emit: impl FnMut(&str, f64)) {
        emit("round.card_span_ms", self.each(self.span_ns));
        emit("round.card_busy_ms", self.each(self.busy_ns));
        emit("round.card_idle_ms", self.each(self.span_ns.saturating_sub(self.busy_ns)));
        emit("round.compute_queue_ms", self.each(self.compute_ns));
        emit("round.both_queues_ms", self.each(self.both_ns));
        emit("round.queue_switches", f64::from(self.switches) / f64::from(self.frames.max(1)));
        for (key, ns) in KEYS.iter().zip(self.causes_ns) {
            emit(&format!("round.idle_{key}_ms"), self.each(ns));
        }
        emit("round.idle_after_last_frame_ms", self.each(self.after_last_frame_ns));
        emit("round.idle_after_other_queue_ms", self.each(self.after_wait_ns));
        emit("round.idle_gaps", f64::from(self.gaps) / f64::from(self.frames.max(1)));
        emit("round.sends", f64::from(self.sends) / f64::from(self.frames.max(1)));
        emit("round.sends_untimed", f64::from(self.missed));
        if self.fences > 0 {
            emit("round.fence_told_us", self.fence_ns as f64 / 1e3 / f64::from(self.fences));
            emit("round.fence_slowest_us", self.slowest_fence_ns as f64 / 1e3);
        }
        emit("round.idle_during_binds_ms", self.each(self.during_ns[idle::What::Binds as usize]));
        emit("round.idle_during_moves_ms", self.each(self.during_ns[idle::What::Moves as usize]));
        if let Some(thread) = self.threads.first() {
            emit("round.busiest_thread_ms", self.each(thread.ran_ns));
            emit("round.busiest_thread_queued_ms", self.each(thread.queued_ns));
            if let Some(rate) = thread.rate() {
                emit("round.busiest_thread_ipc", rate);
            }
        }
        if let Some(blocks) = &self.blocks {
            let mib = |bytes: u64| bytes as f64 / 1048576.0;
            emit("round.blocks_on_card", blocks.on_card as f64);
            emit("round.blocks_empty", blocks.empty as f64);
            emit("round.blocks_shown", blocks.shown as f64);
            emit("round.blocks_taken_back", blocks.taken_back as f64);
            emit("round.block_slabs_made_loading", blocks.slabs_made_loading as f64);
            emit("round.block_show_ms", self.each(blocks.show_ns));
            emit("round.block_slowest_show_ms", blocks.slowest_show_ns as f64 / 1e6);
            emit("round.block_sent_mib", mib(blocks.sent_bytes) / f64::from(self.frames.max(1)));
            emit("round.block_late_kib", mib(blocks.late_bytes) * 1024.0);
            emit("round.title_waits_for_blocks_ms", self.each(blocks.title_wait_ns));
            emit("round.title_works_on_blocks_ms", self.each(blocks.title_held_ns));
        }
        if let Some(pages) = &self.pages {
            let mib = |bytes: u64| bytes as f64 / 1048576.0;
            emit("round.cpu_reads_card_mib", mib(pages.written_there_bytes));
            emit("round.cpu_always_reads_card_mib", mib(pages.always_there_bytes));
            emit("round.records_in_ram_mib", mib(pages.kept_in_ram_bytes));
            emit("round.records_told_kib", mib(pages.told_bytes) * 1024.0 / f64::from(self.frames.max(1)));
            emit("round.records_found_kib", mib(pages.found_bytes) * 1024.0 / f64::from(self.frames.max(1)));
            emit("round.pages_moved_to_write_kib", mib(pages.moved_bytes) * 1024.0 / f64::from(self.frames.max(1)));
            emit("round.page_faults_ms", self.each(pages.fault_ns));
        }
    }

    pub(in crate::benchmark::round) fn describe(&self, out: &mut String, title_ms: Option<f64>, covered_ms: Option<f64>) {
        let stood = self.span_ns.saturating_sub(self.busy_ns);
        let _ = writeln!(out, "\n**Why the card stood still:** {:.2} of {:.2} ms per frame, in {:.1} gaps. {:.0} sends per frame.",
            self.each(stood), self.each(self.span_ns), f64::from(self.gaps) / f64::from(self.frames.max(1)), f64::from(self.sends) / f64::from(self.frames.max(1)));
        if self.missed > 0 {
            let _ = writeln!(out, "{} sends had no clock, so part of this may have been work.", self.missed);
        }
        if self.compute_ns > 0 {
            let _ = writeln!(out, "\nThe compute queue had work on the card for {:.2} ms per frame, {:.2} of them while the graphics queue had work too. The card started work of the other queue {:.0} times.",
                self.each(self.compute_ns), self.each(self.both_ns), f64::from(self.switches) / f64::from(self.frames.max(1)));
        }
        let _ = writeln!(out, "\n| what the card waited for | ms per frame |\n|---|---:|");
        for (cause, ns) in idle::CAUSES.iter().zip(self.causes_ns) {
            let _ = writeln!(out, "| {cause} | {:.2} |", self.each(ns));
        }
        let _ = writeln!(out, "\nOf the first row, {:.2} ms came right after the title waited for the last frame to leave the card. Of the last row, {:.2} ms came before a send that also waits for other work.",
            self.each(self.after_last_frame_ns), self.each(self.after_wait_ns));
        let held: Vec<String> = idle::HELD.iter().zip(self.held_ns).filter(|&(_, ns)| self.each(ns) >= 0.01)
            .map(|(by, ns)| format!("{by} {:.2} ms", self.each(ns))).collect();
        if !held.is_empty() {
            let _ = writeln!(out, "\nWhat kept work in our queue: {}.", held.join(", "));
        }
        let during: Vec<String> = idle::DOING.iter().zip(self.during_ns).filter(|&(_, ns)| self.each(ns) >= 0.01)
            .map(|(what, ns)| format!("{what} {:.2} ms", self.each(ns))).collect();
        if !during.is_empty() {
            let _ = writeln!(out, "\nGoing on meanwhile, not to be added up: {}.", during.join(", "));
        }
        let kinds: Vec<String> = self.kinds.iter().map(|(kind, count, ns)| {
            format!("{kind} {:.2} ms in {:.1}", self.each(*ns), f64::from(*count) / f64::from(self.frames.max(1)))
        }).collect();
        let _ = writeln!(out, "\nTime on the card by kind of send, overlaps counted twice: {}.", kinds.join(", "));
        if let Some(title) = title_ms {
            let _ = writeln!(out, "{:.2} ms per frame of card work is outside the title's own lists and missing from the card time above.", (self.each(self.busy_ns) - title).max(0.0));
        }
        if let Some(covered) = covered_ms {
            let _ = writeln!(out, "{:.2} ms per frame passes inside sends without a timed command.", (self.each(self.busy_ns) - covered).max(0.0));
        }
        if self.fences > 0 {
            let _ = writeln!(out, "\nThe title heard of a finished fence {:.0} µs after the card on average, {:.0} at most.",
                self.fence_ns as f64 / 1e3 / f64::from(self.fences), self.slowest_fence_ns as f64 / 1e3);
        }
        if let Some(pages) = &self.pages {
            let mib = |bytes: u64| bytes as f64 / 1048576.0;
            let _ = writeln!(out, "\nCard memory the CPU reads in place, slowly: {:.1} MiB since the title wrote there, {:.1} MiB always. {:.1} MiB the title writes stays in RAM. Faults on these pages took {:.2} ms per frame, all threads together.",
                mib(pages.written_there_bytes), mib(pages.always_there_bytes), mib(pages.kept_in_ram_bytes), self.each(pages.fault_ns));
        }
        if let Some(blocks) = &self.blocks {
            let mib = |bytes: u64| bytes as f64 / 1048576.0;
            let _ = writeln!(out, "\nStreamed models: {} blocks of 2 MiB on the card and {} empty. {} shown and {} taken back, {:.2} ms per frame on the threads that load them, {:.2} ms the slowest since the start. {} slabs made while loading. {:.2} MiB per frame sent by the card, {:.2} MiB in all by the CPU, {:.1} KiB in all loaded after the first copy.",
                blocks.on_card, blocks.empty, blocks.shown, blocks.taken_back, self.each(blocks.show_ns), blocks.slowest_show_ns as f64 / 1e6,
                blocks.slabs_made_loading, mib(blocks.sent_bytes) / f64::from(self.frames.max(1)), mib(blocks.by_cpu_bytes), mib(blocks.late_bytes) * 1024.0);
            let _ = writeln!(out, "The title asked for or gave back memory {:.0} times per frame: {:.2} ms waiting its turn and {:.2} ms doing it, all threads together.",
                blocks.title_calls as f64 / f64::from(self.frames.max(1)), self.each(blocks.title_wait_ns), self.each(blocks.title_held_ns));
        }
        if !self.threads.is_empty() {
            let _ = writeln!(out, "\n| busiest threads | ms running per frame | ms waiting for a core | instructions per cycle |\n|---|---:|---:|---:|");
            for thread in &self.threads {
                let rate = thread.rate().map_or_else(|| "-".to_owned(), |rate| format!("{rate:.2}"));
                let _ = writeln!(out, "| {} | {:.2} | {:.2} | {rate} |", thread.name, self.each(thread.ran_ns), self.each(thread.queued_ns));
            }
        }
        if self.worst.is_empty() {
            return;
        }
        let _ = writeln!(out, "\n| longest gaps, ms | frame | mostly | meanwhile | next send | queue |\n|---:|---:|---|---|---|---|");
        for gap in self.worst.iter().take(SHOWN) {
            let (most, ns) = gap.causes_ns.iter().copied().enumerate().max_by_key(|&(_, ns)| ns).unwrap_or_default();
            let by = if most == 1 { format!(" ({})", idle::HELD[usize::from(gap.held_by).min(idle::HELD.len() - 1)]) } else { String::new() };
            let meanwhile = gap.during_ns.iter().copied().enumerate().max_by_key(|&(_, ns)| ns).filter(|&(_, ns)| ns > 0)
                .map_or_else(|| "-".to_owned(), |(what, ns)| format!("{} {:.2}", idle::DOING[what], ns as f64 / 1e6));
            let _ = writeln!(out, "| {:.2} | {} | {}{by} {:.2} | {meanwhile} | {} | {}.{} |", gap.ns as f64 / 1e6, gap.frame,
                idle::CAUSES[most], ns as f64 / 1e6, gap.next, gap.queue.0, gap.queue.1);
        }
    }
}
