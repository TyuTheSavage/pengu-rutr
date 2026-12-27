use crate::vk::Submission;
use crate::vk::sent::idle;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use pengvin_probe::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Title = 0,
    Present = 1,
    Signal = 2,
    InlinePrologue = 3,
    Prologue = 4,
    Mover = 5,
    Urgent = 6,
    Other = 7,
}

const KINDS: usize = 8;
const NAMES: [&str; KINDS] = ["title", "present", "signal", "inline_prologue", "prologue", "mover", "urgent", "other"];

thread_local! {
    static NAMED: Cell<Kind> = const { Cell::new(Kind::Other) };
}

pengvin_core::switch!(COUNT_SENDS = "dev.gpu.count_sends", Never, Live, "Logs what is sent to each queue every 5 seconds.", tool);

fn measured() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| pengvin_core::measurement::metric(METRICS[0]).is_some())
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    COUNT_SENDS.on()
        || measured()
        || cfg!(feature = "diagnostics") && *ON.get_or_init(|| std::env::var("RADV_UM_STATS").is_ok_and(|v| !v.is_empty() && v != "0"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Note {
    Planned,
    Again,
    Kept,
    Stood,
    Ready,
    Moved,
    ReadNs,
    LookNs,
    GatherNs,
    FindNs,
    BuildNs,
    ReachNs,
    RecordNs,
    AwaitNs,
    CheckNs,
    LinkNs,
    Passes,
    Waits,
    GuardedCall,
    GuardedMany,
    LinkedBegins,
    LinkedUnplanned,
    LinkedRenamed,
    LinkedAnything,
    LinkedMark,
    LinkedLate,
    LinkedMany,
    Awaited,
    Fused,
    Removed,
    Original,
    Changed,
    Aliased,
    Empty,
    Checked,
    Visible,
    Dense,
    Sized,
    Crowded,
    NameNs,
    ApartUnfit,
    ApartUnlike,
    ApartCheap,
    ApartRefused,
    ApartWaiting,
    LinkedRoomless,
    LinkedRefused,
    UnreadyLoose,
    UnreadyShort,
    UnreadyCut,
    UnreadyCall,
    UnreadyNew,
    UnreadyFit,
    UnreadyBusy,
    TableNs,
    TableSlots,
    WordNs,
    Words,
    ReadyPasses,
    PiecesSame,
    PiecesPatched,
    PiecesAgain,
    UnreadyPoor,
}

const NOTES: usize = Note::UnreadyPoor as usize + 1;
const METRICS: [&str; NOTES] = [
    "plan.lists", "plan.again", "plan.kept", "plan.stood", "plan.ready", "plan.moved", "plan.read_ns", "plan.look_ns", "plan.gather_ns", "plan.find_ns",
    "plan.build_ns", "plan.reach_ns", "plan.record_ns", "plan.await_ns", "plan.check_ns", "plan.link_ns", "plan.passes", "plan.waits",
    "plan.guarded_call", "plan.guarded_many", "plan.linked_begins", "plan.linked_unplanned", "plan.linked_renamed", "plan.linked_anything",
    "plan.linked_mark", "plan.linked_late", "plan.linked_many", "plan.awaited", "plan.fused", "plan.removed", "plan.original", "plan.changed",
    "plan.aliased", "plan.empty", "plan.checked", "plan.visible", "plan.dense", "plan.sized", "plan.crowded", "plan.name_ns", "plan.apart_unfit", "plan.apart_unlike", "plan.apart_cheap", "plan.apart_refused", "plan.apart_waiting", "plan.linked_roomless", "plan.linked_refused",
    "plan.unready_loose", "plan.unready_short", "plan.unready_cut", "plan.unready_call", "plan.unready_new", "plan.unready_fit", "plan.unready_busy",
    "plan.table_ns", "plan.table_slots", "plan.word_ns", "plan.words", "plan.ready_passes", "plan.pieces_same", "plan.pieces_patched", "plan.pieces_again", "plan.unready_poor",
];
static NOTED: [AtomicU64; NOTES] = [const { AtomicU64::new(0) }; NOTES];

pub(crate) fn note(what: Note) {
    count(what, 1);
}

pub(super) struct Clock(Option<u64>);

impl Clock {
    pub(super) fn start() -> Self {
        Self(on().then(crate::frame::monotonic_ns))
    }

    pub(super) fn lap(&mut self, what: Note) {
        if let Some(from) = &mut self.0 {
            let now = crate::frame::monotonic_ns();
            count(what, now - std::mem::replace(from, now));
        }
    }
}

pub(super) fn count(what: Note, amount: u64) {
    if on() {
        NOTED[what as usize].fetch_add(amount, Ordering::Relaxed);
    }
}

pub(crate) fn naming(kind: Kind) -> Named {
    Named { was: on().then(|| NAMED.with(|n| n.replace(kind))), _idle: idle::naming(NAMES[kind as usize]) }
}

pub(crate) fn naming_uploads() -> Option<Named> {
    idle::named(NAMES[Kind::Title as usize]).then(|| naming(Kind::InlinePrologue))
}

pub(crate) struct Named {
    was: Option<Kind>,
    _idle: idle::Naming,
}

impl Drop for Named {
    fn drop(&mut self) {
        if let Some(was) = self.was {
            NAMED.with(|n| n.set(was));
        }
    }
}

pub(crate) fn predicted_cs(batches: &[Submission<'_>]) -> u32 {
    let mut count = 0;
    let mut pending = false;
    for batch in batches {
        pending |= !batch.cmds.is_empty();
        if pending && !batch.signals.is_empty() {
            count += 1;
            pending = false;
        }
    }
    count + u32::from(pending)
}

static COUNTS: [[AtomicU64; 4]; KINDS] = [const { [const { AtomicU64::new(0) }; 4] }; KINDS];

const SIGNAL: u8 = 1;
const LIST: u8 = 2;
static LAST: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static RIDES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static BEHIND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn behind(queued: bool, rode: bool) {
    if on() && queued {
        BEHIND[usize::from(!rode)].fetch_add(1, Ordering::Relaxed);
    }
}

fn step(last: u64, now: u8) -> (u64, bool, bool) {
    let (older, newer) = ((last >> 8) as u8, last as u8);
    let after = now == SIGNAL && newer == LIST;
    let between = now == LIST && newer == SIGNAL && older == LIST;
    (u64::from(newer) << 8 | u64::from(now), after, between)
}

pub(crate) fn sent(lane: usize, batches: &[Submission<'_>], inline: bool) {
    if !on() {
        return;
    }
    let named = NAMED.with(Cell::get);
    let kind = if inline && named == Kind::Title { Kind::InlinePrologue } else { named };
    let cs = predicted_cs(batches);
    let row = &COUNTS[kind as usize];
    for (n, v) in row.iter().zip([1, batches.len() as u64, u64::from(cs), u64::from(cs == 0)]) {
        n.fetch_add(v, Ordering::Relaxed);
    }
    let title = match kind {
        Kind::Signal => Some(SIGNAL),
        Kind::Title | Kind::InlinePrologue if cs != 0 => Some(LIST),
        _ => None,
    };
    if let (Some(now), Some(last)) = (title, LAST.get(lane)) {
        let mut after = false;
        let mut between = false;
        let _ = last.try_update(Ordering::Relaxed, Ordering::Relaxed, |was| {
            let (next, a, b) = step(was, now);
            (after, between) = (a, b);
            Some(next)
        });
        RIDES[0].fetch_add(u64::from(after), Ordering::Relaxed);
        RIDES[1].fetch_add(u64::from(between), Ordering::Relaxed);
    }
    report();
}

fn measure(noted: [u64; NOTES]) {
    for (name, value) in METRICS.into_iter().zip(noted) {
        if let Some(metric) = pengvin_core::measurement::metric(name) {
            metric.record(value as f64);
        }
    }
}

pub(super) fn settle() {
    if measured() {
        measure(NOTED.each_ref().map(|n| n.swap(0, Ordering::Relaxed)));
    }
}

fn report() {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else {
        return;
    };
    let now = Instant::now();
    let presents = super::backend::presents_completed();
    let every = Duration::from_secs(if measured() { 2 } else { 5 });
    if last.is_some_and(|(at, _)| now.duration_since(at) < every) {
        return;
    }
    let was = last.replace((now, presents));
    drop(last);
    let rows: [[u64; 4]; KINDS] = std::array::from_fn(|k| std::array::from_fn(|c| COUNTS[k][c].swap(0, Ordering::Relaxed)));
    let Some((_, presents_then)) = was else {
        for n in RIDES.iter().chain(&BEHIND).chain(&NOTED) {
            n.store(0, Ordering::Relaxed);
        }
        return;
    };
    let line = |c: usize| NAMES.iter().zip(&rows).map(|(name, r)| format!("{name}={}", r[c])).collect::<Vec<_>>().join(" ");
    let [
        planned, again, kept, stood, ready, moved, read, look, gather, find, build, reach, record, awaiting, check, link, passes, waits, after_a_call, for_many,
        begins, unplanned, renamed, anything, mark, late, many, awaited, fused, removed, original, changed, aliased, empty, checked, visible, dense, sized, crowded,
        named, unfit, unlike, cheap, refused, waiting, roomless, turned_down,
        loose, short, cut, call, new, fit, busy, tables, slots, words_ns, words, ready_passes, same, patched, recorded, poor,
    ] = {
        let noted = NOTED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
        if measured() {
            let written = crate::vk::tape::WRITTEN_NS.swap(0, Ordering::Relaxed);
            let frames = [("plan.written_ns", written), ("plan.presents", presents.saturating_sub(presents_then)), ("plan.sends", rows.iter().map(|r| r[2]).sum())];
            measure(noted);
            for (name, value) in frames {
                if let Some(metric) = pengvin_core::measurement::metric(name) {
                    metric.record(value as f64);
                }
            }
        }
        noted
    };
    if measured() {
        let frames = presents.saturating_sub(presents_then);
        super::frame::sample::report(planned, frames);
        super::command_stats::measure();
    }
    let us = |ns: u64| ns / 1000;
    tracing::info!(
        lists_planned = planned,
        lists_planned_again = again,
        plans_reused = kept,
        lists_kept_as_recorded = stood,
        lists_sent_ready = ready,
        lists_not_ready_because = format_args!("not_lasting={loose} short={short} changes_too_much={poor} other_commands={cut} other_dispatches={call} new_plan={new} nothing_fits={fit} refused={busy}"),
        passes_sent_ready = ready_passes,
        draws_sent_ready = format_args!("as_recorded={same} new_constants={patched} recorded_again={recorded}"),
        memory_moved_since = moved,
        planning_us = us(read + look + gather + find + build + reach),
        planning_us_because = format_args!(
            "read={} look={} gather={} find={} build={} reach={}", us(read), us(look), us(gather), us(find), us(build), us(reach)
        ),
        recording_us = us(record),
        naming_memory_us = us(named),
        naming_memory_us_because = format_args!("tables={} of {slots} descriptors, constants={} of {words}", us(tables), us(words_ns)),
        sender_us_because = format_args!("waits_for_lists={} checks_them={} links_them={}", us(awaiting), us(check), us(link)),
        passes,
        pass_waits = waits,
        full_barriers = after_a_call + for_many,
        full_barriers_because = format_args!("unnamed_call={after_a_call} many_waits={for_many}"),
        full_barriers_between_lists = begins + unplanned + renamed + anything + mark + late + many + roomless + turned_down,
        between_lists_because = format_args!("submission_begins={begins} unplanned_list={unplanned} memory_moved={renamed} touches_anything={anything} reads_a_marker={mark} not_expected={late} no_place={roomless} refused={turned_down} many_waits={many}"),
        waits_on_earlier_lists = awaited,
        passes_joined = fused,
        passes_apart_because = format_args!("unfit={unfit} unlike={unlike} too_little_gain={cheap} refused={refused} compiling={waiting}"),
        passes_never_read = removed,
        plans_without_page_views = original,
        descriptors_changed = changed,
        descriptors_written_by_the_card = aliased,
        direct_calls_saved = empty,
        indirect_draws_checked = checked,
        indirect_draws_visible = visible,
        dense_draws_sent_directly = dense,
        dispatches_sized_at_once = sized,
        dispatches_in_a_table = crowded,
        presents = presents.saturating_sub(presents_then),
        cs = rows.iter().map(|r| r[2]).sum::<u64>(),
        calls = %line(0),
        batches = %line(1),
        predicted_cs = %line(2),
        no_cs = %line(3),
        signals_after_a_list = RIDES[0].swap(0, Ordering::Relaxed),
        signals_between_two_lists = RIDES[1].swap(0, Ordering::Relaxed),
        signals_queued_behind_that_rode = BEHIND[0].swap(0, Ordering::Relaxed),
        signals_queued_behind_that_did_not = BEHIND[1].swap(0, Ordering::Relaxed),
        "sends by kind over 5 s, beside radv um: submits= (#755 P179)"
    );
}
