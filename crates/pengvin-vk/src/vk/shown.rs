//! `vkWaitForPresentKHR` waits while presents continue on the queue thread (Mesa's WSI locks its own state);
//! the presenter takes [`retiring`] before retiring a swapchain, which waits out a wait in progress (at most [`SLICE`]).
//! This thread's other calls on the swapchain, between waits, are made under [`presenting`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};
use pengvin_probe::facts::PresentStep;
use pengvin_probe::{Condvar, Mutex};
use std::time::{Duration, Instant};

use super::context::VkContext;
use super::ffi::{
    VK_INCOMPLETE, VK_NULL_HANDLE, VkExtent2D, VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT, VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
    VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT, VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT,
    VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT, VK_STRUCTURE_TYPE_SWAPCHAIN_CALIBRATED_TIMESTAMP_INFO_EXT,
    VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT, VK_SUBOPTIMAL_KHR, VK_SUCCESS, VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR,
    VK_TIME_DOMAIN_DEVICE_KHR,
    VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT, VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT, VK_TIMEOUT, VkCalibratedTimestampInfoKHR,
    VkPastPresentationTimingEXT, VkPastPresentationTimingInfoEXT, VkPastPresentationTimingPropertiesEXT,
    VkPresentStageTimeEXT, VkResult, VkSwapchainCalibratedTimestampInfoEXT, VkSwapchainKHR, VkSwapchainTimingPropertiesEXT,
};

const SLICE: Duration = Duration::from_millis(20);
pub(crate) const LATE: Duration = Duration::from_millis(250);

struct Queued {
    swapchain: VkSwapchainKHR,
    id: u64,
    generation: u64,
    /// When its present call began: none of it went out before.
    at: Instant,
    timed: bool,
    /// Its swapchain has present timing: the screen's refresh is read from it.
    timing: bool,
    /// Its swapchain's size: a screen of another size is taken afresh.
    extent: (u32, u32),
}

static NEXT: AtomicU64 = AtomicU64::new(0);
static DOWN: AtomicBool = AtomicBool::new(false);
static QUEUE: (Mutex<VecDeque<Queued>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
static GENERATION: RwLock<u64> = RwLock::new(0);
static PRESENTING: Mutex<()> = Mutex::new(());

/// Held around each call the presenter makes on a swapchain while its presents are waited on (an image acquired, a
/// present), and around this thread's calls on it between waits (its records, their calibration, its refresh): the
/// swapchain is externally synchronized for each, so none of them runs beside another. The presenter holds it around
/// the call alone.
pub(crate) fn presenting() -> Presenting {
    Presenting { _held: PRESENTING.lock().unwrap_or_else(|e| e.into_inner()) }
}

pub(super) fn try_presenting() -> Option<Presenting> {
    Some(Presenting { _held: PRESENTING.try_lock().ok()? })
}

/// [`presenting`] held.
pub(crate) struct Presenting {
    _held: pengvin_probe::MutexGuard<'static, ()>,
}
/// How the screen refreshes, from the swapchain's timing properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Refresh {
    /// The refresh period; the shortest one where the refresh is variable.
    period: Duration,
    /// The screen refreshes when a present comes, within its range.
    variable: bool,
}

/// The refresh `vkGetSwapchainTimingPropertiesEXT` gave: `None` while it is not known (`VK_NOT_READY`, or a period of
/// 0, which Mesa gives until a present is shown) and for a period outside 2 to 100 ms, which is not a screen's. An
/// interval of `UINT64_MAX` is a variable refresh. One equal to the period is a fixed refresh, and so is one of 0 (not
/// known) taken: a flip held to the interval itself, as on a variable refresh, would be shown unevenly on a fixed one.
pub(crate) fn refresh_from(result: VkResult, duration_ns: u64, interval_ns: u64) -> Option<Refresh> {
    let period = Duration::from_nanos(duration_ns);
    let screen = Duration::from_millis(2)..=Duration::from_millis(100);
    (result == VK_SUCCESS && screen.contains(&period)).then_some(Refresh { period, variable: interval_ns == u64::MAX })
}

/// The refresh the last swapchain's presents told, for the swapchain generation it belongs to.
static SEEN: Mutex<(u64, Option<Refresh>)> = Mutex::new((0, None));

/// The screen's refresh as read after a present's wait ended, on the swapchain of `generation` (another's is not
/// taken) and size `extent`: the pacing policy's screen, once known on a swapchain and whenever it changes.
fn set_refresh(generation: u64, refresh: Option<Refresh>, extent: (u32, u32)) {
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.0 != generation || seen.1 == refresh {
        return;
    }
    seen.1 = refresh;
    drop(seen);
    let Some(refresh) = refresh else { return };
    let period = refresh.period.as_nanos() as u64;
    if let Some(rate) = 1_000_000_000_000u64.checked_div(period) {
        pengvin_core::diagnostics::perf::title::refresh(rate);
    }
    crate::pacing::policy().set_display(crate::pacing::Display {
        refresh: refresh.period.as_nanos() as u64,
        variable: refresh.variable,
        surface: u64::from(extent.0) << 32 | u64::from(extent.1),
    });
    static TOLD: AtomicU64 = AtomicU64::new(0);
    if TOLD.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::info!(?refresh, "the screen's refresh, which presents are paced to");
    }
}

/// How long after a present's wait returned its first pixel may still go out ([`went_out`]): a refresh, the shortest
/// where the refresh is variable; none while the refresh is not known.
fn ahead() -> Duration {
    SEEN.lock().unwrap_or_else(|e| e.into_inner()).1.map_or(Duration::ZERO, |r| r.period)
}

fn clock_ns(at: Instant, read: fn() -> u64) -> u64 {
    let (now, ns) = (Instant::now(), read());
    if at <= now { ns.saturating_sub((now - at).as_nanos() as u64) } else { ns + (at - now).as_nanos() as u64 }
}

static CTX: OnceLock<&'static VkContext> = OnceLock::new();

pub(crate) fn next_id() -> u64 {
    NEXT.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) fn next_id_from(least: u64) -> u64 {
    NEXT.fetch_max(least.saturating_sub(1), Ordering::Relaxed);
    next_id()
}

/// Held while a swapchain is retired or destroyed: no wait runs on it and every id queued before is settled lost.
pub(crate) fn retiring() -> std::sync::RwLockWriteGuard<'static, u64> {
    let mut g = GENERATION.write().unwrap_or_else(|e| e.into_inner());
    *g += 1;
    // The records of presents on it are not read: a swapchain made next may have its handle.
    *TIMED.lock().unwrap_or_else(|e| e.into_inner()) = Timed::NONE;
    // Nor is what they told of the screen kept: a swapchain made next may have another mode, size or present mode,
    // and a present on this one still to settle publishes nothing.
    *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = (*g, None);
    g
}

fn generation() -> u64 {
    *GENERATION.read().unwrap_or_else(|e| e.into_inner())
}

const MOST_REFRESH_HZ: u64 = 240;
const QUEUED_AHEAD_MOST: u64 = 4;
/// Records unread are at most one `LATE` of presents, one a refresh, plus those queued ahead: 60 + 4 at 240 Hz.
pub(crate) const TIMING_QUEUE: u32 = (LATE.as_millis() as u64 * MOST_REFRESH_HZ / 1000 + QUEUED_AHEAD_MOST) as u32;
const TIMING_ASKED_MOST: usize = TIMING_QUEUE as usize;

/// What a present's timing record says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Record {
    /// Its first pixel went out: when, on this host's clock, where the record's time maps to it.
    Out(Option<Instant>),
    /// It was not shown (discarded), or its record was not back when its wait returned.
    NotOut,
}

/// Timing records come back in present order and name only `VK_KHR_present_id2` ids, so a record is the oldest id still asked.
struct Timed {
    swapchain: VkSwapchainKHR,
    last_refresh: Option<Instant>,
    asked: VecDeque<u64>,
    read: VecDeque<(u64, Record)>,
    /// A present asked and was not plainly accepted: whether it has a record is not known, so no
    /// later present on this swapchain asks (the order would no longer say which record is whose).
    off: bool,
    /// The time domains the swapchain offers, and their ids: a record's time is read on one of them alone.
    domains: Vec<(i32, u64)>,
    /// Records of a shown present since [`displayed`] last read them: counted as they come, since a present's
    /// waiter takes its record from `read`, and with it any older left there.
    shown: u64,
}

static TIMED: Mutex<Timed> = Mutex::new(Timed::NONE);

pub(crate) fn last_refresh(swapchain: VkSwapchainKHR) -> Option<Instant> {
    let timed = TIMED.lock().unwrap_or_else(|e| e.into_inner());
    (timed.swapchain == swapchain && !timed.off).then_some(timed.last_refresh).flatten()
}

fn timed_on(swapchain: VkSwapchainKHR) -> pengvin_probe::MutexGuard<'static, Timed> {
    let mut t = TIMED.lock().unwrap_or_else(|e| e.into_inner());
    if t.swapchain != swapchain {
        *t = Timed { swapchain, ..Timed::NONE };
    }
    t
}

/// Timing records read back since [`outcomes`] was last asked, by present id: when the present's first pixel went out
/// (on this host's clock where the record's time maps to it), or `None` where the window system said it did not.
static OUTCOMES: std::sync::Mutex<VecDeque<(u64, Record)>> = std::sync::Mutex::new(VecDeque::new());
const OUTCOMES_KEPT: usize = 1024;

pub(crate) fn outcomes() -> Vec<(u64, Option<Option<Instant>>)> {
    let mut outcomes = OUTCOMES.lock().unwrap_or_else(|e| e.into_inner());
    outcomes
        .drain(..)
        .map(|(id, record)| (id, match record { Record::Out(at) => Some(at), Record::NotOut => None }))
        .collect()
}

pub(crate) fn may_time(swapchain: VkSwapchainKHR) -> bool {
    let t = timed_on(swapchain);
    !t.off && t.asked.len() < TIMING_ASKED_MOST
}

/// Only `VK_SUCCESS` is recorded: Mesa records nothing for any other result, `VK_SUBOPTIMAL_KHR` included. Asked under
/// the hold its present was made under: a record read between would come back for no present asked, and each after it
/// would be taken for the present before its own.
pub(crate) fn time_asked(_: &Presenting, swapchain: VkSwapchainKHR, id: u64, result: i32) -> bool {
    let mut t = timed_on(swapchain);
    if result == VK_SUCCESS {
        t.asked.push_back(id);
        true
    } else {
        t.off = true;
        false
    }
}

/// The time domains a swapchain just made offers (`vkGetSwapchainTimeDomainPropertiesEXT`), kept for reading its records:
/// the id of the one its presents ask for theirs on ([`asked_domain`]), if any.
pub(crate) fn offered(ctx: &VkContext, swapchain: VkSwapchainKHR, domains: Vec<(i32, u64)>) -> Option<u64> {
    let asked = asked_domain(device_domains(ctx), &domains);
    timed_on(swapchain).domains = domains;
    asked.map(|(_, id)| id)
}

pub(crate) fn displayed(ctx: &VkContext, swapchain: VkSwapchainKHR) -> Option<u64> {
    let _guard = presenting();
    let mut t = timed_on(swapchain);
    if t.off {
        return None;
    }
    read_timings(ctx, ctx.dev.get_past_presentation_timing_ext?, &mut t);
    t.read.clear();
    Some(std::mem::take(&mut t.shown))
}

fn first_pixel_out(ctx: &VkContext, swapchain: VkSwapchainKHR, id: u64, timed: bool) -> Option<Record> {
    let mut t = TIMED.lock().unwrap_or_else(|e| e.into_inner());
    if t.swapchain != swapchain {
        return None;
    }
    if let Some(get) = ctx.dev.get_past_presentation_timing_ext {
        read_timings(ctx, get, &mut t);
    }
    if timed { t.out(id) } else { None }
}

impl Timed {
    const NONE: Timed = Timed {
        swapchain: VK_NULL_HANDLE,
        last_refresh: None,
        asked: VecDeque::new(),
        read: VecDeque::new(),
        off: false,
        domains: Vec::new(),
        shown: 0,
    };

    fn record(&mut self, record: Record) {
        if let Some(id) = self.asked.pop_front() {
            if matches!(record, Record::Out(_)) {
                crate::light::Counter::Confirmed.add(1);
                pengvin_core::diagnostics::perf::title::confirmed();
                self.shown += 1;
            }
            if let Record::Out(Some(at)) = record {
                self.last_refresh = Some(at);
            }
            let mut outcomes = OUTCOMES.lock().unwrap_or_else(|e| e.into_inner());
            if outcomes.len() >= OUTCOMES_KEPT {
                outcomes.pop_front();
            }
            outcomes.push_back((id, record));
            self.read.push_back((id, record));
        }
    }

    fn out(&mut self, id: u64) -> Option<Record> {
        self.read.retain(|&(read, _)| read >= id);
        if let Some(&(_, record)) = self.read.front().filter(|&&(read, _)| read == id) {
            self.read.pop_front();
            return Some(record);
        }
        // Its record has not come back by the time its wait returned: the window system said nothing
        // of it (Mesa's Wayland wait returns at its assumed-success deadline without feedback).
        self.asked.contains(&id).then_some(Record::NotOut)
    }
}

fn read_timings(ctx: &VkContext, get: super::ffi::PFN_vkGetPastPresentationTimingEXT, t: &mut Timed) {
    reports(ctx, get, t.swapchain, |domain, id, out| {
        let record = match out {
            Some(time) => Record::Out(on_host(ctx, t.swapchain, &t.domains, domain, id, time)),
            None => Record::NotOut,
        };
        t.record(record);
    });
}

pub(super) fn reports(ctx: &VkContext, get: super::ffi::PFN_vkGetPastPresentationTimingEXT, swapchain: VkSwapchainKHR, mut consume: impl FnMut(i32, u64, Option<u64>)) {
    const BATCH: usize = 16;
    const STAGES: u32 = 4;
    let info = VkPastPresentationTimingInfoEXT {
        sType: VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT,
        pNext: std::ptr::null(),
        flags: 0,
        swapchain,
    };
    loop {
        let mut stages = [[VkPresentStageTimeEXT::default(); STAGES as usize]; BATCH];
        let mut timings: Vec<VkPastPresentationTimingEXT> = stages
            .iter_mut()
            .map(|s| VkPastPresentationTimingEXT {
                sType: VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT,
                pNext: std::ptr::null_mut(),
                presentId: 0,
                targetTime: 0,
                presentStageCount: STAGES,
                pPresentStages: s.as_mut_ptr(),
                timeDomain: 0,
                timeDomainId: 0,
                reportComplete: 0,
            })
            .collect();
        let mut props = VkPastPresentationTimingPropertiesEXT {
            sType: VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT,
            pNext: std::ptr::null_mut(),
            timingPropertiesCounter: 0,
            timeDomainsCounter: 0,
            presentationTimingCount: BATCH as u32,
            pPresentationTimings: timings.as_mut_ptr(),
        };
        let res = unsafe { get(ctx.device, &info, &mut props) };
        if res != VK_SUCCESS && res != VK_INCOMPLETE {
            static TOLD: AtomicBool = AtomicBool::new(false);
            if !TOLD.swap(true, Ordering::Relaxed) {
                tracing::warn!(result = res, "vkGetPastPresentationTimingEXT failed: presents whose record is not read settle unseen (told once)");
            }
            return;
        }
        let n = (props.presentationTimingCount as usize).min(BATCH);
        for timing in &timings[..n] {
            let count = (timing.presentStageCount as usize).min(STAGES as usize);
            // SAFETY: the driver wrote at most `STAGES` stages into this record's own array.
            let stages = unsafe { std::slice::from_raw_parts(timing.pPresentStages, count) };
            consume(timing.timeDomain, timing.timeDomainId, first_out(timing.reportComplete != 0, stages));
        }
        if res != VK_INCOMPLETE || n == 0 {
            return;
        }
    }
}

/// When a record says the present's first pixel went out: complete, with a nonzero time for
/// `FIRST_PIXEL_OUT` (a stage's time of 0 is "not available", what a discarded present reports).
fn first_out(complete: bool, stages: &[VkPresentStageTimeEXT]) -> Option<u64> {
    let out = stages.iter().find(|s| s.stage & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT != 0 && s.time != 0);
    out.filter(|_| complete).map(|s| s.time)
}

/// Most a reading of a record's clock beside `CLOCK_MONOTONIC` may be off by, in nanoseconds, and still place a present.
pub(super) const CALIBRATED_MOST: u64 = 250_000;

/// The time domains `vkGetCalibratedTimestampsKHR` reads on this device, asked once: none without the call.
pub(super) fn device_domains(ctx: &VkContext) -> &'static [i32] {
    static DOMAINS: OnceLock<Vec<i32>> = OnceLock::new();
    DOMAINS.get_or_init(|| {
        let Some(get) = ctx.inst.get_physical_device_calibrateable_time_domains_khr else { return Vec::new() };
        let mut domains = [VK_TIME_DOMAIN_DEVICE_KHR; 16];
        let mut count = domains.len() as u32;
        // SAFETY: `domains` holds `count` entries, as many as the call may write.
        let res = unsafe { get(ctx.physical_device, &mut count, domains.as_mut_ptr()) };
        if res != VK_SUCCESS && res != VK_INCOMPLETE {
            return Vec::new();
        }
        domains[..(count as usize).min(domains.len())].to_vec()
    })
}

/// Whether a record's time on `domain`, of id `id`, can be read beside `CLOCK_MONOTONIC`: the swapchain has to offer it
/// (`offered`). A time on `CLOCK_MONOTONIC` is read as it is; one on another clock is read beside it by a device that
/// calibrates the domains `device`, `CLOCK_MONOTONIC` one of them, and `CLOCK_MONOTONIC_RAW` too for a time on it. The
/// swapchain's own domains are the swapchain's, not the device's: a time on one is read through the swapchain.
fn readable_beside_monotonic(device: &[i32], offered: &[(i32, u64)], domain: i32, id: u64) -> bool {
    offered.contains(&(domain, id))
        && match domain {
            VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR => true,
            VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT | VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT => {
                device.contains(&VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR)
            }
            VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR => {
                device.contains(&VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR) && device.contains(&domain)
            }
            _ => false,
        }
}

/// The time domain presents ask for their records on, of those the swapchain offers (`offered`) whose times are read
/// beside `CLOCK_MONOTONIC` ([`readable_beside_monotonic`]): `CLOCK_MONOTONIC` itself, else the swapchain's own, else
/// `CLOCK_MONOTONIC_RAW`. `None` without one: presents do not ask.
pub(super) fn asked_domain(device: &[i32], offered: &[(i32, u64)]) -> Option<(i32, u64)> {
    let rank = |domain| match domain {
        VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR => 0,
        VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT | VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT => 1,
        _ => 2,
    };
    offered
        .iter()
        .copied()
        .filter(|&(domain, id)| readable_beside_monotonic(device, offered, domain, id))
        .min_by_key(|&(domain, _)| rank(domain))
}

/// When a record's `time` went by, or is to come, on this host's clock. Mesa's records are present-stage local, which
/// is the swapchain's own clock (`CLOCK_MONOTONIC` on X11, the compositor's monotonic clock on Wayland): that is read
/// beside `CLOCK_MONOTONIC` (`vkGetCalibratedTimestampsKHR`), the clock `std::time::Instant` reads on Linux. A time still
/// to come is placed as well: a compositor may tell when a present is to go out before it does ([`went_out`] bounds how
/// far ahead). `None` for a domain the swapchain does not offer (`offered`), the device's clock, a time the device
/// cannot read beside `CLOCK_MONOTONIC` ([`readable_beside_monotonic`]), and a reading off by more than [`CALIBRATED_MOST`].
fn on_host(ctx: &VkContext, swapchain: VkSwapchainKHR, offered: &[(i32, u64)], domain: i32, domain_id: u64, time: u64) -> Option<Instant> {
    let monotonic = scanout_ns(ctx, swapchain, offered, domain, domain_id, time)?;
    let (instant, monotonic_now) = (Instant::now(), pengvin_linux::clock::monotonic());
    placed(Duration::from_nanos(monotonic), monotonic_now, instant)
}

pub(super) fn scanout_ns(ctx: &VkContext, swapchain: VkSwapchainKHR, offered: &[(i32, u64)], domain: i32, domain_id: u64, time: u64) -> Option<u64> {
    if !readable_beside_monotonic(device_domains(ctx), offered, domain, domain_id) {
        return None;
    }
    let monotonic = match domain {
        VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR => time,
        _ => {
            let get = ctx.dev.get_calibrated_timestamps_khr?;
            let stage = VkSwapchainCalibratedTimestampInfoEXT {
                sType: VK_STRUCTURE_TYPE_SWAPCHAIN_CALIBRATED_TIMESTAMP_INFO_EXT,
                pNext: std::ptr::null(),
                swapchain,
                presentStage: VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT,
                timeDomainId: domain_id,
            };
            let local = if domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR { std::ptr::null() } else { (&raw const stage).cast() };
            let info = |domain, next| VkCalibratedTimestampInfoKHR { sType: VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, pNext: next, timeDomain: domain };
            let infos = [info(domain, local), info(VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, std::ptr::null())];
            let (mut now, mut deviation) = ([0u64; 2], 0u64);
            // SAFETY: the swapchain is not retired while its records are read, and `stage`, `infos` and the outputs
            // outlive the call.
            let res = unsafe { get(ctx.device, 2, infos.as_ptr(), now.as_mut_ptr(), &mut deviation) };
            if res != VK_SUCCESS || deviation > CALIBRATED_MOST {
                return None;
            }
            moved(time, now[0], now[1])?
        }
    };
    Some(monotonic)
}

/// `monotonic` (CLOCK_MONOTONIC nanoseconds) on the time domain of id `domain_id` the swapchain's presents ask on: what
/// a present's target time is given in ([`on_host`] the other way). `None` where it cannot be read.
pub(crate) fn to_domain(ctx: &VkContext, swapchain: VkSwapchainKHR, domain_id: u64, monotonic: u64) -> Option<u64> {
    let t = TIMED.lock().unwrap_or_else(|e| e.into_inner());
    let &(domain, _) = t.domains.iter().find(|&&(_, id)| id == domain_id).filter(|_| t.swapchain == swapchain)?;
    if domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR {
        return Some(monotonic);
    }
    let get = ctx.dev.get_calibrated_timestamps_khr?;
    let stage = VkSwapchainCalibratedTimestampInfoEXT {
        sType: VK_STRUCTURE_TYPE_SWAPCHAIN_CALIBRATED_TIMESTAMP_INFO_EXT,
        pNext: std::ptr::null(),
        swapchain,
        presentStage: VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT,
        timeDomainId: domain_id,
    };
    let local = if domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR { std::ptr::null() } else { (&raw const stage).cast() };
    let info = |domain, next| VkCalibratedTimestampInfoKHR { sType: VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, pNext: next, timeDomain: domain };
    let infos = [info(domain, local), info(VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, std::ptr::null())];
    let (mut now, mut deviation) = ([0u64; 2], 0u64);
    // SAFETY: the swapchain is not retired while it is presented to, and `stage`, `infos` and the outputs outlive the call.
    let res = unsafe { get(ctx.device, 2, infos.as_ptr(), now.as_mut_ptr(), &mut deviation) };
    if res != VK_SUCCESS || deviation > CALIBRATED_MOST {
        return None;
    }
    moved(monotonic, now[1], now[0])
}

/// `time` on a clock that read `then` when another read `now`, on that other clock: as far behind `now` or ahead of it
/// as it is behind or ahead of `then`.
fn moved(time: u64, then: u64, now: u64) -> Option<u64> {
    match time.checked_sub(then) {
        Some(ahead) => now.checked_add(ahead),
        None => now.checked_sub(then - time),
    }
}

/// The instant `time` on `CLOCK_MONOTONIC` names, `instant` being when that clock read `now`: before it or after it.
fn placed(time: Duration, now: Duration, instant: Instant) -> Option<Instant> {
    match time.checked_sub(now) {
        Some(ahead) => instant.checked_add(ahead),
        None => instant.checked_sub(now.saturating_sub(time)),
    }
}

/// The screen's refresh from the swapchain's timing properties: a swapchain made again (another mode, size or vsync)
/// is read from its first present on, and one whose refresh is not known has none. The window system learns it from
/// the presents it shows (Mesa's Wayland swapchain from the compositor's feedback), and Mesa reads it back under a
/// lock, as two values.
/// The refresh period [`read_refresh`] gives, read under [`presenting`] by a presenter that does not wait on its presents
/// (frame generation's pacing thread): the shortest period where the refresh is variable.
pub(crate) fn refresh_period(_: &Presenting, ctx: &VkContext, swapchain: VkSwapchainKHR) -> Option<Duration> {
    read_refresh(ctx, swapchain).map(|r| r.period)
}

fn read_refresh(ctx: &VkContext, swapchain: VkSwapchainKHR) -> Option<Refresh> {
    let get = ctx.dev.get_swapchain_timing_properties_ext?;
    let mut props = VkSwapchainTimingPropertiesEXT {
        sType: VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT,
        pNext: std::ptr::null_mut(),
        refreshDuration: 0,
        refreshInterval: 0,
    };
    // SAFETY: the swapchain is not retired while it is read, and `props` outlives the call; the counter is not asked.
    let res = unsafe { get(ctx.device, swapchain, &mut props, std::ptr::null_mut()) };
    refresh_from(res, props.refreshDuration, props.refreshInterval)
}

/// When a shown present went out, as its record says: not before its present call began, nor more than `ahead` after
/// its wait returned. A compositor that shows a present on its next refresh may tell when that refresh begins as soon as
/// it has taken the present, before the refresh does, and so at most a refresh ahead: `ahead` is the screen's refresh
/// ([`ahead`]); gamescope at 120 Hz tells 1.6 to 8.3 ms ahead of the wait's return. Any other time is not one.
/// Without it the next flip is not held: when the wait returned is late by however long the window system and this
/// thread took to tell.
fn went_out(record: Option<Record>, handed: Instant, returned: Instant, ahead: Duration) -> Option<Instant> {
    match record {
        Some(Record::Out(Some(at))) if at >= handed && returned.checked_add(ahead).is_some_and(|end| at <= end) => Some(at),
        _ => None,
    }
}

/// A present the window system took, whose call began at `handed`, is waited on until it settles; `timed`, its record
/// is read, and on a swapchain with `timing`, the screen's refresh.
pub(crate) fn queued(ctx: &'static VkContext, swapchain: VkSwapchainKHR, id: u64, timed: bool, timing: bool, handed: Instant, extent: VkExtent2D) {
    let _ = CTX.set(ctx);
    start();
    if DOWN.load(Ordering::Relaxed) {
        return;
    }
    crate::pacing::queued_for_screen();
    let q = Queued { swapchain, id, generation: generation(), at: handed, timed, timing, extent: (extent.width, extent.height) };
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(q);
    QUEUE.1.notify_one();
}

fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Present, "pengvin-shown", 0, || {
            crate::topology::pin_background_worker();
            loop {
                let q = {
                    let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(q) = queue.pop_front() {
                            break q;
                        }
                        queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let (step, out) = wait(&q);
                let tells = match step {
                    PresentStep::Late => Some(false),
                    PresentStep::Shown => Some(true),
                    PresentStep::Unconfirmed if NEXT.load(Ordering::Relaxed) == q.id => Some(true),
                    _ => None,
                };
                if let Some(at) = out {
                    crate::pacing::policy().scanned_out(q.id, clock_ns(at, crate::frame::monotonic_ns));
                }
                crate::pacing::policy().settled_on_screen(tells);
                pengvin_probe::emit!(Present {
                    id: q.id,
                    frame: 0,
                    step,
                    at: out.map_or(0, |at| clock_ns(at, pengvin_probe::raw_ns)),
                });
            }
        });
        if let Err(why) = spawned {
            DOWN.store(true, Ordering::Relaxed);
            tracing::warn!(%why, "the present-wait thread could not start: presents are not timed to the screen, and the timer alone paces them");
        }
    });
}

/// How a present settled and, shown, when it went out ([`went_out`]).
fn wait(q: &Queued) -> (PresentStep, Option<Instant>) {
    let Some(ctx) = CTX.get() else { return (PresentStep::Lost, None) };
    let Some(wait_for_present) = ctx.dev.wait_for_present_khr else { return (PresentStep::Lost, None) };
    loop {
        let g = GENERATION.read().unwrap_or_else(|e| e.into_inner());
        if *g != q.generation {
            return (PresentStep::Lost, None);
        }
        let res = {
            let _waiting = pengvin_probe::waiting(pengvin_probe::Wait::Shown, 0, 0);
            unsafe { wait_for_present(ctx.device, q.swapchain, q.id, SLICE.as_nanos() as u64) }
        };
        // Read under the same hold, once the present is shown (not between slices): the swapchain is not
        // retired while its records and refresh are read, nor presented to. Not for one late, whose reads tell
        // nothing: an acquire blocked under `presenting` would keep it from settling.
        let out = matches!(res, VK_SUCCESS | VK_SUBOPTIMAL_KHR)
            .then(|| {
                let _presenting = presenting();
                set_refresh(q.generation, if q.timing { read_refresh(ctx, q.swapchain) } else { None }, q.extent);
                first_pixel_out(ctx, q.swapchain, q.id, q.timed)
            })
            .flatten();
        drop(g);
        match res {
            VK_SUCCESS | VK_SUBOPTIMAL_KHR => return match out {
                Some(Record::Out(_)) => (PresentStep::Shown, went_out(out, q.at, Instant::now(), ahead())),
                Some(Record::NotOut) => (PresentStep::Unseen, None),
                None => (PresentStep::Unconfirmed, None),
            },
            VK_TIMEOUT if q.at.elapsed() < LATE => {}
            VK_TIMEOUT => return (PresentStep::Late, None),
            other => {
                static TOLD: AtomicBool = AtomicBool::new(false);
                if !TOLD.swap(true, Ordering::Relaxed) {
                    tracing::warn!(result = other, "vkWaitForPresentKHR failed: the present is settled lost (told once)");
                }
                return (PresentStep::Lost, None);
            }
        }
    }
}
