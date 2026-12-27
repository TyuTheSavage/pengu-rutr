#![allow(clippy::undocumented_unsafe_blocks)]

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use libc::{c_int, siginfo_t, ucontext_t};

use crate::thread::collect::{self, Registers};
use crate::{clock, fault};

const MAGIC: u32 = 0x5243_5650;
const VERSION: u32 = 9;
const PR_SET_PTRACER: c_int = 0x5961_6d61;
const PAGE_FAULT: i64 = 14;
const ASKED: u32 = 1;
const ANSWERED: u32 = 2;
const CLAIMED: i32 = -1;

pub const EVENTS: usize = 8;
pub const SLOTS: usize = 768;
pub const IMAGES: usize = 96;
pub const PANICS: usize = 4;
pub const WAITS: usize = 32;
pub const HOLDS: usize = 16 * 1024;
pub const PATH: usize = 512;
pub const PLACE: usize = 256;
pub const UNSENT: usize = 768;
pub const NAME: usize = 16;
pub const STACK: usize = 32 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Stage {
    #[default]
    Starting = 0,
    Running = 1,
    Suspending = 2,
    Exiting = 3,
    SavePending = 4,
    RelaunchFailed = 5,
    Interrupted = 6,
}

impl Stage {
    fn of(value: u32) -> Self {
        match value {
            1 => Self::Running,
            2 => Self::Suspending,
            3 => Self::Exiting,
            4 => Self::SavePending,
            5 => Self::RelaunchFailed,
            6 => Self::Interrupted,
            _ => Self::Starting,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Source {
    Signal = 1,
    Exception = 2,
    Panic = 3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Operation {
    #[default]
    None = 0,
    Read = 1,
    Write = 2,
    Execute = 3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Watchdog {
    #[default]
    None = 0,
    Frames = 1,
    GpuWait = 2,
}

#[repr(C)]
struct Bytes<const N: usize> {
    len: AtomicU32,
    bytes: UnsafeCell<[u8; N]>,
}

impl<const N: usize> Bytes<N> {
    fn put(&self, bytes: &[u8]) {
        let len = bytes.len().min(N);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.bytes.get().cast::<u8>(), len)
        };
        self.len.store(len as u32, Ordering::Release);
    }

    fn get(&self) -> Vec<u8> {
        let len = (self.len.load(Ordering::Acquire) as usize).min(N);
        let mut out = vec![0u8; len];
        unsafe {
            std::ptr::copy_nonoverlapping(self.bytes.get().cast::<u8>(), out.as_mut_ptr(), len)
        };
        out
    }
}

#[repr(C)]
struct Event {
    ready: AtomicU32,
    served: AtomicU32,
    source: AtomicU32,
    stage: AtomicU32,
    tid: AtomicI32,
    signal: AtomicI32,
    si_code: AtomicI32,
    code: AtomicU32,
    operation: AtomicU32,
    watchdog: AtomicU32,
    context: AtomicU32,
    kept: AtomicU32,
    at_ms: AtomicU64,
    address: AtomicU64,
    flags: AtomicU64,
    registers: [AtomicU64; 17],
}

#[repr(C)]
struct Panic {
    sequence: AtomicU32,
    stage: AtomicU32,
    tid: AtomicI32,
    context: AtomicU32,
    at_ms: AtomicU64,
    stack_base: AtomicU64,
    registers: [AtomicU64; 17],
    name: Bytes<NAME>,
    place: Bytes<PLACE>,
    stack: Bytes<STACK>,
}

#[repr(C)]
struct Slot {
    tid: AtomicI32,
    generation: AtomicU32,
    registers: [AtomicU64; 17],
}

#[repr(C)]
struct Image {
    base: AtomicU64,
    path: Bytes<PATH>,
}

#[repr(C)]
struct Poll {
    tid: AtomicI32,
    address: AtomicU64,
    target: AtomicU64,
    value: AtomicU64,
    submitted: AtomicU64,
}

#[repr(C)]
struct Unsent {
    address: AtomicU64,
    target: AtomicU64,
    told: Bytes<UNSENT>,
}

#[repr(C)]
struct Wait {
    tid: AtomicI32,
    programs: [AtomicU32; 4],
    since_ms: AtomicU64,
}

#[repr(C)]
struct Hold {
    turn: AtomicU64,
    start: AtomicU64,
    len: AtomicU64,
    at_ms: AtomicU64,
}

#[repr(C)]
struct Shared {
    magic: AtomicU32,
    version: AtomicU32,
    supervisor: AtomicI32,
    title: AtomicI32,
    listening: AtomicU32,
    patience_ms: AtomicU32,
    observe_since: AtomicU64,
    first_frame: AtomicU64,
    stage: AtomicU32,
    mod_faults: AtomicU32,
    mod_archives: AtomicU32,
    claimed: AtomicU32,
    published: AtomicU32,
    generation: AtomicU32,
    released: AtomicU32,
    slots_claimed: AtomicU32,
    answered: AtomicU32,
    images: AtomicU32,
    stack_owner: AtomicU32,
    armed: AtomicU32,
    panics: AtomicU32,
    overdue: AtomicU32,
    stack_base: AtomicU64,
    stack: Bytes<STACK>,
    events: [Event; EVENTS],
    panic: [Panic; PANICS],
    slots: [Slot; SLOTS],
    image: [Image; IMAGES],
    poll: Poll,
    unsent: Unsent,
    waits: [Wait; WAITS],
    held: AtomicU64,
    holds: [Hold; HOLDS],
}

fn size() -> usize {
    size_of::<Shared>().next_multiple_of(4096)
}

fn wake(word: &AtomicU32) {
    unsafe { libc::syscall(libc::SYS_futex, word.as_ptr(), libc::FUTEX_WAKE, i32::MAX) };
}

fn wait(word: &AtomicU32, expected: u32, span: Duration) {
    let span = clock::timespec(span);
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAIT,
            expected,
            &span as *const libc::timespec,
        )
    };
}

fn until(word: &AtomicU32, span: Duration, done: impl Fn(u32) -> bool) -> u32 {
    let deadline = clock::monotonic().saturating_add(span);
    loop {
        let seen = word.load(Ordering::Acquire);
        let now = clock::monotonic();
        if done(seen) || now >= deadline {
            return seen;
        }
        wait(word, seen, deadline.saturating_sub(now));
    }
}

fn store(cells: &[AtomicU64; 17], registers: &Registers) {
    for (cell, &word) in cells
        .iter()
        .zip(registers.gpr.iter().chain([&registers.rip]))
    {
        cell.store(word, Ordering::Relaxed);
    }
}

fn millis(at: Duration) -> u64 {
    at.as_millis().min(u128::from(u64::MAX)) as u64
}

fn load(cells: &[AtomicU64; 17]) -> Registers {
    Registers {
        gpr: std::array::from_fn(|i| cells[i].load(Ordering::Relaxed)),
        rip: cells[16].load(Ordering::Relaxed),
    }
}

fn map(fd: RawFd) -> std::io::Result<*mut Shared> {
    let at = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size(),
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if at == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }
    Ok(at.cast())
}

static SHARED: AtomicPtr<Shared> = AtomicPtr::new(std::ptr::null_mut());

fn shared() -> Option<&'static Shared> {
    unsafe { SHARED.load(Ordering::Acquire).as_ref() }
}

pub fn install(fd: RawFd) -> Result<(), String> {
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut stat) } != 0 || (stat.st_size as usize) < size() {
        return Err("the crash channel is not the size this build shares".into());
    }
    let at = map(fd).map_err(|error| format!("mapping the crash channel: {error}"))?;
    let shared = unsafe { &*at };
    if shared.magic.load(Ordering::Acquire) != MAGIC
        || shared.version.load(Ordering::Acquire) != VERSION
    {
        unsafe { libc::munmap(at.cast(), size()) };
        return Err("the crash channel is from another build".into());
    }
    shared
        .stage
        .store(Stage::Starting as u32, Ordering::Release);
    shared
        .title
        .store(std::process::id() as i32, Ordering::Release);
    unsafe {
        libc::prctl(
            PR_SET_PTRACER,
            shared.supervisor.load(Ordering::Acquire) as libc::c_ulong,
            0,
            0,
            0,
        )
    };
    SHARED.store(at, Ordering::Release);
    collect::install()?;
    shared.armed.store(1, Ordering::Release);
    Ok(())
}

pub fn presented() {
    if let Some(shared) = shared()
        && shared.observe_since.load(Ordering::Relaxed) != 0
    {
        shared
            .first_frame
            .store(millis(clock::monotonic()), Ordering::Release);
    }
}

pub fn polled(address: u64, target: u64, value: u64, submitted: u64) {
    if let Some(shared) = shared() {
        let poll = &shared.poll;
        poll.address.store(address, Ordering::Relaxed);
        poll.target.store(target, Ordering::Relaxed);
        poll.value.store(value, Ordering::Relaxed);
        poll.submitted.store(submitted, Ordering::Relaxed);
        poll.tid.store(crate::wait::thread_id() as i32, Ordering::Release);
    }
}

pub fn ahead_of_sent() -> Option<(u64, u64)> {
    let poll = &shared()?.poll;
    let target = poll.target.load(Ordering::Relaxed);
    (poll.tid.load(Ordering::Acquire) > 0 && target > poll.submitted.load(Ordering::Relaxed))
        .then(|| (poll.address.load(Ordering::Relaxed), target))
}

pub fn unsent(address: u64, target: u64, told: &str) {
    if let Some(shared) = shared() {
        let unsent = &shared.unsent;
        unsent.target.store(0, Ordering::Release);
        unsent.address.store(address, Ordering::Relaxed);
        unsent.told.put(told.as_bytes());
        unsent.target.store(target, Ordering::Release);
    }
}

const GIVEN_BACK: u64 = 1 << 63;

fn hold(start: usize, len: usize, back: u64) {
    if let Some(shared) = shared() {
        let turn = shared.held.fetch_add(1, Ordering::Relaxed);
        let hold = &shared.holds[turn as usize % HOLDS];
        hold.turn.store(0, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        hold.start.store(start as u64, Ordering::Relaxed);
        hold.len.store(len as u64 | back, Ordering::Relaxed);
        hold.at_ms
            .store(millis(clock::monotonic()), Ordering::Relaxed);
        hold.turn.store(turn + 1, Ordering::Release);
    }
}

pub fn handed_out(start: usize, len: usize) {
    hold(start, len, 0);
}

pub fn given_back(start: usize, len: usize) {
    hold(start, len, GIVEN_BACK);
}

pub(crate) struct Waiting(&'static Wait);

pub(crate) fn waiting(programs: [u32; 4]) -> Option<Waiting> {
    let wait = shared()?.waits.iter().find(|wait| {
        wait.tid
            .compare_exchange(0, CLAIMED, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    })?;
    for (slot, program) in wait.programs.iter().zip(programs) {
        slot.store(program, Ordering::Relaxed);
    }
    wait.since_ms
        .store(millis(clock::monotonic()), Ordering::Relaxed);
    wait.tid
        .store(crate::wait::thread_id() as i32, Ordering::Release);
    Some(Waiting(wait))
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.tid.store(0, Ordering::Release);
    }
}

pub fn stage(stage: Stage) {
    if let Some(shared) = shared() {
        shared.stage.fetch_max(stage as u32, Ordering::Release);
    }
}

pub fn overdue() {
    let Some(shared) = shared() else {
        return;
    };
    shared.overdue.store(ASKED, Ordering::Release);
    shared.published.fetch_add(1, Ordering::AcqRel);
    wake(&shared.published);
    if shared.listening.load(Ordering::Acquire) == 0 {
        return;
    }
    let patience = Duration::from_millis(u64::from(shared.patience_ms.load(Ordering::Relaxed)));
    until(&shared.overdue, patience, |overdue| overdue != ASKED);
}

pub fn image(base: u64, path: &[u8]) {
    let Some(shared) = shared() else {
        return;
    };
    if path.is_empty() || path.len() > PATH {
        return;
    }
    let index = shared.images.fetch_add(1, Ordering::AcqRel) as usize;
    if let Some(image) = shared.image.get(index) {
        image.base.store(base, Ordering::Relaxed);
        image.path.put(path);
    }
}

pub fn mod_fault() {
    if let Some(shared) = shared() {
        shared.mod_faults.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn mod_archive() {
    if let Some(shared) = shared() {
        shared.mod_archives.store(1, Ordering::Release);
    }
}

fn claim(shared: &'static Shared, source: Source) -> Option<(u32, &'static Event)> {
    let index = shared.claimed.fetch_add(1, Ordering::AcqRel);
    let event = shared.events.get(index as usize)?;
    event.source.store(source as u32, Ordering::Relaxed);
    event
        .stage
        .store(shared.stage.load(Ordering::Acquire), Ordering::Relaxed);
    event.tid.store(crate::sys::tid() as i32, Ordering::Relaxed);
    event
        .at_ms
        .store(millis(clock::monotonic()), Ordering::Relaxed);
    Some((index, event))
}

fn saved(stack: &Bytes<STACK>, from: u64) -> u64 {
    let out = stack.bytes.get().cast::<u8>();
    let from = from & !15;
    let (start, mut at) = (from as usize, from as usize);
    let end = start.checked_add(STACK).unwrap_or(start);
    while at < end {
        let next = ((at / 4096 + 1) * 4096).min(end);
        let chunk = unsafe { std::slice::from_raw_parts_mut(out.add(at - start), next - at) };
        if !fault::read(at, chunk) {
            break;
        }
        at = next;
    }
    stack.len.store((at - start) as u32, Ordering::Release);
    from
}

fn keep(shared: &Shared, index: u32, event: &Event, from: u64) {
    if shared
        .stack_owner
        .compare_exchange(0, index + 1, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    shared
        .stack_base
        .store(saved(&shared.stack, from), Ordering::Relaxed);
    event.kept.store(1, Ordering::Relaxed);
}

fn announce(shared: &Shared, event: &Event) {
    event.ready.store(1, Ordering::Release);
    shared.published.fetch_add(1, Ordering::AcqRel);
    wake(&shared.published);
    if shared.listening.load(Ordering::Acquire) == 0 {
        return;
    }
    let patience = Duration::from_millis(u64::from(shared.patience_ms.load(Ordering::Relaxed)));
    until(&event.served, patience, |served| served != 0);
}

pub(crate) fn signalled(sig: c_int, info: &siginfo_t, uc: &ucontext_t) {
    let Some(shared) = shared() else {
        return;
    };
    let Some((index, event)) = claim(shared, Source::Signal) else {
        return;
    };
    let registers = Registers::from_context(uc);
    let gregs = &uc.uc_mcontext.gregs;
    let synchronous = fault::SIGNALS.contains(&sig) && info.si_code > 0;
    let paged =
        synchronous && sig == libc::SIGSEGV && gregs[libc::REG_TRAPNO as usize] == PAGE_FAULT;
    let operation = match gregs[libc::REG_ERR as usize] {
        _ if !paged => Operation::None,
        error if error & 0x10 != 0 => Operation::Execute,
        error if error & 0x2 != 0 => Operation::Write,
        _ => Operation::Read,
    };
    event.signal.store(sig, Ordering::Relaxed);
    event.si_code.store(info.si_code, Ordering::Relaxed);
    event.operation.store(operation as u32, Ordering::Relaxed);
    event.address.store(
        if synchronous {
            (unsafe { info.si_addr() }) as u64
        } else {
            0
        },
        Ordering::Relaxed,
    );
    event
        .flags
        .store(gregs[libc::REG_EFL as usize] as u64, Ordering::Relaxed);
    store(&event.registers, &registers);
    event.context.store(1, Ordering::Relaxed);
    keep(shared, index, event, registers.rsp());
    announce(shared, event);
}

pub struct Thrown<'a> {
    pub code: u32,
    pub operation: Operation,
    pub address: u64,
    pub watchdog: Watchdog,
    pub gpr: &'a [u64; 16],
    pub rip: u64,
    pub flags: u64,
}

pub fn exception(thrown: &Thrown<'_>) {
    let Some(shared) = shared() else {
        return;
    };
    let Some((index, event)) = claim(shared, Source::Exception) else {
        return;
    };
    let registers = Registers {
        gpr: *thrown.gpr,
        rip: thrown.rip,
    };
    event.code.store(thrown.code, Ordering::Relaxed);
    event
        .operation
        .store(thrown.operation as u32, Ordering::Relaxed);
    event
        .watchdog
        .store(thrown.watchdog as u32, Ordering::Relaxed);
    event.address.store(thrown.address, Ordering::Relaxed);
    event.flags.store(thrown.flags, Ordering::Relaxed);
    store(&event.registers, &registers);
    event.context.store(1, Ordering::Relaxed);
    keep(shared, index, event, registers.rsp());
    announce(shared, event);
}

pub fn panicked(place: &str) {
    let Some(shared) = shared() else {
        return;
    };
    let sequence = shared
        .panics
        .fetch_add(1, Ordering::AcqRel)
        .wrapping_add(1)
        .max(1);
    let panic = &shared.panic[(sequence as usize - 1) % PANICS];
    panic.sequence.store(0, Ordering::Release);
    panic
        .stage
        .store(shared.stage.load(Ordering::Acquire), Ordering::Relaxed);
    panic.tid.store(crate::sys::tid() as i32, Ordering::Relaxed);
    panic
        .at_ms
        .store(millis(clock::monotonic()), Ordering::Relaxed);
    let mut name = [0u8; NAME];
    unsafe { libc::prctl(libc::PR_GET_NAME, name.as_mut_ptr()) };
    let named = name.iter().position(|&byte| byte == 0).unwrap_or(NAME);
    panic.name.put(&name[..named]);
    panic.place.put(place.as_bytes());
    let mut context: ucontext_t = unsafe { std::mem::zeroed() };
    let known = unsafe { libc::getcontext(&mut context) } == 0;
    if known {
        let registers = Registers::from_context(&context);
        store(&panic.registers, &registers);
        panic
            .stack_base
            .store(saved(&panic.stack, registers.rsp()), Ordering::Relaxed);
    }
    panic.context.store(u32::from(known), Ordering::Relaxed);
    panic.sequence.store(sequence, Ordering::Release);
}

pub(crate) fn answer(info: &siginfo_t, uc: &ucontext_t) -> bool {
    let Some(shared) = shared() else {
        return false;
    };
    if info.si_code != libc::SI_QUEUE
        || unsafe { info.si_pid() } != shared.supervisor.load(Ordering::Acquire)
    {
        return false;
    }
    let generation = unsafe { info.si_value().sival_ptr } as u64 as u32;
    if generation == 0 || generation != shared.generation.load(Ordering::Acquire) {
        return true;
    }
    let index = shared.slots_claimed.fetch_add(1, Ordering::AcqRel) as usize;
    let Some(slot) = shared.slots.get(index) else {
        return true;
    };
    store(&slot.registers, &Registers::from_context(uc));
    slot.tid.store(crate::sys::tid() as i32, Ordering::Relaxed);
    slot.generation.store(generation, Ordering::Release);
    shared.answered.fetch_add(1, Ordering::AcqRel);
    wake(&shared.answered);
    let patience = Duration::from_millis(u64::from(shared.patience_ms.load(Ordering::Relaxed)));
    until(&shared.released, patience, |released| {
        released == generation
    });
    true
}

#[derive(Clone, Debug)]
pub struct Reported {
    pub source: Source,
    pub stage: Stage,
    pub tid: i32,
    pub signal: i32,
    pub si_code: i32,
    pub code: u32,
    pub operation: Operation,
    pub watchdog: Watchdog,
    pub address: u64,
    pub flags: u64,
    pub registers: Option<Registers>,
    pub at: Duration,
}

#[derive(Clone, Debug)]
pub struct Panicked {
    pub sequence: u32,
    pub stage: Stage,
    pub tid: i32,
    pub at: Duration,
    pub name: String,
    pub place: String,
    pub registers: Option<Registers>,
    pub stack: Vec<u8>,
}

impl Panicked {
    pub fn reported(&self) -> Reported {
        Reported {
            source: Source::Panic,
            stage: self.stage,
            tid: self.tid,
            signal: 0,
            si_code: 0,
            code: 0,
            operation: Operation::None,
            watchdog: Watchdog::None,
            address: 0,
            flags: 0,
            registers: self.registers,
            at: self.at,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Polled {
    pub tid: i32,
    pub address: u64,
    pub target: u64,
    pub value: u64,
    pub submitted: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub len: u64,
    pub given_back: bool,
    pub at: Duration,
}

#[derive(Clone, Copy, Debug)]
pub struct Waited {
    pub tid: i32,
    pub programs: [u32; 4],
    pub since: Duration,
}

pub struct Host {
    shared: *mut Shared,
    fd: OwnedFd,
}

unsafe impl Send for Host {}
unsafe impl Sync for Host {}

impl Host {
    pub fn create(patience: Duration) -> std::io::Result<Self> {
        let fd = unsafe { libc::memfd_create(c"pengvin-crash".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        if unsafe { libc::ftruncate(fd.as_raw_fd(), size() as libc::off_t) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let host = Self {
            shared: map(fd.as_raw_fd())?,
            fd,
        };
        let shared = host.shared();
        shared.version.store(VERSION, Ordering::Relaxed);
        shared
            .supervisor
            .store(std::process::id() as i32, Ordering::Relaxed);
        shared.patience_ms.store(
            patience.as_millis().min(u128::from(u32::MAX)) as u32,
            Ordering::Relaxed,
        );
        shared.listening.store(1, Ordering::Relaxed);
        shared.magic.store(MAGIC, Ordering::Release);
        Ok(host)
    }

    fn shared(&self) -> &Shared {
        unsafe { &*self.shared }
    }

    pub fn fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    pub fn observe_startup(&self) {
        self.shared()
            .observe_since
            .store(millis(clock::monotonic()), Ordering::Release);
    }

    pub fn first_frame_ms(&self) -> Option<u32> {
        let shared = self.shared();
        let since = shared.observe_since.load(Ordering::Acquire);
        let at = shared.first_frame.load(Ordering::Acquire);
        at.checked_sub(since)
            .filter(|_| since > 0)
            .and_then(|ms| u32::try_from(ms).ok())
    }

    pub fn polled(&self) -> Option<Polled> {
        let poll = &self.shared().poll;
        let tid = poll.tid.load(Ordering::Acquire);
        (tid > 0).then(|| Polled {
            tid,
            address: poll.address.load(Ordering::Relaxed),
            target: poll.target.load(Ordering::Relaxed),
            value: poll.value.load(Ordering::Relaxed),
            submitted: poll.submitted.load(Ordering::Relaxed),
        })
    }

    pub fn unsent(&self, polled: &Polled) -> Option<String> {
        let unsent = &self.shared().unsent;
        let same = unsent.target.load(Ordering::Acquire) == polled.target
            && unsent.address.load(Ordering::Relaxed) == polled.address;
        (same && polled.target > polled.submitted.max(polled.value))
            .then(|| String::from_utf8_lossy(&unsent.told.get()).into_owned())
    }

    pub fn waits(&self) -> Vec<Waited> {
        let now = millis(clock::monotonic());
        let waited = |wait: &Wait| {
            let tid = wait.tid.load(Ordering::Acquire);
            (tid > 0).then(|| Waited {
                tid,
                programs: std::array::from_fn(|k| wait.programs[k].load(Ordering::Relaxed)),
                since: Duration::from_millis(
                    now.saturating_sub(wait.since_ms.load(Ordering::Relaxed)),
                ),
            })
        };
        self.shared().waits.iter().filter_map(waited).collect()
    }

    pub fn holds(&self, at: u64) -> Vec<Held> {
        let shared = self.shared();
        let last = shared.held.load(Ordering::Acquire);
        let read = |turn: u64| {
            let hold = &shared.holds[turn as usize % HOLDS];
            let seen = hold.turn.load(Ordering::Acquire);
            let start = hold.start.load(Ordering::Relaxed);
            let len = hold.len.load(Ordering::Relaxed);
            let at_ms = hold.at_ms.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let whole = seen == turn + 1 && hold.turn.load(Ordering::Relaxed) == seen;
            let bytes = len & !GIVEN_BACK;
            (whole && at.wrapping_sub(start) < bytes).then(|| Held {
                len: bytes,
                given_back: len & GIVEN_BACK != 0,
                at: Duration::from_millis(at_ms),
            })
        };
        (last.saturating_sub(HOLDS as u64)..last)
            .rev()
            .filter_map(read)
            .collect()
    }

    pub fn title(&self) -> Option<i32> {
        Some(self.shared().title.load(Ordering::Acquire)).filter(|&pid| pid != 0)
    }

    pub fn stage(&self) -> Stage {
        Stage::of(self.shared().stage.load(Ordering::Acquire))
    }

    pub fn overdue(&self) -> bool {
        self.shared().overdue.load(Ordering::Acquire) == ASKED
    }

    pub fn answer_overdue(&self) {
        let shared = self.shared();
        shared.overdue.store(ANSWERED, Ordering::Release);
        wake(&shared.overdue);
    }

    pub fn mod_faults(&self) -> u32 {
        self.shared().mod_faults.load(Ordering::Relaxed)
    }

    pub fn mod_archives(&self) -> bool {
        self.shared().mod_archives.load(Ordering::Acquire) != 0
    }

    pub fn published(&self) -> u32 {
        self.shared().published.load(Ordering::Acquire)
    }

    pub fn wait(&self, seen: u32, span: Duration) -> u32 {
        until(&self.shared().published, span, |published| {
            published != seen
        })
    }

    pub fn claimed(&self) -> usize {
        (self.shared().claimed.load(Ordering::Acquire) as usize).min(EVENTS)
    }

    pub fn event(&self, index: usize) -> Option<Reported> {
        let event = self
            .shared()
            .events
            .get(index)
            .filter(|event| event.ready.load(Ordering::Acquire) != 0)?;
        let source = match event.source.load(Ordering::Relaxed) {
            1 => Source::Signal,
            2 => Source::Exception,
            _ => return None,
        };
        let operation = match event.operation.load(Ordering::Relaxed) {
            1 => Operation::Read,
            2 => Operation::Write,
            3 => Operation::Execute,
            _ => Operation::None,
        };
        let watchdog = match event.watchdog.load(Ordering::Relaxed) {
            1 => Watchdog::Frames,
            2 => Watchdog::GpuWait,
            _ => Watchdog::None,
        };
        Some(Reported {
            source,
            stage: Stage::of(event.stage.load(Ordering::Relaxed)),
            tid: event.tid.load(Ordering::Relaxed),
            signal: event.signal.load(Ordering::Relaxed),
            si_code: event.si_code.load(Ordering::Relaxed),
            code: event.code.load(Ordering::Relaxed),
            operation,
            watchdog,
            address: event.address.load(Ordering::Relaxed),
            flags: event.flags.load(Ordering::Relaxed),
            registers: (event.context.load(Ordering::Relaxed) != 0).then(|| load(&event.registers)),
            at: Duration::from_millis(event.at_ms.load(Ordering::Relaxed)),
        })
    }

    pub fn panics(&self) -> Vec<Panicked> {
        let read = |panic: &Panic| {
            let sequence = panic.sequence.load(Ordering::Acquire);
            if sequence == 0 {
                return None;
            }
            let registers =
                (panic.context.load(Ordering::Relaxed) != 0).then(|| load(&panic.registers));
            let skipped = registers.and_then(|registers| {
                let base = panic.stack_base.load(Ordering::Relaxed);
                usize::try_from(registers.rsp().checked_sub(base)?).ok()
            });
            let kept = panic.stack.get();
            let found = Panicked {
                sequence,
                stage: Stage::of(panic.stage.load(Ordering::Relaxed)),
                tid: panic.tid.load(Ordering::Relaxed),
                at: Duration::from_millis(panic.at_ms.load(Ordering::Relaxed)),
                name: String::from_utf8_lossy(&panic.name.get()).into_owned(),
                place: String::from_utf8_lossy(&panic.place.get()).into_owned(),
                registers,
                stack: skipped
                    .and_then(|skipped| kept.get(skipped..))
                    .unwrap_or_default()
                    .to_vec(),
            };
            (panic.sequence.load(Ordering::Acquire) == sequence).then_some(found)
        };
        let mut found: Vec<Panicked> = self.shared().panic.iter().filter_map(read).collect();
        found.sort_by_key(|panic| panic.sequence);
        found
    }

    pub fn serve(&self, index: usize) {
        if let Some(event) = self.shared().events.get(index) {
            event.served.store(1, Ordering::Release);
            wake(&event.served);
        }
    }

    pub fn stack(&self, index: usize) -> Option<(u64, Vec<u8>)> {
        let shared = self.shared();
        let kept = shared.events.get(index)?.kept.load(Ordering::Relaxed) != 0;
        (kept && shared.stack_owner.load(Ordering::Acquire) == index as u32 + 1).then(|| {
            (
                shared.stack_base.load(Ordering::Relaxed),
                shared.stack.get(),
            )
        })
    }

    pub fn images(&self) -> Vec<(u64, PathBuf)> {
        use std::os::unix::ffi::OsStringExt;
        let shared = self.shared();
        let count = (shared.images.load(Ordering::Acquire) as usize).min(IMAGES);
        shared.image[..count]
            .iter()
            .map(|image| (image.base.load(Ordering::Relaxed), image.path.get()))
            .filter(|(_, path)| !path.is_empty())
            .map(|(base, path)| (base, PathBuf::from(std::ffi::OsString::from_vec(path))))
            .collect()
    }

    pub fn snapshot(&self, tids: &[i32], span: Duration) -> Vec<(i32, Registers)> {
        let shared = self.shared();
        let pid = shared.title.load(Ordering::Acquire);
        if pid == 0 || shared.armed.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let generation = shared
            .generation
            .load(Ordering::Acquire)
            .wrapping_add(1)
            .max(1);
        shared.slots_claimed.store(0, Ordering::Release);
        shared.answered.store(0, Ordering::Release);
        shared.generation.store(generation, Ordering::Release);
        let signal = fault::collect_signal();
        let asked = tids
            .iter()
            .filter(|&&tid| collect::send(pid, tid, signal, u64::from(generation)).is_ok())
            .count() as u32;
        until(&shared.answered, span, |answered| answered >= asked);
        let claimed = (shared.slots_claimed.load(Ordering::Acquire) as usize).min(SLOTS);
        shared.slots[..claimed]
            .iter()
            .filter(|slot| slot.generation.load(Ordering::Acquire) == generation)
            .map(|slot| (slot.tid.load(Ordering::Relaxed), load(&slot.registers)))
            .collect()
    }

    pub fn release(&self) {
        let shared = self.shared();
        shared
            .released
            .store(shared.generation.load(Ordering::Acquire), Ordering::Release);
        wake(&shared.released);
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.shared().listening.store(0, Ordering::Release);
        self.release();
        self.answer_overdue();
        for index in 0..EVENTS {
            self.serve(index);
        }
        unsafe { libc::munmap(self.shared.cast::<c_void>(), size()) };
    }
}
