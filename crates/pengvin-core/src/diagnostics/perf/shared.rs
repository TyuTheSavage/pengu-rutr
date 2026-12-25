use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use super::{
    FrameGeneration, FrameStart, HdrMode, Phase, RayTracing, Settings, Subsystem, Upscaler,
};

pub const FRAMES: usize = 32768;
pub const GAUGES: usize = 16;
pub const SETTINGS_WORDS: usize = 4;
const MAGIC: u64 = 0x3146_5245_5056_5850;
const HEADER_BYTES: usize = 4096;
pub const BYTES: usize = HEADER_BYTES + FRAMES * 16;
const WAITING: u64 = 1 << 40;

pub const INPUT: u8 = 1;
pub const CONTROL: u8 = 2;
pub const MENU: u8 = 4;
pub const UNFOCUSED: u8 = 8;
pub const SCRIPT: u8 = 16;
pub const LOADING: u8 = 32;
pub const CUTSCENE: u8 = 64;
pub const BENCHMARK: u8 = 128;
pub const INPUT_BITS: u8 = INPUT | CONTROL | MENU | UNFOCUSED;
pub const SCRIPT_BITS: u8 = SCRIPT | LOADING | CUTSCENE;
const SETTINGS_IDS: u64 = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Gauge {
    VramUsed,
    VramTotal,
    GttUsed,
    GttTotal,
    Evicted,
    PagerBytes,
    PagerSkips,
    Draws,
    Frames,
    RefreshMhz,
}

#[repr(C)]
struct Header {
    magic: AtomicU64,
    head: AtomicU64,
    settings_sequence: AtomicU64,
    settings: [AtomicU64; SETTINGS_WORDS],
    gauges_sequence: AtomicU64,
    gauges: [AtomicU64; GAUGES],
    progress: [AtomicU64; 8],
    marks: AtomicU64,
    marked_at: AtomicU64,
    input: AtomicU8,
    script: AtomicU8,
    benchmark: AtomicU8,
}

#[repr(C)]
struct Slot {
    at: AtomicU64,
    word: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<Header>() <= HEADER_BYTES);

pub struct Shared {
    base: *mut u8,
    fd: OwnedFd,
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Drop for Shared {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.base.cast(), BYTES);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub at_ns: u64,
    pub latency_us: u32,
    pub held_us: u32,
    pub generated: u8,
    pub confirmed: u8,
    pub compiles: u8,
    pub links: u8,
    pub flags: u8,
    pub settings: u8,
}

impl Record {
    pub fn pack(&self) -> u64 {
        u64::from(self.latency_us.min(0xf_ffff))
            | u64::from((self.held_us / 32).min(0xfff)) << 20
            | u64::from(self.generated.min(15)) << 32
            | u64::from(self.confirmed.min(15)) << 36
            | u64::from(self.compiles.min(15)) << 40
            | u64::from(self.links.min(15)) << 44
            | u64::from(self.flags) << 48
            | u64::from(self.settings) << 56
    }

    pub fn unpack(at_ns: u64, word: u64) -> Self {
        Self {
            at_ns,
            latency_us: (word & 0xf_ffff) as u32,
            held_us: ((word >> 20) & 0xfff) as u32 * 32,
            generated: ((word >> 32) & 15) as u8,
            confirmed: ((word >> 36) & 15) as u8,
            compiles: ((word >> 40) & 15) as u8,
            links: ((word >> 44) & 15) as u8,
            flags: (word >> 48) as u8,
            settings: (word >> 56) as u8,
        }
    }

    pub fn phase(&self) -> Phase {
        phase(self.flags)
    }
}

pub fn phase(flags: u8) -> Phase {
    let has = |bit: u8| flags & bit != 0;
    if has(BENCHMARK) {
        Phase::Benchmark
    } else if has(UNFOCUSED) {
        Phase::Unfocused
    } else if !has(INPUT) {
        Phase::Startup
    } else if has(MENU) {
        Phase::Menu
    } else if !has(SCRIPT) {
        Phase::Unknown
    } else if has(LOADING) {
        Phase::Loading
    } else if has(CUTSCENE) {
        Phase::Cutscene
    } else if has(CONTROL) {
        Phase::Gameplay
    } else {
        Phase::Unknown
    }
}

pub fn settings_id(generation: u64) -> u8 {
    if generation == 0 {
        0
    } else {
        ((generation - 1) % SETTINGS_IDS + 1) as u8
    }
}

pub fn now_ns() -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time);
    }
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

fn map(fd: BorrowedFd<'_>) -> io::Result<*mut u8> {
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            BYTES,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd.as_raw_fd(),
            0,
        )
    };
    if base == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(base.cast())
}

impl Shared {
    pub fn create() -> io::Result<Self> {
        let fd = unsafe { libc::memfd_create(c"pengvin-performance".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        if unsafe { libc::ftruncate(fd.as_raw_fd(), BYTES as libc::off_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let base = map(fd.as_fd())?;
        let shared = Self { base, fd };
        shared.header().magic.store(MAGIC, Ordering::Release);
        Ok(shared)
    }

    pub fn open(fd: OwnedFd) -> io::Result<Self> {
        let mut status: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd.as_raw_fd(), &mut status) } != 0 {
            return Err(io::Error::last_os_error());
        }
        if status.st_size != BYTES as libc::off_t {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "performance history has another size",
            ));
        }
        let base = map(fd.as_fd())?;
        let shared = Self { base, fd };
        if shared.header().magic.load(Ordering::Acquire) != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "performance history has another layout",
            ));
        }
        Ok(shared)
    }

    pub fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    fn header(&self) -> &Header {
        unsafe { &*self.base.cast::<Header>() }
    }

    fn slot(&self, index: u64) -> &Slot {
        unsafe {
            &*self
                .base
                .add(HEADER_BYTES)
                .cast::<Slot>()
                .add(index as usize % FRAMES)
        }
    }

    pub fn push(&self, record: &Record) {
        let header = self.header();
        let head = header.head.load(Ordering::Relaxed);
        let slot = self.slot(head);
        slot.at.store(record.at_ns, Ordering::Release);
        slot.word.store(record.pack(), Ordering::Release);
        header.head.store(head + 1, Ordering::Release);
    }

    pub fn head(&self) -> u64 {
        self.header().head.load(Ordering::Acquire)
    }

    pub fn drain(&self, next: &mut u64, into: &mut Vec<Record>) -> u64 {
        let head = self.head();
        let mut lost = 0;
        if head.saturating_sub(*next) > FRAMES as u64 - 64 {
            let resume = head - (FRAMES as u64 - 64);
            lost = resume - *next;
            *next = resume;
        }
        let start = into.len();
        let first = *next;
        for index in first..head {
            let slot = self.slot(index);
            into.push(Record::unpack(
                slot.at.load(Ordering::Acquire),
                slot.word.load(Ordering::Acquire),
            ));
        }
        *next = head;
        let after = self.head();
        let overwritten = (after.saturating_sub(first))
            .saturating_sub(FRAMES as u64 - 1)
            .min(head - first);
        if overwritten != 0 {
            into.drain(start..start + overwritten as usize);
            lost += overwritten;
        }
        lost
    }

    pub fn set_settings(&self, settings: &Settings) -> u8 {
        let header = self.header();
        let sequence = header.settings_sequence.load(Ordering::Relaxed);
        header
            .settings_sequence
            .store(sequence + 1, Ordering::Release);
        for (slot, word) in header.settings.iter().zip(pack_settings(settings)) {
            slot.store(word, Ordering::Release);
        }
        header
            .settings_sequence
            .store(sequence + 2, Ordering::Release);
        settings_id((sequence + 2) / 2)
    }

    pub fn settings(&self) -> Option<(u64, Settings)> {
        let header = self.header();
        for _ in 0..8 {
            let before = header.settings_sequence.load(Ordering::Acquire);
            if before == 0 {
                return None;
            }
            if before % 2 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let words = std::array::from_fn(|index| header.settings[index].load(Ordering::Acquire));
            if header.settings_sequence.load(Ordering::Acquire) == before {
                return Some((before / 2, unpack_settings(words)));
            }
        }
        None
    }

    pub fn set_gauge(&self, gauge: Gauge, value: u64) {
        self.header().gauges[gauge as usize].store(value, Ordering::Relaxed);
    }

    pub fn publish_gauges(&self) {
        self.header()
            .gauges_sequence
            .fetch_add(1, Ordering::Release);
    }

    pub fn gauge(&self, gauge: Gauge) -> u64 {
        self.header().gauges[gauge as usize].load(Ordering::Relaxed)
    }

    pub fn gauges(&self) -> Option<[u64; GAUGES]> {
        let header = self.header();
        (header.gauges_sequence.load(Ordering::Acquire) != 0)
            .then(|| std::array::from_fn(|index| header.gauges[index].load(Ordering::Relaxed)))
    }

    pub fn step(&self, subsystem: Subsystem) {
        self.header().progress[subsystem as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn enter(&self, subsystem: Subsystem) {
        self.header().progress[subsystem as usize].fetch_add(WAITING, Ordering::Relaxed);
    }

    pub fn leave(&self, subsystem: Subsystem) {
        self.header().progress[subsystem as usize]
            .fetch_add(1u64.wrapping_sub(WAITING), Ordering::Relaxed);
    }

    pub fn progress(&self, subsystem: Subsystem) -> (u64, bool) {
        let word = self.header().progress[subsystem as usize].load(Ordering::Relaxed);
        (word & (WAITING - 1), word >= WAITING)
    }

    pub fn publish_input(&self, flags: u8) {
        self.header()
            .input
            .store(flags & INPUT_BITS, Ordering::Relaxed);
    }

    pub fn publish_script(&self, flags: u8) {
        self.header()
            .script
            .store(flags & SCRIPT_BITS, Ordering::Relaxed);
    }

    pub fn publish_benchmark(&self, running: bool) {
        self.header()
            .benchmark
            .store(u8::from(running), Ordering::Relaxed);
    }

    pub fn current(&self, frame: u8, script_since: bool) -> u8 {
        let header = self.header();
        let script = if script_since {
            header.script.load(Ordering::Relaxed)
        } else {
            frame & SCRIPT_BITS
        };
        let benchmark = if header.benchmark.load(Ordering::Relaxed) != 0 {
            BENCHMARK
        } else {
            0
        };
        header.input.load(Ordering::Relaxed) | script | benchmark
    }

    pub fn mark(&self, at_ns: u64) {
        let header = self.header();
        header.marked_at.store(at_ns, Ordering::Release);
        header.marks.fetch_add(1, Ordering::Release);
    }

    pub fn marks(&self) -> (u64, u64) {
        let header = self.header();
        let marks = header.marks.load(Ordering::Acquire);
        (marks, header.marked_at.load(Ordering::Acquire))
    }
}

fn pack_settings(settings: &Settings) -> [u64; SETTINGS_WORDS] {
    let flags = u64::from(settings.fullscreen)
        | u64::from(settings.vsync) << 1
        | u64::from(settings.motion_blur) << 2
        | u64::from(settings.depth_of_field) << 3;
    [
        u64::from(settings.output[0]) | u64::from(settings.output[1]) << 32,
        u64::from(settings.frame_limit_mhz) | u64::from(settings.lod_scale.to_bits()) << 32,
        u64::from(settings.grass_lod.to_bits())
            | (settings.upscaler as u64) << 32
            | u64::from(settings.upscaler_quality) << 40
            | (settings.frame_generation as u64) << 48
            | u64::from(settings.multiplier) << 56,
        settings.frame_start as u64
            | (settings.ray_tracing as u64) << 8
            | u64::from(settings.ray_traced_parts) << 16
            | u64::from(settings.anti_aliasing) << 24
            | u64::from(settings.texture_detail) << 32
            | u64::from(settings.small_objects) << 40
            | (settings.hdr as u64) << 48
            | flags << 56,
    ]
}

fn unpack_settings(words: [u64; SETTINGS_WORDS]) -> Settings {
    let byte = |word: u64, shift: u32| (word >> shift) as u8;
    let flags = byte(words[3], 56);
    Settings {
        output: [words[0] as u32, (words[0] >> 32) as u32],
        fullscreen: flags & 1 != 0,
        vsync: flags & 2 != 0,
        hdr: match byte(words[3], 48) {
            1 => HdrMode::Off,
            2 => HdrMode::On,
            _ => HdrMode::Auto,
        },
        frame_limit_mhz: words[1] as u32,
        upscaler: match byte(words[2], 32) {
            1 => Upscaler::Dlss,
            2 => Upscaler::Fsr3,
            3 => Upscaler::Fsr4,
            4 => Upscaler::Xess,
            5 => Upscaler::BuiltIn,
            _ => Upscaler::Native,
        },
        upscaler_quality: byte(words[2], 40),
        frame_generation: match byte(words[2], 48) {
            1 => FrameGeneration::Fsr,
            2 => FrameGeneration::DlssLite,
            3 => FrameGeneration::DlssFull,
            4 => FrameGeneration::Xefg,
            5 => FrameGeneration::ApexNr,
            _ => FrameGeneration::Off,
        },
        multiplier: byte(words[2], 56),
        frame_start: match byte(words[3], 0) {
            0 => FrameStart::Off,
            2 => FrameStart::GpuTimed,
            3 => FrameStart::GpuWait,
            4 => FrameStart::AntiLag,
            _ => FrameStart::PresentTimed,
        },
        ray_tracing: match byte(words[3], 8) {
            1 => RayTracing::Off,
            2 => RayTracing::Custom,
            _ => RayTracing::On,
        },
        ray_traced_parts: byte(words[3], 16),
        anti_aliasing: byte(words[3], 24),
        texture_detail: byte(words[3], 32),
        small_objects: byte(words[3], 40),
        lod_scale: f32::from_bits((words[1] >> 32) as u32),
        grass_lod: f32::from_bits(words[2] as u32),
        motion_blur: flags & 4 != 0,
        depth_of_field: flags & 8 != 0,
    }
}
