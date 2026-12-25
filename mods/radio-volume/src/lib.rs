//! The volume line on the car's and the headphones' radio wheel, as the title shows it on a radio in
//! the world, and the volume it sets heard in the car and on the headphones.
//!
//! The title's radio script fills the wheel with one function of its main program. That function
//! keeps in its first local whether the wheel's source is a radio in the world (the source's kind,
//! +0x10: 0 headphones, 1 vehicle, 2 world), then creates an empty text
//! (`HUD::_CREATE_EMPTY_LOCALIZED_TEXT`) and, only when that local is set, fills the volume label and
//! the VOLUME prompt; the press handler and `AUDIO::_SET_ENTITY_RADIO_VOLUME` follow from them. A
//! hook on that native sets the local for headphones and vehicles when the native is called by that
//! very instruction: the title's code does the rest, on the player for the headphones and on the
//! vehicle for the car.
//!
//! The script VM: the current script thread is the title's TLS +0x1478; its frame (+0x48) holds the
//! program counter of the native call (+0x0, written before the call), the program (+0x8), the
//! arguments (+0x10) and the locals (+0x18). The function's first argument holds the source at +0x28.
//!
//! The title mixes a radio through two channels of its emitter: one heard from outside, which the
//! radio's volume reaches through its sound profile, and one heard inside, from the car's seat or
//! the headphones, which the volume never reaches. A radio in the world has only the first; its
//! profile turns the volume into 2 dB at 0 up to 12 dB at 1. Every frame the emitter's update
//! (`A`) asks its class (vtable +0xb0) to set the inside channel's level, in dB, from its share of
//! the mix; the car's and the headphones' class does so by jumping to the title's level setter. A
//! hook on that setter adds the world radio's change in level to the inside channel when the call
//! comes from there, counted from MEDIUM, where a car's radio starts: MEDIUM sounds as the title
//! plays it. The emitter is `rdi` there, and its volume is at +0x39c.
//!
//! The title never sets the headphones' volume, which then reads 0 and shows as LOW. Every few
//! frames, while it reads 0, the mod sets it to MEDIUM through the native, as the wheel would.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use pengvin_mod::hooks::{Memory, Regs};
use pengvin_mod::native_watch::NativeWatchDesc;
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};

/// `HUD::_CREATE_EMPTY_LOCALIZED_TEXT`.
const CREATE_EMPTY_LOCALIZED_TEXT: u64 = 0xf6a7_0862_450d_627c;

const TLS_SCRIPT_THREAD: usize = 0x1478;
const THREAD_FRAME: usize = 0x48;
const FRAME_PC: usize = 0x0;
const FRAME_PROGRAM: usize = 0x8;
const FRAME_ARGS: usize = 0x10;
const FRAME_LOCALS: usize = 0x18;
const ARG_SOURCE: usize = 0x28;
const SOURCE_KIND: usize = 0x10;
const HEADPHONES: u32 = 0;
const VEHICLE: u32 = 1;

/// The function's code in the program, from its entry to the test of its first local, as the title
/// 1.0.2.1 has it (its bytecode is encoded); the native call is at `CALL`.
const CODE_AT: usize = 0x12_da07;
const CALL: usize = 0x12_da1d;
const CODE: [u8; 40] = [
    0x37, 0xab, 0x94, 0x03, 0x8b, 0x25, 0x68, 0x40, 0xe0, 0x4f, 0x21, 0xc9, 0xb8, 0x65, 0xb7, 0x8c,
    0x1a, 0x90, 0x24, 0x0a, 0xf4, 0x10, 0x1f, 0xcd, 0xd5, 0x3c, 0x8e, 0x99, 0xc1, 0xb5, 0x18, 0x1b,
    0x19, 0xb7, 0xe3, 0x21, 0x21, 0x94, 0xa7, 0xb6,
];

/// The title's setter of a channel's level (`rcx` the channel, `xmm1` its level in dB), and its
/// first instructions: `vmovd eax, xmm1; and eax, 0x7fffffff`.
const LEVEL_SETTER: usize = 0x4e6_3040;
const LEVEL_SETTER_HEAD: [u8; 9] = [0xc5, 0xf9, 0x7e, 0xc8, 0x25, 0xff, 0xff, 0xff, 0x7f];
/// In the emitter's update `A`: `mov rax, [rdi]; mov rcx, rdi; vmovaps xmm1, xmm6;
/// call [rax + 0xb0]`, the class's setting of the inside channel. The setter, entered by the
/// class's jump, returns where that call does.
const INSIDE_CALL: usize = 0x42_b9a1;
const INSIDE_CALL_CODE: [u8; 16] = [
    0x48, 0x8b, 0x07, 0x48, 0x89, 0xf9, 0xc5, 0xf8, 0x28, 0xce, 0xff, 0x90, 0xb0, 0x00, 0x00, 0x00,
];
const INSIDE_RETURN: usize = INSIDE_CALL + INSIDE_CALL_CODE.len();
const EMITTER_VOLUME: usize = 0x39c;

const PLAYER_PED_ID: u64 = 0x6471_f11f_f69d_8a77;
const GET_ENTITY_RADIO_LOUDNESS: u64 = 0x93d7_d93c_9651_8e53;
const SET_ENTITY_RADIO_VOLUME: u64 = 0x3abe_57d5_95f9_ad3f;
/// How often, in frames, the headphones' volume is looked at.
const HEADPHONES_EVERY: u32 = 30;

/// The volumes the wheel sets.
const LOW: f32 = 0.25;
const MEDIUM: f32 = 0.75;
/// What a world radio's profile adds to its level per unit of volume.
const DB_PER_VOLUME: f32 = 10.0;

/// What the inside channel of a radio at `volume` gains over the title's, in dB. A volume never
/// set, 0, is MEDIUM's.
fn inside_gain(volume: f32) -> f32 {
    if volume <= 0.0 {
        return 0.0;
    }
    DB_PER_VOLUME * (volume.clamp(LOW, 1.0) - MEDIUM)
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static MEMORY: OnceLock<Memory> = OnceLock::new();

/// `size_of::<T>()` bytes at `at`, as `read` finds them.
fn read<T: Copy + Default>(read: &impl Fn(usize, &mut [u8]) -> bool, at: usize) -> Option<T> {
    let mut value = T::default();
    // SAFETY: `value` is plain data of `size_of::<T>()` bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut((&raw mut value).cast::<u8>(), size_of::<T>()) };
    read(at, bytes).then_some(value)
}

/// The first local of the wheel's function, when `thread` is in its native call and the wheel's
/// source is the headphones or a vehicle; `get` reads the title's memory.
fn local_to_set(get: &impl Fn(usize, &mut [u8]) -> bool, thread: usize) -> Option<usize> {
    let frame = read::<usize>(get, thread.wrapping_add(THREAD_FRAME)).filter(|&f| f != 0)?;
    let program = read::<usize>(get, frame.wrapping_add(FRAME_PROGRAM)).filter(|&p| p != 0)?;
    if read::<usize>(get, frame.wrapping_add(FRAME_PC))? != program.wrapping_add(CALL) {
        return None;
    }
    let mut code = [0u8; CODE.len()];
    if !get(program.wrapping_add(CODE_AT), &mut code) || code != CODE {
        return None;
    }
    let args = read::<usize>(get, frame.wrapping_add(FRAME_ARGS))?;
    let first = read::<usize>(get, args)?;
    let source = read::<usize>(get, first.wrapping_add(ARG_SOURCE)).filter(|&s| s != 0)?;
    let kind = read::<u32>(get, source.wrapping_add(SOURCE_KIND))?;
    if kind != HEADPHONES && kind != VEHICLE {
        return None;
    }
    read::<usize>(get, frame.wrapping_add(FRAME_LOCALS)).filter(|&l| l != 0)
}

unsafe extern "C" fn create_empty_text_pre(
    _user: usize,
    _hash: u64,
    _args: *const u64,
    _argc: u32,
    _results: *mut u64,
) -> bool {
    if let Some(memory) = MEMORY.get() {
        let get = |at: usize, out: &mut [u8]| memory.read(at, out);
        let block = memory.title_tls_block();
        if block != 0
            && let Some(thread) =
                read::<usize>(&get, block.wrapping_add(TLS_SCRIPT_THREAD)).filter(|&t| t != 0)
            && let Some(local) = local_to_set(&get, thread)
        {
            // SAFETY: the local the title's function tests next, a script value of 8 bytes.
            unsafe { memory.write(local, &1u64.to_le_bytes()) };
        }
    }
    false
}

/// Before the level setter: raises or lowers the inside channel of the car's or the headphones'
/// radio by its volume.
unsafe extern "C" fn set_level_before(_: usize, regs: *mut Regs) {
    // SAFETY: the host passes this thread's saved frame.
    let regs = unsafe { &mut *regs };
    let base = BASE.load(Ordering::Relaxed);
    if regs.ret as usize != base.wrapping_add(INSIDE_RETURN) {
        return;
    }
    let Some(memory) = MEMORY.get() else { return };
    let emitter = regs.rdi as usize;
    let get = |at: usize, out: &mut [u8]| memory.read(at, out);
    if let Some(volume) = read::<f32>(&get, emitter.wrapping_add(EMITTER_VOLUME)) {
        regs.set_xmm_f32(1, regs.xmm_f32(1) + inside_gain(volume));
    }
}

struct RadioVolume {
    host: Host,
    watch: AtomicU64,
}

impl NativeMod for RadioVolume {
    fn init(host: Host) -> Result<Self, String> {
        let base = host.title_base();
        let mut setter = [0u8; LEVEL_SETTER_HEAD.len()];
        let mut inside = [0u8; INSIDE_CALL_CODE.len()];
        let size = host.title_image_size() as usize;
        if base == 0
            || [LEVEL_SETTER, INSIDE_CALL]
                .iter()
                .any(|&at| at + 16 > size)
            || !host.memory().read(base + LEVEL_SETTER, &mut setter)
            || !host.memory().read(base + INSIDE_CALL, &mut inside)
            || setter != LEVEL_SETTER_HEAD
            || inside != INSIDE_CALL_CODE
        {
            return Err("the title's bytes differ".to_owned());
        }
        BASE.store(base, Ordering::Relaxed);
        let _ = MEMORY.set(host.memory());
        let api = host.raw().native_watch;
        let desc = NativeWatchDesc {
            size: NativeWatchDesc::SIZE_V1_6,
            hash: CREATE_EMPTY_LOCALIZED_TEXT,
            pre: Some(create_empty_text_pre),
            post: None,
            user: 0,
        };
        // SAFETY: `desc` is a valid v1.6 watch request and `create_empty_text_pre` lives until
        // unwatched in `shutdown`.
        let watch = unsafe { (api.watch)(api.ctx, &desc) };
        if watch == 0 {
            return Err("the native could not be watched".to_owned());
        }
        // SAFETY: called from the mod's entry, before the title runs; the head is whole
        // instructions of the setter's entry, none relative, and the callback lives as long as the
        // process.
        let staged = unsafe {
            host.hooks().stage_entry(
                base + LEVEL_SETTER,
                &LEVEL_SETTER_HEAD,
                Some(set_level_before),
                None,
                0,
                None,
            )
        };
        if !staged {
            // SAFETY: `watch` was returned by `api.watch` above and is not called from inside its
            // callback.
            unsafe { (api.unwatch)(api.ctx, watch) };
            return Err("the level setter could not be hooked".to_owned());
        }
        host.log(
            LogLevel::Info,
            "on the car's and the headphones' radio wheel and in their sound",
        );
        Ok(Self {
            host,
            watch: AtomicU64::new(watch),
        })
    }

    fn shutdown(&self) {
        let watch = self.watch.swap(0, Ordering::Relaxed);
        if watch != 0 {
            let api = self.host.raw().native_watch;
            // SAFETY: `watch` was returned by `api.watch` and `shutdown` runs outside the watch's
            // callback.
            unsafe { (api.unwatch)(api.ctx, watch) };
        }
    }

    fn tick(&self, frame: u32, _: f64, player_ready: bool) {
        if !player_ready || !frame.is_multiple_of(HEADPHONES_EVERY) {
            return;
        }
        let natives = self.host.natives();
        // SAFETY: `tick` runs on the script thread; the natives take the player's two cells and,
        // for the volume, a float and a flag.
        unsafe {
            let Some([lo, hi]) = natives
                .call::<2>(PLAYER_PED_ID, &[])
                .filter(|&[lo, hi]| lo | hi != 0)
            else {
                return;
            };
            let volume = natives.call::<1>(GET_ENTITY_RADIO_LOUDNESS, &[lo, hi]);
            if volume.is_some_and(|[v]| f32::from_bits(v as u32) <= 0.0) {
                natives.call_void(
                    SET_ENTITY_RADIO_VOLUME,
                    &[lo, hi, u64::from(MEDIUM.to_bits()), 0],
                );
            }
        }
    }
}

declare_mod!(RadioVolume);
