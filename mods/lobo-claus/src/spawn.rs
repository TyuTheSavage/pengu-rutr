//! Makes things, the way the title's own scripts do: the native starts a task, which is held until it hands over what
//! it made. What the native needs to know of that task differs for every script program, so each of the title's script
//! threads is looked at until one has it.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use pengvin_mod::{Host, LogLevel};

use crate::title::Vec3;

/// The build of the title that the addresses below belong to.
const BUILD: u32 = 0x6AF7_83D4;
/// The title's functions that hold a task and let it go. PengVIn's own spawner uses the same.
const PIN: usize = 0x381_A110;
const UNPIN: usize = 0x205_D410;
/// The type of the task that makes a thing, and the native that starts it.
const THING: (u64, u64) = (0x5A67_CA80_1EB4_3EC7, 0xB5D9_3148_0F97_5EE7);
/// The type of the task that makes a person: programs that know it can also ask for the files of clips.
const PERSON: u64 = 0x50C4_00F3_3D4A_0D55;
const PATIENCE: Duration = Duration::from_secs(30);
/// Without the player for this long, the title may be throwing its world away.
const ALONE: Duration = Duration::from_millis(400);

pub struct Order {
    pub model: u64,
    pub at: Vec3,
}

/// Files of clips that somebody waits for. Only some of the title's scripts can ask for them.
static CLIPS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static WAITING: AtomicBool = AtomicBool::new(false);

/// Has the title load a clip's file, soon.
pub fn load_clips(dictionary: u64) {
    let mut clips = CLIPS.lock().unwrap_or_else(PoisonError::into_inner);
    if !clips.contains(&dictionary) {
        clips.push(dictionary);
    }
    WAITING.store(true, Ordering::Release);
}

struct Making {
    order: Order,
    /// The title keeps the task's place in here, so it stays where it is.
    holder: Box<[u64; 4]>,
    thread: usize,
    since: Instant,
}

#[derive(Default)]
struct Work {
    orders: VecDeque<Order>,
    making: Option<Making>,
    /// When the player was last there, and whether the pause menu is open.
    seen: Option<Instant>,
    paused: bool,
    done: Vec<(u64, Result<[u64; 2], String>)>,
    /// The programs without the task's type, so that they are not searched on every frame. The number of one that has it
    /// is never kept: another program may be in its place by the next time, and a wrong number breaks the title's memory.
    without: HashSet<(u64, u64)>,
}

pub struct Spawner {
    host: Host,
    busy: AtomicBool,
    work: Mutex<Work>,
}

impl Spawner {
    pub fn new(host: Host) -> Result<Self, String> {
        if host.title_timestamp() != BUILD {
            return Err("this version of the title is not known yet".into());
        }
        Ok(Self {
            host,
            busy: AtomicBool::new(false),
            work: Mutex::default(),
        })
    }

    fn work(&self) -> MutexGuard<'_, Work> {
        self.work.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn order(&self, order: Order) {
        self.work().orders.push_back(order);
        self.busy.store(true, Ordering::Release);
    }

    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// The player is there. False when they were away before it.
    pub fn present(&self, paused: bool) -> bool {
        let mut work = self.work();
        work.paused = paused;
        let seen = work.seen.replace(Instant::now());
        seen.is_some_and(|seen| seen.elapsed() < ALONE)
    }

    /// The title is about to throw its world away: lets go of the task that is under way, as the title's own scripts do
    /// when they end. It ends itself when something is still held then.
    pub fn let_go(&self) {
        let mut work = self.work();
        if let Some(mut making) = work.making.take() {
            self.host
                .log(LogLevel::Info, "a load came while something was made");
            self.release(&mut making);
            // the title may still write to it
            Box::leak(making.holder);
        }
        work.orders.clear();
    }

    fn release(&self, making: &mut Making) {
        let unpin = self.host.title_base() + UNPIN;
        // SAFETY: the function of the build checked in `new`, on a script thread, with a holder that `start` filled.
        let _ = unsafe {
            self.host
                .memory()
                .call_win64(unpin, &[making.holder.as_mut_ptr() as u64, 0])
        };
    }

    /// The title threw its world away, for a save to load: nothing of it is touched again.
    pub fn forget(&self) {
        let mut work = self.work();
        if let Some(making) = work.making.take() {
            self.host.log(
                LogLevel::Warn,
                "the world went away while a penguin was made",
            );
            // the title ends its tasks itself, and may still write to their holders
            Box::leak(making.holder);
        }
        work.orders.clear();
        work.done.clear();
        work.without.clear();
        work.seen = None;
        CLIPS.lock().unwrap_or_else(PoisonError::into_inner).clear();
        WAITING.store(false, Ordering::Release);
        drop(work);
        self.busy.store(false, Ordering::Release);
    }

    /// The model of each order that ended, with what was made or why there is nothing.
    pub fn finished(&self) -> Vec<(u64, Result<[u64; 2], String>)> {
        std::mem::take(&mut self.work().done)
    }

    /// Called on each script thread of the title. True to be shown the next one as well.
    pub fn look(&self) -> bool {
        let waiting = WAITING.load(Ordering::Acquire);
        if !self.is_busy() && !waiting {
            return false;
        }
        let mut work = self.work();
        if work.seen.is_none_or(|seen| seen.elapsed() > ALONE) {
            return false;
        }
        if waiting && self.token(&mut work.without, PERSON).is_some() {
            for dictionary in CLIPS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .drain(..)
            {
                // SAFETY: on a script thread; the native takes the file's name.
                unsafe {
                    self.host
                        .natives()
                        .call_void(0xCDE0_6B4B_579D_5D52, &[dictionary])
                };
            }
            WAITING.store(false, Ordering::Release);
        }
        if let Some(mut making) = work.making.take() {
            let ended = self.poll(&mut making, work.paused);
            match ended {
                None => work.making = Some(making),
                Some(made) => work.done.push((making.order.model, made)),
            }
        } else if !work.orders.is_empty()
            && let Some(token) = self.token(&mut work.without, THING.0)
            && let Some(order) = work.orders.pop_front()
        {
            let model = order.model;
            match self.start(order, token) {
                Ok(making) => work.making = Some(making),
                Err(why) => work.done.push((model, Err(why))),
            }
        }
        let busy = work.making.is_some() || !work.orders.is_empty();
        self.busy.store(busy, Ordering::Release);
        busy || WAITING.load(Ordering::Acquire)
    }

    fn read<const N: usize>(&self, at: u64) -> Option<[u8; N]> {
        let mut bytes = [0; N];
        (at >= 0x1_0000 && self.host.memory().read(at as usize, &mut bytes)).then_some(bytes)
    }

    fn word(&self, at: u64) -> Option<u64> {
        self.read(at).map(u64::from_le_bytes)
    }

    fn half(&self, at: u64) -> Option<u32> {
        self.read(at).map(u32::from_le_bytes)
    }

    /// The number of the task's type in the program that runs on this thread.
    fn token(&self, without: &mut HashSet<(u64, u64)>, kind: u64) -> Option<u32> {
        let frame = self.word(self.host.natives().script_thread() as u64 + 0x48)?;
        let program = self.word(frame + 8).filter(|p| *p >= 0x1_0000)?;
        if without.contains(&(program, kind)) {
            return None;
        }
        let token = self.find_token(program, kind);
        if token.is_none() {
            without.insert((program, kind));
        }
        token
    }

    fn find_token(&self, program: u64, kind: u64) -> Option<u32> {
        const RECORD: usize = 136;
        let table = self.word(program + 0x148)?;
        let count = self.half(program + 0x144)?;
        let mut records = vec![0u8; RECORD * 1024];
        for i in 0..count.min(64) {
            let entry = table + u64::from(i) * 24;
            let (Some(module), Some(first), Some(end)) = (
                self.word(entry),
                self.half(entry + 16),
                self.half(entry + 20),
            ) else {
                continue;
            };
            let Some(list) = self.word(module + 0x30) else {
                continue;
            };
            if end.saturating_sub(first) > 200_000 {
                continue;
            }
            for at in (first..end).step_by(1024) {
                let some = &mut records[..(end - at).min(1024) as usize * RECORD];
                if !self.host.memory().read(
                    (list + u64::from(at - first) * RECORD as u64) as usize,
                    some,
                ) {
                    break;
                }
                if let Some(k) = some
                    .as_chunks::<RECORD>()
                    .0
                    .iter()
                    .position(|r| r[0x10..0x18] == kind.to_le_bytes())
                {
                    return Some(at + k as u32);
                }
            }
        }
        None
    }

    fn start(&self, order: Order, token: u32) -> Result<Making, String> {
        let bits = |v: f32| u64::from(v.to_bits());
        let (xy, z) = (
            bits(order.at.x) | (bits(order.at.y) << 32),
            bits(order.at.z),
        );
        let thing = [order.model, xy, z, 0, 1, 0, 0, 0, 0, 0, token.into()];
        // SAFETY: on the script thread of the program the token is from, with the arguments the title's scripts pass.
        let [task] = unsafe { self.host.natives().call::<1>(THING.1, &thing) }
            .ok_or("the title cannot make anything now")?;
        if !self.host.memory().is_readable(task as usize, 0x40) {
            return Err("the title gave no task".into());
        }
        let mut holder = Box::new([0u64; 4]);
        let pin = self.host.title_base() + PIN;
        // SAFETY: the function of the build checked in `new`, a live task, and a holder that stays in place.
        unsafe {
            self.host
                .memory()
                .call_win64(pin, &[holder.as_mut_ptr() as u64, task])
        }
        .map_err(|signal| format!("holding the task failed ({signal})"))?;
        if holder[0] as u32 == 0 {
            return Err("the task could not be held".into());
        }
        Ok(Making {
            order,
            holder,
            thread: self.host.natives().script_thread(),
            since: Instant::now(),
        })
    }

    /// `None` while the title is still at it.
    fn poll(&self, making: &mut Making, paused: bool) -> Option<Result<[u64; 2], String>> {
        let late = making.since.elapsed() > PATIENCE;
        let its_own = self.host.natives().script_thread() == making.thread;
        // its thread may rest while the menu is open. From there a save can be loaded, and the title ends itself when a
        // task of the old world is still held, so any thread lets go of it then
        if !its_own && !late && !paused {
            return None;
        }
        let state = self.task(making.holder[0] as u32);
        let status = state.map_or(0, |s| (s[2] >> 16) as u8);
        if status < 5 {
            // a task that never ends stays held: letting go of a running one breaks the title's memory
            return late.then(|| {
                Box::leak(std::mem::take(&mut making.holder));
                Err("the title took too long".into())
            });
        }
        let state = state?;
        self.release(making);
        Some(match (status, state[4], [state[5], state[6]]) {
            (5, 0, made) if made != [0; 2] && !its_own => Ok(made),
            (5, 0, made) if made != [0; 2] => {
                // ours to keep: asked for on the thread that made it, others may not
                // SAFETY: on that script thread, with what it made.
                unsafe {
                    self.host
                        .natives()
                        .call_void(0xF7D1_A791_23E6_3D77, &[made[0], made[1], 1, 1])
                };
                Ok(made)
            }
            (_, error, _) => Err(format!(
                "the title refused (status {status}, error {error:#x})"
            )),
        })
    }

    /// The task behind a holder's handle, wherever the title moved it.
    fn task(&self, handle: u32) -> Option<[u64; 8]> {
        let heap = self.word(self.host.memory().title_tls_block() as u64 + 0x1470)?;
        let (slots, stride) = (self.word(heap + 0x1610)?, self.half(heap + 0x161C)?);
        let at = self.word(slots + u64::from((handle >> 4) & 0xFF_FFFF) * u64::from(stride))?
            & 0x00FF_FFFF_FFFF_FFFF;
        let bytes: [u8; 64] = self.read(at)?;
        Some(std::array::from_fn(|i| {
            u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap_or_default())
        }))
    }
}
