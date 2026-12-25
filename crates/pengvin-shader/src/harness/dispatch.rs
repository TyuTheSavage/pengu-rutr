use std::collections::HashMap;

use crate::gfx10::exec::{EXEC, Host, Machine, Origin, Program, Trap, Wave};
use crate::native::ComputeIo;

pub const PAGE: usize = 4096;

pub fn wave(io: &ComputeIo, wave64: bool, push: &[u32; 64], group: [u32; 3], wave: u32) -> Option<Wave> {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let size = io.threads.map(|t| t.max(1));
    let threads = size.iter().product::<u32>();
    let mut w = Wave::new(io.lds_bytes() as usize);
    let user = usize::from(io.user_sgprs()).min(32);
    w.s[..user].copy_from_slice(&push[..user]);
    for (r, so) in w.so[..user].iter_mut().enumerate() {
        *so = Origin::Scalar(r as u8).tag();
    }
    let (ids, info) = io.system_sgprs();
    for (c, slot) in ids.into_iter().enumerate() {
        if let Some(s) = slot {
            w.s[usize::from(s)] = group[c];
        }
    }
    if let Some(s) = info {
        w.s[usize::from(s)] = (threads.div_ceil(lanes) & 0x3f) | (wave & 0x3f) << 6 | (wave & 0x1f) << 20;
    }
    let mut exec = 0u64;
    for lane in 0..lanes {
        let index = wave * lanes + lane;
        if index >= threads {
            break;
        }
        exec |= 1 << lane;
        let at = [index % size[0], index / size[0] % size[1], index / (size[0] * size[1])];
        for c in 0..3 {
            w.v[c][lane as usize] = at[c];
        }
    }
    if exec == 0 {
        return None;
    }
    w.s[usize::from(EXEC)] = exec as u32;
    w.s[usize::from(EXEC) + 1] = (exec >> 32) as u32;
    Some(w)
}

pub struct Written {
    pub bytes: [u8; PAGE],
    pub taint: [u8; PAGE],
    pub set: [u64; PAGE / 64],
    pub by: [u32; PAGE / 4],
}

impl Written {
    pub fn has(&self, at: usize) -> bool {
        self.set[at / 64] >> (at % 64) & 1 != 0
    }
}

pub struct Shadow<M: FnMut(u64, &mut [u8]) -> bool> {
    memory: M,
    pub before: HashMap<u64, Option<Box<[u8; PAGE]>>>,
    pub written: HashMap<u64, Box<Written>>,
}

impl<M: FnMut(u64, &mut [u8]) -> bool> Shadow<M> {
    pub fn new(memory: M) -> Self {
        Self { memory, before: HashMap::new(), written: HashMap::new() }
    }

    fn page(&mut self, page: u64) -> Option<&[u8; PAGE]> {
        let memory = &mut self.memory;
        self.before
            .entry(page)
            .or_insert_with(|| {
                let mut bytes = Box::new([0u8; PAGE]);
                memory(page, &mut bytes[..]).then_some(bytes)
            })
            .as_deref()
    }

    fn absorb(&mut self, writes: std::collections::BTreeMap<u64, (u8, u8, u64)>, who: u32) {
        let mut current: Option<(u64, &mut Box<Written>)> = None;
        for (addr, (byte, taint, _)) in writes {
            let (page, at) = (addr & !(PAGE as u64 - 1), (addr % PAGE as u64) as usize);
            if current.as_ref().is_none_or(|c| c.0 != page) {
                let w = self
                    .written
                    .entry(page)
                    .or_insert_with(|| Box::new(Written { bytes: [0; PAGE], taint: [0; PAGE], set: [0; PAGE / 64], by: [0; PAGE / 4] }));
                current = Some((page, w));
            }
            let w = &mut current.as_mut().unwrap().1;
            w.bytes[at] = byte;
            w.taint[at] = taint;
            w.set[at / 64] |= 1 << (at % 64);
            w.by[at / 4] = who;
        }
    }
}

impl<M: FnMut(u64, &mut [u8]) -> bool> Host for Shadow<M> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < out.len() {
            let at = addr.wrapping_add(done as u64);
            let (page, from) = (at & !(PAGE as u64 - 1), (at % PAGE as u64) as usize);
            let n = (PAGE - from).min(out.len() - done);
            let Some(bytes) = self.page(page) else {
                return false;
            };
            out[done..done + n].copy_from_slice(&bytes[from..from + n]);
            if let Some(w) = self.written.get(&page) {
                for k in 0..n {
                    if w.has(from + k) {
                        out[done + k] = w.bytes[from + k];
                    }
                }
            }
            done += n;
        }
        true
    }

    fn read_taint(&mut self, addr: u64, out: &mut [u8]) {
        out.fill(0);
        let mut done = 0usize;
        while done < out.len() {
            let at = addr.wrapping_add(done as u64);
            let (page, from) = (at & !(PAGE as u64 - 1), (at % PAGE as u64) as usize);
            let n = (PAGE - from).min(out.len() - done);
            if let Some(w) = self.written.get(&page) {
                for k in 0..n {
                    if w.has(from + k) {
                        out[done + k] = w.taint[from + k];
                    }
                }
            }
            done += n;
        }
    }

    fn writable(&mut self, addr: u64, len: usize) -> bool {
        let last = addr.wrapping_add(len.max(1) as u64 - 1);
        self.page(addr & !(PAGE as u64 - 1)).is_some() && self.page(last & !(PAGE as u64 - 1)).is_some()
    }

    fn executes_images(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone)]
pub struct Stuck {
    pub group: [u32; 3],
    pub wave: u32,
    pub trap: Trap,
}

#[derive(Debug, Clone, Default)]
pub struct Ran {
    pub waves: u32,
    pub steps: u64,
    pub stuck: Option<Stuck>,
    pub late: bool,
}

pub fn waves_of(io: &ComputeIo, wave64: bool) -> u32 {
    io.threads.map(|t| t.max(1)).iter().product::<u32>().div_ceil(if wave64 { 64 } else { 32 })
}

#[derive(Clone, Copy)]
pub struct Dispatch<'a> {
    pub program: &'a Program,
    pub io: &'a ComputeIo,
    pub push: &'a [u32; 64],
}

impl<'a> Dispatch<'a> {
    pub fn new(program: &'a Program, io: &'a ComputeIo, push: &'a [u32; 64]) -> Self {
        Self { program, io, push }
    }

    /// It stops at the first wave that cannot go on: what later waves would write is then unknown.
    pub fn run<M: FnMut(u64, &mut [u8]) -> bool>(
        self,
        groups: [u32; 3],
        shadow: &mut Shadow<M>,
        steps: u64,
    ) -> Ran {
        let per_group = waves_of(self.io, self.program.wave64);
        let mut ran = Ran::default();
        let mut first = 0u32;
        for z in 0..groups[2] {
            for y in 0..groups[1] {
                for x in 0..groups[0] {
                    let group = [x, y, z];
                    match self.one_group(group, first, shadow, steps, &mut ran.steps) {
                        Ok(ended) => ran.waves += ended,
                        Err((wave, trap)) => {
                            ran.stuck = Some(Stuck { group, wave, trap });
                            return ran;
                        }
                    }
                    first += per_group;
                }
            }
        }
        ran
    }

    fn one_group<M: FnMut(u64, &mut [u8]) -> bool>(
        self,
        group: [u32; 3],
        first: u32,
        shadow: &mut Shadow<M>,
        steps: u64,
        taken: &mut u64,
    ) -> Result<u32, (u32, Trap)> {
        let Dispatch { program, io, push } = self;
        let per_group = waves_of(io, program.wave64);
        let mut live: Vec<(u32, Wave, usize)> = (0..per_group).filter_map(|k| Some((k, wave(io, program.wave64, push, group, k)?, 0))).collect();
        let shared = live.len() > 1;
        let mut lds = Wave::new(io.lds_bytes() as usize);
        let mut ended = 0;
        while !live.is_empty() {
            let mut next = Vec::with_capacity(live.len());
            for (k, mut w, from) in live {
                if shared {
                    std::mem::swap(&mut w.lds, &mut lds.lds);
                    std::mem::swap(&mut w.lds_t, &mut lds.lds_t);
                    std::mem::swap(&mut w.lds_step, &mut lds.lds_step);
                }
                let mut machine = Machine::new(program, w, shadow);
                machine.code_base = super::CODE;
                machine.limit = steps;
                let outcome = machine.run_from(from, shared);
                *taken += machine.fx.steps;
                let Machine { wave: mut w, fx, .. } = machine;
                shadow.absorb(fx.writes, first + k);
                if shared {
                    std::mem::swap(&mut w.lds, &mut lds.lds);
                    std::mem::swap(&mut w.lds_t, &mut lds.lds_t);
                    std::mem::swap(&mut w.lds_step, &mut lds.lds_step);
                }
                match outcome {
                    Ok(Some(at)) => next.push((k, w, at)),
                    Ok(None) => ended += 1,
                    Err(trap) => return Err((k, trap)),
                }
            }
            live = next;
        }
        Ok(ended)
    }
}
