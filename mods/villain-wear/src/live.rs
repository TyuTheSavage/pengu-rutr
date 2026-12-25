//! Every call into the title goes through `guard::guarded`, and a `Fault` becomes `GameError::Fault` (details in
//! `last_fault`).

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use cac_core::Piece;

use crate::probe_logic::{self as pl, Game, GameError, Mem};
use crate::wears::probe_calls;
use crate::{guard, mem};

/// What a wired adapter acts on. `ped`/`ent`/`mtype` are refreshed by the probe before every step.
#[derive(Clone, Copy, Debug)]
pub struct Wire {
    pub base: usize,
    pub ped: usize,
    pub ent: u32,
    pub mtype: u8,
    /// RequestAsset's third argument.
    pub request_flag: u32,
    /// key[10] LOD mask.
    pub lod: u8,
    /// request/resident/equip/unequip are allowed (probe_hat).
    pub writes: bool,
}

pub struct LiveGame {
    wire: Wire,
    /// The last key built by `request` (for the probe log).
    pub last_key: Option<[u8; 12]>,
}

/// The last fault caught in a wired call: (code, instruction address, touched address).
static FAULT_CODE: AtomicU32 = AtomicU32::new(0);
static FAULT_AT: AtomicUsize = AtomicUsize::new(0);
static FAULT_DATA: AtomicUsize = AtomicUsize::new(0);

pub fn last_fault() -> (u32, usize, usize) {
    (FAULT_CODE.load(Relaxed), FAULT_AT.load(Relaxed), FAULT_DATA.load(Relaxed))
}

/// The DLL's reader: ReadProcessMemory on its own process (an unreadable address is a failed read, never a fault).
pub struct ProcMem;

impl Mem for ProcMem {
    fn bytes(&self, address: usize, out: &mut [u8]) -> bool {
        mem::bytes(address, out)
    }
}

fn call<R>(what: &'static str, f: impl FnOnce() -> R) -> Result<R, GameError> {
    guard::guarded(f).map_err(|fault| {
        FAULT_CODE.store(fault.code, Relaxed);
        FAULT_AT.store(fault.address, Relaxed);
        FAULT_DATA.store(fault.data, Relaxed);
        GameError::Fault(what)
    })
}

impl LiveGame {
    pub fn wired(w: Wire) -> LiveGame {
        LiveGame { wire: w, last_key: None }
    }

    pub fn retarget(&mut self, ped: usize, ent: u32, mtype: u8) {
        self.wire.ped = ped;
        self.wire.ent = ent;
        self.wire.mtype = mtype;
    }

    fn writable(&self) -> Result<Wire, GameError> {
        if self.wire.writes { Ok(self.wire) } else { Err(GameError::Unsupported) }
    }

    /// The ped is still the one the probe saw: readable, same entity id, a draw proxy (APPLY refuses a ped without).
    fn ped_ready(w: &Wire) -> Result<(), GameError> {
        if pl::plausible(w.ped as u64).is_none() {
            return Err(GameError::NotReady);
        }
        let ent = mem::u32(w.ped + pl::PED_ENT).ok_or(GameError::NotReady)?;
        let draw = mem::u64(w.ped + pl::PED_DRAW).ok_or(GameError::NotReady)?;
        if ent != w.ent || draw == 0 {
            return Err(GameError::NotReady);
        }
        Ok(())
    }

    /// The 12-byte item key: BuildItemKey(key, item, metaped type, pack), then key[10] = LOD mask. A zeroed key is the
    /// title's refusal (invalid gender/variation).
    pub fn key(&self, piece: Piece) -> Result<[u8; 12], GameError> {
        let w = self.writable()?;
        let mut key = [0u8; 12];
        call("BuildItemKey faulted", || probe_calls::build_key(w.base, &mut key, piece.item, u32::from(w.mtype), piece.pack))?;
        if key[..4] == [0, 0, 0, 0] {
            return Err(GameError::Refused("BuildItemKey refused the item (zeroed key)"));
        }
        key[10] = w.lod;
        Ok(key)
    }
}

impl Game for LiveGame {
    fn request(&mut self, piece: Piece) -> Result<(), GameError> {
        let w = self.writable()?;
        Self::ped_ready(&w)?;
        let key = self.key(piece)?;
        self.last_key = Some(key);
        call("RequestAsset faulted", || probe_calls::request(w.base, &key, w.request_flag))
    }

    fn resident(&mut self, piece: Piece) -> Result<bool, GameError> {
        let w = self.writable()?;
        let key = self.key(piece)?;
        call("IsResident faulted", || probe_calls::resident(w.base, &key)).map(|r| r != 0)
    }

    fn equip(&mut self, piece: Piece) -> Result<(), GameError> {
        let w = self.writable()?;
        Self::ped_ready(&w)?;
        let key = self.key(piece)?;
        // mode 1 = additive (stack); the list argument is null as in Kerosene and Menyoo
        match call("DirectEquipItem faulted", || probe_calls::equip(w.base, w.ped, &key, 1))? {
            0 => Err(GameError::Refused("DirectEquipItem returned 0")),
            _ => Ok(()),
        }
    }

    fn unequip(&mut self, item: u32) -> Result<(), GameError> {
        let w = self.writable()?;
        Self::ped_ready(&w)?;
        call("RemoveMetaPedItem faulted", || probe_calls::remove(w.base, w.ent, item, 0))
    }
}
