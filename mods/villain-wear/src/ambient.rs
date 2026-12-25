use std::collections::HashMap;

use crate::furry_aggro_logic::{coords_from_cells, dist2};
use crate::preview_copy::{base, H};
use crate::vise_link::invoke;

use crate::nat;

/// Most array entries looked at per scan (Kerosene refuses counts over 512).
const MAX_ARRAY: u64 = 512;
const MAX_EXAMINED: usize = 64;
const LAST_LINE: &str = " (last line of this event this session)";

#[derive(Debug)]
pub(crate) enum Bad {
    Fault(&'static str, crate::guard::Fault),
    Refused(&'static str),
}

impl Bad {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Bad::Fault(n, _) | Bad::Refused(n) => *n,
        }
    }

    pub(crate) fn detail(&self) -> String {
        match self {
            Bad::Fault(_, f) => format!("fault {:#x} at {:#x}", f.code, f.address),
            Bad::Refused(_) => "refused by VISE".into(),
        }
    }
}

pub(crate) type R<T> = Result<T, Bad>;

pub(crate) fn call(name: &'static str, hash: u64, args: &[u64]) -> R<[u64; 4]> {
    match crate::guard::guarded(|| invoke(hash, args)) {
        Ok(Some(r)) => Ok(r),
        Ok(None) => Err(Bad::Refused(name)),
        Err(f) => Err(Bad::Fault(name, f)),
    }
}

pub(crate) fn yes(name: &'static str, hash: u64, args: &[u64]) -> R<bool> {
    call(name, hash, args).map(|r| r[0] as u32 != 0)
}

/// An optional fact: refused = None (not a fault); a hardware fault still is one.
pub(crate) fn maybe(name: &'static str, hash: u64, args: &[u64]) -> R<Option<[u64; 4]>> {
    match call(name, hash, args) {
        Ok(r) => Ok(Some(r)),
        Err(Bad::Refused(_)) => Ok(None),
        Err(b) => Err(b),
    }
}

pub(crate) fn emit(ev: &str, detail: String) {
    crate::log(&format!("{ev}: {detail}"));
    crate::probe_live::emit_ext(ev, &[("detail", detail)]);
}

pub(crate) struct Log {
    cap: u32,
    seen: HashMap<&'static str, u32>,
}

impl Log {
    pub(crate) fn new(cap: u32) -> Log {
        Log { cap, seen: HashMap::new() }
    }

    fn admit(&mut self, ev: &'static str) -> Option<&'static str> {
        let n = self.seen.entry(ev).or_insert(0);
        *n += 1;
        match (*n).cmp(&self.cap) {
            std::cmp::Ordering::Less => Some(""),
            std::cmp::Ordering::Equal => Some(LAST_LINE),
            std::cmp::Ordering::Greater => None,
        }
    }

    pub(crate) fn detail(&mut self, ev: &'static str, detail: String) {
        let Some(tail) = self.admit(ev) else { return };
        crate::log(&format!("{ev}: {detail}{tail}"));
        crate::probe_live::emit_ext(ev, &[("detail", detail)]);
    }

    pub(crate) fn kv(&mut self, ev: &'static str, kv: Vec<(&'static str, String)>) {
        let Some(tail) = self.admit(ev) else { return };
        let line = kv.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
        crate::log(&format!("{ev}: {line}{tail}"));
        crate::probe_live::emit_ext(ev, &kv);
    }
}

pub(crate) fn hx(h: H) -> String {
    format!("{:x}:{:x}", h.0, h.1)
}

pub(crate) fn ready() -> bool {
    base() != 0 && crate::vise_link::attached() && !crate::model_swap::busy()
}

pub(crate) fn player_ped() -> R<Option<H>> {
    let r = call("PLAYER_PED_ID", nat::PLAYER_PED_ID, &[])?;
    Ok(Some((r[0], r[1])).filter(|h| (h.0 | h.1) != 0))
}

pub(crate) fn player() -> R<Option<H>> {
    if !ready() || yes("GET_IS_LOADING_SCREEN_ACTIVE", nat::GET_IS_LOADING_SCREEN_ACTIVE, &[])? {
        return Ok(None);
    }
    player_ped()
}

pub(crate) fn coords(h: H) -> R<[f32; 3]> {
    let r = call("GET_ENTITY_COORDS", nat::GET_ENTITY_COORDS, &[h.0, h.1, 0])?;
    Ok(coords_from_cells(r[0], r[1]))
}

pub(crate) fn nearby(me: H, log: &mut Log, ev: &'static str) -> R<Vec<(H, f32)>> {
    let pos = coords(me)?;
    let mut buf = [0u64; 8];
    call("GET_PED_NEARBY_PEDS", nat::GET_PED_NEARBY_PEDS, &[me.0, me.1, buf.as_mut_ptr() as u64, 0xFFFF_FFFF])?;
    // SAFETY: our own buffer; the title wrote its first cell behind the compiler's back
    let arr = unsafe { std::ptr::read_volatile(buf.as_ptr()) } as usize;
    let count = if arr < 0x10000 { None } else { crate::mem::u64(arr + 0x10) };
    let Some(count) = count.filter(|c| *c <= MAX_ARRAY) else {
        log.detail(ev, format!("array=0x{arr:x}"));
        return Ok(Vec::new());
    };
    let mut seen: Vec<H> = Vec::new();
    let mut out = Vec::new();
    for i in 0..(count as usize).min(MAX_EXAMINED) {
        let (Some(a), Some(b)) = (crate::mem::u64(arr + 0x28 + i * 16), crate::mem::u64(arr + 0x30 + i * 16)) else { break };
        let h: H = (a, b);
        if (a | b) == 0 || h == me || seen.contains(&h) {
            continue;
        }
        seen.push(h);
        if !yes("DOES_ENTITY_EXIST", nat::DOES_ENTITY_EXIST, &[a, b])? || !yes("IS_ENTITY_A_PED", nat::IS_ENTITY_A_PED, &[a, b])? {
            continue;
        }
        out.push((h, dist2(pos, coords(h)?)));
    }
    Ok(out)
}

pub(crate) fn partner() -> R<Option<H>> {
    Ok(maybe("VI_GET_SECONDARY_PLAYER_PED", nat::GET_PARTNER_PED, &[])?.map(|r| (r[0], r[1])).filter(|h| (h.0 | h.1) != 0))
}

pub(crate) fn is_player(h: H) -> R<bool> {
    yes("IS_PED_A_PLAYER", nat::IS_PED_A_PLAYER, &[h.0, h.1])
}

pub(crate) fn player_or_protagonist(h: H, partner: Option<H>) -> R<bool> {
    Ok(Some(h) == partner || is_player(h)?)
}

pub(crate) fn exists(h: H) -> R<bool> {
    yes("DOES_ENTITY_EXIST", nat::DOES_ENTITY_EXIST, &[h.0, h.1])
}

pub(crate) fn dead(h: H) -> R<bool> {
    yes("IS_ENTITY_DEAD", nat::IS_ENTITY_DEAD, &[h.0, h.1])
}

pub(crate) fn human(h: H) -> R<bool> {
    yes("IS_PED_HUMAN", nat::IS_PED_HUMAN, &[h.0, h.1])
}

pub(crate) fn model(h: H) -> R<u64> {
    Ok(call("GET_ENTITY_MODEL", nat::GET_ENTITY_MODEL, &[h.0, h.1])?[0])
}

pub(crate) fn fighting(h: H, target: H) -> R<bool> {
    yes("IS_PED_IN_COMBAT", nat::IS_PED_IN_COMBAT, &[h.0, h.1, target.0, target.1])
}

pub(crate) fn clear_los(h: H, to: H) -> R<bool> {
    yes("HAS_ENTITY_CLEAR_LOS_TO_ENTITY", nat::HAS_ENTITY_CLEAR_LOS_TO_ENTITY, &[h.0, h.1, to.0, to.1, 0, 0])
}

pub(crate) fn street(h: H) -> R<bool> {
    let pop = call("GET_ENTITY_POPULATION_TYPE", nat::GET_ENTITY_POPULATION_TYPE, &[h.0, h.1])?[0] as u32;
    Ok((1..=5).contains(&pop))
}

/// A story character: perschar index with a character hash (target.rs char_of, Kerosene game.cpp npcRefused).
pub(crate) fn story(h: H) -> R<bool> {
    let Some(pc) = maybe("GET_PERSCHAR_INDEX_FROM_PED_INDEX", nat::GET_PERSCHAR_INDEX_FROM_PED_INDEX, &[h.0, h.1])?.filter(|r| (r[0] | r[1]) != 0) else { return Ok(false) };
    Ok(maybe("VI_GET_PERSCHAR_CHARACTER_HASH", nat::GET_PERSCHAR_INFO_HASH, &[pc[0], pc[1]])?.is_some_and(|r| r[0] as u32 != 0))
}

pub(crate) fn in_any_vehicle(h: H) -> R<bool> {
    yes("IS_PED_IN_ANY_VEHICLE", nat::IS_PED_IN_ANY_VEHICLE, &[h.0, h.1, 0, 0, 0])
}

pub(crate) fn combat(h: H, target: H) -> R<()> {
    call("TASK_COMBAT_PED", nat::TASK_COMBAT_PED, &[h.0, h.1, target.0, target.1, 0, 0, 0, 0]).map(drop)
}

pub(crate) fn clear_tasks(h: H) -> R<()> {
    call("CLEAR_PED_TASKS", nat::CLEAR_PED_TASKS, &[h.0, h.1, 0]).map(drop)
}

pub(crate) fn restore(h: H) -> &'static str {
    let alive = exists(h).unwrap_or(false) && !dead(h).unwrap_or(true);
    match alive.then(|| clear_tasks(h).is_ok()) {
        Some(true) => "yes",
        Some(false) => "failed",
        None => "gone_or_dead",
    }
}
