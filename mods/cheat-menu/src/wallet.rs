//! Direct wallet cash injection ported over ABI v1.1 `Memory` and `MemoryExt::run_guarded`.

use pengvin_mod::{Host, LogLevel};
use pengvin_mod::hooks::Memory;

const CASH_ITEM: u32 = 0x7C40_7083;
const WALLET_BUCKET: u32 = 0x96F2_DE61;
/// The title caps pocket cash per character; shops reject purchases above it.
const LIMIT: i64 = 20_000;
const NO_CASH: &str = "Wallet has no cash item";

const RVA_ENTITY: usize = 0x50A_B0D0;
const RVA_READY: usize = 0x012_9270;
const RVA_DEFINITION: usize = 0x333_8D40;
const RVA_WALK: usize = 0x2EB_7360;
const RVA_LOOKUP: usize = 0x2EB_6CA0;
const RVA_COPY: usize = 0x08D_04C0;
const RVA_DESTROY: usize = 0x000_4380;
const RVA_BALANCE: usize = 0x0B7_C9E0;
const RVA_PLAYER: usize = 0xAB5_6E38;

#[repr(C, align(16))]
struct Callback {
    data: *mut CashLookup,
    padding: [u64; 9],
    invoke: extern "win64" fn(*const *mut CashLookup, u64, u32) -> u32,
    copy: usize,
    destroy: usize,
}

struct CashLookup {
    mem: Memory,
    lookup_addr: usize,
    item: Option<u64>,
}

fn read<const N: usize>(mem: &Memory, at: u64) -> Option<[u8; N]> {
    let mut bytes = [0u8; N];
    mem.read(at as usize, &mut bytes).then_some(bytes)
}

extern "win64" fn find_cash(data: *const *mut CashLookup, element: u64, variant: u32) -> u32 {
    // SAFETY: the title passes the address of the callback payload constructed in `add`.
    let scan = unsafe { &mut **data };
    let Some(list) = read::<8>(&scan.mem, element + 8).map(u64::from_le_bytes) else {
        return 1;
    };
    let Some(count) = read::<2>(&scan.mem, element + 16).map(u16::from_le_bytes) else {
        return 1;
    };
    if list != 0 && count != 0 {
        // SAFETY: verified entry point on the supported build, running on the title's script thread.
        let item = unsafe {
            scan.mem
                .call_win64(
                    scan.lookup_addr,
                    &[list, u64::from(count), u64::from(CASH_ITEM), u64::from(variant)],
                )
                .unwrap_or(0)
        };
        if item != 0 {
            scan.item = Some(item);
            return 0;
        }
    }
    1
}

fn verify(mem: &Memory, base: usize) -> bool {
    [
        (RVA_ENTITY, [0x48, 0x83, 0xec, 0x28, 0xe8, 0x17, 0x00, 0x00]),
        (RVA_READY, [0x48, 0x89, 0xd0, 0x48, 0x85, 0xd2, 0x74, 0x0a]),
        (RVA_DEFINITION, [0x56, 0x48, 0x8b, 0x05, 0x58, 0xe8, 0x87, 0x07]),
        (RVA_WALK, [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec]),
        (RVA_LOOKUP, [0x56, 0x57, 0x66, 0x85, 0xd2, 0x74, 0x6d, 0x0f]),
        (RVA_COPY, [0x48, 0x85, 0xc9, 0x74, 0x08, 0xc5, 0xf8, 0x10]),
        (RVA_DESTROY, [0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc]),
        (RVA_BALANCE, [0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x05, 0x4d]),
    ]
    .into_iter()
    .all(|(rva, bytes)| read::<8>(mem, (base + rva) as u64) == Some(bytes))
}

pub(crate) fn add(host: Host, amount: i64) -> Result<(i64, i64), &'static str> {
    if amount < 1 {
        return Err("Wallet amount must be positive");
    }
    match adjust(host, amount) {
        Err(NO_CASH) => pay(host, amount.min(LIMIT)).map(|paid| (0, paid)),
        other => other,
    }
}

pub(crate) fn remove(host: Host, amount: i64) -> Result<(i64, i64), &'static str> {
    if amount < 1 {
        return Err("Wallet amount must be positive");
    }
    adjust(host, -amount)
}

fn adjust(host: Host, delta: i64) -> Result<(i64, i64), &'static str> {
    let base = host.title_base();
    let mem = host.memory();
    if base == 0 || !verify(&mem, base) {
        return Err("Wallet unsupported on this build");
    }

    let player = read::<8>(&mem, (base + RVA_PLAYER) as u64)
        .map(u64::from_le_bytes)
        .filter(|&address| address != 0)
        .ok_or("Wallet player unavailable")?;
    let handle = read::<4>(&mem, player + 0x9c)
        .map(u32::from_le_bytes)
        .filter(|&handle| handle != 0)
        .ok_or("Wallet owner handle unavailable")?;

    // SAFETY: verified entry points on the supported build, running in the title's script context.
    let ped = unsafe { mem.call_win64(base + RVA_ENTITY, &[u64::from(handle)]) }
        .map_err(|_| "Wallet owner handle did not resolve")?;
    if ped == 0 {
        return Err("Wallet owner handle did not resolve");
    }

    // SAFETY: verified balance query on the script thread.
    let before = unsafe { mem.call_win64(base + RVA_BALANCE, &[]) }
        .map(|v| v as i64)
        .map_err(|_| "Wallet unavailable")?;
    if before < 0 {
        return Err(NO_CASH);
    }
    if delta > 0 && before >= LIMIT {
        return Err("Wallet is full");
    }

    let id = read::<4>(&mem, ped + 0xc)
        .map(u32::from_le_bytes)
        .ok_or("Wallet owner data unreadable")?;
    let storage = read::<8>(&mem, ped + 0x10)
        .map(u64::from_le_bytes)
        .ok_or("Wallet owner data unreadable")?;
    // SAFETY: verified inventory readiness check on the script thread.
    let is_ready = unsafe { mem.call_win64(base + RVA_READY, &[u64::from(id), storage]) }
        .map_err(|_| "Wallet inventory is still loading")?;
    if (is_ready as u32) == 0 {
        return Err("Wallet inventory is still loading");
    }

    // SAFETY: verified currency bucket lookup on the script thread.
    let currency = unsafe { mem.call_win64(base + RVA_DEFINITION, &[u64::from(WALLET_BUCKET)]) }
        .map_err(|_| "Wallet unavailable")?;
    if currency == 0 {
        return Err("Wallet unavailable");
    }

    let mut scan = CashLookup {
        mem,
        lookup_addr: base + RVA_LOOKUP,
        item: None,
    };
    let mut callback = Callback {
        data: &raw mut scan,
        padding: [0; 9],
        invoke: find_cash,
        copy: base + RVA_COPY,
        destroy: base + RVA_DESTROY,
    };
    // SAFETY: verified inventory walker on the script thread with live stack `callback`.
    unsafe {
        mem.call_win64(
            base + RVA_WALK,
            &[ped, currency, std::ptr::from_mut(&mut callback) as u64],
        )
    }
    .map_err(|_| NO_CASH)?;

    let item = scan.item.ok_or(NO_CASH)?;
    let def = read::<8>(&mem, item + 0x38)
        .map(u64::from_le_bytes)
        .ok_or("Wallet item unavailable")?;
    if read::<4>(&mem, def + 8).map(u32::from_le_bytes) != Some(CASH_ITEM) {
        return Err("Wallet item validation failed");
    }
    let quantity = read::<8>(&mem, item + 0x18)
        .map(i64::from_le_bytes)
        .ok_or("Wallet item unavailable")?;
    if !(0..=before).contains(&quantity) {
        return Err("Wallet balance validation failed");
    }

    let change = if delta > 0 {
        delta.min(LIMIT - before)
    } else {
        delta.max(-quantity)
    };
    if change == 0 {
        return Err("Wallet is empty");
    }
    let expected = before + change;
    let updated = quantity + change;
    let address = (item + 0x18) as usize;
    if !address.is_multiple_of(8) || !mem.is_readable(address, 8) {
        return Err("Wallet write failed");
    }

    // Fault-guarded atomic compare-exchange: a concurrent title write makes the CAS fail cleanly,
    // and an unwritable/unmapped page is caught by `run_guarded`.
    let written = host
        .memory_ext()
        .run_guarded(|| {
            let mut observed = quantity;
            // SAFETY: aligned quantity field of the live, validated cash item, under host fault guard.
            unsafe {
                std::arch::asm!(
                    "lock cmpxchg qword ptr [{address}], {updated}",
                    address = in(reg) address,
                    updated = in(reg) updated,
                    inout("rax") observed,
                    options(nostack),
                );
            }
            observed == quantity
        })
        .unwrap_or(false);
    if !written {
        return Err("Wallet write failed");
    }

    // SAFETY: verified balance query on the script thread.
    let after = unsafe { mem.call_win64(base + RVA_BALANCE, &[]) }
        .map(|v| v as i64)
        .map_err(|_| "Wallet change unconfirmed")?;
    if after != expected {
        host.log(
            LogLevel::Warn,
            &format!("wallet balance differed after write: before={before} expected={expected} after={after}"),
        );
        return Err("Wallet change unconfirmed");
    }
    Ok((before, after))
}

// Bank deposits go through the title's own transaction builder: writing the account's number
// instead makes the title refuse every bank transaction until a reload.
const BANK_BUCKET: u32 = 0x545A_A73A;
const PAY_REASON: u32 = 0xBC94_03C8;
/// The most one deposit pays in; the account's own limit, which grows with the story, applies first.
const BANK_LIMIT: i64 = 999_999_999;

const RVA_NO_TRANSACTION: usize = 0xAB3_CD80;
const RVA_NO_ITEM_ID: usize = 0xABB_6900;
const RVA_NEW_TRANSACTION: usize = 0x2EC_2410;
const RVA_FIND_SLOTS: usize = 0x08F_8C70;
const RVA_MAKE_CHANGE: usize = 0x2EB_A520;
const RVA_ADD_CHANGE: usize = 0x15A_4F20;
const RVA_FREE_CHANGE: usize = 0x0BF_E920;
const RVA_COMMIT: usize = 0x0DA_ABA0;
const RVA_FREE: usize = 0x4D9_C130;
const RVA_PAY: usize = 0x11F_C930;
const QUERY_OFFSET: u64 = 0x198;
const TX_CHANGES_OFFSET: u64 = 0x16C;
const SLOT_SIZE: usize = 0x38;

fn verify_bank(mem: &Memory, base: usize) -> bool {
    [
        (RVA_NEW_TRANSACTION, [0x48, 0x83, 0xEC, 0x28, 0x89, 0xD0, 0x48, 0x8D, 0x54, 0x24, 0x27, 0x44]),
        (RVA_FIND_SLOTS, [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81]),
        (RVA_MAKE_CHANGE, [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x48]),
        (RVA_ADD_CHANGE, [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0x18, 0x02, 0x00, 0x00]),
        (RVA_FREE_CHANGE, [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48]),
        (RVA_COMMIT, [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xD6, 0x49, 0x8B]),
        (RVA_PAY, [0x4D, 0x85, 0xC9, 0x0F, 0x8F, 0xA7, 0x7E, 0xCC, 0x01, 0x8B, 0x05, 0x41]),
        (RVA_FREE, [0xE9, 0x1B, 0x00, 0x00, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]),
    ]
    .into_iter()
    .all(|(rva, bytes)| read::<12>(mem, (base + rva) as u64) == Some(bytes))
}

/// The slot list the title's slot search fills: four slots of its own, then the title's heap.
#[repr(C, align(16))]
struct SlotList {
    capacity: u32,
    count: u32,
    data: *mut u8,
    own: [u8; 4 * SLOT_SIZE],
}

#[repr(C, align(16))]
struct Aligned<const N: usize>([u8; N]);

enum Paid {
    Booked(i64),
    NotReady,
    Refused,
    Full,
}

/// The player's inventory: its id, storage and transaction query.
fn purse(host: Host) -> Result<(u32, u64, u64), &'static str> {
    let base = host.title_base();
    let mem = host.memory();
    let player = read::<8>(&mem, (base + RVA_PLAYER) as u64)
        .map(u64::from_le_bytes)
        .filter(|&address| address != 0)
        .ok_or("Player unavailable")?;
    let handle = read::<4>(&mem, player + 0x9c)
        .map(u32::from_le_bytes)
        .filter(|&handle| handle != 0)
        .ok_or("Player unavailable")?;
    // SAFETY: verified entry point on the supported build, on the script thread.
    let inventory = unsafe { mem.call_win64(base + RVA_ENTITY, &[u64::from(handle)]) }
        .ok()
        .filter(|&inventory| inventory != 0)
        .ok_or("Player unavailable")?;
    let id = read::<4>(&mem, inventory + 0xc).map(u32::from_le_bytes);
    let storage = read::<8>(&mem, inventory + 0x10).map(u64::from_le_bytes);
    let query = read::<8>(&mem, inventory + QUERY_OFFSET).map(u64::from_le_bytes);
    let (Some(id), Some(storage), Some(query)) = (id, storage, query) else {
        return Err("Inventory is still loading");
    };
    if query == 0 || !mem.is_readable(query as usize, 8) {
        return Err("Inventory is still loading");
    }
    Ok((id, storage, query))
}

/// Pays `amount` into an empty wallet the way the title pays the player; it books a moment later.
fn pay(host: Host, amount: i64) -> Result<i64, &'static str> {
    let base = host.title_base();
    let mem = host.memory();
    if !verify_bank(&mem, base) {
        return Err(NO_CASH);
    }
    let (id, storage, query) = purse(host)?;
    let none = read::<4>(&mem, (base + RVA_NO_TRANSACTION) as u64)
        .map(u32::from_le_bytes)
        .ok_or("Wallet unavailable")?;
    type Ready = unsafe extern "win64" fn(u32, u64) -> u32;
    type Pay = unsafe extern "win64" fn(u64, *mut u32, u32, i64, u32, *const u8);
    // SAFETY: verified entry points on the supported build, on the script thread, under the host
    // fault guard.
    let paid = host.memory_ext().run_guarded(|| unsafe {
        let ready: Ready = std::mem::transmute(base + RVA_READY);
        if ready(id, storage) == 0 {
            return None;
        }
        let pay: Pay = std::mem::transmute(base + RVA_PAY);
        let mut transaction = none;
        let flags = 0u8;
        pay(query, &raw mut transaction, CASH_ITEM, amount, PAY_REASON, &raw const flags);
        Some(transaction != none)
    });
    match paid {
        Ok(Some(true)) => Ok(amount),
        Ok(Some(false)) => Err("The title refused the payment"),
        Ok(None) => Err("Inventory is still loading"),
        Err(_) => Err("Wallet payment failed"),
    }
}

/// Books up to `amount` into the bank: what the account took, and what was asked.
pub(crate) fn deposit(host: Host, amount: i64) -> Result<(i64, i64), &'static str> {
    let base = host.title_base();
    let mem = host.memory();
    if base == 0 || !verify(&mem, base) || !verify_bank(&mem, base) {
        return Err("Bank unsupported on this build");
    }
    let amount = amount.min(BANK_LIMIT);

    let (id, storage, query) = purse(host)?;
    let none = read::<4>(&mem, (base + RVA_NO_TRANSACTION) as u64)
        .map(u32::from_le_bytes)
        .ok_or("Bank unavailable")?;
    let new_item = read::<16>(&mem, (base + RVA_NO_ITEM_ID) as u64).ok_or("Bank unavailable")?;

    type Ready = unsafe extern "win64" fn(u32, u64) -> u32;
    type Definition = unsafe extern "win64" fn(u32) -> u64;
    type NewTransaction = unsafe extern "win64" fn(u64, u32, u8, u32) -> u64;
    type FindSlots = unsafe extern "win64" fn(u64, u32, i64, *mut SlotList, u64, u64) -> u8;
    type MakeChange =
        unsafe extern "win64" fn(*mut u8, u32, i64, *const u8, u32, u8, u32, *const u8, u64, u8);
    type AddChange = unsafe extern "win64" fn(u64, *mut u8, u8);
    type FreeChange = unsafe extern "win64" fn(*mut u8);
    type Commit = unsafe extern "win64" fn(u64, *mut u32, *mut u64);
    type Free = unsafe extern "win64" fn(*mut u8);
    type Delete = unsafe extern "win64" fn(u64, u32);

    // SAFETY: every address below was checked against this build's bytes; the calls run on the
    // script thread, in the order the title's own deposit makes them, under the host fault guard.
    let paid = host.memory_ext().run_guarded(|| unsafe {
        let at = |rva: usize| base + rva;
        let ready: Ready = std::mem::transmute(at(RVA_READY));
        if ready(id, storage) == 0 {
            return Paid::NotReady;
        }
        let definition: Definition = std::mem::transmute(at(RVA_DEFINITION));
        let bank = definition(BANK_BUCKET);
        let new_transaction: NewTransaction = std::mem::transmute(at(RVA_NEW_TRANSACTION));
        let mut tx = if bank == 0 { 0 } else { new_transaction(query, PAY_REASON, 0, 0) };
        if tx == 0 {
            return Paid::Refused;
        }
        let mut slots = SlotList {
            capacity: 4,
            count: 0,
            data: std::ptr::null_mut(),
            own: [0; 4 * SLOT_SIZE],
        };
        slots.data = slots.own.as_mut_ptr();
        let find: FindSlots = std::mem::transmute(at(RVA_FIND_SLOTS));
        let found = find(query, CASH_ITEM, amount, &raw mut slots, bank, 0) != 0;
        let make: MakeChange = std::mem::transmute(at(RVA_MAKE_CHANGE));
        let add: AddChange = std::mem::transmute(at(RVA_ADD_CHANGE));
        let free_change: FreeChange = std::mem::transmute(at(RVA_FREE_CHANGE));
        let mut fits = 0i64;
        let count = if found && !slots.data.is_null() { slots.count.min(64) } else { 0 };
        for k in 0..count as usize {
            let slot = slots.data.add(k * SLOT_SIZE);
            let slot_id = slot.add(0x30).cast::<u32>().read_unaligned();
            let part = slot.add(0x20).cast::<i64>().read_unaligned();
            if slot_id == 0
                || slot.cast::<u64>().read_unaligned() == 0
                || slot.add(8).cast::<u64>().read_unaligned() == 0
                || part <= 0
            {
                continue;
            }
            let mut change = Aligned([0u8; 0x200]);
            let item_id = Aligned(new_item);
            make(
                change.0.as_mut_ptr(),
                CASH_ITEM,
                part,
                slot,
                slot_id,
                0,
                PAY_REASON,
                item_id.0.as_ptr(),
                0,
                1,
            );
            add(tx, change.0.as_mut_ptr(), 0);
            free_change(change.0.as_mut_ptr());
            fits += part;
        }
        let mut transaction = none;
        if (tx as *const u8).add(TX_CHANGES_OFFSET as usize).cast::<u32>().read_unaligned() != 0 {
            let commit: Commit = std::mem::transmute(at(RVA_COMMIT));
            commit(query, &raw mut transaction, &raw mut tx);
        } else {
            let vtable = (tx as *const *const usize).read();
            let delete: Delete = std::mem::transmute(vtable.add(3).read());
            delete(tx, 1);
        }
        if !slots.data.is_null() && slots.data != slots.own.as_mut_ptr() {
            let free: Free = std::mem::transmute(at(RVA_FREE));
            free(slots.data);
        }
        if transaction != none {
            Paid::Booked(fits)
        } else if found && slots.count > 0 && fits == 0 {
            Paid::Full
        } else {
            Paid::Refused
        }
    });
    match paid {
        Ok(Paid::Booked(fits)) => {
            host.log(LogLevel::Info, &format!("bank deposit asked {amount}, booked {fits}"));
            Ok((fits, amount))
        }
        Ok(Paid::NotReady) => Err("Bank inventory is still loading"),
        Ok(Paid::Full) => Err("Bank account is full for now"),
        Ok(Paid::Refused) => Err("The title refused the deposit"),
        Err((signal, at)) => {
            host.log(
                LogLevel::Warn,
                &format!("bank deposit faulted: signal {signal} at {at:#x}"),
            );
            Err("Bank deposit failed")
        }
    }
}
