use super::*;

const MIB: usize = 1 << 20;

/// ABI 2's entry, as `radv_um.h` pins it with a static assert.
#[test]
fn a_bind_entry_is_forty_bytes_laid_out_as_the_driver_reads_it() {
    use crate::vk::ffi::VkUnifiedMemoryBindPENGVIN as Entry;
    use std::mem::{align_of, offset_of, size_of};
    assert_eq!((size_of::<Entry>(), align_of::<Entry>()), (40, 8));
    let offsets = [
        offset_of!(Entry, address),
        offset_of!(Entry, size),
        offset_of!(Entry, pool),
        offset_of!(Entry, offset),
        offset_of!(Entry, flags),
        offset_of!(Entry, _pad),
    ];
    assert_eq!(offsets, [0, 8, 16, 24, 32, 36]);
}

fn paged(window: u64, bytes: u64, origin: Origin, card: bool) -> Pool {
    Pool {
        origin,
        name: binds::Name::Pool(window),
        vram: card,
        bytes,
        views: 0,
        dead: false,
        want_card: card,
        pages: pages_of(bytes, card),
        places: Vec::new(),
    }
}

fn state_of(pools: Vec<Pool>, views: &[(usize, (usize, u32, u64))]) -> Mutex<State> {
    Mutex::new(State {
        pools: pools.into_iter().map(Some).collect(),
        views: views.iter().copied().collect(),
        spans: BTreeMap::new(),
        seq: 0,
        changed: VecDeque::new(),
        kept: BTreeMap::new(),
    })
}

fn bind_recorded(waiting: &binds::Pending, order: binds::Order, seen: &mut Vec<binds::Bind>, ok: bool) -> bool {
    let done = waiting.flush(
        None,
        |o| o == order,
        |batch| {
            seen.extend_from_slice(batch);
            if ok { Ok(()) } else { Err((0, -2)) }
        },
        |_| {},
    );
    if done.is_err() {
        let again = waiting.flush(None, |o| o == order, |_| Ok(()), |_| {});
        assert!(again.is_ok());
    }
    done.is_ok()
}

#[test]
fn hide_image_pages_commits_forget_and_pool_free_only_when_the_cpu_part_is_hidden() {
    let waiting = binds::Pending::new();
    let at = 0x1_0000_0000usize;
    let len = K64;
    let mut dying = paged(0xdead_beef, len as u64, Origin::Images, false);
    (dying.views, dying.dead) = (1, true);
    let state = state_of(vec![dying], &[(at, (len, 0, 0))]);

    let mut freed = 0usize;
    let mut hides = 0usize;
    let ok = hide_image_pages_with(
        &state,
        &waiting,
        at,
        len,
        |_, _| {
            hides += 1;
            false
        },
        |_| panic!("no bind when the CPU's part was not taken back"),
        |_| freed += 1,
    );
    assert!(!ok);
    assert_eq!((hides, freed), (1, 0));
    {
        let guard = state.lock().unwrap();
        assert_eq!(guard.views.get(&at), Some(&(len, 0, 0)));
        assert_eq!(guard.pools[0].as_ref().expect("dead pool must remain pinned").views, 1);
    }

    let mut seen = Vec::new();
    let ok = hide_image_pages_with(
        &state,
        &waiting,
        at,
        len,
        |_, _| {
            hides += 1;
            true
        },
        |order| bind_recorded(&waiting, order, &mut seen, true),
        |_| freed += 1,
    );
    assert!(ok);
    assert_eq!((hides, freed), (2, 1));
    assert_eq!(seen, vec![shows_nothing(at, len)]);
    {
        let guard = state.lock().unwrap();
        assert!(guard.views.get(&at).is_none());
        assert!(guard.pools[0].is_none());
    }

    let ok = hide_image_pages_with(&state, &waiting, at, len, |_, _| panic!("no hide without a view"), |_| panic!("no bind without a view"), |_| freed += 1);
    assert!(ok);
    assert_eq!((hides, freed), (2, 1));
}

fn heap_state(at: usize, half: usize) -> Mutex<State> {
    let pool = || {
        let mut pool = paged(0, half as u64, Origin::TitlePages, false);
        pool.views = 1;
        pool
    };
    state_of(vec![pool(), pool()], &[(at, (half, 0, 0)), (at + half, (half, 1, 0))])
}

/// #2002: a page-mapping copy's hide the card keeps must keep its pool alive, or the pool is freed
/// (or its free refused by the driver) while the card's page table still points into it.
#[test]
fn a_hide_the_card_keeps_pins_its_pool_until_its_last_part_is_shown_again() {
    let at = 0x7_4000_0000;
    let state = heap_state(at, 8 * MIB);
    let mut state = state.lock().unwrap();
    let (_, dead) = forget(&mut state, at, 4 * MIB);
    assert!(dead.is_empty());
    let (removed, _) = forget(&mut state, at + 4 * MIB, 4 * MIB);
    assert_eq!(removed, vec![(at + 4 * MIB, 4 * MIB, 0)]);
    card_kept(&mut state, &removed);
    assert_eq!(state.pools[0].as_ref().unwrap().views, 1, "the kept range holds the pool");
    state.pools[0].as_mut().unwrap().dead = true;

    let (cut, dead) = unkeep_card(&mut state, at + 5 * MIB, MIB);
    assert_eq!(cut, vec![(at + 5 * MIB, MIB)]);
    assert!(dead.is_empty(), "the two sides left kept still hold the pool");
    assert_eq!(state.pools[0].as_ref().unwrap().views, 2);

    let (_, dead) = unkeep_card(&mut state, at + 4 * MIB, MIB);
    assert!(dead.is_empty());
    let (cut, dead) = unkeep_card(&mut state, at, 8 * MIB);
    assert_eq!(cut, vec![(at + 6 * MIB, 2 * MIB)]);
    assert_eq!(dead.len(), 1, "the last kept part gone, the dead pool is the caller's to free");
    assert!(state.pools[0].is_none());
    assert!(card_kept_at().range(at..at + 8 * MIB).next().is_none());
}
