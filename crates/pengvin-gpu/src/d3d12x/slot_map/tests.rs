use super::*;
use crate::d3d12x::release_slots::{forget, view_gens, view_written};
use pengvin_shader::HostGfx;

#[repr(align(32))]
#[derive(Clone, Copy)]
struct AlignedSlot([u32; 8]);

const VSHARP: Tsharp = [0x1234_5678, 0, 64, 0x3000_0000, 0, 0, 0, 0];

fn heap(m: &SlotMap, start: u64, bytes: u64) {
    m.heap_made_impl(start, Heap { bytes, visible: true, placed: false });
}

fn slot(va: u64, image: u64, first: u32) -> Slot {
    Slot::new(va, image, first)
}

fn held_slot(at: u64, words: Tsharp, view: u64) -> HeldSlot {
    HeldSlot { at, words, view }
}

fn set_slot(m: &SlotMap, at: u64, now: Option<Slot>, in_heap: bool) {
    let s = m.slot_shard(at);
    let mut shard = m.lock_slot(s);
    let mut counts = Counts::default();
    shard.put(at, now.map(|slot| slot.placed(in_heap)), Some(0), &mut counts);
    m.done(s, shard, at, at + SLOT, &mut counts);
}

fn slots_for(m: &SlotMap, image: u64) -> u32 {
    m.lock_count(image_shard_index(image)).entries.get(&image).map_or(0, |e| e.slots)
}

fn total_slots(m: &SlotMap) -> usize {
    (0..SHARDS).map(|s| m.lock_slot(s).records).sum()
}

fn holders(m: &SlotMap, id: u64) -> Vec<u64> {
    let mut held: Vec<u64> = (0..SHARDS).flat_map(|s| m.lock_slot(s).holders_of(id)).collect();
    held.sort_unstable();
    held
}

fn held_by(m: &SlotMap, id: u64) -> HeldSlots {
    m.read_holders(id).0
}

fn drained(m: &SlotMap, copies: &[(u64, Tsharp)], next: u64, prev_epoch: u64) -> usize {
    m.table_copied_impl(copies, &[], 0, next, prev_epoch, &[])
}

fn block_aligned(mem: &mut [AlignedSlot]) -> (u64, usize) {
    let k = (0..64u64).find(|k| (mem.as_ptr() as u64 + k * 32).is_multiple_of(2048)).unwrap();
    (mem.as_mut_ptr() as u64 + k * 32, k as usize)
}

#[test]
fn a_handles_holders_follow_views_copies_tables_frees_and_heaps() {
    let m = SlotMap::new();
    let tex = handle_image(HANDLE_IMAGE | 0x1260_0001);
    let other = handle_image(HANDLE_IMAGE | 0x1260_0002);
    let w = [0x4e06_0001, 0x4e06_1001, 0x4e06_2001, 0x9000_0041, 1, 2, 3, 4];
    let w2 = [0x4e06_0002, 0x4e06_1002, 0x4e06_2002, 0x9000_0041, 5, 6, 7, 8];
    view_written(&w, 0x6_0000, 2, tex);
    view_written(&w2, 0x7_0000, 0, other);
    let mut mem = vec![AlignedSlot([0u32; 8]); 128];
    let base = mem.as_mut_ptr() as u64;
    let at = |i: u64| base + i * 32;
    heap(&m, base, 128 * 32);
    let mut outside = vec![AlignedSlot([0u32; 8]); 4];
    let out0 = outside.as_mut_ptr() as u64;

    assert_eq!(m.publish_view_impl(at(0), 0x6_0000, 2, tex, || mem[0] = AlignedSlot(w)), Some(true));
    assert_eq!(mem[0].0, w, "the publish ran its writer");
    assert_eq!(m.publish_view_impl(out0, 0x6_0000, 2, tex, || outside[0] = AlignedSlot(w)), Some(false));
    assert_eq!(holders(&m, tex), { let mut v = vec![at(0), out0]; v.sort(); v });

    m.copy_impl(at(1), at(0), 32);
    let src = vec![AlignedSlot(w); 70];
    m.copy_impl(at(2), src.as_ptr() as u64, 70 * 32);
    mem[100] = AlignedSlot(w);
    drained(&m, &[(at(100), w)], 1, 0);
    assert_eq!(holders(&m, tex).len(), 2 + 1 + 70 + 1);
    assert_eq!(slots_for(&m, tex), 0, "handle images track holders without CountShard churn");

    assert_eq!(m.publish_view_impl(at(1), 0x7_0000, 0, other, || mem[1] = AlignedSlot(w2)), Some(true));
    mem[100] = AlignedSlot(VSHARP);
    drained(&m, &[(at(100), VSHARP)], 2, 0);
    mem[2] = AlignedSlot([0x1234, 0, 0, 0, 0, 0, 0, 0]);
    m.title_freed_impl(at(2));
    assert_eq!(holders(&m, other), vec![at(1)]);
    let held = holders(&m, tex);
    assert_eq!(held.len(), 74 - 3);
    assert!([at(1), at(2), at(100)].iter().all(|at| !held.contains(at)));

    heap(&m, out0, 4 * 32);
    assert_eq!(holders(&m, tex).iter().filter(|&&a| a == out0).count(), 1);
    m.heap_gone_impl(base);
    assert_eq!(holders(&m, tex), vec![out0]);
    assert!(holders(&m, other).is_empty());
    m.heap_gone_impl(out0);
    assert!(holders(&m, tex).is_empty());
    assert_eq!(m.holders_total(), (0, 0));
    assert_eq!(slots_for(&m, tex), 0);
    forget(&[tex, other]);
}

/// The title's table writers store into a slot without the shard's lock. A rewrite that has
/// compared the slot and not yet stored must not write over such a store: once both are done the
/// slot holds the title's words, whichever came first. Each round the slot is given a streamed
/// view, then it is rewritten (to a new view, or cleared) while a title thread copies a constant
/// buffer view into it through its table writer's stub, at a delay that sweeps over the rewrite.
#[test]
fn a_rewrite_does_not_write_over_a_title_copy_made_without_the_lock() {
    use std::sync::atomic::{AtomicBool, AtomicU64};
    use std::time::{Duration, Instant};

    let m = SlotMap::new();
    m.table_copy_hold.set(pengvin_game::table_copies::try_rewrite).unwrap();
    let h = handle_image(HANDLE_IMAGE | 0x1260_0031);
    let old = [0x4e06_0031, 0x4e06_1031, 0x4e06_2031, 0x9000_0041, 1, 2, 3, 4];
    let new = [0x4e06_0032, 0x4e06_1032, 0x4e06_2032, 0x9000_0041, 1, 2, 3, 4];
    // A constant buffer view as `encode_cbv_vsharp` writes it.
    let cbv = [0x05b0_1000u32, 0x0010_0000, 0x40, 0x0002_403c, 0, 0, 0, 0];
    view_written(&old, 0x6_4000, 0, h);
    let mut mem = vec![AlignedSlot([0u32; 8]); 64];
    let base = mem.as_mut_ptr() as u64;
    heap(&m, base, 64 * 32);
    let at = base as *mut [u32; 8];
    let (go, done, stop) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    let (mut rounds, mut stored, mut lost) = (0u64, 0u64, 0u64);
    std::thread::scope(|s| {
        s.spawn(|| {
            let title = pengvin_game::table_copies::testing::TitleCopier::enter();
            let mut seen = 0;
            while !stop.load(Ordering::Acquire) {
                let round = go.load(Ordering::Acquire);
                if round == seen {
                    std::hint::spin_loop();
                    continue;
                }
                seen = round;
                for _ in 0..round % 4096 {
                    std::hint::spin_loop();
                }
                // SAFETY: `base` is the test's heap, alive for the scope.
                unsafe { title.copy(base as *mut [u32; 8], &raw const cbv) };
                done.store(round, Ordering::Release);
            }
        });
        let begun = Instant::now();
        while begun.elapsed() < Duration::from_secs(2) {
            rounds += 1;
            // A rewrite to a new view and the clear of a view let go, in turn.
            let (words, now) = if rounds.is_multiple_of(2) { (new, Some((slot(0x6_4000, h, 0), 0))) } else { ([0; 8], None) };
            // SAFETY (all three): `at` is the test's heap, alive for the scope.
            assert_eq!(m.publish_view_impl(base, 0x6_4000, 0, h, || unsafe { at.write_volatile(old) }), Some(true));
            go.store(rounds, Ordering::Release);
            stored += u64::from(m.rewrite_impl(&held_slot(base, old, 0), h, now, || {
                unsafe { at.write_volatile(words) };
                true
            }));
            while done.load(Ordering::Acquire) != rounds {
                std::hint::spin_loop();
            }
            lost += u64::from(unsafe { at.read_volatile() } != cbv);
        }
        stop.store(true, Ordering::Release);
    });
    m.heap_gone_impl(base);
    forget(&[h]);
    assert!(stored != 0, "no rewrite stored in {rounds} rounds: nothing was raced");
    assert_eq!(lost, 0, "of {rounds} rounds ({stored} rewritten): the title's constant buffer view did not stay in the slot");
}

#[test]
fn a_holder_is_rewritten_only_while_it_holds_the_old_view() {
    let m = SlotMap::new();
    let h = handle_image(HANDLE_IMAGE | 0x1260_0021);
    let old = [0x4e06_0021, 0x4e06_1021, 0x4e06_2021, 0x9000_0041, 1, 2, 3, 4];
    let new = [0x4e06_0022, 0x4e06_1022, 0x4e06_2022, 0x9000_0041, 1, 2, 3, 4];
    let other = [0x4e06_0023, 0x4e06_1023, 0x4e06_2023, 0x9000_0041, 1, 2, 3, 4];
    view_written(&old, 0x6_3000, 0, h);
    let mut mem = vec![AlignedSlot([0u32; 8]); 64];
    let base = mem.as_mut_ptr() as u64;
    let at = |i: u64| base + i * 32;
    heap(&m, base, 64 * 32);
    for i in 0..3 {
        assert_eq!(m.publish_view_impl(at(i), 0x6_3000, 0, h, || mem[i as usize] = AlignedSlot(old)), Some(true));
    }
    mem[1] = AlignedSlot(other);
    let now = Some((slot(0x6_3000, h, 0), 0));
    let mut wrote = Vec::new();
    for i in 0..3u64 {
        if m.rewrite_impl(&held_slot(at(i), old, 0), h, now, || { wrote.push(i); true }) {
            mem[i as usize] = AlignedSlot(new);
        }
    }
    assert_eq!(wrote, [0, 2]);
    assert_eq!(holders(&m, h).len(), 3, "slot 1 is still recorded as the view it held");
    assert!(m.rewrite_impl(&held_slot(at(2), new, 0), h, None, || true));
    assert!(!m.rewrite_impl(&held_slot(at(0), old, 0), h, None, || true), "slot 0 holds the new view");
    assert_eq!(holders(&m, h), { let mut v = vec![at(0), at(1)]; v.sort(); v });
    assert!(!m.rewrite_impl(&held_slot(at(2), [0; 8], 0), h, None, || panic!("not a holder")));
    let mut held = held_by(&m, h);
    held.sort_unstable_by_key(|s| s.at);
    assert_eq!(held.as_slice(), [held_slot(at(0), new, 0), held_slot(at(1), other, 0)]);
    m.heap_gone_impl(base);
    assert!(!m.rewrite_impl(&held_slot(at(0), new, 0), h, None, || panic!("its heap is gone")));
    assert!(held_by(&m, h).is_empty());
    forget(&[h]);
}

#[test]
fn compact_table_copies_keep_the_index_and_born_images_stay_out_of_it() {
    let m = SlotMap::new();
    let tex = handle_image(HANDLE_IMAGE | 0x1260_0011);
    let born = m.image_born_impl(0x1260_9911);
    assert_eq!(born & HANDLE_IMAGE, 0);
    let w = [0x4e06_0011, 0x4e06_1011, 0x4e06_2011, 0x9000_0041, 1, 2, 3, 4];
    let wb = [0x4e06_0012, 0x4e06_1012, 0x4e06_2012, 0x9000_0041, 1, 2, 3, 4];
    view_written(&w, 0x6_1000, 0, tex);
    view_written(&wb, 0x6_2000, 0, born);
    let mut mem = vec![AlignedSlot(VSHARP); 128];
    let base = mem.as_mut_ptr() as u64;
    heap(&m, base, 128 * 32);
    let prev = begin_table_drain();
    let recs: Vec<(u64, Tsharp)> = (0..8u64)
        .map(|i| (base + i * 32, if i < 5 { w } else { wb }))
        .chain((64..67u64).map(|i| (base + i * 32, w)))
        .collect();
    for &(a, words) in &recs {
        mem[((a - base) / 32) as usize] = AlignedSlot(words);
    }
    drained(&m, &recs, recs.len() as u64, prev);
    assert_eq!(holders(&m, tex).len(), 8);
    assert!(holders(&m, born).is_empty());
    assert_eq!(slots_for(&m, born), 3);
    let gone: Vec<(u64, Tsharp)> = (0..5u64).map(|i| (base + i * 32, VSHARP)).collect();
    for &(a, words) in &gone {
        mem[((a - base) / 32) as usize] = AlignedSlot(words);
    }
    drained(&m, &gone, (recs.len() + gone.len()) as u64, prev);
    assert_eq!(holders(&m, tex), (64..67u64).map(|i| base + i * 32).collect::<Vec<_>>());
    assert_eq!(m.holders_total(), (1, 3));
    forget(&[tex, born]);
}

#[test]
fn concurrent_sharded_view_writes_keep_exact_counts() {
    let m = SlotMap::new();
    heap(&m, 0x20_0000, 0x8000);
    let ids: Vec<u64> = (0..16u64).map(|i| m.image_born_impl(0x1000 + i)).collect();
    let handles: Vec<u64> = (0..16u64).map(|i| 0x1000 + i).collect();
    std::thread::scope(|scope| {
        for t in 0..4u64 {
            let (m, ids) = (&m, &ids);
            scope.spawn(move || {
                for i in 0..32u64 {
                    m.publish_view_impl(0x20_0000 + (t * 256 + i) * 32, 0x5000 + i, 0, ids[i as usize % 16], || {});
                }
                for i in 0..16u64 {
                    assert!(m.written_impl(0x20_0000 + (t * 256 + i) * 32, &VSHARP, || {}));
                }
            });
        }
        for _ in 0..4 {
            m.named_of_impl(&handles);
        }
    });
    let total: u32 = m.named_of_impl(&handles).into_iter().map(|n| n.0).sum();
    assert_eq!(total, 4 * 16);
    assert_eq!(total_slots(&m), 4 * 16);
}

#[test]
fn the_resolve_cache_drops_a_cached_miss_once_the_view_is_written() {
    let m = SlotMap::new();
    m.next_id.store(80_000, Ordering::Relaxed);
    let id1 = m.image_born_impl(0x8001);
    let id2 = m.image_born_impl(0x8002);
    let existing = [0x4411_0001, 0x5522_0001, 0x6633_0001, 0x9000_0021, 1, 2, 3, 4];
    let late = [0x4411_0002, 0x5522_0002, 0x6633_0002, 0x9000_0021, 5, 6, 7, 8];
    view_written(&existing, 0xd_0000, 0, id1);

    let mut cache = ResolveCache::default();
    assert_eq!(cache.resolve(&existing), Some(slot(0xd_0000, id1, 0)));
    assert_eq!(cache.resolve(&late), None);
    let before = view_gens();
    view_written(&late, 0xe_0000, 1, id2);
    assert!(view_gens().1 > before.1, "a new view bumps the miss epoch");
    assert_eq!(cache.resolve(&late), Some(slot(0xe_0000, id2, 1)), "the cached miss goes at once");
    assert_eq!(cache.resolve(&existing), Some(slot(0xd_0000, id1, 0)));

    let kept = (0..64u32).any(|i| {
        let fresh = [0x4411_1000 + i, 0x5522_0003, 0x6633_0003, 0x9000_0021, 5, 6, 7, 8];
        let before = view_gens().0;
        view_written(&fresh, 0xf_0000, 0, id2);
        view_gens().0 == before
    });
    assert!(kept, "a new view keeps the hit epoch");
    forget(&[id1, id2]);
}

#[test]
fn copied_indexed_image_handles_resolve_and_sampler_handles_do_not() {
    let m = SlotMap::new();
    m.next_id.store(81_000, Ordering::Relaxed);
    let srv_id = m.image_born_impl(0x8101);
    let uav_id = m.image_born_impl(0x8102);
    let srv = [0x4E56_0001, 5, 0, 0, 256, 0, 0, 0];
    let uav = [0x4E56_0151, 6 | (7 << 16), 0, 0, 0, 0, 0, 0];
    let sampler = [0x4E53_5052, 1024, 0xFF_F000, 0, 0, 0, 0, 0];
    let buffer = [0x10_0000, 0x0008_0000, 0x100, 0x0102_4FAC, 0, 0, 0, 0];
    view_written(&srv, 0xf_0000, 0, srv_id);
    view_written(&uav, 0xf_1000, 2, uav_id);

    let mut cache = ResolveCache::default();
    assert_eq!(cache.resolve_by(&srv, || false), None);
    assert_eq!(cache.resolve_by(&uav, || false), None);
    assert_eq!(cache.resolve_by(&srv, || true), Some(slot(0xf_0000, srv_id, 0)));
    assert_eq!(cache.resolve_by(&uav, || true), Some(slot(0xf_1000, uav_id, 2)));
    for words in [sampler, [0; 8], buffer] {
        assert_eq!(cache.resolve_by(&words, || true), None);
    }
    forget(&[srv_id, uav_id]);
}

#[test]
fn claim_all_returns_named_and_recent_before_behind() {
    let m = SlotMap::new();
    let named = m.image_born_impl(0x9101);
    let recent = m.image_born_impl(0x9102);
    m.image_born_impl(0x9103);
    set_slot(&m, 0x50_0000, Some(slot(0x7000, named, 0)), true);
    set_slot(&m, 0x50_0020, Some(slot(0x8000, recent, 0)), true);
    set_slot(&m, 0x50_0020, None, true);
    assert_eq!(m.claim_all_impl(&[0x9101], 1, 1), Verdict::Named);
    assert_eq!(m.claim_all_impl(&[0x9102], 1, 1), Verdict::Recent);
    assert_eq!(m.claim_all_impl(&[0x9103], 1, 1), Verdict::Behind);
}

#[test]
fn a_drain_rereads_the_slots_we_wrote_and_late_records() {
    let m = SlotMap::new();
    m.next_id.store(99_000, Ordering::Relaxed);
    let id1 = m.image_born_impl(0x9901);
    let id2 = m.image_born_impl(0x9902);
    let t1 = [0x6111_6200, 0x7222_7300, 0x8333_8400, 0x9000_0081, 1, 2, 3, 4];
    let t2 = [0x6111_6201, 0x7222_7301, 0x8333_8401, 0x9000_0081, 5, 6, 7, 8];
    view_written(&t1, 0x1c_0000, 0, id1);
    view_written(&t2, 0x1d_0000, 1, id2);
    let mut mem = vec![AlignedSlot(VSHARP); 192];
    let (base, k0) = block_aligned(&mut mem);
    heap(&m, base, 128 * 32);
    let prev = begin_table_drain();

    let ours = base + 64 * 32;
    assert!(m.written_impl(ours, &t2, || mem[k0 + 64] = AlignedSlot(t2)));
    assert_eq!(drained(&m, &[(ours, t1), (ours + 32, t1)], 2, prev), 1, "only the slot we wrote is reread");
    assert_eq!(m.named_of_impl(&[0x9901, 0x9902]), vec![(1, false, Some(0)), (1, false, Some(1))]);

    mem[k0] = AlignedSlot(t2);
    drained(&m, &[(base, t2)], 3, prev);
    let before = m.named_of_impl(&[0x9901, 0x9902]);
    assert_eq!(before, vec![(1, false, Some(0)), (2, false, Some(1))]);
    m.table_copied_impl(&[(base, t1)], &[], 0, 4, prev, &[base]);
    assert_eq!(m.named_of_impl(&[0x9901, 0x9902]), before, "a late record cannot replace a newer one");
    forget(&[id1, id2]);
}

#[test]
fn lock_free_non_image_writes_race_cleanly_with_drains_and_rewrites() {
    use std::sync::atomic::{AtomicBool, AtomicU64};

    let m = SlotMap::for_device(Some(HostGfx::Gfx10_3), true);
    m.next_id.store(94_000, Ordering::Relaxed);
    let born = m.image_born_impl(0x9401);
    let handle = handle_image(HANDLE_IMAGE | 0x1260_0094);
    let t_born = [0x6111_9400, 0x7222_9400, 0x8333_9400, 0x9000_0041, 1, 2, 3, 4];
    let t_handle = [0x6111_9401, 0x7222_9401, 0x8333_9401, 0x9000_0041, 5, 6, 7, 8];
    let t_new = [0x6111_9402, 0x7222_9402, 0x8333_9402, 0x9000_0041, 9, 10, 11, 12];
    view_written(&t_born, 0x31_0000, 0, born);
    view_written(&t_handle, 0x32_0000, 0, handle);
    view_written(&t_new, 0x32_0000, 0, handle);

    const SLOTS: usize = 64;
    let mut mem = vec![AlignedSlot(VSHARP); SLOTS + 64];
    let (base, k0) = block_aligned(&mut mem);
    heap(&m, base, SLOTS as u64 * SLOT);
    let base_addr = base as usize;

    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    // Race A: title copied an image into `at`, then `written_resolved(at, None, ...)`
    // (lock-free fast path) races with `table_copied_impl` draining that earlier copy.
    let (go, done, stop) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    let mut seq = 0u64;
    std::thread::scope(|s| {
        let (m, go, done, stop) = (&m, &go, &done, &stop);
        let _stop_worker = StopOnDrop(stop);
        s.spawn(move || {
            let _stop_on_panic = StopOnDrop(stop);
            let ptr = base_addr as *mut Tsharp;
            let mut seen = 0u64;
            while !stop.load(Ordering::Acquire) {
                let round = go.load(Ordering::Acquire);
                if round == seen {
                    std::hint::spin_loop();
                    continue;
                }
                seen = round;
                for _ in 0..(round % 64) {
                    std::hint::spin_loop();
                }
                let idx = (round as usize) % SLOTS;
                let at = base + idx as u64 * SLOT;
                assert!(m.written_resolved(at, None, || unsafe {
                    ptr.add(idx).write_volatile(VSHARP);
                }));
                done.store(round, Ordering::Release);
            }
        });

        let mut prev = begin_table_drain();
        for round in 1..=2000u64 {
            let idx = (round as usize) % SLOTS;
            let at = base + idx as u64 * SLOT;
            let words = if round.is_multiple_of(2) { t_born } else { t_handle };
            // Title copy lands in memory before either drain or the subsequent CBV overwrite.
            unsafe { (base_addr as *mut Tsharp).add(idx).write_volatile(words) };
            let ep = begin_table_drain();
            go.store(round, Ordering::Release);
            seq += 1;
            m.table_copied_impl(&[(at, words)], &[], 0, seq, prev, &[]);
            prev = ep;
            while done.load(Ordering::Acquire) != round && !stop.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            assert!(!stop.load(Ordering::Acquire), "round {round}: worker panicked");
            assert_eq!(
                unsafe { (base_addr as *const Tsharp).add(idx).read_volatile() },
                VSHARP,
                "round {round}: CBV overwrite lost"
            );
            assert_eq!(
                m.lock_slot(m.slot_shard(at)).get(at),
                None,
                "round {round}: stale image survived lock-free CBV overwrite"
            );
        }
    });
    assert_eq!(m.named_of_impl(&[0x9401])[0].0, 0);
    assert!(holders(&m, handle).is_empty());
    assert_eq!(slots_for(&m, handle), 0);

    // Race B: `rewrite_impl` must never overwrite a concurrent non-image store.
    let (go, done, stop) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    let mut rewritten = 0u64;
    std::thread::scope(|s| {
        let (m, go, done, stop) = (&m, &go, &done, &stop);
        let _stop_worker = StopOnDrop(stop);
        s.spawn(move || {
            let _stop_on_panic = StopOnDrop(stop);
            let ptr = base_addr as *mut Tsharp;
            let mut seen = 0u64;
            while !stop.load(Ordering::Acquire) {
                let round = go.load(Ordering::Acquire);
                if round == seen {
                    std::hint::spin_loop();
                    continue;
                }
                seen = round;
                for _ in 0..(round % 64) {
                    std::hint::spin_loop();
                }
                assert!(m.written_resolved(base, None, || unsafe {
                    ptr.write_volatile(VSHARP);
                }));
                done.store(round, Ordering::Release);
            }
        });

        let ptr = base_addr as *mut Tsharp;
        for round in 1..=1000u64 {
            assert_eq!(m.publish_view_impl(base, 0x32_0000, 0, handle, || unsafe {
                ptr.write_volatile(t_handle);
            }), Some(true));
            go.store(round, Ordering::Release);
            let _batch = m.enter_rewrite_batch();
            rewritten += u64::from(m.rewrite_impl(
                &held_slot(base, t_handle, 0),
                handle,
                Some((slot(0x32_0000, handle, 0), 0)),
                || {
                    unsafe { ptr.write_volatile(t_new) };
                    true
                },
            ));
            drop(_batch);
            while done.load(Ordering::Acquire) != round && !stop.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            assert!(!stop.load(Ordering::Acquire), "round {round}: worker panicked");
            assert_eq!(
                unsafe { ptr.read_volatile() },
                VSHARP,
                "round {round}: rewrite overwrote CBV"
            );
            assert_eq!(m.lock_slot(m.slot_shard(base)).get(base), None);
        }
    });
    assert!(rewritten > 0, "expected some rewrites to win before the CBV store");
    assert!(holders(&m, handle).is_empty());
    let _ = k0;
    forget(&[born, handle]);
}

#[test]
fn publish_view_refuses_destroyed_or_claimed_images_without_storing() {
    let m = SlotMap::new();
    m.next_id.store(121_000, Ordering::Relaxed);
    let live_id = m.image_born_impl(0x9601);
    let gone_id = m.image_born_impl(0x9602);
    let claimed_id = m.image_born_impl(0x9603);
    let mut mem = vec![AlignedSlot(VSHARP); 8];
    let base = mem.as_mut_ptr() as u64;
    let at = |i: u64| base + i * SLOT;
    heap(&m, base, 8 * SLOT);

    m.gone_impl(&[0x9602]);
    assert_eq!(m.claim_all_with(&[0x9603], 1, 1, true), Verdict::Go);

    let sentinel = [0xDEAD_0001; 8];
    let live_w = [0x1111_9601; 8];
    assert_eq!(
        m.publish_view_impl(at(0), 0x10_0000, 0, live_id, || mem[0] = AlignedSlot(live_w)),
        Some(true)
    );
    assert_eq!(mem[0].0, live_w);
    assert_eq!(m.named_of_impl(&[0x9601]), vec![(1, false, Some(0))]);

    let mut stored_gone = false;
    assert_eq!(
        m.publish_view_impl(at(0), 0x20_0000, 0, gone_id, || {
            stored_gone = true;
            mem[0] = AlignedSlot(sentinel);
        }),
        None
    );
    assert!(!stored_gone, "a destroyed image must not run its store closure");
    assert_eq!(mem[0].0, live_w, "the existing slot bytes must remain intact");
    assert_eq!(m.named_of_impl(&[0x9601]), vec![(1, false, Some(0))]);
    assert_eq!(m.named_of_impl(&[0x9602]), vec![(0, false, None)]);

    let mut stored_claimed = false;
    assert_eq!(
        m.publish_view_impl(at(1), 0x30_0000, 0, claimed_id, || {
            stored_claimed = true;
            mem[1] = AlignedSlot(sentinel);
        }),
        None
    );
    assert!(!stored_claimed, "a claimed image must not run its store closure");
    assert_eq!(mem[1].0, VSHARP);
    assert_eq!(m.named_of_impl(&[0x9603]), vec![(0, false, None)]);
    assert_eq!(m.tallies.view_refused.load(Ordering::Relaxed), 2);
}

#[test]
fn copy_nulls_destroyed_whole_images_in_single_and_multi_slot_paths() {
    let m = SlotMap::new();
    m.next_id.store(122_000, Ordering::Relaxed);
    let live_id = m.image_born_impl(0x9701);
    let old_id = m.image_born_impl(0x9702);
    let dead_id = m.image_born_impl(0x9703);
    let h = handle_image(HANDLE_IMAGE | 0x1260_009a);

    let live_w = [0x4e07_0001, 0x4e07_1001, 0x4e07_2001, 0x9000_0041, 1, 2, 3, 4];
    let old_w = [0x4e07_0002, 0x4e07_1002, 0x4e07_2002, 0x9000_0041, 1, 2, 3, 4];
    let dead_w = [0x4e07_0003, 0x4e07_1003, 0x4e07_2003, 0x9000_0041, 1, 2, 3, 4];
    let handle_w = [0x4e07_0004, 0x4e07_1004, 0x4e07_2004, 0x9000_0041, 1, 2, 3, 4];
    view_written(&live_w, 0x41_0000, 0, live_id);
    view_written(&old_w, 0x42_0000, 0, old_id);
    view_written(&dead_w, 0x43_0000, 0, dead_id);
    view_written(&handle_w, 0x44_0000, 0, h);
    m.gone_impl(&[0x9703]);

    let mut src = vec![AlignedSlot(VSHARP); 8];
    src[0] = AlignedSlot(dead_w);
    src[1] = AlignedSlot(live_w);
    src[2] = AlignedSlot(dead_w);
    src[3] = AlignedSlot(handle_w);
    src[4] = AlignedSlot(VSHARP);

    let mut dst = vec![AlignedSlot(VSHARP); 8];
    let dst_at = dst.as_mut_ptr() as u64;
    let src_at = src.as_ptr() as u64;
    heap(&m, dst_at, 8 * SLOT);

    // Pre-populate dst[0] and dst[2] with `old_id` so we verify its count drops when nulled.
    assert_eq!(
        m.publish_view_impl(dst_at, 0x42_0000, 0, old_id, || dst[0] = AlignedSlot(old_w)),
        Some(true)
    );
    assert_eq!(
        m.publish_view_impl(dst_at + 2 * SLOT, 0x42_0000, 0, old_id, || dst[2] = AlignedSlot(old_w)),
        Some(true)
    );
    assert_eq!(m.named_of_impl(&[0x9702]), vec![(2, false, Some(0))]);

    // Single-slot copy of a dead whole image must null dst[0] and release old_id's slot count.
    m.copy_impl(dst_at, src_at, SLOT as usize);
    assert_eq!(dst[0].0, [0; 8], "single-slot copy of dead whole image must write null T#");
    assert_eq!(m.named_of_impl(&[0x9702]), vec![(1, false, Some(0))]);
    assert_eq!(m.named_of_impl(&[0x9703]), vec![(0, false, None)]);
    assert_eq!(m.lock_slot(m.slot_shard(dst_at)).get(dst_at), None);

    // Multi-slot copy mixing live, dead, handle, and non-image descriptors.
    m.copy_impl(dst_at + SLOT, src_at + SLOT, 4 * SLOT as usize);
    assert_eq!(dst[1].0, live_w);
    assert_eq!(dst[2].0, [0; 8], "multi-slot copy of dead whole image must write null T#");
    assert_eq!(dst[3].0, handle_w);
    assert_eq!(dst[4].0, VSHARP);
    assert_eq!(m.named_of_impl(&[0x9701]), vec![(1, false, Some(0))]);
    assert_eq!(m.named_of_impl(&[0x9702]), vec![(0, false, None)]);
    assert_eq!(m.named_of_impl(&[0x9703]), vec![(0, false, None)]);
    assert_eq!(holders(&m, h), vec![dst_at + 3 * SLOT]);
    assert_eq!(m.tallies.view_refused.load(Ordering::Relaxed), 2);
    forget(&[live_id, old_id, dead_id, h]);
}
