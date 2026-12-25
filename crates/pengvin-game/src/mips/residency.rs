use super::*;
use std::time::Instant;

fn small(size: u32) -> bool {
    size as u16 != 0
}

fn whole_bytes(class: Class, levels: u32) -> u32 {
    u32::from(class.pages(class.first(levels))) << 12
}

fn hand_out(
    t: &At,
    kind: Kind,
    texinfo: usize,
    class: Class,
    first: u32,
    size: u32,
    hash: u64,
) -> u64 {
    let mut desc = Block::<56>::new();
    t.d3d_desc(&mut desc, class.desc(), 8);
    let cpu_read = hash == t.m.globals.readback_hash;
    let d = class.desc();
    // SAFETY: the class entry's description.
    let (array, dim, levels, flags12, flags13) = unsafe {
        (
            get::<u16>(d + 4),
            get::<u8>(d + 6),
            get::<u8>(d + 0xA),
            get::<u8>(d + 0xC),
            get::<i8>(d + 0xD),
        )
    };
    let shifted = kind == Kind::Whole
        && dim == 2
        && array < 7
        && flags13 >= 0
        && flags12 & 0x10 == 0
        && first != u32::from(levels).wrapping_sub(1);
    let desc = desc.desc();
    t.note_format(&desc);
    let range = Range {
        kind,
        texinfo,
        class: class.qword(),
        desc,
        first,
        size: u64::from(size),
        levels: u32::from(levels),
        slices: if dim == 3 { 1 } else { u32::from(array).max(1) },
        shifted,
    };
    let name_hash = if cpu_read { 0 } else { hash };
    let handle = t.layer.hand_out(&range, Content { name_hash });
    if cpu_read && !placeholder(handle) {
        locked(&t.state.cpu_read).insert(handle);
    }
    handle
}

fn hand_out_whole(
    t: &At,
    texinfo: usize,
    class: Class,
    first: u32,
    size: u32,
    hash: u64,
    counter: &mut i32,
) -> u64 {
    let handle = hand_out(t, Kind::Whole, texinfo, class, first, size, hash);
    if small(size) && !placeholder(handle) {
        locked(&t.state.small).insert(handle, size);
        *counter = counter.wrapping_add(size as i32);
    }
    handle
}

fn as_handle(value: u64, what: &str) -> Option<u64> {
    if streamed::is_handle(value) {
        return Some(value);
    }
    warn(Warn::NotHandle, || {
        format!("{what} is no handle ({value:#x})")
    });
    None
}

fn forget(t: &At, memory: u64, what: &str, releases: &mut Vec<u64>) -> Option<u64> {
    let handle = as_handle(memory, what).filter(|&handle| !placeholder(handle))?;
    locked(&t.state.cpu_read).remove(&handle);
    releases.push(handle);
    Some(handle)
}

fn release_whole(t: &At, memory: u64, size: u32, releases: &mut Vec<u64>) -> Option<u32> {
    let handle = forget(t, memory, "a whole range given back", releases)?;
    let counted = locked(&t.state.small).remove(&handle);
    match counted {
        Some(bytes) if bytes != size => {
            warn(Warn::SmallCount, || {
                format!("a small handle given back at {size:#x} bytes was counted at {bytes:#x}")
            });
            Some(bytes)
        }
        Some(bytes) => Some(bytes),
        None if small(size) => {
            warn(Warn::SmallCount, || {
                format!("a small handle given back at {size:#x} bytes was not counted")
            });
            Some(size)
        }
        None => None,
    }
}

fn release_whole_to_pool(t: &At, memory: u64, size: u32, releases: &mut Vec<u64>) {
    if let Some(bytes) = release_whole(t, memory, size, releases).or((!small(size)).then_some(size))
        && bytes != 0
    {
        t.pool_release(u64::from(bytes));
    }
}

fn release_in_place(t: &At, memory: u64, releases: &mut Vec<u64>) {
    forget(t, memory, "an in-place range given back", releases);
}

fn set_levels(t: &At, memory: u64, first: u32) {
    if let Some(handle) = as_handle(memory, "an in-place texture's memory") {
        t.layer.set_levels(handle, first);
    }
}

/// # Safety
/// `job` is the title's job, its ring and entries readable.
unsafe fn each_entry(job: usize, mut f: impl FnMut(Entry) -> Done<()>) -> Done<()> {
    // SAFETY: by the caller.
    unsafe {
        let (mut i, write_at) = (get::<u32>(job + 0x68), get::<u32>(job + 0x6C));
        if write_at == i {
            return Ok(());
        }
        let ring = get::<usize>(job + 0x60);
        let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
        loop {
            f(Entry(entries + 16 * i as usize))?;
            i += 1;
            if i == capacity {
                i = 0;
            }
            if write_at == i {
                return Ok(());
            }
        }
    }
}

/// In place of `tex_mip_residency_update_q(job) -> issued seq` 0x122CE0.
pub(super) extern "win64" fn residency_update(job: u64) -> u64 {
    let t = at();
    let changes = pace::changes(job as usize);
    let began = Instant::now();
    let seq = stop(update(t, job as usize));
    t.state.pace.spent(t.tick(), began.elapsed(), changes);
    pace::hold_next(t);
    seq
}

fn update(t: &At, job: usize) -> Done<u64> {
    super::lod_scale::apply(t);
    super::imposters::apply(t);
    let mut counter: i32 = 0;
    // SAFETY: the title's job, its ring and entries, its lists; under the title's lock.
    unsafe {
        let mut releases = Vec::new();
        each_entry(job, |entry| {
            let levels = entry.levels();
            // 0x122D5C
            if (levels & 7) as u8 > (levels >> 61) as u8 {
                let texinfo = entry.texinfo();
                if levels < 1 << 61 || u64::from(t.class(texinfo).n()) < levels >> 61 {
                    drop_levels(t, entry, &mut counter, &mut releases)?;
                }
            }
            Ok(())
        })?;
        t.layer.release(&releases);
        let out = get::<i32>(job + 0x7C);
        if out < 0 {
            // 0x122DBB
            t.pool_release(out.wrapping_mul(-65536) as i64 as u64);
        }
        each_entry(job, |entry| {
            let texinfo = entry.texinfo();
            t.sync_slot_drop(texinfo);
            let class = t.class(texinfo);
            let (cur, w, n) = (entry.cur(), entry.wanted(), class.n());
            if cur >= w {
                // 0x122E98
                if w >= 1 && n >= w {
                    let first = class.first(w);
                    let bytes = whole_bytes(class, w);
                    let size = t.round_size(bytes);
                    let hash = t.name_hash(texinfo);
                    let handle = hand_out_whole(t, texinfo, class, first, size, hash, &mut counter);
                    entry.set_memory(handle);
                    // 0x122F1B
                    t.read(handle, texinfo, first, 0, 0, bytes);
                    t.layer.issued(handle);
                    t.slot(texinfo).set_requested(entry.wanted());
                }
                return Ok(());
            }
            if cur == 0 {
                let texture = if n >= w {
                    // 0x123043
                    fresh_range(t, texinfo, class, w, &mut counter)
                } else {
                    // 0x122F52
                    let hash = t.name_hash(texinfo);
                    let handle = hand_out(
                        t,
                        Kind::InPlace,
                        texinfo,
                        class,
                        class.first(w),
                        class.size(),
                        hash,
                    );
                    let view = u64::from(class.size().wrapping_sub(u32::from(class.base())));
                    // 0x122FF3
                    t.create_texture(hash, class, handle, view)
                };
                if texture == 0 {
                    return Err(Unreached {
                        at: 0x12_3060,
                        what: "tex_create gave no texture for a mip slot",
                        refused: None,
                    });
                }
                entry.set_memory(texture);
            } else if n >= w {
                // 0x123015
                let size = t.round_size(whole_bytes(class, w));
                let hash = t.name_hash(texinfo);
                let handle =
                    hand_out_whole(t, texinfo, class, class.first(w), size, hash, &mut counter);
                entry.set_memory(handle);
            } else if n >= cur {
                // 0x122E62
                let hash = t.name_hash(texinfo);
                let handle = hand_out(
                    t,
                    Kind::InPlace,
                    texinfo,
                    class,
                    class.first(w),
                    class.size(),
                    hash,
                );
                entry.set_memory(handle);
            }
            commit_levels(t, entry);
            Ok(())
        })?;
        // 0x12308B
        let pages_in = get::<i32>(job + 0x78);
        t.pool_release(
            (i64::from(pages_in.wrapping_shl(16))).wrapping_sub(i64::from(counter)) as u64,
        );
        put::<u64>(job + 0x58, u64::MAX);
        let pending = t.addr(t.m.globals.jobs_pending);
        put::<usize>(pending, get::<usize>(get::<usize>(pending)));
        put::<usize>(job, 0);
        let reading = t.addr(t.m.globals.jobs_reading);
        let tail = t.addr(t.m.globals.jobs_reading_tail);
        let last = if get::<usize>(reading) != 0 {
            get::<usize>(tail)
        } else {
            reading
        };
        put::<usize>(last, job);
        put::<usize>(tail, job);
        let seq = t.call0(t.m.calls.issued_seq);
        put::<u64>(job + 0x58, seq);
        Ok(seq)
    }
}

fn fresh_range(t: &At, texinfo: usize, class: Class, levels: u32, counter: &mut i32) -> u64 {
    let size = t.round_size(whole_bytes(class, levels));
    let hash = t.name_hash(texinfo);
    let handle = hand_out_whole(t, texinfo, class, class.first(levels), size, hash, counter);
    let view = match class.size() {
        0 => size,
        view => view,
    };
    // 0x5204E12
    t.create_texture(hash, class, handle, u64::from(view))
}

fn slot_takes(t: &At, slot: Slot, memory: u64) {
    if slot.texture() != 0 {
        t.take_storage(slot.texture(), memory);
    } else {
        slot.set_texture(memory);
        slot.set_resident(0);
    }
}

fn commit_levels(t: &At, entry: Entry) {
    let texinfo = entry.texinfo();
    let slot = t.slot(texinfo);
    let (cur, w) = (entry.cur(), entry.wanted());
    if cur == 0 && w == 0 {
        // 0x43C48CF
        slot.set_texture(entry.memory());
        slot.set_resident(0);
        return;
    }
    let class = t.class(texinfo);
    let n = class.n();
    if n >= w {
        // 0x43C48DF
        let memory = entry.memory();
        let handle = if memory == 0 {
            // 0x43C490B
            self::memory(slot.texture())
        } else if cur != 0 {
            memory
        } else {
            let handle = self::memory(memory);
            slot_takes(t, slot, memory);
            handle
        };
        let first = class.first(entry.wanted());
        let bytes = whole_bytes(class, entry.wanted());
        // 0x43C4BD8
        t.read(handle, texinfo, first, 0, 0, bytes);
        t.layer.issued(handle);
        return;
    }
    let (handle, held) = if cur == 0 {
        // 0x43C48F5
        slot_takes(t, slot, entry.memory());
        (self::memory(slot.texture()), 0)
    } else if n < cur {
        // 0x43C4945
        let handle = self::memory(slot.texture());
        set_levels(t, handle, class.first(w));
        (handle, cur)
    } else {
        // 0x43C48C1
        (entry.memory(), 0)
    };
    // 0x43C4962
    let next = class.first(held + 1);
    let start = if held == 0 { 0 } else { class.offset(next) };
    let slices = class.slices();
    if slices != 0 {
        let to = u32::from(class.offset(next)) << 12;
        let last = class.first(w);
        let bytes = u32::from(
            class
                .pages(last)
                .wrapping_add(class.offset(last))
                .wrapping_sub(start),
        ) << 12;
        if slices == 1 {
            // 0x43C4A7F
            t.read(handle, texinfo, next, 0, to, bytes);
            t.layer.issued(handle);
            return;
        }
    }
    if (held as u8) < (w as u8) {
        let mut k = held;
        loop {
            k += 1;
            let at = class.first(k);
            // SAFETY: the title's texinfo; `tex_mip_class_level_bytes(its first dword, level
            // entry)`.
            let level = unsafe {
                t.call2(
                    t.m.calls.level_bytes,
                    u64::from(get::<u32>(texinfo)),
                    u64::from(at),
                )
            } as u32;
            if slices != 0 {
                let part = level & 0xFFF_0000;
                let mut from = 0u32;
                for slice in 0..u32::from(slices) {
                    let to = u32::from(class.offset(at))
                        .wrapping_add(slice.wrapping_mul(u32::from(class.stride())))
                        << 12;
                    // 0x43C4B41
                    t.read(handle, texinfo, at, from, to, part);
                    from = from.wrapping_add(part);
                }
            }
            if k == w {
                break;
            }
        }
    }
    t.layer.issued(handle);
}

fn drop_levels(t: &At, entry: Entry, counter: &mut i32, releases: &mut Vec<u64>) -> Done<()> {
    let texinfo = entry.texinfo();
    let slot = t.slot(texinfo);
    let (cur, w) = (entry.cur(), entry.wanted());
    if cur == 0 && w == 0 {
        // 0x43C4F03
        if slot.dword8() == 0 && slot.texture() != 0 {
            t.release_ref(slot.texture());
            slot.set_texture(0);
            slot.set_resident(0);
        }
        return Ok(());
    }
    let class = t.class(texinfo);
    let n = class.n();
    let keep = if n >= cur {
        // 0x43C4F1E
        if w != 0 {
            return Err(Unreached {
                at: 0x43C_4F4E,
                what: "a whole set dropped to some levels",
                refused: None,
            });
        }
        let size = t.round_size(whole_bytes(class, cur));
        // 0x43C4F49
        let texture = slot.texture();
        if let Some(bytes) = release_whole(t, memory(texture), size, releases) {
            *counter = counter.wrapping_sub(bytes as i32);
        }
        set_memory(texture, 0);
        entry.memory() != 0 || slot.dword8() != 0
    } else if w == 0 {
        // 0x43C4EC9
        let (dword8, memory) = (slot.dword8(), entry.memory());
        free_texture_va(t, slot.texture(), releases);
        memory != 0 || dword8 != 0
    } else {
        // 0x43C4F6D
        let handle = memory(slot.texture());
        set_levels(t, handle, class.first(w));
        t.layer.issued(handle);
        if u32::from(slot.resident()) > w {
            slot.set_resident(w);
        }
        return Ok(());
    };
    if keep {
        // 0x43C4F88
        t.take_storage(slot.texture(), 0);
        t.set_min_mip(slot.texture(), 0);
    } else {
        // 0x43C4F5F
        t.release_ref(slot.texture());
        slot.set_texture(0);
    }
    slot.set_resident(0);
    Ok(())
}

fn free_texture_va(t: &At, texture: u64, releases: &mut Vec<u64>) {
    let handle = memory(texture);
    if handle != 0 {
        release_in_place(t, handle, releases);
        set_memory(texture, 0);
    }
}

/// In place of `tex_mip_release_levels_q(texinfo, entry)` 0x121C70.
pub(super) extern "win64" fn release_levels(texinfo: u64, entry: u64) -> u64 {
    let t = at();
    let began = Instant::now();
    let released = release_levels_with(t, texinfo as usize, Entry(entry as usize));
    t.state.pace.spent(t.tick(), began.elapsed(), 0);
    released
}

fn release_levels_with(t: &At, texinfo: usize, entry: Entry) -> u64 {
    let cur = entry.cur();
    if cur == 0 {
        return 0;
    }
    let w = entry.wanted();
    let slot = t.slot(texinfo);
    let class = t.class(texinfo);
    let n = class.n();
    let mut releases = Vec::new();
    if n >= cur {
        // 0x121D40
        slot.set_requested(w);
        slot.pending().fetch_sub(1, Ordering::SeqCst);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
            let first = slot.shown(class);
            if class.late_view() {
                // 0x121E9A
                t.set_min_mip(slot.texture(), first);
            } else {
                // 0x121E82
                t.slot_set_min_mip(texinfo, first);
            }
        }
        let size = t.round_size(whole_bytes(class, entry.cur()));
        // 0x121EE7
        release_whole_to_pool(t, entry.memory(), size, &mut releases);
    } else if n >= w {
        // 0x121CD4
        slot.set_requested(w);
        slot.pending().fetch_sub(1, Ordering::SeqCst);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
            // 0x121DF5
            t.slot_set_min_mip(texinfo, slot.shown(class));
        }
        let at = class.first(entry.cur());
        let bytes = ((u32::from(class.offset(at)) + u32::from(class.pages(at))) << 12)
            .wrapping_add(0xFFFF)
            & 0x3FFF_0000;
        // 0x121E56, 0x121E62
        release_in_place(t, entry.memory(), &mut releases);
        // 0x121E73
        t.pool_release(u64::from(bytes));
    }
    t.layer.release(&releases);
    0
}

/// In place of `tex_mip_release_ready_q(class key, levels, old memory)` 0x4FD2620.
pub(super) extern "win64" fn release_ready(key: u64, levels: u64, old: u64) -> u64 {
    release_ready_with(at(), key, levels, old)
}

fn release_ready_with(t: &At, key: u64, levels: u64, old: u64) -> u64 {
    let cur = (levels & 7) as u32;
    if cur == 0 {
        return 1;
    }
    let class = t.class_of(key as u32);
    let n = class.n();
    if n < cur && u64::from(n) < levels >> 61 {
        return 1;
    }
    // 0x4FD2697
    let Some(old) = as_handle(old, "a releasing job's old memory") else {
        return 1;
    };
    u64::from(!t.layer.reads_pending(old))
}

/// In place of `tex_mip_drop_ready_q(texinfo, levels)` 0x4FD26E0.
pub(super) extern "win64" fn drop_ready(texinfo: u64, levels: u64) -> u64 {
    drop_ready_with(at(), texinfo as usize, levels)
}

fn drop_ready_with(t: &At, texinfo: usize, levels: u64) -> u64 {
    let (cur, w) = ((levels & 7) as u32, (levels >> 61) as u32);
    if cur == 0 && w == 0 {
        return 1;
    }
    let class = t.class(texinfo);
    if class.n() < cur {
        // 0x4FD2783
        if class.slices() == 0 {
            return 1;
        }
    } else if w != 0 {
        // 0x4FD272C
        return 1;
    }
    // 0x4FD2818, 0x4FD2762
    let Some(handle) = as_handle(
        memory(t.slot(texinfo).texture()),
        "a dropping texture's memory",
    ) else {
        return 1;
    };
    u64::from(!t.layer.reads_pending(handle))
}

/// In place of `tex_mip_swap_in_levels(texinfo, entry)` 0x43C4BF0.
pub(super) extern "win64" fn swap_in(texinfo: u64, entry: u64) -> u64 {
    let t = at();
    let began = Instant::now();
    swap_levels(t, texinfo as usize, Entry(entry as usize));
    t.state.pace.spent(t.tick(), began.elapsed(), 0);
    0
}

fn swap_levels(t: &At, texinfo: usize, entry: Entry) {
    let slot = t.slot(texinfo);
    let texture = slot.texture();
    if texture == 0 {
        return;
    }
    let (cur, w) = (entry.cur(), entry.wanted());
    let class = t.class(texinfo);
    let n = class.n();
    let moves = cur != 0 && (n >= cur || n >= w);
    let next = if moves { entry.memory() } else { memory(texture) };
    if streamed::is_handle(next) {
        t.layer.make_now(next);
    }
    if moves {
        let old = memory(texture);
        let pitch = if n >= cur {
            // 0x43C4C78
            let bytes = if n >= w {
                whole_bytes(class, w)
            } else {
                class.size().wrapping_sub(u32::from(class.base()))
            };
            bytes >> 10
        } else {
            // 0x43C4C9C
            4 * u32::from(class.pages(class.first(w)))
        };
        set_memory(texture, entry.memory());
        // SAFETY: the title's texture: the word +0xC and the dword +8.
        unsafe {
            let at = texture as usize;
            put::<u16>(at + 0xC, get::<u16>(at + 0xC) & 0xF000 | 0x400);
            put::<u32>(at + 8, pitch);
        }
        entry.set_memory(old);
        slot.pending().fetch_add(1, Ordering::SeqCst);
    } else {
        // 0x43C4C52
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
        }
        entry.set_memory(0);
        slot.set_requested(entry.wanted());
    }
    // 0x43C4D1E
    if !class.late_view() || entry.memory() == 0 {
        // 0x43C4D8B
        t.set_min_mip(slot.texture(), slot.shown(class));
    }
}

/// In place of `tex_mip_slot_free_memory_q(texinfo, &slot.texture) -> texture` 0x516B5D0.
pub(super) extern "win64" fn slot_free_memory(texinfo: u64, at_texture: u64) -> u64 {
    slot_free_memory_with(at(), texinfo as usize, at_texture as usize)
}

fn slot_free_memory_with(t: &At, texinfo: usize, at_texture: usize) -> u64 {
    // SAFETY: the title's slot field.
    let texture = unsafe { get::<u64>(at_texture) };
    let index = slot_index(texinfo);
    if memory(texture) != 0 {
        let class = t.class(texinfo);
        let slot = t.slot(texinfo);
        let requested = u32::from(slot.requested());
        let in_place = if requested != 0 {
            class.n() < requested
        } else {
            class.n() == 0
        };
        let mut releases = Vec::new();
        if in_place {
            // 0x516B649
            free_texture_va(t, texture, &mut releases);
        } else {
            // SAFETY: the title's texinfo; `tex_mip_slot_requested_bytes_q(its first dword, slot
            // index)`.
            let bytes = unsafe {
                t.call2(
                    t.m.calls.requested_bytes,
                    u64::from(get::<u32>(texinfo)),
                    u64::from(index),
                )
            } as u32;
            let size = t.round_size(bytes);
            // 0x516B682, 0x516B69D
            let owner = slot.texture();
            release_whole_to_pool(t, memory(owner), size, &mut releases);
            set_memory(owner, 0);
        }
        t.layer.release(&releases);
    }
    t.record_detail_drop(texinfo, index, 0);
    // SAFETY: as above; `tex_mip_slot_push_free_q(texinfo)`.
    unsafe {
        put::<u64>(at_texture, 0);
        t.call1(t.m.calls.push_free, texinfo as u64);
    }
    texture
}

impl At {
    fn set_slot_drop(&self, slot_index: u16, drop: u8) {
        if slot_index == 0 {
            return;
        }
        let cell = &self.state.slot_drop[usize::from(slot_index)];
        if cell.load(Ordering::Relaxed) != drop {
            cell.store(drop, Ordering::Release);
        }
    }

    fn slot_drop(&self, slot_index: u16) -> u8 {
        self.state.slot_drop[usize::from(slot_index)].load(Ordering::Acquire)
    }

    fn record_detail_drop(&self, texinfo: usize, slot_index: u16, drop: u8) {
        let state = &self.state;
        if drop != 0 || state.texinfo_drop_len.load(Ordering::Acquire) != 0 {
            let mut map = locked(&state.texinfo_drop);
            if drop != 0 {
                map.insert(texinfo, drop);
            } else {
                map.remove(&texinfo);
            }
            state.texinfo_drop_len.store(map.len(), Ordering::Release);
        }
        self.set_slot_drop(slot_index, drop);
    }

    fn sync_slot_drop(&self, texinfo: usize) {
        let slot_index = slot_index(texinfo);
        if slot_index == 0 {
            return;
        }
        let drop = if self.state.texinfo_drop_len.load(Ordering::Acquire) != 0 {
            locked(&self.state.texinfo_drop)
                .get(&texinfo)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        self.set_slot_drop(slot_index, drop);
    }
}

/// In place of `tex_request_top_detail_q(request) -> code` 0x4DE7DA0: the title's code, `min(entries - 1, 3)`,
/// less the levels [`set_texture_detail`] drops from a request of [`LOWERED_GROUP`]. Every request's code is clamped to
/// it, so a texture asks for, holds and counts that many fewer top levels; one that has no levels to spare keeps its smallest.
pub(super) extern "win64" fn top_detail(request: u32) -> u32 {
    top_detail_with(at(), request, DETAIL_DROP.load(Ordering::Relaxed))
}

fn top_detail_with(t: &At, request: u32, detail_drop: u8) -> u32 {
    // SAFETY: the title's request rows, whose 8-byte texinfos a live request names.
    let row = unsafe {
        get::<usize>(t.addr(t.m.globals.request_rows) + 8 * ((request >> 15) & 0xFF) as usize)
    };
    let texinfo = row + 8 * (request & 0x7FFF) as usize;
    let drop = if request >> 29 == LOWERED_GROUP {
        detail_drop
    } else {
        0
    };
    t.record_detail_drop(texinfo, slot_index(texinfo), drop);
    u32::from(lowered_top(t.class(texinfo).entries(), drop))
}

fn lowered_top(entries: u32, drop: u8) -> u8 {
    (entries.wrapping_sub(1) as u8).min(3).saturating_sub(drop)
}

/// Bits 29..32 of a request: the group texture detail lowers, three in four requests in the city. The other groups
/// (the player's among them) wait for their full top level: lowered, the title shows a placeholder model in their place.
const LOWERED_GROUP: u32 = 5;

/// In place of `tex_mip_slot_is_ready_q(key, slot, code) -> ready` 0x55CC120: the title checks
/// `min(entries, code + 1) <= min(requested, resident)`. When [`top_detail`] lowered this slot's
/// texture by `drop`, the slot caps at `min(entries - 1, 3) - drop + 1` levels and can never
/// satisfy an unclamped `code`, stalling callers that wait on it (such as the pause map's outfit
/// preview). Clamp only by the drop actually applied to that slot so unlowered requests still wait
/// for their full top level and settled slots do not stall after a runtime `texture_detail` rise.
pub(super) extern "win64" fn mip_ready(key: u32, slot_index: u16, code: u8) -> u8 {
    mip_ready_with(at(), key, slot_index, code)
}

fn mip_ready_with(t: &At, key: u32, slot_index: u16, code: u8) -> u8 {
    let slot = t.slot_at(slot_index);
    let shown = slot.requested().min(slot.resident());
    let entries = t.class_of(key).entries();
    let want = entries.min(u32::from(code) + 1);
    let need = match t.slot_drop(slot_index) {
        0 => want,
        drop => want.min(u32::from(lowered_top(entries, drop)) + 1),
    };
    u8::from(need <= u32::from(shown))
}

pub(super) fn replaced(m: &Mips) -> [(&'static str, &Function, usize); 8] {
    [
        (
            "mips.residency_update",
            &m.residency_update,
            residency_update as *const () as usize,
        ),
        (
            "mips.release_levels",
            &m.release_levels,
            release_levels as *const () as usize,
        ),
        (
            "mips.release_ready",
            &m.release_ready,
            release_ready as *const () as usize,
        ),
        (
            "mips.drop_ready",
            &m.drop_ready,
            drop_ready as *const () as usize,
        ),
        ("mips.swap_in", &m.swap_in, swap_in as *const () as usize),
        (
            "mips.slot_free_memory",
            &m.slot_free_memory,
            slot_free_memory as *const () as usize,
        ),
        ("mips.top_detail", &m.top_detail, top_detail as *const () as usize),
        ("mips.mip_ready", &m.mip_ready, mip_ready as *const () as usize),
    ]
}

#[cfg(test)]
#[path = "residency_tests.rs"]
mod tests;
