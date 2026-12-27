//! The pager's two entry points over a resource map: every chunk of it gets its memory or
//! none does, and its chunks go back.

use super::{BIG, Counters, Host, Kind, PAGE, Pager, SLOT, round64k, slots_for};

#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    pub size: u64,
    pub physical: Option<Kind>,
    kind: Kind,
}

impl Chunk {
    pub fn new(size: u64, physical: Option<Kind>) -> Self {
        Self { size, physical, kind: physical.unwrap_or(Kind::Cpu) }
    }

    pub fn virtual_for_card(size: u64, kind: Kind) -> Self {
        Self { size, physical: None, kind }
    }

    pub fn resized(self, size: u64) -> Self {
        Self { size, ..self }
    }

    pub fn kind(self) -> Kind {
        self.kind
    }
}

impl<H: Host> Pager<H> {
    /// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of the map gets
    /// its memory, or none does. The addresses, in the map's order (virtual chunks then
    /// physical ones), or `None` if the map is refused. The caller holds the title's lock.
    pub fn alloc_map(&mut self, t: &mut impl Counters, chunks: &[Chunk]) -> Option<Vec<usize>> {
        // The title's estimate before any hand-out: blocks by their 64 KiB, the slots of
        // the small chunks (4 KiB each, summed in 32 bits) by the 64 KiB pages they would
        // fill together.
        let (mut slots, mut blocks) = (0u32, 0u64);
        for &Chunk { size: s, .. } in chunks {
            if s.wrapping_add(4095) < 0x10000 {
                slots = slots.wrapping_add((s.wrapping_add(4095) & 0xF000) as u32);
            } else {
                blocks = blocks.wrapping_add(round64k(s));
            }
        }
        let total = blocks.wrapping_add(u64::from(slots.wrapping_add(0xFFFF) & 0xFFFF_0000));
        if t.used().wrapping_add(total) > t.budget() {
            t.starve();
            self.refuse_budget(total);
            return None;
        }
        let mut at = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let s = chunk.size;
            let got = if s < BIG {
                self.slots(t, slots_for(s), chunk.kind())
            } else {
                self.block(round64k(s), chunk.kind())
            };
            let Some(got) = got else { break };
            at.push(got);
        }
        if at.len() < chunks.len() {
            // What was handed out goes back, the last first; the title's count keeps only
            // what its small pages did.
            for i in (0..at.len()).rev() {
                let s = chunks[i].size;
                if s < BIG {
                    self.unslot(t, at[i], slots_for(s), "a refused map's hand-out back");
                } else {
                    let _ = self.unblock(
                        at[i],
                        round64k(s),
                        chunks[i].kind(),
                        "a refused map's hand-out back",
                    );
                }
            }
            self.tally.refused_maps += 1;
            return None;
        }
        for chunk in chunks {
            let s = chunk.size;
            let kind = chunk.kind();
            if s >= BIG {
                t.set_used(t.used().wrapping_add(round64k(s)));
                match kind {
                    Kind::Cpu => self.tally.blocks_cpu += 1,
                    Kind::Gpu => self.tally.blocks_gpu += 1,
                    Kind::Range => self.tally.blocks_range += 1,
                }
            } else {
                match kind {
                    Kind::Cpu => self.tally.slots_cpu += 1,
                    Kind::Gpu => self.tally.slots_gpu += 1,
                    Kind::Range => self.tally.slots_range += 1,
                }
            }
        }
        t.peak();
        Some(at)
    }

    pub fn free_chunk(&mut self, t: &mut impl Counters, at: usize, chunk: Chunk, kept: u16) {
        let size = chunk.size;
        if kept != 0 {
            return self.trim(t, at, size, kept);
        }
        let kind = chunk.kind();
        if size < BIG {
            self.unslot(t, at, slots_for(size), "a map's small chunk");
            match kind {
                Kind::Cpu => self.tally.freed_slots_cpu += 1,
                Kind::Gpu => self.tally.freed_slots_gpu += 1,
                Kind::Range => self.tally.freed_slots_range += 1,
            }
            return;
        }
        let bytes = round64k(size);
        if self.unblock(at, bytes, kind, "a map's chunk").is_none() {
            return;
        }
        t.set_used(t.used().wrapping_sub(bytes));
        match kind {
            Kind::Cpu => self.tally.freed_cpu += 1,
            Kind::Gpu => self.tally.freed_gpu += 1,
            Kind::Range => self.tally.freed_range += 1,
        }
        if chunk.physical.is_some() {
            self.host.unmapped(at, bytes as usize);
        }
    }

    /// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots (the title's
    /// release of a map with a page count): the 64 KiB pages past the kept slots' go back
    /// (and leave the title's count), and the kept slots' last page becomes a small page
    /// whose slots past them go back.
    fn trim(&mut self, t: &mut impl Counters, at: usize, size: u64, kept: u16) {
        self.tally.trims += 1;
        let keep = (u64::from(kept) << 12).wrapping_add(0xFFFF) & 0x1FFF_0000;
        let gone = (size.wrapping_add(4095) & !0xFFFF).wrapping_sub(keep);
        if size >= BIG {
            let block = self
                .page_of(at)
                .filter(|&p| self.address(p) == at)
                .and_then(|p| self.blocks.get(&p).copied());
            let Some(b) = block else {
                self.breach(format_args!(
                    "a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"
                ));
                return;
            };
            if b.committed != 1 || gone != 0 {
                // The title's trim writer trims chunks of at most 64 KiB, which are one
                // page.
                self.breach(format_args!(
                    "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; \
                     the chunk is kept whole",
                    b.committed
                ));
                return;
            }
            if kept & 0xF != 0 {
                self.unslot(
                    t,
                    at + (usize::from(kept) << 12),
                    16 - u32::from(kept & 0xF),
                    "a trim",
                );
            }
            return;
        }
        // A chunk of slots: the slots past the kept ones go back. Under 61441 bytes the
        // title's own arithmetic would also give back a range of pages that is not there
        // (its 64 KiB rounding of the size is 0 and of the kept slots is not).
        if gone != 0 {
            self.breach(format_args!(
                "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would \
                 mishandle; its slots past those go back"
            ));
        }
        let n = slots_for(size);
        if u32::from(kept) < n {
            self.unslot(
                t,
                at + (usize::from(kept) << 12),
                n - u32::from(kept),
                "a trim of a small chunk",
            );
        }
    }
}

const _: () = assert!(PAGE == 16 * SLOT);
