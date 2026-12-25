use super::*;

const MIB: u64 = 1 << 20;
const HEAP: u64 = 0x2_0000_0000;
/// Series X's slot 2: 2,199 MiB, 34 chunks and a short one of 23 MiB.
const SERIES_X: u64 = 0x8970_0000;

#[derive(Default)]
struct Fake {
    commits: Vec<(u64, u64, bool)>,
    releases: Vec<(u64, u64, bool)>,
    refuse: bool,
}

impl Backing for Fake {
    fn commit(&mut self, at: u64, len: u64, cpu_only: bool) -> bool {
        if self.refuse {
            return false;
        }
        self.commits.push((at, len, cpu_only));
        true
    }

    fn release(&mut self, at: u64, len: u64, cpu_only: bool) {
        self.releases.push((at, len, cpu_only));
    }
}

/// A `sysMemPool2Allocator`: 0xa0 bytes, base at +0x20, capacity at +0x30.
struct Guest(Box<[u64; 20]>);

impl Guest {
    fn new(base: u64, capacity: u64) -> Self {
        let mut g = Box::new([0u64; 20]);
        g[BASE / 8] = base;
        g[CAPACITY / 8] = capacity;
        Guest(g)
    }

    fn at(&self) -> usize {
        self.0.as_ptr() as usize
    }

    fn field(&self, at: usize) -> u64 {
        // SAFETY: the box is live.
        unsafe { read(self.at(), at) }
    }
}

fn heap(capacity: u64) -> (Heap<Fake>, Guest) {
    let mut h = Heap::new(Fake::default());
    h.reserved(HEAP, capacity);
    (h, Guest::new(HEAP, capacity))
}

fn low(h: &mut Heap<Fake>, g: &Guest, size: u64, align: u64) -> u64 {
    // SAFETY: the guest object is live.
    unsafe { h.alloc_low(g.at(), size, align, false) }
}

#[test]
fn small_allocations_share_one_chunk_backed_once_and_given_back_with_the_last() {
    let (mut h, g) = heap(SERIES_X);
    let a = low(&mut h, &g, 0x1000, 0x100);
    let b = low(&mut h, &g, 3 * MIB, 0x10000);
    assert_eq!(a, HEAP);
    assert!(b >= a + 0x1000 && b.is_multiple_of(0x10000) && b + 3 * MIB <= HEAP + CHUNK);
    assert_eq!(h.backing.commits, [(HEAP, CHUNK, false)]);
    assert_eq!(g.field(ALLOCATED), 0x1000 + 3 * MIB);
    assert_eq!(g.field(END_OFFSET), SERIES_X);

    // SAFETY: the guest object is live.
    unsafe { h.free(g.at(), a) };
    assert!(h.backing.releases.is_empty(), "b still lives in the chunk");
    // SAFETY: as above.
    unsafe { h.free(g.at(), b) };
    assert_eq!(h.backing.releases, [(HEAP, CHUNK, false)]);
    assert_eq!(g.field(ALLOCATED), 0);
    let s = h.stats();
    assert_eq!((s.gpu_bytes, s.gpu_peak, s.live), (0, CHUNK, 0));
    assert_eq!(
        low(&mut h, &g, 0x1000, 0x100),
        HEAP,
        "the freed chunk is the first again"
    );
}
