const NONE: u64 = 0;
const LEAST: usize = 64;

#[derive(Clone, Copy)]
struct Head {
    handle: u64,
    node: u32,
}

pub(super) struct Heads {
    slots: Box<[Head]>,
    len: usize,
}

impl Heads {
    pub(super) fn new() -> Self {
        Self {
            slots: Self::empty(LEAST),
            len: 0,
        }
    }

    fn empty(slots: usize) -> Box<[Head]> {
        vec![
            Head {
                handle: NONE,
                node: 0
            };
            slots
        ]
        .into_boxed_slice()
    }

    #[inline]
    fn first(&self, handle: u64) -> usize {
        let mixed = handle.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (mixed >> 32) as usize & (self.slots.len() - 1)
    }

    #[inline]
    pub(super) fn line(&self, handle: u64) -> *const u8 {
        (&raw const self.slots[self.first(handle)]).cast()
    }

    #[inline]
    fn place(&self, handle: u64) -> Result<usize, usize> {
        let mut i = self.first(handle);
        loop {
            let held = self.slots[i].handle;
            if held == handle {
                return Ok(i);
            }
            if held == NONE {
                return Err(i);
            }
            i = (i + 1) & (self.slots.len() - 1);
        }
    }

    pub(super) fn get(&self, handle: u64) -> Option<u32> {
        self.place(handle)
            .ok()
            .filter(|_| handle != NONE)
            .map(|i| self.slots[i].node)
    }

    pub(super) fn contains(&self, handle: u64) -> bool {
        self.place(handle).is_ok()
    }

    #[inline]
    pub(super) fn set(&mut self, handle: u64, node: u32) -> Option<u32> {
        let i = match self.place(handle) {
            Ok(i) => return Some(std::mem::replace(&mut self.slots[i].node, node)),
            Err(i) => i,
        };
        self.slots[i] = Head { handle, node };
        self.len += 1;
        if self.len * 2 > self.slots.len() {
            self.grow();
        }
        None
    }

    fn grow(&mut self) {
        let wider = Self::empty(self.slots.len() * 2);
        for head in std::mem::replace(&mut self.slots, wider) {
            if head.handle != NONE
                && let Err(i) = self.place(head.handle)
            {
                self.slots[i] = head;
            }
        }
    }

    #[inline]
    pub(super) fn remove(&mut self, handle: u64) -> bool {
        let Ok(mut hole) = self.place(handle) else {
            return false;
        };
        let mask = self.slots.len() - 1;
        let mut i = hole;
        loop {
            i = (i + 1) & mask;
            let head = self.slots[i];
            if head.handle == NONE {
                break;
            }
            if i.wrapping_sub(self.first(head.handle)) & mask >= i.wrapping_sub(hole) & mask {
                self.slots[hole] = head;
                hole = i;
            }
        }
        self.slots[hole].handle = NONE;
        self.len -= 1;
        true
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, u32)> {
        self.slots
            .iter()
            .filter(|head| head.handle != NONE)
            .map(|head| (head.handle, head.node))
    }
}
