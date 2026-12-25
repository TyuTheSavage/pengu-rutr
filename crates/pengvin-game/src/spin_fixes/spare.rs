use std::sync::Mutex;

use crate::constant_heap::{CHUNK, tail};

const FRAMES_KEPT: usize = 4;
const MOST_CHUNKS: usize = 8;
const WIDEST: u64 = 64 << 10;

struct Frame {
    epoch: u32,
    chunks: Vec<(usize, usize)>,
    current: usize,
    next: usize,
}

static FRAMES: Mutex<[Frame; FRAMES_KEPT]> = Mutex::new(
    [const {
        Frame {
            epoch: 0,
            chunks: Vec::new(),
            current: 0,
            next: 0,
        }
    }; FRAMES_KEPT],
);

fn aligned(from: usize, align: u64, origin: u64) -> usize {
    let past = (from as i64)
        .wrapping_sub(origin as i64)
        .rem_euclid(align as i64);
    from + if past == 0 {
        0
    } else {
        (align as i64 - past) as usize
    }
}

impl Frame {
    fn take(
        &mut self,
        size: usize,
        align: u64,
        origin: u64,
        mut more: impl FnMut() -> Option<(usize, usize)>,
    ) -> Option<usize> {
        loop {
            if let Some(&(start, bytes)) = self.chunks.get(self.current) {
                let at = aligned(self.next.max(start), align, origin);
                if at + size <= start + bytes {
                    self.next = at + size;
                    return Some(at);
                }
                self.current += 1;
                self.next = 0;
                continue;
            }
            if self.chunks.len() == MOST_CHUNKS {
                return None;
            }
            self.chunks.push(more()?);
        }
    }
}

pub(super) fn take(epoch: u32, size: usize, align: u64, origin: u64, heap: usize) -> Option<usize> {
    if size + WIDEST as usize > CHUNK || align == 0 || align > WIDEST {
        return None;
    }
    let mut frames = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    let held: usize = frames.iter().map(|frame| frame.chunks.len()).sum();
    let frame = &mut frames[epoch as usize % FRAMES_KEPT];
    if frame.epoch != epoch {
        frame.epoch = epoch;
        frame.current = 0;
        frame.next = 0;
    }
    let chunks = frame.chunks.len();
    let at = frame.take(size, align, origin, tail);
    if at.is_none() || frame.chunks.len() != chunks {
        tracing::info!(
            heap,
            size,
            frame_mb = frame.chunks.len() * CHUNK >> 20,
            held_mb = (held + frame.chunks.len() - chunks) * CHUNK >> 20,
            given = at.is_some(),
            "frame heap: the title filled it, this frame goes on in the overflow"
        );
    }
    at
}
