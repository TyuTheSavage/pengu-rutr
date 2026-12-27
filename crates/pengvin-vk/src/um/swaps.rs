use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

const KEPT: usize = 12;

struct Swap {
    at: usize,
    len: usize,
    card: bool,
    when: Instant,
}

struct Swaps {
    made: [u64; 2],
    last: VecDeque<Swap>,
}

static SWAPS: Mutex<Swaps> = Mutex::new(Swaps { made: [0; 2], last: VecDeque::new() });

pub(super) fn note(at: usize, len: usize, card: bool) {
    let mut swaps = SWAPS.lock().unwrap_or_else(PoisonError::into_inner);
    swaps.made[usize::from(card)] += 1;
    if swaps.last.len() == KEPT {
        swaps.last.pop_front();
    }
    swaps.last.push_back(Swap { at, len, card, when: Instant::now() });
}

pub fn told() -> String {
    let swaps = SWAPS.lock().unwrap_or_else(PoisonError::into_inner);
    let [ram, card] = swaps.made;
    let mut out = format!("streamed blocks: {card} went to the card's memory, {ram} went back to RAM");
    for swap in swaps.last.iter().rev() {
        let to = if swap.card { "the card" } else { "RAM" };
        let ago = swap.when.elapsed().as_secs_f64() * 1e3;
        let _ = write!(out, "\n  {:#x}+{:#x} to {to} {ago:.1} ms before", swap.at, swap.len);
    }
    out
}
