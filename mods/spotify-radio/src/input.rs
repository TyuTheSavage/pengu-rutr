// SPDX-License-Identifier: GPL-3.0-or-later
use std::collections::VecDeque;
#[derive(Default)]
pub struct Input {
    keys: [bool; 5],
    pads: [bool; 2],
    queue: VecDeque<(u32, u64)>,
    pub power: bool,
}
impl Input {
    fn push(&mut self, command: u32, now: u64) {
        if self.queue.len() < 32 {
            self.queue.push_back((command, now));
        }
    }
    pub fn keys(&mut self, held: &[u8], now: u64) {
        let ctrl = [0x11, 0xa2, 0xa3].iter().any(|v| held.contains(v));
        let shift = [0x10, 0xa0, 0xa1].iter().any(|v| held.contains(v));
        let alt = [0x12, 0xa4, 0xa5].iter().any(|v| held.contains(v));
        for (i, (key, command)) in [(b'L', 1), (b'J', 2), (b'K', 3), (b'H', 6), (b'P', 7)]
            .into_iter()
            .enumerate()
        {
            let down = held.contains(&key)
                && match command {
                    1 | 2 => true,
                    3 => ctrl && alt,
                    _ => ctrl && shift,
                };
            if down && !self.keys[i] {
                self.push(command, now);
            }
            self.keys[i] = down;
        }
    }
    pub fn pad(&mut self, buttons: u32, now: u64) {
        // PengVIn GameInput: A=bit 2, B=bit 3, X=bit 4.
        self.power = buttons & (1 << 2) != 0;
        for (i, mask) in [1 << 3, 1 << 4].into_iter().enumerate() {
            let down = buttons & mask != 0;
            if down && !self.pads[i] {
                self.push(i as u32 + 1, now);
            }
            self.pads[i] = down;
        }
    }
    pub fn drain(&mut self, now: u64, eligible: bool) -> Vec<u32> {
        self.queue
            .drain(..)
            .filter_map(|(command, at)| {
                (eligible && now >= at && now - at <= 250_000_000).then_some(command)
            })
            .collect()
    }
}
