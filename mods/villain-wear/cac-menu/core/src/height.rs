//! Model heights, as INFORMATION ONLY (owner 12-11: "I want to be able to modify character height so making 90% of
//! Lucia height the limit doesn't sit right with me"): nothing here gates anything; the adults gate is the known child
//! signifiers (`crate::people::child_signifier`). Kept for display, logs and other agents' tools (the parlour).
//!
//! Source: the model's size factor (model data + 0x1CC, the factor the title multiplies the posed skeleton with; Modmee
//! plugin.cpp `frame_of` / `src_stature`, KLVS and Z-ROX, GPL-3.0-or-later: player_lucia 0.942, cs_mandy 1.000; body
//! length = factor x 1.435 m), read live from the peds in the world (dll preview_copy `pool_frames`), cached per model in
//! `villain-wear-heights.tsv` beside the DLL.

use std::collections::HashMap;


/// A share of Lucia's height (information: `tall_enough`; NOT a gate).
pub const ADULT_RATIO: f32 = 0.9;
/// The file beside the DLL that keeps measured factors.
pub const FILE: &str = "villain-wear-heights.tsv";
/// Most models the file keeps.
pub const MAX_ROWS: usize = 20_000;

/// A size factor the title can hold (Modmee `frame_of` takes 0.8 .. 1.25; anything else is a bad read).
pub fn valid(frame: f32) -> bool {
    frame.is_finite() && (0.8..=1.25).contains(&frame)
}

/// Measured size factors per model key, as kept in `FILE` (`key_hex factor`, `#` comments). Reading never fails: a
/// bad line or a factor out of range is skipped and counted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HeightBook {
    frames: HashMap<u64, f32>,
    pub skipped: usize,
}

impl HeightBook {
    pub fn new() -> HeightBook {
        HeightBook::default()
    }

    pub fn parse(text: &str) -> HeightBook {
        let mut b = HeightBook::new();
        for line in text.lines().take(MAX_ROWS * 2) {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut w = line.split_whitespace();
            let key = w.next().map(|k| k.trim_start_matches("0x")).and_then(|k| u64::from_str_radix(k, 16).ok());
            let f = w.next().and_then(|f| f.parse::<f32>().ok());
            match (key, f) {
                (Some(k), Some(f)) if k != 0 && valid(f) && b.frames.len() < MAX_ROWS => {
                    b.frames.insert(k, f);
                }
                _ => b.skipped += 1,
            }
        }
        b
    }

    pub fn serialize(&self) -> String {
        let mut rows: Vec<(&u64, &f32)> = self.frames.iter().collect();
        rows.sort_by_key(|r| *r.0);
        let mut t = String::from("# villain-wear heights: model key, size factor (model data +0x1CC; Lucia 0.942). Written by the DLL.\n");
        for (k, f) in rows {
            t.push_str(&format!("{k:016x} {f:.4}\n"));
        }
        t
    }

    /// Keeps a measure; false when it is not valid or nothing changed.
    pub fn set(&mut self, model: u64, frame: f32) -> bool {
        if model == 0 || !valid(frame) || (self.frames.len() >= MAX_ROWS && !self.frames.contains_key(&model)) {
            return false;
        }
        self.frames.insert(model, frame) != Some(frame)
    }
}
