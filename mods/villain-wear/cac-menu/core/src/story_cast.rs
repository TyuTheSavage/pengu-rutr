//! The story cast (owner 12-12): characters a lead is dressed as the Protagonist Swap way (the lead keeps its own model
//! and rig and wears the character's look). Only models NOT in this table use the real model change.
//! Table: `villain-wear-story-cast.tsv` (tools/gen_story_cast.py, from Protagonist Swap's roster.rs), matched by model
//! key, never by name (six roster ids differ from the cs_ model names).

use std::collections::HashMap;

pub const FILE: &str = "villain-wear-story-cast.tsv";

#[derive(Default, Debug, Clone)]
pub struct StoryCast {
    ids: HashMap<u64, String>,
}

impl StoryCast {
    /// `key_hex \t id \t name \t kind` lines; `#` comments and bad lines skipped (count returned).
    pub fn parse(text: &str) -> (StoryCast, usize) {
        let mut ids = HashMap::new();
        let mut bad = 0;
        for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let mut f = l.split('\t');
            let key = f.next().and_then(|k| u64::from_str_radix(k.trim_start_matches("0x"), 16).ok());
            let id = f.next().map(str::trim).filter(|i| !i.is_empty() && i.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'));
            match (key, id) {
                (Some(k), Some(i)) => {
                    ids.insert(k, i.to_string());
                }
                _ => bad += 1,
            }
        }
        (StoryCast { ids }, bad)
    }

    /// Protagonist Swap's id for a model key, when it is story cast.
    pub fn id_of(&self, key: u64) -> Option<&str> {
        self.ids.get(&key).map(String::as_str)
    }
}
