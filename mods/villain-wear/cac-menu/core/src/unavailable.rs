//! Items the title does not load by default (owner 12-11, findings/DO-fur-on-lucia.md, findings/DQ-unloaded-packs.md):
//! their metaped records live only in packs.rpf "0DRP" content packs that the title streams on demand, so the fit
//! lookup and INSERT_OUTFIT_COLLECTION_ITEM refuse them on both bodies. `villain-wear-unavailable.tsv` (beside the DLL)
//! lists them: `item<TAB>reason<TAB>owner_model_key`, `#` starts a comment. The menu hides their cards unless "Show unavailable" is on;
//! shown, they carry a "Not loaded in this game" note and are never previewed.

use std::collections::HashMap;

/// The file beside the DLL.
pub const FILE: &str = "villain-wear-unavailable.tsv";

/// The card note of an unavailable item.
pub const NOTE: &str = "Not loaded in this game";

/// item -> reason (the file's second column, may be empty).
pub type Unavailable = HashMap<u32, String>;

/// Parses the file: (table, numbers of the lines that could not be read). An id is 8 hex digits, `0x` allowed.
pub fn parse(text: &str) -> (Unavailable, Vec<usize>) {
    let mut out = Unavailable::new();
    let mut bad = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        // item<TAB>reason[<TAB>owner_model_key ...]: later columns (the pack owner, DQ s8.1) are not the reason
        let mut cols = line.split('\t');
        let id = cols.next().unwrap_or("").trim();
        let id = id.strip_prefix("0x").or_else(|| id.strip_prefix("0X")).unwrap_or(id);
        match u32::from_str_radix(id, 16) {
            Ok(v) if v != 0 && id.len() <= 8 => {
                out.insert(v, cols.next().unwrap_or("").trim().to_string());
            }
            _ => bad.push(n + 1),
        }
    }
    (out, bad)
}
