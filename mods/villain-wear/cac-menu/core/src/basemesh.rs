//! Base-item grouping hints, loaded from `catalog-basemesh.tsv` (made by `tools/gen_basemesh.py`). The browser shows
//! one card per base item and its colours and patterns as variations; this table says which catalog items share a base
//! when the item name alone does not tell. Plain tab-separated text, `#` starts a comment line:
//!
//! `item(8 hex)  base(key)  evidence(mesh|name|split)  kind(solid|pattern|empty)`
//!
//! The table never changes an item: every variation keeps its exact catalog item id, nothing merges ids. It only
//! moves items between cards:
//! - no file, or no row for an item: the item groups by name (category, name, body), as before;
//! - `name`: the name grouping is confirmed; the item stays in its name group;
//! - `mesh`: the item shares a base mesh with other items, possibly of other names; its name group may join the base;
//! - `split`: the item leaves its name group for its base group.
//!
//! `kind` says whether the item's variation is a solid colour or a pattern (it overrides guessing from the label).
//! Unknown evidence or kind words are skipped and counted (a newer generator must not switch grouping off); a bad
//! item hash, a missing field, an over-long line or too many rows is an error, like the catalog parser.

use std::collections::HashMap;

use crate::catalog::{ParseError, MAX_ITEMS, MAX_LINE};

/// Longest base key kept (longer keys are an error: the key is an identifier, not text).
pub const MAX_BASE_KEY: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    /// The same base mesh: may merge items across names.
    Mesh,
    /// The name grouping, confirmed: no change.
    Name,
    /// Not like the rest of its name group: moved to its base group.
    Split,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariantKind {
    Solid,
    Pattern,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseRow {
    pub base: String,
    pub evidence: Evidence,
    /// `None` when the file leaves it empty: the label decides.
    pub kind: Option<VariantKind>,
}

#[derive(Clone, Debug, Default)]
pub struct BaseTable {
    rows: HashMap<u32, BaseRow>,
    skipped: usize,
    duplicates: usize,
}

impl BaseTable {
    pub fn new() -> BaseTable {
        BaseTable::default()
    }

    pub fn from_tsv(text: &str) -> Result<BaseTable, ParseError> {
        let mut t = BaseTable::new();
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut rows = 0usize;
        for (n, line) in text.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.len() > MAX_LINE {
                return Err(ParseError { line: n + 1, what: "line too long" });
            }
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            rows += 1;
            if rows > MAX_ITEMS {
                return Err(ParseError { line: n + 1, what: "too many items" });
            }
            let f: Vec<&str> = line.splitn(5, '\t').collect();
            if f.len() < 3 {
                return Err(ParseError { line: n + 1, what: "fewer than 3 fields" });
            }
            let hex = f[0].trim();
            let hex = hex.strip_prefix("0x").or_else(|| hex.strip_prefix("0X")).unwrap_or(hex);
            if hex.is_empty() || hex.len() > 8 {
                return Err(ParseError { line: n + 1, what: "bad item hash" });
            }
            let id = u32::from_str_radix(hex, 16).map_err(|_| ParseError { line: n + 1, what: "bad item hash" })?;
            let base = f[1].trim();
            if base.is_empty() || base.len() > MAX_BASE_KEY || base.chars().any(|c| c.is_control()) {
                return Err(ParseError { line: n + 1, what: "bad base key" });
            }
            let evidence = match f[2].trim() {
                "mesh" => Evidence::Mesh,
                "name" => Evidence::Name,
                "split" => Evidence::Split,
                _ => {
                    t.skipped += 1;
                    continue;
                }
            };
            let kind = match f.get(3).map(|k| k.trim()).unwrap_or("") {
                "" => None,
                "solid" => Some(VariantKind::Solid),
                "pattern" => Some(VariantKind::Pattern),
                _ => {
                    t.skipped += 1;
                    continue;
                }
            };
            if t.rows.contains_key(&id) {
                // first row wins, like the catalog
                t.duplicates += 1;
                continue;
            }
            t.rows.insert(id, BaseRow { base: base.to_string(), evidence, kind });
        }
        Ok(t)
    }

    pub fn get(&self, id: u32) -> Option<&BaseRow> {
        self.rows.get(&id)
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Rows with an evidence or kind word this parser does not know (ignored).
    pub fn skipped(&self) -> usize {
        self.skipped
    }

    /// Rows whose item id was already given (the first row is kept).
    pub fn duplicates(&self) -> usize {
        self.duplicates
    }
}

/// A Menyoo numbered name ("Bob Hairstyle #01"): each number is its own piece in the source, so such items are never
/// merged by the base table (their rows are ignored).
pub fn is_numbered_name(name: &str) -> bool {
    let t = name.trim_end();
    match t.rfind('#') {
        Some(i) => {
            let digits = &t[i + 1..];
            !digits.is_empty() && digits.len() <= 4 && digits.bytes().all(|b| b.is_ascii_digit())
        }
        None => false,
    }
}
