//! Splits a capture folder (cards.pack + index.tsv) into shipped parts, or verifies a folder.
//! usage: cargo run --release --example cards_split -- split <src> <dst> [max_part_bytes]   (default 90 MB)
//!        cargo run --release --example cards_split -- verify <dir>   (every index row reads back, sha ok, decodes)
use cac_ui::capture_cache::{self as cc, CaptureCache};
use std::path::Path;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    match (a.get(1).map(|s| s.as_str()), a.get(2), a.get(3)) {
        (Some("split"), Some(s), Some(d)) => {
            let max = a.get(4).map_or(90_000_000, |v| v.parse().expect("max_part_bytes"));
            let (rows, parts) = cc::split_dir(Path::new(s), Path::new(d), max).expect("split");
            println!("{rows} rows, {parts} parts");
        }
        (Some("verify"), Some(d), _) => {
            let (c, l) = CaptureCache::load_dir(Path::new(d)).expect("load");
            let keys = c.keys();
            let bad = keys.iter().filter(|k| c.row(**k).is_some_and(|r| r.qc == cc::Qc::Ok) && c.picture_for(**k).is_none()).count();
            println!("{} rows ({} bad lines), unreadable ok rows: {bad}", keys.len(), l.bad);
            if bad > 0 || l.bad > 0 {
                std::process::exit(1);
            }
        }
        _ => eprintln!("usage: cards_split split <src> <dst> [max] | verify <dir>"),
    }
}
