//! Exact S27, sibling and consumer dispatch shapes in an existing recording.
//! Usage: s27_saved_laps RECORDING FIRST_FRAME LAST_FRAME (inclusive).
use pengvin_profile::read::Recording;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
#[derive(Default)]
struct Row {
    ns: Vec<u64>,
    details: BTreeMap<u64, u64>,
    per_frame: BTreeMap<u64, u64>,
    kinds: BTreeMap<String, u64>,
    reversed: u64,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("expected RECORDING FIRST LAST".into());
    }
    let first: u64 = args[1].parse()?;
    let last: u64 = args[2].parse()?;
    if first > last {
        return Err("reversed frame bounds".into());
    }
    let rec = Recording::open(Path::new(&args[0]))?;
    let (from, to) = rec.span(first, last)?;
    let frames = rec.frames_in(from, to).len();
    let card = rec.card();
    assert!(frames > 0 && card.calibrated && card.stamped_lists > 0);
    let wanted: BTreeSet<u64> = [0xdfd3007e, 0x0a129c54, 0x60c14790].into_iter().collect();
    let mut rows: BTreeMap<u64, Row> = BTreeMap::new();
    card.commands(&rec, from, to.saturating_add(1_000_000_000), |c| {
        if c.frame < first
            || c.frame > last
            || c.isolated
            || rec.steady_stamps(c.frame) != Some(true)
        {
            return;
        }
        let ids = card.programs_of(c.state);
        for id in ids.iter().filter(|id| wanted.contains(id)) {
            assert_eq!(ids.len(), 1, "unexpected multi-program dispatch");
            let row = rows.entry(*id).or_default();
            row.ns.push(c.took());
            *row.details.entry(c.detail).or_default() += 1;
            *row.per_frame.entry(c.frame).or_default() += 1;
            *row.kinds
                .entry(c.kind.map_or("unknown", |k| k.name()).to_owned())
                .or_default() += 1;
            row.reversed += u64::from(c.ended < c.began);
        }
    });
    if !rows.contains_key(&0xdfd3007e) {
        return Err("no stamped S27 commands in the requested range".into());
    }
    let out: Vec<_> = rows
        .into_iter()
        .map(|(id, mut row)| {
            row.ns.sort_unstable();
            let count = row.ns.len();
            let total: u64 = row.ns.iter().sum();
            let quantile =
                |p: f64| row.ns[((count - 1) as f64 * p).round() as usize] as f64 / 1000.0;
            let mut calls = BTreeMap::new();
            for n in row.per_frame.values() {
                *calls.entry(*n).or_insert(0u64) += 1;
            }
            let thresholds: Vec<_> = [15u64, 30, 50, 60, 100, 200, 400]
                .into_iter()
                .map(|us| {
                    json!({
                        "threshold_us": us,
                        "at_or_below": row.ns.iter().filter(|ns| **ns <= us * 1000).count()
                    })
                })
                .collect();
            json!({
                "id": format!("{id:08x}"),
                "name": card.shaders.get(&id).map(|shader| &shader.name),
                "commands": count,
                "route_frames": frames,
                "frames_with_commands": row.per_frame.len(),
                "calls_per_frame_histogram": calls,
                "detail_histogram": row.details,
                "kinds": row.kinds,
                "reversed": row.reversed,
                "gpu_ns": total,
                "mean_us": total as f64 / count as f64 / 1000.0,
                "p01_us": quantile(0.01), "p05_us": quantile(0.05),
                "p50_us": quantile(0.5), "p95_us": quantile(0.95),
                "p99_us": quantile(0.99),
                "min_us": quantile(0.0), "max_us": quantile(1.0),
                "threshold_counts": thresholds
            })
        })
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"first":first,"last":last,"route_frames":frames,"rows":out})
        )?
    );
    Ok(())
}
