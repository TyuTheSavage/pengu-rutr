use std::collections::VecDeque;

use pengvin_core::diagnostics::perf::{Memory, Minute, Periodic, Trend, confidence, round32};

const MINUTE_GAMEPLAY_MS: u32 = 30_000;
const EDGE: usize = 10;
const CLUSTER_MS: u32 = 250;
const GAP_MS: u32 = 120_000;
const PERIOD_MS: std::ops::RangeInclusive<f64> = 500.0..=120_000.0;
const GAPS: usize = 8;
const TOLERANCE: f64 = 0.12;

pub fn mean_draws(minutes: &[Minute]) -> Option<u32> {
    let (sum, weight) = minutes
        .iter()
        .filter_map(|minute| Some((minute.draws?, minute.frames?.count)))
        .fold((0u128, 0u128), |(sum, weight), (draws, frames)| {
            (
                sum + u128::from(draws) * u128::from(frames),
                weight + u128::from(frames),
            )
        });
    (weight != 0).then(|| (sum / weight) as u32)
}

fn slope(points: impl Iterator<Item = (f64, f64)> + Clone) -> Option<f32> {
    let count = points.clone().count();
    if count < EDGE * 2 {
        return None;
    }
    let n = count as f64;
    let mean_x = points.clone().map(|(x, _)| x).sum::<f64>() / n;
    let mean_y = points.clone().map(|(_, y)| y).sum::<f64>() / n;
    let spread = points
        .clone()
        .map(|(x, _)| (x - mean_x).powi(2))
        .sum::<f64>();
    if spread <= 0.0 {
        return None;
    }
    let covariance = points
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>();
    Some(round32(covariance / spread, 3))
}

fn hours(minute: &Minute) -> f64 {
    f64::from(minute.at) / 3600.0
}

pub fn trend(minutes: &[Minute], epochs: impl Iterator<Item = (u16, u64)>) -> Option<Trend> {
    let (epoch, _) = epochs.max_by_key(|(_, gameplay_ns)| *gameplay_ns)?;
    let of_epoch = || minutes.iter().filter(move |minute| minute.epoch == epoch);
    let played: Vec<&Minute> = of_epoch()
        .filter(|minute| minute.gameplay_ms >= MINUTE_GAMEPLAY_MS && minute.frames.is_some())
        .collect();
    if played.len() < EDGE * 2 {
        return None;
    }
    let edge = |minutes: &[&Minute]| {
        let frames: u64 = minutes
            .iter()
            .filter_map(|minute| minute.frames)
            .map(|frames| frames.count)
            .sum();
        let ms: u64 = minutes
            .iter()
            .map(|minute| u64::from(minute.gameplay_ms))
            .sum();
        let lows: Vec<f64> = minutes
            .iter()
            .filter_map(|minute| minute.frames?.low_1)
            .collect();
        let hitches: u64 = minutes.iter().map(|minute| u64::from(minute.hitches)).sum();
        (
            round32(frames as f64 * 1000.0 / ms.max(1) as f64, 2),
            (!lows.is_empty()).then(|| round32(lows.iter().sum::<f64>() / lows.len() as f64, 2)),
            round32(hitches as f64 * 3_600_000.0 / ms.max(1) as f64, 1),
        )
    };
    let (early_fps, early_low_1, early_hitches_per_hour) = edge(&played[..EDGE]);
    let (late_fps, late_low_1, late_hitches_per_hour) = edge(&played[played.len() - EDGE..]);
    let memory = |pick: fn(&Memory) -> Option<u32>| {
        slope(of_epoch().filter_map(move |minute| {
            Some((hours(minute), f64::from(pick(minute.memory.as_ref()?)?)))
        }))
    };
    let first = played[0].at;
    let last = played[played.len() - 1].at;
    Some(Trend {
        epoch,
        minutes: played.len().min(usize::from(u16::MAX)) as u16,
        hours: round32(f64::from(last - first + 60) / 3600.0, 2),
        early_fps,
        late_fps,
        early_low_1,
        late_low_1,
        early_hitches_per_hour,
        late_hitches_per_hour,
        fps_per_hour: slope(
            played
                .iter()
                .filter_map(|minute| Some((hours(minute), minute.frames?.fps))),
        )?,
        low_1_per_hour: slope(
            played
                .iter()
                .filter_map(|minute| Some((hours(minute), minute.frames?.low_1?))),
        ),
        rss_mib_per_hour: memory(|memory| memory.rss_mib),
        swap_mib_per_hour: memory(|memory| memory.swap_mib),
        vram_mib_per_hour: memory(|memory| memory.vram_mib),
        gtt_mib_per_hour: memory(|memory| memory.gtt_mib),
        evicted_mib_per_hour: memory(|memory| memory.evicted_mib),
    })
}

pub fn periodic(times: &VecDeque<u32>) -> Option<Periodic> {
    let mut clusters: Vec<u32> = Vec::new();
    for &at in times {
        if clusters
            .last()
            .is_none_or(|&last| at.saturating_sub(last) > CLUSTER_MS)
        {
            clusters.push(at);
        }
    }
    let mut gaps: Vec<f64> = clusters
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .filter(|&gap| gap <= GAP_MS)
        .map(f64::from)
        .collect();
    if gaps.len() < GAPS {
        return None;
    }
    gaps.sort_by(f64::total_cmp);
    let period = gaps[gaps.len() / 4];
    if !PERIOD_MS.contains(&period) {
        return None;
    }
    let near = |gap: f64| {
        (1..=3).any(|beats| (gap - period * f64::from(beats)).abs() <= period * TOLERANCE)
    };
    let matched = gaps.iter().filter(|&&gap| near(gap)).count() as u32;
    let single = gaps
        .iter()
        .filter(|&&gap| (gap - period).abs() <= period * TOLERANCE)
        .count();
    if matched * 5 < gaps.len() as u32 * 3 || single * 3 < gaps.len() {
        return None;
    }
    let exact: Vec<f64> = gaps
        .iter()
        .copied()
        .filter(|&gap| (gap - period).abs() <= period * TOLERANCE)
        .collect();
    Some(Periodic {
        period_ms: (exact.iter().sum::<f64>() / exact.len() as f64).round() as u32,
        events: clusters.len() as u32,
        matched,
        confidence: confidence(matched, gaps.len() as u32),
    })
}
