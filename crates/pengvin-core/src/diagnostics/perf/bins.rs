use super::{Bin, Frames, round};

const FLOOR: u32 = 17;
const STEPS: u32 = 5;
const OCTAVES: u32 = 15;
pub const BINS: usize = (OCTAVES << STEPS) as usize + 1;

pub fn bin_of(ns: u64) -> usize {
    if ns < 1 << FLOOR {
        return 0;
    }
    let exponent = 63 - ns.leading_zeros();
    if exponent >= FLOOR + OCTAVES {
        return BINS - 1;
    }
    let step = (ns >> (exponent - STEPS)) & ((1 << STEPS) - 1);
    (((exponent - FLOOR) << STEPS) + step as u32) as usize
}

pub fn floor_ns(bin: usize) -> u64 {
    let bin = bin.min(BINS - 1) as u64;
    let exponent = (bin >> STEPS) + u64::from(FLOOR);
    let step = bin & ((1 << STEPS) - 1);
    (1 << exponent) + (step << (exponent - u64::from(STEPS)))
}

#[derive(Clone)]
pub struct Histogram {
    counts: Box<[u32; BINS]>,
    sums: Box<[u64; BINS]>,
    total: u64,
    total_ns: u64,
    max_ns: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            counts: Box::new([0; BINS]),
            sums: Box::new([0; BINS]),
            total: 0,
            total_ns: 0,
            max_ns: 0,
        }
    }
}

impl Histogram {
    pub fn record(&mut self, ns: u64) {
        if ns == 0 {
            return;
        }
        let bin = bin_of(ns);
        self.counts[bin] = self.counts[bin].saturating_add(1);
        self.sums[bin] += ns;
        self.total += 1;
        self.total_ns += ns;
        self.max_ns = self.max_ns.max(ns);
    }

    pub fn count(&self) -> u64 {
        self.total
    }

    pub fn total_ns(&self) -> u64 {
        self.total_ns
    }

    pub fn from_bins(bins: &[Bin]) -> Self {
        let mut histogram = Self::default();
        for bin in bins {
            let index = usize::from(bin.bin).min(BINS - 1);
            let ns = bin.us.saturating_mul(1000);
            histogram.counts[index] = histogram.counts[index].saturating_add(bin.frames);
            histogram.sums[index] += ns;
            histogram.total += u64::from(bin.frames);
            histogram.total_ns += ns;
            if bin.frames != 0 {
                histogram.max_ns = histogram.max_ns.max(ns / u64::from(bin.frames));
            }
        }
        histogram
    }

    pub fn bins(&self) -> Vec<Bin> {
        (0..BINS)
            .filter(|&bin| self.counts[bin] != 0)
            .map(|bin| Bin {
                bin: bin as u16,
                frames: self.counts[bin],
                us: self.sums[bin] / 1000,
            })
            .collect()
    }

    fn mean_ns(&self, bin: usize) -> f64 {
        self.sums[bin] as f64 / f64::from(self.counts[bin])
    }

    fn slowest_mean_ns(&self, divisor: u64) -> Option<f64> {
        if self.total < divisor {
            return None;
        }
        let wanted = self.total.div_ceil(divisor);
        let mut left = wanted;
        let mut sum = 0.0;
        for bin in (0..BINS).rev() {
            let count = u64::from(self.counts[bin]);
            if count == 0 {
                continue;
            }
            if count >= left {
                sum += self.mean_ns(bin) * left as f64;
                break;
            }
            sum += self.sums[bin] as f64;
            left -= count;
        }
        Some(sum / wanted as f64)
    }

    fn rank_ns(&self, rank: u64) -> f64 {
        let mut seen = 0;
        for bin in 0..BINS {
            let count = u64::from(self.counts[bin]);
            if count == 0 {
                continue;
            }
            seen += count;
            if seen >= rank {
                return self.mean_ns(bin);
            }
        }
        self.max_ns as f64
    }

    fn quantile_ms(&self, share: f64, minimum: u64) -> Option<f64> {
        if self.total < minimum {
            return None;
        }
        let rank = ((self.total as f64 * share).ceil() as u64).max(1);
        Some(round(self.rank_ns(rank) * 1e-6, 3))
    }

    pub fn median_ns(&self) -> Option<f64> {
        (self.total != 0).then(|| self.rank_ns(self.total.div_ceil(2)))
    }

    pub fn frames(&self) -> Option<Frames> {
        if self.total == 0 || self.total_ns == 0 {
            return None;
        }
        Some(Frames {
            count: self.total,
            fps: round(self.total as f64 * 1e9 / self.total_ns as f64, 2),
            low_1: self.slowest_mean_ns(100).map(|ns| round(1e9 / ns, 2)),
            low_01: self.slowest_mean_ns(1000).map(|ns| round(1e9 / ns, 2)),
            p50_ms: round(self.rank_ns(self.total.div_ceil(2)) * 1e-6, 3),
            p95_ms: self.quantile_ms(0.95, 20),
            p99_ms: self.quantile_ms(0.99, 100),
            p999_ms: self.quantile_ms(0.999, 1000),
            max_ms: round(self.max_ns as f64 * 1e-6, 3),
        })
    }
}

pub fn frames_from_sorted(sorted: &[u64]) -> Option<Frames> {
    let summary = crate::bench_stats::summarize_intervals(sorted.iter().copied())?;
    let rank = ((sorted.len() as f64 * 0.95).ceil() as usize).max(1);
    Some(Frames {
        count: summary.interval_count,
        fps: round(summary.mean_fps, 2),
        low_1: summary.low_1_percent_fps.map(|fps| round(fps, 2)),
        low_01: summary.low_0_1_percent_fps.map(|fps| round(fps, 2)),
        p50_ms: round(summary.median_frame_ms, 3),
        p95_ms: (sorted.len() >= 20).then(|| round(sorted[rank - 1] as f64 * 1e-6, 3)),
        p99_ms: summary.p99_frame_ms.map(|ms| round(ms, 3)),
        p999_ms: summary.p999_frame_ms.map(|ms| round(ms, 3)),
        max_ms: round(summary.max_frame_ms, 3),
    })
}
