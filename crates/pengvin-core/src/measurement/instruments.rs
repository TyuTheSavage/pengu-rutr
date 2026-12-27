use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Instruments {
    pub configuration: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub shots: Vec<super::scene::Shot>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<super::scene::Shot>,
    pub pixels: usize,
    pub precompile_off: bool,
    pub audio_mute: Option<bool>,
    pub metrics: Vec<String>,
    pub parameters: BTreeMap<String, i64>,
    pub dispatch_samples: Option<u32>,
    pub dispatch_stride: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reading {
    pub metric: u16,
    pub at_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subject: Option<u32>,
    pub value: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Readings {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub full: Vec<Reduction>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub configuration: BTreeMap<String, String>,
    pub rows: Vec<Reading>,
    pub dropped: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reduction {
    pub samples: usize,
    pub value: Option<f64>,
}

impl Readings {
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
            && self.full.is_empty()
            && self.dropped == 0
            && self.configuration.is_empty()
    }
}

struct Recorder {
    inputs: Instruments,
    clock: Box<dyn Fn() -> u64 + Send + Sync>,
    rows: Mutex<Vec<Reading>>,
    totals: Vec<AtomicU64>,
    dropped: AtomicU64,
}

static ACTIVE: OnceLock<Recorder> = OnceLock::new();

#[derive(Clone, Copy)]
pub struct Metric(u16, &'static Recorder);

pub fn install(inputs: Instruments, clock: impl Fn() -> u64 + Send + Sync + 'static) {
    let totals = (0..inputs.metrics.len())
        .map(|_| AtomicU64::new(0))
        .collect();
    let _ = ACTIVE.set(Recorder {
        inputs,
        clock: Box::new(clock),
        rows: Mutex::new(Vec::new()),
        totals,
        dropped: AtomicU64::new(0),
    });
}

pub fn inputs() -> Option<&'static Instruments> {
    Some(&ACTIVE.get()?.inputs)
}

pub fn parameter(name: &str) -> Option<i64> {
    inputs()?.parameters.get(name).copied()
}

pub fn metric(name: &str) -> Option<Metric> {
    let active = ACTIVE.get()?;
    let index = active.inputs.metrics.iter().position(|s| s == name)?;
    Some(Metric(u16::try_from(index).ok()?, active))
}

impl Metric {
    pub fn record(self, value: f64) {
        self.record_at((self.1.clock)(), None, value);
    }

    pub fn record_of(self, subject: u32, value: f64) {
        self.record_at((self.1.clock)(), Some(subject), value);
    }

    pub fn record_at(self, at_us: u64, subject: Option<u32>, value: f64) {
        let Self(metric, recorder) = self;
        let mut rows = recorder.rows.lock().unwrap_or_else(|e| e.into_inner());
        if !value.is_finite() || rows.len() >= 4096 {
            recorder.dropped.fetch_add(1, Relaxed);
            return;
        }
        rows.push(Reading {
            metric,
            at_us,
            subject,
            value,
        });
    }

    pub fn add(self, amount: u64) {
        let counter = &self.1.totals[self.0 as usize];
        let _ = counter.try_update(Relaxed, Relaxed, |n| Some(n.max(1).saturating_add(amount)));
    }
}

pub struct Timer {
    metric: Metric,
    start: std::time::Instant,
    aggregate: bool,
}

impl Drop for Timer {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        if self.aggregate {
            self.metric.add(elapsed.as_nanos() as u64);
        } else {
            self.metric.record(elapsed.as_secs_f64() * 1e6);
        }
    }
}

pub fn sum_ns(name: &str) -> Option<Timer> {
    Some(Timer {
        metric: metric(name)?,
        start: std::time::Instant::now(),
        aggregate: true,
    })
}

pub fn span_us(name: &str) -> Option<Timer> {
    Some(Timer {
        metric: metric(name)?,
        start: std::time::Instant::now(),
        aggregate: false,
    })
}

pub fn timed<T>(name: &str, run: impl FnOnce() -> T) -> T {
    let _timer = sum_ns(name);
    run()
}

pub fn drain() -> Readings {
    let Some(recorder) = ACTIVE.get() else {
        return Readings::default();
    };
    let mut rows = std::mem::take(&mut *recorder.rows.lock().unwrap_or_else(|e| e.into_inner()));
    for (index, total) in recorder.totals.iter().enumerate() {
        let value = total.swap(0, Relaxed);
        if value > 0 {
            rows.push(Reading {
                metric: index as u16,
                at_us: (recorder.clock)(),
                subject: None,
                value: (value - 1) as f64,
            });
        }
    }
    Readings {
        rows,
        dropped: recorder.dropped.swap(0, Relaxed),
        ..Default::default()
    }
}
