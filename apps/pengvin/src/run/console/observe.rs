//! Observe the same base presents as the benchmark, without taking over its sampler.
use pengvin_core::bench_stats::{self, Present, Segment, SegmentWindow};
use pengvin_core::console::{Command, Error, Events, Feed, Handler, Job, Outcome, Registry};
use pengvin_gpu::frame::{PRESENTS, monotonic_ns};
use serde_json::json;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

static SETTINGS: Feed<(&'static str, Option<toml::Value>)> = Feed::new();

pub(crate) fn changed(key: &'static str, value: &Option<toml::Value>) {
    SETTINGS.publish(|| (key, value.clone()));
}

fn memory(_: &Registry, args: &[String]) -> Outcome {
    if !args.is_empty() {
        return Err(Error::new("invalid_arguments", "Expected no arguments"));
    }
    let mut result = json!(pengvin_gpu::vk::memory::snapshot());
    let budget = pengvin_gpu::device_budget();
    result["vram_bytes"] = json!(budget.map(|v| v.0));
    result["budget_bytes"] = json!(budget.map(|v| v.1));
    // Streamed textures the card reads from its own memory. A block the pager had to take
    // back reads from RAM until the title lets its chunks go, so a lower figure here after a
    // change is frame rate lost for the rest of the run.
    let pager = pengvin_gpu::pager_vram::counts();
    result["pager"] = json!({
        "pressure": format!("{:?}", pager.pressure).to_lowercase(),
        "card_bytes": pager.bound * pengvin_gpu::pager_vram::BLOCK as u64,
        "blocks_on_card": pager.bound,
        "binds": pager.binds,
        "unbinds": pager.unbinds,
        "budget_skips": pager.budget_skips,
    });
    Ok(result)
}

fn receive<T>(rx: &Receiver<T>, wait: Duration) -> Result<Option<T>, Error> {
    match rx.recv_timeout(wait) {
        Ok(v) => Ok(Some(v)),
        Err(RecvTimeoutError::Timeout) => Ok(None),
        Err(RecvTimeoutError::Disconnected) => Err(Error::new(
            "overflow",
            "The client fell behind the event stream",
        )),
    }
}

fn summarize(samples: Vec<Present>, window: SegmentWindow, vram: Option<u64>) -> Outcome {
    let intervals = bench_stats::frame_intervals(samples.into_iter().map(|p| (p, ())), window);
    let stats =
        bench_stats::summarize_intervals(intervals.map(|(i, _)| i.frame_ns)).ok_or_else(|| {
            Error::new(
                "no_frames",
                "No consecutive accepted presents in the measurement window",
            )
        })?;
    Ok(
        json!({"frames":stats.interval_count, "mean_fps":stats.mean_fps,
        "low_1_fps":stats.low_1_percent_fps,"low_0_1_fps":stats.low_0_1_percent_fps,
        "vram_bytes":vram,"duration_ns":window.duration_ns(),"source":"base_presents"}),
    )
}

fn measure(args: &[String]) -> Result<Job, Error> {
    let seconds = match args {
        [n] => n.parse::<u64>().ok().filter(|v| (1..=300).contains(v)),
        _ => None,
    }
    .ok_or_else(|| Error::new("invalid_arguments", "Choose 1 to 300 whole seconds"))?;
    let rx = PRESENTS.subscribe(4096);
    let start_ns = monotonic_ns();
    let window = SegmentWindow {
        segment: Segment::Measured,
        start_ns,
        end_ns: start_ns + seconds * 1_000_000_000,
    };
    Ok(Box::new(move |_| {
        let mut samples = Vec::new();
        while let Some(sample) = receive(
            &rx,
            Duration::from_nanos(window.end_ns.saturating_sub(monotonic_ns())),
        )? {
            if sample.at_ns >= window.end_ns {
                break;
            }
            samples.push(sample);
        }
        drop(rx);
        summarize(samples, window, pengvin_gpu::device_budget().map(|v| v.0))
    }))
}

fn watch(args: &[String]) -> Result<Events, Error> {
    match args {
        [name] if name == "settings" => {
            let rx = SETTINGS.subscribe(256);
            Ok(Box::new(move |wait| {
                Ok(receive(&rx, wait)?
                    .map(|(key, value)| json!({"event":"settings","key":key,"value":value})))
            }))
        }
        [name] if name == "frames" => {
            let rx = PRESENTS.subscribe(1024);
            Ok(Box::new(move |wait| {
                Ok(receive(&rx, wait)?.map(
                    |p| json!({"event":"frames","id":p.id,"at_ns":p.at_ns,"accepted":p.accepted}),
                ))
            }))
        }
        _ => Err(Error::new("invalid_arguments", "Choose settings or frames")),
    }
}

pub(super) fn register(registry: &mut Registry) {
    let memory = Command {
        name: "memory.tell",
        alias: "memory",
        help: "Report image blocks, targets and device-local memory in bytes.",
        arguments: json!([]),
        changes_state: false,
        benchmark_safe: true,
        confirmation: "never",
        handler: Handler::Query(memory),
    };
    for command in [
        Command {
            name: "frames.measure",
            alias: "measure",
            help: "Measure base FPS and card memory over SECONDS.",
            arguments: json!([{"name":"SECONDS","type":"integer","min":1,"max":300,"required":true}]),
            handler: Handler::Deferred(measure),
            ..memory
        },
        Command {
            name: "console.watch",
            alias: "watch",
            help: "Stream settings changes or base presents.",
            arguments: json!([{"name":"TOPIC","type":"choice","values":["settings","frames"],"required":true}]),
            handler: Handler::Subscribe(watch),
            ..memory
        },
        memory,
    ] {
        registry.register(command).expect("unique observer command");
    }
}
