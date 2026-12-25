mod model;
mod testing;

use std::rc::Rc;

use super::{
    Activity, App, BenchmarkMode, said,
    view::{self, s, strings},
};
use pengvin_gui::locale::en;
use crate::{
    graphics_ui,
    run::driver,
    settings::{self, FrameGeneration, Settings},
};
use model::{Candidate, Goal, Machine, Reading, Search, Setup};
use pengvin_game::resolution::{self, Fsr4Preset, Output, Upscaler};
use pengvin_gpu::vk::context::Adapter;
use pengvin_gui::{GraphicsChange, Optimizer, SetupChoice, TrialResult, slint::ComponentHandle};
pub(super) use testing::Outcome;

pub(super) struct Dialog {
    source: settings::Resolved,
    current: model::Current,
    original: String,
    machine: Machine,
    outputs: Vec<Output>,
    setup: Setup,
    review: Option<Review>,
}

#[derive(Clone)]
struct Review {
    search: Search,
    shown: Candidate,
    verified: Option<Reading>,
    verified_current: Option<Reading>,
}

impl Review {
    // The automatic batch has already checked that the current settings
    // are safe, compatible with the locks and different from the proposal.
    fn compare_full(&self) -> bool {
        self.verified.is_some()
            && self.verified_current.is_none()
            && !self.shown.original
            && self.search.comparison().is_some()
    }

    fn prefer_current(&self) -> bool {
        self.verified
            .zip(self.verified_current)
            .is_some_and(|(proposal, current)| !self.search.improves(proposal, current))
    }

    fn clear_verification(&mut self) {
        self.verified = None;
        self.verified_current = None;
    }

    // Rush hour can expose streaming pressure the short route missed. Offer
    // a separate trial without mixing the two routes' performance scores.
    fn adjustment(&self) -> Option<Candidate> {
        if let Some(full) = self.verified
            && full.uneven()
        {
            return self.search.lighter_trial(self.shown, full);
        }
        self.search.next()
    }
}

fn field<T: Copy + PartialEq>(
    key: &str,
    title: &str,
    values: &[T],
    choice: Option<T>,
    label: impl Fn(T) -> String,
    enabled: bool,
) -> SetupChoice {
    let mut labels = vec![en("Auto").to_owned()];
    labels.extend(values.iter().copied().map(&label));
    // A profile may refer to a removed component. Never display that lock as Auto.
    let selected = match choice {
        None => 0,
        Some(value) => match values.iter().position(|v| *v == value) {
            Some(i) => i + 1,
            None => {
                labels.push(said(en("{option} (unavailable)"), &[("option", &said(&label(value), &[]))]));
                values.len() + 1
            }
        },
    };
    SetupChoice {
        key: s(key),
        label: s(title),
        options: strings(labels),
        enabled,
        selected: selected as i32,
    }
}

fn generation_label(settings: &settings::Settings, generation: FrameGeneration) -> String {
    let frames = model::frame_count(settings, generation);
    match generation {
        FrameGeneration::Off => said(generation.label(), &[]),
        _ => format!("{} {frames}×", said(generation.label(), &[])),
    }
}

/// The driver a trial on `gpu` runs with. Trials pin the selected card even when the profile would use another one.
fn driver_for(gpu: &Adapter, settings: &Settings) -> (Settings, driver::Driver) {
    let mut settings = settings.clone();
    settings.driver.gpu = Some(pengvin_gpu::settings::Card {
        vendor: gpu.vendor,
        device: gpu.device,
    });
    let driver = driver::Driver::choose(&settings, &driver::gpus());
    (settings, driver)
}

impl Dialog {
    fn missing_driver(&self) -> Option<&'static str> {
        let (settings, driver) = driver_for(&self.machine.gpu, &self.source.settings);
        view::missing_driver(&settings, &driver)
    }

    fn qualities(&self) -> &'static [Fsr4Preset] {
        let options = Fsr4Preset::available(self.setup.upscaler.unwrap_or(Upscaler::Fsr4));
        if self.setup.quality.is_some_and(|q| !options.contains(&q)) {
            &Fsr4Preset::ALL
        } else {
            options
        }
    }

    fn fields(&self, ui: &Optimizer) {
        let Setup {
            output,
            upscaler,
            quality,
            generation,
        } = self.setup;
        let settings = &self.source.settings;
        let adjustable = match upscaler {
            Some(Upscaler::Off) => false,
            Some(Upscaler::Title) => settings.title.menu && settings.display.render_scale.is_none(),
            _ => true,
        };
        let (w, h) = self.machine.extent(settings, Output::Monitor);
        ui.set_fields(view::model(vec![
            field(
                "display.output",
                en("Output resolution"),
                &self.outputs,
                output,
                |v| match v {
                    Output::Monitor => said(en("Match monitor ({width} × {height})"), &[("width", &w.to_string()), ("height", &h.to_string())]),
                    Output::Size(x, y) => format!("{x} × {y}"),
                },
                true,
            ),
            field(
                "display.upscaler",
                en("Upscaler"),
                &self.machine.upscalers,
                upscaler,
                |v| v.label().into(),
                true,
            ),
            field(
                "display.upscaler_quality",
                en("Upscaling mode"),
                self.qualities(),
                quality,
                |v| {
                    let provider = upscaler.unwrap_or(Upscaler::Fsr4);
                    if !Fsr4Preset::available(provider).contains(&v) {
                        return en("Ultra Performance (unavailable)").into();
                    }
                    v.label(provider).into()
                },
                adjustable,
            ),
            field(
                "display.frame_generation",
                en("Frame generation"),
                &self.machine.generators,
                generation,
                |v| generation_label(settings, v),
                true,
            ),
        ]));
        ui.set_note(s(""));
    }

    fn pick(&mut self, field: i32, index: i32) {
        fn select<T: Copy>(values: &[T], choice: &mut Option<T>, index: i32) {
            if index == 0 {
                *choice = None;
            } else if let Some(value) = values.get((index - 1) as usize) {
                *choice = Some(*value);
            }
        }
        match field {
            0 => select(&self.outputs, &mut self.setup.output, index),
            1 => select(&self.machine.upscalers, &mut self.setup.upscaler, index),
            2 => select(self.qualities(), &mut self.setup.quality, index),
            3 => select(&self.machine.generators, &mut self.setup.generation, index),
            _ => {}
        }
    }

    fn suggest(&mut self, ui: &Optimizer) -> Result<(), String> {
        let target = ui.get_target();
        let fps = if target.trim().is_empty() {
            None
        } else {
            Some(
                target
                    .trim()
                    .parse::<u16>()
                    .ok()
                    .filter(|v| *v > 0)
                    .ok_or(en("Enter a positive FPS target or leave it blank."))?
                    as f64,
            )
        };
        let goal = Goal {
            priority: ui.get_priority().clamp(0, 4) as u8,
            fps,
            lows: ui.get_lows(),
        };
        let search = Search::new(&self.source.settings, &self.machine, self.setup, goal)?;
        let shown = search.next().ok_or(en("No compatible settings."))?;
        self.review = Some(Review {
            search,
            shown,
            verified: None,
            verified_current: None,
        });
        self.show(ui);
        Ok(())
    }

    fn changes(&self, candidate: Candidate) -> Vec<GraphicsChange> {
        let entries = self.source.entries();
        let mut rows = Vec::new();
        for (key, value) in candidate.edits(&self.source.settings, &self.machine, &self.current) {
            let entry = entries
                .iter()
                .find(|e| e.key == key)
                .expect("known graphics setting");
            let (before, after) = if key == "display.output" {
                let output_label = |output| match output {
                    Output::Monitor => en("Match monitor").to_owned(),
                    Output::Size(w, h) => format!("{w} × {h}"),
                };
                (
                    output_label(
                        self.source
                            .settings
                            .display
                            .output
                            .unwrap_or(Output::Monitor),
                    ),
                    output_label(candidate.output),
                )
            } else {
                let before = self
                    .current
                    .get(key)
                    .map_or_else(|| en("Default").into(), |v| graphics_ui::label(entry, v));
                (before, graphics_ui::label(entry, &value))
            };
            rows.push(GraphicsChange {
                label: s(&entry.title),
                before: s(before),
                after: s(after),
                key: s(key),
            });
        }
        rows
    }

    fn show(&self, ui: &Optimizer) {
        let Some(review) = &self.review else { return };
        let c = review.shown;
        let (w, h) = c.size;
        let (x, y) = c.render;
        let metric = said(if review.search.goal.lows { en("1% low") } else { en("Average") }, &[]);
        let target = review
            .search
            .goal
            .fps
            .map_or_else(|| said(en("Auto"), &[]), |v| said(en("{fps} FPS"), &[("fps", &format!("{v:.0}"))]));
        let mode = if c.upscaler == Upscaler::Off
            || c.upscaler == Upscaler::Title
                && (!self.source.settings.title.menu
                    || self.source.settings.display.render_scale.is_some())
        {
            ""
        } else {
            c.quality.label(c.upscaler).split(" (").next().unwrap_or("")
        };
        ui.set_summary(s(said(
            en("{width} × {height}  ·  {upscaler} {mode}  ·  FG {generation}  ·  {metric} target {target}"),
            &[
                ("width", &w.to_string()),
                ("height", &h.to_string()),
                ("upscaler", &said(c.upscaler.label(), &[])),
                ("mode", &said(mode, &[])),
                ("generation", &generation_label(&self.source.settings, c.generation)),
                ("metric", &metric),
                ("target", &target),
            ],
        )));
        ui.set_changes(view::model(self.changes(c)));
        let best = review
            .search
            .results
            .iter()
            .rev()
            .find(|(item, _)| *item == c)
            .map(|(_, r)| *r);
        let mut results = Vec::new();
        if let Some(reading) = best {
            let count = review.search.results.len();
            let title = if c.original {
                said(en("Current"), &[])
            } else if count > 1 {
                said(en("Best of {count}"), &[("count", &count.to_string())])
            } else {
                said(en("City test"), &[])
            };
            results.push(reading.row(&title, review.search.goal, false));
            if c.original {
                if let Some((_, other)) = review
                    .search
                    .results
                    .iter()
                    .find(|(trial, _)| !trial.original)
                {
                    results.push(other.row(&said(en("Suggestion"), &[]), review.search.goal, true));
                }
            } else if let Some(current) = review.search.comparison() {
                results.push(current.row(&said(en("Current"), &[]), review.search.goal, true));
            }
        }
        if let Some(reading) = review.verified {
            results.push(reading.row(&said(en("Rush hour"), &[]), review.search.goal, false));
        }
        if let Some(current) = review.verified_current {
            results.push(current.row(&said(en("Full · current"), &[]), review.search.goal, true));
        }
        if results.is_empty() {
            let estimate = review.search.estimate(c);
            let estimate = format!("{estimate:.0}");
            let (x, y) = (x.to_string(), y.to_string());
            let quality = said(c.texture_label(), &[]);
            let words = &[("fps", estimate.as_str()), ("width", &x), ("height", &y), ("quality", &quality)];
            ui.set_estimate(s(said(
                match (self.machine.rough(), review.search.goal.lows) {
                    (true, true) => en("Roughly {fps} 1% low FPS  ·  {width} × {height} internal  ·  {quality} textures"),
                    (true, false) => en("Roughly {fps} rendered FPS  ·  {width} × {height} internal  ·  {quality} textures"),
                    (false, true) => en("Estimated {fps} 1% low FPS  ·  {width} × {height} internal  ·  {quality} textures"),
                    (false, false) => en("Estimated {fps} rendered FPS  ·  {width} × {height} internal  ·  {quality} textures"),
                },
                words,
            )));
        }
        ui.set_results(view::model(results));
        ui.set_compare_current(review.compare_full());
        ui.set_prefer_current(review.prefer_current());
        ui.set_tested(best.is_some());
        let adjustment = best.and_then(|_| review.adjustment());
        ui.set_adjustment(adjustment.is_some());
        ui.set_restore(best.is_none() && review.search.best().is_some());
        let note = if review.prefer_current() {
            en("Keep your current settings for better results in Rush hour.").to_owned()
        } else if let Some(target) = review.search.goal.fps
            && let pengvin_game::frame_rate::Interval::Ms(ms) =
                self.source.settings.display.frame_interval
            && ms > 0.
            && 1000. / ms + 0.5 < target
        {
            said(en("Your profile caps play at {fps} FPS outside tests."), &[("fps", &format!("{:.0}", 1000. / ms))])
        } else if review.verified.or(best).is_some_and(|r| r.shader_hitch) {
            en("Retest to see if the hitch during shader compilation repeats.").to_owned()
        } else if let Some(reading) = review.verified.or(best)
            && let Some(lighter) = review.search.lighter_trial(c, reading)
            && adjustment == Some(lighter)
        {
            if let Some(used) = reading.card_peak_mib {
                said(
                    en("Try lighter streaming to free VRAM ({size} GiB used across all apps)."),
                    &[("size", &format!("{:.1}", used as f64 / 1024.))],
                )
            } else {
                en("Try lighter streaming to free video memory.").to_owned()
            }
        } else if best.is_none()
            && review.verified.is_none()
            && review
                .search
                .goal
                .fps
                .is_some_and(|fps| review.search.estimate(c) < fps)
        {
            en("The estimated frame rate falls short of your target.").to_owned()
        } else if best.is_none() && review.verified.is_none() && self.machine.rough() {
            en("Estimates for NVIDIA cards are rough. Run a test for a better suggestion.").to_owned()
        } else {
            String::new()
        };
        ui.set_note(s(note));
        ui.set_reviewing(true);
    }
}

impl Reading {
    fn row(self, label: &str, goal: Goal, comparison: bool) -> TrialResult {
        let fps = |value: Option<f64>| value.map_or_else(|| s("—"), |v| s(format!("{v:.1}")));
        let shortfall = goal
            .fps
            .zip(self.metric(goal))
            .map(|(target, actual)| target - actual);
        TrialResult {
            name: s(label),
            average: fps(Some(self.average)),
            low: fps(self.low),
            displayed: fps(self.displayed),
            hitches: self.hitches.try_into().unwrap_or(i32::MAX),
            worst: s(format!("{:.0} ms", self.worst_ms)),
            vram: self
                .peak_vram_mib
                .map_or_else(|| s("—"), |mib| s(format!("{:.1} GiB", mib as f64 / 1024.))),
            target: match shortfall {
                Some(n) if n > 0. => s(format!("−{n:.1} FPS")),
                Some(_) => s(said(en("Met"), &[])),
                None => s("—"),
            },
            missed: shortfall.is_some_and(|n| n > 0.),
            comparison,
        }
    }
}

impl App {
    fn optimizer_ui(&self) -> Optimizer<'_> {
        self.ui.global::<Optimizer>()
    }

    fn open_optimizer(&self) -> Result<(), String> {
        self.write_quick(true)
            .map_err(|why| why.message().to_owned())?;
        let state = self.state.borrow();
        if !state.pending_quick.is_empty() {
            return Err(en("Wait for your settings to finish saving.").into());
        }
        let (source, original) =
            settings::resolve_snapshot(state.config.as_deref(), state.profile.as_deref(), &[])
                .map_err(|why| why.message().to_owned())?;
        let gpu = state
            .gpus
            .get(state.gpu)
            .ok_or(en("Wait for graphics card detection to finish."))?
            .clone();
        let selected = source
            .settings
            .display
            .monitor
            .as_ref()
            .and_then(|name| {
                state
                    .monitors
                    .iter()
                    .position(|(id, _)| id == name.as_str())
            })
            .unwrap_or(0);
        let monitor = state
            .monitor_sizes
            .get(selected)
            .copied()
            .flatten()
            .filter(|&(w, h)| w > 0 && h > 0)
            .or_else(resolution::automatic_output)
            .unwrap_or_else(resolution::default_output);
        let (settings, driver) = driver_for(&gpu, &source.settings);
        let machine = Machine::detect(gpu, driver.label(&settings), monitor, &source.settings);
        let setup = Setup::from_settings(&source.settings);
        let mut outputs = machine.outputs();
        if let Some(current) = setup.output
            && !outputs.contains(&current)
        {
            outputs.insert(1, current);
        }
        let ui = self.optimizer_ui();
        let memory = machine.gpu.local_vram_mib;
        let vram = if memory > 0 {
            format!("  ·  {}", said(en("{memory} GB VRAM"), &[("memory", &format!("{:.0}", memory as f64 / 1024.))]))
        } else {
            String::new()
        };
        ui.set_hardware(s(format!(
            "{}{}  ·  {}",
            super::gpu_label(&machine.gpu, None),
            vram,
            said(en("{count} CPU threads"), &[("count", &machine.threads.to_string())])
        )));
        ui.set_name(s(""));
        ui.set_target(s(""));
        ui.set_priority(2);
        ui.set_lows(false);
        ui.set_limit(3);
        ui.set_reviewing(false);
        let dialog = Dialog {
            current: model::current(&source),
            source,
            original,
            machine,
            setup,
            outputs,
            review: None,
        };
        dialog.fields(&ui);
        *self.optimizer.borrow_mut() = Some(dialog);
        ui.set_opened(true);
        Ok(())
    }

    fn close_optimizer(&self) {
        self.optimizer_ui().set_opened(false);
        self.optimizer.borrow_mut().take();
    }

    fn save_optimizer(&self, new: bool) {
        if !self.app().get_free() {
            return;
        }
        let ui = self.optimizer_ui();
        let name = ui.get_name();
        let to = new.then(|| name.trim());
        {
            let borrow = self.optimizer.borrow();
            let Some(dialog) = borrow.as_ref() else {
                return;
            };
            let Some(review) = &dialog.review else { return };
            let source = &dialog.source;
            if self.state.borrow().profile != source.profile {
                ui.set_note(s(en("The profile changed. Reopen the optimizer.")));
                return;
            }
            let edits = review
                .shown
                .edits(&source.settings, &dialog.machine, &dialog.current);
            if let Err(why) = settings::save_optimized(
                &source.file,
                &dialog.original,
                source.profile.as_deref(),
                to,
                &edits,
            ) {
                let prefix = format!("{}: ", source.file.display());
                ui.set_note(s(why
                    .message()
                    .strip_prefix(&prefix)
                    .unwrap_or(why.message())));
                return;
            }
        }
        self.close_optimizer();
        if let Some(name) = to {
            self.state.borrow_mut().profile = Some(name.to_owned());
            self.remember_profile();
        }
        self.wrote(Ok(()));
        self.success(en("Optimized settings saved.").into());
    }

    pub(super) fn wire_optimizer(self: &Rc<Self>) {
        let ui = self.optimizer_ui();
        let me = self.clone();
        ui.on_open(move || {
            if me.app().get_free()
                && let Err(why) = me.open_optimizer()
            {
                me.app().set_message(s(why));
            }
        });
        let me = self.clone();
        ui.on_pick(move |field, index| {
            if let Some(dialog) = me.optimizer.borrow_mut().as_mut() {
                dialog.pick(field, index);
                dialog.fields(&me.optimizer_ui());
            }
        });
        let me = self.clone();
        ui.on_suggest(move || {
            if let Some(dialog) = me.optimizer.borrow_mut().as_mut()
                && let Err(why) = dialog.suggest(&me.optimizer_ui())
            {
                me.optimizer_ui().set_note(s(why));
            }
        });
        let me = self.clone();
        ui.on_edit(move || {
            me.optimizer_ui().set_reviewing(false);
            me.optimizer_ui().set_note(s(""));
        });
        let me = self.clone();
        ui.on_restore_best(move || {
            if let Some(dialog) = me.optimizer.borrow_mut().as_mut()
                && let Some(review) = dialog.review.as_mut()
                && let Some(best) = review.search.best()
            {
                review.shown = best;
                review.clear_verification();
                dialog.show(&me.optimizer_ui());
            }
        });
        let me = self.clone();
        ui.on_adjust(move || {
            if let Some(dialog) = me.optimizer.borrow_mut().as_mut()
                && let Some(review) = dialog.review.as_mut()
                && let Some(next) = review.adjustment()
            {
                review.shown = next;
                review.clear_verification();
                dialog.show(&me.optimizer_ui());
            }
        });
        let me = self.clone();
        ui.on_test(move |full, automatic| {
            let borrow = me.optimizer.borrow();
            let Some(dialog) = borrow.as_ref().filter(|d| d.review.is_some()) else {
                return;
            };
            if let Some(message) = dialog.missing_driver() {
                me.optimizer_ui().set_note(s(message));
                return;
            }
            drop(borrow);
            me.start(Activity::Benchmarking(BenchmarkMode::Tuning {
                full,
                automatic,
            }));
        });
        let me = self.clone();
        ui.on_save(move |new| me.save_optimizer(new));
        let me = self.clone();
        ui.on_close(move || {
            if me.state.borrow().activity == Activity::Idle {
                me.close_optimizer();
            }
        });
    }
}
