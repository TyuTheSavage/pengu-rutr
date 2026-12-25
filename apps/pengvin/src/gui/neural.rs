//! Play uses its own Vulkan driver. Probe it outside the UI process, which has
//! already loaded the system driver for the card picker.
use std::collections::BTreeMap;
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use pengvin_gpu::settings::Card;
use pengvin_gpu::vk::context::Adapter;
use pengvin_gpu::vk::host::{MenuFacts, Rdna};
use pengvin_gui::locale::en;

use super::{post, view::Loaded};
use crate::run::{driver, spec};

pub(super) fn candidate(loaded: &Loaded, picked: Option<&Adapter>) -> bool {
    picked.map_or(loaded.neural_candidate, |gpu| {
        gpu.vendor == driver::AMD
            && MenuFacts::resolve(gpu.vendor, gpu.device, &gpu.name).rdna == Rdna::Rdna4
    })
}

#[derive(PartialEq, Eq)]
struct Request {
    card: Option<Card>,
    env: BTreeMap<String, String>,
}

impl Request {
    fn new(loaded: &Loaded, picked: Option<&Adapter>) -> Option<Self> {
        if !candidate(loaded, picked) {
            return None;
        }
        let settings = &loaded.resolved.settings;
        let (card, driver) = if let Some(gpu) = picked {
            // run::gpu_settings overrides the saved driver on Play.
            let card = Card {
                vendor: gpu.vendor,
                device: gpu.device,
            };
            (Some(card), driver::Driver::radv(settings))
        } else {
            (settings.driver.gpu, loaded.driver.clone())
        };
        let mut env = driver.env(settings);
        env.retain(|name, _| spec::driver_variable(name) || name == "radv_gfx12_hiz_wa");
        Some(Self { card, env })
    }

    fn probe(&self) -> std::io::Result<bool> {
        let mut command = Command::new(std::env::current_exe()?);
        command.arg("probe-dlssnr");
        if let Some(card) = self.card {
            command.arg(String::from(card));
        }
        spec::clear_driver_env(&mut command);
        let mut child = command
            .envs(&self.env)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()?;
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = child.try_wait()? {
                return Ok(status.success());
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                child.wait()?;
                return Err(std::io::ErrorKind::TimedOut.into());
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

/// Results belong to one card and driver environment. If the selection changes
/// while the child runs, its reply can only fill the old check.
pub(super) struct Check {
    request: Request,
    pub(super) supported: OnceLock<bool>,
}

impl Check {
    fn start(request: Request) -> Arc<Self> {
        let check = Arc::new(Self {
            request,
            supported: OnceLock::new(),
        });
        // Offscreen tests supply the result directly. Their executable is the Rust test runner.
        if !cfg!(test) {
            let worker = check.clone();
            std::thread::spawn(move || {
                let supported = worker.request.probe().unwrap_or_else(|error| {
                    tracing::warn!(%error, "Checking Vulkan support for neural rendering failed");
                    false
                });
                let _ = worker.supported.set(supported);
                post(|app| app.fill_settings());
            });
        }
        check
    }

    pub(super) fn status(
        cache: &mut Option<Arc<Self>>,
        loaded: &Loaded,
        picked: Option<&Adapter>,
    ) -> (bool, Option<&'static str>) {
        let Some(request) = Request::new(loaded, picked) else {
            *cache = None;
            return (false, super::view::neural_rendering_issue(loaded, false));
        };
        if !loaded.neural_installed {
            *cache = None;
            return (true, super::view::neural_rendering_issue(loaded, true));
        }
        if cache.as_ref().is_some_and(|check| check.request != request) {
            *cache = None;
        }
        let check = cache.get_or_insert_with(|| Self::start(request));
        let issue = match check.supported.get() {
            None => Some(en("Checking Vulkan support for neural rendering.")),
            Some(false) => Some(en("Neural rendering is unavailable with this Vulkan driver.")),
            Some(true) => super::view::neural_rendering_issue(loaded, true),
        };
        (true, issue)
    }
}
