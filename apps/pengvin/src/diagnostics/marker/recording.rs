use std::time::Duration;

use pengvin_core::diagnostics::Category;
use rico::keyboard_events::controls;
use serde::Serialize;

use super::Installed;

const MOST: Duration = Duration::from_secs(60);

#[derive(Serialize)]
struct Controls<'a> {
    started_unix_ms: u64,
    mark: Option<&'a str>,
    #[serde(flatten)]
    recording: &'a controls::Recording,
}

pub(super) fn toggle(installed: &'static Installed) {
    if controls::recording() {
        controls::stop();
        return;
    }
    let started = super::unix_ms();
    let name = format!("controls-{}.json", super::stamp());
    if controls::start(MOST, move |recording| {
        save(installed, started, name, &recording)
    }) {
        tracing::info!("controls recording started");
    }
}

fn save(installed: &Installed, started: u64, name: String, recording: &controls::Recording) {
    let mark = super::LAST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .filter(|(_, at)| *at >= started)
        .map(|(id, _)| id);
    tracing::info!(
        entries = recording.entries.len(),
        lost = recording.lost,
        "controls recording finished"
    );
    let controls = Controls {
        started_unix_ms: started,
        mark: mark.as_deref(),
        recording,
    };
    let saved = match serde_json::to_vec_pretty(&controls) {
        Ok(body) => super::attach(installed, mark.clone(), Category::Controls, name, &body),
        Err(error) => {
            tracing::warn!(%error, "controls recording not written");
            false
        }
    };
    super::notice(if saved {
        "Controls recording saved"
    } else {
        "Couldn't save the controls recording"
    });
}
