use std::path::PathBuf;

use super::preview::boot;
use crate::playtime;

const WATCHED: u64 = 20 * 60 * 60;

fn file() -> PathBuf {
    pengvin_core::paths::state_home().join("card-lost")
}

pub fn lost() {
    if let Err(error) = std::fs::write(file(), playtime::total().to_string()) {
        tracing::warn!(%error, "The next session will not say where the card stops");
    }
}

pub fn lately() -> bool {
    let played = std::fs::read_to_string(file())
        .ok()
        .and_then(|text| text.parse::<u64>().ok());
    played.is_some_and(|at| (at..at.saturating_add(WATCHED)).contains(&playtime::total()))
}

fn compute_file() -> PathBuf {
    pengvin_core::paths::state_home().join("card-compute-lost")
}

pub fn compute_lost() {
    if let Err(error) = std::fs::write(compute_file(), boot()) {
        tracing::warn!(%error, "The next session will use compute queues the card may have lost");
    }
}

pub fn compute_dead() -> bool {
    std::fs::read_to_string(compute_file()).is_ok_and(|lost| !lost.is_empty() && lost == boot())
}
