mod host;
mod fly;
pub use pengvin_gpu::frames_begun;

pub mod exit_sign;
pub mod modules;
mod registry;
pub mod runtime;
pub mod settings;
pub mod slot2;
mod title_thread;

pub use host::HostPolicy;
pub use modules::dstorage::destinations::register_pager_allocations;
pub use modules::dstorage::pager_allocations::{
    PagerAllocation, PagerAllocationHold, PagerAllocations,
};
pub use modules::gameinput::{dismiss_benchmark_pause, landing_attached, landing_detached};
pub use modules::gameinput::{
    SettingsAcceptInput, SettingsAcceptPress, SettingsAcceptTarget,
    capture_settings_accept, capture_settings_back, capture_settings_delete, capture_settings_rename, pop_settings_accept_press, pop_settings_delete_press, pop_settings_rename_press, press_landing_accept, release_settings_back,
    request_input_poll, take_settings_back_press,
};
pub use modules::bink::play_opening_movies;
pub use registry::{HleExport, HleModule, registry};
pub use pengvin_gpu::console;

pub use pengvin_gpu::um::require as require_unified_memory;


/// How many DirectStorage address destinations inside the registered pager arena were held, and
/// how many were refused (in no live hand-out whole: the request fails), since the start.
pub fn dstorage_pager_leases() -> [u64; 2] {
    modules::dstorage::destinations::pager_leases()
}

/// How many landings and how many hand-out returns in the NV05 pager arena (window A) were told at
/// its twin (window B) too, since the start: zeros when the pager is not replaced or has no twin.
pub fn dstorage_pager_twin_notices() -> [u64; 2] {
    modules::dstorage::destinations::pager_twin_notices()
}

pub fn on_dstorage_pager_landing(tell: fn(usize, usize)) {
    modules::dstorage::destinations::on_pager_landing(tell);
}

/// How many DirectStorage destinations given in the NV05 pager's window B were written at their
/// window-A twin.
pub fn dstorage_pager_cpu_views() -> u64 {
    modules::dstorage::destinations::pager_cpu_views()
}


use pengvin_loader::{ImportResolver, Provenance, Resolution};
use pengvin_pe::ImportSymbol;

#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }

    pub fn classify_by_policy(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        if registry::lookup(dll, &symbol.to_string()).is_some() {
            return Some(Provenance::Hle);
        }
        self.host.allows(dll).then_some(Provenance::Host)
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        Resolution::Missing
    }
}
