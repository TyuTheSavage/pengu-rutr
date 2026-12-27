pub mod after;
mod console_insn;
mod console_insn_decode;
pub mod counter_polls;
pub mod detour;
pub mod replace;
pub mod near;
mod title_tls;
pub mod title_read;
pub mod prepare;
pub mod resolve;
#[cfg(test)]
mod host_thread;
pub mod crash;
pub mod prologue;

mod native_loader;
pub mod teb_peb;
mod seh;
pub use seh::dispatch::{caller, title_callers};
mod iat_resolver;

pub use console_insn::patch_leaf_clwb;
pub use prepare::{PrepareError, PreparedImage, prepare};
pub use resolve::{ImportResolver, Provenance, Resolution};
pub use native_loader::{
    LateDll, MappedDlls, NativeLoadedImage, NativeTitle, NativeTitleDlls, image_range, load_late,
    load_late_as, map_native_title, module_at, module_version, proc_address, system_module, system_module_name,
};
pub use teb_peb::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, DLL_THREAD_ATTACH, TebPeb, forget_image,
    module_attached, notify_thread, quiet_thread_calls, run_module_tls_callbacks, set_up_process,
    tls_summary,
};
pub use seh::fault::install_signal_handlers;

pub use seh::dispatch::set_unhandled_exception_filter;
pub use seh::report::{report_unhandled, resolve_exception_access};
pub use crash::{ExplainBreakpoint, explain_breakpoints, locate, log_crash, log_crashes_to, memory_at, note_title_output, report_crashes, save_on_crash, set_crash_supplement};
pub use seh::table::{FunctionCallback, add_function_table, delete_function_table, install_function_table_callback};
pub use seh::RuntimeFunction;
pub use seh::offline::Frames as TitleFrames;
pub use seh::vectored::{HostHandler, add_host_exception_handler};
pub use iat_resolver::{NativeBindReport, on_unresolved, resolve_imports, slice_export};
pub use title_tls::remember as remember_title_tls;
pub use title_tls::index as title_tls_index;
pub use title_tls::title_block as title_tls_block;

pub mod registers {
    pub use crate::seh::{R8, R9, RAX, RCX, RDX, RSP};
}

pub struct ImageServices {
    pub register_tls: bool,
    pub thread_attached: fn(usize),
    pub thread_detached: fn(usize),
    pub access_fault: fn(usize, usize, &[u64; 16]) -> Vec<String>,
    pub watchdog: fn(&str, usize, &[u8], u64, u64) -> Option<(pengvin_linux::crash::external::Watchdog, String)>,
    pub script_state: fn() -> Option<String>,
    pub froze: fn(),
}

static SERVICES: std::sync::OnceLock<ImageServices> = std::sync::OnceLock::new();

pub fn install(services: ImageServices) {
    assert!(SERVICES.set(services).is_ok());
}
