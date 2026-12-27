use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use pengvin_gpu::external::dlss::Arithmetic;
use pengvin_gpu::settings::Card;
use pengvin_gpu::vk::cuda::Architecture;
use pengvin_gpu::vk::dlssg::Mode;
use pengvin_gpu::vk::host::{MenuFacts, Rdna};

use super::nvidia_cache;
use crate::settings::{Family, FrameGeneration, Settings, Vulkan};

const NVIDIA_VERSION: &str = "/proc/driver/nvidia/version";
// System directories the Vulkan loader searches, in its order. Distros differ in where they put the
// proprietary manifest and what they call it, so it is found by the library it loads.
const ICD_DIRS: [&str; 3] = ["/etc/vulkan/icd.d", "/usr/local/share/vulkan/icd.d", "/usr/share/vulkan/icd.d"];
const NVIDIA_LIBRARY: &str = "libGLX_nvidia.so.0";
pub(crate) const NVIDIA_CACHE: &str = "__GL_SHADER_DISK_CACHE";
pub(crate) const NVIDIA_CACHE_COMPATIBILITY: &str = "__GL_SHADER_DISK_CACHE_FORMAT_COMPATIBILITY";
const WIDE_CACHE_RELEASE: u32 = 580;
/// The oldest release of NVIDIA's driver with VK_KHR_device_address_commands, which every draw needs.
const NVIDIA_OLDEST: u32 = 615;
// NVIDIA's Vulkan developer drivers got the extension long before the releases did.
const NVIDIA_DEVELOPER: &str = "595.44.";
const NVIDIA_GENERATOR: &str = "__GL_B730C21A";
const NVIDIA_COMPILER: &str = "__GL_F9092C03";
const NVIDIA_COMPILER_RELEASE: u32 = 620;
const NVIDIA_TARGETS: [u32; 9] = [24, 32, 40, 48, 64, 80, 96, 128, 168];

pengvin_core::switch!(THREE_WAVES = "dev.gpu.nvidia_three_waves", Never, Launch, "NVIDIA's compiler gives no shader more than 168 registers: room for three waves where the largest shaders had two.");
pengvin_core::switch!(FOUR_WAVES = "dev.gpu.nvidia_four_waves", Never, Launch, "NVIDIA's compiler gives no shader more than 128 registers: room for four waves.");
pengvin_core::switch!(FIVE_WAVES = "dev.gpu.nvidia_five_waves", Never, Launch, "NVIDIA's compiler gives no shader more than 96 registers: room for five waves.");
pengvin_core::switch!(SIX_WAVES = "dev.gpu.nvidia_six_waves", Never, Launch, "NVIDIA's compiler gives no shader more than 80 registers: room for six waves.");
pengvin_core::switch!(SPILL_TO_MEMORY = "dev.gpu.nvidia_spill_to_memory", Never, Launch, "NVIDIA's compiler spills registers of compute shaders to the card's memory and leaves the level 1 cache whole: by default it takes up to 48 KB of it for them.");
pengvin_core::switch!(NEW_GENERATOR = "dev.gpu.nvidia_new_generator", Never, Launch, "Compiles compute shaders on RTX 50 cards with the code generator NVIDIA's driver ships turned off.");
const VM_UPDATE_MODE: &str = "/sys/module/amdgpu/parameters/vm_update_mode";

pengvin_core::switch!(DRIVER_SLEEPS = "dev.gpu.driver_sleeps", Nvidia, Launch,
    "A thread the driver keeps until the card gets somewhere sleeps between looks instead of holding its core.");

pengvin_core::switch!(LATE_BINDS = "dev.gpu.late_binds", Nvk, Launch,
    "A thread that asks for card memory goes on while Nouveau maps it, and what is sent next waits for it on the card. Off, the thread waits behind every change of pages that came before.");

pengvin_core::switch!(COMPUTE_CHAINS = "dev.gpu.compute_chains", Nvk, Launch,
    "Compute work that waits for earlier compute work starts on the card by itself once that work is done. Off, the card stops for each wait.");

pub use pengvin_core::gpu::{AMD, Gpu, NVIDIA, gpus};
use pengvin_core::config::en;
use pengvin_core::mesa::Driver as MesaDriver;
use pengvin_core::switch::{Host, Switch};
use pengvin_game::resolution::Upscaler;

fn shares_ram(gpu: &Gpu) -> bool {
    gpu.sysfs
        .file_name()
        .and_then(|slot| slot.to_str())
        .and_then(pengvin_linux::drm::amdgpu_shares_ram_at_pci)
        .unwrap_or_else(|| pengvin_core::gpu::shares_ram(&gpu.sysfs))
}

fn gpu_rank(gpu: &Gpu) -> (bool, u64, bool) {
    (!shares_ram(gpu), gpu.memory, gpu.boot)
}

/// The kernel driver that holds a card, such as `amdgpu`, or `vfio-pci` for one kept for a virtual machine.
fn kernel_driver(gpu: &Gpu) -> Option<String> {
    let link = gpu.sysfs.join("driver").read_link().ok()?;
    Some(link.file_name()?.to_str()?.to_owned())
}

pub(crate) fn runnable(gpu: &Gpu) -> bool {
    let driver = kernel_driver(gpu);
    matches!((gpu.vendor, driver.as_deref()), (AMD, Some("amdgpu")) | (NVIDIA, Some("nvidia" | "nouveau")))
}

/// The cards to pick from: those with a kernel driver the title can use, or all of them if none has one.
pub(crate) fn candidates<'a>(gpus: &'a [Gpu], wanted: impl Fn(&Gpu) -> bool) -> Vec<&'a Gpu> {
    let mut cards: Vec<&Gpu> = gpus.iter().filter(|gpu| wanted(gpu)).collect();
    if cards.iter().any(|gpu| runnable(gpu)) {
        cards.retain(|gpu| runnable(gpu));
    }
    cards
}

fn pick_gpu<'a>(settings: &Settings, gpus: &'a [Gpu], vendor: u32) -> Option<&'a Gpu> {
    let named = |gpu: &Gpu| {
        settings.driver.gpu.is_none_or(|card| card.vendor == gpu.vendor && Some(card.device) == gpu.device_id())
    };
    candidates(gpus, |gpu| gpu.vendor == vendor && named(gpu)).into_iter().max_by_key(|gpu| gpu_rank(gpu))
}

/// Names the card Auto would have picked by size alone, if it left it out for its kernel driver.
fn skipped<'a>(picked: &[&Gpu], supported: impl Iterator<Item = &'a Gpu>) -> Option<String> {
    let first = supported.filter(|gpu| gpu.memory > 0).max_by_key(|gpu| gpu_rank(gpu))?;
    if picked.iter().any(|gpu| gpu.sysfs == first.sysfs) {
        return None;
    }
    let vendor = if first.vendor == NVIDIA { "NVIDIA" } else { "AMD" };
    let slot = first.sysfs.file_name().unwrap_or_default().display();
    Some(match kernel_driver(first) {
        Some(driver) => format!("skipped the {vendor} GPU at {slot}, which is held by {driver}"),
        None => format!("skipped the {vendor} GPU at {slot}, which has no kernel driver loaded"),
    })
}

pub(crate) fn discrete_rdna2(gpu: &Gpu) -> bool {
    gpu.vendor == AMD && gpu.device_id().is_some_and(MenuFacts::discrete_rdna2)
}

pub(crate) fn rdna4(gpu: &Gpu) -> bool {
    gpu.device_id()
        .is_some_and(|id| MenuFacts::resolve(gpu.vendor, id, "").rdna == Rdna::Rdna4)
}

pub(crate) fn nvidia_version_text() -> Option<String> {
    std::fs::read_to_string(NVIDIA_VERSION).ok()
}

fn nvidia_module() -> Option<String> {
    Some(std::fs::read_to_string("/sys/module/nvidia/version").ok()?.trim().to_owned())
}

fn release(version: &str) -> Option<u32> {
    version.split('.').next()?.parse().ok()
}

fn nvidia_release() -> Option<u32> {
    release(&nvidia_module()?)
}

fn nvidia_version() -> Option<String> {
    let text = nvidia_version_text()?;
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("NVRM version:"))
        .or_else(|| text.lines().find(|line| !line.trim().is_empty()))?;
    Some(line.trim().to_owned()).filter(|line| !line.is_empty())
}

fn nvidia_knobs(most: Option<u32>, spill_to_memory: bool) -> Option<String> {
    let mut newer = Vec::new();
    let mut older = Vec::new();
    if let Some(most) = most {
        newer.push(format!("MaxRRegCount={most}"));
        let targets: Vec<String> = NVIDIA_TARGETS.iter().filter(|target| **target <= most).map(u32::to_string).collect();
        older.push(format!("RegTargetList={}", targets.join(",")));
    }
    if spill_to_memory {
        newer.push("MaxSmemSpillSlots=0".to_owned());
        older.push("MaxSmemSpillSlots=0".to_owned());
    }
    (!newer.is_empty()).then(|| format!("OmegaKnobs={{{}}} ocgKnobs={{{}}}", newer.join(" "), older.join(" ")))
}

#[derive(Debug, Clone)]
pub struct Driver {
    pub family: Family,
    pub icd: Option<PathBuf>,
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameGenerationKernels {
    Driver,
    Compiled(Architecture),
    Nvxrt,
}

struct Ngx {
    /// `None` on NVK, whose version says nothing about NGX.
    driver: Option<u32>,
    core: bool,
    cards: Vec<(u32, bool)>,
}

impl Ngx {
    fn probe(gpus: &[Gpu], nvk: bool) -> Self {
        let driver = (!nvk).then(|| nvidia_release().unwrap_or_default());
        // PCI enumeration includes unbound cards and cards held by another kernel driver
        // (such as vfio-pci). Only cards bound to the selected driver are visible to NGX.
        let kernel = if nvk { "nouveau" } else { "nvidia" };
        let cards = gpus
            .iter()
            .filter(|gpu| gpu.vendor == NVIDIA && kernel_driver(gpu).as_deref() == Some(kernel))
            .filter_map(|gpu| {
                let device = gpu.device_id()?;
                if nvk {
                    return Some((device, MenuFacts::resolve(NVIDIA, device, "").tensor_cores));
                }
                let info = Path::new("/proc/driver/nvidia/gpus")
                    .join(gpu.sysfs.file_name()?)
                    .join("information");
                let rtx = std::fs::read_to_string(info).is_ok_and(|text| {
                    text.lines().any(|line| line.starts_with("Model:") && line.contains("RTX"))
                });
                Some((device, rtx))
            })
            .collect();
        Self { driver, core: pengvin_gpu::vk::ngx::core_available(), cards }
    }

    fn supports(&self, wanted: Option<Card>) -> bool {
        // SR 310.9.16 requires driver 470.0. Without a pin, any visible NVIDIA card may be selected.
        self.core && self.driver.is_none_or(|version| version >= 470) && match wanted {
            Some(card) => card.vendor == NVIDIA && self.cards.contains(&(card.device, true)),
            None => !self.cards.is_empty() && self.cards.iter().all(|&(_, rtx)| rtx),
        }
    }
}

impl Driver {
    pub fn is_proprietary_nvidia(&self, settings: &Settings) -> bool {
        if settings.driver.gpu.is_some_and(|card| card.vendor != NVIDIA) {
            return false;
        }
        let all_nvidia = |paths: &str| !paths.is_empty() && std::env::split_paths(paths).all(|path| is_nvidia_icd(&path));
        let override_paths = |name: &str| settings.driver.env.iter().find_map(|(key, value)| (key.as_str() == name).then_some(value));
        if override_paths("VK_ADD_DRIVER_FILES").is_some_and(|paths| !all_nvidia(paths)) {
            return false;
        }
        // The launcher sets VK_DRIVER_FILES from the chosen ICD before applying driver.env.
        if let Some(paths) = override_paths("VK_DRIVER_FILES") {
            return all_nvidia(paths);
        }
        if let Some(path) = &self.icd {
            return is_nvidia_icd(path);
        }
        override_paths("VK_ICD_FILENAMES").is_some_and(|paths| all_nvidia(paths))
    }

    pub fn dlss_files(&self, settings: &Settings, gpus: &[Gpu]) -> pengvin_gpu::external::dlss::Files {
        let nvk = self.nvk_offers_nvx(settings);
        let native = self.family == Family::Nvidia && !settings.driver.overrides_icd()
            && (nvk || self.is_proprietary_nvidia(settings))
            && Ngx::probe(gpus, nvk).supports(settings.driver.gpu);
        let mut files = settings.dlss_files(native);
        files.nvml = native && nvk;
        files.kernels = files.nvml.then(|| self.architecture(settings, gpus)).flatten().filter(|&card| card == Architecture::Blackwell);
        files
    }

    fn architecture(&self, settings: &Settings, gpus: &[Gpu]) -> Option<Architecture> {
        self.selected_gpu(settings, gpus)?.device_id().and_then(Architecture::of_device)
    }

    pub fn frame_generation_kernels(&self, settings: &Settings, gpus: &[Gpu]) -> FrameGenerationKernels {
        if self.is_proprietary_nvidia(settings) {
            return FrameGenerationKernels::Driver;
        }
        self.architecture(settings, gpus)
            .filter(|card| matches!(card, Architecture::Turing | Architecture::Ampere | Architecture::Ada | Architecture::Blackwell))
            .filter(|_| self.mesa(settings) == Some(MesaDriver::Nvk))
            .map_or(FrameGenerationKernels::Nvxrt, FrameGenerationKernels::Compiled)
    }

    /// How DLSS Frame Generation reaches the card: `Some(true)` through nvxrt, `None` not at all.
    pub fn dlssg_through_nvxrt(&self, settings: &Settings) -> Option<bool> {
        let display = &settings.display;
        settings.prepare_dlssg().then(|| {
            let nvk = self.mesa(settings) == Some(MesaDriver::Nvk);
            let kernels = self.frame_generation_kernels(settings, &gpus());
            dlssg_route(kernels, nvk, display.upscaler, display.frame_generation.dlssg())
        })?
    }

    /// NVK runs NVIDIA's compiled kernels itself, unless nvxrt stands in front of it.
    fn nvk_offers_nvx(&self, settings: &Settings) -> bool {
        self.mesa(settings) == Some(MesaDriver::Nvk) && self.dlssg_through_nvxrt(settings) != Some(true)
    }

    /// Why DLSS can't run here. NVK has none of the arithmetic d4r needs, so only NVIDIA's libraries work on it.
    /// `core`: whether NVIDIA's `libnvidia-ngx.so.1`, which loads the others, is on this PC.
    pub fn dlss_refusal(&self, settings: &Settings, files: &pengvin_gpu::external::dlss::Files, core: bool) -> Option<&'static str> {
        if self.mesa(settings) != Some(MesaDriver::Nvk) || files.native_only() {
            return None;
        }
        let tensor_cores = |id| MenuFacts::resolve(NVIDIA, id, "").tensor_cores;
        let rtx = || self.card(settings, &gpus()).is_some_and(|(vendor, id)| vendor == NVIDIA && tensor_cores(id));
        Some(if files.native {
            en("NVK can't run this Ray Reconstruction preset. Choose another one.")
        } else if !core && rtx() {
            en("DLSS on NVK needs libnvidia-ngx.so.1 from NVIDIA's driver package. Install it, or choose FSR.")
        } else if settings.driver.overrides_icd() && rtx() {
            en("On NVK, DLSS doesn't run while driver.env names a Vulkan driver. Remove that entry, or choose FSR.")
        } else if gpus().iter().any(|gpu| gpu.vendor == NVIDIA && gpu.device_id().is_some_and(tensor_cores)) {
            en("To use DLSS on NVK, choose the RTX card as the graphics card in the settings.")
        } else {
            en("DLSS on NVK needs a GeForce RTX card. Choose FSR.")
        })
    }

    /// Puts FSR in the place of a DLSS that can't run here, and says why. Only for the launch at hand: the config
    /// keeps DLSS, so it is back once it can run.
    pub fn replace_refused_dlss(&self, settings: &mut Settings, files: &pengvin_gpu::external::dlss::Files, core: bool) -> Option<String> {
        if settings.display.upscaler != Upscaler::Dlss {
            return None;
        }
        let why = self.dlss_refusal(settings, files, core)?;
        settings.display.upscaler = Upscaler::Fsr3;
        Some(format!("{why} This launch uses FSR."))
    }

    fn card(&self, settings: &Settings, gpus: &[Gpu]) -> Option<(u32, u32)> {
        if let Some(card) = settings.driver.gpu {
            return Some((card.vendor, card.device));
        }
        let gpu = self.selected_gpu(settings, gpus)?;
        Some((gpu.vendor, gpu.device_id()?))
    }

    pub fn dlss_arithmetic(&self, settings: &Settings, gpus: &[Gpu]) -> Vec<Arithmetic> {
        let Some((vendor, device)) = self.card(settings, gpus) else {
            return Arithmetic::ALL.to_vec();
        };
        match MenuFacts::resolve(vendor, device, "").rdna {
            Rdna::Rdna2 => vec![Arithmetic::Dot2],
            Rdna::Rdna3 => vec![Arithmetic::Half],
            Rdna::Rdna4 => vec![Arithmetic::Fp8, Arithmetic::Half],
            Rdna::None if vendor == AMD => Arithmetic::ALL.to_vec(),
            Rdna::None => vec![Arithmetic::Fp8, Arithmetic::Half],
        }
    }

    pub fn supports_ray_regeneration(&self, settings: &Settings, gpus: &[Gpu]) -> bool {
        self.family == Family::Radv
            && self
                .card(settings, gpus)
                .is_some_and(|(vendor, device)| MenuFacts::resolve(vendor, device, "").rdna != Rdna::None)
    }

    pub fn choose(settings: &Settings, gpus: &[Gpu]) -> Self {
        let preferred = Self::preferred(settings, gpus);
        if settings.driver.vulkan != Vulkan::Auto
            || settings.driver.gpu.is_some()
            || settings.driver.overrides_icd()
            || preferred.family != Family::Radv
            || preferred.icd.as_ref().is_none_or(|icd| icd.is_file())
        {
            return preferred;
        }
        let bound = gpus.iter().any(|gpu| {
            gpu.vendor == NVIDIA && kernel_driver(gpu).as_deref() == Some("nvidia")
        });
        let fallback = Self::nvidia("patched RADV missing, NVIDIA driver available");
        if bound && fallback.icd.is_some() { fallback } else { preferred }
    }

    fn nvidia(reason: &str) -> Self {
        Self {
            family: Family::Nvidia,
            icd: nvidia_icd(&ICD_DIRS.map(Path::new)),
            reason: reason.to_owned(),
        }
    }

    pub fn mesa(&self, settings: &Settings) -> Option<MesaDriver> {
        let icd = self.icd.as_ref()?;
        match self.family {
            Family::Radv if *icd == settings.paths.radv_icd() => Some(MesaDriver::Radv),
            Family::Nvidia if *icd == settings.paths.nvk_icd() => Some(MesaDriver::Nvk),
            _ => None,
        }
    }

    pub(crate) fn label(&self, settings: &Settings) -> &'static str {
        match self.family {
            Family::Radv => "radv",
            Family::Nvidia if self.mesa(settings) == Some(MesaDriver::Nvk) => "nvk",
            Family::Nvidia => "nvidia",
        }
    }

    pub(crate) fn selected_gpu<'a>(&self, settings: &Settings, gpus: &'a [Gpu]) -> Option<&'a Gpu> {
        let vendor = match self.family {
            Family::Radv => AMD,
            Family::Nvidia => NVIDIA,
        };
        pick_gpu(settings, gpus, vendor)
    }

    pub(crate) fn radv(settings: &Settings) -> Self {
        Self { family: Family::Radv, icd: Some(settings.paths.radv_icd()), reason: "driver.vulkan".to_owned() }
    }

    pub fn preferred(settings: &Settings, gpus: &[Gpu]) -> Self {
        let named = |family, icd, reason: &str| Self {
            family,
            icd,
            reason: reason.to_owned(),
        };
        let has_nvidia = || gpus.iter().any(|gpu| gpu.vendor == NVIDIA) || nvidia_version().is_some();
        let patched = Some(settings.paths.radv_icd());
        let nvidia = |reason: &str| {
            let selected = pick_gpu(settings, gpus, NVIDIA);
            if selected.and_then(kernel_driver).as_deref() == Some("nouveau") {
                named(Family::Nvidia, Some(settings.paths.nvk_icd()), reason)
            } else {
                Self::nvidia(reason)
            }
        };
        match &settings.driver.vulkan {
            Vulkan::Radv => Self::radv(settings),
            Vulkan::Host if has_nvidia() => nvidia("driver.vulkan"),
            Vulkan::Host => named(Family::Radv, patched, "no NVIDIA GPU for driver.vulkan = host"),
            Vulkan::Manifest { icd, family } => named(*family, Some(icd.to_path_buf()), "driver.vulkan"),
            Vulkan::Auto => {
                match settings.driver.gpu.map(|card| card.vendor) {
                    Some(NVIDIA) => return nvidia("driver.gpu"),
                    Some(AMD) => return named(Family::Radv, patched, "driver.gpu"),
                    _ => {}
                }
                let supported = |gpu: &Gpu| matches!(gpu.vendor, AMD | NVIDIA);
                let cards = candidates(gpus, supported);
                let largest = cards
                    .iter()
                    .filter(|gpu| gpu.memory > 0)
                    .max_by_key(|gpu| gpu_rank(gpu))
                    .map(|gpu| gpu.vendor);
                let boot = cards
                    .iter()
                    .filter(|gpu| gpu.boot)
                    .max_by_key(|gpu| gpu_rank(gpu))
                    .map(|gpu| gpu.vendor);
                let mut driver = match (largest, boot) {
                    (Some(NVIDIA), _) => nvidia("largest GPU is NVIDIA"),
                    (Some(AMD), _) => named(Family::Radv, patched, "largest GPU is AMD"),
                    (_, Some(NVIDIA)) => nvidia("primary NVIDIA GPU"),
                    (_, Some(AMD)) => named(Family::Radv, patched, "primary AMD GPU"),
                    _ if has_nvidia() => nvidia("NVIDIA GPU detected"),
                    _ => named(Family::Radv, patched, "no NVIDIA GPU detected"),
                };
                if let Some(skipped) = skipped(&cards, gpus.iter().filter(|gpu| supported(gpu))) {
                    driver.reason = format!("{}; {skipped}", driver.reason);
                }
                driver
            }
        }
    }

    /// The version of NVIDIA's own driver, picked in the settings and too old for the title. Auto leads to NVK instead.
    pub fn outdated(&self, settings: &Settings) -> Option<String> {
        let version = nvidia_module().filter(|version| !version.starts_with(NVIDIA_DEVELOPER))?;
        let old = release(&version)? < NVIDIA_OLDEST;
        (old && settings.driver.picked() && self.is_proprietary_nvidia(settings)).then_some(version)
    }

    pub fn problem(&self, settings: &Settings) -> Option<String> {
        if let Some(version) = self.outdated(settings) {
            return Some(format!("NVIDIA driver {version} is too old. Install {NVIDIA_OLDEST} or newer."));
        }
        let icd = self.icd.as_ref()?;
        if icd.is_file() {
            return None;
        }
        Some(match (&settings.driver.vulkan, self.family) {
            (Vulkan::Manifest { .. }, _) => format!("no Vulkan driver manifest at {}", icd.display()),
            (_, Family::Nvidia) if self.mesa(settings).is_some() => format!("pengvin setup builds the missing NVK driver at {}", icd.display()),
            (_, Family::Radv) => format!("no patched RADV at {}: pengvin setup builds it", icd.display()),
            _ => format!("no Vulkan driver manifest at {}", icd.display()),
        })
    }

    pub fn env(&self, settings: &Settings) -> BTreeMap<String, String> {
        let mut env = BTreeMap::new();
        let mut set = |key: &str, value: String| {
            env.insert(key.to_owned(), value);
        };
        if let Some(icd) = &self.icd {
            set("VK_DRIVER_FILES", icd.to_string_lossy().into_owned());
            set("VK_LOADER_DEBUG", "error".to_owned());
        }
        let nvk = self.mesa(settings) == Some(MesaDriver::Nvk);
        if self.family == Family::Radv || nvk {
            set("MESA_SHADER_CACHE_DIR", settings.paths.mesa_cache().to_string_lossy().into_owned());
            set("MESA_SHADER_CACHE_MAX_SIZE", "32G".to_owned());
        }
        match self.family {
            Family::Radv => {
                set("RADV_EXPERIMENTAL", "transfer_queue".to_owned());
                set("radv_gfx12_hiz_wa", "partial".to_owned());
                set("RADV_PERFTEST", "localbos".to_owned());
                // Only RDNA 3 acts on it: AMD's frame generation network is FP8, which that hardware lacks.
                if settings.display.frame_generation == FrameGeneration::Fsr {
                    set("radv_fp8_emulation", "1".to_owned());
                }
            }
            Family::Nvidia if nvk => {
                let late = crate::settings::switched(settings, self, &LATE_BINDS);
                let stops = !crate::settings::switched(settings, self, &COMPUTE_CHAINS);
                let words: Vec<_> = [("dlss", self.nvk_offers_nvx(settings)), ("late_binds", late), ("stage_waits", stops)]
                    .into_iter()
                    .filter_map(|(word, on)| on.then_some(word))
                    .collect();
                if !words.is_empty() {
                    set("NVK_EXPERIMENTAL", words.join(","));
                }
            }
            Family::Nvidia => {
                let cache = settings.paths.nvidia_cache().to_string_lossy().into_owned();
                set(NVIDIA_CACHE, "1".to_owned());
                set("__GL_SHADER_DISK_CACHE_PATH", cache);
                set("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", "1".to_owned());
                set("__GL_SHADER_DISK_CACHE_MAX_SIZE", "10737418240".to_owned());
                set("__GL_SHADER_DISK_CACHE_SIZE", "12884901887".to_owned());
                if crate::settings::switched(settings, self, &DRIVER_SLEEPS) {
                    set("__GL_YIELD", "USLEEP".to_owned());
                }
                let known = nvidia_release() == Some(NVIDIA_COMPILER_RELEASE);
                let on = |switch: &Switch| settings.dev.gpu.get(switch.name()).copied().unwrap_or_else(|| known && switch.starts().on(Host::Nvidia));
                let waves = [(&SIX_WAVES, 80), (&FIVE_WAVES, 96), (&FOUR_WAVES, 128), (&THREE_WAVES, 168)];
                let most = waves.into_iter().find(|(switch, _)| on(switch)).map(|(_, registers)| registers);
                if let Some(knobs) = nvidia_knobs(most, on(&SPILL_TO_MEMORY)) {
                    set(NVIDIA_COMPILER, knobs);
                }
                if on(&NEW_GENERATOR) {
                    set(NVIDIA_GENERATOR, "0x80".to_owned());
                }
            }
        }
        for (key, value) in &settings.driver.env {
            set(key.as_str(), value.clone());
        }
        if self.family == Family::Nvidia
            && !nvk
            && !env.contains_key(NVIDIA_CACHE_COMPATIBILITY)
            && env.get("__GL_SHADER_DISK_CACHE_PATH").is_some_and(|cache| nvidia_cache::takes_wide_index(Path::new(cache)))
        {
            env.insert(NVIDIA_CACHE_COMPATIBILITY.to_owned(), "0".to_owned());
        }
        env
    }

    pub(crate) fn widen_cache(&self, settings: &Settings) {
        let cache = settings.paths.nvidia_cache();
        if self.cache(settings) != cache || nvidia_release().is_none_or(|release| release < WIDE_CACHE_RELEASE) {
            return;
        }
        match nvidia_cache::widen(&cache) {
            Ok(None) => {}
            Ok(Some(widened)) => tracing::info!(?widened, "NVIDIA's shader cache passed 4 GiB and has a 64-bit index now"),
            Err(why) => tracing::warn!(%why, "NVIDIA's shader cache keeps its 32-bit index: shaders past 4 GiB are not found again"),
        }
    }

    pub fn cache(&self, settings: &Settings) -> PathBuf {
        match self.family {
            Family::Radv => settings.paths.mesa_cache(),
            Family::Nvidia if self.mesa(settings).is_some() => settings.paths.mesa_cache(),
            Family::Nvidia => settings.paths.nvidia_cache(),
        }
    }

    pub(crate) fn uses_nvrm(&self) -> bool {
        self.family == Family::Nvidia
            && self.icd.as_deref().is_none_or(is_nvidia_icd)
    }

    pub fn identity(&self, gpus: &[Gpu]) -> std::io::Result<String> {
        if self.uses_nvrm()
            && let Some(version) = nvidia_version()
        {
            let devices: Vec<String> = gpus
                .iter()
                .filter(|gpu| gpu.vendor == NVIDIA)
                .map(|gpu| format!("{}:{}", gpu.device, gpu.revision))
                .collect();
            return Ok(format!("nvidia {version} {}", devices.join(",")));
        }
        self.icd_identity()
    }

    pub(crate) fn icd_identity(&self) -> std::io::Result<String> {
        let Some(library) = self.icd.as_deref().and_then(library_of) else {
            let manifest = self.icd.as_deref().unwrap_or(Path::new("system"));
            return Ok(format!("{} {}", pengvin_core::config::name(&self.family), manifest.display()));
        };
        let mut hasher = blake3::Hasher::new();
        hasher.update_reader(std::fs::File::open(&library)?)?;
        Ok(format!("library {}", hasher.finalize().to_hex()))
    }
}

fn dlssg_route(kernels: FrameGenerationKernels, nvk: bool, upscaler: Upscaler, mode: Mode) -> Option<bool> {
    if kernels != FrameGenerationKernels::Nvxrt {
        return Some(false);
    }
    // nvxrt would also run native DLSS's kernels, and they come out black. NVK has only some of frame generation's.
    let native_dlss = nvk && upscaler == Upscaler::Dlss && mode == Mode::Off;
    (!native_dlss).then_some(true)
}

fn is_nvidia_icd(path: &Path) -> bool {
    icd_library(path).is_some_and(|lib| lib.ends_with(NVIDIA_LIBRARY))
}

fn nvidia_icd(dirs: &[&Path]) -> Option<PathBuf> {
    dirs.iter().find_map(|dir| {
        let mut manifests: Vec<_> = std::fs::read_dir(dir).ok()?
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        manifests.sort();
        manifests.into_iter().find(|path| {
            is_nvidia_icd(path) && runs_here(path)
        })
    })
}

// A multilib i686 copy can't load here. Some manifests declare the word size; Fedora's only point into /usr/lib.
fn runs_here(manifest: &Path) -> bool {
    let Some(json) = std::fs::read_to_string(manifest).ok().and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok()) else {
        return false;
    };
    let declared = json.get("ICD").and_then(|icd| icd.get("library_arch")).and_then(|arch| arch.as_str())
        .is_none_or(|arch| arch == (usize::BITS).to_string());
    declared && library_of(manifest).is_none_or(|library| elf_bits(&library) == Some(usize::BITS))
}

fn elf_bits(library: &Path) -> Option<u32> {
    let mut head = [0; 5];
    std::fs::File::open(library).ok()?.read_exact(&mut head).ok()?;
    match head {
        [0x7f, b'E', b'L', b'F', 1] => Some(32),
        [0x7f, b'E', b'L', b'F', 2] => Some(64),
        _ => None,
    }
}

fn icd_library(manifest: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(manifest).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    Some(PathBuf::from(json.get("ICD")?.get("library_path")?.as_str()?))
}

pub(crate) fn library_of(manifest: &Path) -> Option<PathBuf> {
    let library = icd_library(manifest)?;
    if library.is_absolute() {
        Some(library)
    } else if library.components().count() > 1 {
        Some(manifest.parent()?.join(library))
    } else {
        None
    }
}

pub fn cpu_page_tables() -> Option<i32> {
    let mode: i32 = std::fs::read_to_string(VM_UPDATE_MODE).ok()?.trim().parse().ok()?;
    (mode > 0 && mode & 1 == 1).then_some(mode)
}

pub fn mangohud_layer() -> bool {
    let data_home = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| pengvin_core::paths::home().join(".local/share"));
    let extra = std::env::var_os("VK_ADD_IMPLICIT_LAYER_PATH").unwrap_or_default();
    std::env::split_paths(&extra)
        .chain([
            data_home.join("vulkan/implicit_layer.d"),
            PathBuf::from("/etc/vulkan/implicit_layer.d"),
            PathBuf::from("/usr/share/vulkan/implicit_layer.d"),
        ])
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flat_map(|entries| entries.flatten())
        .any(|entry| {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            name.contains("mangohud") && name.ends_with(".json")
        })
}

fn hud_file() -> PathBuf {
    pengvin_core::paths::state_home().join("mangohud-crash")
}

pub fn hud_ended(crashed: bool) {
    let file = hud_file();
    let saved = if crashed { std::fs::write(&file, "") } else { std::fs::remove_file(&file) };
    if let Err(error) = saved
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(%error, "The launcher will not know whether MangoHud closed the title");
    }
}

pub fn hud_crashed() -> bool {
    hud_file().exists()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nvidia_manifest_is_found_by_library_in_any_loader_directory() {
        let manifest = |lib: &str, arch: Option<&str>| {
            let arch = arch.map(|a| format!(r#","library_arch":"{a}""#)).unwrap_or_default();
            format!(r#"{{"file_format_version":"1.0.1","ICD":{{"library_path":"{lib}"{arch}}}}}"#)
        };
        let root = tempfile::tempdir().unwrap();
        let (etc, share) = (root.path().join("etc"), root.path().join("share"));
        std::fs::create_dir_all(&etc).unwrap();
        std::fs::create_dir_all(&share).unwrap();
        let other = (usize::BITS / 2).to_string();
        std::fs::write(etc.join("radeon_icd.json"), manifest("libvulkan_radeon.so", None)).unwrap();
        std::fs::write(etc.join("nvidia_icd.i686.json"), manifest(NVIDIA_LIBRARY, Some(&other))).unwrap();
        assert_eq!(nvidia_icd(&[&etc, &share]), None, "only another word size's manifest");
        std::fs::write(share.join("nvidia_icd.i686.json"), manifest(NVIDIA_LIBRARY, Some(&other))).unwrap();
        std::fs::write(share.join("nvidia_icd.x86_64.json"), manifest(NVIDIA_LIBRARY, Some(&usize::BITS.to_string()))).unwrap();
        assert_eq!(nvidia_icd(&[&etc, &share]), Some(share.join("nvidia_icd.x86_64.json")), "multilib pair after a foreign-only directory");
        std::fs::write(etc.join("nvidia_icd.json"), manifest(NVIDIA_LIBRARY, None)).unwrap();
        assert_eq!(nvidia_icd(&[&etc, &share]), Some(etc.join("nvidia_icd.json")), "no declared word size, earlier directory");
    }

    #[test]
    fn auto_driver_prefers_larger_supported_gpu_over_boot_vga_igpu() {
        use pengvin_core::gpu::INTEL;

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let apu_dir = tempfile::tempdir().unwrap();
        let apu_resource = "0x000000fc10000000 0x000000fc1fffffff 0x000000000014220c\n";
        std::fs::write(apu_dir.path().join("resource"), apu_resource).unwrap();
        std::fs::write(apu_dir.path().join("mem_info_vram_total"), format!("{}\n", 512 * MIB)).unwrap();
        std::fs::write(apu_dir.path().join("mem_info_vis_vram_total"), format!("{}\n", 512 * MIB)).unwrap();
        std::os::unix::fs::symlink("../drivers/amdgpu", apu_dir.path().join("driver")).unwrap();

        let on = |driver: &str, gpu: Gpu| {
            std::os::unix::fs::symlink(Path::new("../drivers").join(driver), gpu.sysfs.join("driver")).unwrap();
            gpu
        };
        // Not a PCI address, which would read a card of the PC that runs the test.
        let slots = tempfile::tempdir().unwrap();
        let card = |vendor, device: &str, boot, memory| {
            let sysfs = slots.path().join(format!("slot-{}", std::fs::read_dir(slots.path()).unwrap().count()));
            std::fs::create_dir(&sysfs).unwrap();
            Gpu { sysfs, vendor, device: device.to_owned(), revision: String::new(), boot, memory }
        };
        let apu = |device: &str, boot| Gpu {
            sysfs: apu_dir.path().to_path_buf(),
            vendor: AMD,
            device: device.to_owned(),
            revision: String::new(),
            boot,
            memory: 512 * MIB,
        };
        let settings = Settings::default();
        let cases = [
            (
                "AMD boot iGPU + NVIDIA discrete GPU",
                vec![apu("0x1638", true), on("nvidia", card(NVIDIA, "0x249c", false, 16 * GIB))],
                Family::Nvidia,
                Some("0x249c"),
            ),
            (
                "desktop AMD iGPU (512 MiB) + NVIDIA boot dGPU without ReBAR (256 MiB)",
                vec![apu("0x164e", false), on("nvidia", card(NVIDIA, "0x2206", true, 256 * MIB))],
                Family::Nvidia,
                Some("0x2206"),
            ),
            (
                "laptop AMD boot iGPU (512 MiB) + NVIDIA dGPU without ReBAR (256 MiB)",
                vec![apu("0x1638", true), on("nvidia", card(NVIDIA, "0x249c", false, 256 * MIB))],
                Family::Nvidia,
                Some("0x249c"),
            ),
            (
                "AMD boot iGPU + AMD discrete GPU",
                vec![apu("0x1638", true), on("amdgpu", card(AMD, "0x7550", false, 16 * GIB))],
                Family::Radv,
                Some("0x7550"),
            ),
            (
                "Intel boot iGPU + NVIDIA discrete GPU",
                vec![
                    on("i915", card(INTEL, "0x46a6", true, 256 * MIB)),
                    on("nvidia", card(NVIDIA, "0x249c", false, 8 * GIB)),
                ],
                Family::Nvidia,
                Some("0x249c"),
            ),
            (
                "larger Intel card does not hide supported AMD card",
                vec![
                    on("i915", card(INTEL, "0x56a0", false, 16 * GIB)),
                    on("amdgpu", card(AMD, "0x744c", true, 8 * GIB)),
                ],
                Family::Radv,
                Some("0x744c"),
            ),
            (
                "equal memory breaks tie by boot GPU",
                vec![
                    on("amdgpu", card(AMD, "0x7550", true, 16 * GIB)),
                    on("nvidia", card(NVIDIA, "0x249c", false, 16 * GIB)),
                ],
                Family::Radv,
                Some("0x7550"),
            ),
            (
                "unknown memory falls back to boot GPU",
                vec![on("amdgpu", card(AMD, "0x1638", false, 0)), on("nvidia", card(NVIDIA, "0x249c", true, 0))],
                Family::Nvidia,
                Some("0x249c"),
            ),
            (
                "larger NVIDIA GPU kept for a virtual machine + AMD boot GPU",
                vec![
                    on("amdgpu", card(AMD, "0x7550", true, 16 * GIB)),
                    on("vfio-pci", card(NVIDIA, "0x2684", false, 32 * GIB)),
                ],
                Family::Radv,
                Some("0x7550"),
            ),
            (
                "larger NVIDIA GPU without a kernel driver + AMD boot GPU",
                vec![on("amdgpu", card(AMD, "0x7550", true, 16 * GIB)), card(NVIDIA, "0x2684", false, 32 * GIB)],
                Family::Radv,
                Some("0x7550"),
            ),
            (
                "two NVIDIA GPUs, the larger one kept for a virtual machine",
                vec![
                    on("vfio-pci", card(NVIDIA, "0x2684", true, 32 * GIB)),
                    on("nouveau", card(NVIDIA, "0x2709", false, 16 * GIB)),
                ],
                Family::Nvidia,
                Some("0x2709"),
            ),
            (
                "no GPU with a kernel driver the title can use",
                vec![
                    on("vfio-pci", card(NVIDIA, "0x2684", false, 32 * GIB)),
                    card(AMD, "0x7550", true, 16 * GIB),
                ],
                Family::Nvidia,
                Some("0x2684"),
            ),
        ];
        for (case, gpus, want_family, want_device) in cases {
            let driver = Driver::preferred(&settings, &gpus);
            assert_eq!(driver.family, want_family, "{case}");
            assert_eq!(
                driver.selected_gpu(&settings, &gpus).map(|gpu| gpu.device.as_str()),
                want_device,
                "{case}"
            );
            let sized = driver.card(&settings, &gpus).map(|(_, device)| format!("{device:#06x}"));
            assert_eq!(sized.as_deref(), want_device, "{case}");
        }

        let kept = on("vfio-pci", card(NVIDIA, "0x2684", false, 32 * GIB));
        let unbound = card(NVIDIA, "0x2684", false, 32 * GIB);
        let boot = on("amdgpu", card(AMD, "0x7550", true, 16 * GIB));
        for (left_out, why) in [(&kept, "which is held by vfio-pci"), (&unbound, "which has no kernel driver loaded")] {
            let slot = left_out.sysfs.file_name().unwrap().display();
            let want = format!("largest GPU is AMD; skipped the NVIDIA GPU at {slot}, {why}");
            assert_eq!(Driver::preferred(&settings, &[boot.clone(), left_out.clone()]).reason, want);
        }
        let mut named = Settings::default();
        named.driver.gpu = Some(Card { vendor: NVIDIA, device: 0x2684 });
        let gpus = [boot, kept];
        let driver = Driver::preferred(&named, &gpus);
        assert_eq!((driver.family, driver.reason.as_str()), (Family::Nvidia, "driver.gpu"));
        assert_eq!(driver.selected_gpu(&named, &gpus).map(|gpu| gpu.device.as_str()), Some("0x2684"));
    }
}
