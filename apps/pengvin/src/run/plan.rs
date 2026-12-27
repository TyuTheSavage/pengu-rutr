use std::collections::BTreeMap;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use pengvin_core::config::Source;
use pengvin_core::mesa::Driver as MesaDriver;
use serde::{Deserialize, Serialize};

use pengvin_linux::input::pad;

use super::bus::Bus;
use super::driver::{Driver, Gpu, NVIDIA_CACHE, NVIDIA_CACHE_COMPATIBILITY};
use super::failure::{At, Failure};
use super::spec::driver_variable;
use crate::settings::{Decided, Family, FastShaders, Launch, Resolved, Settings};

pub const GAME_EXE: &str = "game_scarlett_master.exe";
pub const SHADERS: &str = "shaders.rpf";
pub(crate) const TITLE_DLLS: [&str; 5] = [
    "msvcp140.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "libHttpClient.GDK.dll",
    BINK,
];
const BINK: &str = "Bink2Scarlett.dll";
const BINK_IMAGE: u32 = 0x4_4000;
const CONTENT: [&str; 2] = [".rpf", ".ttpf"];
const STARTUP_PACKS: [&str; 4] = [
    "appdata0.rpf",
    "packs.rpf",
    "pack/core_bvh4/core_bvh4.rpf",
    "pack/core_licenses/core_licenses_data.rpf",
];
const SHOWN: usize = 3;
const TITLE_TUNABLES: &str = "glibc.pthread.rseq=0:glibc.malloc.arena_max=8:glibc.malloc.trim_threshold=131072";
const TITLE_MODS_TUNABLES: &str = "glibc.pthread.rseq=0:glibc.malloc.arena_max=8:glibc.malloc.trim_threshold=131072:glibc.rtld.optional_static_tls=8192";
const STEP_TUNABLES: &str = "glibc.pthread.rseq=0";

fn text(bytes: &[u8]) -> String {
    match bytes {
        [0xff, 0xfe, wide @ ..] => {
            let units: Vec<u16> = wide
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn listed(layout: &str) -> Vec<String> {
    let value = |group: &str, name: &str| {
        let key = format!(" {name}=\"");
        let from = group.find(&key)? + key.len();
        let to = from + group[from..].find('"')?;
        Some(group[from..to].replace("&amp;", "&"))
    };
    layout
        .split("<FileGroup")
        .skip(1)
        .filter_map(|rest| {
            let group = &rest[..rest.find('>')?];
            let folder = value(group, "DestinationPath")?;
            let name = value(group, "Include")?;
            if name.contains(['*', '?']) {
                return None;
            }
            let path = format!("{folder}/{name}");
            let parts: Vec<&str> = path.split(['\\', '/']).filter(|part| !part.is_empty()).collect();
            Some(parts.join("/"))
        })
        .collect()
}

fn file(folder: &Path, listed: &str) -> Option<PathBuf> {
    let mut at = folder.to_path_buf();
    for part in listed.split('/') {
        if part == ".." {
            return None;
        }
        let exact = at.join(part);
        at = if exact.exists() {
            exact
        } else {
            std::fs::read_dir(&at).ok()?.flatten()
                .find(|entry| entry.file_name().to_string_lossy().eq_ignore_ascii_case(part))?
                .path()
        };
    }
    at.is_file().then_some(at)
}

fn check_pack(folder: &Path, name: &str) -> Result<(), Failure> {
    let path = file(folder, name).ok_or_else(|| Failure::Game(format!("Missing {name}.")))?;
    let mut header = [0; 16];
    match std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut header)) {
        Ok(()) if header.starts_with(b"9FPR") => Ok(()),
        Err(why) if why.kind() != std::io::ErrorKind::UnexpectedEof => {
            Err(Failure::Game(format!("Cannot read {name}: {why}")))
        }
        _ => Err(Failure::Game(format!("Restore {name} from the original files."))),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GameDir(PathBuf);

impl GameDir {
    pub fn check(settings: &Settings, file: &Path) -> Result<Self, Failure> {
        let Some(game) = &settings.game else {
            return Err(Failure::Game(format!(
                "no game: set game = \"/path/to/your/dump\" in {}, or pass --game",
                file.display()
            )));
        };
        if !game.is_dir() {
            return Err(Failure::Game(format!("no game folder at {game}")));
        }
        let missing: Vec<&str> = [GAME_EXE, SHADERS]
            .into_iter()
            .filter(|name| !game.join(name).is_file())
            .collect();
        if !missing.is_empty() {
            return Err(Failure::Game(format!("{game} has no {}", missing.join(" or "))));
        }
        Ok(Self(game.to_path_buf()))
    }

    fn runnable(self) -> Result<(Self, Vec<String>), Failure> {
        let missing: Vec<&str> = TITLE_DLLS.into_iter().filter(|dll| file(&self.0, dll).is_none()).collect();
        if !missing.is_empty() {
            return Err(Failure::Game(format!("{} has no {}", self.0.display(), missing.join(" or "))));
        }
        let lacking = self.archives()?;
        Ok((self, lacking))
    }

    fn own_bink(&self) -> bool {
        file(&self.0, BINK)
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| pengvin_pe::ImageInfo::parse(&bytes).ok())
            .is_some_and(|image| image.size_of_image == BINK_IMAGE)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    fn archives(&self) -> Result<Vec<String>, Failure> {
        let mut layouts = std::fs::read_dir(&self.0)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|entry| {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                name.starts_with("layout_") && name.ends_with(".xml")
            })
            .filter_map(|entry| std::fs::read(entry.path()).ok())
            .map(|bytes| listed(&text(&bytes)));
        let Some(mut names) = layouts.next() else {
            STARTUP_PACKS.into_iter().try_for_each(|name| check_pack(&self.0, name))?;
            return Ok(Vec::new());
        };
        for other in layouts {
            names.retain(|name| other.contains(name));
        }
        let mut lacking = Vec::new();
        for name in names {
            let lower = name.to_ascii_lowercase();
            if STARTUP_PACKS.contains(&lower.as_str()) {
                check_pack(&self.0, &name)?;
            } else if CONTENT.iter().any(|kind| lower.ends_with(kind)) && file(&self.0, &name).is_none() {
                lacking.push(name);
            }
        }
        lacking.sort();
        lacking.dedup();
        Ok(lacking)
    }

    pub fn exe(&self) -> PathBuf {
        self.0.join(GAME_EXE)
    }

    pub fn build_hash(&self) -> std::io::Result<String> {
        let mut hasher = blake3::Hasher::new();
        hasher.update_reader(std::fs::File::open(self.exe())?)?;
        Ok(hasher.finalize().to_hex().to_string())
    }

    pub fn is_retail_build(&self) -> bool {
        self.build_hash()
            .is_ok_and(|hash| hash.eq_ignore_ascii_case(pengvin_game::RETAIL_BLAKE3))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stamp {
    pub(crate) digest: String,
    nvidia: bool,
}

impl Stamp {
    pub fn inputs(&self, game: &Path) -> pengvin_gpu::d3d12x::precompile::Inputs {
        pengvin_gpu::d3d12x::precompile::Inputs::new(&self.digest, self.nvidia.then_some(game))
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Steps {
    pub exe: PathBuf,
    pub env: BTreeMap<String, String>,
    pub game: GameDir,
    pub stamp: Stamp,
    pub memory_mib: u64,
    pub scoped: bool,
    pub settings: Settings,
    pub decided: Decided,
}

pub enum Note {
    Graphics(crate::setup::Step, String),
    Hud,
    HudCrashed,
    Memory,
    Settings(String),
    /// Resizable BAR is off on the card the run lands on.
    Rebar(String),
    PageTables(String),
    /// The card runs a Nouveau module from another PengVIn version.
    Module(String),
    Files(usize, String),
    Bink(String),
    /// A connected pad whose effects this user may not send: the udev rule that hands it over,
    /// written where the fix command can install it from.
    Controller(Controller),
    GpuDump(PathBuf),
}

pub struct Controller {
    pub name: String,
    /// What stays off: trigger effects and the light bar, or rumble.
    pub off: &'static str,
    pub rule: PathBuf,
}

impl Controller {
    /// The command that installs the rule and applies it to pads already connected.
    pub fn command(&self) -> String {
        rule_command(&self.rule)
    }
}

pub fn rule_command(rule: &Path) -> String {
    fix_command(rule, &pengvin_core::paths::home())
}

/// Characters a POSIX shell takes literally in a word.
fn shell_safe(text: &str) -> bool {
    !text.is_empty()
        && text.chars().all(|c| c.is_ascii_alphanumeric() || "/._-+,:=@%".contains(c))
}

/// `rule` as one shell word: `~/…` when it lies under `home` and the rest needs no quoting (the
/// tilde must stay unquoted to expand), else the full path, single-quoted unless it needs none.
fn shell_path(rule: &Path, home: &Path) -> String {
    if let Ok(inside) = rule.strip_prefix(home)
        && let Some(inside) = inside.to_str()
        && shell_safe(inside)
    {
        return format!("~/{inside}");
    }
    let full = rule.to_string_lossy();
    if shell_safe(&full) {
        full.into_owned()
    } else {
        format!("'{}'", full.replace('\'', r"'\''"))
    }
}

fn fix_command(rule: &Path, home: &Path) -> String {
    format!(
        "sudo install -m 0644 {} /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger",
        shell_path(rule, home)
    )
}

/// The udev rule that lets this user write a pad's hidraw node, by the pad's kind.
fn udev_rule(kind: pad::Kind) -> Option<(&'static str, &'static str, &'static str)> {
    match kind {
        pad::Kind::DualSense | pad::Kind::DualSenseEdge => Some((
            "70-dualsense.rules",
            include_str!("../../../../udev/70-dualsense.rules"),
            "Trigger effects and the light bar are off",
        )),
        pad::Kind::Ultimate2 => {
            Some(("70-8bitdo.rules", include_str!("../../../../udev/70-8bitdo.rules"), "Rumble is off"))
        }
        _ => None,
    }
}

/// The first connected pad whose outputs this user may not write, with its rule copied into PengVIn's
/// data folder for the fix command to install.
fn controller_note() -> Option<Note> {
    let pads = pad::scan(Path::new("/dev"), Path::new("/sys"));
    let (found, (file, text, off)) = pads
        .iter()
        .filter(|found| pad::access_problem(found).is_some())
        .find_map(|found| udev_rule(found.kind).map(|rule| (found, rule)))?;
    let rule = saved_rule(file, text)?;
    Some(Note::Controller(Controller { name: found.name.clone(), off, rule }))
}

fn saved_rule(file: &str, text: &str) -> Option<PathBuf> {
    let rule = pengvin_core::paths::data_home().join("udev").join(file);
    if std::fs::read_to_string(&rule).ok().as_deref() != Some(text) {
        std::fs::create_dir_all(rule.parent()?).ok()?;
        std::fs::write(&rule, text).ok()?;
    }
    Some(rule)
}

const GPU_DUMP_RULE: &str = "70-pengvin-gpu-dump.rules";

pub fn offer_gpu_dumps() {
    let user = unsafe { libc::getuid() };
    let text = format!(
        "SUBSYSTEM==\"devcoredump\", ACTION!=\"remove\", TEST==\"failing_device/drm\", RUN+=\"/bin/chown {user} %S%p/data\"\n"
    );
    if saved_rule(GPU_DUMP_RULE, &text).is_none() {
        tracing::warn!("GPU dump: the udev rule could not be written");
    }
}

fn gpu_dump_note() -> Option<Note> {
    let rule = pengvin_core::paths::data_home().join("udev").join(GPU_DUMP_RULE);
    let text = std::fs::read_to_string(&rule).ok()?;
    let etc = crate::setup::tool::host().join("etc");
    if etc.join("NIXOS").exists() {
        return None;
    }
    let installed = std::fs::read_to_string(etc.join("udev/rules.d").join(GPU_DUMP_RULE)).ok();
    (installed.as_deref() != Some(text.as_str())).then_some(Note::GpuDump(rule))
}

impl Note {
    /// The card's bus, with resizable BAR off.
    pub fn rebar(bus: &Bus) -> Self {
        let mb = bus.window >> 20;
        let fix = "Turn on Above 4G Decoding and Re-Size BAR (Smart Access Memory) in the BIOS, with CSM off";
        Self::Rebar(if bus.runs_out() {
            format!(
                "resizable BAR is off: the CPU reaches {mb} MB of the card's memory, so the title's memory stays in \
                 system RAM, where it runs out and the GPU is lost within seconds of play. {fix}"
            )
        } else if !bus.bar_grows() {
            format!(
                "resizable BAR is off: the CPU reaches {mb} MB of the card's memory, which costs frame rate. Only a VBIOS \
                 update can give it more, and RTX 20 and GTX 16 cards have none"
            )
        } else {
            format!("resizable BAR is off: the CPU reaches {mb} MB of the card's memory, which costs frame rate. {fix}")
        })
    }

    pub fn page_tables(mode: i32) -> Self {
        Self::PageTables(format!(
            "amdgpu.vm_update_mode={mode}: the kernel waits for the card to finish its queued work before each change to \
             the title's GPU memory, which happens many times a second, so the title stutters. Remove \
             amdgpu.vm_update_mode from the kernel command line"
        ))
    }

    fn module() -> Self {
        Self::Module(
            "nouveau: the card runs a module from another PengVIn version: get this one's with `pengvin setup nouveau`, \
             then load it with `pengvin driver nouveau --patched`"
                .to_owned(),
        )
    }

    pub fn files(game: &GameDir, lacking: &[String]) -> Self {
        let shown: Vec<&str> = lacking.iter().take(SHOWN).map(String::as_str).collect();
        let more = match lacking.len().saturating_sub(SHOWN) {
            0 => String::new(),
            more => format!(" and {more} more"),
        };
        let text = format!(
            "title files: {} lacks {}{more}, so the title may stop during startup",
            game.path().display(),
            shown.join(", ")
        );
        Self::Files(lacking.len(), text)
    }

    fn bink(game: &GameDir) -> Self {
        Self::Bink(format!(
            "title files: {} is not the original, so the title may stop during startup",
            game.path().join(BINK).display()
        ))
    }

    pub fn message(&self) -> &str {
        match self {
            Self::Graphics(_, text)
            | Self::Settings(text)
            | Self::Rebar(text)
            | Self::PageTables(text)
            | Self::Module(text)
            | Self::Files(_, text)
            | Self::Bink(text) => text,
            Self::Hud => "hud: display.hud is on but MangoHud is not installed: the title runs with no overlay",
            Self::HudCrashed => "hud: MangoHud closed the title in the last session",
            Self::Memory => "memory: no systemd user session available to set a separate limit",
            Self::Controller(_) => "controller: this user may not write the pad's hidraw node; install its udev rule",
            Self::GpuDump(_) => "gpu dump: this user may not read what the kernel saves of a hung card; install its udev rule",
        }
    }
}

pub struct Plan {
    pub settings: Settings,
    pub decided: Decided,
    pub exe: PathBuf,
    pub game: GameDir,
    pub gpus: Vec<Gpu>,
    /// How the card the title runs on reaches the CPU, when it hangs off a PCIe link.
    pub bus: Option<Bus>,
    pub driver: Driver,
    pub scope: bool,
    pub memory_max_mib: u64,
    /// How much of `memory_max_mib` the title gives back where the card turns out not to share its RAM.
    pub sharing_mib: u64,
    pub step_memory_max_mib: u64,
    /// The memory a shader pass may use when no title runs beside it.
    pub compile_memory_max_mib: u64,
    pub stamp: Stamp,
    pub notes: Vec<Note>,
}

fn vise_preloaded() -> bool {
    !unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"vise_core_get_status".as_ptr()) }.is_null()
}

pub fn on_path(tool: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join(tool).is_file()))
}

pub fn sudo(args: &[&str]) -> Option<Vec<u8>> {
    let output = Command::new("sudo")
        .arg("-n")
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

pub(crate) fn available_ram_mib() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .unwrap_or_default()
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| rest.split_whitespace().next()?.parse::<u64>().ok())
        .unwrap_or(0)
        / 1024
}

/// The memory a step may use out of `available`, keeping `reserve` free; never under 2 GiB.
fn budget(available: u64, reserve: u64) -> u64 {
    available.saturating_sub(reserve).max(2048)
}

/// A title that shares its RAM with the card has all of its memory there, and none of what the card uses can be
/// swapped out: it gets more of the RAM than one whose card has a copy.
fn title_reserve(keep_free: u64, total: u64, shared: bool, defaulted: bool) -> u64 {
    if shared && defaulted { keep_free.min(total / 8) } else { keep_free }
}

fn available_mib() -> u64 {
    let available = available_ram_mib();
    let pooled = sudo(&["cat", "/sys/kernel/debug/ttm/page_pool"])
        .and_then(|bytes| {
            let text = String::from_utf8_lossy(&bytes).into_owned();
            let words: Vec<&str> = text.lines().find(|line| line.starts_with("total"))?.split_whitespace().collect();
            let at = words.iter().position(|word| *word == "of")?;
            words.get(at.checked_sub(1)?)?.parse::<u64>().ok()
        })
        .unwrap_or(0)
        / 256;
    available + pooled
}

/// `mods`: the title loads a mod from `title.mods`.
fn env(settings: &Settings, driver: &Driver, title: bool, mods: bool) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    let mut set = |key: &str, value: &str| {
        env.insert(key.to_owned(), value.to_owned());
    };
    set("SDL_JOYSTICK_DISABLE_UDEV", "1");
    set("DISABLE_LSFGVK", "1");
    // d4r's faster shaders for DLSS preset M, where the installed model has them.
    set("D4R_ENGINE_M_FAST", "1");
    let tunables = if !title {
        STEP_TUNABLES
    } else if mods {
        TITLE_MODS_TUNABLES
    } else {
        TITLE_TUNABLES
    };
    set("GLIBC_TUNABLES", tunables);
    set("PULSE_PROP_OVERRIDE", "application.name=PengVIn");
    if title && settings.display.hud {
        set("MANGOHUD", "1");
        if let Some(config) = &settings.display.hud_config {
            set("MANGOHUD_CONFIGFILE", &config.to_string_lossy());
        }
    } else {
        set("MANGOHUD", "0");
        set("DISABLE_MANGOHUD", "1");
    }
    env.extend(dlssg_env(settings, driver, std::env::var_os("VK_ADD_LAYER_PATH")));
    env.extend(driver.env(settings));
    env
}

fn dlssg_env(settings: &Settings, driver: &Driver, layer_path: Option<std::ffi::OsString>) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    if driver.dlssg_through_nvxrt(settings) != Some(true) {
        return env;
    }
    let layer = settings.paths.dlssg().join(pengvin_gpu::vk::dlssg::LAYER_FOLDER);
    let before = layer_path.into_iter().flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>());
    let paths: Vec<PathBuf> = std::iter::once(layer.clone()).chain(before.filter(|p| *p != layer)).collect();
    if let Ok(joined) = std::env::join_paths(paths) {
        env.insert("VK_ADD_LAYER_PATH".to_owned(), joined.to_string_lossy().into_owned());
    }
    env.extend(nvxrt_env(settings));
    env
}

/// How nvxrt runs DLSS Frame Generation's kernels.
pub(crate) fn nvxrt_env(settings: &Settings) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert("NVXRT_CACHE".to_owned(), crate::setup::dlssg_cache(settings).to_string_lossy().into_owned());
    env.insert("NVXRT_TEX".to_owned(), "hw".to_owned());
    env.insert("NVXRT_ACC".to_owned(), "fast".to_owned());
    // Full's fused launches need all their workgroups on the card at once. The title's own work beside them prevents
    // that, and on NVK they give wrong frames even alone. The menu can switch to Full while the title runs.
    env.insert("NVXRT_GROUPS".to_owned(), "0".to_owned());
    env
}

fn stamp(game: &GameDir, driver: &Driver, gpus: &[Gpu], settings: &Settings, decided: &Decided) -> Result<Stamp, Failure> {
    let mut hasher = blake3::Hasher::new();
    let mut field = |bytes: &[u8]| {
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    };
    field(include_bytes!(concat!(env!("OUT_DIR"), "/shader_inputs")));
    field(pengvin_shader::SOURCE_HASH.as_bytes());
    field(&settings.rt_shadow_passes().shader_key());
    if decided.shadow_batch.is_on() {
        field(b"shadow_batch");
    }
    if settings.dev.unified_nvidia && driver.is_proprietary_nvidia(settings) {
        field(if settings.dev.rt_cores { b"shared_rt_cores" } else { b"shared" });
    }
    if let Some(sun) = crate::shadows::Preset::from_graphics(&settings.graphics).shader_key() {
        field(&sun);
    }
    if settings.raw_reflections() {
        field(b"raw_reflections");
    }
    if settings.sharpens_sun_shadows() {
        field(if settings.reconstructs_rays() { b"sharp_sun_shadows_raw" } else { b"sharp_sun_shadows" });
    }
    if settings.smooths_reflection_shadows() {
        field(b"smooth_reflection_shadows");
    }
    if settings.sharpens_reflection_shadows() {
        field(b"sharp_reflection_shadows");
    }
    if settings.title.fast_lighting {
        field(b"fast_lighting");
    }
    if !settings.dev.recoded_shaders {
        field(b"translated_shaders");
    }
    for (name, on) in pengvin_core::switch::changed(crate::settings::switch_host(settings, driver), &settings.dev.gpu) {
        field(format!("{name}={on}").as_bytes());
    }
    let shaders = match settings.display.fast_shaders {
        FastShaders::Auto if driver.mesa(settings) == Some(MesaDriver::Nvk) => FastShaders::Set(true),
        shaders => shaders,
    };
    if shaders != FastShaders::Set(false)
        && let Some(hash) = pengvin_gpu::d3d12x::precompile::native_shader_hash(shaders == FastShaders::Auto)
    {
        // NVK's older cards stay on Auto at run time, so Auto and On never share a stamp.
        if settings.display.fast_shaders == FastShaders::Auto {
            field(b"automatic_shaders");
        }
        field(hash.as_bytes());
    }
    for name in std::iter::once(SHADERS).chain(pengvin_gpu::d3d12x::precompile::EMBEDDED) {
        let path = game.path().join(name);
        let metadata = match std::fs::metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && name.ends_with(".dll") => continue,
            result => result.at(path.display())?,
        };
        let modified = (i128::from(metadata.mtime()) * 1_000_000_000 + i128::from(metadata.mtime_nsec())).max(0);
        field(name.as_bytes());
        field(format!("{} {modified}", metadata.len()).as_bytes());
    }
    field(driver.identity(gpus).at("the Vulkan driver's library")?.as_bytes());
    for gpu in gpus {
        field(format!("{:#x} {} {}", gpu.vendor, gpu.device, gpu.revision).as_bytes());
    }
    for (key, value) in env(settings, driver, false, false) {
        if driver.family == Family::Nvidia && matches!(key.as_str(), "__GL_SHADER_DISK_CACHE_PATH" | NVIDIA_CACHE_COMPATIBILITY) {
            continue;
        }
        if ((key == "MESA_SHADER_CACHE_DIR" && (driver.family == Family::Radv || driver.mesa(settings).is_some()))
            || (key == "VK_DRIVER_FILES" && driver.mesa(settings).is_some()))
            && !settings.driver.env.keys().any(|name| name.as_str() == key)
        {
            continue;
        }
        if driver_variable(&key) && key != "MESA_SHADER_CACHE_MAX_SIZE" {
            field(format!("{key}={value}").as_bytes());
        }
    }
    if let Some(hash) = pengvin_gpu::d3d12x::precompile::roots_stamp(&settings.paths.cache) {
        field(hash.as_bytes());
    }
    Ok(Stamp { digest: hasher.finalize().to_hex().to_string(), nvidia: driver.family == crate::settings::Family::Nvidia })
}

fn recording_cores() -> usize {
    let (host, placement) = pengvin_linux::cpu::host();
    host.cores(&placement.render).len()
}

impl Plan {
    pub fn inspect(
        settings: &Settings,
        file: &Path,
        driver: &Driver,
        bus: Option<&Bus>,
    ) -> Result<(GameDir, Vec<Note>), Vec<Failure>> {
        let mut problems = Vec::new();
        let game = GameDir::check(settings, file)
            .and_then(GameDir::runnable)
            .map_err(|failure| problems.push(failure))
            .ok();
        if let Some(problem) = driver.problem(settings) {
            problems.push(Failure::Driver(problem));
        }
        if settings.input.keyboard_mouse && let rico::settings::KeyBinds::File(path) = &settings.input.key_binds
            && let Err(why) = crate::settings::binding_file(path)
        {
            problems.push(Failure::Config(format!("input.key_binds: {why}")));
        }
        problems.extend(settings.display.conflicts().into_iter().map(|why| Failure::Config(why.to_owned())));
        if let Some(why) = settings.experiments.conflict() {
            problems.push(Failure::Config(why.to_owned()));
        }
        if vise_preloaded() {
            problems.push(Failure::Config("VISE loads from the Mods page, not from LD_PRELOAD.".to_owned()));
        }
        if settings.display.frame_generation == crate::settings::FrameGeneration::Fsr
            && settings.display.fidelityfx().preset().is_none()
        {
            tracing::warn!(
                upscaler = ?settings.display.upscaler,
                "display.frame_generation = \"fsr\" requires FSR, DLSS, or XeSS to supply depth and motion vectors; running with frame generation inactive"
            );
        }
        let Some((game, lacking)) = game else {
            return Err(problems);
        };
        if !problems.is_empty() {
            return Err(problems);
        }
        let mut notes = Vec::new();
        if !lacking.is_empty() {
            notes.push(Note::files(&game, &lacking));
        }
        if !game.own_bink() {
            notes.push(Note::bink(&game));
        }
        if let Some(kind) = driver.mesa(settings) {
            use crate::setup::{Step, mesa};
            let title = kind.title();
            match mesa::Mesa::of(settings).installed() {
                mesa::Installed::Broken { why } => notes.push(Note::Graphics(
                    Step::Mesa,
                    format!("{title} stopped loading and will be built again before launch: {why}"),
                )),
                mesa::Installed::Stale => notes.push(Note::Graphics(
                    Step::Mesa,
                    format!("{title} is from another PengVIn version and will be updated before launch"),
                )),
                mesa::Installed::Missing | mesa::Installed::Current => {}
            }
        }
        for step in crate::setup::pending(settings) {
            notes.push(Note::Graphics(step, format!("{} will be installed before launch", step.title())));
        }
        if settings.display.hud {
            if !super::driver::mangohud_layer() {
                notes.push(Note::Hud);
            } else if super::driver::hud_crashed() {
                notes.push(Note::HudCrashed);
            }
        }
        let user_bus = std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_some_and(|addr| !addr.is_empty())
            || std::env::var_os("XDG_RUNTIME_DIR").is_some_and(|dir| Path::new(&dir).join("bus").exists());
        if !user_bus || !on_path("systemd-run") {
            notes.push(Note::Memory);
        }
        if let Some(bus) = bus
            && bus.rebar() == Some(false)
        {
            notes.push(Note::rebar(bus));
        }
        if driver.family == Family::Radv
            && let Some(mode) = super::driver::cpu_page_tables()
        {
            notes.push(Note::page_tables(mode));
        }
        if driver.selected_gpu(settings, &super::driver::gpus()).map(super::nouveau::of) == Some(super::nouveau::Module::Older) {
            notes.push(Note::module());
        }
        if driver.family == Family::Radv {
            notes.extend(gpu_dump_note());
        }
        notes.extend(controller_note());
        Ok((game, notes))
    }

    pub fn new(resolved: &Resolved) -> Result<Self, Vec<Failure>> {
        let gpus = super::driver::gpus();
        let driver = Driver::choose(&resolved.settings, &gpus);
        let bus = Bus::chosen(&gpus, resolved.settings.driver.gpu.map(|card| (card.vendor, card.device)));
        let (game, notes) = Self::inspect(&resolved.settings, &resolved.file, &driver, bus.as_ref())?;
        let settings = resolved.settings.clone();
        let recording_defaulted = matches!(resolved.origins.of("experiments.recording_threads"), Source::Default)
            && matches!(resolved.origins.of("experiments.recording_async_compute"), Source::Default);
        let retail_build = if recording_defaulted
            && (settings.experiments.recording_threads.0 != 5 || !settings.experiments.recording_async_compute)
        {
            game.is_retail_build()
        } else {
            true
        };
        let decided = Decided::at_launch(&Launch {
            settings: &settings,
            driver: &driver,
            gpus: &gpus,
            recording_defaulted,
            retail_build,
            recording_cores: recording_cores(),
        });
        let exe = std::env::current_exe().at("this program's own file").map_err(|failure| vec![failure])?;
        let stamp = stamp(&game, &driver, &gpus, &settings, &decided).map_err(|failure| vec![failure])?;
        let scope = !notes.iter().any(|note| matches!(note, Note::Memory));
        let available = available_mib();
        let ram_mib = crate::shared_memory::meminfo_mib("MemTotal");
        let reserve = title_reserve(
            settings.run.keep_free.mib(),
            ram_mib,
            settings.dev.unified_nvidia && driver.is_proprietary_nvidia(&settings),
            matches!(resolved.origins.of("run.keep_free"), Source::Default),
        );
        let memory_max_mib = budget(ram_mib, reserve);
        let sharing_mib = memory_max_mib - budget(ram_mib, settings.run.keep_free.mib());
        let step_room = crate::shared_memory::step_room_mib(&gpus, settings.driver.gpu, available);
        let memory_max_mib = memory_max_mib
            + crate::shared_memory::cpu_chunks_mib(&gpus, settings.driver.gpu, driver.family == Family::Radv);
        let step_memory_max_mib = budget(step_room, settings.run.keep_free.mib());
        let compile_memory_max_mib = budget(available, settings.run.compile_keep_free.mib());
        Ok(Self {
            settings,
            decided,
            exe,
            game,
            gpus,
            bus,
            driver,
            scope,
            memory_max_mib,
            sharing_mib,
            step_memory_max_mib,
            compile_memory_max_mib,
            stamp,
            notes,
        })
    }

    pub fn title_env(&self) -> BTreeMap<String, String> {
        let mods = crate::mods_folder::has_enabled_mods(self.settings.title.mods.as_deref());
        env(&self.settings, &self.driver, true, mods)
    }

    pub fn steps(&self) -> Steps {
        let mut env = env(&self.settings, &self.driver, false, false);
        if crate::settings::switched(&self.settings, &self.driver, &pengvin_gpu::d3d12x::precompile::ONE_CACHE)
            && self.driver.is_proprietary_nvidia(&self.settings)
            && !self.settings.driver.env.keys().any(|key| key.as_str() == NVIDIA_CACHE)
        {
            env.insert(NVIDIA_CACHE.to_owned(), "0".to_owned());
        }
        Steps {
            exe: self.exe.clone(),
            env,
            game: self.game.clone(),
            stamp: self.stamp.clone(),
            memory_mib: self.step_memory_max_mib,
            scoped: self.scope,
            settings: self.settings.clone(),
            decided: self.decided.clone(),
        }
    }
}
