use crate::model::{Architecture, Hardware, Vendor};
use anyhow::{Context, Result};
use pengvin_core::gpu::{AMD, INTEL, NVIDIA, pci_table};
use std::path::PathBuf;

fn model(vendor: u32, device: u32) -> Option<String> {
    let table = pci_table()?;
    let mut current = None;
    for line in table.lines() {
        if line.is_empty() || line.starts_with('#') || line.starts_with("\t\t") {
            continue;
        }
        if !line.starts_with('\t') {
            current = line
                .get(..4)
                .and_then(|id| u32::from_str_radix(id, 16).ok());
        } else if current == Some(vendor)
            && line
                .get(1..5)
                .and_then(|id| u32::from_str_radix(id, 16).ok())
                == Some(device)
        {
            let name = line.get(5..)?.trim();
            let name = name
                .split_once('[')
                .and_then(|(_, rest)| rest.split_once(']'))
                .map_or(name, |(inner, _)| inner);
            return Some(name.to_owned());
        }
    }
    None
}

fn read(path: PathBuf) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|text| text.trim().to_owned())
}

pub(crate) fn meminfo(field: &str) -> Option<u64> {
    read("/proc/meminfo".into())?.lines().find_map(|line| {
        line.strip_prefix(field)?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
    })
}

fn nvidia_memory(bus: &str) -> u64 {
    std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            bus,
            "--query-gpu=memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
        .and_then(|output| {
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .filter_map(|line| line.trim().parse::<u64>().ok())
                .max()
        })
        .map_or(0, |megabytes| megabytes << 20)
}

fn screen() -> (u64, u64) {
    std::fs::read_dir("/sys/class/drm")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            read(entry.path().join("status")).is_some_and(|status| status == "connected")
        })
        .filter_map(|entry| {
            let modes = read(entry.path().join("modes"))?;
            let (width, height) = modes.lines().next()?.split_once('x')?;
            let height: String = height.chars().take_while(char::is_ascii_digit).collect();
            Some((width.parse::<u64>().ok()?, height.parse::<u64>().ok()?))
        })
        .max_by_key(|(width, height)| width * height)
        .unwrap_or_default()
}

pub fn detect(gpu: Option<[u32; 2]>) -> Result<Hardware> {
    let card = pengvin_core::gpu::gpus()
        .into_iter()
        .filter(|c| {
            c.device_id()
                .is_some_and(|device| gpu.is_none_or(|id| id == [c.vendor, device]))
        })
        .max_by_key(|c| (c.boot, c.memory))
        .context("no compatible graphics card")?;
    let vendor_id = card.vendor;
    let device = card.device_id().context("missing device id")?;
    let dir = card.sysfs;
    let vendor = match vendor_id {
        AMD => Vendor::Amd,
        NVIDIA => Vendor::Nvidia,
        INTEL => Vendor::Intel,
        _ => Vendor::Other,
    };
    let architecture = if vendor == Vendor::Amd {
        match device {
            0x7550..=0x75ff => Some(Architecture::Rdna4),
            0x7440..=0x74ff | 0x15bf | 0x1900 | 0x150e | 0x1586 | 0x1114 => {
                Some(Architecture::Rdna3)
            }
            0x73a0..=0x743f | 0x1681 | 0x164e => Some(Architecture::Rdna2),
            _ => None,
        }
    } else if vendor == Vendor::Nvidia {
        match device {
            0x1e00..=0x1fff | 0x2180..=0x21ff => Some(Architecture::Turing),
            0x20b0..=0x20ff | 0x2200..=0x25ff => Some(Architecture::Ampere),
            0x2600..=0x28ff => Some(Architecture::Ada),
            0x2b00..=0x2fff => Some(Architecture::Blackwell),
            _ => None,
        }
    } else {
        None
    };
    let info = vulkan(vendor_id, device);
    let vram = if vendor == Vendor::Nvidia {
        info.vram.unwrap_or_else(|| {
            nvidia_memory(dir.file_name().and_then(|n| n.to_str()).unwrap_or_default())
        })
    } else {
        read(dir.join("mem_info_vram_total"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    };
    let ram = meminfo("MemTotal:").unwrap_or(0) * 1024;
    let cpu = read("/proc/cpuinfo".into())
        .and_then(|text| {
            text.lines().find_map(|s| {
                s.strip_prefix("model name")?
                    .split_once(':')
                    .map(|(_, n)| n.trim().to_owned())
            })
        })
        .unwrap_or_default();
    let driver = std::fs::read_link(dir.join("driver"))
        .ok()
        .and_then(|p| p.file_name()?.to_str().map(str::to_owned))
        .unwrap_or_default();
    let driver = read(PathBuf::from("/sys/module").join(&driver).join("version"))
        .map_or(driver.clone(), |v| format!("{driver} {v}"));
    let (w, h) = screen();
    let (cores, sockets) = topology();
    let (pcie_lanes, pcie_gt) = pcie(&dir);
    let rebar = pengvin_core::gpu::pci_window(&dir)
        .filter(|_| vram > 512 << 20)
        .map(|n| n > 256 << 20 && n >= vram * 9 / 10);
    // After the kernel driver, so a target's driver filter that names it still matches.
    let driver = match &info.mesa {
        Some(mesa) if !driver.contains(mesa.as_str()) => format!("{driver} · {mesa}"),
        _ => driver,
    };
    Ok(Hardware {
        cores,
        sockets,
        pcie_lanes,
        pcie_gt,
        rebar,
        extensions: info.extensions,
        vendor,
        architecture,
        device,
        gpu: info
            .name
            .or_else(|| model(vendor_id, device))
            .unwrap_or_else(|| format!("{vendor_id:04x}:{device:04x}")),
        cpu,
        driver,
        vram,
        ram,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
        output: [w as u32, h as u32],
    })
}

#[derive(Clone, Default)]
struct VulkanInfo {
    name: Option<String>,
    vram: Option<u64>,
    extensions: Vec<String>,
    /// The Mesa release the driver came from, as "Mesa 26.0.1", where it is Mesa's.
    mesa: Option<String>,
}

/// The lanes and the rated speed in GT/s of the narrowest link between the card and the processor, as the run log's
/// `pcie` line reads them: a card in a slot split x8/x8 reports 8, not its own 16, and not the link inside a card
/// that has a switch on it. The speed is the least both ends are made for, as the link slows down when idle.
fn pcie(dir: &std::path::Path) -> (u32, u32) {
    let device = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let ends = pengvin_core::gpu::pcie_ends(&device);
    let shown = if ends.len() > 1 { &ends[..ends.len() - 1] } else { &ends[..] };
    let narrowed = ends.iter().filter(|(_, lanes, max)| lanes < max).min_by_key(|(_, lanes, _)| *lanes);
    let Some((end, _, _)) = narrowed.or_else(|| shown.iter().min_by_key(|(_, lanes, _)| *lanes)) else {
        return (0, 0);
    };
    let gts = |dir: &std::path::Path| {
        read(dir.join("max_link_speed")).and_then(|n| n.split_whitespace().next()?.parse::<f32>().ok())
    };
    let rated = [Some(end.as_path()), end.parent()].into_iter().flatten().filter_map(gts).reduce(f32::min);
    let lanes = shown.iter().map(|(_, lanes, _)| *lanes).min().unwrap_or_default();
    (lanes, rated.unwrap_or_default() as u32)
}

fn vulkan(vendor: u32, device: u32) -> VulkanInfo {
    static CACHE: std::sync::LazyLock<
        std::sync::Mutex<std::collections::HashMap<(u32, u32), VulkanInfo>>,
    > = std::sync::LazyLock::new(Default::default);
    let mut entries = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    entries
        .entry((vendor, device))
        .or_insert_with(|| unsafe {
            let Ok(entry) = ash::Entry::load() else {
                return VulkanInfo::default();
            };
            // Vulkan 1.2 for the driver's own name and version.
            let app = ash::vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_2);
            let Ok(instance) = entry.create_instance(&ash::vk::InstanceCreateInfo::default().application_info(&app), None)
            else {
                return VulkanInfo::default();
            };
            let info = instance
                .enumerate_physical_devices()
                .unwrap_or_default()
                .into_iter()
                .find_map(|card| {
                    let props = instance.get_physical_device_properties(card);
                    if (props.vendor_id, props.device_id) != (vendor, device) {
                        return None;
                    }
                    let name = props
                        .device_name_as_c_str()
                        .ok()
                        .and_then(|name| name.to_str().ok())
                        .map(str::trim)
                        .map(|s| s.split_once(" (RADV ").map_or(s, |(name, _)| name))
                        .filter(|s| !s.is_empty() && crate::model::printable(s, 160))
                        .map(str::to_owned);
                    let mut driver = ash::vk::PhysicalDeviceDriverProperties::default();
                    if props.api_version >= ash::vk::API_VERSION_1_2 {
                        let mut both = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
                        instance.get_physical_device_properties2(card, &mut both);
                    }
                    let mesa = driver
                        .driver_info_as_c_str()
                        .ok()
                        .and_then(|info| info.to_str().ok())
                        .map(str::trim)
                        .filter(|info| info.starts_with("Mesa ") && info.len() <= 64 && !info.chars().any(char::is_control))
                        .map(str::to_owned);
                    let memory = instance.get_physical_device_memory_properties(card);
                    let vram = memory.memory_heaps_as_slice().iter()
                        .filter(|heap| heap.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL))
                        .map(|heap| heap.size)
                        .max()
                        .filter(|size| *size > 0);
                    Some(VulkanInfo {
                        vram,
                        mesa,
                        name,
                        extensions: instance
                            .enumerate_device_extension_properties(card)
                            .unwrap_or_default()
                            .into_iter()
                            .filter_map(|p| {
                                Some(p.extension_name_as_c_str().ok()?.to_str().ok()?.to_owned())
                            })
                            .collect(),
                    })
                });
            instance.destroy_instance(None);
            info.unwrap_or_default()
        })
        .clone()
}
fn topology() -> (u32, u32) {
    let mut cores = std::collections::HashSet::new();
    let mut sockets = std::collections::HashSet::new();
    for cpu in std::fs::read_dir("/sys/devices/system/cpu")
        .into_iter()
        .flatten()
        .flatten()
    {
        let path = cpu.path().join("topology");
        if let (Some(socket), Some(core)) = (
            read(path.join("physical_package_id")),
            read(path.join("core_id")),
        ) {
            sockets.insert(socket.clone());
            cores.insert((socket, core));
        }
    }
    (cores.len() as u32, sockets.len() as u32)
}
