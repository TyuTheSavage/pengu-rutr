pub mod nvidia;
pub mod phase;
pub mod shadows;
pub mod streamed;

use std::path::{Path, PathBuf};

pub const AMD: u32 = 0x1002;
pub const NVIDIA: u32 = 0x10de;
pub const INTEL: u32 = 0x8086;

pub fn pci_table() -> Option<String> {
    ["/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids"]
        .iter()
        .find_map(|path| std::fs::read_to_string(path).ok())
}

#[derive(Debug, Clone)]
pub struct Gpu {
    pub sysfs: PathBuf,
    pub vendor: u32,
    pub device: String,
    pub revision: String,
    pub boot: bool,
    pub memory: u64,
}

fn read(path: PathBuf) -> Option<String> {
    Some(std::fs::read_to_string(path).ok()?.trim().to_owned())
}

fn hex(text: &str) -> Option<u64> {
    u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
}

fn vram(dir: &Path) -> Option<u64> {
    read(dir.join("mem_info_vram_total"))?.parse().ok()
}

/// Largest size any of the card's BARs can be resized to: in `resourceN_resize`, bit `n` stands for `2^n` MiB.
pub fn resizable_bar(dir: &Path) -> Option<u64> {
    (0..6)
        .filter_map(|bar| {
            let sizes = read(dir.join(format!("resource{bar}_resize")))?;
            let sizes = u64::from_str_radix(&sizes, 16).ok().filter(|&sizes| sizes != 0)?;
            (1u64 << 20).checked_mul(1u64.checked_shl(63 - sizes.leading_zeros())?)
        })
        .max()
}

fn memory(dir: &Path) -> u64 {
    vram(dir).max(resizable_bar(dir)).max(memory_bar(dir)).unwrap_or(0)
}

fn memory_bar(dir: &Path) -> Option<u64> {
    read(dir.join("resource"))?
        .lines()
        .take(6)
        .filter_map(|line| {
            let mut words = line.split_whitespace().map(hex);
            let (start, end, flags) = (words.next()??, words.next()??, words.next()??);
            (flags & 0x200 != 0 && end > start).then(|| end - start + 1)
        })
        .max()
}

/// Whether sysfs shows an AMD APU carve-out (all VRAM CPU-visible and larger than its PCIe BAR).
pub fn shares_ram(dir: &Path) -> bool {
    let (Some(bar), Some(total), Some(visible)) = (
        memory_bar(dir),
        vram(dir),
        read(dir.join("mem_info_vis_vram_total")).and_then(|text| text.parse::<u64>().ok()),
    ) else {
        return false;
    };
    visible == total && visible > bar
}

pub fn pci_window(dir: &Path) -> Option<u64> {
    if shares_ram(dir) {
        return None;
    }
    memory_bar(dir)
}

pub fn gpus() -> Vec<Gpu> {
    let Ok(devices) = std::fs::read_dir("/sys/bus/pci/devices") else {
        return Vec::new();
    };
    let mut found: Vec<Gpu> = devices
        .flatten()
        .filter_map(|entry| {
            let dir = entry.path();
            if !read(dir.join("class"))?.starts_with("0x03") {
                return None;
            }
            Some(Gpu {
                vendor: u32::try_from(hex(&read(dir.join("vendor"))?)?).ok()?,
                device: read(dir.join("device")).unwrap_or_default(),
                revision: read(dir.join("revision")).unwrap_or_default(),
                boot: read(dir.join("boot_vga")).is_some_and(|flag| flag == "1"),
                memory: memory(&dir),
                sysfs: dir,
            })
        })
        .collect();
    found.sort_by(|a, b| a.sysfs.cmp(&b.sysfs));
    found
}

impl Gpu {
    pub fn device_id(&self) -> Option<u32> {
        hex(&self.device).and_then(|id| u32::try_from(id).ok())
    }
}

/// The PCIe links between a card and the processor, from the root port down, as (the end facing the processor,
/// its lanes now, the most it can use). Below the root port, ports alternate: the root port and a switch's
/// downstream ports face the card, the card and a switch's upstream port face the processor. Each end of a link
/// shows that link, so only the ends that face the processor are read: the device's own lanes, not a wider slot's.
/// The last is the card's own, which behind a switch on the card can be one inside it. Empty for graphics inside
/// the processor. `device` is the card's path under /sys/devices.
pub fn pcie_ends(device: &Path) -> Vec<(PathBuf, u32, u32)> {
    let function = |dir: &&Path| {
        dir.file_name().and_then(|name| name.to_str()).is_some_and(|name| {
            let bytes = name.as_bytes();
            bytes.len() == 12 && bytes[4] == b':' && bytes[7] == b':' && bytes[10] == b'.'
        })
    };
    let number = |path: PathBuf| read(path)?.parse::<u32>().ok();
    if number(device.join("current_link_width")).is_none() {
        return Vec::new();
    }
    let path: Vec<&Path> = device.ancestors().take_while(function).collect();
    path.iter()
        .rev()
        .skip(1)
        .step_by(2)
        .filter_map(|dir| {
            let lanes = number(dir.join("current_link_width")).filter(|&lanes| lanes > 0)?;
            Some((dir.to_path_buf(), lanes, number(dir.join("max_link_width")).unwrap_or(lanes)))
        })
        .collect()
}
