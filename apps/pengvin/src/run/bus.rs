//! How a graphics card reaches the CPU, read from sysfs: the window the CPU has onto the card's memory
//! (resizable BAR) and the PCIe lanes on the way. Neither keeps the title from starting; both cost frame rate.

use std::path::{Path, PathBuf};

use pengvin_gpu::um::CARD_REACH_MIN;

use super::driver::{AMD, Gpu, candidates};

#[derive(Debug, Clone, PartialEq)]
pub struct Bus {
    pub vendor: u32,
    /// The CPU's largest window onto the card's memory, in bytes.
    pub window: u64,
    /// The card's memory: amdgpu's count, else the largest window the card can be given (its resizable BAR's top
    /// size, which every vendor's card lists) when that is larger than the window. Unknown on a card with neither.
    pub memory: Option<u64>,
    /// The largest window the card can be given, when it has a resizable BAR: 256 MiB on an RTX 20, whose window can't
    /// grow, so turning resizable BAR on in the BIOS changes nothing for it.
    pub largest: Option<u64>,
    /// Lanes on the narrowest link between the card and the CPU, the card's internal one aside.
    pub lanes: Option<u32>,
    /// The narrowest link that runs on fewer lanes than the device below it can use: `(lanes, its lanes)`.
    pub narrowed: Option<(u32, u32)>,
    /// That link, or the narrowest one when none is narrowed: its speeds, the port above it, and why it is narrow.
    pub link: Option<Link>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub lanes: u32,
    /// The most lanes the card side of the link can use.
    pub card_lanes: u32,
    /// The most lanes the port above it can drive.
    pub slot_lanes: Option<u32>,
    /// GT/s now, which drops while the card idles, and the most each end can do.
    pub speed: Option<f32>,
    pub card_speed: Option<f32>,
    pub slot_speed: Option<f32>,
    pub cause: Cause,
}

/// Why a link runs on fewer lanes than the card can use, as far as sysfs tells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cause {
    /// Not narrowed.
    None,
    /// The processor's lanes for the slot are split with another graphics card, at this address.
    SecondCard(String),
    /// Split with an M.2 drive.
    Drive(String),
    /// Split with another device, at this address.
    Device(String),
    /// The port above has no more lanes and nothing else uses the rest: a slot wired with fewer lanes, a chipset
    /// slot, or a split set in the BIOS.
    Slot,
    /// Both ends can use more lanes than the link came up with: the card's seating, a riser, or the contacts.
    Trained,
}

impl Link {
    /// The PCIe generation a speed in GT/s belongs to.
    pub fn generation(speed: f32) -> u32 {
        match speed {
            s if s >= 64.0 => 6,
            s if s >= 32.0 => 5,
            s if s >= 16.0 => 4,
            s if s >= 8.0 => 3,
            s if s >= 5.0 => 2,
            _ => 1,
        }
    }

    /// The fastest the link can run, in GT/s: the slower end's top speed.
    pub fn rated_speed(&self) -> Option<f32> {
        match (self.card_speed, self.slot_speed) {
            (Some(card), Some(slot)) => Some(card.min(slot)),
            (card, slot) => card.or(slot),
        }
    }

    /// Bytes a second each way at the rated speed on these lanes, in GB/s: 8b/10b coding up to PCIe 2.0, 128b/130b
    /// from 3.0 to 5.0, and FLIT mode on 6.0.
    pub fn bandwidth(&self) -> Option<f32> {
        let speed = self.rated_speed()?;
        let coding = if speed <= 5.0 { 0.8 } else if speed <= 32.0 { 128.0 / 130.0 } else { 242.0 / 256.0 };
        Some(speed * self.lanes as f32 * coding / 8.0)
    }

    /// Whether the lanes it has still carry as much as PCIe 3.0 x16, which costs the title little: x8 on PCIe 4.0 or
    /// newer, both ends.
    pub fn plenty(&self) -> bool {
        self.bandwidth().is_some_and(|gbps| gbps >= 15.0)
    }

    /// One line for the run's log: the lanes, the speeds, the bandwidth and the cause.
    pub fn summary(&self) -> String {
        let speed = |gts: Option<f32>| gts.map_or_else(|| "unknown speed".to_owned(), |gts| format!("{gts} GT/s (PCIe {}.0)", Self::generation(gts)));
        let mut line = format!("x{} of the card's x{}, at {} now", self.lanes, self.card_lanes, speed(self.speed));
        line += &format!("; card rated {}", speed(self.card_speed));
        if self.slot_lanes.is_some() || self.slot_speed.is_some() {
            let lanes = self.slot_lanes.map_or_else(String::new, |lanes| format!("x{lanes} "));
            line += &format!(", slot {lanes}{}", speed(self.slot_speed));
        }
        if let Some(gbps) = self.bandwidth() {
            line += &format!("; {gbps:.1} GB/s each way at full speed");
        }
        let cause = match &self.cause {
            Cause::None => String::new(),
            Cause::SecondCard(at) => format!("; lanes split with the graphics card at {at}"),
            Cause::Drive(at) => format!("; lanes split with the M.2 drive at {at}"),
            Cause::Device(at) => format!("; lanes split with the device at {at}"),
            Cause::Slot => "; the slot has no more lanes".to_owned(),
            Cause::Trained => "; both ends can use more lanes: check the card's seating and any riser".to_owned(),
        };
        line + &cause
    }
}

/// The card's directory under `/sys/devices`, or its own path when that cannot be resolved.
fn device(gpu: &Gpu) -> PathBuf {
    std::fs::canonicalize(&gpu.sysfs).unwrap_or_else(|_| gpu.sysfs.clone())
}

impl Bus {
    /// The card the title will run on: of the cards on a PCIe link, the one with the most memory. A discrete card
    /// with resizable BAR off still wins over integrated graphics, by the memory it lists rather than the window it has.
    /// A card without a kernel driver the title can use only counts if there is no other.
    pub fn of(gpus: &[Gpu]) -> Option<Self> {
        candidates(gpus, |_| true)
            .into_iter()
            .filter_map(|gpu| Self::read(&device(gpu), gpu.vendor))
            .max_by_key(|bus| bus.memory.unwrap_or(bus.window))
    }

    /// The card a setting names, by vendor and device id, else the one `of` picks.
    pub fn chosen(gpus: &[Gpu], card: Option<(u32, u32)>) -> Option<Self> {
        let named = card.and_then(|(vendor, device)| gpus.iter().find(|gpu| gpu.vendor == vendor && gpu.device_id() == Some(device)));
        match named {
            Some(gpu) => Self::read(&device(gpu), gpu.vendor),
            None => Self::of(gpus),
        }
    }

    /// `device` is the card's directory under `/sys/devices`, so its parents are the bridges to the CPU.
    pub fn read(device: &Path, vendor: u32) -> Option<Self> {
        // A card with no link of its own (graphics inside the processor) has nothing to read here.
        number::<u32>(&device.join("current_link_width"))?;
        let ends = pengvin_core::gpu::pcie_ends(device);
        let ends: Vec<(&PathBuf, (u32, u32))> = ends.iter().map(|(dir, lanes, max)| (dir, (*lanes, *max))).collect();
        // The card's own link, behind a switch on the card, can be one inside it (an Arc A380's reads x1): the
        // lanes shown are those of the links above it, unless it hangs off the root port alone.
        let shown = if ends.len() > 1 { &ends[..ends.len() - 1] } else { &ends[..] };
        let narrowed = ends.iter().filter(|(_, (lanes, max))| lanes < max).min_by_key(|(_, (lanes, _))| *lanes);
        let link = narrowed.or_else(|| shown.iter().min_by_key(|(_, (lanes, _))| *lanes)).map(|&(dir, (lanes, card_lanes))| {
            let port = dir.parent();
            let slot_lanes = port.and_then(|port| number(&port.join("max_link_width")));
            Link {
                lanes,
                card_lanes,
                slot_lanes,
                speed: speed(&dir.join("current_link_speed")),
                card_speed: speed(&dir.join("max_link_speed")),
                slot_speed: port.and_then(|port| speed(&port.join("max_link_speed"))),
                cause: if lanes >= card_lanes {
                    Cause::None
                } else if slot_lanes.is_none_or(|slot| slot >= card_lanes) {
                    Cause::Trained
                } else {
                    port.map_or(Cause::Slot, sharer)
                },
            }
        });
        let window = pengvin_core::gpu::pci_window(device)?;
        let largest = pengvin_core::gpu::resizable_bar(device);
        Some(Self {
            vendor,
            window,
            memory: vram(device).or(largest.filter(|&largest| largest > window)),
            largest,
            lanes: shown.iter().map(|(_, (lanes, _))| *lanes).min(),
            narrowed: narrowed.map(|&(_, link)| link),
            link,
        })
    }

    /// Whether resizable BAR is on: the CPU reaches the runtime's least of the card's memory, or all of a card with
    /// less than that. Unknown when the window is short of the least and the card's memory is unknown, except on
    /// NVIDIA: every NVIDIA card the title runs on has more memory than that least.
    pub fn rebar(&self) -> Option<bool> {
        if self.window >= CARD_REACH_MIN {
            return Some(true);
        }
        match self.memory {
            Some(memory) => Some(self.window >= memory),
            None => (self.vendor == pengvin_core::gpu::NVIDIA).then_some(false),
        }
    }

    /// Whether the BIOS can give the CPU the window the runtime needs: not on a card whose resizable BAR stops short
    /// of it, such as every RTX 20 and GTX 16. A card that lists no resizable BAR may get one from a VBIOS update, as
    /// early RTX 30 cards do, so it counts as one that can.
    pub fn bar_grows(&self) -> bool {
        self.largest.is_none_or(|largest| largest >= CARD_REACH_MIN)
    }

    /// Whether a run on this card can fill the kernel's RAM side for it and lose the GPU: amdgpu's, when the title's
    /// memory stays in system RAM.
    pub fn runs_out(&self) -> bool {
        self.vendor == AMD && self.rebar() == Some(false)
    }
}

/// The card's lanes are short at a root port that has no more: the other functions of the same port device are the
/// rest of the processor's lanes for that slot, split off. What sits under the first one with a link up says why.
fn sharer(port: &Path) -> Cause {
    let (Some(host), Some(name)) = (port.parent(), port.file_name().and_then(|name| name.to_str())) else {
        return Cause::Slot;
    };
    // A port inside a switch, such as the chipset's, shares nothing that sysfs shows.
    if !host.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with("pci")) {
        return Cause::Slot;
    }
    let Ok(entries) = std::fs::read_dir(host) else { return Cause::Slot };
    let mut siblings: Vec<PathBuf> = entries
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|dir| {
            dir.file_name().and_then(|other| other.to_str()).is_some_and(|other| {
                function(other) && other != name && other[..10] == name[..10]
            }) && number::<u32>(&dir.join("current_link_width")).is_some_and(|lanes| lanes > 0)
        })
        .collect();
    siblings.sort();
    let mut found = Cause::Slot;
    for sibling in siblings {
        let mut below = Vec::new();
        devices(&sibling, &mut below);
        let class = |dir: &PathBuf| std::fs::read_to_string(dir.join("class")).ok().and_then(|class| u32::from_str_radix(class.trim().trim_start_matches("0x"), 16).ok());
        let at = |dir: &PathBuf| dir.file_name().and_then(|name| name.to_str()).unwrap_or_default().to_owned();
        if let Some(card) = below.iter().find(|dir| class(dir).is_some_and(|class| class >> 16 == 0x03)) {
            return Cause::SecondCard(at(card));
        }
        if let Some(drive) = below.iter().find(|dir| class(dir).is_some_and(|class| class >> 8 == 0x0108)) {
            found = Cause::Drive(at(drive));
        } else if found == Cause::Slot && let Some(device) = below.iter().find(|dir| class(dir).is_some_and(|class| class >> 16 != 0x06)) {
            found = Cause::Device(at(device));
        }
    }
    found
}

/// Every PCI function below a port, depth first.
fn devices(dir: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.file_name().and_then(|name| name.to_str()).is_some_and(function) {
            found.push(path.clone());
            devices(&path, found);
        }
    }
}

/// A link speed as sysfs writes it, "16.0 GT/s PCIe", in GT/s; "Unknown" when the link is down.
fn speed(path: &Path) -> Option<f32> {
    std::fs::read_to_string(path).ok()?.split_whitespace().next()?.parse().ok().filter(|&gts: &f32| gts > 0.0)
}

fn function(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() == 12 && bytes[4] == b':' && bytes[7] == b':' && bytes[10] == b'.'
}

fn number<T: std::str::FromStr>(path: &Path) -> Option<T> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// amdgpu's count of the card's memory, else the largest size any of its BARs can be resized to.
fn vram(device: &Path) -> Option<u64> {
    number(&device.join("mem_info_vram_total"))
}
