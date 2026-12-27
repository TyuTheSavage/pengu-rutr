use std::fs::File;
use std::mem::size_of;
use std::os::fd::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};

/// `_IOW('d', 0x45, struct drm_amdgpu_info)` from `<drm/amdgpu_drm.h>`.
const DRM_IOCTL_AMDGPU_INFO: libc::c_ulong = 0x4020_6445;
const AMDGPU_INFO_DEV_INFO: u32 = 0x16;
const DRM_AMDGPU_INFO_DEVICE_SIZE: usize = 448;
const AMDGPU_INFO_DEVICE_IDS_FLAGS: usize = 136;
const AMDGPU_IDS_FLAGS_FUSION: u64 = 0x1;

/// Standard DRM KMS ioctls from `<drm/drm.h>` and `<drm/drm_mode.h>`.
const DRM_IOCTL_MODE_GETRESOURCES: libc::c_ulong = 0xc040_64a0;
const DRM_IOCTL_MODE_GETCRTC: libc::c_ulong = 0xc068_64a1;
const DRM_IOCTL_MODE_GETENCODER: libc::c_ulong = 0xc014_64a6;
const DRM_IOCTL_MODE_GETCONNECTOR: libc::c_ulong = 0xc050_64a7;
const DRM_IOCTL_MODE_GETPROPERTY: libc::c_ulong = 0xc040_64aa;
const DRM_IOCTL_MODE_OBJ_GETPROPERTIES: libc::c_ulong = 0xc020_64b9;
const DRM_MODE_OBJECT_CONNECTOR: u32 = 0xc0c0_c0c0;
const DRM_MODE_CONNECTED: u32 = 1;
const DRM_PROP_NAME_LEN: usize = 32;
const DRM_DISPLAY_MODE_LEN: usize = 32;

fn nouveau_parameter(fd: RawFd, param: u64, value: u64) -> Result<u64, i32> {
    const DRM_IOCTL_NOUVEAU_GETPARAM: libc::c_ulong = 0xc010_6440;
    let mut query = [param, value];
    // SAFETY: `query` is the `struct drm_nouveau_getparam` the ioctl reads and writes, and it outlives the call.
    let result = unsafe { libc::ioctl(fd, DRM_IOCTL_NOUVEAU_GETPARAM, query.as_mut_ptr()) };
    if result == 0 { Ok(query[1]) } else { Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0)) }
}

fn nouveau_getparam(fd: RawFd, param: u64) -> Result<u64, i32> {
    nouveau_parameter(fd, param, 0)
}

const NOUVEAU_GETPARAM_PENGVIN_PAGE_REFS: u64 = 0x5056_4707;

pub fn nouveau_keep_page_tables(fd: RawFd) -> bool {
    nouveau_parameter(fd, NOUVEAU_GETPARAM_PENGVIN_PAGE_REFS, 1) == Ok(1)
}

pub fn nouveau_keep_ram_in_l2(fd: RawFd) -> bool {
    const NOUVEAU_GETPARAM_PENGVIN_RAM_IN_L2: u64 = 0x5056_470a;
    nouveau_parameter(fd, NOUVEAU_GETPARAM_PENGVIN_RAM_IN_L2, 1) == Ok(1)
}

pub fn nouveau_lost_channels(fd: RawFd) -> Option<u64> {
    const NOUVEAU_GETPARAM_PENGVIN_LOST_CHANNELS: u64 = 0x5056_470b;
    nouveau_getparam(fd, NOUVEAU_GETPARAM_PENGVIN_LOST_CHANNELS).ok()
}

pub fn nouveau_reused_bytes(fd: RawFd) -> Option<u64> {
    nouveau_getparam(fd, NOUVEAU_GETPARAM_PENGVIN_PAGE_REFS).ok()
}

pub fn nouveau_stray_bytes(fd: RawFd) -> Option<u64> {
    const NOUVEAU_GETPARAM_PENGVIN_STRAYS: u64 = 0x5056_4709;
    nouveau_getparam(fd, NOUVEAU_GETPARAM_PENGVIN_STRAYS).ok()
}

pub fn nouveau_vram_used(fd: RawFd) -> Option<u64> {
    const NOUVEAU_GETPARAM_VRAM_USED: u64 = 19;
    nouveau_getparam(fd, NOUVEAU_GETPARAM_VRAM_USED).ok()
}

pub fn nouveau_hold_max_clocks(fd: RawFd) -> bool {
    const NOUVEAU_GETPARAM_PENGVIN_MAX_CLOCKS: u64 = 0x5056_4703;
    nouveau_getparam(fd, NOUVEAU_GETPARAM_PENGVIN_MAX_CLOCKS) == Ok(1)
}

pub fn nouveau_page_bytes(fd: RawFd) -> Option<[u64; 3]> {
    const DRM_IOCTL_NOUVEAU_GETPARAM: libc::c_ulong = 0xc010_6440;
    const NOUVEAU_GETPARAM_PENGVIN_LIVE_PAGES: u64 = 0x5056_4702;
    let mut bytes = [21, 16, 12];
    for page in &mut bytes {
        let mut query = [NOUVEAU_GETPARAM_PENGVIN_LIVE_PAGES, *page];
        if unsafe { libc::ioctl(fd, DRM_IOCTL_NOUVEAU_GETPARAM, query.as_mut_ptr()) } != 0 {
            return None;
        }
        *page = query[1];
    }
    Some(bytes)
}

/// Asks the Nouveau module behind `fd` for PengVIn's placement version (`patches/nvidia/nouveau.patch`).
/// `Ok` means the module is the patched one: it answers 0 until the client sets up its address space.
/// The standard module refuses the query with `EINVAL`. Any other error is returned as its errno.
pub fn nouveau_place_version(fd: RawFd) -> Result<u64, i32> {
    const NOUVEAU_GETPARAM_PENGVIN_GEM_PLACE: u64 = 0x5056_4701;
    nouveau_getparam(fd, NOUVEAU_GETPARAM_PENGVIN_GEM_PLACE)
}

#[repr(C)]
struct DrmAmdgpuInfo {
    return_pointer: u64,
    return_size: u32,
    query: u32,
    _query_args: [u64; 2],
}

const _: () = assert!(size_of::<DrmAmdgpuInfo>() == 32);

/// Hardware identity fields from the prefix of Linux `struct drm_amdgpu_info_device`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmdgpuDeviceInfo {
    pub device_id: u32,
    pub chip_rev: u32,
    pub external_rev: u32,
    pub pci_rev: u32,
    pub family: u32,
}

const _: () = assert!(size_of::<AmdgpuDeviceInfo>() == 20);

/// Queries `AMDGPU_INFO_DEV_INFO` from the DRM render node matching `pci_slot` (`DDDD:BB:DD.F`).
pub fn amdgpu_device_info_at_pci(pci_slot: &str) -> Option<AmdgpuDeviceInfo> {
    let node = render_node_for_pci(Path::new("/sys/class/drm"), pci_slot)?;
    let dev_path = Path::new("/dev/dri").join(node);
    let file = File::open(dev_path).ok()?;
    let raw = query_amdgpu_dev_info(&file)?;
    // SAFETY: `raw` is 448 bytes (>= `size_of::<AmdgpuDeviceInfo>()`) and `AmdgpuDeviceInfo` is plain `u32` fields.
    Some(unsafe { raw.as_ptr().cast::<AmdgpuDeviceInfo>().read_unaligned() })
}

pub fn amdgpu_shares_ram_at_pci(pci_slot: &str) -> Option<bool> {
    let node = render_node_for_pci(Path::new("/sys/class/drm"), pci_slot)?;
    let file = File::open(Path::new("/dev/dri").join(node)).ok()?;
    let raw = query_amdgpu_dev_info(&file)?;
    let flags = raw.get(AMDGPU_INFO_DEVICE_IDS_FLAGS..AMDGPU_INFO_DEVICE_IDS_FLAGS + 8)?;
    Some(u64::from_ne_bytes(flags.try_into().ok()?) & AMDGPU_IDS_FLAGS_FUSION != 0)
}

fn render_node_for_pci(sysfs_drm: &Path, pci_slot: &str) -> Option<String> {
    let entries = std::fs::read_dir(sysfs_drm).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.starts_with("renderD") {
            continue;
        }
        let uevent_path: PathBuf = entry.path().join("device/uevent");
        let Ok(uevent) = std::fs::read_to_string(uevent_path) else {
            continue;
        };
        let mut is_amdgpu = false;
        let mut slot_matches = false;
        for line in uevent.lines() {
            if line == "DRIVER=amdgpu" {
                is_amdgpu = true;
            } else if let Some(slot) = line.strip_prefix("PCI_SLOT_NAME=")
                && slot.eq_ignore_ascii_case(pci_slot)
            {
                slot_matches = true;
            }
        }
        if is_amdgpu && slot_matches {
            return Some(name.to_owned());
        }
    }
    None
}

fn query_amdgpu_dev_info(file: &File) -> Option<[u8; DRM_AMDGPU_INFO_DEVICE_SIZE]> {
    let mut raw = [0u8; DRM_AMDGPU_INFO_DEVICE_SIZE];
    let info = DrmAmdgpuInfo {
        return_pointer: raw.as_mut_ptr() as u64,
        return_size: raw.len() as u32,
        query: AMDGPU_INFO_DEV_INFO,
        _query_args: [0; 2],
    };
    // SAFETY: `file` is an open DRM render node, `info` is a valid `drm_amdgpu_info`,
    // and the kernel writes at most `raw.len()` bytes into `raw`.
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), DRM_IOCTL_AMDGPU_INFO as _, &raw const info) };
    (rc >= 0).then_some(raw)
}

#[repr(C)]
#[derive(Default)]
struct DrmModeCardRes {
    fb_id_ptr: u64,
    crtc_id_ptr: u64,
    connector_id_ptr: u64,
    encoder_id_ptr: u64,
    count_fbs: u32,
    count_crtcs: u32,
    count_connectors: u32,
    count_encoders: u32,
    min_width: u32,
    max_width: u32,
    min_height: u32,
    max_height: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct DrmModeModeInfo {
    clock: u32,
    hdisplay: u16,
    hsync_start: u16,
    hsync_end: u16,
    htotal: u16,
    hskew: u16,
    vdisplay: u16,
    vsync_start: u16,
    vsync_end: u16,
    vtotal: u16,
    vscan: u16,
    vrefresh: u32,
    flags: u32,
    kind: u32,
    name: [u8; DRM_DISPLAY_MODE_LEN],
}

#[repr(C)]
#[derive(Default)]
struct DrmModeGetConnector {
    encoders_ptr: u64,
    modes_ptr: u64,
    props_ptr: u64,
    prop_values_ptr: u64,
    count_modes: u32,
    count_props: u32,
    count_encoders: u32,
    encoder_id: u32,
    connector_id: u32,
    connector_type: u32,
    connector_type_id: u32,
    connection: u32,
    mm_width: u32,
    mm_height: u32,
    subpixel: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeGetEncoder {
    encoder_id: u32,
    encoder_type: u32,
    crtc_id: u32,
    possible_crtcs: u32,
    possible_clones: u32,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeCrtc {
    set_connectors_ptr: u64,
    count_connectors: u32,
    crtc_id: u32,
    fb_id: u32,
    x: u32,
    y: u32,
    gamma_size: u32,
    mode_valid: u32,
    mode: DrmModeModeInfo,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeObjGetProperties {
    props_ptr: u64,
    prop_values_ptr: u64,
    count_props: u32,
    obj_id: u32,
    obj_type: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeGetProperty {
    values_ptr: u64,
    enum_blob_ptr: u64,
    prop_id: u32,
    flags: u32,
    name: [u8; DRM_PROP_NAME_LEN],
    count_values: u32,
    count_enum_blobs: u32,
}

const _: () = assert!(size_of::<DrmModeCardRes>() == 64);
const _: () = assert!(size_of::<DrmModeModeInfo>() == 68);
const _: () = assert!(size_of::<DrmModeGetConnector>() == 80);
const _: () = assert!(size_of::<DrmModeGetEncoder>() == 20);
const _: () = assert!(size_of::<DrmModeCrtc>() == 104);
const _: () = assert!(size_of::<DrmModeObjGetProperties>() == 32);
const _: () = assert!(size_of::<DrmModeGetProperty>() == 64);

/// A connected DRM display output with its kernel VRR capability and active refresh rate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectorInfo {
    /// Kernel connector name matching Wayland/winit output names (e.g. `"HDMI-A-1"`, `"DP-1"`).
    pub name: String,
    /// Value of the DRM `vrr_capable` connector property when exposed by the kernel driver.
    pub vrr_capable: Option<bool>,
    /// Active CRTC refresh rate in Hz when the connector is currently driven by a CRTC.
    pub refresh_hz: Option<u32>,
}

fn connector_name(connector_type: u32, type_id: u32) -> Option<String> {
    let prefix = match connector_type {
        1 => "VGA",
        2 => "DVI-I",
        3 => "DVI-D",
        4 => "DVI-A",
        5 => "Composite",
        6 => "SVIDEO",
        7 => "LVDS",
        8 => "Component",
        9 => "DIN",
        10 => "DP",
        11 => "HDMI-A",
        12 => "HDMI-B",
        13 => "TV",
        14 => "eDP",
        15 => "Virtual",
        16 => "DSI",
        17 => "DPI",
        18 => "Writeback",
        19 => "SPI",
        20 => "USB",
        _ => return None,
    };
    Some(format!("{prefix}-{type_id}"))
}

fn mode_refresh_hz(mode: &DrmModeModeInfo) -> Option<u32> {
    if mode.htotal > 0 && mode.vtotal > 0 && mode.clock > 0 {
        let pixels = u64::from(mode.htotal) * u64::from(mode.vtotal) * u64::from(mode.vscan.max(1));
        let num = u64::from(mode.clock) * 1000;
        let hz = ((num + pixels / 2) / pixels) as u32;
        if (1..=1000).contains(&hz) {
            return Some(hz);
        }
    }
    (1..=1000).contains(&mode.vrefresh).then_some(mode.vrefresh)
}

fn connector_vrr_capable(fd: libc::c_int, connector_id: u32) -> Option<bool> {
    let mut header = DrmModeObjGetProperties {
        obj_id: connector_id,
        obj_type: DRM_MODE_OBJECT_CONNECTOR,
        ..Default::default()
    };
    // SAFETY: `fd` is an open DRM card node and `header` matches `struct drm_mode_obj_get_properties`.
    if unsafe { libc::ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES as _, &raw mut header) } < 0 {
        return None;
    }
    let count = header.count_props as usize;
    if count == 0 || count > 256 {
        return None;
    }
    let mut ids = vec![0u32; count];
    let mut values = vec![0u64; count];
    header.props_ptr = ids.as_mut_ptr() as u64;
    header.prop_values_ptr = values.as_mut_ptr() as u64;
    // SAFETY: `ids` and `values` each hold `header.count_props` elements for the ioctl duration.
    if unsafe { libc::ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES as _, &raw mut header) } < 0 {
        return None;
    }
    let filled = (header.count_props as usize).min(count);
    for i in 0..filled {
        let mut prop = DrmModeGetProperty { prop_id: ids[i], ..Default::default() };
        // SAFETY: `prop` matches `struct drm_mode_get_property`; counts are 0 so kernel writes only metadata.
        if unsafe { libc::ioctl(fd, DRM_IOCTL_MODE_GETPROPERTY as _, &raw mut prop) } < 0 {
            continue;
        }
        let end = prop.name.iter().position(|&b| b == 0).unwrap_or(prop.name.len());
        if &prop.name[..end] == b"vrr_capable" {
            return Some(values[i] != 0);
        }
    }
    None
}

fn encoder_refresh_hz(fd: libc::c_int, encoder_id: u32) -> Option<u32> {
    if encoder_id == 0 {
        return None;
    }
    let mut enc = DrmModeGetEncoder { encoder_id, ..Default::default() };
    // SAFETY: `fd` is an open DRM card node and `enc` matches `struct drm_mode_get_encoder`.
    if unsafe { libc::ioctl(fd, DRM_IOCTL_MODE_GETENCODER as _, &raw mut enc) } < 0 || enc.crtc_id == 0 {
        return None;
    }
    let mut crtc = DrmModeCrtc { crtc_id: enc.crtc_id, ..Default::default() };
    // SAFETY: `fd` is an open DRM card node and `crtc` matches `struct drm_mode_crtc`.
    if unsafe { libc::ioctl(fd, DRM_IOCTL_MODE_GETCRTC as _, &raw mut crtc) } < 0 || crtc.mode_valid == 0 {
        return None;
    }
    mode_refresh_hz(&crtc.mode)
}

fn card_connectors(file: &File, out: &mut Vec<ConnectorInfo>) {
    let fd = file.as_raw_fd();
    let mut res = DrmModeCardRes::default();
    // SAFETY: `fd` is an open DRM card node and `res` matches `struct drm_mode_card_res`.
    if unsafe { libc::ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES as _, &raw mut res) } < 0 {
        return;
    }
    let n_conn = res.count_connectors as usize;
    if n_conn == 0 || n_conn > 64 {
        return;
    }
    let mut fbs = vec![0u32; (res.count_fbs as usize).min(256)];
    let mut crtcs = vec![0u32; (res.count_crtcs as usize).min(64)];
    let mut conns = vec![0u32; n_conn];
    let mut encs = vec![0u32; (res.count_encoders as usize).min(64)];
    res.fb_id_ptr = fbs.as_mut_ptr() as u64;
    res.crtc_id_ptr = crtcs.as_mut_ptr() as u64;
    res.connector_id_ptr = conns.as_mut_ptr() as u64;
    res.encoder_id_ptr = encs.as_mut_ptr() as u64;
    res.count_fbs = fbs.len() as u32;
    res.count_crtcs = crtcs.len() as u32;
    res.count_connectors = conns.len() as u32;
    res.count_encoders = encs.len() as u32;
    // SAFETY: all four buffers live for the duration of the ioctl and match the counts passed in `res`.
    if unsafe { libc::ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES as _, &raw mut res) } < 0 {
        return;
    }
    let filled = (res.count_connectors as usize).min(conns.len());
    for &connector_id in &conns[..filled] {
        // Passing a 1-slot mode buffer mirrors drmModeGetConnectorCurrent() so the kernel
        // returns cached state without triggering a slow DDC/EDID reprobe.
        let mut mode_scratch = [DrmModeModeInfo::default(); 1];
        let mut conn = DrmModeGetConnector {
            connector_id,
            modes_ptr: mode_scratch.as_mut_ptr() as u64,
            count_modes: 1,
            ..Default::default()
        };
        // SAFETY: `mode_scratch` holds 1 `DrmModeModeInfo` matching `count_modes = 1`.
        if unsafe { libc::ioctl(fd, DRM_IOCTL_MODE_GETCONNECTOR as _, &raw mut conn) } < 0 {
            continue;
        }
        if conn.connection != DRM_MODE_CONNECTED {
            continue;
        }
        let Some(name) = connector_name(conn.connector_type, conn.connector_type_id) else {
            continue;
        };
        let vrr_capable = connector_vrr_capable(fd, connector_id);
        let refresh_hz = encoder_refresh_hz(fd, conn.encoder_id);
        out.push(ConnectorInfo { name, vrr_capable, refresh_hz });
    }
}

/// Extracts the ASCII monitor product name from raw EDID descriptor blocks (tag `0xFC`, else `0xFE`).
pub fn parse_edid_monitor_name(edid: &[u8]) -> Option<String> {
    if edid.len() < 128 || edid[..8] != [0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00] {
        return None;
    }
    for wanted in [0xfc, 0xfe] {
        for offset in [54usize, 72, 90, 108] {
            let block = &edid[offset..offset + 18];
            if block[..4] == [0x00, 0x00, 0x00, wanted] {
                let raw = &block[5..18];
                let end = raw.iter().position(|&b| b == b'\n' || b == 0).unwrap_or(raw.len());
                let Ok(raw_text) = std::str::from_utf8(&raw[..end]) else {
                    continue;
                };
                let text = raw_text.trim();
                if !text.is_empty() && text.bytes().all(|b| b.is_ascii_graphic() || b == b' ') {
                    return Some(text.to_owned());
                }
            }
        }
    }
    None
}

/// Maps connected DRM connector port names (such as `DP-1`, `HDMI-A-1`) to their EDID display
/// names from `/sys/class/drm`, returning an empty map when sysfs entries are unavailable.
/// Ambiguous port names shared across multiple connected GPUs are omitted so callers fall back
/// to the port name rather than picking the wrong monitor's name.
pub fn connector_display_names() -> std::collections::HashMap<String, String> {
    let mut map: std::collections::HashMap<String, Option<String>> = std::collections::HashMap::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return std::collections::HashMap::new();
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((_, port)) = dir_name.split_once('-') else {
            continue;
        };
        if !dir_name.starts_with("card") || port.starts_with("Writeback") {
            continue;
        }
        let Ok(status) = std::fs::read_to_string(path.join("status")) else {
            continue;
        };
        if status.trim() != "connected" {
            continue;
        }
        let Ok(edid) = std::fs::read(path.join("edid")) else {
            continue;
        };
        if let Some(name) = parse_edid_monitor_name(&edid) {
            match map.get_mut(port) {
                None => {
                    map.insert(port.to_owned(), Some(name));
                }
                Some(existing) if existing.as_deref() != Some(name.as_str()) => {
                    *existing = None;
                }
                Some(_) => {}
            }
        }
    }
    map.into_iter().filter_map(|(k, v)| v.map(|name| (k, name))).collect()
}

/// Lists connected DRM display connectors across `/dev/dri/card*` with their `vrr_capable`
/// property and active CRTC refresh rate. Returns an empty vector when DRM nodes are unavailable.
pub fn connected_connectors() -> Vec<ConnectorInfo> {
    let mut cards: Vec<PathBuf> = std::fs::read_dir("/dev/dri")
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.strip_prefix("card")
                        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
                })
        })
        .collect();
    cards.sort();
    let mut out = Vec::new();
    for card in cards {
        if let Ok(file) = File::open(&card) {
            card_connectors(&file, &mut out);
        }
    }
    out
}
