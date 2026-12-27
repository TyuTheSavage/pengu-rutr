use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;

const STRIDE: usize = 64;
const BYTES: usize = (1 << 17) * STRIDE;
const SEALS: i32 = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

pub(super) fn open() -> Option<File> {
    let flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
    let file = pengvin_linux::sys::memfd(c"pengvin-va", flags, BYTES).ok()?;
    (unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, SEALS) } == 0).then_some(file)
}

pub(super) fn share(file: &File) -> (u32, i32) {
    (std::process::id(), file.as_raw_fd())
}

pub(super) fn watch((pid, fd): (u32, i32)) {
    let Ok(file) = OpenOptions::new().read(true).write(true).open(format!("/proc/{pid}/fd/{fd}")) else { return };
    let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
    if seals >= 0 && seals & SEALS == SEALS && file.metadata().is_ok_and(|meta| meta.len() == BYTES as u64)
    {
        pengvin_gpu::vk::context::watch_addresses(file);
    }
}

struct Event<'a> {
    sequence: u64,
    at: f64,
    start: u64,
    size: u64,
    action: &'static str,
    site: &'a str,
}

impl<'a> Event<'a> {
    fn read(slot: &'a [u8], address: u64) -> Option<Self> {
        let word = |at: usize| u64::from_ne_bytes(slot[at..at + 8].try_into().unwrap());
        let sequence = word(0);
        let start = word(8);
        let size = word(16);
        if sequence == 0 || (slot[32] != b'D' && address.wrapping_sub(start) >= size) {
            return None;
        }
        let action = match slot[32] {
            b'D' => "device teardown",
            b'A' => "reserved",
            b'M' => "bind requested",
            b'U' => "unbind requested",
            b'F' => "release requested",
            b'Q' => "async unmap queued",
            b'X' => "async unmap refused",
            _ => return None,
        };
        let site = std::str::from_utf8(slot[33..].split(|b| *b == 0).next()?).ok()?;
        Some(Self { sequence, at: word(24) as f64 * 1e-9, start, size, action, site })
    }
}

pub(super) fn describe(file: &File, lines: &[(Option<f64>, String)]) -> Vec<String> {
    let mut output = Vec::new();
    let mut data = Vec::new();
    for (index, (at, line)) in lines.iter().enumerate() {
        let Some((device, rc)) = line.split_once(": gsp: rc ") else { continue };
        let field = |key: &str| rc.split_whitespace().find_map(|item| item.strip_prefix(key));
        if field("type:") != Some("31") {
            continue;
        }
        let Some(channel) = field("chid:").and_then(|s| s.parse::<u32>().ok()) else { continue };
        let Some(address) = field("fault_addr:").and_then(|s| u64::from_str_radix(s, 16).ok()) else { continue };
        if address == 0 {
            continue;
        }
        if data.is_empty() {
            data.resize(BYTES, 0);
            if file.read_exact_at(&mut data, 0).is_err() || data[..8] == [0; 8] {
                return output;
            }
        }
        let mut events: Vec<_> = data.chunks_exact(STRIDE).filter_map(|slot| Event::read(slot, address)).collect();
        events.sort_unstable_by_key(|event| event.sequence);
        let mut text = format!("NVK channel {channel}, type 31 at {address:#x}");
        let timeout = format!("job timeout, channel {channel} killed!");
        if let Some((when, _)) = lines[..index].iter().find(|(_, line)| line.starts_with(device) && line.contains(&timeout)) {
            text.push_str(", logged after the channel timed out");
            if let (Some(now), Some(then)) = (at, when) {
                let _ = write!(text, " ({:.3} ms later)", (now - then) * 1e3);
            }
        }
        if !events.iter().any(|event| event.size != 0) {
            text.push_str(", no matching retained VA events");
        }
        for event in &events[events.len().saturating_sub(10)..] {
            text.push('\n');
            if let Some(now) = at {
                let _ = write!(text, "{:+.3} ms from log: ", (event.at - now) * 1e3);
            }
            text.push_str(event.action);
            if event.size != 0 {
                let _ = write!(text, " {:#x}+{:#x}, offset {:#x}", event.start, event.size, address - event.start);
            }
            if !event.site.is_empty() && event.site.bytes().all(|b| b.is_ascii_alphanumeric() || b".-_:".contains(&b)) {
                let _ = write!(text, " by {}", event.site);
            }
        }
        output.push(text);
        if output.len() == 8 {
            break;
        }
    }
    output
}
