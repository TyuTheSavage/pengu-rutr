use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::pad::SteamClient;
use crate::thread::{self, Class};

pub mod grips;

const HIDIOCGRAWINFO: u64 = 0x8008_4803;
const HIDIOCSFEATURE_64: u64 = 0xc040_4806;
const MODE_INTERVAL: Duration = Duration::from_secs(3);
const RUMBLE_INTERVAL: Duration = Duration::from_millis(40);
const SILENCE: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
pub struct Report {
    pub buttons: u32,
    pub triggers: [i16; 2],
    pub sticks: [i16; 4],
}

impl Report {
    fn parse(data: &[u8]) -> Option<Self> {
        match (data.first()?, data.len()) {
            (0x42, 54) | (0x45 | 0x47, 46) => {}
            _ => return None,
        }
        let axis = |i| i16::from_le_bytes([data[i], data[i + 1]]);
        Some(Self {
            buttons: u32::from_le_bytes(data[2..6].try_into().unwrap()),
            triggers: [axis(6), axis(8)],
            sticks: [axis(10), axis(12), axis(14), axis(16)],
        })
    }
}

pub struct Controller {
    pub node: PathBuf,
    input: File,
    last: Option<Report>,
    opened: Instant,
    received: Option<Instant>,
    present: bool,
    motors: Arc<AtomicU32>,
    worker: Option<(SyncSender<()>, JoinHandle<()>)>,
}

impl SteamClient {
    fn open_verified(&self) -> io::Result<File> {
        let input = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(&self.node)?;
        let mut id = [0u16; 4];
        // SAFETY: HIDIOCGRAWINFO writes the 8 bytes `id` holds.
        if unsafe { libc::ioctl(input.as_raw_fd(), HIDIOCGRAWINFO, id.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        if id != [self.bus, 0, self.vendor, self.product] {
            return Err(io::ErrorKind::NotFound.into());
        }
        Ok(input)
    }
}

impl Controller {
    pub fn open(client: &SteamClient, present: bool) -> io::Result<Self> {
        let input = client.open_verified()?;
        let mut controller = Self {
            node: client.node.clone(),
            input,
            last: None,
            opened: Instant::now(),
            received: None,
            present,
            motors: Arc::new(AtomicU32::new(0)),
            worker: None,
        };
        if present {
            controller.start()?;
        }
        Ok(controller)
    }

    fn start(&mut self) -> io::Result<()> {
        let output = self.input.try_clone()?;
        let (changed, rx) = mpsc::sync_channel(1);
        let levels = Arc::clone(&self.motors);
        let worker = thread::spawn(Class::Io, "pengvin-steam", 0, move || {
            drive(output, rx, &levels);
        })?;
        tracing::info!(path = %self.node.display(), "Steam Controller connected");
        self.worker = Some((changed, worker));
        Ok(())
    }

    pub fn state(&mut self) -> io::Result<Option<Report>> {
        if self
            .worker
            .as_ref()
            .is_some_and(|(_, worker)| worker.is_finished())
        {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let mut buf = [0u8; 64];
        for _ in 0..64 {
            let len = match self.input.read(&mut buf) {
                Ok(0) => return Err(io::ErrorKind::NotConnected.into()),
                Ok(len) => len,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if matches!(&buf[..len], [0x79 | 0x46, 1]) {
                return Err(io::ErrorKind::NotConnected.into());
            }
            if let Some(report) = Report::parse(&buf[..len]) {
                self.last = Some(report);
                self.received = Some(Instant::now());
            }
        }
        let Some(received) = self.received else {
            if self.present && self.opened.elapsed() > SILENCE {
                return Err(io::ErrorKind::TimedOut.into());
            }
            return Ok(None);
        };
        if self.worker.is_none() {
            self.start()?;
        }
        let age = received.elapsed();
        if age > SILENCE {
            return Err(io::ErrorKind::TimedOut.into());
        }
        if age > Duration::from_millis(250) && self.last.take().is_some() {
            self.rumble(0, 0);
        }
        Ok(self.last)
    }

    pub fn has_input_node(&self) -> bool {
        self.present
    }

    pub fn reported(&self) -> bool {
        self.received.is_some()
    }

    pub fn rumble(&self, low: u16, high: u16) {
        let levels = u32::from(low) | (u32::from(high) << 16);
        if self.motors.swap(levels, Ordering::Relaxed) != levels
            && let Some((changed, _)) = &self.worker
        {
            let _ = changed.try_send(());
        }
    }
}

fn drive(mut output: File, changed: Receiver<()>, motors: &AtomicU32) {
    const SET_SETTINGS: u8 = 0x87;
    const LIZARD_MODE: u8 = 9;
    const HAPTIC_RUMBLE: u8 = 0x80;
    let mut gamepad = [0u8; 64];
    gamepad[..6].copy_from_slice(&[1, SET_SETTINGS, 3, LIZARD_MODE, 0, 0]);
    let mut refresh = Instant::now();
    let mut vibrating = false;
    let mut can_rumble = true;
    loop {
        let now = Instant::now();
        if now >= refresh {
            // SAFETY: HIDIOCSFEATURE_64 takes a 64-byte report, which `gamepad` is.
            if unsafe { libc::ioctl(output.as_raw_fd(), HIDIOCSFEATURE_64, gamepad.as_ptr()) } != 64
            {
                return;
            }
            refresh = now + MODE_INTERVAL;
        }
        let [ll, lh, hl, hh] = motors.load(Ordering::Relaxed).to_le_bytes();
        let active = ll | lh | hl | hh != 0;
        if can_rumble && (active || vibrating) {
            let packet = [HAPTIC_RUMBLE, 0, 0, 0, ll, lh, 0, hl, hh, 0];
            if let Err(e) = output.write(&packet) {
                can_rumble = matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                );
            }
        }
        vibrating = active && can_rumble;
        let mut wait = refresh.saturating_duration_since(Instant::now());
        if vibrating {
            wait = wait.min(RUMBLE_INTERVAL);
        }
        if let Err(RecvTimeoutError::Disconnected) = changed.recv_timeout(wait) {
            return;
        }
    }
}
