//! Discord rich presence: the title (named by Discord for the application id), what the player does and where, and the session's time.
//! Nothing to set up: it talks to the Discord app over its local socket as Discord's own entry for the title, so the
//! status reads as the title. With Discord closed it waits and tries again.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::script_hook::{Cells, Native, Natives};

/// Discord's detectable application for the title (from discord.com/api/v9/applications/detectable).
const CLIENT_ID: &str = "1445160676522856458";
/// The images Discord shows, from the default branch on a public Radicle seed: Discord loads images by link only.
const ASSETS: &str = "https://seed.radicle.garden/raw/rad:z2K8fticzSEZb5PF9YDFk2GHY3V3b/head/assets/discord";
/// Discord takes about five activity updates in 20 s; one every 15 s stays well under.
const SEND_EVERY: Duration = Duration::from_secs(15);
/// Frames between reads of the player's state (about 3 s at 60 fps).
const READ_EVERY: u32 = 180;

const OP_HANDSHAKE: u32 = 0;
const OP_FRAME: u32 = 1;

/// Which icon to show on the Discord activity card.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Icon {
    /// PengVIn logo as the large image.
    #[default]
    Pengvin,
    /// Omit `assets` so Discord displays the title's own registered app icon as the main image with no small badge.
    Discord,
    /// User-supplied direct image URLs (`large` falls back to PengVIn if unset/invalid; `small` is optional).
    Custom {
        large: Option<String>,
        small: Option<String>,
    },
}

/// What the status shows besides the title and the logo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Show {
    pub mission: bool,
    pub location: bool,
    pub elapsed: bool,
    #[serde(default)]
    pub icon: Icon,
}

static DETAILS: Mutex<Option<Line>> = Mutex::new(None);

/// The status's two lines under the title.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Line {
    details: String,
    state: Option<&'static str>,
}
static SHOW: Mutex<Option<Show>> = Mutex::new(None);
static LAST_READ: AtomicU32 = AtomicU32::new(0);

pub(crate) fn requested() -> Option<Show> {
    crate::settings::settings().discord.clone()
}

pub(crate) fn start(show: Show) {
    *SHOW.lock().unwrap_or_else(|e| e.into_inner()) = Some(show.clone());
    let started = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let spawned = std::thread::Builder::new().name("pengvin discord".into()).spawn(move || {
        let mut discord: Option<UnixStream> = None;
        let mut sent: Option<Option<Line>> = None;
        loop {
            let details = DETAILS.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if discord.is_none() {
                discord = connect();
                sent = None;
            }
            if let Some(stream) = discord.as_mut()
                && sent.as_ref() != Some(&details)
            {
                match set_activity(
                    stream,
                    activity(details.as_ref(), show.elapsed.then_some(started), &show.icon),
                ) {
                    Ok(()) => {
                        tracing::info!(line = ?details, "discord: status sent");
                        sent = Some(details);
                    }
                    Err(why) => {
                        tracing::debug!(%why, "discord: lost the connection");
                        discord = None;
                    }
                }
            }
            std::thread::sleep(SEND_EVERY);
        }
    });
    match spawned {
        Ok(_) => tracing::info!("discord: status on"),
        Err(why) => tracing::warn!(%why, "discord: status off: no thread"),
    }
}

fn valid_url(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim)
        .filter(|url| url.starts_with("https://") || url.starts_with("http://"))
}

fn activity(line: Option<&Line>, started: Option<u64>, icon: &Icon) -> serde_json::Value {
    let mut activity = json!({ "type": 0 });
    let default_image = format!("{ASSETS}/logo.png");
    match icon {
        Icon::Pengvin => {
            activity["assets"] = json!({ "large_image": default_image, "large_text": "PengVIn" });
        }
        Icon::Discord => {}
        Icon::Custom { large, small } => {
            let large_image = valid_url(large.as_deref()).unwrap_or(&default_image);
            let mut assets = json!({ "large_image": large_image, "large_text": "PengVIn" });
            if let Some(small_image) = valid_url(small.as_deref()) {
                assets["small_image"] = json!(small_image);
            }
            activity["assets"] = assets;
        }
    }
    if let Some(line) = line {
        activity["details"] = json!(line.details);
        if let Some(state) = line.state {
            activity["state"] = json!(state);
        }
    }
    if let Some(started) = started {
        activity["timestamps"] = json!({ "start": started });
    }
    activity
}

/// The sockets the Discord app listens on: native, Flatpak and Snap installs.
fn sockets() -> Vec<PathBuf> {
    let roots: Vec<PathBuf> = ["XDG_RUNTIME_DIR", "TMPDIR"]
        .iter()
        .filter_map(std::env::var_os)
        .map(PathBuf::from)
        .chain([PathBuf::from("/tmp")])
        .collect();
    let mut found = Vec::new();
    for root in roots {
        for sub in ["", "app/com.discordapp.Discord", "app/dev.vencord.Vesktop", "snap.discord"] {
            for i in 0..10 {
                found.push(root.join(sub).join(format!("discord-ipc-{i}")));
            }
        }
    }
    found
}

fn connect() -> Option<UnixStream> {
    for path in sockets() {
        let Ok(mut stream) = UnixStream::connect(&path) else { continue };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        let hello = json!({ "v": 1, "client_id": CLIENT_ID });
        if send(&mut stream, OP_HANDSHAKE, &hello).is_ok() && receive(&mut stream).is_ok() {
            tracing::info!(socket = %path.display(), "discord: connected");
            return Some(stream);
        }
    }
    None
}

fn set_activity(stream: &mut UnixStream, activity: serde_json::Value) -> std::io::Result<()> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let message = json!({
        "cmd": "SET_ACTIVITY",
        "args": { "pid": std::process::id(), "activity": activity },
        "nonce": nonce.to_string(),
    });
    send(stream, OP_FRAME, &message)?;
    receive(stream).map(drop)
}

/// A frame: op and length as little-endian u32, then the JSON.
fn frame(op: u32, body: &serde_json::Value) -> Vec<u8> {
    let body = body.to_string();
    let mut bytes = Vec::with_capacity(8 + body.len());
    bytes.extend_from_slice(&op.to_le_bytes());
    bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
    bytes.extend_from_slice(body.as_bytes());
    bytes
}

fn send(stream: &mut UnixStream, op: u32, body: &serde_json::Value) -> std::io::Result<()> {
    stream.write_all(&frame(op, body))
}

fn receive(stream: &mut UnixStream) -> std::io::Result<(u32, Vec<u8>)> {
    let mut head = [0u8; 8];
    stream.read_exact(&mut head)?;
    let op = u32::from_le_bytes(head[..4].try_into().expect("4 bytes"));
    let len = u32::from_le_bytes(head[4..].try_into().expect("4 bytes")) as usize;
    if len > 1 << 20 {
        return Err(std::io::Error::other("discord sent an oversized frame"));
    }
    let mut body = vec![0; len];
    stream.read_exact(&mut body)?;
    // Op 2 is Discord closing the connection, e.g. for a client id it refuses.
    if op == 2 {
        return Err(std::io::Error::other(String::from_utf8_lossy(&body).into_owned()));
    }
    Ok((op, body))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Moving {
    OnFoot,
    Driving,
    Flying,
    Sailing,
}

/// The lines under the title: "In Story Mission" over a running mission's name, else how the player moves and where.
fn details(mission: Option<&'static str>, location: Option<(Moving, Option<&str>)>) -> Option<Line> {
    if let Some(mission) = mission {
        return Some(Line { details: "In Story Mission".to_owned(), state: Some(mission) });
    }
    let (moving, place) = location?;
    let verb = match moving {
        Moving::OnFoot => None,
        Moving::Driving => Some("Driving"),
        Moving::Flying => Some("Flying"),
        Moving::Sailing => Some("Sailing"),
    };
    let details = match (verb, place) {
        (Some(verb), Some(place)) => format!("{verb} in {place}"),
        (None, Some(place)) => format!("In {place}"),
        (Some(verb), None) => verb.to_owned(),
        (None, None) => "Exploring Leonida".to_owned(),
    };
    Some(Line { details, state: None })
}

pub(crate) fn due(frame: u32, ped_exists: bool) -> bool {
    ped_exists && frame.wrapping_sub(LAST_READ.load(Ordering::Relaxed)) >= READ_EVERY
        && SHOW.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// Reads the player's state every few seconds.
pub(crate) fn tick(frame: u32, n: &Natives<'_>) {
    let Some(show) = SHOW.lock().unwrap_or_else(|e| e.into_inner()).clone() else { return };
    LAST_READ.store(frame, Ordering::Relaxed);
    let mission = show.mission.then(|| mission(n.title_base())).flatten();
    let location = if mission.is_none() && show.location {
        let ped = call(n, Native::PlayerPedId, &[], 2);
        if ped[0] == 0 {
            return;
        }
        let vehicle = call(n, Native::GetVehiclePedIsUsing, &[ped[0], ped[1], 0], 2);
        let moving = if vehicle[0] == 0 {
            Moving::OnFoot
        } else {
            let model = call(n, Native::GetEntityModel, &[vehicle[0], vehicle[1]], 1)[0];
            moving_in(model)
        };
        let at = call(n, Native::GetEntityCoords, &[ped[0], ped[1], 0], 2)[0];
        let place = place(f32::from_bits(at as u32), f32::from_bits((at >> 32) as u32));
        Some((moving, place))
    } else {
        None
    };
    let line = details(mission, location);
    *DETAILS.lock().unwrap_or_else(|e| e.into_inner()) = line;
}

fn call(n: &Natives<'_>, native: Native, args: &[u64], returns: usize) -> [u64; 16] {
    let mut cells = Cells([0; 16]);
    cells.0[..args.len()].copy_from_slice(args);
    n.call(native, &mut cells, args.len(), returns).0
}

fn moving_in(model: u64) -> Moving {
    use pengvin_mod::vehicles::{VEHICLES, VehicleCategory};
    match VEHICLES.iter().find(|v| v.key == model).map(|v| v.category) {
        Some(VehicleCategory::Planes | VehicleCategory::Helicopters) => Moving::Flying,
        Some(VehicleCategory::Boats) => Moving::Sailing,
        _ => Moving::Driving,
    }
}

// The title's script threads: a pointer to an array of thread pointers and its u16 count, walked as
// SCRIPT_THREAD_ITERATOR_GET_NEXT_THREAD_ID does (+0x1cd35b0): a thread with id 0 is free, state 4 to 6 is paused or
// ending.
const THREAD_ITER_SITE: usize = 0x1cd_35b0;
// Expected prologue of `SCRIPT_THREAD_ITERATOR_GET_NEXT_THREAD_ID`, referencing `THREAD_COUNT`
// (+0x9df_7860), `THREADS` (+0x9df_7858), and `THREAD_ID` (+0x348).
const THREAD_ITER_BYTES: [u8; 39] = [
    0x8b, 0x0d, 0x6a, 0xff, 0xee, 0x05,
    0x0f, 0xb7, 0x15, 0xa3, 0x42, 0x12, 0x08,
    0x31, 0xc0, 0x39, 0xd1, 0x7d, 0x5a,
    0x48, 0x8b, 0x15, 0x8e, 0x42, 0x12, 0x08,
    0x89, 0xc9, 0x48, 0x8b, 0x0c, 0xca,
    0x83, 0xb9, 0x48, 0x03, 0x00, 0x00, 0x00,
];
const MAX_THREADS: usize = 1024;
const THREADS: usize = 0x9df_7858;
const THREAD_COUNT: usize = 0x9df_7860;
const THREAD_SCRIPT: usize = 0x2b8;
const THREAD_STATE: usize = 0x344;
const THREAD_ID: usize = 0x348;

fn read_bytes<const N: usize>(at: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    pengvin_loader::title_read::read(at, &mut bytes).then_some(bytes)
}

fn verify_thread_table(base: usize) -> bool {
    static VERIFIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VERIFIED.get_or_init(|| {
        let ok = base
            .checked_add(THREAD_ITER_SITE)
            .and_then(|at| read_bytes::<39>(at as u64))
            == Some(THREAD_ITER_BYTES);
        if !ok {
            tracing::warn!("discord: script thread table site mismatch; mission detection disabled");
        }
        ok
    })
}

fn missions() -> &'static [(u32, &'static str)] {
    static MISSIONS: std::sync::OnceLock<Vec<(u32, &'static str)>> = std::sync::OnceLock::new();
    MISSIONS.get_or_init(|| {
        rows(include_str!("presence/missions.tsv"))
            .filter_map(|row| match row[..] {
                [script, name] => Some((crate::route::downtown::joaat(script.as_bytes()), name)),
                _ => None,
            })
            .collect()
    })
}

/// The story mission running now, by its script.
pub(crate) fn mission(base: usize) -> Option<&'static str> {
    if !verify_thread_table(base) {
        return None;
    }
    let threads = base
        .checked_add(THREADS)
        .and_then(|at| read_bytes::<8>(at as u64))
        .map(u64::from_le_bytes)?;
    let count = base
        .checked_add(THREAD_COUNT)
        .and_then(|at| read_bytes::<2>(at as u64))
        .map(u16::from_le_bytes)? as usize;
    if threads == 0 || count == 0 || count > MAX_THREADS {
        return None;
    }
    (0..count).find_map(|i| {
        let slot = threads.checked_add((i as u64) * 8)?;
        let thread = read_bytes::<8>(slot).map(u64::from_le_bytes)?;
        if thread == 0 {
            return None;
        }
        let id = read_bytes::<4>(thread.checked_add(THREAD_ID as u64)?).map(u32::from_le_bytes)?;
        let state = read_bytes::<1>(thread.checked_add(THREAD_STATE as u64)?)?[0];
        if id == 0 || matches!(state, 4..=7) {
            return None;
        }
        let script = read_bytes::<4>(thread.checked_add(THREAD_SCRIPT as u64)?).map(u32::from_le_bytes)?;
        missions().iter().find(|&&(hash, _)| hash == script).map(|&(_, name)| name)
    })
}

fn rows(text: &'static str) -> impl Iterator<Item = Vec<&'static str>> {
    text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).map(|l| l.split('\t').collect())
}

/// Farther than this from every known landmark is open water or wilderness.
const FAR: f32 = 1500.0;

/// The district of the nearest landmark.
fn place(x: f32, y: f32) -> Option<&'static str> {
    static PLACES: std::sync::OnceLock<Vec<(f32, f32, &'static str)>> = std::sync::OnceLock::new();
    let places = PLACES.get_or_init(|| {
        rows(include_str!("presence/places.tsv"))
            .filter_map(|row| match row[..] {
                [px, py, name] => Some((px.parse().ok()?, py.parse().ok()?, name)),
                _ => None,
            })
            .collect()
    });
    let (d2, name) = places
        .iter()
        .map(|&(px, py, name)| ((px - x).powi(2) + (py - y).powi(2), name))
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    (d2 < FAR * FAR).then_some(name)
}
