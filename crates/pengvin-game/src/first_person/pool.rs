//! Pool has a camera along the cue. In first person the title keeps the
//! player's camera when the player bends down, leaving the cue floating in
//! an overhead view. Let the title use its normal view to line up the shot.
//!
//! Picking up a cue selects group 0x25dcbacc on the cameras' manager
//! (+0x940, read at +0x420d090). The script sets +0xa93 via +0x5dad9c0
//! while aiming, including the stroke. It sets it early, while the player
//! still walks into position. Switching then shows the player's back.
//!
//! At the actual cut, the script plays the switch fade for 500 ms. Observe
//! that call, pass it through and ask for the title's own toggle at its next
//! view update. Give first person back on release or after the stroke.

use std::sync::OnceLock;

use super::{DetourError, FIRST_PERSON, Mutex, NORMAL, Patched, Seen, camera_fade, failed, fnv};

const GROUP: usize = 0x940;
const AIMING: usize = 0xa93;
const POOL: u32 = 0x25dc_bacc;
const FADE: u32 = 0xb3bb_5c45;

/// Script call of the title's timed effect (hash, milliseconds).
const TIMED: usize = 0x3c2_ac70;
pub(super) const SITE: usize = 0x3c0_fc56;
const CALL: [u8; 5] = [0xe8, 0x15, 0xb0, 0x01, 0x00];
type Timed = unsafe extern "win64" fn(u32, u32);

pub(super) static TABLE: OnceLock<Table> = OnceLock::new();

pub(super) struct Table {
    manager_at: usize,
    original: Timed,
    aim: Mutex<Aim>,
}

#[derive(Default)]
enum Aim {
    #[default]
    Idle,
    /// The script asked for the cut. Its first view update picks the context.
    Cut,
    /// Only this view may retry the cut when its latch clears.
    Waiting(usize),
    /// Only this view may give first person back.
    Restore(usize),
}

fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    pengvin_loader::title_read::read(at as u64, &mut bytes).then_some(bytes)
}

impl Table {
    pub(super) fn new(manager_at: usize, original: Timed) -> Self {
        Self {
            manager_at,
            original,
            aim: Mutex::new(Aim::default()),
        }
    }

    fn aiming(&self) -> Option<bool> {
        let manager = usize::from_le_bytes(read(self.manager_at)?);
        if manager == 0 || u32::from_le_bytes(read(manager.checked_add(GROUP)?)?) != POOL {
            return None;
        }
        let [aim] = read(manager.checked_add(AIMING)?)?;
        Some(aim != 0)
    }

    /// # Safety
    /// The callback accepts the script's effect and duration.
    pub(super) unsafe fn timed(&self, effect: u32, duration: u32) {
        if effect == FADE && duration == 500 && self.aiming() == Some(true) {
            let mut aim = self.aim.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*aim, Aim::Idle) {
                *aim = Aim::Cut;
            }
        }
        // SAFETY: the title's own call and arguments, with the lock released.
        unsafe { (self.original)(effect, duration) };
    }

    pub(super) fn toggle(&self, context: usize, manual: bool, view: impl FnOnce() -> Seen) -> bool {
        let mut aim = self.aim.lock().unwrap_or_else(|e| e.into_inner());
        let pending = std::mem::take(&mut *aim);
        match pending {
            Aim::Idle => return false,
            Aim::Waiting(owner) | Aim::Restore(owner) if owner != context => return false,
            _ if manual => return false,
            _ => {}
        }
        let Some(aiming) = self.aiming() else {
            return false;
        };
        let seen = view();
        if seen.phone || seen.forced || seen.held || !matches!(seen.state, FIRST_PERSON | NORMAL) {
            return false;
        }
        match pending {
            Aim::Restore(_) if aiming || seen.latched => {
                *aim = pending;
                false
            }
            Aim::Restore(_) => seen.state == NORMAL && !seen.refused,
            _ if aiming && seen.state == FIRST_PERSON => {
                *aim = if seen.latched {
                    Aim::Waiting(context)
                } else {
                    Aim::Restore(context)
                };
                !seen.latched
            }
            _ => false,
        }
    }
}

unsafe extern "win64" fn timed(effect: u32, duration: u32) {
    if let Some(table) = TABLE.get() {
        // SAFETY: the title's call of its timed effect.
        unsafe { table.timed(effect, duration) };
    }
}

/// # Safety
/// As [`super::apply_asked`]. The camera fade hook checked the manager getter.
pub(super) unsafe fn apply(base: usize, size: usize) -> Result<Patched, DetourError> {
    let regions = [
        (0x420_d090, 22, 0xbfeb_6c69_4997_0fea), // reads the group
        (0x5da_d9c0, 24, 0x7714_c10d_6842_0744), // writes the aim flag
        (SITE - 8, 13, 0x5cd6_64bc_c22f_915a),   // arguments and call
        (TIMED, 36, 0xb736_02d9_9af5_6fdd),      // queues the effect
    ];
    for (at, len, hash) in regions {
        if at + len > size {
            return Ok(Patched::Failed("outside the image"));
        }
        // SAFETY: inside the mapped image (checked above).
        if fnv(unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) }) != hash {
            return Ok(Patched::Differs);
        }
    }
    // SAFETY: the checked target has the signature of the call below.
    let original = unsafe { std::mem::transmute::<usize, Timed>(base + TIMED) };
    TABLE.get_or_init(|| Table::new(base + camera_fade::MANAGER, original));
    // SAFETY: the direct call, its arguments and its target were checked above.
    if let Err(e) =
        unsafe { pengvin_loader::detour::call_site(base + SITE, &CALL, timed as *const () as usize) }
    {
        return failed(e);
    }
    Ok(Patched::Done)
}
