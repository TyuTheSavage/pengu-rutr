use super::{
    ActionTable, CELLPHONE_ZOOM, CURSOR_ACCEPT_ACTION, HOTWIRE_ACTION, MAP_ACCEPT_ACTION,
    MAP_MOVE_ACTION, MENU_ACTIONS, MOVE_LR, MOVE_UD, PLAY_ACTION, VEH_ACCEL_ACTION, action_active,
    active_actions, joaat, read32, screen_prompts, trigger_minigame_now,
};
use std::sync::atomic::{AtomicU32, Ordering};

/// The pad sources whose active actions are logged, by group: the right stick (X, Y), the left
/// stick (X, Y), the triggers (left, right).
const SOURCE_GROUPS: [(&str, [u32; 2]); 3] = [
    ("right stick", [0x3012, 0x3013]),
    ("left stick", [0x3010, 0x3011]),
    ("triggers", [0x3009, 0x300c]),
];
/// The camera's look: on the right stick in play.
const LOOK: [u32; 2] = [joaat("INPUT_LOOK_LR"), joaat("INPUT_LOOK_UD")];

/// The ids of the active actions on `codes`, sorted.
pub(super) fn source_active(codes: [u32; 2]) -> Vec<u32> {
    let mut ids: Vec<u32> = codes.into_iter().flat_map(active_actions).collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

// The opening look prompt in the lighthouse minigame checks the stick itself.
// As soon as movement is enabled the mouse can turn the camera directly again.
pub(super) fn look_only(left: &[u32], right: &[u32]) -> bool {
    left.is_empty() && right.len() == LOOK.len() && LOOK.iter().all(|id| right.contains(id))
}

// The right menu axes and look also coexist while taking a seat and on the way to
// the map. The shop directions on the other stick arrive with the rotate prompt.
fn preview_sticks(left: &[u32], right: &[u32]) -> bool {
    [joaat("INPUT_SHOP_MENU_STICK_LEFT"), joaat("INPUT_SHOP_MENU_STICK_RIGHT")]
        .iter().all(|id| left.contains(id))
        && right.len() == 4
        && [joaat("INPUT_GAME_MENU_RIGHT_AXIS_X"), joaat("INPUT_GAME_MENU_RIGHT_AXIS_Y"), LOOK[0], LOOK[1]]
            .iter().all(|id| right.contains(id))
}

pub(super) fn shop_preview() -> bool {
    let right = source_active([0x3012, 0x3013]);
    right.len() == 4 && preview_sticks(&source_active([0x3010, 0x3011]), &right)
}

/// The rule on trial (#2675): the mouse drives the right stick when the camera's look is off it
/// and another of its actions is on. `active` is the right stick's active actions, sorted.
pub(super) fn mouse_on_right_stick(active: &[u32]) -> bool {
    !active.iter().any(|id| LOOK.contains(id)) && !active.is_empty()
}

static CAPTURE: AtomicU32 = AtomicU32::new(0);

macro_rules! capture_flags {
    ($($field:ident: $bit:literal),+) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct Capture { $(pub $field: bool),+ }

        impl Capture {
            fn bits(self) -> u32 { 0 $(| (u32::from(self.$field) << $bit))+ }
            fn read(word: u32) -> Self { Self { $($field: word & (1 << $bit) != 0),+ } }
        }
    };
}

capture_flags!(menu: 0, map: 1, free_move: 2, wheel: 3, tabs: 4, phone: 5, hotwire: 6,
    rotate: 7, gym: 8, vehicle: 9, walking: 10, cue: 11, valid: 12, preview: 13, lure: 14,
    trigger_minigame: 15, script_stick: 16, cue_placement: 17, drill: 18);

/// Whether no menu action other than [`CURSOR_ACCEPT_ACTION`] is active (Pause, Map, etc.).
pub(super) fn no_real_menu(on: impl Fn(u32) -> bool) -> bool {
    !MENU_ACTIONS.into_iter().any(|id| id != CURSOR_ACCEPT_ACTION && on(id))
}

pub fn capture() -> Capture {
    Capture::read(CAPTURE.load(Ordering::Acquire))
}

pub(super) fn set_wheel(wheel: bool) {
    let _ = CAPTURE.try_update(Ordering::Release, Ordering::Relaxed, |word| {
        Some(
            Capture {
                wheel,
                tabs: false,
                ..Capture::read(word)
            }
            .bits(),
        )
    });
}

impl Capture {
    pub(super) fn publish(self, prior: Self) -> bool {
        CAPTURE
            .compare_exchange(
                prior.bits(),
                self.bits(),
                Ordering::Release,
                Ordering::Relaxed,
            )
            .is_ok()
    }

    pub fn minigame(self) -> bool {
        self.hotwire || self.rotate
    }
    pub(super) fn scripted(self) -> bool {
        self.valid && !self.menu && !self.wheel && !self.vehicle && !self.walking
    }

    pub(super) fn resolve(mut self, on: impl Fn(u32) -> bool, held: bool, radial: bool) -> Self {
        self.walking = on(PLAY_ACTION);
        self.menu = !held
            && !self.walking
            && MENU_ACTIONS.into_iter().any(&on)
            && !(self.script_stick && no_real_menu(&on) && !on(VEH_ACCEL_ACTION));
        self.wheel = held || (!self.menu && radial);
        self.free_move = self.menu && (on(MOVE_LR) || on(MOVE_UD));
        self.map = self.menu && !self.free_move && (on(MAP_MOVE_ACTION) || on(MAP_ACCEPT_ACTION));
        self.vehicle = !self.menu && on(VEH_ACCEL_ACTION);
        self.hotwire = !self.menu && on(HOTWIRE_ACTION);
        self.phone = on(CELLPHONE_ZOOM);
        self.rotate &= !self.menu && !self.wheel;
        self.gym &= !self.menu && !self.wheel && !self.walking;
        self.valid = true;
        self
    }

    pub(super) fn for_key(self, base: usize) -> Self {
        let table = ActionTable::read(base);
        if table.find(PLAY_ACTION) == 0 {
            return self;
        }
        let on = |id| action_active(table.find(id));
        let mut resolved = self.resolve(on, self.wheel, false);
        resolved.trigger_minigame = resolved.menu && !on(VEH_ACCEL_ACTION) && no_real_menu(on) && trigger_minigame_now();
        resolved
    }
}

#[derive(Default)]
pub(super) struct Watch {
    route: Capture,
    active: Vec<u32>,
    labels: Option<Vec<u32>>,
    sources: [Vec<u32>; SOURCE_GROUPS.len()],
    source_lines: u32,
}

const ACTIONS_LISTED: usize = 32;
const SOURCE_LINES: u32 = 5000;

fn hex(ids: &[u32]) -> String {
    let mut out: Vec<String> = ids
        .iter()
        .take(ACTIONS_LISTED)
        .map(|id| format!("{id:08x}"))
        .collect();
    if ids.len() > ACTIONS_LISTED {
        out.push(format!("+{}", ids.len() - ACTIONS_LISTED));
    }
    out.join(" ")
}

/// The items of `a` not in `b`, both sorted.
fn missing(a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter()
        .copied()
        .filter(|x| b.binary_search(x).is_err())
        .collect()
}

fn prompts_text(prompts: Option<&Vec<(u32, u32, bool)>>) -> String {
    prompts.map_or_else(
        || "unread".into(),
        |p| {
            p.iter()
                .map(|&(cap, action, usable)| {
                    format!("{action:08x}/{cap}{}", if usable { "" } else { "/grey" })
                })
                .collect::<Vec<_>>()
                .join(" ")
        },
    )
}

impl Watch {
    pub(super) fn poll(
        &mut self,
        table: ActionTable,
        route: Capture,
        labels: Option<Vec<u32>>,
        right: Vec<u32>,
    ) {
        if self.route != route || self.labels != labels {
            let mut active = table
                .objects()
                .filter(|&a| action_active(a))
                .map(|a| read32(a + 0x128))
                .collect::<Vec<_>>();
            active.sort_unstable();
            active.dedup();
            tracing::info!(
                target: "keyboard_events::screen", ?route,
                labels = labels.as_deref().map_or_else(|| "unread".into(), hex),
                prompts = prompts_text(screen_prompts().as_ref()),
                on = hex(&missing(&active, &self.active)),
                off = hex(&missing(&self.active, &active)),
                "screen changed"
            );
            self.route = route;
            self.active = active;
            self.labels = labels;
        }
        let mut right = Some(right);
        for (i, &(group, codes)) in SOURCE_GROUPS.iter().enumerate() {
            let active = right.take().unwrap_or_else(|| source_active(codes));
            if active == self.sources[i] {
                continue;
            }
            if self.source_lines < SOURCE_LINES {
                self.source_lines += 1;
                // The groups go in order, so the right stick's (the first) is this poll's already.
                let right = if i == 0 { &active } else { &self.sources[0] };
                tracing::info!(
                    target: "keyboard_events::screen",
                    group,
                    active = hex(&active),
                    look = active.iter().any(|id| LOOK.contains(id)),
                    mouse_on_right_stick = mouse_on_right_stick(right),
                    ?route,
                    "screen: a source's active actions changed"
                );
            }
            self.sources[i] = active;
        }
    }
}
