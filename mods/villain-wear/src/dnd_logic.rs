//! Do not disturb while the Villain Wear menu is open or a card-capture photo session runs (owner 12-11: "Why am I
//! getting a phone call while in this menu, we should have some kind of stop in place for that"; also texts and
//! notifications). Pure decisions only; the title side is `dnd.rs`. Std only, host-tested by `dll/probe-pure/`.
//!
//! Config (villain-wear-render.txt):
//! * `menu_do_not_disturb = on|off` (default on): the master switch, sets both below.
//! * `menu_block_calls = on|off` (default: the master): an incoming call is declined while the menu is open.
//! * `menu_block_notifications = on|off` (default: the master): the title's HUD (notifications, help text, texts'
//!   pop-ups, minimap) is switched off while the menu is open and back on at close, only when it was on and only by
//!   us (`Act::HudOff` / `Act::HudOn`); the message queue is watched and counted. Nothing is deferred (no native that
//!   defers was found: see `dnd.rs`); texts stay in the phone.
//!
//! The call rule (`Dnd::tick`): when do-not-disturb starts, the player's phone as it is then is the baseline. A phone
//! that was already busy then (the owner opened the menu during a call) is never touched. A phone that becomes busy
//! later (its state leaves the baseline, or the phone task starts) is a call arriving: it is put away
//! (`Act::Decline`), again at most every `RETRY_MS`, at most `MAX_DECLINES` times per call; then it is left alone
//! (`phone_decline_gave_up`). Back at the baseline = declined. Nothing is done once do-not-disturb ends.

/// What the player's phone reads "idle" as when nothing better is known (GET_MOBILE_PHONE_STATE: -1 = no phone task
/// and no phone component state; vi-natives _GetMobilePhoneStateForPed.md).
pub const NO_STATE: i32 = -1;
/// A call that is still there this long after a decline is declined again.
pub const RETRY_MS: u64 = 1_000;
/// Declines per call before it is left alone (a call the title insists on: a mission's).
pub const MAX_DECLINES: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub calls: bool,
    pub notices: bool,
    /// `phone_diag = on|off` (default on, read-only): every candidate phone / conversation value once a second while
    /// do-not-disturb is on (`phone_diag` lines), to find what flips on an incoming call (r18c 12-11: the phone state
    /// and phone-active reads stayed -1 / no through a live call).
    pub diag: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config { calls: true, notices: true, diag: true }
    }
}

fn flag(text: &str, key: &str, default: bool, w: &mut Vec<String>) -> bool {
    match crate::probe_logic::config_value(text, key).map(|v| v.to_ascii_lowercase()) {
        None => default,
        Some(v) if v == "on" => true,
        Some(v) if v == "off" => false,
        Some(v) => {
            w.push(format!("{key} = {v:?}: on or off; {} used", if default { "on" } else { "off" }));
            default
        }
    }
}

impl Config {
    /// Reads the three keys. Returns warnings.
    pub fn parse(text: &str) -> (Config, Vec<String>) {
        let mut w = Vec::new();
        let master = flag(text, "menu_do_not_disturb", true, &mut w);
        let calls = flag(text, "menu_block_calls", master, &mut w);
        let notices = flag(text, "menu_block_notifications", master, &mut w);
        let diag = flag(text, "phone_diag", true, &mut w);
        (Config { calls, notices, diag }, w)
    }

    pub fn any(&self) -> bool {
        self.calls || self.notices || self.diag
    }
}

// ------------------------------------------------------------------ ringing / call reject (r18d live, 12-11 06:30)
//
// The live diagnostic showed: phone state, phone-active, phone task, mode and the HUD byte stay flat through a call.
// Two values move: the seven depth-of-field focus copies phone_focus watches drop to 0.70 when the phone is raised and
// rings (1.90 before, in the menu), and _IS_ANY_SCRIPTED_CONVERSATION_ONGOING turns 1 when the call's conversation
// starts. So: ringing = the focus median in `RING_FOCUS` while it was outside it when do-not-disturb began; call = a
// conversation ongoing that was not at the start. Each stage gets its reject tries, one a second, in order, logged.

/// The focus distance (m) with the phone up and ringing (phone_focus notes: about 0.7; r18d: 0.70).
pub const RING_FOCUS: std::ops::Range<f32> = 0.6..0.8;
/// One reject try a second.
pub const TRY_MS: u64 = 1_000;

/// One way of rejecting (title side in dnd.rs). UNVERIFIED which works: each is tried and its effect logged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Try {
    /// PAD::SET_CONTROL_VALUE_NEXT_FRAME(0, INPUT_CELLPHONE_CANCEL by hash 0x43D3B373, 1.0).
    CancelByHash,
    /// The same with the control's index 375 (vi-natives enums b930) instead of its hash.
    CancelByIndex,
    /// AUDIO::STOP_SCRIPTED_CONVERSATION(id, false, false): the conversation id is not known, small ids are tried.
    StopConv(i32),
    /// STOP_SCRIPTED_CONVERSATION with every id read from the title's conversation list that was not there when
    /// do-not-disturb began (`new_conversations`; the list layout is verified from the title's own lookup, see dnd.rs).
    StopListed,
    /// The title reads the cancel inputs as held for `PAD_CANCEL_MS` (input/hooks.rs: pad B, SDL east, Backspace).
    PadCancel,
}

/// How long one PadCancel holds the cancel inputs (a few frames).
pub const PAD_CANCEL_MS: u64 = 150;

/// One entry of the title's conversation list: (id at +0x188, state at +0x19c, owner script thread at +0x1c4).
pub type ConvEntry = (u32, u32, u32);

/// Ended states (the title's lookup skips them: `state & !1 == 8`).
pub fn conv_ended(state: u32) -> bool {
    state & !1 == 8
}

/// The conversations to stop: live ones whose id was not in the list when do-not-disturb began.
pub fn new_conversations(at_start: &[u32], now: &[ConvEntry]) -> Vec<u32> {
    let mut v: Vec<u32> = now.iter().filter(|(id, st, _)| !conv_ended(*st) && !at_start.contains(id)).map(|e| e.0).collect();
    v.dedup();
    v
}

/// r18e run 34: small conversation ids (-1..2) returned -1 and the scripted cancel press changed nothing; the listed
/// ids and the pad / key cancel come first now.
pub const TRIES_RING: &[Try] = &[Try::PadCancel, Try::StopListed, Try::PadCancel, Try::CancelByHash, Try::PadCancel];
pub const TRIES_CALL: &[Try] = &[Try::StopListed, Try::PadCancel, Try::StopListed, Try::PadCancel, Try::StopListed, Try::PadCancel];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Ring,
    Call,
}

/// The middle of the focus copies (None when none was read).
pub fn focus_median(v: &[f32]) -> Option<f32> {
    let mut v: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(v[v.len() / 2])
}

/// Ringing and call detection plus the reject tries; one per do-not-disturb episode (`begin` at its start).
#[derive(Debug, Default)]
pub struct Reject {
    /// At the start: the focus was in the ring band already (ring detection off), a conversation was on already.
    ring_off: bool,
    conv_at_start: bool,
    stage: Option<Stage>,
    n: usize,
    last: u64,
}

impl Reject {
    pub fn begin(focus: Option<f32>, conv: Option<bool>) -> Reject {
        Reject { ring_off: focus.is_none_or(|f| RING_FOCUS.contains(&f)), conv_at_start: conv == Some(true), ..Reject::default() }
    }

    /// One reading: the try to make now (if any), and log lines.
    pub fn step(&mut self, focus: Option<f32>, conv: Option<bool>, now: u64) -> (Option<Try>, Vec<(&'static str, String)>) {
        let mut log = Vec::new();
        if conv == Some(false) {
            self.conv_at_start = false; // a conversation that was on at the start ended: the next one counts
        }
        let ring = !self.ring_off && focus.is_some_and(|f| RING_FOCUS.contains(&f));
        let call = !self.conv_at_start && conv == Some(true);
        let stage = if call { Some(Stage::Call) } else if ring { Some(Stage::Ring) } else { None };
        if stage != self.stage {
            match (self.stage, stage) {
                (Some(old), None) => log.push(("phone_reject_ended", format!("{old:?} over after {} tries", self.n))),
                (_, Some(new)) => log.push(("phone_reject_stage", format!("{new:?} focus={} conv={}", focus.map_or("?".into(), |f| format!("{f:.2}")), conv.map_or("?", |c| if c { "1" } else { "0" })))),
                _ => {}
            }
            self.stage = stage;
            self.n = 0;
            self.last = 0;
        }
        let Some(st) = self.stage else { return (None, log) };
        let tries = if st == Stage::Call { TRIES_CALL } else { TRIES_RING };
        if self.n >= tries.len() || (self.n > 0 && now.saturating_sub(self.last) < TRY_MS) {
            return (None, log);
        }
        let t = tries[self.n];
        self.n += 1;
        self.last = now;
        if self.n == tries.len() {
            log.push(("phone_reject_last_try", format!("{st:?}: no more tries after this one")));
        }
        (Some(t), log)
    }
}

/// One `phone_diag` line: `name=value` pairs, `?` for a read that failed or was not offered.
pub fn diag_line(vals: &[(&str, Option<String>)]) -> String {
    vals.iter().map(|(k, v)| format!("{k}={}", v.as_deref().unwrap_or("?"))).collect::<Vec<_>>().join(" ")
}

/// Do-not-disturb is wanted now.
pub fn wanted(cfg: Config, menu_open: bool, photo_session: bool) -> bool {
    cfg.any() && (menu_open || photo_session)
}

/// One tick's reading of the title. None = that read failed or was not offered (it then changes nothing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Obs {
    /// _GET_MOBILE_PHONE_STATE_FOR_PED(player).
    pub phone_state: Option<i32>,
    /// _IS_PED_MOBILE_PHONE_ACTIVE(player).
    pub phone_active: Option<bool>,
    /// _IS_UI_MESSAGE_QUEUE_EMPTY(): the title's on-screen message queue (notifications, help, texts' pop-ups).
    pub queue_empty: Option<bool>,
    /// The title's HUD enable flag (the byte HUD::_SET_HUD_ENABLED writes).
    pub hud_enabled: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Act {
    /// Put the player's phone away (_SET_MOBILE_PHONE_STATE_FOR_PED(player, -1)).
    Decline,
    /// HUD::_SET_HUD_ENABLED(false) / (true).
    HudOff,
    HudOn,
    /// One log line: event name and detail.
    Log(&'static str, String),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Episode {
    /// The phone when do-not-disturb started: (state, active).
    base: (Option<i32>, Option<bool>),
    /// The phone was busy then: left alone for this whole episode.
    busy_at_start: bool,
    /// The call being declined: (declines so far, last decline ms); None = none now.
    call: Option<(u8, u64)>,
    gave_up: bool,
    calls: u32,
    declined: u32,
    notices: u32,
    queue_was_empty: Option<bool>,
    /// The HUD was switched off by us (it was on when do-not-disturb started): it goes back on at the end.
    hud_ours: bool,
    /// The title switched the HUD back on while ours was off (switched off again each time).
    hud_reasserted: u32,
}

/// The do-not-disturb machine: one per session; `tick` once per script tick.
#[derive(Debug, Default)]
pub struct Dnd {
    ep: Option<Episode>,
}

fn busy(state: Option<i32>, active: Option<bool>) -> bool {
    active == Some(true) || state.is_some_and(|s| s != NO_STATE)
}

fn show_state(s: Option<i32>) -> String {
    s.map_or("unread".into(), |v| v.to_string())
}

impl Dnd {
    pub const fn new() -> Dnd {
        Dnd { ep: None }
    }

    pub fn on(&self) -> bool {
        self.ep.is_some()
    }

    /// The HUD is off by us now (a fault path switches it back on before giving up).
    pub fn hud_ours(&self) -> bool {
        self.ep.as_ref().is_some_and(|e| e.hud_ours)
    }

    /// `active`: do-not-disturb is wanted (`wanted`). Returns what to do, in order.
    pub fn tick(&mut self, cfg: Config, active: bool, o: Obs, now: u64) -> Vec<Act> {
        let mut acts = Vec::new();
        if !active {
            if let Some(ep) = self.ep.take() {
                if ep.hud_ours {
                    acts.push(Act::HudOn);
                }
                acts.push(Act::Log(
                    "phone_dnd_off",
                    format!(
                        "calls={} declined={} notices_seen={} hud={}{}",
                        ep.calls,
                        ep.declined,
                        ep.notices,
                        if ep.hud_ours { "back_on" } else { "untouched" },
                        if ep.gave_up { " gave_up=yes" } else { "" }
                    ),
                ));
            }
            return acts;
        }
        if self.ep.is_none() {
            let busy_at_start = busy(o.phone_state, o.phone_active);
            let hud_ours = cfg.notices && o.hud_enabled == Some(true);
            if hud_ours {
                acts.push(Act::HudOff);
            }
            acts.push(Act::Log(
                "phone_dnd_on",
                format!(
                    "calls={} notifications={} hud={} phone_state={} phone_active={}{}",
                    if cfg.calls { "decline" } else { "off" },
                    if cfg.notices { "watch" } else { "off" },
                    match (hud_ours, o.hud_enabled) {
                        (true, _) => "off_by_us",
                        (false, Some(false)) => "already_off",
                        (false, Some(true)) => "left_on",
                        (false, None) => "unread",
                    },
                    show_state(o.phone_state),
                    o.phone_active.map_or("unread", |a| if a { "yes" } else { "no" }),
                    if busy_at_start { " (phone in use: left alone until the menu closes)" } else { "" }
                ),
            ));
            self.ep = Some(Episode { base: (o.phone_state, o.phone_active), busy_at_start, queue_was_empty: o.queue_empty, hud_ours, ..Episode::default() });
            return acts;
        }
        let ep = self.ep.as_mut().unwrap();
        // calls
        if cfg.calls && !ep.busy_at_start {
            let moved = (o.phone_state.is_some() && o.phone_state != ep.base.0 && o.phone_state != Some(NO_STATE))
                || (o.phone_active == Some(true) && ep.base.1 != Some(true));
            match (moved, ep.call) {
                (true, None) => {
                    ep.calls += 1;
                    ep.call = Some((1, now));
                    acts.push(Act::Log("phone_call_seen", format!("state={} was={} -> declining", show_state(o.phone_state), show_state(ep.base.0))));
                    acts.push(Act::Decline);
                }
                (true, Some((n, at))) if now.saturating_sub(at) >= RETRY_MS => {
                    if n >= MAX_DECLINES {
                        if !ep.gave_up {
                            ep.gave_up = true;
                            acts.push(Act::Log("phone_decline_gave_up", format!("state={} after {n} declines: left alone", show_state(o.phone_state))));
                        }
                    } else {
                        ep.call = Some((n + 1, now));
                        acts.push(Act::Log("phone_decline_again", format!("state={} n={}", show_state(o.phone_state), n + 1)));
                        acts.push(Act::Decline);
                    }
                }
                (true, Some(_)) => {}
                (false, Some((n, _))) => {
                    ep.call = None;
                    ep.gave_up = false;
                    ep.declined += 1;
                    acts.push(Act::Log("phone_declined", format!("phone back to {} after {n} decline(s)", show_state(o.phone_state))));
                }
                (false, None) => {}
            }
        }
        // the HUD: a game script that switches it back on while the menu is open is overruled
        if ep.hud_ours && o.hud_enabled == Some(true) {
            ep.hud_reasserted += 1;
            acts.push(Act::HudOff);
            if ep.hud_reasserted == 1 || ep.hud_reasserted % 20 == 0 {
                acts.push(Act::Log("phone_hud_reasserted", format!("n={} (the title switched the HUD on; off again)", ep.hud_reasserted)));
            }
        }
        // notifications: counted when the title's message queue fills while the menu is open
        if cfg.notices {
            if let Some(empty) = o.queue_empty {
                if ep.queue_was_empty == Some(true) && !empty {
                    ep.notices += 1;
                    acts.push(Act::Log("phone_notice_seen", format!("n={} (UI message queue filled while the menu is open)", ep.notices)));
                }
                ep.queue_was_empty = Some(empty);
            }
        }
        acts
    }
}
