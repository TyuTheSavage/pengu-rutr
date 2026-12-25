//! Appearance swap, pure part (owner 12-11: "Become this character" = wear the character's whole look and stay Jason or
//! Lucia; first use: Lucia permanently wears Vicki's look 0; findings/DV-appearance-swap.md). No title access here: the
//! config line, the per-lead state file, which worn pieces make a person who they are, the watcher's decisions and its
//! bounds, and the restore check. `appearance.rs` is the live side.
//!
//! THIRD-PARTY (ideas, rules and category facts; no code copied): Kerosene 0.11.0 "Wear Their Look" (wearlook.cpp,
//! metaped.cpp category names; MIT, Copyright 2026 ACDevkit and the Kerosene contributors): the watcher twice a second,
//! "more than half of the look's head / body / hair pieces" as the test, 3 s between put-backs, a pause after more than
//! 5 put-backs in a minute, 4 s in control before acting, restore by item. Protagonist Swap (Sweet-Victory,
//! GPL-3.0-or-later): the idea only (a lead stays who they are and is dressed in another character's look). See
//! NOTICE.md.

/// The two leads' model keys and Vicki's (findings/AD, protag-swap and our models.rs agree).
pub const LUCIA_KEY: u64 = 0x6B13_B6B4_3F95_9856;
pub const JASON_KEY: u64 = 0xFBF1_DAE4_1545_B75D;
pub const VICKI_KEY: u64 = 0x6307_3D1E_E4A0_783A;

/// The owner's default (12-11): Lucia wears Vicki's look 0.
pub const DEFAULT_SPEC: &str = "lucia:vicki#0";
/// The state file beside the DLL (per lead: what they wore before the look, what the owner dressed over it, the
/// look's pieces as learned, and whether Restore Original took it off).
pub const STATE_FILE: &str = "villain-wear-appearance.txt";
pub const STATE_MAX_BYTES: u64 = 256 * 1024;

/// Watcher bounds (Kerosene wearlook.cpp values; 12-13 Kerosene 0.11.1, #116/#119/#123: one read a second, and more
/// than 4 put-backs in 5 minutes pause it, was twice a second and 5 a minute: its rebuild loops stalled the title).
/// The guard's limiter shares the window.
pub const EVERY_MS: u64 = 1_000;
pub const AGAIN_AFTER_MS: u64 = 3_000;
pub const AFTER_CONTROL_MS: u64 = 4_000;
pub const WINDOW_MS: u64 = 300_000;
pub const MOST_PER_WINDOW: u32 = 4;
/// The guard after Restore (a piece of the look back on the lead): Kerosene's 4 per minute, two bad samples in a row,
/// bounded to a 6 s post-restore watch window (PR #117) so it never polls indefinitely or clobbers later menu outfits.
pub const GUARD_MOST_PER_MINUTE: u32 = 4;
pub const GUARD_BAD_SAMPLES: u32 = 2;
pub const GUARD_WINDOW_MS: u64 = 6_000;
/// Putting a look on: ask for its files again this often; first try this long after the first ask; give up after.
pub const ASK_EVERY_MS: u64 = 1_000;
pub const FIRST_TRY_MS: u64 = 750;
pub const RETRY_EVERY_MS: u64 = 250;
pub const GIVE_UP_MS: u64 = 10_000;
/// After a look went on: sampled this often until it holds still for `SETTLE_STILL` samples, at most `SETTLE_MS`.
pub const SETTLE_EVERY_MS: u64 = 200;
pub const SETTLE_STILL: u32 = 3;
pub const SETTLE_MS: u64 = 4_000;
/// After a failed put-on (the look's model not in the title's list yet, its files late): tried again after 5 s, then
/// longer, at most every 60 s, so a look that cannot go on does not fill the log.
pub fn retry_after_ms(fails_in_a_row: u32) -> u64 {
    (5_000u64 << fails_in_a_row.saturating_sub(1).min(4)).min(60_000)
}

/// Most looks a model can have (the look table's index; protag-swap reads up to 128).
pub const MAX_LOOK: u32 = 127;
/// Most pieces kept per list in the state file.
pub const MAX_LIST: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lead {
    Lucia,
    Jason,
}

impl Lead {
    pub fn of_model(key: u64) -> Option<Lead> {
        match key {
            LUCIA_KEY => Some(Lead::Lucia),
            JASON_KEY => Some(Lead::Jason),
            _ => None,
        }
    }
    pub fn key(self) -> u64 {
        match self {
            Lead::Lucia => LUCIA_KEY,
            Lead::Jason => JASON_KEY,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Lead::Lucia => "Lucia",
            Lead::Jason => "Jason",
        }
    }
    pub fn tag(self) -> &'static str {
        match self {
            Lead::Lucia => "lucia",
            Lead::Jason => "jason",
        }
    }
    pub fn index(self) -> usize {
        match self {
            Lead::Lucia => 0,
            Lead::Jason => 1,
        }
    }
    pub const ALL: [Lead; 2] = [Lead::Lucia, Lead::Jason];
}

/// One lead's look: a model's own look `look` (0-based, the title's order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub model: u64,
    pub look: u32,
    /// The name as written (`vicki`, or the hex key), for the log and the menu.
    pub name: String,
}

impl Spec {
    pub fn text(&self) -> String {
        format!("{}#{}", self.name, self.look)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Config {
    /// Index by `Lead::index`.
    pub leads: [Option<Spec>; 2],
}

impl Config {
    pub fn get(&self, lead: Lead) -> Option<&Spec> {
        self.leads[lead.index()].as_ref()
    }
    pub fn any(&self) -> bool {
        self.leads.iter().any(Option::is_some)
    }
}

/// Model names the config takes besides a hex key. Only keys with evidence (findings/AD, protag-swap logs).
fn model_named(name: &str) -> Option<u64> {
    match name {
        "vicki" | "cs_vicki" => Some(VICKI_KEY),
        "lucia" => Some(LUCIA_KEY),
        "jason" => Some(JASON_KEY),
        _ => None,
    }
}

fn parse_key(s: &str) -> Option<u64> {
    let h = s.strip_prefix("0x").unwrap_or(s);
    (h.len() == 16).then(|| u64::from_str_radix(h, 16).ok()).flatten().filter(|k| *k != 0)
}

/// A config line's value without its comment: `#` starts a comment only at the start or after a space (so the look
/// number in `lucia:vicki#0` stays).
fn strip_comment(line: &str) -> &str {
    let b = line.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'#' && (i == 0 || b[i - 1].is_ascii_whitespace()) {
            return &line[..i];
        }
    }
    line
}

/// The raw value of the last `appearance = ...` line; None when there is none.
pub fn config_value(text: &str) -> Option<String> {
    let mut out = None;
    for line in text.lines() {
        let line = strip_comment(line).trim();
        let Some((k, v)) = line.split_once('=') else { continue };
        if k.trim().eq_ignore_ascii_case("appearance") {
            out = Some(v.trim().to_ascii_lowercase());
        }
    }
    out
}

/// `appearance = lucia:vicki#0[, jason:<model>#<n>]`, or `off`. No line: the owner's default (`DEFAULT_SPEC`).
/// Returns the config and one warning per entry that was not understood (that entry is left out).
pub fn parse_config(text: &str) -> (Config, Vec<String>) {
    let value = config_value(text).unwrap_or_else(|| DEFAULT_SPEC.to_string());
    parse_spec_list(&value)
}

pub fn parse_spec_list(value: &str) -> (Config, Vec<String>) {
    let mut cfg = Config::default();
    let mut warn = Vec::new();
    let v = value.trim();
    if v.is_empty() || v == "off" || v == "none" {
        return (cfg, warn);
    }
    for part in v.split([',', ';']).map(str::trim).filter(|p| !p.is_empty()) {
        let Some((lead, rest)) = part.split_once(':') else {
            warn.push(format!("`{part}`: expected lead:model#look (lucia:vicki#0)"));
            continue;
        };
        let lead = match lead.trim() {
            "lucia" => Lead::Lucia,
            "jason" => Lead::Jason,
            other => {
                warn.push(format!("`{part}`: `{other}` is not a lead (lucia or jason)"));
                continue;
            }
        };
        let rest = rest.trim();
        if rest == "off" {
            cfg.leads[lead.index()] = None;
            continue;
        }
        let (name, look) = match rest.split_once('#') {
            Some((n, l)) => (n.trim(), l.trim()),
            None => (rest, "0"),
        };
        let Some(model) = model_named(name).or_else(|| parse_key(name)) else {
            warn.push(format!("`{part}`: model `{name}` is not known (vicki, or a 16-digit hex model key)"));
            continue;
        };
        let Some(look) = look.parse::<u32>().ok().filter(|l| *l <= MAX_LOOK) else {
            warn.push(format!("`{part}`: look `{look}` is not a number from 0 to {MAX_LOOK}"));
            continue;
        };
        if model == lead.key() {
            warn.push(format!("`{part}`: {} already is {} (nothing to wear)", lead.name(), name));
            continue;
        }
        cfg.leads[lead.index()] = Some(Spec { model, look, name: name.to_string() });
    }
    (cfg, warn)
}

// ------------------------------------------------------------------------------------------------ who a person is

/// Worn-list categories (def +0x54) that are the person: body layers, head, eyes, teeth, lashes, nails, hair strands,
/// skin tone, brows and make-up colouring. joaat names from Kerosene metaped.cpp `kBody` (MIT).
#[rustfmt::skip]
pub const PERSON_CATS: [u32; 45] = [
    0x3459_6CE1, 0x4E34_7DC1, 0xB094_E700, 0x6EDE_472E, 0x05DC_C7A8, 0x121D_2B2B, // basetops/basebottoms (+alt, proxy)
    0x3817_131D, 0x4492_5BFD, 0xCFDF_F07D, 0x4B89_4C48, 0x71D8_70AD, 0xA684_DF51, // bodyuppers/bodylowers (+alt, proxy)
    0xAC82_AD6B, 0x20AA_FA4D, 0x5E03_C64B, // fullbody
    0x378A_D10C, 0xC43C_D230, 0x6132_6BC9, // heads
    0xEA24_B45E, 0x87BB_F6B1, 0x53A7_715F, // eyes
    0x96ED_AE5C, 0x5CA2_11D2, 0xC348_277E, // teeth
    0xDE72_533B, 0x9FA9_B61D, 0xDD78_6BF7, // eyelashes
    0xF87B_A513, 0xEE60_2204, 0x123A_A1AB, // eyecaps
    0xB7F3_ECA1, 0xC97C_0C01, 0x2F85_56CD, // fingernails
    0x38B8_4C7D, 0xCDEC_C238, 0x3C31_D8BF, // hairstrands
    0x2B7F_9BC8, 0x7C50_AD43, 0xBC5D_1108, 0x83A6_64E7, 0xBB5A_1E47, 0x83BC_550A, // skintone, brows, browscolor, lashes, lashescolor, haircolor
    0x9F7C_E58F, 0x8CBF_FD53, 0x424F_80A0, // makeup lipstick, eyeshadow, eyeliner
];
/// Hair and beards (Kerosene `kHair`, MIT): the person's unless the owner picks a hairstyle.
pub const HAIR_CATS: [u32; 6] = [0x864B_03AE, 0x7C36_89DC, 0xDCEE_8C18, 0x44D2_709F, 0xB84D_B493, 0x85DC_8364];

/// Owner 12-12 ("her hair and tattoos are gone, and so is her fishnets"): the pieces a story look gives the lead when
/// the lead keeps their own clothes: the face only (heads, eyes, teeth, eyelashes, eyecaps, skin tone, brows and their
/// colour, lashes and their colour, make-up). Body layers, nails, hair strands and hair colour stay the lead's own,
/// so tattoos, tights and hair stay on.
#[rustfmt::skip]
pub const FACE_CATS: [u32; 23] = [
    0x378A_D10C, 0xC43C_D230, 0x6132_6BC9, 0xEA24_B45E, 0x87BB_F6B1, 0x53A7_715F, 0x96ED_AE5C, 0x5CA2_11D2, 0xC348_277E,
    0xDE72_533B, 0x9FA9_B61D, 0xDD78_6BF7, 0xF87B_A513, 0xEE60_2204, 0x123A_A1AB,
    0x2B7F_9BC8, 0x7C50_AD43, 0xBC5D_1108, 0x83A6_64E7, 0xBB5A_1E47, 0x9F7C_E58F, 0x8CBF_FD53, 0x424F_80A0,
];

pub fn is_face(cat: u32) -> bool {
    FACE_CATS.contains(&cat)
}

pub fn is_person(cat: u32) -> bool {
    PERSON_CATS.contains(&cat)
}

/// Skin tone, brow and lash colour and make-up of `PERSON_CATS`: part of the person, not of what tells a look is on.
pub fn is_skin_detail(cat: u32) -> bool {
    matches!(cat, 0x2B7F_9BC8 | 0x7C50_AD43 | 0xBC5D_1108 | 0x83A6_64E7 | 0xBB5A_1E47 | 0x83BC_550A | 0x9F7C_E58F | 0x8CBF_FD53 | 0x424F_80A0)
}

pub fn is_hair(cat: u32) -> bool {
    HAIR_CATS.contains(&cat)
}

fn sorted(mut v: Vec<u32>) -> Vec<u32> {
    v.retain(|i| *i != 0);
    v.sort_unstable();
    v.dedup();
    v
}

/// What a look that just went on is known by (Kerosene `remember`): its identity pieces that were not on before (a
/// piece the two share does not keep a replaced head "on"); and every piece it brought (identity and clothes), which
/// Restore takes off. `before`: the lead's items before; `samples`: the worn lists (item, category) taken while it
/// settled.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Learned {
    pub expect: Vec<u32>,
    pub brought: Vec<u32>,
}

pub fn learn(before: &[u32], samples: &[Vec<(u32, u32)>], skip_hair: bool) -> Learned {
    let mut expect = Vec::new();
    let mut brought = Vec::new();
    for s in samples {
        for &(i, c) in s {
            if i == 0 || before.contains(&i) {
                continue;
            }
            brought.push(i);
            // Kerosene 0.11.1 (#116): skin detail and make-up never tell whether the look is on (the title and other
            // mods change them; a missing one made the watcher put the look back again and again)
            if (is_person(c) && !is_skin_detail(c)) || (!skip_hair && is_hair(c)) {
                expect.push(i);
            }
        }
    }
    Learned { expect: sorted(expect), brought: sorted(brought) }
}

/// Is the look still on: more than half of its expected pieces are worn. Nothing to tell it by (empty): yes.
pub fn showing(expect: &[u32], worn: &[u32]) -> bool {
    if expect.is_empty() {
        return true;
    }
    let present = expect.iter().filter(|e| worn.contains(e)).count();
    present * 2 > expect.len()
}

/// Jason's 1.0.2.1 base anatomy IDs (head, upper, lower, face; verified in Modmee `story_body.inc:23-24,115-116`).
pub const JASON_BODY: [u32; 4] = [0x1ffa_54dc, 0xb9ba_b173, 0x2578_9079, 0x9035_5d25];

/// The lead wears their own body (any of their own body parts): used to tell "the title dressed them again" when the
/// look's own pieces are not known yet, and to accept a `before` snapshot as theirs.
pub fn wears_own_body(lead: Lead, worn: &[u32]) -> bool {
    match lead {
        Lead::Lucia => worn.iter().any(|i| cac_core::outfits::LUCIA_BODY.contains(i)),
        Lead::Jason => worn.iter().any(|i| JASON_BODY.contains(i)),
    }
}

/// A `before` snapshot may be taken now: nothing of the look is on the lead (none of the look's known pieces), and
/// their own body is.
pub fn before_ok(lead: Lead, worn: &[u32], look_pieces: &[u32]) -> bool {
    !worn.is_empty() && !look_pieces.iter().any(|p| worn.contains(p)) && wears_own_body(lead, worn)
}

/// After Restore: the look's pieces still on the lead that were not theirs before (sorted).
pub fn leftover(brought: &[u32], before: &[u32], worn: &[u32]) -> Vec<u32> {
    sorted(brought.iter().copied().filter(|i| !before.contains(i) && worn.contains(i)).collect())
}

// ------------------------------------------------------------------------------------------------ the watcher

/// Put-backs in a sliding minute (Kerosene `g_winCount`): more than `most` and it pauses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limiter {
    pub start: u64,
    pub count: u32,
}

impl Limiter {
    /// One more put-back at `now`: false when that is one too many (pause).
    pub fn take(&mut self, now: u64, most: u32) -> bool {
        if now.saturating_sub(self.start) > WINDOW_MS || self.count == 0 {
            self.start = now;
            self.count = 0;
        }
        self.count += 1;
        self.count <= most
    }
}

/// What the watcher knows about one lead this session.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Watch {
    /// The look went on this session (`expect` is its pieces).
    pub watching: bool,
    pub expect: Vec<u32>,
    pub paused: bool,
    pub last_apply: u64,
    pub limiter: Limiter,
}

/// What the live side sees at one look (every `EVERY_MS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    pub now: u64,
    /// When the current player ped came under control (a load, a switch): the title is given a moment.
    pub control_since: u64,
    /// Why the title must be left alone now (loading, faded, a switch, dead, the menu dressing the player...).
    pub blocked: bool,
    /// The look's pieces are on the lead (None: the worn list cannot be read now).
    pub showing: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Nothing to do (on, or not now).
    Hold,
    /// Put the look on: `first` this session (said as appearance_on) or a put-back (appearance_reapplied).
    Apply { first: bool },
    /// The title keeps undoing it: paused until asked again (appearance_paused).
    Pause,
}

pub fn decide(w: &mut Watch, s: Seen) -> Decision {
    if w.paused || s.blocked {
        return Decision::Hold;
    }
    if s.now.saturating_sub(s.control_since) < AFTER_CONTROL_MS {
        return Decision::Hold;
    }
    if w.watching && s.now.saturating_sub(w.last_apply) < AGAIN_AFTER_MS {
        return Decision::Hold;
    }
    let on = match s.showing {
        None => return Decision::Hold, // cannot tell now: do not act
        Some(v) => w.watching && v,
    };
    if on {
        return Decision::Hold;
    }
    if !w.watching {
        return Decision::Apply { first: true };
    }
    if !w.limiter.take(s.now, MOST_PER_WINDOW) {
        w.paused = true;
        return Decision::Pause;
    }
    Decision::Apply { first: false }
}

/// The guard after Restore (Kerosene `backTick` + PR #117 bounded window): only armed for `GUARD_WINDOW_MS` right
/// after an explicit Restore. A piece of the look back on the lead two samples in a row triggers a put-back (at most
/// `GUARD_MOST_PER_MINUTE` in a minute, with backoff on failure); once the 6 s window elapses, Restore finishes clean
/// after a fix, or the owner wears a new outfit from the menu, it disarms permanently until armed again by a future
/// Restore.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Guard {
    pub active: bool,
    pub until: u64,
    pub hold_until: u64,
    pub fails: u32,
    pub bad: u32,
    pub paused: bool,
    pub limiter: Limiter,
}

impl Guard {
    /// Arm the guard for `GUARD_WINDOW_MS` right after an explicit Restore.
    pub fn arm(&mut self, now: u64) {
        *self = Guard {
            active: true,
            until: now.saturating_add(GUARD_WINDOW_MS),
            ..Guard::default()
        };
    }

    /// Stop watching permanently until armed again by a future Restore.
    pub fn disarm(&mut self) {
        self.active = false;
        self.bad = 0;
        self.paused = false;
    }

    /// Apply bounded backoff after a failed or partial guard restore without extending `until`.
    pub fn note_failure(&mut self, now: u64) {
        self.fails = self.fails.saturating_add(1);
        self.hold_until = now.saturating_add(retry_after_ms(self.fails));
        self.bad = 0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardDecision {
    Hold,
    Restore,
    Pause,
}

pub fn guard(g: &mut Guard, now: u64, blocked: bool, look_on: Option<bool>) -> GuardDecision {
    if !g.active || g.paused {
        return GuardDecision::Hold;
    }
    if now >= g.until {
        g.disarm();
        return GuardDecision::Hold;
    }
    if blocked || now < g.hold_until {
        return GuardDecision::Hold;
    }
    match look_on {
        Some(true) => {}
        _ => {
            g.bad = 0;
            return GuardDecision::Hold;
        }
    }
    g.bad += 1;
    if g.bad < GUARD_BAD_SAMPLES {
        return GuardDecision::Hold;
    }
    g.bad = 0;
    if !g.limiter.take(now, GUARD_MOST_PER_MINUTE) {
        g.paused = true;
        return GuardDecision::Pause;
    }
    GuardDecision::Restore
}

// ------------------------------------------------------------------------------------------------ putting a look on

/// The steps of one whole-look dressing (Kerosene looks.cpp timing): files asked for, first try after `FIRST_TRY_MS`
/// (or once resident), then every `RETRY_EVERY_MS` while the title says not yet, asked again every `ASK_EVERY_MS`,
/// given up after `GIVE_UP_MS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dressing {
    pub since: u64,
    pub last_ask: u64,
    pub last_try: u64,
    pub tries: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DressStep {
    Ask,
    Try,
    Wait,
    GiveUp,
}

impl Dressing {
    pub fn new(now: u64) -> Dressing {
        Dressing { since: now, last_ask: 0, last_try: 0, tries: 0 }
    }
    /// What to do now; `resident`: the look's files are in.
    pub fn step(&mut self, now: u64, resident: bool) -> DressStep {
        let age = now.saturating_sub(self.since);
        if age > GIVE_UP_MS {
            return DressStep::GiveUp;
        }
        if self.last_ask == 0 || (!resident && now.saturating_sub(self.last_ask) >= ASK_EVERY_MS) {
            self.last_ask = now.max(1);
            return DressStep::Ask;
        }
        let due = if self.tries == 0 { resident || age >= FIRST_TRY_MS } else { now.saturating_sub(self.last_try) >= RETRY_EVERY_MS };
        if due {
            self.tries += 1;
            self.last_try = now;
            return DressStep::Try;
        }
        DressStep::Wait
    }
}

/// Settling after a look went on: worn lists sampled until `SETTLE_STILL` alike in a row or `SETTLE_MS`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Settle {
    pub since: u64,
    pub last: u64,
    pub still: u32,
    pub samples: Vec<Vec<(u32, u32)>>,
}

impl Settle {
    pub fn new(now: u64) -> Settle {
        Settle { since: now, last: now, still: 0, samples: Vec::new() }
    }
    /// Feed a sample when due (`None`: not due yet). True when settled.
    pub fn feed(&mut self, now: u64, sample: Option<Vec<(u32, u32)>>) -> bool {
        if let Some(s) = sample {
            let mut items: Vec<u32> = s.iter().map(|p| p.0).collect();
            items.sort_unstable();
            let same = self.samples.last().is_some_and(|l| {
                let mut li: Vec<u32> = l.iter().map(|p| p.0).collect();
                li.sort_unstable();
                li == items
            });
            self.still = if same { self.still + 1 } else { 0 };
            self.last = now;
            if self.samples.len() >= 24 {
                self.samples.remove(0);
            }
            self.samples.push(s);
        }
        self.still + 1 >= SETTLE_STILL || now.saturating_sub(self.since) >= SETTLE_MS
    }
    pub fn due(&self, now: u64) -> bool {
        now.saturating_sub(self.last) >= SETTLE_EVERY_MS || self.samples.is_empty()
    }
}

// ------------------------------------------------------------------------------------------------ the state file

/// One lead's kept state (the state file).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeadState {
    /// The look these lists belong to (`Spec::text`); lists of another look are dropped.
    pub spec: String,
    /// Restore Original took the look off (the config's look stays off for this lead until worn again).
    pub restored: bool,
    /// What the lead wore before the look first went on: (item, variant), exactly (Restore puts this back).
    pub before: Vec<(u32, u32)>,
    /// Every piece the look brought (identity and clothes).
    pub brought: Vec<u32>,
    /// The look's identity pieces (body, head, skin, hair) as worn.
    pub expect: Vec<u32>,
    /// What the owner wore over the look through the menu (item, variant): put back instead of the bare look.
    pub over: Vec<(u32, u32)>,
    /// The owner picked their own hairstyle over the look: hair is not watched and not replaced.
    pub own_hair: bool,
    /// The previous look's own pieces (its `brought`: skin, stock tattoos, body), carried over when another look is
    /// picked so they come off it (owner 12-13: Vicki's tattoos showed on Mandy; `shed_pieces`).
    pub shed: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateFile {
    pub leads: [LeadState; 2],
}

fn pairs_text(v: &[(u32, u32)]) -> String {
    v.iter().take(MAX_LIST).map(|(i, x)| format!("{i:08x}:{x:08x}")).collect::<Vec<_>>().join(",")
}

fn items_text(v: &[u32]) -> String {
    v.iter().take(MAX_LIST).map(|i| format!("{i:08x}")).collect::<Vec<_>>().join(",")
}

fn parse_pairs(s: &str) -> Vec<(u32, u32)> {
    s.split(',')
        .filter_map(|p| {
            let (a, b) = p.trim().split_once(':')?;
            Some((u32::from_str_radix(a.trim(), 16).ok()?, u32::from_str_radix(b.trim(), 16).ok()?))
        })
        .filter(|(i, _)| *i != 0)
        .take(MAX_LIST)
        .collect()
}

fn parse_items(s: &str) -> Vec<u32> {
    s.split(',').filter_map(|p| u32::from_str_radix(p.trim(), 16).ok()).filter(|i| *i != 0).take(MAX_LIST).collect()
}

impl StateFile {
    pub fn parse(text: &str) -> StateFile {
        let mut f = StateFile::default();
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let (k, v) = (k.trim(), v.trim());
            let Some((lead, field)) = k.split_once('_') else { continue };
            let st = match lead {
                "lucia" => &mut f.leads[0],
                "jason" => &mut f.leads[1],
                _ => continue,
            };
            match field {
                "spec" => st.spec = v.to_ascii_lowercase(),
                "restored" => st.restored = v == "1",
                "before" => st.before = parse_pairs(v),
                "brought" => st.brought = parse_items(v),
                "expect" => st.expect = parse_items(v),
                "over" => st.over = parse_pairs(v),
                "own_hair" => st.own_hair = v == "1",
                "shed" => st.shed = parse_items(v),
                _ => {}
            }
        }
        f
    }

    pub fn text(&self) -> String {
        let mut out = String::from("# Villain Wear appearance swap: per lead, what they wore before the look, what it brought, what you wore over it.\n# Written by the DLL; delete a lead's lines to forget them.\n");
        for lead in Lead::ALL {
            let s = &self.leads[lead.index()];
            let t = lead.tag();
            out.push_str(&format!("{t}_spec = {}\n{t}_restored = {}\n{t}_before = {}\n{t}_brought = {}\n{t}_expect = {}\n{t}_over = {}\n{t}_own_hair = {}\n{t}_shed = {}\n", s.spec, s.restored as u8, pairs_text(&s.before), items_text(&s.brought), items_text(&s.expect), pairs_text(&s.over), s.own_hair as u8, items_text(&s.shed)));
        }
        out
    }

    /// The lead's state for `spec`: a state kept for another look keeps only `before` (still the lead's own clothes)
    /// and is otherwise started afresh.
    pub fn for_spec(&mut self, lead: Lead, spec: &str) -> &mut LeadState {
        let st = &mut self.leads[lead.index()];
        if st.spec != spec {
            let before = std::mem::take(&mut st.before);
            // the old look's own pieces come off the new one (its stock tattoos, skin); still-shed pieces stay listed
            let mut shed = std::mem::take(&mut st.brought);
            shed.extend(std::mem::take(&mut st.shed));
            shed.sort_unstable();
            shed.dedup();
            shed.truncate(MAX_LIST);
            *st = LeadState { spec: spec.to_string(), before, shed, ..LeadState::default() };
        }
        st
    }
}

/// Owner 12-13 ("the skin should swap, tattoos carry over, but not the base model's"): which worn pieces of a
/// previous look (`shed`) come off now. A piece goes only when it is a body layer (a stock tattoo) or when another
/// piece of its slot stays on (the new look's skin), so a slot is never left bare. Tattoos the owner added were never
/// in the look's list and stay. `worn`: (item, slot).
pub fn shed_pieces(worn: &[(u32, u32)], shed: &[u32]) -> Vec<u32> {
    let staying = |cat: u32| worn.iter().any(|&(i, c)| c == cat && i != 0 && !shed.contains(&i));
    worn.iter().filter(|&&(i, c)| i != 0 && shed.contains(&i) && (!is_person(c) || staying(c))).map(|p| p.0).collect()
}

/// What the owner wore over the look (a menu Wear while it is on): the pairs kept, and whether a hairstyle of their
/// own is among them (`hair_items`: the catalog's hairstyles; a hair piece of the look's own is not "their own").
pub fn owner_over(pairs: &[(u32, u32)], look_expect: &[u32], hair_items: &dyn Fn(u32) -> bool) -> (Vec<(u32, u32)>, bool) {
    let kept: Vec<(u32, u32)> = pairs.iter().copied().filter(|(i, _)| *i != 0).take(MAX_LIST).collect();
    let own_hair = kept.iter().any(|(i, _)| hair_items(*i) && !look_expect.contains(i));
    (kept, own_hair)
}

/// The menu line for the played lead (None: no look configured for them).
pub fn menu_state(cfg: &Config, st: &StateFile, lead: Lead) -> Option<(bool, String)> {
    let spec = cfg.get(lead)?;
    let s = &st.leads[lead.index()];
    let restored = s.spec == spec.text() && s.restored;
    Some((!restored, display_name(&spec.name)))
}

/// "vicki" -> "Vicki"; a hex key stays as written.
pub fn display_name(name: &str) -> String {
    if name.starts_with("0x") || name.len() == 16 {
        return name.to_string();
    }
    let mut c = name.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}
