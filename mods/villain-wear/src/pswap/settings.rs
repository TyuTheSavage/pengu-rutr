//! The mod's settings: `protagonist-swap.ini` beside the DLL, read again every second while the title
//! runs, and set from the F5 menu (which writes the file). For each of the two leads: which
//! character's look they wear, and which of that character's looks.

use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use arc_swap::ArcSwap;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Wardrobe {
    Off = 0,
    On = 1,
    Auto = 2,
}

/// A character a lead can wear the look of: the name in the file, the name in the menu, and the
/// title's 64-bit key of the character's model (0: the lead as the title has them). The keys are
/// those of Menyoo DX12 3.1.0's names.json (MIT), whose keys for cs_vicki and the two leads are
/// the ones this mod had already.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Character {
    pub id: &'static str,
    pub name: &'static str,
    pub key: u64,
}

/// The leads: 0 Lucia, 1 Jason.
pub const LEADS: usize = 2;
const LEAD_IDS: [&str; LEADS] = ["lucia", "jason"];

/// The characters seen working for each lead (by id), in the order the menu has had them: the
/// "main cast", first in the lead's list. Everyone else of `roster::ALL` follows, for both leads
/// alike (asked for on Discord, 2026-12-06 and 07: Mia, Kat, "Mathias" = cs_mattia, and a man for
/// Lucia or a woman for Jason): the lead's own kind by name, then those whose name does not tell,
/// then the other kind. The other kind is experimental: a man's look on Lucia's own skeleton has
/// stretched hands (the user, 2026-12-07); women on Lucia and men on Jason looked right. One
/// that cannot be worn is said so in the menu.
const TESTED: [&[&str]; LEADS] = [&["vicki", "mandy", "baelux", "roxy"], &["cal", "boobie", "drequan", "raul", "brian"]];
const OWN_KIND: [u8; LEADS] = [b'f', b'm'];
/// The leads' own models (player_story000_00 and _01). Each lead is offered the other one, at
/// the end of the main cast (asked for on 2026-12-07: "why can't Lucy be Jason and Jason Lucia"):
/// in Lucia's list "jason" is Jason the character, in Jason's "lucia" is Lucia.
pub const LEAD_KEYS: [u64; LEADS] = [crate::target_logic::LUCIA_MODEL, crate::target_logic::JASON_MODEL];
static ROSTERS: [OnceLock<Vec<Character>>; LEADS] = [OnceLock::new(), OnceLock::new()];

/// The characters offered for a lead: the lead, the main cast, then all the others by group.
pub fn roster(lead: usize) -> &'static [Character] {
    ROSTERS[lead].get_or_init(|| {
        let all = super::roster::ALL;
        let make = |c: &(&'static str, &'static str, u64, u8)| Character { id: c.0, name: c.1, key: c.2 };
        let mut list = vec![Character { id: LEAD_IDS[lead], name: ["Lucia (herself)", "Jason (himself)"][lead], key: 0 }];
        list.extend(TESTED[lead].iter().filter_map(|id| all.iter().find(|c| c.0 == *id)).map(make));
        list.push(Character { id: LEAD_IDS[1 - lead], name: ["Jason", "Lucia"][lead], key: LEAD_KEYS[1 - lead] });
        let rest = |kind: u8| all.iter().filter(move |c| c.3 == kind && !TESTED[lead].contains(&c.0));
        list.extend(rest(OWN_KIND[lead]).map(make));
        list.extend(rest(b'?').map(make));
        list.extend(rest(OWN_KIND[1 - lead]).map(make));
        list
    })
}

const KEY_NAMES: [(u16, &str); 13] = [
    (0x2D, "Insert"), (0x2E, "Delete"), (0x24, "Home"), (0x23, "End"), (0x21, "PageUp"), (0x22, "PageDown"),
    (0x13, "Pause"), (0x91, "ScrollLock"), (0x09, "Tab"), (0x08, "Backspace"), (0xC0, "Tilde"), (0x6A, "NumpadMultiply"), (0x6D, "NumpadMinus"),
];

/// A key's name for the menu and the file: "F8", "Insert", "M", "Numpad5", or the code as "0x77".
fn key_name(k: u16) -> String {
    match k {
        0x70..=0x7B => format!("F{}", k - 0x6F),
        0x41..=0x5A | 0x30..=0x39 => (k as u8 as char).to_string(),
        0x60..=0x69 => format!("Numpad{}", k - 0x60),
        _ => KEY_NAMES.iter().find(|n| n.0 == k).map_or_else(|| format!("{k:#04x}"), |n| n.1.to_string()),
    }
}

fn key_allowed(k: u16) -> bool {
    (0x08..=0xFE).contains(&k) && !matches!(k, 0x0D | 0x1B | 0x25..=0x28 | 0x10..=0x12 | 0xA0..=0xA5 | 0x5B | 0x5C)
}

fn parse_menu_key(v: &str) -> Option<u16> {
    let v = v.trim();
    let k = if let Some(hex) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()?
    } else {
        (0x08..=0xFEu16).find(|k| key_name(*k).eq_ignore_ascii_case(v))?
    };
    key_allowed(k).then_some(k)
}

const LEND_DEFAULT: [usize; 19] = [0x170, 0x17c, 0x1fc, 0x218, 0x228, 0x240, 0x244, 0x19c, 0x1c0, 0x1cc, 0x1d4, 0x1d8, 0x204, 0x208, 0x234, 0x268, 0x26c, 0x288, 0x294];

fn person_key(v: &str) -> Option<u64> {
    u64::from_str_radix(v.strip_prefix("0x")?, 16).ok().filter(|k| *k != 0)
}

fn held_over(lead: usize, saved: Wardrobe, hold: bool) -> Wardrobe {
    if hold && lead == 0 && saved == Wardrobe::On {
        Wardrobe::Auto
    } else {
        saved
    }
}

pub fn startup_hold(lead: usize, character_key: u64, saved: Wardrobe) -> bool {
    lead == 0 && character_key != 0 && saved == Wardrobe::On
}

const HEAD: &str = "\
; The Protagonist Swap mod (standalone DLL). Read again while the title runs.
; F5 in the title opens the menu, where all of these are set; its changes are written here.
; mod: on, or off (both leads as the title has them).
; lucia: lucia (herself), or a character's id as the F5 picker lists them (vicki, mandy, baelux, roxy, raul, mia, kat, ...).   lucia_look: that character's outfit, from 0.
; wardrobe: off (always the look above), on (the title's wardrobe, barber and shops on Lucia, not outfits made for Lucia herself) or always (every game outfit, also her own).
; jason_wardrobe: off or on, the same for Jason.
; jason: jason (himself), or a character's id (cal, boobie, drequan, raul, brian, vicki, mattia, ...).   jason_look: that character's outfit, from 0.
; swap_places: on, the character a lead plays as is shown as that lead (no doubles in scenes); off, as the title has them.
; lucia_body, jason_body: own (the lead keeps their own skeleton and wears the character's look) or theirs (EXPERIMENTAL: the lead is built from the character's own model; shows after a load).
; lucia_moves, jason_moves: with body theirs, whose fighting moves the lead gets: own (the lead's), other (the other lead's) or theirs (the character's own); shows after a load.
; menu_key: the key that opens and closes the menu (also set in the menu itself): F1 to F12, A to Z, 0 to 9, Numpad0 to Numpad9, Insert, Delete, Home, End, PageUp, PageDown, Pause, ScrollLock, Tab, or a Windows virtual-key code like 0x2D. F5 by default.
; lucia_recent, jason_recent: the characters last picked, kept by the mod for the picker.
; lucia_was_swapped, jason_was_swapped: kept by the mod (yes once that lead has played as someone else: only then is their own look given back).
";

pub fn file() -> Option<PathBuf> {
    super::DATA_DIR.get().map(|dir| dir.join("protagonist-swap.ini"))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Selection {
    pub who: Character,
    pub look: usize,
    pub body: bool,
    pub saved: Wardrobe,
    hold: bool,
    swapped: bool,
    recent: Vec<&'static str>,
}

impl Selection {
    fn new(lead: usize) -> Self {
        Self {
            who: roster(lead)[0], look: 0, body: false, saved: if lead == 0 { Wardrobe::Auto } else { Wardrobe::On },
            hold: false, swapped: false, recent: Vec::new(),
        }
    }

    fn character_text(&self) -> String {
        if self.who.id == "person" { format!("{:#018x}", self.who.key) } else { self.who.id.to_owned() }
    }

    fn set(&mut self, who: Character) {
        self.who = who;
        self.look = 0;
        self.hold = who.key != 0;
        self.swapped |= self.hold;
        if self.hold && who.id != "person" {
            self.recent.retain(|x| *x != who.id);
            self.recent.insert(0, who.id);
            self.recent.truncate(5);
        }
    }
}

fn identify(lead: usize, id: &str) -> Option<Character> {
    roster(lead).iter().find(|c| c.id == id).copied().or_else(|| {
        Some(Character { id: "person", name: "this person", key: person_key(id)? })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub leads: [Selection; LEADS],
    pub restore: bool,
}

impl Snapshot {
    pub fn as_themself(&mut self, lead: usize) {
        self.leads[lead].set(roster(lead)[0]);
    }

    pub fn wardrobe(&self, lead: usize) -> Wardrobe {
        let s = &self.leads[lead];
        held_over(lead, s.saved, s.hold)
    }
}

#[derive(Clone)]
pub struct Settings {
    pub menu: Snapshot,
    pub places: bool,
    pub moves: [u8; LEADS],
    pub extra: Vec<usize>,
    menu_key: u16,
}

static ACTIVE: LazyLock<ArcSwap<Settings>> = LazyLock::new(|| ArcSwap::from_pointee(Settings {
    menu: Snapshot { leads: std::array::from_fn(Selection::new), restore: false },
    places: false, moves: [0; LEADS], extra: LEND_DEFAULT.to_vec(), menu_key: 0x74,
}));

type Stamp = (std::time::SystemTime, u64);

#[derive(Default)]
struct Writer {
    seen: Option<Stamp>,
    started: bool,
}

static FILE: Mutex<Writer> = Mutex::new(Writer { seen: None, started: false });

pub fn current() -> arc_swap::Guard<Arc<Settings>> {
    ACTIVE.load()
}

pub fn snapshot() -> Snapshot {
    current().menu.clone()
}

pub fn character(lead: usize) -> Character {
    current().menu.leads[lead].who
}

pub fn look(lead: usize) -> usize {
    current().menu.leads[lead].look
}

pub fn wardrobe(lead: usize) -> Wardrobe {
    current().menu.wardrobe(lead)
}

pub fn restore() -> bool {
    current().menu.restore
}

pub fn swapped(lead: usize) -> bool {
    current().menu.leads[lead].swapped
}

impl Settings {
    fn text(&self) -> String {
        let head: String = HEAD.lines().map(|l| format!("{l}\r\n")).collect();
        let [a, b] = &self.menu.leads;
        let body = |p: &Selection| if p.body { "theirs" } else { "own" };
        let moves = |v: u8| ["own", "other", "theirs"][v as usize];
        format!(
            "{head}mod = {}\r\nlucia = {}\r\nlucia_look = {}\r\nwardrobe = {}\r\njason = {}\r\njason_look = {}\r\njason_wardrobe = {}\r\nswap_places = {}\r\nlucia_was_swapped = {}\r\njason_was_swapped = {}\r\nlucia_body = {}\r\njason_body = {}\r\nlucia_moves = {}\r\njason_moves = {}\r\nmenu_key = {}\r\nlend_extra = {}\r\nlucia_recent = {}\r\njason_recent = {}\r\n",
            if self.menu.restore { "off" } else { "on" },
            a.character_text(), a.look, match a.saved { Wardrobe::Off => "off", Wardrobe::On => "always", Wardrobe::Auto => "on" },
            b.character_text(), b.look, if b.saved == Wardrobe::Off { "off" } else { "on" },
            if self.places { "on" } else { "off" },
            if a.swapped { "yes" } else { "no" }, if b.swapped { "yes" } else { "no" },
            body(a), body(b), moves(self.moves[0]), moves(self.moves[1]), key_name(self.menu_key),
            self.extra.iter().map(|o| format!("{o:x}")).collect::<Vec<_>>().join(", "),
            a.recent.join(", "), b.recent.join(", "),
        )
    }

    fn summary(&self) -> String {
        let [a, b] = &self.menu.leads;
        format!(
            "settings: mod {}, Lucia as {} look {}, wardrobe {:?}, Jason as {} look {}, wardrobe {:?}, swap places {}",
            if self.menu.restore { "OFF" } else { "ON" },
            a.who.name, a.look, self.menu.wardrobe(0), b.who.name, b.look, self.menu.wardrobe(1),
            if self.places { "ON" } else { "OFF" }
        )
    }

    fn read(&mut self, text: &str, startup: bool) -> bool {
        for line in text.lines() {
            let Some((k, v)) = line.split(';').next().unwrap_or("").split_once('=') else { continue };
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase());
            let lead = usize::from(k.starts_with("jason"));
            let s = &mut self.menu.leads[lead];
            let v = v.as_str();
            match k.as_str() {
                "mod" => self.menu.restore = matches!(v, "off" | "0"),
                "wardrobe" | "lucia_wardrobe" => s.saved = match v {
                    "on" | "1" | "auto" => Wardrobe::Auto,
                    "always" | "2" => Wardrobe::On,
                    _ => Wardrobe::Off,
                },
                "jason_wardrobe" => s.saved = if matches!(v, "off" | "0") { Wardrobe::Off } else { Wardrobe::On },
                "swap_places" => self.places = matches!(v, "on" | "1"),
                "lucia_body" | "jason_body" => s.body = v == "theirs",
                "lend_extra" => {
                    self.extra = v.split(',').filter_map(|x| usize::from_str_radix(x.trim().trim_start_matches("0x").trim_start_matches('+'), 16).ok()).collect();
                    if self.extra.is_empty() { self.extra.extend(LEND_DEFAULT); }
                }
                "menu_key" => self.menu_key = parse_menu_key(v).unwrap_or(0x74),
                "lucia_moves" | "jason_moves" => self.moves[lead] = match v { "other" => 1, "theirs" => 2, _ => 0 },
                "lucia_recent" | "jason_recent" => {
                    s.recent = v.split(',').filter_map(|id| roster(lead).iter().find(|c| c.key != 0 && c.id == id.trim()).map(|c| c.id)).take(5).collect();
                }
                "lucia_was_swapped" | "jason_was_swapped" => s.swapped |= matches!(v, "yes" | "on" | "1"),
                "look" | "lucia_look" | "jason_look" => {
                    if let Ok(n @ 0..64) = v.parse() { s.look = n; }
                }
                "lucia" | "jason" => {
                    if let Some(who) = identify(lead, v) { s.who = who; }
                }
                _ => {}
            }
        }
        let mut changed = false;
        for (lead, s) in self.menu.leads.iter_mut().enumerate() {
            changed |= s.who.key != 0 && !s.swapped;
            s.swapped |= s.who.key != 0;
            s.hold |= startup && startup_hold(lead, s.who.key, s.saved);
        }
        changed
    }
}

fn stamp_of(path: &std::path::Path) -> Option<Stamp> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

impl Writer {
    fn save(&mut self, state: &Settings) -> Result<(), String> {
        let Some(path) = file() else { return Ok(()) };
        let tmp = path.with_extension("ini.new");
        std::fs::write(&tmp, state.text()).and_then(|()| std::fs::rename(&tmp, &path))
            .map_err(|e| format!("could not save protagonist-swap.ini: {e}"))?;
        self.seen = stamp_of(&path);
        Ok(())
    }

    fn update(&mut self, change: impl FnOnce(&mut Snapshot)) -> Result<(), String> {
        let mut state = ACTIVE.load_full();
        change(&mut Arc::make_mut(&mut state).menu);
        self.save(&state)?;
        ACTIVE.store(state);
        Ok(())
    }
}

fn writer() -> std::sync::MutexGuard<'static, Writer> {
    FILE.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn reload() -> Option<String> {
    let mut writer = writer();
    let path = file()?;
    if !path.exists() { writer.save(&current()).ok()?; }
    let stamp = stamp_of(&path);
    if writer.started && stamp.is_some() && writer.seen == stamp { return None; }
    let text = std::fs::read_to_string(&path).ok()?;
    let mut prev = ACTIVE.load_full();
    let before = prev.summary();
    let state = Arc::make_mut(&mut prev);
    writer.seen = stamp;
    if state.read(&text, !writer.started) {
        if let Err(e) = writer.save(state) { super::log(&e); }
    }
    writer.started = true;
    let after = state.summary();
    ACTIVE.store(prev);
    (after != before).then_some(after)
}

fn edit(change: impl FnOnce(&mut Snapshot)) {
    if let Err(e) = writer().update(change) { super::log(&e); }
}

pub fn hold_pick(lead: usize) {
    if lead >= LEADS { return; }
    let _lock = writer();
    let mut state = ACTIVE.load_full();
    if !state.menu.leads[lead].hold {
        Arc::make_mut(&mut state).menu.leads[lead].hold = true;
        ACTIVE.store(state);
    }
}

pub fn set_look(lead: usize, n: usize) {
    edit(|m| {
        let s = &mut m.leads[lead];
        s.look = n.min(63);
        s.hold = lead == 0 && s.saved == Wardrobe::On;
    });
}

pub fn set_wardrobe(lead: usize, w: Wardrobe) {
    edit(|m| {
        m.leads[lead].hold = false;
        m.leads[lead].saved = w;
    });
}

pub fn set_restore(off: bool) {
    edit(|m| m.restore = off);
}

pub fn restore_snapshot(s: &Snapshot) {
    edit(|m| m.clone_from(s));
}

pub fn set_by_id(lead: usize, id: &str) -> Result<(), String> {
    if lead >= LEADS { return Err(format!("no lead {lead}")); }
    let who = identify(lead, &id.trim().to_ascii_lowercase()).ok_or_else(|| format!("unknown character `{id}`"))?;
    writer().update(|m| m.leads[lead].set(who))
}

const NEXT_BODY: &str = "villain-wear-next-body.txt";

pub fn next_body(pick: Option<(bool, u64)>) {
    let _held = writer();
    let text = pick.map_or(String::new(), |(lucia, key)| format!("{} {key:#018x}\n", if lucia { "lucia" } else { "jason" }));
    if !crate::write_beside_atomic(NEXT_BODY, &text) {
        super::log("could not update the character for the next save");
    }
}

pub fn apply_next_body() {
    if !super::INSTALLED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut writer = writer();
    let Some(Ok(text)) = crate::read_beside(NEXT_BODY, 256) else { return };
    let mut fields = text.split_whitespace();
    let Some(name @ ("lucia" | "jason")) = fields.next() else { return };
    let Some(key) = fields.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).filter(|&v| v != 0) else { return };
    match writer.update(|m| {
        let s = &mut m.leads[usize::from(name == "jason")];
        s.set(Character { id: "person", name: "this person", key });
        s.body = true;
    }) {
        Ok(()) => {
            if !crate::write_beside_atomic(NEXT_BODY, "") {
                super::log("could not clear the character for the next save");
            }
        }
        Err(e) => super::log(&e),
    }
}
