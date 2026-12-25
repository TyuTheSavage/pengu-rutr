//! Any colour for hair, beard and eyebrows, the pure part: the choice, its file line, and the 4 x 16 colour ramps the
//! title's strand hair reads.
//!
//! Ported from Modmee haircol.inc (KLVS, Z-ROX), GPL-3.0-or-later (Modmee Character Editor v0.30.1, checked against
//! 0.31.0). Credit "KLVS and Z-ROX". The title side (entering a colour set and four ramps of ours in the title's tables
//! and naming it on the character's hair objects, Modmee haircol_game.inc) is `dll/src/hair_colour.rs`; the record
//! images, the per-lead storage, the shared UI / DLL state and the flicker guard below are its pure part
//! (findings/DY-hair-colour.md).
//!
//! The title colours strand hair from a "colour set": four ramps, one for each kind of strand a groom mixes, each a row
//! of 16 colours from the root to the tip. Target 0 is the hair of the head; target 1 beard, eyebrows and chest hair.

pub const TARGETS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HairCol {
    pub on: bool,
    /// Hue 0..359, strength 0..100, brightness 0..100.
    pub h: i32,
    pub s: i32,
    pub v: i32,
    /// The tips have a colour of their own.
    pub tip: bool,
    pub th: i32,
    pub ts: i32,
    pub tv: i32,
    /// 0..100: how far strands are lighter/darker (or highlight/lowlight blend strength when active).
    pub streak: i32,
    /// Coloured lowlight strands (ramp 2 blends toward this RGB instead of plain darkening).
    pub lo: bool,
    pub loh: i32,
    pub los: i32,
    pub lov: i32,
    /// Coloured highlight strands (ramps 1 & 3 blend toward this RGB instead of plain brightness lift).
    pub hl: bool,
    pub hlh: i32,
    pub hls: i32,
    pub hlv: i32,
}

impl Default for HairCol {
    fn default() -> HairCol {
        DEFAULT_COL
    }
}

pub type Spec = [HairCol; TARGETS];

pub fn clamp(c: &mut HairCol) {
    c.h = c.h.rem_euclid(360);
    c.th = c.th.rem_euclid(360);
    c.loh = c.loh.rem_euclid(360);
    c.hlh = c.hlh.rem_euclid(360);
    c.s = c.s.clamp(0, 100);
    c.v = c.v.clamp(0, 100);
    c.ts = c.ts.clamp(0, 100);
    c.tv = c.tv.clamp(0, 100);
    c.los = c.los.clamp(0, 100);
    c.lov = c.lov.clamp(0, 100);
    c.hls = c.hls.clamp(0, 100);
    c.hlv = c.hlv.clamp(0, 100);
    c.streak = c.streak.clamp(0, 100);
}

/// Hue, strength, brightness to screen red, green, blue (0..1).
pub fn rgb(h: i32, s: i32, v: i32) -> [f32; 3] {
    let s = s.clamp(0, 100) as f32 / 100.0;
    let v = v.clamp(0, 100) as f32 / 100.0;
    let hh = h.rem_euclid(360) as f32 / 60.0;
    let i = hh as usize % 6;
    let f = hh - hh.floor();
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i]
}

/// Red, green, blue (0..255) to hue, strength, brightness.
pub fn hsv(r: u8, g: u8, b: u8) -> (i32, i32, i32) {
    let (r, g, b) = (r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let hh = if d <= 1e-6 {
        0.0
    } else if mx == r {
        ((g - b) / d + 6.0) % 6.0
    } else if mx == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    ((hh * 60.0).round() as i32 % 360, if mx > 1e-6 { (d / mx * 100.0).round() as i32 } else { 0 }, (mx * 100.0).round() as i32)
}

pub fn hue_name(h: i32) -> &'static str {
    match h.rem_euclid(360) {
        0..=14 => "red",
        15..=39 => "orange",
        40..=69 => "yellow",
        70..=159 => "green",
        160..=199 => "turquoise",
        200..=254 => "blue",
        255..=289 => "purple",
        290..=344 => "pink",
        _ => "red",
    }
}

/// What a colour is called ("red, strong, dark" style; greys by brightness alone).
pub fn words(h: i32, s: i32, v: i32) -> String {
    let light = match v {
        i32::MIN..=11 => "black",
        12..=34 => "dark",
        35..=69 => "medium",
        70..=91 => "light",
        _ => "very light",
    };
    if s < 8 {
        return if v < 12 {
            "black".into()
        } else if v > 92 {
            "white".into()
        } else {
            format!("grey, {light}")
        };
    }
    if v < 12 {
        return "black".into();
    }
    format!("{}{}{light}", hue_name(h), if s < 40 { ", soft, " } else { ", " })
}

/// `haircol <t> <on> <h> <s> <v> <tip> <th> <ts> <tv> <streak> [<lo> <loh> <los> <lov> <hl> <hlh> <hls> <hlv>]`
pub fn to_lines(spec: &Spec) -> String {
    let mut out = String::new();
    for line in payloads(spec) {
        out.push_str("haircol ");
        out.push_str(&line);
        out.push('\n');
    }
    out
}

pub fn payloads(spec: &Spec) -> impl Iterator<Item = String> + '_ {
    spec.iter().enumerate().filter_map(|(t, c)| {
        if *c == HairCol::default() {
            return None;
        }
        let mut line = format!("{t} {} {} {} {} {} {} {} {} {}", c.on as i32, c.h, c.s, c.v, c.tip as i32, c.th, c.ts, c.tv, c.streak);
        if c.lo || c.hl {
            use std::fmt::Write;
            let _ = write!(line, " {} {} {} {} {} {} {} {}", c.lo as i32, c.loh, c.los, c.lov, c.hl as i32, c.hlh, c.hls, c.hlv);
        }
        Some(line)
    })
}

/// Reads one `haircol` line into `spec`. None: not a haircol line; Some(false): ours but unreadable.
pub fn read_line(line: &str, spec: &mut Spec) -> Option<bool> {
    let rest = line.trim().strip_prefix("haircol ")?;
    let n: Vec<i32> = rest.split_whitespace().map_while(|x| x.parse().ok()).collect();
    if n.len() < 5 || !(0..TARGETS as i32).contains(&n[0]) {
        return Some(false);
    }
    let d = HairCol::default();
    let mut c = HairCol { on: n[1] == 1, h: n[2], s: n[3], v: n[4], ..d };
    if n.len() >= 9 {
        c.tip = n[5] == 1;
        c.th = n[6];
        c.ts = n[7];
        c.tv = n[8];
    }
    if n.len() >= 10 {
        c.streak = n[9];
    }
    if n.len() >= 14 {
        c.lo = n[10] == 1;
        c.loh = n[11];
        c.los = n[12];
        c.lov = n[13];
    }
    if n.len() >= 18 {
        c.hl = n[14] == 1;
        c.hlh = n[15];
        c.hls = n[16];
        c.hlv = n[17];
    }
    clamp(&mut c);
    spec[n[0] as usize] = c;
    Some(true)
}

/// The 4 x 4 stops of a set as the screen shows them (0..1): [strand kind][root .. tip][r g b].
/// Supports 4 zones: Root, Tips (gradient along each strand), Highlight (ramps 1 & 3), Lowlight (ramp 2).
pub fn stops(c: &HairCol) -> [[[f32; 3]; 4]; 4] {
    let root = rgb(c.h, c.s, c.v);
    let tip = if c.tip { rgb(c.th, c.ts, c.tv) } else { root };
    const LIFT: [f32; 4] = [0.0, 0.55, -0.45, 0.25];
    let k = c.streak.clamp(0, 100) as f32 / 100.0;
    let hl_col = rgb(c.hlh, c.hls, c.hlv);
    let lo_col = rgb(c.loh, c.los, c.lov);
    let blend = (0.45 + 0.55 * k).clamp(0.0, 1.0);
    let mut out = [[[0.0; 3]; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (st, px) in row.iter_mut().enumerate() {
            let w = st as f32 / 3.0;
            for ch in 0..3 {
                let x = root[ch] + (tip[ch] - root[ch]) * w;
                let x = match r {
                    1 if c.hl => x + (hl_col[ch] - x) * blend,
                    3 if c.hl => x + (hl_col[ch] - x) * (blend * 0.65),
                    2 if c.lo => x + (lo_col[ch] - x) * blend,
                    _ => {
                        let a = LIFT[r] * k;
                        if a >= 0.0 { x + (1.0 - x) * a * 0.6 } else { x * (1.0 + a) }
                    }
                };
                px[ch] = x.clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// R, G, B, 255 packed little end first.
pub fn pack(c: [f32; 3]) -> u32 {
    let mut px = 0xFF00_0000u32;
    for (ch, v) in c.iter().enumerate() {
        px |= ((v * 255.0 + 0.5).clamp(0.0, 255.0) as u32) << (ch * 8);
    }
    px
}

/// The title's own mixing for the 16 colours of a ramp (Modmee: title routine 0x1E74CB0 with a straight curve): stops
/// mixed in linear light (power 2.4), back to screen values, rounded to a byte. Returns the 16 colours and their mean.
pub fn bake_ramp(stops: &[[f32; 3]; 4]) -> ([u32; 16], u32) {
    let lin: Vec<[f32; 3]> = stops.iter().map(|s| s.map(|x| x.clamp(0.0, 1.0).powf(2.4))).collect();
    let mut px = [0u32; 16];
    let mut sum = [0.0f32; 3];
    for (i, p) in px.iter_mut().enumerate() {
        let v = i as f32 / 15.0;
        let (w0, w1, w2) = ((3.0 * v).clamp(0.0, 1.0), (3.0 * v - 1.0).clamp(0.0, 1.0), (3.0 * v - 2.0).clamp(0.0, 1.0));
        let mut out = [0.0; 3];
        for ch in 0..3 {
            let mut x = lin[0][ch] + (lin[1][ch] - lin[0][ch]) * w0;
            x += (lin[2][ch] - x) * w1;
            x += (lin[3][ch] - x) * w2;
            sum[ch] += x;
            out[ch] = x.powf(1.0 / 2.4);
        }
        *p = pack(out);
    }
    (px, pack(sum.map(|s| (s / 16.0).powf(1.0 / 2.4))))
}

// ------------------------------------------------------------------------------------------ config

/// Config `hair_colour = on|off` (default on).
pub fn parse_config(text: &str) -> bool {
    let mut on = true;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("");
        if let Some((k, v)) = line.split_once('=') {
            if k.trim().eq_ignore_ascii_case("hair_colour") {
                on = !matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false");
            }
        }
    }
    on
}

// ------------------------------------------------------------------------------------------ per lead

/// The two leads: 0 Jason, 1 Lucia.
pub const LEADS: usize = 2;
pub const JASON: usize = 0;
pub const LUCIA: usize = 1;
/// Jason's and Lucia's model keys (the same as `dll/src/target_logic.rs`).
pub const JASON_MODEL: u64 = 0xfbf1_dae4_1545_b75d;
pub const LUCIA_MODEL: u64 = 0x6b13_b6b4_3f95_9856;

pub fn lead_of_model(model: u64) -> Option<usize> {
    match model {
        JASON_MODEL => Some(JASON),
        LUCIA_MODEL => Some(LUCIA),
        _ => None,
    }
}

pub fn lead_name(lead: usize) -> &'static str {
    if lead == JASON {
        "Jason"
    } else {
        "Lucia"
    }
}

pub fn empty_spec() -> Spec {
    [HairCol::default(); TARGETS]
}

/// A spec that colours nothing (every target off) shows the title's own colours.
pub fn spec_any(spec: &Spec) -> bool {
    spec.iter().any(|c| c.on)
}

/// One lead's colours: `kept` is the look the menu edits (shown on the preview copy), `worn` what the lead's own ped
/// wears in the world (set by Wear).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeadLook {
    pub kept: Spec,
    pub worn: Spec,
}

impl Default for LeadLook {
    fn default() -> LeadLook {
        LeadLook { kept: empty_spec(), worn: empty_spec() }
    }
}

pub fn file_name(lead: usize) -> String {
    format!("villain-wear-haircol-{}.txt", lead_name(lead).to_ascii_lowercase())
}

/// The lead's file: `kept haircol ...` and `worn haircol ...` lines (only targets off the default).
pub fn lead_to_text(l: &LeadLook) -> String {
    let mut s = String::from("# Villain Wear hair colour (method: Modmee, KLVS and Z-ROX)\n");
    for (word, spec) in [("kept", &l.kept), ("worn", &l.worn)] {
        for line in to_lines(spec).lines() {
            s.push_str(&format!("{word} {line}\n"));
        }
    }
    s
}

/// Reads a lead's file; returns the look and how many lines were refused.
pub fn lead_from_text(text: &str) -> (LeadLook, usize) {
    let mut l = LeadLook::default();
    let mut bad = 0;
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let r = if let Some(rest) = t.strip_prefix("kept ") {
            read_line(rest, &mut l.kept)
        } else if let Some(rest) = t.strip_prefix("worn ") {
            read_line(rest, &mut l.worn)
        } else {
            None
        };
        if r != Some(true) {
            bad += 1;
        }
    }
    (l, bad)
}

// ------------------------------------------------------------------------------------------ shared UI / DLL state

pub struct HairShared {
    /// Config on and every game site matched (the DLL says so); false: the UI shows why (`reason`).
    pub enabled: bool,
    /// The title's colour tables are ready and checked.
    pub ready: bool,
    pub reason: String,
    /// The lead the preview copy is (published by the DLL); None: no copy of a lead stands.
    pub edit_lead: Option<usize>,
    pub leads: [LeadLook; LEADS],
    /// A colour tried on the preview copy and not kept yet: (lead, spec).
    pub trial: Option<(usize, Spec)>,
    /// Bumped by every change of `leads` (the DLL saves the files).
    pub rev: u64,
    /// The files were read (the UI redraws).
    pub loaded: bool,
}

static HAIR: std::sync::Mutex<HairShared> = std::sync::Mutex::new(HairShared {
    enabled: false,
    ready: false,
    reason: String::new(),
    edit_lead: None,
    leads: [LeadLook { kept: [DEFAULT_COL; TARGETS], worn: [DEFAULT_COL; TARGETS] }; LEADS],
    trial: None,
    rev: 0,
    loaded: false,
});

const DEFAULT_COL: HairCol = HairCol {
    on: false,
    h: 0,
    s: 85,
    v: 65,
    tip: false,
    th: 45,
    ts: 70,
    tv: 85,
    streak: 0,
    lo: false,
    loh: 270,
    los: 75,
    lov: 28,
    hl: false,
    hlh: 190,
    hls: 90,
    hlv: 95,
};

pub fn lock() -> std::sync::MutexGuard<'static, HairShared> {
    HAIR.lock().unwrap_or_else(|e| e.into_inner())
}

impl HairShared {
    /// What the panel shows for the edited lead: the trial, else the kept look.
    pub fn shown(&self) -> Option<Spec> {
        Some(self.wanted(true, self.edit_lead?))
    }

    /// The trial differs from the kept look (the panel's Keep button is live).
    pub fn has_trial(&self) -> bool {
        matches!((self.trial, self.edit_lead), (Some((tl, s)), Some(l)) if tl == l && s != self.leads[l].kept)
    }

    /// What a ped wears: the preview copy of a lead shows the trial (else the kept look); the lead's own ped in the
    /// world wears what Wear gave it.
    pub fn wanted(&self, copy: bool, lead: usize) -> Spec {
        if lead >= LEADS {
            return empty_spec();
        }
        if copy {
            match self.trial {
                Some((tl, s)) if tl == lead => s,
                _ => self.leads[lead].kept,
            }
        } else {
            self.leads[lead].worn
        }
    }
}

/// UI: target `t` of the edited lead tried in colour `c` (turned on). False: nothing to edit now.
pub fn ui_try(t: usize, mut c: HairCol) -> bool {
    let mut g = lock();
    let Some(l) = g.edit_lead.filter(|_| g.enabled && t < TARGETS) else { return false };
    let mut s = g.shown().unwrap_or_else(empty_spec);
    c.on = true;
    clamp(&mut c);
    s[t] = c;
    g.trial = Some((l, s));
    true
}

/// UI (Home, the Game colour chip): target `t` of the edited lead back to the title's own colour (tried, then kept
/// with Keep like any other choice).
pub fn ui_game_colour(t: usize) -> bool {
    let mut g = lock();
    let Some(l) = g.edit_lead.filter(|_| g.enabled && t < TARGETS) else { return false };
    let mut s = g.shown().unwrap_or_else(empty_spec);
    s[t].on = false;
    g.trial = Some((l, s));
    true
}

/// UI: the trial becomes the lead's kept look. False: nothing to keep.
pub fn ui_keep() -> bool {
    let mut g = lock();
    let Some((l, s)) = g.trial.take() else { return false };
    if l >= LEADS || g.leads[l].kept == s {
        return false;
    }
    g.leads[l].kept = s;
    g.rev += 1;
    true
}

/// The trial is dropped (the panel closed, Wear asked): the copy shows the kept look again.
pub fn ui_drop_trial() -> bool {
    lock().trial.take().is_some()
}

/// Wear: the lead's kept look becomes what their own ped wears. True when that changed anything.
pub fn commit_wear(lead: usize) -> bool {
    let mut g = lock();
    g.trial = None;
    if lead >= LEADS || g.leads[lead].worn == g.leads[lead].kept {
        return false;
    }
    g.leads[lead].worn = g.leads[lead].kept;
    g.rev += 1;
    true
}

// ------------------------------------------------------------------------------------------ the title's tables

/// Ramp table node (Modmee haircol_game.inc, read from the title's look-up 0x76A8F0 and its node allocation
/// 0x1E46C53): 0x110 bytes, key at +0, record at +0x10, next at +0x100.
pub const RAMP_NODE: usize = 0x110;
pub const RAMP_NEXT: usize = 0x100;
pub const RAMP_REC: usize = 0x10;
/// Set table node (look-up 0x874610, allocation 0x1E28B2E): 0x28 bytes, key at +0, record at +4, next at +0x20.
pub const SET_NODE: usize = 0x28;
pub const SET_NEXT: usize = 0x20;
pub const SET_REC: usize = 0x04;
/// Ramp record (0xF0): +0 name, +0x10 four stops (16 bytes each: r g b floats), +0x50 its curve (0x50 bytes), +0xA0
/// its average, +0xA4 the 16 baked colours (R G B 255).
pub const R_STOPS: usize = 0x10;
pub const R_CURVE: usize = 0x50;
pub const CURVE_LEN: usize = 0x50;
pub const R_AVG: usize = 0xA0;
pub const R_PX: usize = 0xA4;
/// Set record (0x18): +0 name, +4 four ramp names, +0x14 its average.
pub const S_RAMPS: usize = 0x04;
pub const S_AVG: usize = 0x14;
/// joaat("black_jet_000"): the title's own ramp the lay-out check bakes (four stops of 18, 18, 18).
pub const STOCK_RAMP: u32 = 0x2F94_D443;
/// The hair object's colour set name.
pub const HAIR_SET_NAME: usize = 0x1F0;

/// Our sets: 0 the preview copy, 1 Jason's own ped, 2 Lucia's own ped; per slot one set per target.
pub const SLOTS: usize = 3;
pub const SLOT_COPY: usize = 0;

pub fn slot_of(copy: bool, lead: usize) -> usize {
    if copy {
        SLOT_COPY
    } else {
        1 + lead.min(LEADS - 1)
    }
}

/// The names of one set of ours and its four ramps (fixed: entered once, never taken out, recoloured in place).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Names {
    pub ramps: [u32; 4],
    pub set: u32,
}

pub fn names(slot: usize, t: usize) -> Names {
    let j = crate::face::joaat;
    Names {
        ramps: [0, 1, 2, 3].map(|r| j(&format!("villainwear_haircol_{slot}_{t}_r{r}"))),
        set: j(&format!("villainwear_haircol_{slot}_{t}")),
    }
}

/// Every name of ours (a set name read on a hair object is ours when it is one of these).
pub fn all_set_names() -> Vec<u32> {
    (0..SLOTS).flat_map(|s| (0..TARGETS).map(move |t| names(s, t).set)).collect()
}

/// The title's look-up: bucket `key % n` (unsigned, n read at table+8).
pub fn bucket(key: u32, n: u32) -> usize {
    if n == 0 {
        0
    } else {
        (key % n) as usize
    }
}

/// A bucket array the title's look-up could be using: an aligned pointer and a sane bucket count.
pub fn table_ok(buckets: usize, n: u32) -> bool {
    buckets >= 0x10000 && buckets & 7 == 0 && (16..=0x10_0000).contains(&n)
}

/// Capacity check before a node of ours goes in (INFERRED: the u32 at table+0x10 is the entry count). Chains are
/// walked by the title's look-up every frame, so we never add to a table whose chains are already long, and we never
/// resize it (the title's own loader is the only one that lays a table out anew).
pub fn capacity_ok(count: u32, n: u32, ours_to_add: u32) -> bool {
    n >= 16 && u64::from(count) + u64::from(ours_to_add) <= u64::from(n) * 4
}

fn put(img: &mut [u8], at: usize, v: u32) {
    img[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// The ramp node of ours for these four stops (`next` left 0: written before the node goes in) and its average.
pub fn ramp_node_image(name: u32, stops: &[[f32; 3]; 4], curve: &[u8; CURVE_LEN]) -> ([u8; RAMP_NODE], u32) {
    let mut img = [0u8; RAMP_NODE];
    put(&mut img, 0, name);
    let rec = RAMP_REC;
    put(&mut img, rec, name);
    for (s, st) in stops.iter().enumerate() {
        for (ch, v) in st.iter().enumerate() {
            put(&mut img, rec + R_STOPS + s * 0x10 + ch * 4, v.to_bits());
        }
    }
    img[rec + R_CURVE..rec + R_CURVE + CURVE_LEN].copy_from_slice(curve);
    let (px, avg) = bake_ramp(stops);
    put(&mut img, rec + R_AVG, avg);
    for (i, p) in px.iter().enumerate() {
        put(&mut img, rec + R_PX + i * 4, *p);
    }
    (img, avg)
}

/// The four ramps' averages as one colour (mixed in linear light).
pub fn set_avg(avg: &[u32; 4]) -> u32 {
    let mut a = [0.0f32; 3];
    for (ch, out) in a.iter_mut().enumerate() {
        let sum: f32 = avg.iter().map(|x| (((x >> (ch * 8)) & 0xFF) as f32 / 255.0).powf(2.4)).sum();
        *out = (sum / 4.0).powf(1.0 / 2.4);
    }
    pack(a)
}

pub fn set_node_image(n: &Names, avg: u32) -> [u8; SET_NODE] {
    let mut img = [0u8; SET_NODE];
    put(&mut img, 0, n.set);
    put(&mut img, SET_REC, n.set);
    for (r, name) in n.ramps.iter().enumerate() {
        put(&mut img, SET_REC + S_RAMPS + r * 4, *name);
    }
    put(&mut img, SET_REC + S_AVG, avg);
    img
}

/// Everything one colour writes: the four ramp nodes and the set node.
pub fn colour_images(n: &Names, c: &HairCol, curve: &[u8; CURVE_LEN]) -> ([[u8; RAMP_NODE]; 4], [u8; SET_NODE]) {
    let st = stops(c);
    let mut ramps = [[0u8; RAMP_NODE]; 4];
    let mut avg = [0u32; 4];
    for r in 0..4 {
        let (img, a) = ramp_node_image(n.ramps[r], &st[r], curve);
        ramps[r] = img;
        avg[r] = a;
    }
    (ramps, set_node_image(n, set_avg(&avg)))
}

/// The lay-out check (Modmee hc_init): the title's own black ramp, baked our way, gives the title's own 16 colours
/// (within one step per channel). `stops` as read (r g b w per stop), `px` its baked colours.
pub fn stock_matches(stops: &[[f32; 4]; 4], px: &[u32; 16]) -> bool {
    let s3: [[f32; 3]; 4] = stops.map(|s| [s[0], s[1], s[2]]);
    if !(s3[0][0].is_finite() && s3[0][0] > 0.02 && s3[0][0] < 0.2) {
        return false;
    }
    let (mine, _) = bake_ramp(&s3);
    px.iter().zip(mine.iter()).all(|(a, b)| a >> 24 == 0xFF && (0..3).all(|ch| (((a >> (ch * 8)) & 0xFF) as i32 - ((b >> (ch * 8)) & 0xFF) as i32).abs() <= 1))
}

/// The places (slots of a look, the piece's +0x1C) whose strand hair a target colours (Modmee hc_target_of):
/// 0 the hair of the head, 1 beard, eyebrows and chest hair. Fur and eyelashes keep the title's colours.
pub fn target_of_place(place: u32) -> Option<usize> {
    match place {
        0x864B_03AE | 0x5438_003C | 0x83BC_550A => Some(0),
        0x44D2_709F | 0x129C_4311 | 0x1A19_EE85 | 0x5A0F_0F72 | 0xF693_CF81 | 0x670E_0AE9 | 0x435C_1AA9 | 0x9B1A_6338 | 0x01FE_84EE | 0xBD42_380E | 0xC946_9A2B
        | 0x7751_84B7 => Some(1),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------ flicker guard

/// The title's name back on ONE hair that had ours more than this many times within `FIGHT_MS` is a fight, not a new
/// look (Modmee: 24 in 2 s); the colour rests then.
pub const FIGHT: u32 = 24;
pub const FIGHT_MS: u64 = 2_000;
/// Over all hair: more than this many writes of ours within `FIGHT_MS` is a fight too.
pub const FIGHT_WRITES: u32 = 400;
/// A fight rests the colours this long; the third fight turns them off for the title's run.
pub const REST_MS: u64 = 30_000;
pub const FIGHTS_MAX: u32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Back {
    pub count: u32,
    pub since: u64,
}

impl Back {
    /// The title's own name came back on this hair at `now`. True: a fight.
    pub fn again(&mut self, now: u64) -> bool {
        if self.count == 0 || now.saturating_sub(self.since) > FIGHT_MS {
            self.count = 0;
            self.since = now;
        }
        self.count += 1;
        self.count > FIGHT
    }
}
