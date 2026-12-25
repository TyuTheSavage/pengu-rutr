//! Pure logic of the native call tracer (native_trace.rs, findings/DH-native-trace.md): config, the native table and
//! the set to hook, the handler checks (prologue decode, embedded-hash stub), argument / return formatting, the
//! per-native dedupe and rate limit. No Windows calls: host-tested in dll/probe-pure.
//!
//! Sources (read, not guessed): handler RVAs and hashes from VISE 0.4.0 `profiles/natives.1.0.2.1.json` (MIT,
//! github.com/letilav0/VISE); the handler shape (`cmp dword [rcx+10h], 0; js` to a block holding the hash as a
//! `mov r64, imm64`) from VISE 0.4.0 core_dll.cpp `extract_gta6_native_hash_from_stub`; the call context
//! (`args*`, `result*`, `i32 arg_count` at +0x10) from VISE ped_spawn.cpp `GameNativeCallCtx`; signatures from VISE
//! 0.4.0 docs natives-verified-1.0.2.1.md and docs/re-deep, re-shards (cells of 8 bytes; entity and vector = 2 cells);
//! ScriptedAnimParams layout from docs/re-deep/ped-flags-anims-tasks-1.0.2.1.md s5.2. Every prologue and stub of
//! the table was checked against game_scarlett_master.exe 1.0.2.1 on disk (56 of 56, 2026-12-11).

/// One native the tracer knows without the map file: hash, canonical name, handler RVA (build 1.0.2.1), signature
/// (`""` = unknown: generic formatting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known {
    pub hash: u64,
    pub name: &'static str,
    pub rva: u32,
    pub sig: &'static str,
}

const fn k(hash: u64, name: &'static str, rva: u32, sig: &'static str) -> Known {
    Known { hash, name, rva, sig }
}

/// The default set, from VISE 0.4.0's native map (every entry matching DEFAULT_SET). Signatures where VISE's docs
/// give one. `anim` = pointer to a 0x90-byte ScriptedAnimParams; `str` = pointer that may be a C string.
pub const KNOWN: &[Known] = &[
    k(0x6E60C14FB1196778, "ANIMSCENE::CREATE_ANIM_SCENE", 0x04BF3120, "u32,u64,u32,b,b->u64"),
    k(0x44F20B4EC549384F, "ANIMSCENE::IS_ENTITY_PLAYING_ANIM_SCENE", 0x03C0E450, "h,u32,v3->b"),
    k(0x873F10C9063A3585, "ANIMSCENE::TAKE_OWNERSHIP_OF_ANIM_SCENE", 0x04BF9C50, "i32->u64"),
    k(0xEE566962A01B2640, "ANIMSCENE::_CAN_CREATE_ANIM_SCENE", 0x04BF2660, "u32->b"),
    k(0x9537FF710F2109A1, "ANIMSCENE::_FIND_SCENE_FOR_ENTITY", 0x04BF3A70, "h->u64"),
    k(0x900CAA52D9109732, "ANIMSCENE::_IS_ANIM_SCENE_REGISTERED", 0x04BF52F0, "u32->b"),
    k(0x5729033625EDA6F2, "ANIMSCENE::_IS_CUTSCENE_PLAYING", 0x04BF56C0, ""),
    k(0x5856A33AB305C4EB, "ANIMSCENE::_REGISTER_ANIM_SCENE_BY_NAME", 0x04BF79F0, "u32,str->"),
    k(0x9AA2150E664D5D1C, "ANIMSCENE::_SET_BREAKOUT_ARCHETYPE", 0x04BD5D90, ""),
    k(0x904F5A6D023F2080, "CAMERA::ATTACH_CAM_TO_ENTITY", 0x03CCD8E0, "i32,h,v3,b->"),
    k(0xB3FCDB35203E1B5B, "CAMERA::ATTACH_CAM_TO_PED_BONE", 0x03CCD950, "i32,h,i32,v3,b->"),
    k(0x15B993B9A8320786, "CAMERA::CREATE_CAMERA", 0x03CCFE80, "u32,b->i32"),
    k(0xD81D29F467466460, "CAMERA::CREATE_CAMERA_WITH_PARAMS", 0x03CCFEE0, "u32,v3,v3,f32,b,i32->i32"),
    k(0xE3C5BF3D6B74C6CB, "CAMERA::POINT_CAM_AT_COORD", 0x03CD5500, "i32,v3->"),
    k(0xF8B2C59E03D79819, "CAMERA::POINT_CAM_AT_ENTITY", 0x03CD5560, "i32,h,v3,b->"),
    k(0x631C84D85C0A271F, "CAMERA::POINT_CAM_AT_PED_BONE", 0x03CD55D0, "i32,h,i32,v3,b->"),
    k(0x1B6BD1B0CCD7EE98, "CAMERA::RENDER_SCRIPT_CAMS", 0x03CD5EE0, "b,b,i32,b,b,i32->"),
    k(0x9EC7FF3778D6A435, "CAMERA::SET_CAM_ACTIVE", 0x03CD64A0, "i32,b->"),
    k(0x783E537074EA51D6, "CAMERA::SET_CAM_ACTIVE_WITH_INTERP", 0x03CD6440, "i32,i32,i32,i32,i32->"),
    k(0x611B6219061182BE, "CAMERA::SET_CAM_COORD", 0x03CD6540, "i32,v3,b->"),
    k(0x77262BD6D89991A6, "CAMERA::SET_CAM_FOV", 0x03CD6640, "i32,f32->"),
    k(0x47C2B2F55B844000, "CAMERA::SET_CAM_PARAMS", 0x03CD6730, "i32,v3,v3,f32,i32,i32,i32,i32,b,b->"),
    k(0xF52878E69C20597E, "CAMERA::SET_CAM_ROT", 0x03CD67E0, "i32,v3,i32,b->"),
    k(0x15235934F23A5F99, "CAMERA::_CREATE_CAMERA_DATA_REQUEST", 0x03212B70, "->u64"),
    k(0x4E5018D56E5FBB01, "CAMERA::_CREATE_CUSTOM_CAMERA_REQUEST", 0x03212AD0, "->u64"),
    k(0x78F783259F24AAFF, "CAMERA::_CREATE_GAMEPLAY_HINT", 0x03212BC0, "->u64"),
    k(0x1A708DE222F483A5, "CAMERA::_IS_CAMERA_DATA_DICT_LOADED", 0x03CD3C60, "u32->b"),
    k(0x389BC6BE95B2DDB0, "CAMERA::_LOAD_CAMERA_DATA_DICT", 0x03CD4C30, "u32->"),
    k(0x6C6C9CD486741BC3, "CAMERA::_UNLOAD_CAMERA_DATA_DICT", 0x03CD9B40, "u32->"),
    k(0xF9F5FD94F97BC258, "ENTITY::SET_ENTITY_COORDS", 0x03C13760, "h,v3,b,b,b,b,f32->"),
    k(0x53E25C7ADC65CCAE, "ENTITY::SET_ENTITY_COORDS_NO_OFFSET", 0x03C136D0, "h,v3,b,b,b,f32->"),
    k(0xBA3B9AE430D463F9, "ENTITY::SET_ENTITY_HEADING", 0x03C13B80, "h,f32->"),
    k(0x79216EA6879A6E26, "ENTITY::STOP_ENTITY_ANIM", 0x03C17410, ""),
    k(0x41ED1695DFC41002, "ENTITY::_SET_ENTITY_COORDS_AND_HEADING", 0x03C13640, "h,v3,f32,b,b,f32->"),
    k(0xA3DF0FC3F6E71CA9, "ENTITY::_SET_ENTITY_COORDS_AND_HEADING_NO_OFFSET", 0x03C135B0, ""),
    k(0xDF6B189FEBC2F881, "GRAPHICS::_SET_TIMECYCLE_MODIFIER_BY_HASH", 0x03C16530, "u32->"),
    k(0xD69755B93B2427DE, "ITEMDATABASE::_ITEMDATABASE_GET_ITEM_SHOP_COST", 0x03E8DA70, ""),
    k(0xF84A314BE7F31CCE, "ITEMDATABASE::_ITEMDATABASE_GET_ITEM_SHOP_MODIFIER_INFO", 0x03E8DAE0, ""),
    k(0x007D089A5F4A8CBA, "ITEMDATABASE::_ITEMDATABASE_GET_ITEM_SHOP_OVERRIDES_COUNT", 0x03E8DBA0, ""),
    k(0xF1F90ECDD790EABF, "ITEMDATABASE::_ITEMDATABASE_GET_ITEM_SHOP_OVERRIDE_INFO", 0x03E8DB40, ""),
    k(0x1AA4540B8F029320, "MISC::_ON_SHOP_MENU_TOGGLED", 0x03E8E790, ""),
    k(0x68679A54F36E038F, "MISC::_SET_ALL_SELL_SHOP_HASHES", 0x04462030, ""),
    k(0x4A08B8D89855593D, "MISC::_TELEMETRY_SHOP_ENTRY", 0x044CAFC0, ""),
    k(0xD7E9B1D714DD08B9, "MISC::_TELEMETRY_SHOP_EXIT", 0x044CB020, ""),
    k(0xC6FD3C19A4EC27C8, "MISC::_TELEMETRY_SHOP_ITEM_EQUIPPED", 0x044CB060, ""),
    k(0x7880016D630AF556, "MISC::_TELEMETRY_SHOP_TV_TOGGLED", 0x044CB0C0, ""),
    k(0xEF80ED90D5803629, "MISC::_TELEMETRY_SHOP_WARDROBE_CHANGE", 0x044CB120, ""),
    k(0xF280EAF2AC80BB34, "STREAMING::DOES_ANIM_DICT_EXIST", 0x04468BB0, "u32->b"),
    k(0xFF64BF35D8009017, "STREAMING::HAS_ANIM_DICT_LOADED", 0x04469400, "u32->b"),
    k(0xAC5CC2B9B89CEBAF, "STREAMING::REMOVE_ANIM_DICT", 0x04469C50, "u32->"),
    k(0xCDE06B4B579D5D52, "STREAMING::REQUEST_ANIM_DICT", 0x04469DE0, "u32->"),
    k(0xB818030E885E113A, "TASK::PLAY_ENTITY_SCRIPTED_ANIM", 0x044C15B0, "h,anim->"),
    k(0xF9BD99BB3DCD64FD, "TASK::TASK_ENTER_ANIM_SCENE", 0x044C4C90, "h,u64->u64"),
    k(0xEDF4BCCE7422ED10, "VEHICLE::_GET_SHOP_TYPES_FOR_MOD_ITEM", 0x04A85CC0, ""),
    k(0xE9DBC6AEE3CA9477, "VEHICLE::_GET_SHOP_TYPES_FOR_VEHICLE_ITEM", 0x04A85D10, ""),
    k(0xF8E8A410C61F68B1, "VEHICLE::_GET_SHOP_VEHICLE_PRESETS", 0x04A85D60, ""),
];

/// What is hooked when `native_trace_set` does not say otherwise. Names (`NS::NAME` or `NAME`), `*` globs, or hex
/// hashes. TASK_PLAY_ANIM / TASK_PLAY_ANIM_ADVANCED are removed in this build (VISE re-deep s5: replaced by
/// PLAY_ENTITY_SCRIPTED_ANIM); they stay listed so the log says so (`native_trace_missing`).
pub const DEFAULT_SET: &[&str] = &[
    "STREAMING::*ANIM_DICT*",
    "TASK::TASK_PLAY_ANIM*",
    "TASK::PLAY_ENTITY_SCRIPTED_ANIM",
    "ENTITY::STOP_ENTITY_ANIM",
    "*ANIM_SCENE*",
    "ANIMSCENE::*",
    "CAMERA::*CAMERA_DATA*",
    "CAMERA::_CREATE_CUSTOM_CAMERA_REQUEST",
    "CAMERA::_CREATE_GAMEPLAY_HINT",
    "CAMERA::CREATE_CAM*",
    "CAMERA::SET_CAM_COORD",
    "CAMERA::SET_CAM_ROT",
    "CAMERA::SET_CAM_FOV",
    "CAMERA::SET_CAM_PARAMS",
    "CAMERA::SET_CAM_ACTIVE*",
    "CAMERA::POINT_CAM_AT*",
    "CAMERA::ATTACH_CAM_TO*",
    "CAMERA::RENDER_SCRIPT_CAMS",
    "ENTITY::SET_ENTITY_HEADING",
    "ENTITY::SET_ENTITY_COORDS",
    "ENTITY::SET_ENTITY_COORDS_NO_OFFSET",
    "ENTITY::_SET_ENTITY_COORDS_AND_HEADING",
    "ENTITY::_SET_ENTITY_COORDS_AND_HEADING_NO_OFFSET",
    "GRAPHICS::_SET_TIMECYCLE_MODIFIER_BY_HASH",
    "*SHOP*",
    "*TATTOO*",
    "*NAIL*",
];

/// At most this many handlers are hooked (a wide glob is cut here, and the cut is logged).
pub const MAX_HOOKS: usize = 128;
pub const DEFAULT_RATE: u32 = 20;
/// The VISE map file, relative to the folder of our DLL (VISE's `bin/profiles`).
pub const MAP_FILE: &str = "profiles/natives.1.0.2.1.json";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub on: bool,
    /// Final spec list (defaults, plus / minus / replaced by `native_trace_set`).
    pub set: Vec<String>,
    /// Lines per second per native at most.
    pub rate: u32,
}

fn is_on(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "on" | "1" | "yes" | "true")
}

/// `native_trace = on|off` (default off); `native_trace_set = A, B` adds to the default set, `= only: A, B` replaces
/// it, an item `-A` takes A out (by exact spec text or by any name it would match); `native_trace_rate = 1..1000`
/// (default 20). Last line wins for `native_trace` and the rate; `native_trace_set` lines apply in order.
pub fn parse_config(text: &str) -> (Config, Vec<String>) {
    let mut cfg = Config { on: false, set: DEFAULT_SET.iter().map(|s| s.to_string()).collect(), rate: DEFAULT_RATE };
    let mut warns = Vec::new();
    for line in text.lines() {
        let line = line.split(['#', ';']).next().unwrap_or("");
        let Some((k, v)) = line.split_once('=') else { continue };
        match k.trim().to_ascii_lowercase().as_str() {
            "native_trace" => cfg.on = is_on(v),
            "native_trace_rate" => match v.trim().parse::<u32>() {
                Ok(n) if (1..=1000).contains(&n) => cfg.rate = n,
                _ => warns.push(format!("native_trace_rate = {} not 1..1000; kept {}", v.trim(), cfg.rate)),
            },
            "native_trace_set" => {
                let mut v = v.trim();
                if let Some(rest) = v.strip_prefix("only:").or_else(|| v.strip_prefix("ONLY:")) {
                    cfg.set.clear();
                    v = rest;
                }
                for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if let Some(gone) = item.strip_prefix('-') {
                        let gone = gone.trim();
                        let before = cfg.set.len();
                        cfg.set.retain(|s| !s.eq_ignore_ascii_case(gone));
                        if cfg.set.len() == before {
                            // not a spec of its own: kept as a removal, applied by `select`
                            cfg.set.push(format!("-{gone}"));
                        }
                    } else if !cfg.set.iter().any(|s| s.eq_ignore_ascii_case(item)) {
                        cfg.set.push(item.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    (cfg, warns)
}

/// One native of the VISE map (or of [`KNOWN`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapEntry {
    pub hash: u64,
    pub name: String,
    pub rva: u32,
}

fn hex_u64(s: &str) -> Option<u64> {
    let s = s.trim();
    let h = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    u64::from_str_radix(h, 16).ok()
}

/// The string value of `"key": "value"` inside `obj` (VISE's map has only flat string fields).
fn field<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let at = obj.find(&format!("\"{key}\""))?;
    let rest = &obj[at + key.len() + 2..];
    let rest = rest.trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
    Some(&rest[..rest.find('"')?])
}

/// Entries of a VISE `vise.native_map.v1` file that have hash, name and rva. Anything else is skipped.
pub fn parse_map(text: &str) -> Vec<MapEntry> {
    let Some(start) = text.find("\"natives\"") else { return Vec::new() };
    let mut out = Vec::new();
    for chunk in text[start..].split('{').skip(1) {
        let obj = chunk.split('}').next().unwrap_or("");
        let (Some(h), Some(n), Some(r)) = (field(obj, "hash"), field(obj, "name"), field(obj, "rva")) else { continue };
        let (Some(hash), Some(rva)) = (hex_u64(h), hex_u64(r)) else { continue };
        if hash == 0 || n.is_empty() || rva == 0 || rva > u64::from(u32::MAX) {
            continue;
        }
        out.push(MapEntry { hash, name: n.to_string(), rva: rva as u32 });
    }
    out
}

/// `*` glob, ASCII case-insensitive.
pub fn glob(pat: &str, s: &str) -> bool {
    let (p, s) = (pat.to_ascii_uppercase(), s.to_ascii_uppercase());
    let parts: Vec<&str> = p.split('*').collect();
    if parts.len() == 1 {
        return p == s;
    }
    let mut rest = s.as_str();
    for (i, part) in parts.iter().enumerate() {
        if i == 0 {
            let Some(r) = rest.strip_prefix(part) else { return false };
            rest = r;
        } else if i == parts.len() - 1 {
            return rest.ends_with(part);
        } else {
            let Some(at) = rest.find(part) else { return false };
            rest = &rest[at + part.len()..];
        }
    }
    true
}

/// Whether one spec item (name with or without namespace, glob, or hex hash) names this native.
pub fn spec_matches(spec: &str, name: &str, hash: u64) -> bool {
    let spec = spec.trim();
    if let Some(h) = hex_u64(spec) {
        return h == hash;
    }
    let short = name.rsplit("::").next().unwrap_or(name);
    if spec.contains("::") {
        glob(spec, name)
    } else {
        glob(spec, short)
    }
}

/// The natives to hook, in table order (KNOWN first, then the map's others), at most [`MAX_HOOKS`]; and the spec
/// items that named nothing (exact names absent from this build, e.g. TASK_PLAY_ANIM). `cut` = how many matched past
/// the cap.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Selection {
    pub chosen: Vec<MapEntry>,
    pub unmatched: Vec<String>,
    pub cut: usize,
}

pub fn select(spec: &[String], map: &[MapEntry]) -> Selection {
    let mut all: Vec<MapEntry> = KNOWN.iter().map(|k| MapEntry { hash: k.hash, name: k.name.to_string(), rva: k.rva }).collect();
    for m in map {
        if !all.iter().any(|a| a.hash == m.hash) {
            all.push(m.clone());
        }
    }
    let (minus, plus): (Vec<&String>, Vec<&String>) = spec.iter().partition(|s| s.starts_with('-'));
    let mut sel = Selection::default();
    for s in &plus {
        if !all.iter().any(|e| spec_matches(s, &e.name, e.hash)) {
            sel.unmatched.push(s.to_string());
        }
    }
    for e in all {
        let wanted = plus.iter().any(|s| spec_matches(s, &e.name, e.hash));
        let removed = minus.iter().any(|s| spec_matches(&s[1..], &e.name, e.hash));
        if wanted && !removed {
            if sel.chosen.len() < MAX_HOOKS {
                sel.chosen.push(e);
            } else {
                sel.cut += 1;
            }
        }
    }
    sel
}

/// Signature of a native (from [`KNOWN`]): for `""` nothing.
pub fn sig_of(hash: u64) -> &'static str {
    KNOWN.iter().find(|k| k.hash == hash).map(|k| k.sig).unwrap_or("")
}

// ------------------------------------------------------------------ handler checks

/// Length of the whole, position-independent instructions at the start of a handler that cover at least 5 bytes (a
/// `jmp rel32`), or `None` if an instruction is not one this decoder knows. Known: `push r64` (50-57, 41 50-57),
/// `sub rsp, imm8/imm32` (48 83 EC ib, 48 81 EC id), `mov r64, r64` (48/49/4C/4D 89/8B with mod 11), `mov [rsp+d8],
/// r64` (48/4C 89 xx 24 d8 with mod 01 rm 100), `cmp dword [rcx+10h], 0` (83 79 10 00). The 1.0.2.1 handlers all
/// start with pushes and a sub (checked on disk). Anything relative (jcc, call, rip-relative lea) refuses.
pub fn prologue_len(code: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < 5 {
        let b = code.get(i..)?;
        let n = match b {
            [0x50..=0x57, ..] => 1,
            [0x41, 0x50..=0x57, ..] => 2,
            [0x48, 0x83, 0xEC, _, ..] => 4,
            [0x48, 0x81, 0xEC, _, _, _, _, ..] => 7,
            [0x48 | 0x49 | 0x4C | 0x4D, 0x89 | 0x8B, m, ..] if m >> 6 == 3 => 3,
            [0x48 | 0x4C, 0x89, m, 0x24, _, ..] if m >> 6 == 1 && m & 7 == 4 => 5,
            [0x83, 0x79, 0x10, 0x00, ..] => 4,
            _ => return None,
        };
        i += n;
    }
    Some(i)
}

/// Address of the block a handler jumps to for `arg_count < 0` (VISE: `cmp dword [rcx+10h], 0` within the first 64
/// bytes, then `js rel8` / `js rel32` within 12 bytes). `code` = the handler's first bytes (80 are enough).
pub fn js_target(code: &[u8], entry: u64) -> Option<u64> {
    let lim = code.len().min(64);
    let cmp = (0..lim.saturating_sub(3)).find(|&i| code[i..i + 4] == [0x83, 0x79, 0x10, 0x00])? + 4;
    let jl = code.len().min(80);
    for i in cmp..(cmp + 12) {
        if i + 2 > jl {
            break;
        }
        if code[i] == 0x78 {
            return Some(entry.wrapping_add((i + 2) as u64).wrapping_add(code[i + 1] as i8 as i64 as u64));
        }
        if i + 6 <= jl && code[i] == 0x0F && code[i + 1] == 0x88 {
            let rel = i32::from_le_bytes([code[i + 2], code[i + 3], code[i + 4], code[i + 5]]);
            return Some(entry.wrapping_add((i + 6) as u64).wrapping_add(rel as i64 as u64));
        }
    }
    None
}

/// Whether the jump block (its first 24 bytes) loads `hash` with `mov r64, imm64` (48/49 B8..BF).
pub fn block_has_hash(block: &[u8], hash: u64) -> bool {
    block.windows(10).any(|w| (w[0] == 0x48 || w[0] == 0x49) && (0xB8..=0xBF).contains(&w[1]) && u64::from_le_bytes(w[2..10].try_into().unwrap()) == hash)
}

// ------------------------------------------------------------------ formatting

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    H,
    V3,
    F32,
    I32,
    U32,
    U64,
    B,
    Str,
    Anim,
}

impl Ty {
    pub fn cells(self) -> usize {
        match self {
            Ty::H | Ty::V3 => 2,
            _ => 1,
        }
    }
    fn parse(s: &str) -> Option<Ty> {
        Some(match s.trim() {
            "h" => Ty::H,
            "v3" => Ty::V3,
            "f32" => Ty::F32,
            "i32" => Ty::I32,
            "u32" => Ty::U32,
            "u64" => Ty::U64,
            "b" => Ty::B,
            "str" => Ty::Str,
            "anim" => Ty::Anim,
            _ => return None,
        })
    }
}

/// `"h,v3,f32->u64"` into argument types and return type (`None` = void). `None` for `""` or a bad signature.
pub fn parse_sig(sig: &str) -> Option<(Vec<Ty>, Option<Ty>)> {
    let (a, r) = sig.split_once("->")?;
    let args = if a.trim().is_empty() { Vec::new() } else { a.split(',').map(Ty::parse).collect::<Option<Vec<_>>>()? };
    let ret = if r.trim().is_empty() { None } else { Some(Ty::parse(r)?) };
    Some((args, ret))
}

/// A float as short text: up to 4 decimals, trailing zeros cut (`1.5`, `-0.25`, `100`), `nan` / `inf`.
pub fn fmt_f32(v: f32) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.to_string() }
}

/// Whether 32 bits look like a float a script would pass (finite, 0.001 <= |v| <= 100000). Hashes and small ints do
/// not (they decode to huge or denormal values).
pub fn plausible_f32(bits: u32) -> bool {
    let v = f32::from_bits(bits);
    v.is_finite() && (1e-3..=1e5).contains(&v.abs())
}

fn lo(c: u64) -> u32 {
    c as u32
}
fn hi(c: u64) -> u32 {
    (c >> 32) as u32
}
fn f(c: u32) -> String {
    fmt_f32(f32::from_bits(c))
}

/// Whether a cell may be a pointer worth reading as a string (canonical user address).
pub fn pointer_like(c: u64) -> bool {
    (0x1_0000..0x7FFF_FFFF_0000).contains(&c)
}

/// A C string at the start of `bytes`: 2..=64 printable ASCII bytes then NUL. Characters the log line cannot hold
/// (space, `=`, `;`, `,`, quote) become `_`.
pub fn c_string(bytes: &[u8]) -> Option<String> {
    let end = bytes.iter().position(|&b| b == 0)?;
    if !(2..=64).contains(&end) || !bytes[..end].iter().all(|b| (0x21..0x7F).contains(b) || *b == b' ') {
        return None;
    }
    Some(bytes[..end].iter().map(|&b| if matches!(b, b' ' | b'=' | b';' | b',' | b'"') { '_' } else { b as char }).collect())
}

/// One cell without a type: `0` / hex, with `~x` (float) or `~x,y` (two packed floats) when the bits look like
/// floats, or `s:text` when `string` found a C string there.
pub fn fmt_generic(c: u64, string: &dyn Fn(u64) -> Option<String>) -> String {
    if c == 0 {
        return "0".into();
    }
    if pointer_like(c) && !plausible_f32(lo(c)) {
        if let Some(s) = string(c) {
            return format!("s:{s}");
        }
    }
    let mut out = format!("0x{c:x}");
    match (plausible_f32(lo(c)), hi(c)) {
        (true, 0) => out += &format!("~{}", f(lo(c))),
        (true, h) if plausible_f32(h) || h == 0x8000_0000 => out += &format!("~{},{}", f(lo(c)), f(h)),
        _ => {}
    }
    out
}

/// One typed value from `cells` (which hold at least `t.cells()`).
pub fn fmt_typed(t: Ty, cells: &[u64], string: &dyn Fn(u64) -> Option<String>) -> String {
    let c = cells[0];
    match t {
        Ty::H => format!("h:0x{:x}:0x{:x}", c, cells[1]),
        Ty::V3 => format!("({},{},{})", f(lo(c)), f(hi(c)), f(lo(cells[1]))),
        Ty::F32 => f(lo(c)),
        Ty::I32 => (lo(c) as i32).to_string(),
        Ty::U32 => format!("0x{:08x}", lo(c)),
        Ty::U64 => format!("0x{c:x}"),
        Ty::B => u8::from(lo(c) != 0).to_string(),
        Ty::Str => match (c != 0).then(|| string(c)).flatten() {
            Some(s) => format!("s:{s}"),
            None => format!("0x{c:x}"),
        },
        Ty::Anim => format!("p:0x{c:x}"),
    }
}

/// The arguments as one log value, `;` between arguments. With a signature its types; cells past it (or all cells
/// without one) generic. Too few cells for the signature: what is there, then `?`.
pub fn fmt_args(sig: Option<&[Ty]>, cells: &[u64], string: &dyn Fn(u64) -> Option<String>) -> String {
    let mut parts = Vec::new();
    let mut i = 0;
    if let Some(sig) = sig {
        for &t in sig {
            if i + t.cells() > cells.len() {
                parts.push("?".to_string());
                i = cells.len();
                break;
            }
            parts.push(fmt_typed(t, &cells[i..], string));
            i += t.cells();
        }
    }
    for &c in &cells[i.min(cells.len())..] {
        parts.push(fmt_generic(c, string));
    }
    if parts.is_empty() { "-".into() } else { parts.join(";") }
}

/// The return value: by its type (`None` with a known signature = void, nothing to log), else generic of cell 0.
pub fn fmt_ret(sig: Option<&(Vec<Ty>, Option<Ty>)>, ret: &[u64; 4], string: &dyn Fn(u64) -> Option<String>) -> Option<String> {
    match sig {
        Some((_, None)) => None,
        Some((_, Some(t))) => Some(fmt_typed(*t, ret, string)),
        None => Some(fmt_generic(ret[0], string)),
    }
}

/// ScriptedAnimParams (0x90 bytes, VISE re-deep s5.2) as one log value.
pub fn fmt_anim_params(b: &[u8]) -> Option<String> {
    if b.len() < 0x90 {
        return None;
    }
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let fl = |o: usize| fmt_f32(f32::from_bits(u32_at(o)));
    Some(format!(
        "dict:0x{:08x},clip:0x{:08x},blend_in:{},blend_out:{},rate:{},dur:{},phase:{},weight:{},flags:0x{:x},flags2:0x{:x},ik:0x{:x},pos:({}/{}/{}),rot:({}/{}/{}),filter:0x{:x},flag:{}",
        u32_at(0x08), u32_at(0x0C), fl(0x10), fl(0x14), fl(0x18), u32_at(0x1C) as i32, fl(0x20), fl(0x24),
        u64_at(0x38), u64_at(0x40), u64_at(0x48), fl(0x58), fl(0x5C), fl(0x60), fl(0x68), fl(0x6C), fl(0x70), u64_at(0x7C), b[0x88]
    ))
}

// ------------------------------------------------------------------ filter, dedupe, rate

/// Whether the caller's return address lies in the title's image (a game script's call through the script VM). Calls
/// from VISE (its native trampoline, plugins, our DLL through VISE) return into vise_core.dll: not traced.
pub fn from_game(ret: usize, base: usize, size: usize) -> bool {
    base != 0 && ret >= base && ret < base.saturating_add(size)
}

/// FNV-1a over the call's arguments, return cells and script thread (dedupe key).
pub fn call_key(cells: &[u64], ret: &[u64; 4], tid: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    eat(cells.len() as u64);
    cells.iter().for_each(|&c| eat(c));
    ret.iter().for_each(|&c| eat(c));
    eat(u64::from(tid));
    h
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Log it; `rep` identical calls and `dropped` rate-limited calls came since the last line of this native.
    Emit { rep: u32, dropped: u32 },
    /// The same call as the last one logged for this native.
    Repeat,
    /// Over the rate for this second.
    Drop,
}

/// Per-native dedupe and rate limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gate {
    last: Option<u64>,
    rep: u32,
    dropped: u32,
    win_start: u64,
    in_win: u32,
}

impl Gate {
    pub const fn new() -> Gate {
        Gate { last: None, rep: 0, dropped: 0, win_start: 0, in_win: 0 }
    }

    pub fn check(&mut self, key: u64, now_ms: u64, per_s: u32) -> Verdict {
        if self.last == Some(key) {
            self.rep = self.rep.saturating_add(1);
            return Verdict::Repeat;
        }
        if now_ms.saturating_sub(self.win_start) >= 1000 || now_ms < self.win_start {
            self.win_start = now_ms;
            self.in_win = 0;
        }
        if self.in_win >= per_s {
            self.dropped = self.dropped.saturating_add(1);
            return Verdict::Drop;
        }
        self.in_win += 1;
        self.last = Some(key);
        let v = Verdict::Emit { rep: self.rep, dropped: self.dropped };
        self.rep = 0;
        self.dropped = 0;
        v
    }

    /// Counts not yet reported (for the off / summary line).
    pub fn pending(&self) -> (u32, u32) {
        (self.rep, self.dropped)
    }
}
