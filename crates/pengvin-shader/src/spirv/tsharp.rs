//! Where a program's image descriptors come from.
//!
//! A slot of the title's heap holds a T# in the card's own layout. On GFX12 that layout keeps the mip range in other
//! bits of words 1 and 3 than the console's, which programs read with scalar bit extracts. So a scalar load that feeds
//! an image instruction writes the console's words to the registers and keeps the card's beside them, and an image
//! instruction takes the card's words where every path to it carries them.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use smallvec::SmallVec;

use super::cfg::Cfg;
use crate::gfx10::effects;
use crate::gfx10::{Encoding, Fields, Instruction, Operand};

const SGPRS: usize = 128;
/// The words of a T# the two layouts disagree on.
pub(crate) const MOVED: [u8; 2] = [1, 3];
/// Wanted by a size query, which may load only the first four words.
const SIZE_QUERY: u8 = 1 << 7;

#[derive(Debug, Default, Clone)]
pub(crate) struct Tsharps {
    /// For a scalar load's offset, the dwords of it at which a T# starts.
    pub loads: HashMap<usize, SmallVec<[u8; 2]>>,
    /// The image instructions whose words 1 and 3 are a load's on every path.
    pub direct: BTreeSet<usize>,
    /// Scalar moves that carry a moved word, by offset: the destination registers.
    pub moves: HashMap<usize, SmallVec<[u8; 2]>>,
    /// Vector loads of a word an image instruction takes as its descriptor's, which are not followed.
    pub unknown: BTreeSet<usize>,
    pub native: BTreeSet<usize>,
}

impl Tsharps {
    /// Forgets the words kept beside registers if one of `regs`, written without them, ever holds a moved word: every
    /// image instruction then takes the registers' words, which convert back without loss.
    pub(super) fn written_without_kept(&mut self, cfg: &Cfg, wave64: bool, regs: &HashSet<u8>) {
        let loaded = |inst: &Instruction, reg: u8| {
            let (Some(starts), Fields::Smem { data: Some(data), .. }) = (self.loads.get(&inst.offset), inst.fields(wave64))
            else {
                return false;
            };
            scalar(&data).is_some_and(|(first, _)| {
                starts.iter().any(|&start| MOVED.iter().any(|&word| first + usize::from(start + word) == usize::from(reg)))
            })
        };
        let holds = |reg: u8| {
            self.moves.values().any(|to| to.contains(&reg))
                || cfg.blocks.iter().flat_map(|b| &b.insts).any(|inst| loaded(inst, reg))
        };
        if regs.iter().any(|&reg| holds(reg)) {
            self.direct.clear();
        }
    }
}

/// Which moved words of a T# (bit k for word k) an image instruction below wants from each register.
#[derive(Clone, PartialEq)]
struct Wanted {
    sgprs: [u8; SGPRS],
    /// A lane of a vector register the program spills scalars to.
    lanes: BTreeMap<(u8, u8), u8>,
    /// A whole vector register, or any lane of it.
    vgprs: BTreeMap<u8, u8>,
}

impl Wanted {
    fn none() -> Self {
        Self {
            sgprs: [0; SGPRS],
            lanes: BTreeMap::new(),
            vgprs: BTreeMap::new(),
        }
    }

    fn join(&mut self, other: &Self) {
        for (mine, theirs) in self.sgprs.iter_mut().zip(other.sgprs) {
            *mine |= theirs;
        }
        for (&lane, &words) in &other.lanes {
            *self.lanes.entry(lane).or_default() |= words;
        }
        for (&reg, &words) in &other.vgprs {
            *self.vgprs.entry(reg).or_default() |= words;
        }
    }
}

fn lane(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(c - 128),
        Operand::Literal(v) if v < 64 => Some(v as u8),
        _ => None,
    }
}

fn scalar(op: &Operand) -> Option<(usize, u8)> {
    match *op {
        Operand::Scalar { code, dwords } if usize::from(code) < SGPRS => Some((code.into(), dwords)),
        _ => None,
    }
}

/// The register words a scalar move or select takes each destination word from. An exclusive or counts: three of them
/// swap two registers, and the title's compiler moves descriptors so.
fn scalar_copy<'a>(name: &str, fields: &'a Fields) -> Option<(usize, u8, &'a [Operand])> {
    let Fields::Sop {
        dst: Some(dst), src, ..
    } = fields
    else {
        return None;
    };
    if !matches!(
        name,
        "s_mov_b32"
            | "s_mov_b64"
            | "s_cmov_b32"
            | "s_cmov_b64"
            | "s_cselect_b32"
            | "s_cselect_b64"
            | "s_xor_b32"
            | "s_xor_b64"
    ) {
        return None;
    }
    let (dst, dwords) = scalar(dst)?;
    Some((dst, dwords, src))
}

/// The register a scalar bit extract reads BASE_LEVEL or LAST_LEVEL from, as a program that only asks for a texture's
/// size does. No field of a V# is four bits there.
fn mip_read(name: &str, fields: &Fields) -> Option<usize> {
    let Fields::Sop { src, .. } = fields else { return None };
    match src.as_slice() {
        [word, Operand::Literal(0x0004_000c | 0x0004_0010)] if name == "s_bfe_u32" => {
            scalar(word).map(|(code, _)| code)
        }
        _ => None,
    }
}

fn scalar_load(name: &str) -> bool {
    name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword")
}

pub(crate) fn find(cfg: &Cfg, wave64: bool) -> Tsharps {
    let mut found = Tsharps::default();
    let relevant = cfg.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        inst.encoding == Encoding::Mimg
            || (inst.name() == Some("s_bfe_u32") && mip_read("s_bfe_u32", &inst.fields(wave64)).is_some())
    });
    if !relevant {
        return found;
    }
    let blocks = cfg.blocks.len();
    let wants = wanted_at_entry(cfg, wave64);
    for b in 0..blocks {
        let mut want = at_exit(cfg, &wants, b);
        for inst in cfg.blocks[b].insts.iter().rev() {
            back(&mut want, inst, wave64, Some(&mut found));
        }
    }
    for starts in found.loads.values_mut() {
        starts.sort_unstable();
        starts.dedup();
    }
    if !found.loads.is_empty() {
        carried(cfg, wave64, &mut found);
    }
    if !found.unknown.is_empty() {
        found.native = never_loaded(cfg, wave64, &found)
            .iter()
            .map(|inst| inst.offset)
            .collect();
    }
    found
}

fn at_exit(cfg: &Cfg, entry: &[Wanted], b: usize) -> Wanted {
    let mut want = Wanted::none();
    for next in cfg.successors(b) {
        if let Some(next) = entry.get(next) {
            want.join(next);
        }
    }
    want
}

fn wanted_at_entry(cfg: &Cfg, wave64: bool) -> Vec<Wanted> {
    let mut entry = vec![Wanted::none(); cfg.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..cfg.blocks.len()).rev() {
            let mut want = at_exit(cfg, &entry, b);
            for inst in cfg.blocks[b].insts.iter().rev() {
                back(&mut want, inst, wave64, None);
            }
            if entry[b] != want {
                entry[b] = want;
                changed = true;
            }
        }
    }
    entry
}

/// One instruction, from what is wanted below it to what is wanted above it.
fn back(want: &mut Wanted, inst: &Instruction, wave64: bool, found: Option<&mut Tsharps>) {
    let name = inst.name().unwrap_or("");
    let fields = inst.fields(wave64);
    if let Fields::Image { rsrc, data, .. } = &fields {
        if !name.starts_with("image_store")
            && let Operand::Vector { reg, dwords } = *data
        {
            want.vgprs.retain(|&r, _| r < reg || r - reg >= dwords);
        }
        if name.starts_with("image_bvh") {
            return;
        }
        if let Some((code, _)) = scalar(rsrc) {
            for word in MOVED {
                if let Some(wanted) = want.sgprs.get_mut(code + usize::from(word)) {
                    *wanted |= 1 << word;
                }
            }
        } else if let Some(found) = found {
            found.unknown.insert(inst.offset);
        }
        return;
    }
    if let Some((dst, dwords, from)) = scalar_copy(name, &fields) {
        let moved: SmallVec<[u8; 2]> = (0..usize::from(dwords))
            .map(|k| want.sgprs.get(dst + k).copied().unwrap_or(0))
            .collect();
        if !name.starts_with("s_cmov") {
            for k in 0..moved.len() {
                if let Some(w) = want.sgprs.get_mut(dst + k) {
                    *w = 0;
                }
            }
        }
        for (src, _) in from.iter().filter_map(scalar) {
            for (k, &words) in moved.iter().enumerate() {
                if let Some(w) = want.sgprs.get_mut(src + k) {
                    *w |= words;
                }
            }
        }
        return;
    }
    if let Fields::Valu(v) = &fields {
        if name == "v_writelane_b32"
            && let (Some(Operand::Vector { reg, .. }), Some(src), Some(at)) =
                (&v.dst, v.src.first(), v.src.get(1).and_then(lane))
        {
            let words = want.lanes.remove(&(*reg, at)).unwrap_or(0) | want.vgprs.get(reg).copied().unwrap_or(0);
            if let Some((code, _)) = scalar(src) {
                want.sgprs[code] |= words;
            }
            return;
        }
        if name == "v_readlane_b32"
            && let (Some(dst), Some(Operand::Vector { reg, .. }), Some(at)) =
                (&v.dst, v.src.first(), v.src.get(1).and_then(lane))
        {
            if let Some((code, _)) = scalar(dst) {
                let words = std::mem::take(&mut want.sgprs[code]);
                if words != 0 {
                    *want.lanes.entry((*reg, at)).or_default() |= words;
                }
            }
            return;
        }
    }
    if let Fields::Valu(v) = &fields {
        if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32")
            && let (Some(dst), Some(Operand::Vector { reg, .. })) = (&v.dst, v.src.first())
        {
            if let Some((code, _)) = scalar(dst) {
                let words = std::mem::take(&mut want.sgprs[code]);
                if words != 0 {
                    *want.vgprs.entry(*reg).or_default() |= words;
                }
            }
            return;
        }
        if matches!(name, "v_mov_b32" | "v_cndmask_b32")
            && let Some(Operand::Vector { reg, .. }) = &v.dst
        {
            // The lanes this leaves alone keep what they held.
            let words = want.vgprs.get(reg).copied().unwrap_or(0);
            if words != 0 {
                for src in v.src.iter().take(2) {
                    match src {
                        Operand::Vector { reg, .. } => *want.vgprs.entry(*reg).or_default() |= words,
                        src => {
                            if let Some((code, _)) = scalar(src) {
                                want.sgprs[code] |= words;
                            }
                        }
                    }
                }
            }
            return;
        }
    }
    let into = match &fields {
        Fields::Valu(v) => v.dst,
        Fields::Flat { dst, .. } => *dst,
        Fields::Buffer { data, .. } if name.contains("_load_") => *data,
        Fields::Image { data, .. } => Some(*data),
        Fields::Ds { dst, .. } => *dst,
        _ => None,
    };
    let written = effects::operands(&fields, name).write;
    if let Some(found) = found {
        if let Some(Operand::Vector { reg, dwords }) = into
            && !matches!(fields, Fields::Valu(_))
            && want
                .vgprs
                .keys()
                .chain(want.lanes.keys().map(|(r, _)| r))
                .any(|&r| r >= reg && r - reg < dwords)
        {
            found.unknown.insert(inst.offset);
        }
        let load = match &fields {
            Fields::Smem { data: Some(data), .. } if scalar_load(name) => scalar(data),
            _ => None,
        };
        for c in 0..SGPRS {
            if !written.has(c) || want.sgprs[c] == 0 {
                continue;
            }
            match load {
                // A shorter load is of something else, whose register an image instruction reads again only past a
                // branch that this path does not take.
                Some((first, dwords)) if c >= first => {
                    let at = (c - first) as u8;
                    for (wanted, word, whole) in [(1 << 1, 1, 8), (1 << 3, 3, 8), (SIZE_QUERY, 3, 4)] {
                        if want.sgprs[c] & wanted != 0
                            && (wanted != SIZE_QUERY || name.starts_with("s_load_dword"))
                            && at >= word
                            && (at - word).is_multiple_of(8)
                            && at - word + whole <= dwords
                        {
                            found.loads.entry(inst.offset).or_default().push(at - word);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    for c in 0..SGPRS {
        if written.has(c) {
            want.sgprs[c] = 0;
        }
    }
    if let Some(code) = mip_read(name, &fields) {
        want.sgprs[code] |= SIZE_QUERY;
    }
    if let Fields::Valu(v) = &fields
        && let Some(Operand::Vector { reg, dwords }) = &v.dst
    {
        want.lanes.retain(|(r, _), _| *r < *reg || *r - *reg >= *dwords);
    }
    if let Some(Operand::Vector { reg, dwords }) = into {
        want.vgprs.retain(|&r, _| r < reg || r - reg >= dwords);
    }
}

/// For each register, the moved word it holds with the card's word kept beside it, on every path.
#[derive(Clone, Copy, PartialEq, Eq)]
struct KeptWord {
    load: u32,
    start: u8,
    word: u8,
}

type Kept = [Option<KeptWord>; SGPRS];

fn same_descriptor(kept: &Kept, code: usize) -> bool {
    let Some(Some(first)) = kept.get(code + 1) else {
        return false;
    };
    first.word == 1 && kept.get(code + 3) == Some(&Some(KeptWord { word: 3, ..*first }))
}

fn forward(kept: &mut Kept, inst: &Instruction, wave64: bool, found: &Tsharps) -> SmallVec<[u8; 2]> {
    let name = inst.name().unwrap_or("");
    let fields = inst.fields(wave64);
    let mut carries = SmallVec::new();
    let copy = matches!(name, "s_mov_b32" | "s_mov_b64")
        .then(|| scalar_copy(name, &fields))
        .flatten();
    if let Some((dst, dwords, from)) = copy {
        let from = from.first().and_then(scalar).map(|(code, _)| code);
        let words: SmallVec<[Option<KeptWord>; 2]> = (0..usize::from(dwords))
            .map(|k| from.and_then(|s| kept.get(s + k).copied().flatten()))
            .collect();
        for (k, word) in words.into_iter().enumerate() {
            if let Some(slot) = kept.get_mut(dst + k) {
                *slot = word;
                if word.is_some() {
                    carries.push((dst + k) as u8);
                }
            }
        }
        return carries;
    }
    let written = effects::operands(&fields, name).write;
    let load = u32::try_from(inst.offset).ok();
    for c in 0..SGPRS {
        if written.has(c) || kept[c].is_some_and(|old| Some(old.load) == load) {
            kept[c] = None;
        }
    }
    if let Some(load) = load
        && let Some(starts) = found.loads.get(&inst.offset)
        && let Fields::Smem { data: Some(data), .. } = &fields
        && let Some((first, dwords)) = scalar(data)
    {
        for &start in starts {
            for word in MOVED {
                let at = start + word;
                if start + 3 < dwords && first + usize::from(at) < SGPRS {
                    kept[first + usize::from(at)] = Some(KeptWord { load, start, word });
                }
            }
        }
    }
    carries
}

fn kept_at_entry(cfg: &Cfg, wave64: bool, found: &Tsharps) -> Vec<Kept> {
    let blocks = cfg.blocks.len();
    let mut preds = vec![Vec::new(); blocks];
    for b in 0..blocks {
        for next in cfg.successors(b) {
            if next < blocks {
                preds[next].push(b);
            }
        }
    }
    let mut outs: Vec<Option<Kept>> = vec![None; blocks];
    let into = |b: usize, outs: &[Option<Kept>]| -> Kept {
        let mut known = preds[b].iter().filter_map(|&p| outs[p].as_ref());
        let Some(mut kept) = (b != 0).then(|| known.next().copied()).flatten() else {
            return [None; SGPRS];
        };
        for other in known {
            for (mine, theirs) in kept.iter_mut().zip(other) {
                if mine != theirs {
                    *mine = None;
                }
            }
        }
        kept
    };
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..blocks {
            let mut kept = into(b, &outs);
            for inst in &cfg.blocks[b].insts {
                forward(&mut kept, inst, wave64, found);
            }
            if outs[b].as_ref() != Some(&kept) {
                outs[b] = Some(kept);
                changed = true;
            }
        }
    }
    (0..blocks).map(|b| into(b, &outs)).collect()
}

fn carried(cfg: &Cfg, wave64: bool, found: &mut Tsharps) {
    for (block, mut kept) in cfg.blocks.iter().zip(kept_at_entry(cfg, wave64, found)) {
        for inst in &block.insts {
            if let Fields::Image { rsrc, .. } = inst.fields(wave64)
                && let Some((code, _)) = scalar(&rsrc)
                && !inst.name().is_some_and(|name| name.starts_with("image_bvh"))
                && same_descriptor(&kept, code)
            {
                found.direct.insert(inst.offset);
            }
            let carries = forward(&mut kept, inst, wave64, found);
            if !carries.is_empty() {
                found.moves.insert(inst.offset, carries);
            }
        }
    }
}

/// The image instructions no path brings a moved word of a loaded T# to.
fn never_loaded<'a>(cfg: &'a Cfg, wave64: bool, found: &Tsharps) -> Vec<&'a Instruction> {
    #[derive(Clone, PartialEq)]
    struct May {
        sgprs: [bool; SGPRS],
        vgprs: BTreeSet<u8>,
    }
    let step = |may: &mut May, inst: &Instruction| {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        if let Some((dst, dwords, from)) = scalar_copy(name, &fields) {
            let held: Vec<bool> = (0..usize::from(dwords))
                .map(|k| {
                    from.iter()
                        .filter_map(scalar)
                        .any(|(s, _)| may.sgprs.get(s + k) == Some(&true))
                        || name.starts_with("s_cmov") && may.sgprs.get(dst + k) == Some(&true)
                })
                .collect();
            for (k, held) in held.into_iter().enumerate().filter(|(k, _)| dst + k < SGPRS) {
                may.sgprs[dst + k] = held;
            }
            return;
        }
        if let Fields::Valu(v) = &fields {
            match (name, &v.dst, v.src.first()) {
                ("v_readlane_b32" | "v_readfirstlane_b32", Some(dst), Some(Operand::Vector { reg, .. })) => {
                    if let Some((code, _)) = scalar(dst) {
                        may.sgprs[code] = may.vgprs.contains(reg);
                    }
                    return;
                }
                ("v_writelane_b32" | "v_mov_b32", Some(Operand::Vector { reg, .. }), Some(src)) => {
                    if scalar(src).is_some_and(|(code, _)| may.sgprs[code])
                        || matches!(src, Operand::Vector { reg, .. } if may.vgprs.contains(reg))
                    {
                        may.vgprs.insert(*reg);
                    }
                    return;
                }
                _ => {}
            }
        }
        let written = effects::operands(&fields, name).write;
        for c in written.regs() {
            may.sgprs[c] = false;
        }
        if let (Some(starts), Fields::Smem { data: Some(data), .. }) = (found.loads.get(&inst.offset), &fields)
            && let Some((first, _)) = scalar(data)
        {
            for at in starts
                .iter()
                .flat_map(|start| MOVED.map(|word| first + usize::from(start + word)))
                .filter(|&at| at < SGPRS)
            {
                may.sgprs[at] = true;
            }
        }
    };
    let blocks = cfg.blocks.len();
    let mut entry = vec![
        May {
            sgprs: [false; SGPRS],
            vgprs: BTreeSet::new()
        };
        blocks
    ];
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..blocks {
            let mut may = entry[b].clone();
            cfg.blocks[b].insts.iter().for_each(|inst| step(&mut may, inst));
            for next in cfg.successors(b).into_iter().filter(|&next| next < blocks) {
                let before = entry[next].clone();
                for (mine, theirs) in entry[next].sgprs.iter_mut().zip(may.sgprs) {
                    *mine |= theirs;
                }
                entry[next].vgprs.extend(&may.vgprs);
                changed |= entry[next] != before;
            }
        }
    }
    let mut none = Vec::new();
    for (block, mut may) in cfg.blocks.iter().zip(entry) {
        for inst in &block.insts {
            if let Fields::Image { rsrc, .. } = inst.fields(wave64)
                && !inst.name().is_some_and(|name| name.starts_with("image_bvh"))
                && !scalar(&rsrc).is_some_and(|(code, _)| {
                    MOVED
                        .iter()
                        .all(|&word| may.sgprs.get(code + usize::from(word)) == Some(&true))
                })
            {
                none.push(inst);
            }
            step(&mut may, inst);
        }
    }
    none
}

/// Over one program, for a census: its image instructions, those that take the card's words, and by text what the
/// translation does not follow: a descriptor that arrives another way (`way`), a load that splits the moved words
/// (`split`), and a moved word read from a load no image instruction uses (`read`).
#[doc(hidden)]
pub fn census(code: &[u8], wave64: bool) -> Result<(usize, usize, Vec<String>), super::SpirvError> {
    let cfg = Cfg::build(code, wave64, 0)?;
    let found = find(&cfg, wave64);
    let all = || cfg.blocks.iter().flat_map(|b| &b.insts);
    let images = all()
        .filter(|i| {
            matches!(i.fields(wave64), Fields::Image { .. }) && !i.name().is_some_and(|n| n.starts_with("image_bvh"))
        })
        .count();
    let mut missed: Vec<String> = all()
        .filter(|i| found.unknown.contains(&i.offset))
        .map(|i| format!("way {}", i.text(wave64)))
        .collect();
    for inst in never_loaded(&cfg, wave64, &found) {
        missed.push(format!("none {}", inst.text(wave64)));
    }
    let mut rest = Tsharps::default();
    for inst in all() {
        let Fields::Smem { data: Some(data), .. } = inst.fields(wave64) else {
            continue;
        };
        let Some((_, dwords)) = scalar(&data) else { continue };
        if let Some(starts) = found.loads.get(&inst.offset) {
            if starts.iter().any(|s| s + 4 > dwords || s % 8 != 0) {
                missed.push(format!("split {starts:?} {}", inst.text(wave64)));
            }
        } else if inst.name().is_some_and(scalar_load) && dwords >= 4 {
            rest.loads.insert(inst.offset, (0..dwords).step_by(8).collect());
        }
    }
    for (block, mut kept) in cfg.blocks.iter().zip(kept_at_entry(&cfg, wave64, &rest)) {
        for inst in &block.insts {
            let name = inst.name().unwrap_or("");
            let src = match inst.fields(wave64) {
                Fields::Sop { src, .. } if !name.starts_with("s_mov") => src,
                Fields::Valu(v)
                    if name.starts_with("v_bfe") || name.starts_with("v_lshr") || name.starts_with("v_and") =>
                {
                    v.src
                }
                _ => Vec::new(),
            };
            for op in &src {
                if let Some((code, _)) = scalar(op)
                    && let Some(KeptWord { word, .. }) = kept[code]
                {
                    missed.push(format!("read word {word} {}", inst.text(wave64)));
                }
            }
            forward(&mut kept, inst, wave64, &rest);
        }
    }
    Ok((images, found.direct.len(), missed))
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;
    /// `s_load_dwordx8 s[0:7], s[8:9], 0`
    const LOAD: [u32; 2] = [0xF40C_0004, 0xFA00_0000];
    /// `image_load v0, v0, s[0:7] dmask:0x1 dim:1D unorm` and the same through `s[16:23]`.
    const IMAGE: [u32; 2] = [0xF000_1100, 0x0000_0000];
    const IMAGE_S16: [u32; 2] = [0xF000_1100, 0x0004_0000];

    fn found(words: &[u32]) -> Tsharps {
        let code: Vec<u8> = words.iter().chain([&S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        find(&Cfg::build(&code, false, 0).expect("cfg"), false)
    }

    fn s_mov_b32(dst: u32, src: u32) -> u32 {
        0xBE80_0300 | dst << 16 | src
    }

    #[test]
    fn an_image_takes_the_cards_words_only_where_every_path_carries_them() {
        let whole_copy: Vec<u32> = (0..8).map(|k| s_mov_b32(16 + k, k)).collect();
        // `s_cbranch_scc1` over one move.
        let skip = 0xBF85_0001;
        let cases: [(&str, Vec<u32>, usize); 4] = [
            ("a load", [&LOAD[..], &IMAGE].concat(), 1),
            ("a load then moves", [&LOAD[..], &whole_copy, &IMAGE_S16].concat(), 1),
            (
                "word 3 written on one path",
                [&LOAD[..], &[skip, s_mov_b32(3, 128)], &IMAGE].concat(),
                0,
            ),
            (
                "word 3 copied onto itself on one path",
                [&LOAD[..], &[skip, s_mov_b32(3, 3)], &IMAGE].concat(),
                1,
            ),
        ];
        for (name, words, direct) in cases {
            let found = found(&words);
            assert_eq!(found.direct.len(), direct, "case {name}");
            assert!(found.unknown.is_empty(), "case {name}");
            assert!(found.loads[&0].contains(&0), "case {name}: the load holds a T#");
        }
    }
}
