mod bvh;
mod effects;
mod frame_trace;
mod gates;
mod mips;
mod pager;
mod pieces;
mod place_count;
mod render_phases;
mod slot2;
mod table;
#[cfg(test)]
mod tests;
mod title_writes;

use std::fmt;

pub use bvh::*;
pub use effects::*;
pub use frame_trace::*;
pub use gates::*;
pub use mips::*;
pub use pager::*;
pub use pieces::*;
pub use place_count::*;
pub use render_phases::*;
pub use slot2::*;
pub use title_writes::*;

pub(crate) use table::HOOKS;

#[derive(Debug, Clone, Copy)]
pub struct Function {
    pub rva: usize,
    /// Its first whole instructions, five bytes or more: what a detour's jump
    /// displaces. None is a relative branch or a branch's target.
    pub entry: &'static [u8],
    /// Offsets in `entry` of the 32-bit displacements of RIP-relative operands.
    pub rip_relative: &'static [usize],
}

#[derive(Debug, Clone, Copy)]
pub struct Shadows {
    pub sizing: [CallSite; 4],
    pub levels: CallSite,
    pub depth: CallSite,
    pub restriction: CallSite,
    pub restriction_writer: (usize, &'static [u8]),
    pub fit: CallSite,
    pub publish: CallSite,
}

#[derive(Debug, Clone, Copy)]
pub struct TreeLod {
    pub bounds: Function,
    pub classify: CallSite,
    pub approach: CallSite,
    pub model: CallSite,
    pub refresh: CallSite,
    pub instance: CallSite,
    pub batches: CallSite,
    pub mesh_bands: Function,
    pub near_level: CallSite,
    pub far_level: CallSite,
    pub mesh: CallSite,
    pub fade: CallSite,
    pub coverage: CallSite,
    pub selection: CallSite,
    pub texture_reset: CallSite,
    pub child_mark: CallSite,
    pub activation: CallSite,
    pub tree_view: CallSite,
}

#[derive(Debug, Clone, Copy)]
pub struct Hooks {
    pub label: &'static str,
    pub key_prompts: crate::prompts::HookOffsets,
    pub blake3: &'static str,
    pub pieces: Option<Pieces>,
    pub streamed: Option<StreamedChunks>,
    pub stream_pager: Option<StreamPager>,
    pub mips: Option<Mips>,
    pub gate_store: Option<GateStore>,
    pub bvh: Option<Bvh>,
    pub vignette: Option<Vignette>,
    pub aim_vignette: Option<AimVignette>,
    pub heat_haze: Option<Function>,
    pub world_markers: Option<Function>,
    pub frame_heartbeat: Option<Function>,
    pub tree_lod: Option<TreeLod>,
    pub index_lookup: Option<Function>,
    pub sphere_select: Option<Function>,
    pub recycle_buckets: Option<Function>,
    pub release_dependencies: Option<Function>,
    pub shadows: Option<Shadows>,
    pub depth_of_field: Option<DepthOfField>,
    pub glass_scene: Option<GlassScene>,
    pub slot2: Option<Slot2>,
    pub place_count: Option<PlaceCount>,
    pub title_writes: Option<TitleWrites>,
    pub frame_trace: Option<FrameTrace>,
    pub render_phases: Option<RenderPhases>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    pub group: &'static str,
    pub entry: String,
    pub rva: usize,
    pub expect: &'static [u8],
}

pub trait Checks {
    fn checks(&self, group: &'static str, out: &mut Vec<Check>);
}

#[derive(Debug, Clone, Copy)]
pub struct CallSite {
    pub rva: usize,
    pub bytes: &'static [u8; 5],
}

impl CallSite {
    pub fn target(&self) -> usize {
        rel32(self.rva + self.bytes.len(), self.bytes, 1)
    }
}

fn rel32(next: usize, code: &[u8], at: usize) -> usize {
    let displacement = i32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    next.wrapping_add_signed(displacement as isize)
}

trait Entries {
    fn entries(&self, group: &'static str, name: &str, out: &mut Vec<Check>);
}

impl Entries for (usize, &'static [u8]) {
    fn entries(&self, group: &'static str, name: &str, out: &mut Vec<Check>) {
        out.push(Check {
            group,
            entry: name.to_owned(),
            rva: self.0,
            expect: self.1,
        });
    }
}

impl Entries for Function {
    fn entries(&self, group: &'static str, name: &str, out: &mut Vec<Check>) {
        (self.rva, self.entry).entries(group, name, out);
    }
}

impl Entries for CallSite {
    fn entries(&self, group: &'static str, name: &str, out: &mut Vec<Check>) {
        (self.rva, self.bytes as &[u8]).entries(group, name, out);
    }
}

impl<T: Entries, const N: usize> Entries for [T; N] {
    fn entries(&self, group: &'static str, name: &str, out: &mut Vec<Check>) {
        for (i, entry) in self.iter().enumerate() {
            entry.entries(group, &format!("{name}[{i}]"), out);
        }
    }
}

macro_rules! checks {
    ($group:ident { $($checked:ident),+ $(,)? } $(ignoring { $($ignored:ident),+ $(,)? })?) => {
        impl $crate::hooks::Checks for $group {
            fn checks(&self, group: &'static str, out: &mut Vec<$crate::hooks::Check>) {
                let Self { $($checked,)+ $($($ignored: _,)+)? } = self;
                $($crate::hooks::Entries::entries($checked, group, stringify!($checked), out);)+
            }
        }
    };
}
use checks;

pub trait Image {
    fn bytes_at(&self, rva: usize, len: usize) -> Option<&[u8]>;
}

pub struct FileImage<'a> {
    info: pengvin_pe::ImageInfo,
    data: &'a [u8],
}

impl<'a> FileImage<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, pengvin_pe::PeError> {
        Ok(Self {
            info: pengvin_pe::ImageInfo::parse(data)?,
            data,
        })
    }
}

impl Image for FileImage<'_> {
    fn bytes_at(&self, rva: usize, len: usize) -> Option<&[u8]> {
        let first = self.info.rva_to_file_offset(u32::try_from(rva).ok()?)? as usize;
        // The whole range must lie in one section's raw data: the last byte maps
        // to the file offset the first one implies.
        let last = self
            .info
            .rva_to_file_offset(u32::try_from(rva.checked_add(len.checked_sub(1)?)?).ok()?)?
            as usize;
        if last.checked_sub(first)? != len - 1 {
            return None;
        }
        self.data.get(first..first + len)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    pub group: &'static str,
    pub entry: String,
    pub rva: usize,
    pub expected: Vec<u8>,
    pub found: Option<Vec<u8>>,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hex = |b: &[u8]| {
            b.iter()
                .map(|b| format!("{b:02x}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        write!(
            f,
            "{}.{} at {:#x}: expected {}",
            self.group,
            self.entry,
            self.rva,
            hex(&self.expected)
        )?;
        match &self.found {
            Some(found) => write!(f, ", found {}", hex(found)),
            None => write!(f, ", the image has no bytes there"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookError {
    UnknownBuild { blake3: String },
    Mismatch(Vec<Mismatch>),
}

impl fmt::Display for HookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HookError::UnknownBuild { blake3 } => {
                write!(
                    f,
                    "no hook table for the executable {blake3}; the title runs only as {}",
                    crate::RETAIL_BLAKE3
                )
            }
            HookError::Mismatch(all) => {
                write!(
                    f,
                    "{} hook byte string(s) differ from the executable:",
                    all.len()
                )?;
                for m in all.iter().take(8) {
                    write!(f, "\n  {m}")?;
                }
                if all.len() > 8 {
                    write!(f, "\n  and {} more", all.len() - 8)?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for HookError {}

checks! { TreeLod {
    refresh, instance, model, batches, mesh, fade, coverage, bounds, classify, approach, activation, selection,
    mesh_bands, near_level, far_level, texture_reset, child_mark, tree_view,
} }

impl Checks for Shadows {
    fn checks(&self, group: &'static str, out: &mut Vec<Check>) {
        for (i, site) in self.sizing.iter().enumerate() {
            site.entries(group, &format!("sizing_{i}"), out);
        }
        self.levels.entries(group, "levels", out);
        self.depth.entries(group, "depth", out);
        self.restriction.entries(group, "restriction", out);
        self.restriction_writer.entries(group, "restriction_writer", out);
        self.fit.entries(group, "fit", out);
        self.publish.entries(group, "publish", out);
    }
}

impl Hooks {
    pub fn checks(&self) -> Vec<Check> {
        let mut out = Vec::new();
        macro_rules! groups {
            ($($name:ident),+) => {$(
                if let Some(g) = &self.$name {
                    g.checks(stringify!($name), &mut out);
                }
            )+};
        }
        groups!(pieces, streamed, stream_pager, mips, gate_store, bvh, vignette, aim_vignette);
        for (group, entry, site) in [
            ("index_lookup", "find", self.index_lookup),
            ("sphere_select", "select", self.sphere_select),
            ("recycle_buckets", "clear", self.recycle_buckets),
            ("release_dependencies", "release", self.release_dependencies),
            ("watchdog", "frame_heartbeat", self.frame_heartbeat),
            ("heat_haze", "active", self.heat_haze),
            ("world_markers", "emit", self.world_markers),
        ] {
            if let Some(site) = site {
                site.entries(group, entry, &mut out);
            }
        }
        groups!(shadows, tree_lod, depth_of_field, glass_scene, slot2, place_count, title_writes, frame_trace);
        out
    }

    pub fn verify(&self, image: &dyn Image) -> Result<(), HookError> {
        verify_checks(self.checks(), image)
    }
}

impl RenderPhases {
    pub fn verify(&self, image: &dyn Image) -> Result<(), HookError> {
        let mut out = Vec::new();
        self.checks("render_phases", &mut out);
        verify_checks(out, image)
    }
}

fn verify_checks(checks: Vec<Check>, image: &dyn Image) -> Result<(), HookError> {
    let bad: Vec<Mismatch> = checks
        .into_iter()
        .filter_map(|c| {
            let found = image.bytes_at(c.rva, c.expect.len());
            (found != Some(c.expect)).then(|| Mismatch {
                group: c.group,
                entry: c.entry,
                rva: c.rva,
                expected: c.expect.to_vec(),
                found: found.map(<[u8]>::to_vec),
            })
        })
        .collect();
    if bad.is_empty() {
        Ok(())
    } else {
        Err(HookError::Mismatch(bad))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SupportedBuild(&'static Hooks);

#[derive(Debug, Clone, Copy)]
pub struct VerifiedHooks(&'static Hooks);

impl VerifiedHooks {
    pub fn get(self) -> &'static Hooks {
        self.0
    }
}

impl SupportedBuild {
    pub fn label(self) -> &'static str {
        self.0.label
    }

    pub fn verify(self, image: &dyn Image) -> Result<VerifiedHooks, HookError> {
        self.0.verify(image)?;
        Ok(VerifiedHooks(self.0))
    }
}

pub fn identify(blake3_hex: &str) -> Option<SupportedBuild> {
    HOOKS.iter().find(|h| h.blake3.eq_ignore_ascii_case(blake3_hex)).map(SupportedBuild)
}

pub fn names(blake3_hex: &str) -> Vec<(u32, String)> {
    identify(blake3_hex)
        .map(|build| build.0.checks())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|check| Some((u32::try_from(check.rva).ok()?, format!("{}.{}", check.group, check.entry))))
        .collect()
}

pub fn for_build(blake3_hex: &str, image: &dyn Image) -> Result<&'static Hooks, HookError> {
    identify(blake3_hex)
        .ok_or_else(|| HookError::UnknownBuild { blake3: blake3_hex.to_owned() })?
        .verify(image)
        .map(VerifiedHooks::get)
}
