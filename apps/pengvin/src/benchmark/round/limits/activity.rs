use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use pengvin_core::gpu::nvidia::{Pass, Work};
use pengvin_gpu::d3d12x::waves;
use serde::{Deserialize, Serialize};

use super::super::title::stage_named;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Counts {
    binaries: u32,
    warps: u64,
    branches: u64,
    splits: u64,
    sites: waves::Activity,
}

impl Counts {
    fn add(&mut self, row: &waves::Waves, sites: waves::Activity) {
        self.binaries += 1;
        self.warps += row.waves;
        self.branches += row.branch_samples;
        self.splits += row.splits;
        self.sites += sites;
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Shader {
    programs: Vec<u32>,
    stage: String,
    counts: Counts,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(in crate::benchmark::round) struct Profiled {
    frames: u32,
    read: usize,
    missed: u32,
    refused: u32,
    active: usize,
    started_warps: u64,
    unmatched_starts: u64,
    pixel_lanes: u64,
    total: Counts,
    by_pass: BTreeMap<String, Counts>,
    unassigned: Counts,
    rows: Vec<Shader>,
    other_rows: usize,
}

impl Profiled {
    pub(super) fn collect(taken: &waves::Taken, frames: u32) -> Self {
        let mut profile = Self { frames, read: taken.rows.len(), missed: taken.missed, refused: taken.refused, ..Self::default() };
        let mut groups = BTreeMap::new();
        for row in taken.rows.iter().filter(|row| row.waves > 0) {
            profile.active += 1;
            profile.started_warps += row.waves;
            profile.unmatched_starts += row.waves.saturating_sub(row.ended);
            if stage_named(row.stage) == "pixel" {
                profile.pixel_lanes += row.lanes;
            }
            let Some(sites) = row.activity else { continue };
            profile.total.add(row, sites);
            if sites != waves::Activity::default() {
                groups.entry((&row.programs, row.stage)).or_insert_with(Counts::default).add(row, sites);
            }
        }
        let mut rows: Vec<_> = groups.into_iter().map(|((programs, stage), counts)| Shader {
            programs: programs.clone(), stage: stage_named(stage).to_owned(), counts,
        }).collect();
        let weight = |s: &Shader| {
            let a = s.counts.sites;
            [a.load_sectors, a.minority_lanes, a.ttu_bundles, a.matrix_steps]
        };
        let mut keep = vec![false; rows.len()];
        for i in 0..4 {
            let mut scores: Vec<_> = rows.iter().enumerate().map(|(id, s)| (std::cmp::Reverse(weight(s)[i]), id)).collect();
            scores.sort_unstable();
            for (score, id) in scores.into_iter().take(20) {
                keep[id] |= score.0 != 0;
            }
        }
        let mut flags = keep.into_iter();
        let all = rows.len();
        rows.retain(|_| flags.next().unwrap_or(false));
        profile.other_rows = all - rows.len();
        profile.rows = rows;
        profile.unassigned = profile.total;
        profile
    }

    pub(in crate::benchmark::round) fn coverage(&self) -> (f64, f64, f64) {
        let frames = f64::from(self.frames.max(1));
        (self.started_warps as f64 / frames, self.unmatched_starts as f64 / frames, self.pixel_lanes as f64 / frames)
    }

    pub(super) fn assign(&mut self, rows: &[waves::Waves], stages: &HashMap<u32, BTreeMap<Pass, u64>>) -> BTreeMap<Pass, (Work, u32)> {
        self.unassigned = Counts::default();
        let mut models = BTreeMap::<Pass, (Work, u32)>::new();
        for row in rows.iter().filter(|row| row.waves > 0) {
            let (Some(profile), Some(sites)) = (&row.profile, row.activity) else { continue };
            let unique = |id: &u32| {
                let mut passes = stages.get(id)?.keys();
                let pass = *passes.next()?;
                passes.next().is_none().then_some(pass)
            };
            let pass = row.programs.first().and_then(unique).filter(|pass| row.programs.iter().all(|id| unique(id) == Some(*pass)));
            let Some(pass) = pass else {
                self.unassigned.add(row, sites);
                continue;
            };
            self.by_pass.entry(pass.name().to_owned()).or_default().add(row, sites);
            let (work, shaders) = models.entry(pass).or_default();
            *shaders += 1;
            let scaled = |ops: u32| row.waves.saturating_mul(32).saturating_mul(u64::from(ops));
            work.instructions = work.instructions.saturating_add(scaled(row.instructions));
            work.textures = work.textures.saturating_add(scaled(profile.textures));
            work.tensor_ops = work.tensor_ops.saturating_add(sites.matrix_ops);
        }
        for (work, _) in models.values_mut() {
            let per_frame = |n: u64| n.saturating_add(u64::from(self.frames / 2)) / u64::from(self.frames.max(1));
            work.instructions = per_frame(work.instructions);
            work.textures = per_frame(work.textures);
            work.tensor_ops = per_frame(work.tensor_ops);
        }
        models
    }

    pub(in crate::benchmark::round) fn emit(&self, mut emit: impl FnMut(&str, f64)) {
        emit("round.probe_frames", f64::from(self.frames));
        emit("round.probe_missed", f64::from(self.missed));
        emit("round.probe_active", self.active as f64);
        emit("round.probe_profiled", f64::from(self.total.binaries));
        if self.total.binaries == 0 || self.frames == 0 {
            return;
        }
        let sites = self.total.sites;
        for (name, count) in [
            ("round.probe_warps", self.total.warps), ("round.probe_unassigned_warps", self.unassigned.warps),
            ("round.branch_samples", self.total.branches), ("round.branch_splits", self.total.splits),
            ("round.voting_lanes", sites.voting_lanes), ("round.minority_lanes", sites.minority_lanes),
            ("round.sampled_load_bytes", sites.load_bytes), ("round.sampled_load_sectors", sites.load_sectors),
            ("round.ttu_bundles", sites.ttu_bundles), ("round.ttu_lanes", sites.ttu_lanes),
            ("round.matrix_steps", sites.matrix_steps), ("round.matrix_ops", sites.matrix_ops),
        ] {
            emit(name, count as f64 / f64::from(self.frames));
        }
    }

    pub(in crate::benchmark::round) fn describe(&self, out: &mut String, name: &str) {
        let _ = writeln!(out, "\n<details><summary>Activity in clocked shaders, {name}, {} frames</summary>\n\n{} binaries read, {} active, {} with probes. {} missed, including {} without a slot.",
            self.frames, self.read, self.active, self.total.binaries, self.missed, self.refused);
        if self.total.binaries == 0 || self.frames == 0 {
            let _ = writeln!(out, "\n</details>");
            return;
        }
        let ratio = |a: u64, b: u64| if b == 0 { "n/a".to_owned() } else { format!("{:.1}%", 100.0 * a as f64 / b as f64) };
        let each = |n: u64| n as f64 / f64::from(self.frames);
        let columns = |counts: &Counts| {
            let a = counts.sites;
            format!("{} | {} | {:.2} | {:.2} | {:.0} | {} | {:.0} | {:.2}",
                ratio(counts.splits, counts.branches), ratio(a.minority_lanes, a.voting_lanes),
                each(a.load_bytes) / 1048576.0, each(a.load_sectors) / 32768.0, each(a.ttu_bundles),
                ratio(a.ttu_lanes, a.ttu_bundles.saturating_mul(32)), each(a.matrix_steps), each(a.matrix_ops) / 1e9)
        };
        let headings = "split | minority lanes | load MiB | sector MiB | TTU bundles | TTU live lanes | matrix steps | matrix Gop |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|";
        let _ = writeln!(out, "\nCounts per clocked frame. Up to three potentially divergent branches and two aligned, nonuniform global loads outside loops per shader. Minority counts the smaller side of each vote. Load bytes count active lanes; sectors count distinct 32-byte regions within each warp load, including repeats across loads. Neither measures cache misses or VRAM traffic.\n\nTTU and matrix counts follow executed blocks, including loops. TTU bundles are not ray tests. Matrix operations use the shape of each visited multiply-add, two operations per element product. Neither is a hardware busy percentage. Helpers are excluded.\n\n| pass | {headings}\n| all profiled | {} |", columns(&self.total));
        for (pass, counts) in &self.by_pass {
            let _ = writeln!(out, "| {pass} | {} |", columns(counts));
        }
        if self.unassigned.binaries > 0 {
            let _ = writeln!(out, "| no unique pass | {} |", columns(&self.unassigned));
        }
        if !self.rows.is_empty() {
            let _ = writeln!(out, "\n| shader and stage | {headings}");
            for row in &self.rows {
                let ids = row.programs.iter().map(|id| format!("{id:08x}")).collect::<Vec<_>>().join("/");
                let _ = writeln!(out, "| `{ids}` {} | {} |", row.stage, columns(&row.counts));
            }
            if self.other_rows > 0 {
                let _ = writeln!(out, "\n{} other groups included in totals only.", self.other_rows);
            }
        }
        let _ = writeln!(out, "\n</details>");
    }
}
