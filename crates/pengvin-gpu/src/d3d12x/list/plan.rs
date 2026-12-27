use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use pengvin_core::gpu::nvidia::{Pass as Family, Work};

use super::joined::Crowd;
use super::launches::Sizes;
use super::{
    BoundAttachment, BoundIndexBuffer, CommandList, DrawCall, TwinCopy, VkCommandBuffer, allocator, backend,
    barriers, indirect, pipeline, rendering_area, sample_mask, spill_start, sync_twin, textures,
};
use crate::d3d12x::frame::fuse::Launch;
use crate::d3d12x::frame::memory::{STRUCTURES, Uses};
use crate::d3d12x::frame::play;
use crate::d3d12x::frame::pass::{Ask, Body, CARD, EVERYTHING, Kind, Pass, Place, SHADING, Step};
use crate::d3d12x::marks::InternalSite;
use crate::d3d12x::sends::{self, Note};
use crate::d3d12x::reach::{Followed, Given, SPILL, Seen, Side, Stage, VERTEX};
use crate::host_rt::{OwnedBuild, OwnedGeometry};
use crate::vk::ffi::pass::{Stale, Units};
use crate::vk::tape;

pub(super) const SHOWN: Stale = Stale(Stale::TEXTURE.0 | Stale::DATA.0);
pub(super) const WIPES: Units = Units(Units::COPY.0 | Units::COMPUTE.0 | Units::COLOR.0);
pub(super) const RESOLVES: Units = Units(Units::COPY.0 | Units::PIXEL.0 | Units::COLOR.0);
pub(super) const RETILES: Units = Units(Units::COMPUTE.0 | Units::COPY.0);
pub(super) const TITLE: Units = Units(SHADING.0 | Units::COPY.0);
const BUILDS: Units = Units(Units::BUILD.0 | Units::COMPUTE.0 | Units::COPY.0);

const LATELY: usize = 128;
const CROWD: usize = 768;
const FEW: u32 = 6;
const PATIENCE: usize = 64;
const USUAL: u64 = 16 << 20;

pub(super) type Lead = Option<(Family, u32)>;

pub(super) struct Plan {
    steps: Vec<Step>,
    usual: usize,
    list: u32,
    given: u32,
    uses: Uses,
    work: Work,
    lead: Lead,
    depth: Option<Depth>,
    pixels: u64,
    pixel: u32,
    drawn: u32,
    index: BoundIndexBuffer,
    lately: Box<[u64; LATELY]>,
    seen: Seen,
    followed: Followed,
    pub(super) sizes: Option<Sizes>,
    pub(super) crowds: Vec<Crowd>,
}

struct Depth {
    target: BoundAttachment,
    written: bool,
    whole: bool,
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            steps: Vec::new(),
            usual: 16,
            list: 0,
            given: 0,
            uses: Uses::default(),
            work: Work::default(),
            lead: None,
            depth: None,
            pixels: 0,
            pixel: 0,
            drawn: 0,
            index: BoundIndexBuffer::default(),
            lately: Box::new([0; LATELY]),
            seen: Seen::default(),
            followed: Followed::default(),
            sizes: None,
            crowds: Vec::new(),
        }
    }
}

impl Plan {
    pub(super) fn reset(&mut self) {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        self.steps.clear();
        self.list = NEXT.fetch_add(1, Relaxed);
        self.given = 0;
        self.sizes = None;
        self.crowds.clear();
        self.followed.take();
        self.over();
    }

    fn over(&mut self) {
        self.uses = Uses::default();
        self.work = Work::default();
        self.lead = None;
        self.depth = None;
        (self.pixels, self.pixel, self.drawn) = (0, 0, 0);
        self.index = BoundIndexBuffer::default();
        self.lately.fill(0);
        self.seen.clear();
    }

    fn take(&mut self) -> Vec<Step> {
        self.usual = self.steps.len().max(16);
        self.given = self.given.saturating_add(self.steps.len() as u32);
        std::mem::take(&mut self.steps)
    }

    fn step(&mut self, step: Step) {
        if self.steps.capacity() == 0 {
            self.steps.reserve(self.usual);
        }
        self.steps.push(step);
    }

    fn ask(&mut self, ask: Ask) {
        match self.steps.last_mut() {
            Some(Step::Barrier(asks)) => {
                if !asks.contains(&ask) {
                    asks.push(ask);
                }
            }
            _ => self.step(Step::Barrier(smallvec::smallvec![ask])),
        }
    }

    fn pass(&self, kind: Kind, units: Units, mut uses: Uses, work: Work, lead: Lead, body: Body) -> Step {
        uses.settle();
        Step::Pass(Pass {
            kind,
            family: match (lead, kind) {
                (Some((family, _)), _) => family,
                (None, Kind::Copy | Kind::Clear) => Family::Transfers,
                (None, Kind::Build) => Family::Rays,
                (None, _) => Family::Other,
            },
            units: units.with(uses.units()),
            uses,
            work,
            program: lead.map(|(_, program)| u64::from(program)).filter(|&program| program != 0),
            place: Place { list: self.list, call: self.given + self.steps.len() as u32 },
            body,
        })
    }

    pub(super) fn reserve(&mut self) -> usize {
        let at = self.steps.len();
        for _ in 0..3 {
            self.step(Step::Barrier(Default::default()));
        }
        at
    }

    pub(super) fn passes_since(&mut self, step: usize) -> impl Iterator<Item = &mut Pass> {
        let since = self.steps.get_mut(step..).unwrap_or_default();
        since.iter_mut().filter_map(|step| match step {
            Step::Pass(pass) => Some(pass),
            Step::Barrier(_) => None,
        })
    }

    pub(super) fn next_step(&self) -> usize {
        self.steps.len()
    }

    pub(super) fn barred(&self, step: usize, uses: &Uses) -> bool {
        let units = uses.units();
        let unnamed = !uses.unnamed_constants.with(uses.unnamed_reads).with(uses.unnamed_writes).is_empty();
        let meets = |ask: &Ask| {
            ask.to.meets(units)
                && ask.memory.is_none_or(|(start, end)| unnamed || uses.spans.iter().any(|used| used.start < end && start < used.end))
        };
        let since = self.steps.get(step + 1..).unwrap_or_default();
        since.len() > PATIENCE
            || since.iter().any(|step| match step {
                Step::Barrier(asks) => asks.iter().any(meets),
                Step::Pass(pass) => pass.kind == Kind::Wall,
            })
    }

    pub(super) fn absorb(&mut self, step: usize, uses: &mut Uses) {
        let Some(Step::Pass(pass)) = self.steps.get_mut(step) else { return };
        self.followed.retell(uses.ticket, pass.uses.ticket);
        pass.units = pass.units.with(uses.units());
        pass.uses.take_in(std::mem::take(uses));
        if pass.uses.spans.len() > CROWD {
            pass.uses.settle();
        }
    }

    pub(super) fn recast(&mut self, step: usize, body: impl FnOnce(Body) -> Body) {
        if let Some(Step::Pass(pass)) = self.steps.get_mut(step) {
            pass.uses.settle();
            pass.body = body(std::mem::replace(&mut pass.body, Body::Nothing));
        }
    }

    pub(super) fn catch_up(&mut self) {
        let Some(sizes) = &mut self.sizes else { return };
        for step in &self.steps[sizes.seen..] {
            if let Step::Barrier(asks) = step {
                sizes.asked.extend(asks.iter().filter(|ask| ask.to.meets(Units::FRONT)).map(|ask| ask.memory));
            }
        }
        sizes.seen = self.steps.len();
    }

    pub(super) fn asked_since(&self, at: usize, uses: &Uses) -> bool {
        let since = self.steps.get(at + 2..).unwrap_or_default();
        let meets = |ask: &Ask| {
            ask.memory.is_none_or(|(start, end)| uses.spans.iter().any(|used| !used.write && used.start < end && start < used.end))
        };
        since.len() > PATIENCE
            || since.iter().any(|step| match step {
                Step::Barrier(asks) => asks.iter().any(meets),
                Step::Pass(_) => false,
            })
    }

    pub(super) fn shown_since(&self, at: usize) -> bool {
        let since = self.steps.get(at + 2..).unwrap_or_default();
        let read = Units::GEOMETRY.with(Units::FRONT);
        since.len() > PATIENCE
            || since.iter().any(|step| match step {
                Step::Barrier(asks) => asks.iter().any(|ask| ask.to.meets(read)),
                Step::Pass(_) => false,
            })
    }

    pub(super) fn fill(&mut self, at: usize, uses: Uses, cut: tape::Cut) {
        let (mut read, mut stale) = (Units::FRONT, Stale::INDIRECT);
        if !uses.unnamed_reads.is_empty()
            && let Some(Step::Barrier(asks)) = self.steps.get_mut(at)
        {
            asks.push(Ask { from: CARD, to: Units::COMPUTE, stale: SHOWN.with(Stale::CONSTANT), memory: Some(EVERYTHING) });
            (read, stale) = (read.with(Units::GEOMETRY), stale.with(Stale::DATA));
        }
        for used in &uses.spans {
            let memory = Some((used.start, used.end));
            let (step, ask) = if used.write {
                (at + 2, Ask { from: Units::COMPUTE, to: read, stale, memory })
            } else {
                (at, Ask { from: CARD, to: Units::COMPUTE, stale: Stale::DATA, memory })
            };
            if let Some(Step::Barrier(asks)) = self.steps.get_mut(step) {
                asks.push(ask);
            }
        }
        let pass = self.pass(Kind::Compute, Units::COMPUTE, uses, Work::default(), None, Body::Cut(cut));
        if let Some(step) = self.steps.get_mut(at + 1) {
            *step = pass;
        }
    }
}

pub(super) fn attachment_memory(att: &BoundAttachment) -> Option<(u64, u64)> {
    textures::memory_of_target(att.va, att.native?.image)
}

fn covers(att: &BoundAttachment) -> bool {
    att.native.is_some_and(|image| {
        image.mip_levels <= 1 && image.dimension != 4 && att.first_layer == 0 && att.layer_count.max(1) >= image.array_layers.max(1)
    })
}

pub(super) fn target(uses: &mut Uses, att: &BoundAttachment, units: Units, cleared: bool) {
    if cleared
        && covers(att)
        && let Some((start, end)) = att.native.and_then(|image| textures::own_memory_of_target(att.va, image.image))
    {
        uses.cover(start, end - start, units);
        return;
    }
    match attachment_memory(att) {
        Some((start, end)) => uses.add(start, end - start, units, true),
        None => uses.unnamed(units, true),
    }
}

pub(super) fn span(uses: &mut Uses, (start, end): (u64, u64), units: Units, write: bool) {
    uses.add(start, end.saturating_sub(start), units, write);
}

pub(super) fn moved(bytes: u64) -> Work {
    Work { bytes: bytes.saturating_mul(2), ..Work::default() }
}

fn key_of(stage: &Arc<Stage>, first: u8, words: &[u32; 32], table: u64, spill: &[u32]) -> u64 {
    const MIX: u64 = 0x9e37_79b9_7f4a_7c15;
    let used = stage.words >> first;
    let mut key = Arc::as_ptr(stage) as u64 ^ table.rotate_left(17);
    let mut mix = |word: u32| key = (key ^ u64::from(word)).wrapping_mul(MIX).rotate_left(29);
    for (at, &word) in words.iter().enumerate() {
        if used >> at & 1 != 0 {
            mix(word);
        }
    }
    if used & 3 != 0 {
        spill.iter().for_each(|&word| mix(word));
    }
    key | 1
}

fn inputs(builds: &[OwnedBuild], uses: &mut Uses) {
    const READS: Units = BUILDS;
    const INSTANCE: u64 = 64;
    const TRANSFORM: u64 = 48;
    if builds.is_empty() {
        uses.unnamed(Units::COMPUTE.with(Units::BUILD), false);
    }
    for build in builds {
        if build.is_tlas {
            uses.add(build.instance_descs_va, INSTANCE * u64::from(build.num_descs), READS, false);
        }
        for geometry in &build.geometries {
            match *geometry {
                OwnedGeometry::Triangles { transform3x4, index_format, index_count, vertex_count, index_buffer, vertex_buffer, vertex_stride, .. } => {
                    let index = match index_format {
                        0 => 0,
                        57 => 2,
                        42 => 4,
                        _ => {
                            uses.unnamed(Units::COMPUTE.with(Units::BUILD), false);
                            4
                        }
                    };
                    if index_buffer != 0 {
                        uses.add(index_buffer, index * u64::from(index_count), READS, false);
                    }
                    if vertex_buffer != 0 {
                        let (stride, _) = OwnedGeometry::effective_vertex_stride(index_format, vertex_stride);
                        uses.add(vertex_buffer, stride.max(4) * u64::from(vertex_count) + 16, READS, false);
                    }
                    if transform3x4 != 0 {
                        uses.add(transform3x4, TRANSFORM, READS, false);
                    }
                }
                OwnedGeometry::Aabbs { count, start_address, stride, .. } => {
                    if start_address != 0 {
                        uses.add(start_address, stride.max(24).saturating_mul(count), READS, false);
                    }
                }
            }
        }
        if build.dest_va != 0 {
            uses.add(build.dest_va, 256, BUILDS, true);
        }
        for &(at, _) in &build.postbuild {
            uses.add(at, 32, BUILDS, true);
        }
    }
}

impl CommandList {
    pub(super) fn planned(&self) -> bool {
        self.plan.is_some()
    }

    pub(super) fn wants_plan(&self) -> bool {
        #[cfg(feature = "frame-work")]
        if self.work.is_some() {
            return false;
        }
        matches!(self.kind, 0 | 2)
            && crate::d3d12x::frame::on()
            && !super::marks::enabled()
            && !super::bound::full_frame()
            && !super::super::draw_probe::active()
            && !super::super::dispatch_time::active()
            && !super::super::dispatch_time::draws_active()
            && !super::super::pass_time::counting()
    }

    pub(super) fn ask(&mut self, from: Units, to: Units, stale: Stale, memory: (u64, u64)) {
        if let Some(plan) = &mut self.plan
            && memory.0 < memory.1
        {
            plan.ask(Ask { from, to, stale, memory: Some(memory) });
        }
    }

    pub(super) fn seal(&mut self, kind: Kind, units: Units, uses: Uses, work: Work, lead: Lead) {
        self.quiesce();
        let Some(plan) = &mut self.plan else { return };
        let Some(cut) = tape::cut(self.cmd) else { return };
        let pass = plan.pass(kind, units, uses, work, lead, Body::Cut(cut));
        plan.step(pass);
        self.forget_state();
    }

    pub(super) fn seal_after(&mut self, uses: Uses) {
        let before = self.plan.as_ref().map_or(0, |plan| plan.steps.len());
        let unnamed = !uses.unnamed_reads.is_empty();
        let ask = |memory| Ask { from: CARD, to: RETILES, stale: SHOWN, memory: Some(memory) };
        let asks = uses.spans.iter().map(|used| ask((used.start, used.end))).chain(unnamed.then(|| ask(EVERYTHING))).collect();
        self.seal(Kind::Copy, RETILES, uses, Work::default(), None);
        if let Some(plan) = &mut self.plan
            && plan.steps.len() > before
        {
            plan.steps.insert(before, Step::Barrier(asks));
        }
    }

    pub(super) fn stray(&mut self) {
        if self.plan.is_none() || self.rendering {
            return;
        }
        let mut uses = Uses::default();
        uses.unnamed(CARD, true);
        let before = self.plan.as_ref().map_or(0, |plan| plan.steps.len());
        self.seal(Kind::Wall, Units::ALL, uses, Work::default(), None);
        if self.plan.as_ref().is_some_and(|plan| plan.steps.len() != before) {
            pengvin_probe::count!("d3d12x: passes that could not say what they touch", 1);
        }
    }

    pub(super) fn end_cmd(&mut self, vk: &backend::VkBackend) {
        if self.plan.is_none() {
            let ended = vk.try_end_command_buffer(self.cmd);
            self.record_result(ended);
            return;
        }
        self.stray();
        self.fill_sizes();
        self.seat_crowds();
        let Some(plan) = &mut self.plan else { return };
        let (steps, told) = (plan.take(), plan.followed.take());
        let family = allocator(self.allocator).and_then(|allocator| allocator.family());
        play::hand(self.cmd, steps, told, family);
    }

    pub(super) fn plainly<R>(&mut self, run: impl FnOnce(&mut Self) -> R) -> Option<R> {
        if self.plan.is_none() {
            return Some(run(self));
        }
        let vk = backend::get()?;
        let own = allocator(self.allocator)?.acquire_cmd();
        if own == 0 || self.begin_plain(vk, own).is_err() {
            return None;
        }
        let next = self.continuation(vk)?;
        self.outside_pass();
        self.end_cmd(vk);
        crate::d3d12x::sync::closed(self.cmd);
        let plan = self.plan.take();
        self.go_on(own);
        let out = run(self);
        self.outside_pass();
        self.quiesce();
        self.end_cmd(vk);
        crate::d3d12x::sync::closed(self.cmd);
        self.plan = plan;
        self.go_on(next);
        Some(out)
    }

    pub(super) fn plan_barrier(&mut self, asks: barriers::Asks) {
        let meets = |memory: Option<(u64, u64)>| {
            asks.iter().filter_map(|ask| ask.memory).any(|a| memory.is_none_or(|b| a.0 < b.1 && b.0 < a.1))
        };
        if self.pending_clears.iter().any(|clear| meets(attachment_memory(&clear.att))) {
            self.flush_pending_clears();
        }
        let Some(plan) = &mut self.plan else { return };
        asks.into_iter().for_each(|ask| plan.ask(ask));
    }

    pub(super) fn full_ask(&mut self) {
        let stale = SHOWN.with(Stale::CONSTANT).with(Stale::INDIRECT);
        self.ask(CARD, CARD, stale, EVERYTHING);
    }

    pub(super) fn twin_synced(&mut self, att: &BoundAttachment, copy: TwinCopy) -> bool {
        if self.plan.is_none() {
            return sync_twin(self.cmd, att, copy, true);
        }
        if att.twin.is_none() && att.stencil_twin.is_none() {
            return false;
        }
        let Some(memory) = attachment_memory(att) else {
            let done = sync_twin(self.cmd, att, copy, true);
            self.stray();
            return done;
        };
        if att.shared_shadow {
            let (from, to) = if copy == TwinCopy::FromDepth { (Units::DEPTH, TITLE) } else { (TITLE, Units::DEPTH) };
            self.ask(from, to, SHOWN, memory);
            return false;
        }
        let around = TITLE.with(Units::DEPTH);
        self.ask(around, Units::COPY, Stale::NONE, memory);
        let done = sync_twin(self.cmd, att, copy, false);
        let mut uses = Uses::default();
        span(&mut uses, memory, Units::COPY, true);
        self.seal(Kind::Copy, Units::COPY, uses, moved(memory.1 - memory.0), None);
        self.ask(Units::COPY, around, SHOWN, memory);
        done
    }

    pub(super) fn stage_words(&self, user: pipeline::StageUser, graphics: bool) -> [u32; 32] {
        let mut words = [0; 32];
        let own = match user.kind {
            pipeline::StageKind::Vertex => VERTEX,
            _ => SPILL,
        };
        self.place_words(&mut words, user, graphics, own);
        words
    }

    fn reached(&self, stage: &Arc<Stage>, first: u8, user: pipeline::StageUser, graphics: bool, units: Units, by: Gatherer<'_>) {
        let words = self.stage_words(user, graphics);
        let root = self.point(graphics).root;
        let start = spill_start(graphics);
        let data = self.user(graphics);
        let spill = &data[start..start + (root.spill as usize).min(data.len() - start)];
        let heaps = root.heap_words(self.descriptor_heaps);
        if let Some(lately) = by.lately {
            let table = if user.kind == pipeline::StageKind::Vertex { self.vb_table_va } else { 0 };
            let key = key_of(stage, first, &words, table, spill);
            let slot = &mut lately[(key >> 57) as usize % LATELY];
            if std::mem::replace(slot, key) == key {
                return;
            }
        }
        let given = Given {
            user: words,
            first,
            count: user.sgprs.min(32),
            spill,
            heaps: &heaps[..usize::from(root.spilled_heaps).min(2)],
            vertex: &self.vertex_buffers,
        };
        stage.gather(&given, units, by.follow, by.seen, by.uses);
    }

    pub(super) fn note_draw(&mut self, pso: &pipeline::PipelineState, call: DrawCall) {
        let Some(mut plan) = self.plan.take() else { return };
        let mut clock = sends::Clock::start();
        self.gather_draw(&mut plan, pso, call);
        clock.lap(Note::NameNs);
        self.plan = Some(plan);
    }

    pub(super) fn note_read(&mut self, memory: (u64, u64), units: Units) {
        if let Some(plan) = &mut self.plan {
            span(&mut plan.uses, memory, units, false);
        }
    }

    fn gather_draw(&self, plan: &mut Plan, pso: &pipeline::PipelineState, call: DrawCall) {
        let (elements, instances) = match call {
            DrawCall::Vertices { count, instances, .. } | DrawCall::Indexed { count, instances, .. } => (count, instances),
            DrawCall::Mesh([groups, ..]) => (groups.saturating_mul(192), 1),
            DrawCall::Indirect { kind, range, count, max } => {
                let last = match kind {
                    indirect::ARG_DISPATCH_MESH => 12,
                    indirect::ARG_DRAW => 16,
                    _ => 20,
                };
                plan.uses.add(range.address, range.stride * u64::from(max.saturating_sub(1)) + last, Units::FRONT, false);
                if count.address != 0 {
                    plan.uses.add(count.address, 4, Units::FRONT, false);
                }
                (0, 0)
            }
            DrawCall::Dispatch(_) | DrawCall::DispatchIndirect { .. } => return,
        };
        if call.indexed() && plan.index != self.index_buffer {
            plan.index = self.index_buffer;
            plan.uses.add(self.index_buffer.va, u64::from(self.index_buffer.size), Units::FRONT, false);
        }
        if let Some(depth) = &mut plan.depth {
            depth.written |= pso.writes_depth() || pso.writes_stencil();
        }
        plan.drawn = plan.drawn.saturating_add(1);
        let vertices = u64::from(elements) * u64::from(instances);
        plan.work.triangles = plan.work.triangles.saturating_add(vertices / 3);
        if elements != 0 && elements <= FEW && self.scissor_count != 0 {
            let rect = self.scissors[0].extent;
            plan.pixels = plan.pixels.saturating_add(u64::from(rect.width.min(16384)) * u64::from(rect.height.min(16384)));
        }
        let Some(reach) = pso.reach() else {
            let units = Units::GEOMETRY.with(Units::PIXEL);
            plan.uses.unnamed(units, false);
            plan.uses.constants(units);
            if pso.draws_store() {
                plan.uses.unnamed(units, true);
            }
            return;
        };
        if plan.lead.is_none() {
            let programs = self.graphics_resolved.held(self.graphics.resolved).map_or([0; 4], |held| held.bound.programs());
            let shown = programs.into_iter().rfind(|&id| id != 0).unwrap_or(0);
            plan.lead = Some((reach.family, shown));
        }
        for part in &reach.parts {
            let of = |pick: fn(pipeline::StageKind) -> bool| pso.users().iter().copied().find(|user| pick(user.kind));
            let (units, user) = match part.side {
                Side::Pixel => {
                    plan.pixel = plan.pixel.max(part.stage.code);
                    (Units::PIXEL, of(|kind| kind == pipeline::StageKind::Pixel))
                }
                Side::Low => {
                    plan.work.instructions = plan.work.instructions.saturating_add(vertices.saturating_mul(u64::from(part.stage.code / 4)));
                    (Units::GEOMETRY, of(|kind| {
                        matches!(kind, pipeline::StageKind::Vertex | pipeline::StageKind::Geometry | pipeline::StageKind::Mesh)
                    }))
                }
                Side::Other => (Units::GEOMETRY, None),
                Side::Compute => continue,
            };
            match user {
                Some(user) => {
                    let by = Gatherer { uses: &mut plan.uses, lately: Some(&mut *plan.lately), seen: Some(&mut plan.seen), follow: None };
                    self.reached(&part.stage, part.first, user, true, units, by);
                }
                None => {
                    plan.uses.unnamed(units, false);
                    plan.uses.constants(units);
                    if part.stage.writes {
                        plan.uses.unnamed(units, true);
                    }
                }
            }
        }
        if plan.uses.spans.len() > CROWD {
            plan.uses.settle();
        }
    }

    pub(super) fn begin_draws(&mut self, depth: Option<BoundAttachment>, cleared: [bool; 8], depth_cleared: u32) {
        if self.plan.is_none() {
            return;
        }
        self.stray();
        for slot in 0..self.rtv_count {
            if let Some(att) = self.rtvs[slot].filter(BoundAttachment::drawn) {
                self.follow_draws(&att, Units::COLOR);
            }
        }
        if let Some(att) = depth.filter(BoundAttachment::drawn) {
            self.follow_draws(&att, Units::DEPTH);
        }
        let predicate = self.predicate_at();
        let Some(plan) = &mut self.plan else { return };
        plan.over();
        for (att, cleared) in self.rtvs[..self.rtv_count].iter().zip(cleared) {
            if let Some(att) = att.filter(BoundAttachment::drawn) {
                target(&mut plan.uses, &att, Units::COLOR, cleared);
            }
        }
        plan.depth = depth.filter(BoundAttachment::drawn).map(|target| Depth {
            target,
            written: depth_cleared != 0,
            whole: depth_cleared == backend::vk_format_aspect(target.format),
        });
        if let Some(at) = predicate {
            plan.uses.add(at, 4, Units::FRONT, false);
        }
    }

    pub(super) fn seal_draws(&mut self) {
        let watched = self.watched();
        let (width, height, layers) = rendering_area(&self.rtvs[..self.rtv_count], self.read_depth.or(self.c2_pass).or(self.dsv));
        let colors = self.rtvs[..self.rtv_count].iter().flatten().filter(|att| att.drawn()).count() as u64;
        let Some(plan) = &mut self.plan else { return };
        let mut uses = std::mem::take(&mut plan.uses);
        let depths = u64::from(plan.depth.is_some());
        if let Some(depth) = plan.depth.take() {
            if depth.written {
                target(&mut uses, &depth.target, Units::DEPTH, depth.whole);
            } else if let Some(memory) = attachment_memory(&depth.target) {
                span(&mut uses, memory, Units::DEPTH, false);
            } else {
                uses.unnamed(Units::DEPTH, true);
            }
        }
        for at in watched {
            uses.add(at, 8, Units::PIXEL, true);
        }
        let area = if width == u32::MAX { 0 } else { u64::from(width) * u64::from(height) * u64::from(layers.max(1)) };
        let pixels = if plan.drawn > 2 * FEW { area.max(plan.pixels) } else { plan.pixels.min(4 * area.max(1)) };
        let mut work = plan.work;
        work.instructions = work.instructions.saturating_add(pixels.saturating_mul(u64::from(plan.pixel / 4)));
        work.bytes = work.bytes.saturating_add(pixels.saturating_mul(4 * (colors + depths)));
        let lead = plan.lead;
        plan.over();
        self.seal(Kind::Draws, Units::DRAWS, uses, work, lead);
    }

    pub(super) fn structures<R>(&mut self, builds: &[OwnedBuild], record: impl FnOnce(VkCommandBuffer) -> R) -> R {
        self.stray();
        let around = SHADING.with(BUILDS);
        self.ask(around, BUILDS, Stale::DATA, STRUCTURES);
        let out = record(self.cmd);
        let mut uses = Uses::default();
        inputs(builds, &mut uses);
        uses.structures(BUILDS, true);
        let triangles = builds.iter().flat_map(|build| &build.geometries).map(|geometry| match geometry {
            OwnedGeometry::Triangles { index_count, vertex_count, .. } => u64::from((*index_count).max(*vertex_count)) / 3,
            OwnedGeometry::Aabbs { count, .. } => *count,
        });
        let instances: u64 = builds.iter().filter(|build| build.is_tlas).map(|build| u64::from(build.num_descs)).sum();
        let work = moved(64 * (triangles.sum::<u64>() + instances));
        self.seal(Kind::Build, BUILDS, uses, work, Some((Family::Rays, 0)));
        self.ask(BUILDS, around, Stale::DATA, STRUCTURES);
        out
    }

    pub(super) fn launch(&mut self, pso: &pipeline::PipelineState, threads: Option<[u32; 3]>, call: DrawCall) {
        use crate::external::rr::{self, Role};
        const THREADS: usize = pengvin_shader::spirv::DISPATCH_THREADS as usize;
        const VARIANT: usize = pengvin_shader::spirv::VARIANT as usize;
        let (Some(args), Some(program)) = (pso.dispatch, pso.compact_compute()) else { return };
        let empty = matches!(call, DrawCall::Dispatch(groups) if groups.contains(&0))
            || matches!(call, DrawCall::DispatchIndirect { count: 0, .. });
        self.note_dispatch(pso);
        if let Some(role) = pso.regeneration {
            self.note_fog(pso, role, call);
        }
        if let Some(role) = pso.regeneration.filter(|&role| !empty && threads.is_none() && rr::wants(role)) {
            match role {
                Role::Rays(part) => rr::traced(part),
                _ => {
                    self.plainly(|list| {
                        if !list.regenerate(pso, role, call) {
                            list.dispatch_here(pso, threads, call);
                        }
                    });
                    return;
                }
            }
        }
        if !self.resolve_compute(pso, threads.is_some()) {
            return;
        }
        self.end_rendering();
        self.stray();
        let Some(mut plan) = self.plan.take() else { return };
        let mut clock = sends::Clock::start();
        let mut uses = Uses::default();
        let mut units = Units::COMPUTE;
        if let DrawCall::DispatchIndirect { va, stride, count } = call
            && count != 0
        {
            units = units.with(Units::FRONT);
            uses.add(va, stride * u64::from(count - 1) + 12, Units::FRONT, false);
        }
        if let Some(at) = self.predicate_at() {
            uses.add(at, 4, Units::FRONT, false);
        }
        let mut work = Work::default();
        let mut lead = (Family::Other, program.code.program_id());
        uses.ticket = plan.followed.open();
        match pso.reach() {
            Some(reach) => {
                lead.0 = reach.family;
                for part in &reach.parts {
                    let by = Gatherer { uses: &mut uses, lately: None, seen: None, follow: Some(&mut plan.followed) };
                    self.reached(&part.stage, part.first, args.user, false, Units::COMPUTE, by);
                    if let DrawCall::Dispatch(groups) = call {
                        let invocations = groups.into_iter().chain(args.threads).fold(1u64, |n, x| n.saturating_mul(u64::from(x)));
                        work.instructions = invocations.saturating_mul(u64::from(part.stage.code / 4));
                        work.ray_tests = if part.stage.rays() { invocations } else { 0 };
                    }
                }
            }
            None => {
                uses.unnamed(Units::COMPUTE, false);
                uses.unnamed(Units::COMPUTE, true);
                uses.constants(Units::COMPUTE);
            }
        }
        self.plan = Some(plan);
        clock.lap(Note::NameNs);
        let slot = usize::from(self.compute.resolved);
        let Some(held) = self.compute_resolved.slots.get(slot).and_then(|slot| slot.held.clone()) else { return };
        let special = held.bound.compute_special;
        if special && counts_luminance(held.bound.programs()[0]) {
            let unnamed = !uses.unnamed_reads.with(uses.unnamed_writes).is_empty();
            let met: smallvec::SmallVec<[_; 8]> = uses.spans.iter().map(|used| (used.start, used.end)).chain(unnamed.then_some(EVERYTHING)).collect();
            met.into_iter().for_each(|memory| self.ask(Units::COMPUTE, Units::COMPUTE, SHOWN, memory));
        }
        if special || !held.bound.roots().is_empty() || !self.outside_queries_and_predication() {
            self.foreign = false;
            self.dispatch_here(pso, threads, call);
            let ours = self.foreign;
            if ours {
                uses.unnamed(CARD, true);
            }
            if !self.outside_queries_and_predication() {
                units = units.with(Units::GEOMETRY);
            }
            self.seal(if ours { Kind::Wall } else { Kind::Compute }, units, uses, work, Some(lead));
            return;
        }
        let bound = self.compute_material(&held, pso, threads, call);
        let shader = bound.shaders()[0];
        let programs = bound.programs();
        let mut root = [0; 64];
        let mut bytes = 4 * THREADS as u32;
        if let Some(threads) = threads {
            root[THREADS..THREADS + 3].copy_from_slice(&threads);
            bytes += 12;
        }
        if let Some(variant) = bound.variant() {
            let words = variant.words();
            root[VARIANT..VARIANT + words.len()].copy_from_slice(words);
            bytes = 4 * (VARIANT + words.len()) as u32;
        }
        self.binds.bound(false, self.draws_recorded, programs);
        super::super::waves::dispatched(shader, programs[0]);
        self.fill_stage_file(&mut root[..32], args.user, false);
        let sized = if threads.is_none() { self.size_later(&mut uses, call) } else { None };
        let launch = Launch {
            program: Arc::clone(program),
            pso: pso.serial,
            bound: held,
            shader,
            root,
            bytes,
            threads,
            call,
            sized,
            tag: self.calls,
        };
        if self.crowd(pso, &launch, &mut uses) {
            return;
        }
        let Some(plan) = &mut self.plan else { return };
        let pass = plan.pass(Kind::Compute, units, uses, work, Some(lead), Body::Launch(Box::new(launch)));
        plan.step(pass);
    }

    pub(super) fn plan_copy(&mut self, kind: Kind, units: Units, reads: Memory, writes: Memory, bytes: u64) {
        if self.plan.is_none() {
            return;
        }
        let mut uses = Uses::default();
        reads.used(&mut uses, units, false);
        writes.used(&mut uses, units, true);
        self.seal(kind, units, uses, moved(bytes), None);
    }

    pub(super) fn plan_retiles(&mut self, jobs: Vec<textures::RetileJob>) {
        self.stray();
        let spans: Option<Vec<_>> = jobs.iter().map(textures::RetileJob::memory).collect();
        let mut uses = Uses::default();
        if spans.is_none() {
            uses.unnamed(RETILES, true);
        }
        let spans = spans.unwrap_or_else(|| vec![EVERYTHING]);
        for &memory in &spans {
            self.ask(CARD, RETILES, Stale::DATA, memory);
            if memory != EVERYTHING {
                span(&mut uses, memory, RETILES, true);
            }
        }
        let mut used = textures::RetileHold::with_capacity(jobs.len());
        textures::time_retiles(self.cmd, &jobs);
        used.record(self.cmd, jobs);
        crate::d3d12x::sync::hold(self.cmd, used);
        let bytes = uses.spans.iter().map(|used| used.end - used.start).sum();
        self.seal(Kind::Copy, RETILES, uses, moved(bytes), None);
        for memory in spans {
            self.ask(RETILES, CARD, SHOWN, memory);
        }
    }

    pub(super) fn seal_clears(&mut self, cleared: impl IntoIterator<Item = (BoundAttachment, bool, bool)>) {
        if self.plan.is_none() {
            return;
        }
        let mut uses = Uses::default();
        for (att, depth, whole) in cleared {
            let units = if depth { Units::DEPTH } else { Units::COLOR };
            self.follow_draws(&att, units);
            target(&mut uses, &att, units, whole);
        }
        if let Some(at) = self.predicate_at() {
            uses.add(at, 4, Units::FRONT, false);
        }
        self.seal(Kind::Clear, Units::NONE, uses, Work::default(), None);
    }

    fn follow_draws(&mut self, att: &BoundAttachment, units: Units) {
        let memory = attachment_memory(att).unwrap_or(EVERYTHING);
        self.ask(units, units, Stale::NONE, memory);
    }

    pub(super) fn order_attachments(&mut self) {
        if self.plan.is_none() {
            barriers::order_attachments(self.cmd);
        }
    }

    pub(super) fn before_wipe(&mut self, memory: Memory) {
        if self.plan.is_some() {
            self.ask(CARD, WIPES, Stale::NONE, memory.span());
        } else {
            barriers::uav_pre_clear_barrier(self.cmd, self.barrier_queue(), &mut self.dirty_stages);
        }
    }

    pub(super) fn after_wipe(&mut self, memory: Memory, alone: Option<(backend::VkImage, backend::VkImageSubresourceRange)>) {
        let queue = self.barrier_queue();
        match alone {
            _ if self.plan.is_some() => self.ask(WIPES, CARD, SHOWN, memory.span()),
            Some((image, range)) => barriers::uav_clear_image_barrier(self.cmd, queue, image, range, &mut self.dirty_stages),
            None => barriers::uav_clear_barrier(self.cmd, queue, &mut self.dirty_stages),
        }
    }

    pub(super) fn before_asks(&mut self) {
        self.flush_mesh_rows();
        self.pause_rendering_keep_clears();
        self.rest();
    }

    pub(super) fn plan_groups(&mut self, groups: &[barriers::D3d12BarrierGroup], queue: backend::QueueKind) {
        let mut asks = barriers::Asks::new();
        let read = barriers::asks_of_groups(groups, &mut asks);
        self.before_asks();
        if super::super::texture_layers::any() {
            barriers::left_by_groups(groups, |res| self.lay_over(res));
        }
        let contents = barriers::contents(groups, queue);
        if let barriers::Contents::Wiped(wipes) = contents {
            self.flush_pending_clears();
            wipes.into_iter().for_each(|wipe| self.plan_wipe(wipe));
        } else if matches!(contents, barriers::Contents::Recorded) {
            self.flush_pending_clears();
            self.stray();
            let mut settled = Vec::new();
            barriers::record_barrier_groups(
                self.cmd, groups, queue, barriers::PausedPass::default(), &mut self.dirty_stages, &mut settled,
                #[cfg(feature = "frame-work")]
                None,
            );
            self.stray();
            if super::super::readback::has_targets() {
                settled.into_iter().for_each(|image| self.note_readback_image(image));
            }
        }
        if !read {
            self.run_batch();
            self.full_ask();
        }
        self.plan_barrier(asks);
        self.cross_groups(groups);
    }

    fn plan_wipe(&mut self, wipe: barriers::Wipe) {
        let Some(vk) = backend::get() else { return };
        let memory = if wipe.whole { Memory::from(wipe.memory).whole() } else { Memory::from(wipe.memory) };
        self.stray();
        self.before_wipe(memory);
        match wipe.value {
            Some(value) => {
                self.own_site(InternalSite::ClearColorImage);
                unsafe { (vk.ctx.dev.cmd_clear_color_image)(self.cmd, wipe.image, backend::VK_IMAGE_LAYOUT_GENERAL, &value, 1, &wipe.range) };
                self.plan_copy(Kind::Clear, WIPES, Memory::Nowhere, memory, memory.bytes());
            }
            None => {
                wipe.begin(self.cmd);
                let mut uses = Uses { kept: true, ..Uses::default() };
                memory.used(&mut uses, Units::COPY, true);
                self.seal(Kind::Clear, Units::COPY, uses, Work::default(), None);
            }
        }
        self.after_wipe(memory, None);
        if wipe.value.is_some() {
            self.note_readback_image(wipe.image);
        }
    }

    pub(super) fn plan_marker(&mut self, dst: u64, bytes: u64) {
        let units = Units::FRONT.with(Units::HOST);
        let mut uses = Uses::default();
        uses.add(dst, bytes, units, true);
        self.seal(Kind::Wall, units, uses, Work::default(), None);
    }

    pub(super) fn plan_clocks(&mut self, told: impl IntoIterator<Item = u64>) {
        let units = Units::COPY.with(Units::FRONT).with(Units::HOST);
        let mut uses = Uses::default();
        told.into_iter().for_each(|at| uses.add(at, 8, units, true));
        self.seal(Kind::Wall, units, uses, Work::default(), None);
    }

    pub(super) fn fresh_mask(&self) -> Option<u64> {
        if self.plan.is_some() { None } else { Some(sample_mask::ALL) }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Memory {
    Nowhere,
    Unknown,
    Part(u64, u64),
    Whole(u64, u64),
}

impl From<Option<(u64, u64)>> for Memory {
    fn from(span: Option<(u64, u64)>) -> Self {
        span.map_or(Self::Unknown, |(start, end)| Self::Part(start, end))
    }
}

impl Memory {
    pub(super) fn whole(self) -> Self {
        match self {
            Self::Part(start, end) => Self::Whole(start, end),
            other => other,
        }
    }

    pub(super) fn bytes(self) -> u64 {
        match self {
            Self::Part(start, end) | Self::Whole(start, end) => end.saturating_sub(start),
            Self::Nowhere | Self::Unknown => USUAL,
        }
    }

    pub(super) fn span(self) -> (u64, u64) {
        match self {
            Self::Part(start, end) | Self::Whole(start, end) => (start, end),
            Self::Nowhere | Self::Unknown => EVERYTHING,
        }
    }

    fn used(self, uses: &mut Uses, units: Units, write: bool) {
        match self {
            Self::Nowhere => {}
            Self::Unknown => uses.unnamed(units, write),
            Self::Whole(start, end) if write => uses.cover(start, end.saturating_sub(start), units),
            Self::Part(start, end) | Self::Whole(start, end) => uses.add(start, end.saturating_sub(start), units, write),
        }
    }
}

pub(super) fn counts_luminance(program: u32) -> bool {
    use super::super::objects::{COUNT_LUMINANCE, REDUCE_LUMINANCE};
    matches!(program, COUNT_LUMINANCE | REDUCE_LUMINANCE)
}

struct Gatherer<'a> {
    uses: &'a mut Uses,
    lately: Option<&'a mut [u64; LATELY]>,
    seen: Option<&'a mut Seen>,
    follow: Option<&'a mut Followed>,
}
