
use std::cell::Cell;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::staged::Staged;
use super::{
    COPIES, HostOp, HostTexture, HostTextures, Model, NOT_RECORDED, REGIONS, RETILES, SHOWS, Shown,
    UNSHOWN, UPLOADS,
};
use crate::d3d12x::slot_map::FastHasher;
use crate::d3d12x::streamed_textures::{CopyRange, Op};
use crate::vk::ffi::*;
use crate::vk::image::{NativeImage, RetileViews};
use crate::vk::retile::{GpuRetiler, cmd_image_barriers, image_transition};

pub trait ShowSeam {
    fn shows(
        &mut self,
        handle: u64,
        first: u32,
        texture: &Arc<HostTexture>,
        order: u64,
        pending: bool,
    );

    fn shows_batch(&mut self, shows: &[Show], pending: bool) {
        for show in shows {
            self.shows(show.handle, show.first, &show.texture, show.order, pending);
        }
    }
}

pub struct Show {
    pub order: u64,
    pub handle: u64,
    pub first: u32,
    pub texture: Arc<HostTexture>,
    /// When the show was recorded (instrumentation).
    pub recorded: std::time::Instant,
}

#[must_use = "the shows are made with Shows::made once their submission is sent or retired"]
pub struct Shows {
    shows: Vec<Show>,
    owner: Arc<HostTextures>,
}

impl Shows {
    pub fn is_empty(&self) -> bool {
        self.shows.is_empty()
    }

    pub fn made(self, seam: &mut dyn ShowSeam, pending: bool) {
        let owner = &self.owner;
        publish(owner, &self.shows, seam, pending);
        owner.move_shows(
            self.shows.iter().map(|s| &*s.texture),
            Shown::Submitted,
            Shown::Made,
        );
    }
}

fn publish(owner: &HostTextures, shows: &[Show], seam: &mut dyn ShowSeam, pending: bool) {
    owner.count(SHOWS, shows.len() as u64);
    if shows.is_empty() {
        return;
    }
    let _publish = pengvin_core::measurement::instruments::span_us("stream.views_us");
    if let Some(m) = pengvin_core::measurement::instruments::metric("stream.views") {
        m.record(shows.len() as f64);
    }
    seam.shows_batch(shows, pending);
}

/// the level views an upload writes through.
struct Written {
    texture: Arc<HostTexture>,
    views: Arc<RetileViews>,
}

impl Written {
    fn hold(texture: &Arc<HostTexture>) -> Option<Self> {
        let views = texture.image()?.hold_retile_views();
        Some(Self { texture: texture.clone(), views })
    }
}

#[must_use = "what the ops hold is kept until the card is done with their submission"]
#[derive(Default)]
pub struct Sent {
    written: Vec<Written>,
    _textures: Vec<Arc<HostTexture>>,
    _staged: Vec<Staged>,
    _images: Vec<Arc<NativeImage>>,
}

impl Drop for Sent {
    fn drop(&mut self) {
        for Written { texture, views } in self.written.drain(..) {
            if let Some(image) = texture.image() {
                image.release_retile_views(views);
            }
        }
    }
}

#[must_use = "the shows are made with Recorded::submitted"]
pub struct Recorded<'m> {
    ops: Vec<HostOp>,
    shows: Vec<Show>,
    made: Vec<Show>,
    textures: Vec<Arc<HostTexture>>,
    inited: Vec<usize>,
    unwritten: Vec<Arc<HostTexture>>,
    images: Vec<Arc<NativeImage>>,
    written: Vec<Written>,
    tally: Tally,
    owner: Arc<HostTextures>,
    model: &'m Model,
}

#[derive(Default)]
struct Tally([u64; 6]);

const TALLIED: [usize; 6] = [UPLOADS, RETILES, COPIES, REGIONS, NOT_RECORDED, UNSHOWN];

impl Tally {
    fn add(&mut self, what: usize, n: u64) {
        let i = TALLIED.iter().position(|&w| w == what).expect("a tallied count");
        self.0[i] += n;
    }
}

#[cfg(debug_assertions)]
thread_local! {
    static HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(crate) fn recorded_held() -> bool {
    #[cfg(debug_assertions)]
    {
        HELD.with(|n| n.get() > 0)
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}

impl Recorded<'_> {
    #[cfg(test)]
    pub(crate) fn inited(&self) -> Vec<u64> {
        self.inited.iter().map(|&i| self.textures[i].id()).collect()
    }

    pub fn make_now(&mut self, seam: &mut dyn ShowSeam, now: impl Fn(u64) -> bool, pending: bool) {
        let made: Vec<Show> = self.shows.extract_if(.., |s| now(s.handle)).collect();
        publish(&self.owner, &made, seam, pending);
        self.made.extend(made);
    }

    pub fn submitted(mut self) -> (Sent, Shows) {
        for s in &self.shows {
            self.model.stage_fold(
                crate::d3d12x::streamed_textures::STAGE_REC_SUB,
                s.recorded.elapsed().as_nanos() as u64,
            );
        }
        let shows = std::mem::take(&mut self.shows);
        let made = std::mem::take(&mut self.made);
        let owner = self.owner.clone();
        for (&what, &n) in TALLIED.iter().zip(&std::mem::take(&mut self.tally).0) {
            if n != 0 {
                owner.count(what, n);
                let name = match what {
                    UPLOADS => "stream.uploads",
                    RETILES => "stream.retiles",
                    COPIES => "stream.copies",
                    _ => continue,
                };
                if let Some(m) = pengvin_core::measurement::metric(name) {
                    m.record(n as f64);
                }
            }
        }
        if !shows.is_empty() {
            owner.move_shows(
                shows.iter().map(|s| &*s.texture),
                Shown::Recorded,
                Shown::Submitted,
            );
        }
        if !made.is_empty() {
            owner.move_shows(made.iter().map(|s| &*s.texture), Shown::Recorded, Shown::Made);
        }
        self.inited.clear();
        for texture in std::mem::take(&mut self.unwritten) {
            texture.mark_unwritten();
        }
        let staged = std::mem::take(&mut self.ops)
            .into_iter()
            .filter_map(|op| match op {
                Op::Upload { upload, .. } => Some(upload),
                _ => None,
            })
            .collect();
        let sent = Sent {
            written: std::mem::take(&mut self.written),
            _textures: std::mem::take(&mut self.textures),
            _staged: staged,
            _images: std::mem::take(&mut self.images),
        };
        (sent, Shows { shows, owner })
    }
}

impl Drop for Recorded<'_> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        HELD.with(|n| n.set(n.get() - 1));
        if !self.shows.is_empty() || !self.made.is_empty() {
            self.owner.move_shows(
                self.shows.iter().chain(&self.made).map(|s| &*s.texture),
                Shown::Recorded,
                Shown::No,
            );
        }
        for &i in &self.inited {
            self.textures[i].forget_init();
        }
        for texture in &self.unwritten {
            texture.forget_unwritten();
        }
        self.model.requeue(std::mem::take(&mut self.ops));
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Init(Vec<usize>),
    Upload(usize),
    Barrier,
    Copy(usize),
    Shows(usize),
}

pub(super) fn plan<T, U>(
    ops: &[Op<T, U>],
    mut fresh: impl FnMut(&Arc<T>) -> bool,
) -> (Vec<Step>, Vec<Arc<T>>) {
    let mut textures = Vec::with_capacity(ops.len());
    let mut copies = 0;
    #[derive(Default)]
    struct Access {
        read: Cell<usize>,
        written: Cell<usize>,
    }
    let mut access = HashMap::<_, _, BuildHasherDefault<FastHasher<32>>>::with_capacity_and_hasher(
        ops.len(),
        Default::default(),
    );
    let mut init = Vec::new();
    let mut batch = 1;
    let mut name = |t: &Arc<T>, uploaded: bool| {
        let entry = access.entry(Arc::as_ptr(t)).or_insert_with(|| {
            if fresh(t) {
                init.push(textures.len());
            }
            textures.push(t.clone());
            Access::default()
        });
        if uploaded {
            entry.written.set(batch);
        }
    };
    for op in ops {
        match op {
            Op::Upload { into, .. } => name(into, true),
            Op::Copy { from, into, .. } => {
                copies += 1;
                name(from, false);
                name(into, false);
            }
            Op::Shows { texture, .. } => name(texture, false),
        }
    }
    let mut steps = Vec::with_capacity(ops.len() + copies + 2);
    if !init.is_empty() {
        steps.push(Step::Init(init));
    }
    for (i, op) in ops.iter().enumerate() {
        if matches!(op, Op::Upload { .. }) {
            steps.push(Step::Upload(i));
        }
    }
    let copy_ops = ops.iter().enumerate().filter_map(|(i, op)| match op {
        Op::Copy { from, into, .. } => Some((i, from, into)),
        _ => None,
    });
    for (i, from, into) in copy_ops.take(copies) {
        let from = &access[&Arc::as_ptr(from)];
        let into = &access[&Arc::as_ptr(into)];
        if from.written.get() == batch || into.written.get() == batch || into.read.get() == batch {
            steps.push(Step::Barrier);
            batch += 1;
        }
        from.read.set(batch);
        into.written.set(batch);
        steps.push(Step::Copy(i));
    }
    if matches!(steps.last(), Some(Step::Upload(_) | Step::Copy(_))) {
        steps.push(Step::Barrier);
    }
    steps.extend(
        (0..ops.len())
            .filter(|&i| matches!(ops[i], Op::Shows { .. }))
            .map(Step::Shows),
    );
    (steps, textures)
}

impl HostTextures {
    pub fn record<'m>(
        self: &Arc<Self>,
        model: &'m Model,
        retiler: &GpuRetiler,
        cmd: VkCommandBuffer,
        ops: Vec<HostOp>,
    ) -> Recorded<'m> {
        let ctx = self.ctx;
        let _record = if ops.is_empty() {
            None
        } else {
            pengvin_core::measurement::instruments::span_us("stream.record_us")
        };
        let (steps, textures) = plan(&ops, |t| t.take_init());
        let mut inited = Vec::new();
        let mut unwritten: Vec<Arc<HostTexture>> = Vec::new();
        let mut images = Vec::new();
        let mut written = Vec::new();
        let mut regions = Vec::new();
        let mut tally = Tally::default();
        let mut last_pipeline = VK_NULL_HANDLE;
        let first_show = steps.partition_point(|step| !matches!(step, Step::Shows(_)));
        let mut shows = Vec::with_capacity(steps.len() - first_show);
        let mut leave_out = |t: &Arc<HostTexture>| {
            if t.take_unwritten() {
                unwritten.push(t.clone());
            }
        };
        for step in steps {
            match step {
                Step::Init(which) => {
                    let mut barriers = Vec::with_capacity(which.len());
                    inited = which;
                    for &i in &inited {
                        let Some(image) = textures[i].image() else {
                            leave_out(&textures[i]);
                            continue;
                        };
                        barriers.push(image_transition(
                            image.image,
                            image.format_info.aspect_mask(),
                            VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_2_NONE,
                            VK_ACCESS_2_NONE,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                        ));
                    }
                    cmd_image_barriers(ctx, cmd, &barriers);
                }
                Step::Upload(i) => {
                    if let Op::Upload { into, upload } = &ops[i] {
                        written.extend(Written::hold(into));
                        let pipeline = &mut last_pipeline;
                        let _timer =
                            pengvin_core::measurement::instruments::sum_ns("stream.upload_ns");
                        let whole = self.record_upload(
                            retiler,
                            cmd,
                            into,
                            upload,
                            pipeline,
                            &mut images,
                            &mut tally,
                        );
                        if !whole {
                            leave_out(into);
                        }
                    }
                }
                Step::Barrier => self.ctx.memory_barrier(cmd),
                Step::Copy(i) => {
                    if let Op::Copy { from, into, range } = &ops[i] {
                        let whole =
                            self.record_copy(cmd, from, into, range, &mut regions, &mut tally);
                        if !whole || from.left_out() {
                            leave_out(into);
                        }
                    }
                }
                Step::Shows(i) => {
                    if let Op::Shows {
                        handle,
                        first,
                        texture,
                        queued,
                    } = &ops[i]
                    {
                        if texture.left_out() {
                            tally.add(UNSHOWN, 1);
                            tracing::warn!(
                                handle = format_args!("{handle:#x}"),
                                first,
                                texture = texture.id(),
                                "streamed textures: a show left out: a retile or a copy into its \
                                 texture was not recorded"
                            );
                            continue;
                        }
                        model.stage_fold(
                            crate::d3d12x::streamed_textures::STAGE_OPQ_REC,
                            queued.elapsed().as_nanos() as u64,
                        );
                        shows.push(Show {
                            order: self.next_show.fetch_add(1, Relaxed) + 1,
                            handle: *handle,
                            first: *first,
                            texture: texture.clone(),
                            recorded: std::time::Instant::now(),
                        });
                    }
                }
            }
        }
        if !shows.is_empty() {
            self.move_shows(
                shows.iter().map(|s| &*s.texture),
                Shown::No,
                Shown::Recorded,
            );
        }
        #[cfg(debug_assertions)]
        HELD.with(|n| n.set(n.get() + 1));
        Recorded {
            ops,
            shows,
            made: Vec::new(),
            textures,
            inited,
            unwritten,
            images,
            written,
            tally,
            owner: self.clone(),
            model,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_upload(
        &self,
        retiler: &GpuRetiler,
        cmd: VkCommandBuffer,
        into: &HostTexture,
        upload: &Staged,
        last_pipeline: &mut VkPipeline,
        images: &mut Vec<Arc<NativeImage>>,
        tally: &mut Tally,
    ) -> bool {
        tally.add(UPLOADS, 1);
        let Some(image) = into.image() else {
            tally.add(NOT_RECORDED, 1);
            return false;
        };
        let mut target = retiler.upload(cmd, upload.image_at, image, &upload.layout, last_pipeline);
        let mut batched = true;
        let mut whole = true;
        let mut at = 0;
        while at < upload.runs.len() {
            if batched && at + 1 < upload.runs.len() {
                let mut batch = target.batch(upload.runs[at..].iter().map(|run| {
                    let mip = run.level.checked_sub(upload.shift)?;
                    let dst = run.level.checked_sub(into.first())?;
                    (run.slice == 0 && run.count == 1).then_some((mip, dst))
                }));
                let len = batch.levels().len();
                if len >= 2 {
                    match batch.record() {
                        Ok(()) => {
                            tally.add(RETILES, len as u64);
                            at += len;
                            continue;
                        }
                        Err(why) => {
                            batched = false;
                            tracing::debug!(%why, levels = ?batch.levels(), "streamed textures: retiles recorded one by one, not batched");
                        }
                    }
                }
            }
            let run = &upload.runs[at];
            at += 1;
            let (Some(dst), Some(mip)) = (
                run.level.checked_sub(into.first()),
                run.level.checked_sub(upload.shift),
            ) else {
                tally.add(NOT_RECORDED, 1);
                whole = false;
                continue;
            };
            match target.level(mip, dst, run.slice, run.count, images) {
                Ok(()) => tally.add(RETILES, 1),
                Err(why) => {
                    tally.add(NOT_RECORDED, 1);
                    whole = false;
                    tracing::warn!(%why, level = run.level, "streamed textures: a retile not recorded");
                }
            }
        }
        whole
    }

    fn record_copy(
        &self,
        cmd: VkCommandBuffer,
        from: &HostTexture,
        into: &HostTexture,
        range: &CopyRange,
        regions: &mut Vec<VkImageCopy2>,
        tally: &mut Tally,
    ) -> bool {
        let (Some(src), Some(dst)) = (from.image(), into.image()) else {
            tally.add(NOT_RECORDED, 1);
            return false;
        };
        let three_d = dst.desc.image_type == VK_IMAGE_TYPE_3D;
        let aspect = dst.format_info.aspect_mask();
        regions.clear();
        let mut whole = true;
        for level in range.levels.clone() {
            let (Some(src_level), Some(dst_level)) = (
                level.checked_sub(from.first()),
                level.checked_sub(into.first()),
            ) else {
                tally.add(NOT_RECORDED, 1);
                whole = false;
                continue;
            };
            if src_level >= src.desc.mip_levels || dst_level >= dst.desc.mip_levels {
                tally.add(NOT_RECORDED, 1);
                whole = false;
                continue;
            }
            let (width, height, depth) = dst.mip_extent(dst_level);
            let layers = |mip_level| VkImageSubresourceLayers {
                aspectMask: aspect,
                mipLevel: mip_level,
                baseArrayLayer: 0,
                layerCount: if three_d { 1 } else { range.slices },
            };
            regions.push(VkImageCopy2::whole(layers(src_level), layers(dst_level), [width, height, depth]));
        }
        if regions.is_empty() {
            return whole;
        }
        // SAFETY: both images live (the ops hold them) and in the general layout.
        unsafe { self.ctx.copy_image(cmd, (src.image, VK_IMAGE_LAYOUT_GENERAL), (dst.image, VK_IMAGE_LAYOUT_GENERAL), &regions) };
        tally.add(COPIES, 1);
        tally.add(REGIONS, regions.len() as u64);
        whole
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Ops = Vec<Op<u32, ()>>;

    fn t(n: u32) -> Arc<u32> {
        Arc::new(n)
    }

    fn up(into: &Arc<u32>) -> Op<u32, ()> {
        Op::Upload {
            into: into.clone(),
            upload: (),
        }
    }

    fn copy(from: &Arc<u32>, into: &Arc<u32>) -> Op<u32, ()> {
        Op::Copy {
            from: from.clone(),
            into: into.clone(),
            range: CopyRange { levels: 4..5, slices: 1 },
        }
    }

    fn shows(handle: u64, texture: &Arc<u32>) -> Op<u32, ()> {
        Op::Shows {
            handle,
            first: 0,
            texture: texture.clone(),
            queued: std::time::Instant::now(),
        }
    }

    fn fresh_all(_: &Arc<u32>) -> bool {
        true
    }

    #[test]
    fn a_growth_uploads_then_copies_the_kept_levels_then_shows() {
        let (old, new) = (t(1), t(2));
        let ops: Ops = vec![up(&new), up(&new), copy(&old, &new), shows(7, &new)];
        let (steps, textures) = plan(&ops, |t| **t == 2);
        assert_eq!(textures.iter().map(|t| **t).collect::<Vec<_>>(), [2, 1]);
        use Step::*;
        assert_eq!(
            steps,
            [
                Init(vec![0]),
                Upload(0),
                Upload(1),
                Barrier,
                Copy(2),
                Barrier,
                Shows(3)
            ]
        );
    }

    #[test]
    fn changes_completing_in_one_take_keep_their_order() {
        let (t1, t2, t3) = (t(1), t(2), t(3));
        let ops: Ops = vec![
            up(&t2),
            up(&t1),
            shows(5, &t1),
            copy(&t1, &t2),
            shows(5, &t2),
            copy(&t2, &t3),
            shows(5, &t3),
        ];
        let (steps, textures) = plan(&ops, fresh_all);
        use Step::*;
        assert_eq!(textures.len(), 3);
        assert_eq!(
            steps,
            [
                Init(vec![0, 1, 2]),
                Upload(0),
                Upload(1),
                Barrier,
                Copy(3),
                Barrier,
                Copy(5),
                Barrier,
                Shows(2),
                Shows(4),
                Shows(6),
            ]
        );
    }
}
