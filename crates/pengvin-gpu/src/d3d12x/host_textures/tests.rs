use std::sync::Arc;
use pengvin_probe::Mutex;

use pengvin_formats::texture::{Desc, Dimension, Layout, Pipes, Swizzle};

use super::pieces::place;
use super::send::{Recorded, Sent, ShowSeam};
use super::{HostOp, HostTexture, HostTextures, Model, Retiring, Shown};
use crate::d3d12x::streamed_textures::{Destination, Kind, Op, Premise, Range};
use crate::vk::context::VkContext;
use crate::vk::ffi::*;
use crate::vk::image::NativeImageDesc;
use crate::vk::retile::GpuRetiler;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i as u64 + 1) as usize);
        }
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(8) {
            chunk.copy_from_slice(&self.next().to_le_bytes()[..chunk.len()]);
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    name: &'static str,
    dxgi: u32,
    element_bytes: u32,
    block: u32,
    side: u32,
    swizzle: Swizzle,
    xor: u32,
    slices: u32,
    cube: bool,
    depth: u32,
}

const FORMATS: [(&str, u32, u32, u32); 4] = [
    ("BC1", 71, 8, 4),
    ("BC3", 77, 16, 4),
    ("BC7", 98, 16, 4),
    ("RGBA8", 28, 4, 1),
];

const BC7: usize = 2;
// BC3 shares BC7's element and block size, so it lays out the same.
const LAYOUTS: [usize; 3] = [0, BC7, 3];

const SIDES: [(u32, Swizzle, u32); 3] = [
    (64, Swizzle::SW_4KB_S, 0),
    (256, Swizzle::SW_64KB_S, 0),
    (2048, Swizzle::SW_64KB_R_X, 0x0B),
];

impl Case {
    fn new(format: usize, side: usize) -> Self {
        let (name, dxgi, element_bytes, block) = FORMATS[format];
        let (side, swizzle, xor) = SIDES[side];
        Self {
            name,
            dxgi,
            element_bytes,
            block,
            side,
            swizzle,
            xor,
            slices: 1,
            cube: false,
            depth: 1,
        }
    }

    fn array(self, slices: u32) -> Self {
        Self { slices, ..self }
    }

    fn cube(self) -> Self {
        Self {
            slices: 6,
            cube: true,
            ..self
        }
    }

    fn levels(&self) -> u32 {
        32 - self.side.leading_zeros()
    }

    fn full(&self) -> NativeImageDesc {
        if self.depth > 1 {
            return NativeImageDesc::tex3d(
                self.dxgi,
                self.side,
                self.side,
                self.depth,
                self.levels(),
            );
        }
        NativeImageDesc {
            is_cube: self.cube,
            ..NativeImageDesc::tex2d_array(
                self.dxgi,
                self.side,
                self.side,
                self.slices,
                self.levels(),
            )
        }
    }

    fn layout(&self) -> Layout {
        let desc = Desc {
            dimension: if self.depth > 1 {
                Dimension::Tex3d
            } else {
                Dimension::Tex2d
            },
            width: self.side,
            height: self.side,
            depth: self.slices.max(self.depth),
            mips: self.levels(),
            element_bytes: self.element_bytes,
            block: self.block,
            samples: 1,
            swizzle: self.swizzle,
        };
        Layout::for_gpu(&desc, Pipes::SERIES_X, self.xor).expect("a console layout")
    }

    fn range(&self, layout: &Layout, first: u32) -> Range {
        Range {
            kind: Kind::InPlace,
            texinfo: 0x1000,
            class: 0,
            desc: [0; 14],
            first,
            size: layout.size,
            levels: self.levels(),
            slices: self.slices,
            shifted: false,
        }
    }
}

struct Source {
    layout: Arc<Layout>,
    tiled: Vec<u8>,
    plain: Vec<Vec<u8>>,
    slices: u32,
}

impl Source {
    fn plain(&self, level: u32, slice: u32) -> &[u8] {
        &self.plain[(level * self.slices + slice) as usize]
    }
}

fn source(case: &Case, rng: &mut Rng) -> Source {
    let layout = case.layout();
    let mut tiled = vec![0u8; layout.size as usize];
    let mut plain = Vec::new();
    for level in 0..case.levels() {
        for slice in 0..case.slices {
            let m = &layout.mips[level as usize];
            let row = (m.width * case.element_bytes) as usize;
            let depth = if case.depth > 1 { m.depth } else { 1 };
            let image = rng.bytes(row * m.height as usize * depth as usize);
            layout
                .tile(
                    &mut tiled,
                    level,
                    slice,
                    &image,
                    row,
                    row * m.height as usize,
                )
                .expect("tile a level");
            plain.push(image);
        }
    }
    Source {
        layout: Arc::new(layout),
        tiled,
        plain,
        slices: case.slices,
    }
}

fn spans(layout: &Layout, from: u32, to: u32) -> Vec<(u64, u64)> {
    let span = |a: u32, b: u32| {
        (a..b)
            .map(|l| place(layout, l, 0))
            .fold((u64::MAX, 0), |(s, e), (a, b)| (s.min(a), e.max(b)))
    };
    if to - from >= 2 {
        let (big, rest) = (span(from, from + 1), span(from + 1, to));
        if big.0 >= rest.1 || big.1 <= rest.0 {
            return vec![big, rest];
        }
    }
    vec![span(from, to)]
}

#[derive(Clone, Default)]
struct Retired(Arc<Mutex<Vec<Retiring>>>);

impl Retired {
    fn drain(&self) -> Vec<u64> {
        let gone: Vec<Retiring> = std::mem::take(&mut *self.0.lock().unwrap());
        gone.iter().map(Retiring::id).collect()
    }

    fn holds(&self, id: u64) -> bool {
        self.0.lock().unwrap().iter().any(|r| r.id() == id)
    }
}

#[derive(Default)]
struct Shows(Vec<(u64, u32, u64)>, Vec<u64>);

impl ShowSeam for Shows {
    fn shows(&mut self, handle: u64, first: u32, texture: &Arc<HostTexture>, order: u64, _: bool) {
        self.0.push((handle, first, texture.id()));
        self.1.push(order);
    }
}

fn names(ops: &[HostOp]) -> Vec<String> {
    ops.iter()
        .map(|op| match op {
            Op::Upload { into, .. } => format!("U{}", into.id()),
            Op::Copy { from, into, .. } => format!("C{}>{}", from.id(), into.id()),
            Op::Shows { first, texture, .. } => format!("S{}@{first}", texture.id()),
        })
        .collect()
}

struct Rig {
    ctx: &'static VkContext,
    retiler: GpuRetiler,
    host: Arc<HostTextures>,
    retired: Retired,
    shows: Shows,
    rng: Rng,
}

impl Rig {
    fn new(seed: u64) -> Self {
        let ctx = VkContext::global().expect("VkContext::global");
        let retiler = GpuRetiler::new(ctx).expect("GpuRetiler::new");
        let retired = Retired::default();
        let keep = retired.clone();
        let host = HostTextures::new(ctx, move |r| keep.0.lock().unwrap().push(r));
        Self {
            ctx,
            retiler,
            host,
            retired,
            shows: Shows::default(),
            rng: Rng(seed),
        }
    }

    fn texture(&self, case: &Case, first: u32) -> Arc<HostTexture> {
        self.host
            .create(&case.full(), first)
            .expect("a host texture")
    }

    fn hand_out(&self, model: &Model, case: &Case, src: &Source, first: u32) -> (u64, u64) {
        let texture = self.texture(case, first);
        let id = texture.id();
        let handle = model.hand_out(&case.range(&src.layout, first), Some(texture));
        (handle, id)
    }

    fn set_levels(&self, model: &Model, case: &Case, handle: u64, first: u32) -> u64 {
        let texture = self.texture(case, first);
        let id = texture.id();
        model.set_levels(handle, first, Some(texture));
        id
    }

    fn read(&self, model: &Model, handle: u64, span: (u64, u64)) -> (usize, (u64, u64)) {
        let at = model.read_into(handle, span.0, span.1 - span.0);
        (at as usize, span)
    }

    fn land<'s>(
        &mut self,
        model: &Model,
        src: &'s Source,
        read: (usize, (u64, u64)),
        most: Option<usize>,
    ) -> Vec<(Destination, &'s [u8])> {
        let (at, (start, end)) = read;
        let len = (end - start) as usize;
        let mut cuts: Vec<usize> = (0..6)
            .map(|_| self.rng.below(len as u64) as usize)
            .collect();
        cuts.extend([0, len]);
        cuts.sort_unstable();
        cuts.dedup();
        let mut pieces: Vec<_> = cuts.windows(2).map(|w| {
            let (a, b) = (w[0], w[1]);
            (model.destination(at + a, b - a), &src.tiled[start as usize + a..start as usize + b])
        }).collect();
        self.rng.shuffle(&mut pieces);
        let rest = pieces.split_off(most.unwrap_or(pieces.len()).min(pieces.len()));
        for piece in pieces {
            self.land_piece(model, src, piece);
        }
        rest
    }

    fn land_piece(&self, model: &Model, src: &Source, (into, from): (Destination, &[u8])) {
        let Destination::Buffer(hold) = &into else {
            panic!("a read's destination is its buffer");
        };
        // SAFETY: the hold's bytes, which this request alone writes.
        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), hold.at(), from.len()) };
        if let Some(landed) = model.landed(into, true) {
            self.host.stage(model, landed, &src.layout, 0);
        }
    }

    fn fetch(&mut self, model: &Model, src: &Source, handle: u64, spans: Vec<(u64, u64)>) {
        let reads: Vec<_> = spans
            .into_iter()
            .map(|s| self.read(model, handle, s))
            .collect();
        model.issued(handle);
        for read in reads {
            self.land(model, src, read, None);
        }
    }

    fn record<'m>(&self, model: &'m Model, ops: Vec<HostOp>) -> Recorded<'m> {
        let mut recorded = None;
        self.ctx
            .submit_one_shot(self.ctx.graphics_queue(), |cmd| {
                recorded = Some(self.host.record(model, &self.retiler, cmd, ops));
                Ok(())
            })
            .expect("the ops' submission");
        recorded.expect("recorded")
    }

    fn send(&mut self, model: &Model) -> (Vec<String>, Sent) {
        let (named, _, sent) = self.send_seeing_inits(model);
        (named, sent)
    }

    fn send_seeing_inits(&mut self, model: &Model) -> (Vec<String>, Vec<u64>, Sent) {
        let ops = model.take();
        let named = names(&ops);
        let recorded = self.record(model, ops);
        let inited = recorded.inited();
        let (sent, shows) = recorded.submitted();
        shows.made(&mut self.shows, false);
        (named, inited, sent)
    }

    fn read_back_slice(&self, texture: &HostTexture, slice: u32) -> Vec<Vec<u8>> {
        let ctx = self.ctx;
        let image = texture.image().expect("the card makes the image");
        let levels = image.desc.mip_levels;
        let element = u64::from(image.format_info.element_bytes);
        let mut regions = Vec::new();
        let mut at = 0u64;
        let mut lens = Vec::new();
        for level in 0..levels {
            let (w, h, d) = image.mip_extent(level);
            let (ew, eh, _) = image.mip_element_extent(level);
            let len = u64::from(ew) * u64::from(eh) * element;
            regions.push(VkBufferImageCopy2::packed(
                at,
                VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, level, slice),
                [w, h, d],
            ));
            lens.push(len);
            at = (at + len).next_multiple_of(16);
        }
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let buffer = ctx
            .create_buffer(at.max(16), VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, false)
            .expect("a readback buffer");
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            unsafe { ctx.image_to_buffer(cmd, (image.image, VK_IMAGE_LAYOUT_GENERAL), buffer.buffer, &regions) };
            let to_host = VkMemoryBarrier2::between(
                (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT),
            );
            unsafe { ctx.barriers(cmd, &[to_host], &[], &[]) };
            Ok(())
        })
        .expect("read back");
        let out = regions
            .iter()
            .zip(&lens)
            .map(|(r, &len)| {
                // SAFETY: the mapped readback buffer, written by the copy just finished.
                unsafe {
                    std::slice::from_raw_parts(
                        buffer.mapped.add(r.bufferOffset as usize),
                        len as usize,
                    )
                }
                .to_vec()
            })
            .collect();
        out
    }

    fn check_shown(&self, model: &Model, handle: u64, src: &Source, case: &Case, first: u32) {
        let (shown_first, texture) = model.shown(handle).expect("a texture shown");
        assert_eq!(shown_first, first, "{case:?}");
        assert_eq!(texture.first(), first);
        let got = self.read_back_slice(&texture, 0);
        assert_eq!(got.len() as u32, case.levels() - first);
        for (i, level) in got.iter().enumerate() {
            let title = first as usize + i;
            assert!(
                level[..] == *src.plain(title as u32, 0),
                "{} {}x{}: title level {title} (the texture's {i}) read back other bytes",
                case.name,
                case.side,
                case.side
            );
        }
    }
}

fn grow_and_drop(rig: &mut Rig, case: &Case) {
    let model = Model::default();
    let src = source(case, &mut rig.rng);
    let n = case.levels();
    let first = 4.min(n - 2);
    let images = rig.host.heap().images();

    let (h, id1) = rig.hand_out(&model, case, &src, first);
    let read: Vec<_> = spans(&src.layout, first, n)
        .into_iter()
        .map(|s| rig.read(&model, h, s))
        .collect();
    model.issued(h);
    for read in read.into_iter().rev() {
        rig.land(&model, &src, read, None);
    }
    let shown = model.shown(h).expect("the first change complete").1;
    assert_eq!(
        shown.shown(),
        Shown::No,
        "its show still in the model's queue"
    );
    let (named, sent) = rig.send(&model);
    assert_eq!(shown.shown(), Shown::Made);
    drop(shown);
    assert!(
        named.iter().rev().skip(1).all(|n| n == &format!("U{id1}")),
        "{named:?}"
    );
    assert_eq!(named.last(), Some(&format!("S{id1}@{first}")));
    assert_eq!(rig.shows.0.last(), Some(&(h, first, id1)));
    drop(sent);
    rig.check_shown(&model, h, &src, case, first);

    let bytes1 = model.shown(h).unwrap().1.bytes();
    let id2 = rig.set_levels(&model, case, h, 0);
    rig.fetch(&model, &src, h, spans(&src.layout, 0, first));
    let staged = rig.host.counts().staged;
    let (named, sent) = rig.send(&model);
    let tail = [format!("C{id1}>{id2}"), format!("S{id2}@0")];
    assert_eq!(named[named.len() - 2..], tail, "{named:?}");
    assert!(
        named[..named.len() - 2]
            .iter()
            .all(|n| n == &format!("U{id2}")),
        "{named:?}"
    );
    assert!(
        !named[..named.len() - 2].is_empty(),
        "the new levels are uploaded"
    );
    assert_eq!(rig.shows.0.last(), Some(&(h, 0, id2)));
    assert!(
        !rig.retired.holds(id1),
        "the copy's source let go before its submission is done"
    );
    let used = rig.host.heap().stats().used_bytes;
    drop(sent);
    assert!(rig.retired.holds(id1));
    assert_eq!(rig.retired.drain(), [id1]);
    assert_eq!(
        rig.host.heap().stats().used_bytes,
        used - bytes1,
        "its range given back"
    );
    rig.check_shown(&model, h, &src, case, 0);

    let id3 = rig.set_levels(&model, case, h, 3);
    model.issued(h);
    let (named, sent) = rig.send(&model);
    assert_eq!(named, [format!("C{id2}>{id3}"), format!("S{id3}@3")]);
    assert_eq!(rig.host.counts().staged, staged, "a drop reads nothing");
    drop(sent);
    assert_eq!(rig.retired.drain(), [id2]);
    rig.check_shown(&model, h, &src, case, 3);

    model.release(h);
    assert_eq!(rig.retired.drain(), [id3]);
    assert_eq!(rig.host.heap().images(), images);
    assert_eq!(model.premises(), [0; 7], "{case:?}");
}

fn landing_out_of_order(rig: &mut Rig, case: &Case) {
    let model = Model::default();
    let src = source(case, &mut rig.rng);
    let n = case.levels();

    let (h, ida) = rig.hand_out(&model, case, &src, 4);
    let a: Vec<_> = spans(&src.layout, 4, n)
        .into_iter()
        .map(|s| rig.read(&model, h, s))
        .collect();
    model.issued(h);
    let idb = rig.set_levels(&model, case, h, 2);
    rig.fetch(&model, &src, h, spans(&src.layout, 2, 4));
    let (named, sent) = rig.send(&model);
    assert!(
        named.iter().all(|n| n == &format!("U{idb}")),
        "{named:?}: no show before change 1's"
    );
    drop(sent);
    let shows = rig.shows.0.len();
    for read in a {
        rig.land(&model, &src, read, None);
    }
    let (named, sent) = rig.send(&model);
    let at = |name: String| named.iter().position(|n| *n == name).expect("in the queue");
    let (show_a, copy, show_b) = (
        at(format!("S{ida}@4")),
        at(format!("C{ida}>{idb}")),
        at(format!("S{idb}@2")),
    );
    assert!(
        named[..show_a].iter().all(|n| n == &format!("U{ida}")),
        "{named:?}"
    );
    assert!(
        show_a < copy && copy < show_b && show_b == named.len() - 1,
        "{named:?}"
    );
    assert_eq!(rig.shows.0[shows..], [(h, 4, ida), (h, 2, idb)]);
    let orders = &rig.shows.1[shows..];
    assert!(orders[0] < orders[1], "{orders:?}: places in queue order");
    drop(sent);
    assert_eq!(rig.retired.drain(), [ida]);
    rig.check_shown(&model, h, &src, case, 2);
    model.release(h);
    rig.retired.drain();

    let (h1, id1) = rig.hand_out(&model, case, &src, 4);
    let (h2, id2) = rig.hand_out(&model, case, &src, 4);
    let r1 = rig.read(&model, h1, (0, src.layout.bytes_from(4)));
    let r2 = rig.read(&model, h2, (0, src.layout.bytes_from(4)));
    model.issued(h1);
    model.issued(h2);
    rig.land(&model, &src, r2, None);
    rig.land(&model, &src, r1, None);
    let shows = rig.shows.0.len();
    let (_, sent) = rig.send(&model);
    assert_eq!(rig.shows.0[shows..], [(h2, 4, id2), (h1, 4, id1)]);
    drop(sent);
    rig.check_shown(&model, h1, &src, case, 4);
    rig.check_shown(&model, h2, &src, case, 4);
    model.release(h1);
    model.release(h2);
    rig.retired.drain();
    assert_eq!(model.premises(), [0; 7]);
}

fn released_in_flight(rig: &mut Rig, case: &Case) {
    let model = Model::default();
    let src = source(case, &mut rig.rng);
    let n = case.levels();
    let (h, id) = rig.hand_out(&model, case, &src, 0);
    let reads: Vec<_> = spans(&src.layout, 0, n)
        .into_iter()
        .map(|s| rig.read(&model, h, s))
        .collect();
    assert_eq!(reads.len(), 2, "{case:?}: two reads");
    model.issued(h);
    rig.land(&model, &src, reads[0], None);
    let rest = rig.land(&model, &src, reads[1], Some(2));
    assert!(!rest.is_empty());
    model.release(h);
    assert!(
        !rig.retired.holds(id),
        "the upload queued holds the texture"
    );
    assert!(matches!(model.destination(reads[1].0, 1), Destination::Refused));
    for piece in rest {
        rig.land_piece(&model, &src, piece);
    }
    assert_eq!(
        model.buffered(),
        0,
        "the buffer of a released handle is let go as it lands"
    );
    let shows = rig.shows.0.len();
    let (named, sent) = rig.send(&model);
    assert_eq!(named, [format!("U{id}")]);
    assert_eq!(
        rig.shows.0.len(),
        shows,
        "nothing shown for a released handle"
    );
    drop(sent);
    assert_eq!(rig.retired.drain(), [id]);
    assert_eq!(model.premises()[Premise::Unlanded as usize], 1);
}

#[test]
fn streamed_textures_are_uploaded_copied_and_shown_on_the_card() {
    let mut rig = Rig::new(0x4e56_3065);
    let small = (0..FORMATS.len()).flat_map(|format| [(format, 0), (format, 1)]);
    for (format, side) in small.chain([(BC7, 2)]) {
        grow_and_drop(&mut rig, &Case::new(format, side));
    }
    landing_out_of_order(&mut rig, &Case::new(2, 1));
    landing_out_of_order(&mut rig, &Case::new(3, 2));
    released_in_flight(&mut rig, &Case::new(0, 2));
    released_in_flight(&mut rig, &Case::new(2, 0));

    let c = rig.host.counts();
    let s = rig.host.heap().stats();
    assert_eq!(c.not_recorded, 0);
    assert_eq!(
        (c.made, c.staged_live),
        (c.destroyed, 0),
        "a texture or a staging buffer left"
    );
    assert_eq!((rig.host.heap().images(), s.used_bytes), (0, 0));
}

fn kept_levels_from_a_submitted_upload(rig: &mut Rig, case: &Case) {
    let model = Model::default();
    let src = source(case, &mut rig.rng);
    let n = case.levels();
    let first = 4.min(n - 2);

    let a = rig.texture(case, first);
    let ida = a.id();
    let h = model.hand_out(&case.range(&src.layout, first), Some(a.clone()));
    rig.fetch(&model, &src, h, spans(&src.layout, first, n));
    let (_, inited, sent) = rig.send_seeing_inits(&model);
    assert_eq!(inited, [ida], "the upload's recording gives A its layout");
    drop(sent);
    assert!(a.has_layout(), "A's layout forgotten once its submission was made");

    let idb = rig.set_levels(&model, case, h, 0);
    rig.fetch(&model, &src, h, spans(&src.layout, 0, first));
    let (named, inited, sent) = rig.send_seeing_inits(&model);
    assert!(
        named.contains(&format!("C{ida}>{idb}")),
        "{named:?}: the kept levels copied from A"
    );
    assert_eq!(
        inited,
        [idb],
        "{named:?}: only B is given a layout; A, the copy's source, keeps its own"
    );
    drop(sent);
    let got = rig.read_back_slice(&a, 0);
    for (i, level) in got.iter().enumerate() {
        let title = first + i as u32;
        assert!(
            level[..] == *src.plain(title, 0),
            "{} {}x{}: A's title level {title} read back other bytes after the growth",
            case.name,
            case.side,
            case.side
        );
    }
    rig.check_shown(&model, h, &src, case, 0);
    drop(a);
    model.release(h);
    rig.retired.drain();
}

#[test]
fn a_texture_a_submitted_recording_gave_a_layout_is_not_given_one_again() {
    let mut rig = Rig::new(0x4e56_306d);
    for format in 0..FORMATS.len() {
        kept_levels_from_a_submitted_upload(&mut rig, &Case::new(format, 1));
    }
    let c = rig.host.counts();
    assert_eq!(c.not_recorded, 0);
    assert_eq!((c.made, c.staged_live), (c.destroyed, 0));
}

fn wrong_pieces(
    rig: &Rig,
    model: &Model,
    handle: u64,
    src: &Source,
    case: &Case,
    first: u32,
) -> Vec<(u32, u32)> {
    let (shown_first, texture) = model.shown(handle).expect("a texture shown");
    assert_eq!(shown_first, first, "{case:?}");
    let mut wrong = Vec::new();
    for slice in 0..case.slices {
        let got = rig.read_back_slice(&texture, slice);
        assert_eq!(got.len() as u32, case.levels() - first);
        for (i, level) in got.iter().enumerate() {
            let title = first + i as u32;
            if level[..] != *src.plain(title, slice) {
                wrong.push((title, slice));
            }
        }
    }
    wrong
}

fn array_grow_and_drop(rig: &mut Rig, case: &Case) -> Vec<(&'static str, Vec<(u32, u32)>)> {
    let model = Model::default();
    let src = source(case, &mut rig.rng);
    let n = case.levels();
    let first = 4.min(n - 2);
    let whole = (0, src.layout.size);
    let mut wrong = Vec::new();

    let (h, _) = rig.hand_out(&model, case, &src, first);
    rig.fetch(&model, &src, h, vec![whole]);
    drop(rig.send(&model).1);
    wrong.push(("uploaded", wrong_pieces(rig, &model, h, &src, case, first)));

    rig.set_levels(&model, case, h, 0);
    rig.fetch(&model, &src, h, vec![whole]);
    let (named, sent) = rig.send(&model);
    assert!(
        named.iter().any(|n| n.starts_with('C')),
        "{named:?}: a copy"
    );
    drop(sent);
    wrong.push(("grown", wrong_pieces(rig, &model, h, &src, case, 0)));

    rig.set_levels(&model, case, h, 3);
    model.issued(h);
    let (named, sent) = rig.send(&model);
    assert_eq!(named.len(), 2, "{named:?}: a copy and a show");
    drop(sent);
    wrong.push(("dropped", wrong_pieces(rig, &model, h, &src, case, 3)));

    model.release(h);
    rig.retired.drain();
    assert_eq!(model.premises(), [0; 7], "{case:?}");
    wrong
}

#[test]
fn streamed_texture_arrays_are_uploaded_level_by_level_and_slice_by_slice_on_the_card() {
    let mut rig = Rig::new(0x4e56_306b);
    let mut failed = Vec::new();
    for format in LAYOUTS {
        for side in 0..2 {
            let case = Case::new(format, side);
            for case in [case.array(4), case.cube()] {
                let kind = if case.cube { "cube" } else { "array" };
                for (step, wrong) in array_grow_and_drop(&mut rig, &case) {
                    if !wrong.is_empty() {
                        failed.push(format!(
                            "{} {}x{} {kind} x{} {step}",
                            case.name, case.side, case.side, case.slices
                        ));
                    }
                }
            }
        }
    }
    let c = rig.host.counts();
    assert!(failed.is_empty(), "read back other bytes: {failed:?}");
    assert_eq!(c.not_recorded, 0);
    assert_eq!(
        (c.made, c.staged_live),
        (c.destroyed, 0),
        "a texture or a staging buffer left"
    );
    assert_eq!(rig.host.heap().images(), 0);
}
