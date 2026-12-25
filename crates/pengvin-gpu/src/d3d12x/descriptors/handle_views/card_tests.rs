
use std::sync::Arc;
use pengvin_probe::Mutex;

use pengvin_shader::indexed_abi::{
    IMG_SLOT_MASK, MAX_STORAGE_IMAGES, dxgi_numeric_class, sampled_binding, sdim_to_udim,
    storage_binding, view_type_to_sdim,
};

use super::card::Card;
use super::seam::HandleViews;
use crate::d3d12x::sync;
use super::{Decoded, HandleView, decode};
use crate::d3d12x::descriptors::indexed::IndexedDescriptors;
use crate::d3d12x::descriptors::slot::publish_handle_slot;
use crate::d3d12x::host_textures::send::ShowSeam;
use crate::d3d12x::host_textures::{HostTexture, HostTextures, Retiring};
use crate::d3d12x::streamed_textures::handles::HANDLE;
use crate::d3d12x::textures::ImageViewKey;
use crate::resource::texture_words;
use crate::vk::context::{PipelineLayout, VkContext};
use crate::vk::ffi::*;
use crate::vk::image::{NativeImage, NativeImageDesc};
use crate::vk::retile::cmd_transition_image;

const FORMAT: u32 = 28;
const SIDE: u32 = 64;
const LEVELS: u32 = 7;

fn colour(texture: u32, level: u32) -> [u8; 4] {
    [
        (texture * 16 + level) as u8,
        level as u8 * 3,
        texture as u8 * 5,
        255,
    ]
}

const READS: u32 = 4;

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

fn title_view(handle: u64, first: u32) -> HandleView {
    title_view_of(&texture_words(3, FORMAT, (SIDE, SIDE), 1, LEVELS as u16), 4, handle, first)
}

fn title_view_of(resource: &[u32; 14], kind: u32, handle: u64, first: u32) -> HandleView {
    let mut record = [0u32; 16];
    record[..6].copy_from_slice(&[FORMAT, kind, 0x1688, 0, first, u32::MAX]);
    record[10] = handle as u32;
    record[11] = (handle >> 32) as u32;
    match decode(resource, &record, false) {
        Decoded::Handle(view) => view,
        other => panic!("the record of a view of {handle:#x} decoded as {other:?}"),
    }
}

fn publish(
    views: &HandleViews,
    view: &HandleView,
    slot: &mut [u32; 8],
) -> Option<[u32; 8]> {
    let at = std::ptr::from_mut(slot) as u64;
    views.publish(view, at, |words, store| {
        publish_handle_slot(at, words, store)
    })
}

fn texture(ctx: &VkContext, host: &Arc<HostTextures>, n: u32, first: u32) -> Arc<HostTexture> {
    let full = NativeImageDesc::tex2d(FORMAT, SIDE, SIDE, LEVELS);
    texture_of(ctx, host, &full, n, first)
}

fn texture_of(
    ctx: &VkContext,
    host: &Arc<HostTextures>,
    full: &NativeImageDesc,
    n: u32,
    first: u32,
) -> Arc<HostTexture> {
    let texture = host.create(full, first).expect("a host texture");
    let image = texture.image().expect("the card makes the image");
    ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
        cmd_transition_image(
            ctx,
            cmd,
            image.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        );
        for level in 0..LEVELS - first {
            let c = colour(n, first + level).map(|b| f32::from(b) / 255.0);
            let range = VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: level,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            };
            // SAFETY: a live image in the general layout, a level of it.
            unsafe {
                (ctx.dev.cmd_clear_color_image)(
                    cmd,
                    image.image,
                    VK_IMAGE_LAYOUT_GENERAL,
                    &VkClearColorValue { float32: c },
                    1,
                    &range,
                );
            }
        }
        ctx.memory_barrier(cmd);
        Ok(())
    })
    .expect("clear the levels");
    texture
}

#[derive(Clone, Copy)]
struct Read {
    slot: u32,
    lod: u32,
}

struct Scene {
    ctx: &'static VkContext,
    host: Arc<HostTextures>,
    retired: Retired,
    views: HandleViews,
    pass: Pass,
}

fn scene() -> Scene {
    let ctx = IndexedDescriptors::test_device();
    let set_0 = Arc::new(IndexedDescriptors::for_test(ctx, 64).expect("indexed descriptors"));
    let retired = Retired::default();
    let keep = retired.clone();
    let host = HostTextures::new(ctx, move |r| keep.0.lock().unwrap().push(r));
    let views = HandleViews::after_lists(Card::Indexed(ctx, set_0.clone()));
    Scene { ctx, host, retired, views, pass: Pass::new(ctx, set_0) }
}

struct Pass {
    ctx: &'static VkContext,
    set_0: Arc<IndexedDescriptors>,
    out: NativeImage,
    out_view: VkImageView,
    out_slot: u32,
    sampled: u32,
    storage: u32,
    layout: PipelineLayout<'static>,
}

impl Drop for Pass {
    fn drop(&mut self) {
        self.set_0.unregister_image_view(self.out_view);
        unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, self.out_view, std::ptr::null()) };
    }
}

impl Pass {
    fn new(ctx: &'static VkContext, set_0: Arc<IndexedDescriptors>) -> Self {
        let out = NativeImage::create(
            ctx,
            NativeImageDesc {
                usage: VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                ..NativeImageDesc::tex2d(2, READS, 1, 1)
            },
        )
        .expect("the output image");
        let out_view = out
            .create_custom_view(
                VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R32G32B32A32_SFLOAT,
                VkComponentMapping::default(),
                VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1),
            )
            .expect("the output's storage view");
        let key = ImageViewKey {
            dxgi_format: 2,
            view_type: 1,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            swizzle_mapping: 0x1688,
            usage: VK_IMAGE_USAGE_STORAGE_BIT,
            min_lod: 0,
            plane_slice: 0,
        };
        let words = set_0
            .storage_image_slot(out_view, None, key, VK_FORMAT_R32G32B32A32_SFLOAT, 1, [READS, 1, 1])
            .expect("the output's storage slot");
        let sdim = view_type_to_sdim(1, false);
        let layout = ctx.pipeline_layout(&set_0.set_layouts(), &[]).expect("the pass's layout");
        Self {
            ctx,
            set_0,
            out,
            out_view,
            out_slot: words.slot[1] & (MAX_STORAGE_IMAGES - 1),
            sampled: sampled_binding(dxgi_numeric_class(FORMAT), sdim),
            storage: storage_binding(dxgi_numeric_class(2), sdim_to_udim(sdim)),
            layout,
        }
    }

    fn run(&self, reads: &[Read]) -> Vec<[u8; 4]> {
        self.fetch(self.sampled, "texture2D", "ivec2(0)", reads)
    }

    fn fetch(&self, binding: u32, image: &str, origin: &str, reads: &[Read]) -> Vec<[u8; 4]> {
        use std::fmt::Write;
        assert!(!reads.is_empty() && reads.len() <= READS as usize);
        let slots = reads.iter().map(|r| r.slot).max().unwrap() + 1;
        let mut shader = format!(r#"#version 460
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 1) in;
layout(binding = {binding}) uniform {image} textures[{slots}];
layout(binding = {}, rgba32f) uniform writeonly image2D result[{}];
void main() {{
"#, self.storage, self.out_slot + 1);
        for (x, Read { slot, lod }) in reads.iter().enumerate() {
            writeln!(shader, "imageStore(result[{}], ivec2({x}, 0), texelFetch(textures[{slot}], {origin}, {lod}));", self.out_slot).unwrap();
        }
        shader.push('}');
        let words = crate::compile_glsl("comp", &shader);
        let ctx = self.ctx;
        let pipeline = self.layout.uncached(&words).expect("the pass's pipeline");
        let bytes = u64::from(READS) * 16;
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let buffer = ctx
            .create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, false)
            .expect("a readback buffer");
        let (buffer, _) = ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            cmd_transition_image(
                ctx,
                cmd,
                self.out.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            );
            // SAFETY: the pipeline and set 0 live through the submission, done on return.
            unsafe {
                (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.raw);
                self.set_0
                    .bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.layout.raw);
                (ctx.dev.cmd_dispatch)(cmd, 1, 1, 1);
            }
            ctx.memory_barrier(cmd);
            let region = VkBufferImageCopy2::packed(
                0,
                VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0),
                [READS, 1, 1],
            );
            // SAFETY: the output image in the general layout, the buffer of its bytes.
            unsafe { ctx.image_to_buffer(cmd, (self.out.image, VK_IMAGE_LAYOUT_GENERAL), buffer.buffer, &[region]) };
            ctx.copy_to_host(cmd);
            Ok((buffer, pipeline))
        })
        .expect("the pass");
        // SAFETY: the mapped buffer, written by the copy just finished.
        let floats =
            unsafe { std::slice::from_raw_parts(buffer.mapped.cast::<f32>(), reads.len() * 4) };
        floats
            .chunks(4)
            .map(|c| std::array::from_fn(|i| (c[i] * 255.0).round() as u8))
            .collect()
    }
}

#[test]
fn the_slots_of_a_handle_show_its_next_texture_with_no_write_of_the_titles() {
    let Scene { ctx, host, retired, views, pass } = scene();

    let h = HANDLE | 1 << 24 | 5;
    views.open(h);

    let all = title_view(h, 0);
    let some = title_view(h, 2);
    let mut heap = [[0u32; 8]; 4];
    let all_words =
        publish(&views, &all, &mut heap[0]).expect("a slot for the view of every level");
    let some_words =
        publish(&views, &some, &mut heap[2]).expect("a slot for the view from level 2");
    assert_eq!(publish(&views, &all, &mut heap[1]), Some(all_words));
    assert_eq!(publish(&views, &some, &mut heap[3]), Some(some_words));
    assert_eq!(heap, [all_words, all_words, some_words, some_words]);
    assert_eq!(views.counts().placeholders, 2);
    let firsts = heap.map(|w| Read { slot: w[1] & IMG_SLOT_MASK, lod: 0 });
    assert_eq!(pass.run(&firsts), [[0; 4]; 4], "the dummy");

    let a = texture(ctx, &host, 1, 0);
    let ida = a.id();
    let mut seam = &views;
    seam.shows(h, 0, &a, 1, false);
    assert_eq!(views.counts().repointed, 2, "the placeholders' slots");
    views.collect(&[]);
    assert_eq!(publish(&views, &all, &mut heap[0]), Some(all_words));
    let reads = [
        Read {
            slot: all_words[1] & IMG_SLOT_MASK,
            lod: 0,
        },
        Read {
            slot: all_words[1] & IMG_SLOT_MASK,
            lod: 3,
        },
        Read {
            slot: some_words[1] & IMG_SLOT_MASK,
            lod: 0,
        },
        Read {
            slot: some_words[1] & IMG_SLOT_MASK,
            lod: 1,
        },
    ];
    let expect = |n: u32, levels: [u32; 4]| levels.map(|l| colour(n, l)).to_vec();
    assert_eq!(pass.run(&reads), expect(1, [0, 3, 2, 3]), "texture A");

    let b = texture(ctx, &host, 2, 0);
    let idb = b.id();
    let [prior, recording, later] = [0xd126_0601, 0xd126_0602, 0xd126_0603];
    sync::opened(prior);
    sync::closed(prior);
    let turn = sync::opened(recording);
    seam.shows(h, 0, &b, 2, false);
    drop(a);
    assert_eq!(views.counts().repointed, 4);
    assert_eq!(pass.run(&reads), expect(2, [0, 3, 2, 3]), "texture B");
    assert_eq!(
        publish(&views, &all, &mut heap[0]),
        Some(all_words),
        "the title's words still name the slot"
    );
    assert_eq!(publish(&views, &some, &mut heap[2]), Some(some_words));
    assert_eq!(heap, [all_words, all_words, some_words, some_words]);

    sync::opened(later);
    let collect = || views.collect(&[prior, recording, later]);
    collect();
    assert!(!retired.holds(ida), "the open recording could still read A");
    sync::closed(recording);
    collect();
    assert!(!retired.holds(ida), "the closed recording can still run");
    sync::abandoned(recording, turn);
    collect();
    sync::discarded(&[prior, later]);
    assert_eq!(retired.drain(), [ida], "neither unrelated recording keeps A");

    let c = texture(ctx, &host, 3, 2);
    let idc = c.id();
    seam.shows(h, 2, &c, 3, false);
    drop(b);
    assert_eq!(pass.run(&reads), expect(3, [2, 5, 2, 3]), "texture C");
    assert_eq!(views.counts().clamped, 1);
    views.collect(&[]);
    assert_eq!(retired.drain(), [idb]);

    let stale = HANDLE | 2 << 24 | 6;
    views.open(stale);
    views.release_batch(&[stale]);
    let d = texture(ctx, &host, 4, 0);
    let idd = d.id();
    seam.shows(stale, 0, &d, 4, false);
    drop(d);
    assert_eq!(retired.drain(), [idd], "a stale show cannot keep a texture");
    assert_eq!(pass.run(&reads), expect(3, [2, 5, 2, 3]), "still texture C");

    views.release_batch(&[h]);
    drop(c);
    views.collect(&[]);
    assert_eq!(retired.drain(), [idc]);
    let counts = host.counts();
    assert_eq!(counts.made, counts.destroyed, "a texture left");
    assert_eq!(host.heap().images(), 0);
}

#[test]
fn a_handles_slots_show_its_next_texture_only_once_the_prologue_that_writes_it_retired() {
    use crate::d3d12x::host_textures::Model;
    use crate::d3d12x::streamed_textures::{Kind, Range};
    use crate::vk::retile::GpuRetiler;

    let Scene { ctx, host, retired, views, pass } = scene();
    let retiler = GpuRetiler::new(ctx).expect("GpuRetiler::new");
    let model = Model::default();
    let range = Range {
        kind: Kind::InPlace,
        texinfo: 0x1000,
        class: 0,
        desc: [0; 14],
        first: 0,
        size: 1 << 20,
        levels: LEVELS,
        slices: 1,
        shifted: false,
    };

    let a = texture(ctx, &host, 1, 0);
    assert!(a.take_init(), "A's layout is the clear's");
    let h = model.hand_out(&range, Some(a.clone()));
    views.open(h);
    let all = title_view(h, 0);
    let mut heap = [[0u32; 8]; 1];
    let words = publish(&views, &all, &mut heap[0]).expect("a slot for the view of every level");
    model.issued(h);
    let ops = model.take();
    let mut recorded = None;
    ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
        recorded = Some(host.record(&model, &retiler, cmd, ops));
        Ok(())
    })
    .expect("A's show");
    let (sent, shows) = recorded.expect("recorded").submitted();
    shows.made(&mut &views, false);
    drop(sent);
    let reads = [
        Read {
            slot: words[1] & IMG_SLOT_MASK,
            lod: 0,
        },
        Read {
            slot: words[1] & IMG_SLOT_MASK,
            lod: 2,
        },
    ];
    let of_a = vec![colour(1, 0), colour(1, 2)];
    assert_eq!(pass.run(&reads), of_a, "texture A");

    let full = NativeImageDesc::tex2d(FORMAT, SIDE, SIDE, LEVELS);
    let b = host.create(&full, 2).expect("texture B");
    model.set_levels(h, 2, Some(b.clone()));
    model.issued(h);
    let ops = model.take();
    assert_eq!(ops.len(), 2, "a copy and a show");
    let (shows_tx, shows_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let (before, shows) = std::thread::scope(|scope| {
        let (model, host, retiler) = (&model, &host, &retiler);
        let sender = scope.spawn(move || {
            let mut sent = None;
            ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
                let recorded = host.record(model, retiler, cmd, ops);
                let (held, shows) = recorded.submitted();
                sent = Some(held);
                shows_tx.send(shows).expect("the test");
                let _ = go_rx.recv();
                Ok(())
            })
            .expect("B's prologue");
            drop(sent);
        });
        let shows = shows_rx.recv().expect("the sender");
        let before = pass.run(&reads);
        go_tx.send(()).expect("the sender");
        sender.join().expect("the sender");
        (before, shows)
    });
    assert_eq!(
        before, of_a,
        "before the prologue that writes B retired, the slots still show A"
    );
    assert_eq!(
        (views.counts().shows, host.counts().shows),
        (1, 1),
        "B's show not made"
    );
    let ida = a.id();
    drop(a);
    assert!(!retired.holds(ida), "A let go while the views show it");
    let recording = 0xd126_0604;
    let turn = sync::opened(recording);
    shows.made(&mut &views, false);
    assert_eq!((views.counts().shows, host.counts().shows), (2, 2));
    assert_eq!(
        pass.run(&reads),
        [colour(1, 2), colour(1, 4)],
        "once it retired, B: its first level is title level 2"
    );
    views.collect(&[recording]);
    assert!(!retired.holds(ida), "A let go before the lists that could read it");
    sync::abandoned(recording, turn);
    views.collect(&[]);
    assert_eq!(retired.drain(), [ida], "then A goes");

    let c = texture(ctx, &host, 3, 0);
    assert!(c.take_init(), "C's layout is the clear's");
    let idc = c.id();
    let h2 = model.hand_out(&range, Some(c));
    views.open(h2);
    model.issued(h2);
    let ops = model.take();
    let mut recorded = None;
    ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
        recorded = Some(host.record(&model, &retiler, cmd, ops));
        Ok(())
    })
    .expect("C's show");
    let (sent, shows) = recorded.expect("recorded").submitted();
    drop(sent);
    model.release(h2);
    views.release_batch(&[h2]);
    let stale = views.counts().stale_shows;
    assert!(!retired.holds(idc), "the pending show holds C");
    shows.made(&mut &views, false);
    assert_eq!(views.counts().stale_shows, stale + 1);
    assert_eq!(retired.drain(), [idc], "C let go with its show");
    assert_eq!(pass.run(&reads), [colour(1, 2), colour(1, 4)], "still B");

    drop(b);
    model.release(h);
    views.release_batch(&[h]);
    views.collect(&[]);
    retired.drain();
    let counts = host.counts();
    assert_eq!(counts.made, counts.destroyed, "a texture left");
}
