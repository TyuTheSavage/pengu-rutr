use std::sync::{Arc, Weak};

use crate::menu_overlay::Notice;
use crate::vk::compose::{PerfHud, Plane, Space};
use crate::vk::context::{VkBufferAlloc, VkContext};
use crate::vk::ffi::{VkCommandBuffer, VkExtent2D};
use crate::vk::image::NativeImage;
use pengvin_core::hud::LayeredFrame;

#[derive(Clone)]
pub struct ExternalFrame {
    pub width: u32,
    pub height: u32,
    pub generation: u64,
    pub rgba_premul: Arc<[u8]>,
    pub placement: [f32; 4],
}

pub type Frames = smallvec::SmallVec<[ExternalFrame; 2]>;
pub type Layers = fn(u32, u32) -> Frames;

#[derive(Default)]
pub struct Panels {
    pub surface: Option<(Arc<LayeredFrame>, i32, i32)>,
    pub banners: [Option<Notice>; 2],
}

#[derive(Clone, Copy)]
struct Area {
    source: Option<[i32; 4]>,
    placement: [f32; 4],
}

impl Area {
    fn full(placement: [f32; 4]) -> Self {
        Self { source: None, placement }
    }

    fn clipped(x: i32, y: i32, size: (u32, u32), extent: VkExtent2D) -> Option<Self> {
        let axis = |pos: i32, length: u32, bound: u32| {
            let start = pos.max(0);
            let end = pos.saturating_add(length as i32).min(bound as i32);
            (start < end).then(|| (start - pos, end - pos, start as f32 / bound as f32, end as f32 / bound as f32))
        };
        let (x0, x1, left, right) = axis(x, size.0, extent.width)?;
        let (y0, y1, top, bottom) = axis(y, size.1, extent.height)?;
        Some(Self {
            source: Some([x0, y0, x1, y1]),
            placement: [left, top, right, bottom],
        })
    }
}

struct Image<K> {
    key: K,
    area: Area,
    image: Arc<NativeImage>,
}

pub(crate) struct Layer<K> {
    current: Option<Image<K>>,
    staging: Vec<Option<VkBufferAlloc>>,
    held: Vec<Option<Arc<NativeImage>>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Pass {
    pub(crate) ctx: &'static VkContext,
    pub(crate) cmd: VkCommandBuffer,
    pub(crate) slot: usize,
    pub(crate) extent: VkExtent2D,
}

impl Layer<Weak<crate::hud::SampledPanel>> {
    pub(crate) fn panel(&mut self, pass: Pass, panel: Option<&Arc<crate::hud::SampledPanel>>) {
        self.prepare(pass, |layer| {
            let panel = panel?;
            let key = Arc::downgrade(panel);
            if layer.current.as_ref().is_some_and(|i| i.key.ptr_eq(&key)) {
                return layer.current.take();
            }
            layer.upload(pass, key, Area::full(panel.placement), 28, panel.size, panel.pixels.as_flattened())
        });
    }

    pub(crate) fn staging(&mut self, slot: usize) -> Option<&mut Option<VkBufferAlloc>> {
        self.held[slot] = None;
        self.staging.get_mut(slot)
    }

    /// The image shown now, for a painter that draws into it when the next picture has its size.
    pub(crate) fn image(&self) -> Option<&Arc<NativeImage>> {
        self.current.as_ref().map(|i| &i.image)
    }

    /// Shows `image`, painted on the card this present, at `placement`; `None` shows nothing.
    pub(crate) fn show(&mut self, pass: Pass, image: Option<(Arc<NativeImage>, [f32; 4])>) {
        self.prepare(pass, |_| {
            let (image, placement) = image?;
            Some(Image { key: Weak::new(), area: Area::full(placement), image })
        });
    }

    /// Shows the image shown now again, unchanged, this present.
    pub(crate) fn keep(&mut self, pass: Pass) {
        self.prepare(pass, |layer| layer.current.take());
    }
}

impl<K> Layer<K> {
    pub(crate) fn new(slots: usize) -> Self {
        Self {
            current: None,
            staging: (0..slots).map(|_| None).collect(),
            held: vec![None; slots],
        }
    }

    fn prepare(&mut self, pass: Pass, update: impl FnOnce(&mut Self) -> Option<Image<K>>) {
        self.current = update(self);
        self.held[pass.slot] = self.current.as_ref().map(|i| i.image.clone());
    }

    fn upload(&mut self, pass: Pass, key: K, area: Area, format: u32, size: (u32, u32), bytes: &[u8]) -> Option<Image<K>> {
        let current = self.current.as_ref().map(|i| &i.image);
        let image = crate::hud::upload_layer(
            pass.ctx,
            pass.cmd,
            &mut self.staging[pass.slot],
            current,
            format,
            size,
            bytes,
            "overlay",
        )?;
        Some(Image { key, area, image })
    }

    pub(crate) fn plane(&self) -> Option<Plane<'_>> {
        let i = self.current.as_ref()?;
        Some(Plane {
            source: i.area.source,
            placement: Some(i.area.placement),
            ..Plane::ui(&i.image, Space::Srgb)
        })
    }

    fn hud(&self) -> Option<PerfHud<'_>> {
        self.plane().map(|plane| PerfHud { plane, query: None })
    }

    pub(crate) fn invalidate(&mut self) {
        self.current = None;
    }

    pub(crate) fn destroy(&mut self) {
        self.current = None;
        self.held.clear();
        self.staging.clear();
    }
}

pub(crate) fn frame_bytes(width: u32, height: u32, available: usize) -> Option<usize> {
    let bytes = (width as usize).checked_mul(height as usize)?.checked_mul(4)?;
    (bytes != 0 && available == bytes).then_some(bytes)
}

pub(crate) struct Stack {
    scene: Vec<Layer<Arc<[u8]>>>,
    surface: Layer<Weak<LayeredFrame>>,
    banners: [Layer<Notice>; 2],
    extent: (u32, u32),
}

impl Stack {
    pub(crate) fn new(slots: usize) -> Self {
        Self {
            scene: Vec::new(),
            surface: Layer::new(slots),
            banners: std::array::from_fn(|_| Layer::new(slots)),
            extent: (0, 0),
        }
    }

    pub(crate) fn prepare(
        &mut self,
        ctx: &'static VkContext,
        cmd: VkCommandBuffer,
        slot: usize,
        extent: VkExtent2D,
        frame: &crate::frame::FrameContext,
    ) {
        let pass = Pass { ctx, cmd, slot, extent };
        let output = (extent.width, extent.height);
        let resized = std::mem::replace(&mut self.extent, output) != output;
        let panels = frame.panels.map(|get| get()).unwrap_or_default();
        self.surface.prepare(pass, |layer| {
            let (surface, x, y) = panels.surface?;
            let size = (surface.width.try_into().ok()?, surface.height.try_into().ok()?);
            let area = Area::clipped(x, y, size, extent)?;
            let key = Arc::downgrade(&surface);
            if let Some(image) = &mut layer.current
                && image.key.ptr_eq(&key)
            {
                image.area = area;
                return layer.current.take();
            }
            frame_bytes(size.0, size.1, surface.bgra.len())?;
            layer.upload(pass, key, area, 87, size, &surface.bgra)
        });
        for (layer, notice) in self.banners.iter_mut().zip(panels.banners) {
            layer.prepare(pass, |layer| {
                let notice = notice?;
                if !resized && layer.current.as_ref().is_some_and(|i| i.key.matches(&notice)) {
                    return layer.current.take();
                }
                let (size, placement, pixels) = notice.paint(pass.extent)?;
                layer.upload(pass, notice, Area::full(placement), 28, size, pixels.as_flattened())
            });
        }
        let mut frames = frame
            .overlays
            .filter(|_| extent.width != 0 && extent.height != 0)
            .map(|get| get(extent.width, extent.height))
            .unwrap_or_default()
            .into_iter();
        self.scene
            .resize_with(frames.len().max(self.scene.len()), || Layer::new(self.surface.held.len()));
        for layer in &mut self.scene {
            layer.prepare(pass, |layer| {
                let frame = frames.next()?;
                let area = Area::full(frame.placement);
                let size = (frame.width, frame.height);
                let pixels = frame.rgba_premul;
                if let Some(i) = &mut layer.current
                    && Arc::ptr_eq(&i.key, &pixels)
                    && (i.image.desc.width, i.image.desc.height) == size
                {
                    i.area = area;
                    return layer.current.take();
                }
                let len = (frame.width as usize).checked_mul(frame.height as usize)?.checked_mul(4)?;
                if len == 0 {
                    return None;
                }
                layer.upload(pass, pixels.clone(), area, 28, size, pixels.get(..len)?)
            });
        }
    }

    pub(crate) fn planes(&self) -> impl Iterator<Item = Plane<'_>> + '_ {
        self.scene.iter().filter_map(Layer::plane)
    }

    pub(crate) fn surface(&self) -> Option<PerfHud<'_>> {
        self.surface.hud()
    }

    pub(crate) fn banners(&self) -> [Option<PerfHud<'_>>; 2] {
        self.banners.each_ref().map(Layer::hud)
    }

    pub(crate) fn invalidate_upload(&mut self) {
        self.surface.current = None;
        for layer in &mut self.banners {
            layer.current = None;
        }
        for layer in &mut self.scene {
            layer.current = None;
        }
    }

    pub(crate) fn destroy(&mut self) {
        self.surface.destroy();
        for layer in &mut self.banners {
            layer.destroy();
        }
        for layer in &mut self.scene {
            layer.destroy();
        }
    }
}

#[test]
fn layered_retired_images_stay_alive_until_their_last_using_slot_recycles() {
    let ctx = VkContext::global().unwrap();
    let mut stack = Stack::new(3);
    let mut present = |slot, width| {
        let extent = VkExtent2D { width, height: 8 };
        let frame = crate::frame::FrameContext {
            overlays: Some(|width, height| {
                smallvec::smallvec![ExternalFrame {
                    width,
                    height,
                    generation: 1,
                    placement: [0.0, 0.0, 1.0, 1.0],
                    rgba_premul: vec![0; (width * height * 4) as usize].into(),
                }]
            }),
            ..Default::default()
        };
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            stack.prepare(ctx, cmd, slot, extent, &frame);
            Ok(())
        })
        .unwrap();
        Arc::downgrade(&stack.scene[0].current.as_ref().unwrap().image)
    };
    let first = present(0, 8);
    assert!(first.ptr_eq(&present(1, 8)));
    let next = present(2, 16);
    assert!(!first.ptr_eq(&next));
    present(0, 16);
    assert!(first.upgrade().is_some());
    present(1, 16);
    assert!(first.upgrade().is_none());
    assert!(next.upgrade().is_some());
    stack.destroy();
}
