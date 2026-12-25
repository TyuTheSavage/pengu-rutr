use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, Ordering},
};

use pengvin_gpu::{
    ExternalFrame,
    frame::{FrameContext, Readback},
    layers::Frames,
};
use pengvin_mod::gpu::{CardGrabFrame, CardGrabNotifyFn, ExternalOverlayProviderFn};

use super::Callback;

struct Layer {
    provider: Callback<ExternalOverlayProviderFn>,
    cache: Mutex<Option<ExternalFrame>>,
}

impl Layer {
    fn provide(&self, w: u32, h: u32) -> Option<ExternalFrame> {
        self.provider.dispatch(|provide, user| {
            let mut cache = self.cache.lock().ok()?;
            let mut raw = pengvin_mod::gpu::ExternalOverlayFrame::default();
            let ready = unsafe { provide(user, w, h, &raw mut raw) };
            if !ready || raw.width == 0 || raw.height == 0 {
                *cache = None;
                return None;
            }
            if raw.generation != 0
                && let Some(frame) = cache.as_mut()
                && (frame.width, frame.height, frame.generation)
                    == (raw.width, raw.height, raw.generation)
            {
                frame.placement = raw.placement;
                return Some(frame.clone());
            }
            let byte_len = (raw.width as usize)
                .checked_mul(raw.height as usize)?
                .checked_mul(4)?;
            if raw.rgba_ptr.is_null() || raw.rgba_len < byte_len || byte_len > isize::MAX as usize {
                *cache = None;
                return None;
            }
            let bytes = unsafe { std::slice::from_raw_parts(raw.rgba_ptr, byte_len) };
            *cache = Some(ExternalFrame {
                width: raw.width,
                height: raw.height,
                generation: raw.generation,
                rgba_premul: std::sync::Arc::from(bytes),
                placement: raw.placement,
            });
            cache.clone()
        })
    }
}

#[derive(Default)]
struct Inbox {
    notify: Option<Callback<CardGrabNotifyFn>>,
    ready: Option<CardGrabFrame>,
}

#[derive(Default)]
pub(super) struct Graphics {
    layer: OnceLock<Mutex<Option<Arc<Layer>>>>,
    inbox: Arc<Mutex<Inbox>>,
    request: Mutex<Option<(u32, Option<[u32; 4]>)>>,
    pending: AtomicBool,
}

impl Graphics {
    pub(super) fn set_overlay(&self, provider: Option<Callback<ExternalOverlayProviderFn>>) {
        *self
            .layer
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = provider.map(|provider| {
            Arc::new(Layer {
                provider,
                cache: Mutex::default(),
            })
        });
    }

    pub(super) fn notify(&self, cb: Option<Callback<CardGrabNotifyFn>>) {
        self.inbox.lock().unwrap_or_else(|e| e.into_inner()).notify = cb;
    }

    pub(super) fn request(&self, seq: u32, crop: Option<[u32; 4]>) {
        let mut request = self.request.lock().unwrap_or_else(|e| e.into_inner());
        *request = (seq != 0).then_some((seq, crop));
        self.pending.store(request.is_some(), Ordering::Release);
    }

    fn readback(&self, calls: &Arc<super::Callbacks>) -> Option<Readback> {
        if !self.pending.load(Ordering::Acquire) {
            return None;
        }
        let (seq, crop) = {
            let mut request = self.request.lock().unwrap_or_else(|e| e.into_inner());
            self.pending.store(false, Ordering::Release);
            request.take()?
        };
        let inbox = self.inbox.clone();
        let calls = calls.clone();
        Some(Readback {
            crop,
            complete: Arc::new(move |w, h, crop, pixels| {
                let Some(_call) = calls.enter() else { return };
                let ready = (seq, w, h, crop, pixels.to_vec());
                let cb = {
                    let mut inbox = inbox.lock().unwrap_or_else(|e| e.into_inner());
                    inbox.ready = Some(ready);
                    inbox.notify.clone()
                };
                if let Some(cb) = cb {
                    cb.dispatch(|f, user| unsafe { f(user) });
                }
            }),
        })
    }

    pub(super) fn ready(&self) -> bool {
        self.inbox
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ready
            .is_some()
    }

    pub(super) fn take(&self) -> Option<CardGrabFrame> {
        self.inbox
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ready
            .take()
    }

    pub(super) fn close(&self) {
        if let Some(layer) = self.layer.get() {
            layer.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        self.request(0, None);
        *self.inbox.lock().unwrap_or_else(|e| e.into_inner()) = Inbox::default();
    }
}

fn layers(w: u32, h: u32) -> Frames {
    let Some(mods) = super::live() else {
        return Frames::new();
    };
    mods.loaded
        .iter()
        .filter_map(|m| {
            let layer = m.ctx.graphics.layer.get()?.lock().ok()?.clone()?;
            layer.provide(w, h)
        })
        .collect()
}

pub fn prepare_frame(frame: &mut FrameContext, extent: Option<(u32, u32)>) {
    super::window::prepare(&mut frame.samples, extent);
    let Some(mods) = super::live() else {
        return;
    };
    if let Some((w, h)) = extent {
        let size = (u64::from(w) << 32) | u64::from(h);
        if mods.session.extent.load(Ordering::Relaxed) != size {
            mods.session.extent.store(size, Ordering::Relaxed);
        }
    }
    for m in &mods.loaded {
        let graphics = &m.ctx.graphics;
        if graphics.layer.get().is_some() {
            frame.overlays = Some(layers);
        }
        if let Some(ask) = graphics.readback(&m.ctx.calls) {
            frame.readbacks.push(ask);
        }
    }
}
