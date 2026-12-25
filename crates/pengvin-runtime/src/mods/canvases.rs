//! Which mod made each overlay canvas, so a mod can free its canvases outside a pass and a closed
//! mod's are freed.
//!
//! Canvases live in the overlay surface and can only be destroyed during a pass. Each mod's
//! callback gets a copy of the surface whose `canvas_create` and `canvas_destroy` note the owner
//! and forward to the surface's own; a canvas released between passes is destroyed at the start of
//! the next pass, before any mod draws.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use super::Overlay;

type Create = unsafe extern "C" fn(usize, u32, u32) -> u32;
type Destroy = unsafe extern "C" fn(usize, u32);

#[derive(Default)]
pub(super) struct Registry {
    owners: Mutex<HashMap<u32, usize>>,
    released: Mutex<Vec<u32>>,
    pending: AtomicBool,
}

/// The mod drawing on this thread now, and the surface's own canvas calls.
#[derive(Clone, Copy)]
struct Pass {
    registry: *const Registry,
    owner: usize,
    create: Create,
    destroy: Destroy,
}

thread_local! {
    static PASS: Cell<Option<Pass>> = const { Cell::new(None) };
}

impl Registry {
    /// Queues `id` for the next pass when `owner` made it and it is still there.
    pub(super) fn release(&self, owner: usize, id: u32) -> bool {
        let mut owners = self.owners.lock().unwrap_or_else(|e| e.into_inner());
        if owners.get(&id) != Some(&owner) {
            return false;
        }
        owners.remove(&id);
        drop(owners);
        self.queue(vec![id]);
        true
    }

    /// Queues every canvas `owner` still holds.
    pub(super) fn close(&self, owner: usize) {
        let mut ids = Vec::new();
        self.owners.lock().unwrap_or_else(|e| e.into_inner()).retain(|&id, &mut o| {
            if o == owner {
                ids.push(id);
            }
            o != owner
        });
        self.queue(ids);
    }

    fn queue(&self, ids: Vec<u32>) {
        if ids.is_empty() {
            return;
        }
        self.released.lock().unwrap_or_else(|e| e.into_inner()).extend(ids);
        self.pending.store(true, Ordering::Release);
    }

    /// Destroys the queued canvases on `surface`. One atomic load when none are queued.
    pub(super) fn destroy_released(&self, surface: &Overlay) {
        if !self.pending.load(Ordering::Acquire) || !self.pending.swap(false, Ordering::AcqRel) {
            return;
        }
        let ids = std::mem::take(&mut *self.released.lock().unwrap_or_else(|e| e.into_inner()));
        for id in ids {
            // SAFETY: `surface` is live for this pass.
            unsafe { (surface.canvas_destroy)(surface.ctx, id) };
        }
    }

    /// Runs `draw` with a copy of `surface` whose canvases are noted as `owner`'s.
    pub(super) fn draw_as(&self, owner: usize, surface: &Overlay, draw: impl FnOnce(&Overlay)) {
        let own = Overlay { canvas_create: create, canvas_destroy: destroy, ..*surface };
        let pass = Pass {
            registry: self,
            owner,
            create: surface.canvas_create,
            destroy: surface.canvas_destroy,
        };
        let before = PASS.replace(Some(pass));
        draw(&own);
        PASS.set(before);
    }

    /// A canvas destroyed in a pass, by anyone, is no one's and needs no release.
    fn forget(&self, id: u32) {
        self.owners.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        if self.pending.load(Ordering::Acquire) {
            self.released.lock().unwrap_or_else(|e| e.into_inner()).retain(|&r| r != id);
        }
    }
}

unsafe extern "C" fn create(ctx: usize, width: u32, height: u32) -> u32 {
    let Some(pass) = PASS.get() else { return 0 };
    // SAFETY: `pass` holds the surface's own call for the pass `ctx` belongs to.
    let id = unsafe { (pass.create)(ctx, width, height) };
    if id != 0 {
        // SAFETY: the registry outlives the `draw_as` call that set `pass`.
        let registry = unsafe { &*pass.registry };
        registry.owners.lock().unwrap_or_else(|e| e.into_inner()).insert(id, pass.owner);
    }
    id
}

unsafe extern "C" fn destroy(ctx: usize, id: u32) {
    let Some(pass) = PASS.get() else { return };
    // SAFETY: as in `create`.
    unsafe { (pass.destroy)(ctx, id) };
    unsafe { &*pass.registry }.forget(id);
}
