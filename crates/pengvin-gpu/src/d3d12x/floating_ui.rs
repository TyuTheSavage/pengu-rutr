use super::backend::{NativeImageHandle, PresentPlane, VkViewport};
use super::descriptors::encode_cbv_vsharp;
use super::descriptors::native::decode_vsharp_range;
use super::pipeline::PipelineState;
use crate::vk::compose::{
    Space,
    floating::{self, Motion},
};
use pengvin_linux::title::read;
use pengvin_probe::Mutex;
use std::cell::RefCell;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct WorldWidget {
    pub node: usize,
    pub object: usize,
    pub position: [f32; 2],
}

thread_local! {
    static SCOPES: RefCell<Vec<Option<WorldWidget>>> = const { RefCell::new(Vec::new()) };
}

pub fn begin_world_widget(widget: Option<WorldWidget>) {
    SCOPES.with_borrow_mut(|stack| stack.push(widget));
}

pub fn end_world_widget() {
    SCOPES.with_borrow_mut(|stack| {
        stack.pop();
    });
}

pub(super) fn active() -> Option<WorldWidget> {
    SCOPES.with_borrow(|stack| stack.iter().rev().flatten().next().copied())
}

// All draws under one Scaleform node receive the same translation, even if
// every glyph in a distance label changed since the previous presentation.
#[derive(Clone, Default)]
struct Positions(Vec<WorldWidget>);

impl Positions {
    fn delta(&self, widget: WorldWidget) -> [f32; 2] {
        let Some(old) = self
            .0
            .iter()
            .find(|old| old.node == widget.node && old.object == widget.object)
        else {
            return [0.0; 2];
        };
        [
            old.position[0] - widget.position[0],
            old.position[1] - widget.position[1],
        ]
    }
}

// The title can submit more HUD draws in other lists after the marker list.
// Keep one history and one set of generated attachments per UI image until
// PresentX consumes it. A later list must neither restart the copy nor replace
// the previous frame used for the interpolation.
struct Pending {
    image: u64,
    frame: u64,
    previous: Option<Arc<Positions>>,
    positions: Arc<Positions>,
    motion: Option<Arc<Motion>>,
    coverage: Coverage,
}

impl Pending {
    fn observe(&mut self, widget: Option<WorldWidget>) -> [f32; 2] {
        let Some(widget) = widget else {
            return [0.0; 2];
        };
        if !self
            .positions
            .0
            .last()
            .is_some_and(|last| last.node == widget.node && last.object == widget.object)
        {
            Arc::make_mut(&mut self.positions).0.push(widget);
        }
        self.previous
            .as_ref()
            .map_or([0.0; 2], |positions| positions.delta(widget))
    }
}

#[derive(Default)]
struct History {
    previous: Option<Arc<Positions>>,
    pending: Vec<Pending>,
}

impl History {
    fn recording(&mut self, image: u64, frame: u64, widget: bool) -> Option<&mut Pending> {
        self.pending.retain(|p| frame.saturating_sub(p.frame) <= 1);
        if let Some(i) = self.pending.iter().position(|p| p.image == image) {
            return Some(&mut self.pending[i]);
        }
        if !widget {
            return None;
        }
        // Recording can lead PresentX. Compare adjacent title draws even while
        // the preceding image is still waiting for its presentation.
        let previous = self
            .pending
            .last()
            .map(|p| p.positions.clone())
            .or_else(|| self.previous.clone());
        self.pending.push(Pending {
            image,
            frame,
            previous,
            positions: Arc::default(),
            motion: None,
            coverage: Coverage::Before,
        });
        self.pending.last_mut()
    }

    fn take(&mut self, image: u64, frame: u64) -> usize {
        let Some(i) = self
            .pending
            .iter()
            .position(|p| p.image == image && p.frame <= frame && frame - p.frame <= 1)
        else {
            self.previous = None;
            return 0;
        };
        let pending = self.pending.remove(i);
        self.previous = Some(pending.positions);
        match (pending.coverage, pending.motion) {
            (Coverage::Complete, Some(motion)) => motion.phases(),
            _ => 0,
        }
    }
}

static HISTORY: Mutex<History> = Mutex::new(History {
    previous: None,
    pending: Vec::new(),
});

// Lists can be recorded in a different order than they are submitted.
// The initial copy covers all earlier writes. Every later write must have
// been mirrored, otherwise present the complete real HUD for this frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Write {
    Original,
    Start,
    Mirror,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Coverage {
    Before,
    Complete,
    Incomplete,
}

impl Coverage {
    fn submit(&mut self, write: Write) {
        *self = match (*self, write) {
            (Self::Before, Write::Original) => Self::Before,
            (Self::Before, Write::Start) | (Self::Complete, Write::Mirror) => Self::Complete,
            _ => Self::Incomplete,
        }
    }
}

#[derive(Default)]
pub(super) struct Writes(smallvec::SmallVec<[(u64, Write); 2]>);

impl Writes {
    pub fn clear(&mut self) {
        self.0.clear();
    }

    fn note(&mut self, image: u64, write: Write) {
        if self.0.last() != Some(&(image, write)) {
            self.0.push((image, write));
        }
    }

    pub fn original(&mut self, image: u64) {
        self.note(image, Write::Original);
    }

    // Clears, transfers and resolves don't go through the draw path. If
    // one lands after the initial copy, the alternate images are stale.
    pub fn other_write(&mut self, image: u64, dxgi: u32) {
        if matches!(dxgi, 27..=29) && crate::frame_generation_running() {
            self.original(image);
        }
    }

    pub fn submit(&self) {
        if self.0.is_empty() {
            return;
        }
        self.submit_to(&mut HISTORY.lock().unwrap());
    }

    fn submit_to(&self, history: &mut History) {
        for &(image, write) in &self.0 {
            if let Some(p) = history.pending.iter_mut().find(|p| p.image == image) {
                p.coverage.submit(write);
            }
        }
    }

    pub fn draw(
        &mut self,
        image: u64,
        widget: Option<WorldWidget>,
        allocate: impl FnOnce() -> Option<Motion>,
    ) -> Option<(Arc<Motion>, bool, [f32; 2])> {
        HISTORY
            .lock()
            .unwrap()
            .draw(self, image, crate::frame::current(), widget, allocate)
    }
}

impl History {
    fn draw(
        &mut self,
        writes: &mut Writes,
        image: u64,
        frame: u64,
        widget: Option<WorldWidget>,
        allocate: impl FnOnce() -> Option<Motion>,
    ) -> Option<(Arc<Motion>, bool, [f32; 2])> {
        let Some(pending) = self.recording(image, frame, widget.is_some()) else {
            writes.original(image);
            return None;
        };
        let delta = pending.observe(widget);
        if let Some(motion) = &pending.motion {
            writes.note(image, Write::Mirror);
            return Some((motion.clone(), false, delta));
        }
        if delta == [0.0; 2] {
            writes.original(image);
            return None;
        }
        let Some(motion) = allocate().map(Arc::new) else {
            pending.coverage = Coverage::Incomplete;
            return None;
        };
        pending.motion = Some(motion.clone());
        writes.note(image, Write::Start);
        Some((motion, true, delta))
    }
}

pub(super) fn present(planes: &[PresentPlane], frame: u64) {
    let mut history = HISTORY.lock().unwrap();
    history.previous = None;
    let [first, second] = planes else { return };
    let ui = if second.space == Space::Pq {
        first
    } else {
        second
    };
    let Some(image) = &ui.image else { return };
    let phases = history.take(image.image, frame);
    drop(history);
    floating::publish(image, frame, phases);
}

// Only screen-space HUD draws can be inset on ultrawide displays.
// These shader layouts do not participate in marker tracking.
pub(super) fn hud_offset(
    pso: &PipelineState,
    image: NativeImageHandle,
    viewport: VkViewport,
    table: u32,
    vertex: [u32; 4],
) -> Option<i32> {
    if table == 0
        || viewport.x != 0.0
        || viewport.width != image.width as f32
        || viewport.height.abs() != image.height as f32
    {
        return None;
    }
    let (_, shader, _) = pso.graphics_programs()?.first()?;
    let (textures, batch_rows) = match (shader.program_id(), vertex[1] >> 16) {
        (0x0e08_8a3f, 12) => (1, None),
        (0x417d_49da, 16) => (0, None),
        (0xd851_6a29, 16) => (0, Some(96)),
        (0x1b9c_2eb1, 12) => (0, Some(48)),
        _ => return None,
    };
    let dx = crate::frame::hud_inset(image.width, image.height)?;
    let rows = read(constants(table as usize, textures, batch_rows)? + 32)?;
    let (center, size) = bounds(viewport, rows);
    if !center.into_iter().chain(size).all(f32::is_finite) {
        return None;
    }
    let edge = 0.0..viewport.height.abs() * (4.0 / 9.0);
    if edge.contains(&center[0]) {
        Some(dx)
    } else if edge.contains(&(viewport.width - center[0])) {
        Some(-dx)
    } else {
        None
    }
}

fn constants(table: usize, textures: usize, batch_rows: Option<u32>) -> Option<usize> {
    // Scaleform's packed shapes use a colour transform followed by two
    // clip-space rows. The texture descriptors precede the constant buffer.
    let slot = table + textures * 32;
    let rest = read::<[u32; 4]>(slot + 16);
    let cb = super::descriptors::mirror::buffer::view(read(slot)?, || rest.unwrap_or_default());
    let valid_rows = batch_rows.map_or(matches!(cb[2], 4 | 6), |rows| cb[2] == rows);
    // Word 3 is in the card's numbering where our recoded shaders read it so.
    if cb[3] != encode_cbv_vsharp(0, 16)[3] || !valid_rows {
        return None;
    }
    let (address, _, 16) = decode_vsharp_range(cb)? else {
        return None;
    };
    Some(address as usize)
}

fn bounds(v: VkViewport, m: [f32; 8]) -> ([f32; 2], [f32; 2]) {
    // The local shape spans -32765..32764. Include the filtered edge.
    let axis = |start: f32, span: f32, a: f32, b: f32, translation: f32| {
        let center = start + (1.0 + translation) * span * 0.5;
        let size = (a.abs() + b.abs()) * span.abs() * 32765.0 + 2.0;
        (center, size)
    };
    let (x, w) = axis(v.x, v.width, m[0], m[1], m[3]);
    let (y, h) = axis(v.y, v.height, m[4], m[5], m[7]);
    ([x, y], [w, h])
}
