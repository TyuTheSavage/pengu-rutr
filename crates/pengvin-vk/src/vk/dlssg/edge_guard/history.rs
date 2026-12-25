//! Retain the previous motion field through the submission that reads it.
use super::*;

pub(super) struct History<T = Inputs> {
    pub(super) inputs: Option<Arc<T>>,
    retained: Vec<Option<Arc<T>>>,
    last: Option<(u64, Params)>,
    pub(super) pending: Option<(u64, Params)>,
}

fn follows(last: Option<(u64, Params)>, frame: u64, params: Params) -> bool {
    last.is_some_and(|(id, previous)| {
        id.checked_add(1) == Some(frame)
            && (0..2).all(|i| params.scale[i].signum() == previous.scale[i].signum())
            && Params {
                scale: previous.scale,
                ..params
            } == previous
    })
}

impl<T> History<T> {
    pub(super) fn new(slots: usize) -> Self {
        Self {
            inputs: None,
            retained: vec![None; slots],
            last: None,
            pending: None,
        }
    }

    pub(super) fn scale(&self, frame: u64, params: Params) -> Option<[f32; 2]> {
        let (_, previous) = self.last?;
        follows(self.last, frame, params).then_some(previous.scale)
    }

    pub(super) fn release(&mut self, slot: usize) {
        if let Some(entry) = self.retained.get_mut(slot) {
            *entry = None;
        }
    }

    pub(super) fn discard(&mut self) {
        self.pending = None;
        self.last = None;
    }

    // Called after the submission using the current backbuffer. The generator
    // reuses this slot only after its fence. Keep the *previous* input Arc
    // until then, even if the preceding slot has already retired.
    // A skipped/reset generation has no pending correction and breaks history.
    pub(super) fn finish(&mut self, slot: usize, inputs: &Arc<T>) {
        self.retained[slot] = self.inputs.take();
        self.last = self.pending.take();
        if self.last.is_some() {
            self.inputs = Some(Arc::clone(inputs));
        }
    }
}
