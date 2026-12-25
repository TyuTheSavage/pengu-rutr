use super::TimelinePoint;
use crate::d3d12x::backend::{VkFence, VkResult};
use crate::d3d12x::fence::FenceRef;
use crate::d3d12x::sync::{self, QueuedFeed, Tailing};
use crate::vk::in_order::Lead;
use crate::vk::{SubmitBatch, VkError};

pub(in crate::d3d12x) type Sent = Result<Option<TimelinePoint>, VkResult>;
pub(super) type Send<'a> = Box<dyn FnOnce(Option<Tailing<'_>>) -> Sent + 'a>;

pub(super) fn shown<'a>(
    lane: usize,
    points: impl IntoIterator<Item = TimelinePoint> + 'a,
    fences: Vec<FenceRef>,
    feed: QueuedFeed,
) -> Send<'a> {
    Box::new(move |tail| {
        let waits: Vec<_> = points.into_iter().chain(sync::last_point(lane)).collect();
        let sent = sync::submit_present(sync::GRAPHICS, &waits, fences, feed, tail);
        if let Err(res) = sent {
            crate::d3d12x::report_failure("VK_ERROR_DEVICE_LOST before PresentX", res == crate::vk::ffi::VK_ERROR_DEVICE_LOST);
        }
        sent
    })
}

pub(in crate::d3d12x) struct Leading<'a> {
    lists: Option<Send<'a>>,
    shown: Option<Send<'a>>,
    pub(super) lists_sent: Option<Sent>,
    ready: Sent,
    carried: bool,
}

impl<'a> Leading<'a> {
    pub(super) fn new(lists: Option<Send<'a>>, shown: Send<'a>) -> Self {
        Self { lists, shown: Some(shown), lists_sent: None, ready: Ok(None), carried: false }
    }

    pub(in crate::d3d12x) fn ready(&mut self) -> Sent {
        self.alone();
        self.ready
    }

    pub(in crate::d3d12x) fn carried(&self) -> bool {
        self.carried
    }
}

impl Lead for Leading<'_> {
    fn waiting(&self) -> bool {
        self.lists.is_some()
    }

    fn go(&mut self) {
        if let Some(send) = self.lists.take() {
            self.lists_sent = Some(send(None));
        }
    }

    fn alone(&mut self) {
        self.go();
        if let Some(send) = self.shown.take() {
            self.ready = send(None);
        }
    }

    fn with(&mut self, tail: &SubmitBatch, fence: VkFence) -> Option<Result<(), VkError>> {
        let shown = self.shown.take()?;
        let tail = Some(Tailing { batch: tail, fence });
        self.ready = match self.lists.take() {
            Some(send) => {
                let sent = send(tail);
                self.lists_sent = Some(sent);
                sent
            }
            None => shown(tail),
        };
        self.carried = self.ready.is_ok();
        Some(self.ready.map(|_| ()).map_err(|res| VkError::Vulkan("vkQueueSubmit2", res)))
    }
}
