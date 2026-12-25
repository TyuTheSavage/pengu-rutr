use super::layout::{Load, Side};
use crate::frame_cost::{self, Totals};
use crate::vk::card_clock::Busy;

const TIE: f32 = 0.03;

#[derive(Default)]
pub(super) struct Sampler {
    card: Busy,
    before: [Option<Totals>; 2],
    limit: Option<Side>,
}

impl Sampler {
    pub(super) fn frame(&mut self) {
        self.card.collect();
    }

    pub(super) fn read(&mut self, frame_ms: f32) -> Load {
        let now = frame_cost::totals();
        let before = self.before[0];
        self.before = [self.before[1].or(Some(now)), Some(now)];
        let cpu_ms = before.and_then(|before| now.cpu_ms_since(before));
        let gpu_ms = before
            .and_then(|before| now.card_ms_since(before))
            .or_else(|| self.card.share().map(|share| share * frame_ms))
            .map(|ms| ms.min(frame_ms));
        self.limit = cpu_ms.zip(gpu_ms).and_then(|(cpu, gpu)| {
            let leader = if cpu > gpu { Side::Cpu } else { Side::Gpu };
            let tied = (cpu - gpu).abs() < TIE * frame_ms;
            self.limit.filter(|_| tied).or(Some(leader))
        });
        Load { cpu_ms, gpu_ms, limit: self.limit }
    }
}
