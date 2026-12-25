use super::{Gate, Order, TimelinePoint};
use crate::d3d12x::sync;
use crate::um::to_gpu_va;
use crate::vk::labels::{self, Label};

fn fits(gate: &Gate) -> bool {
    labels::on()
        && gate.func == 7
        && gate.wide
        && gate.mask == u64::MAX
        && gate.reference <= u64::from(u32::MAX)
}

pub(super) fn in_batch(gate: &Gate, marks: &[sync::Marked]) -> bool {
    fits(gate) && marks.iter().rev().find(|m| m.at == gate.at || m.at == gate.at + 4).is_some_and(|m| {
        m.at == gate.at && m.wide && m.released_in.is_some() && gate.met(m.value)
    })
}

pub(super) fn covers(order: &Order, point: TimelinePoint, gate: &Gate, lane: usize) -> bool {
    labels::covers(point, order.label(gate, point), lane == sync::GRAPHICS)
}

impl Order {
    pub(super) fn label(&self, gate: &Gate, point: TimelinePoint) -> Option<Label> {
        if !fits(gate) {
            return None;
        }
        let newest = |at: u64| self.marks.get(&at).into_iter().flatten().max_by_key(|mark| mark.seq);
        let mark = newest(gate.at).filter(|mark| mark.wide && mark.value <= u64::from(u32::MAX) && gate.met(mark.value))?;
        if (mark.sem, mark.point) != point || newest(gate.at + 4).is_some_and(|other| other.seq > mark.seq) {
            return None;
        }
        Some(Label {
            address: to_gpu_va(gate.at),
            value: mark.value as u32,
            turn: mark.seq,
            written_in: mark.released_in?,
        })
    }
}
