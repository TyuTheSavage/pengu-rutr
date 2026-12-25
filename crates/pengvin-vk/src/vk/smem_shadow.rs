/// The control bit of a driver's SMEM shadow mask: one bit in 38..=46, as the driver ABI gives it.
fn smem_shadow_control_bit(mask: u64) -> Option<u32> {
    (mask.is_power_of_two() && (38..=46).contains(&mask.trailing_zeros())).then(|| mask.trailing_zeros())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShadowKind {
    Low,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowPosition {
    Below,
    Inside,
    Above,
    Crossing,
}

impl WindowPosition {
    pub(crate) fn text(self) -> &'static str {
        match self {
            Self::Below => "below the window",
            Self::Inside => "inside the window",
            Self::Above => "above the window",
            Self::Crossing => "crossing the window's edge",
        }
    }

    pub(crate) fn fact(self) -> pengvin_core::diagnostics::gpu::Position {
        use pengvin_core::diagnostics::gpu::Position;
        match self {
            Self::Below => Position::Below,
            Self::Inside => Position::Inside,
            Self::Above => Position::Above,
            Self::Crossing => Position::Crossing,
        }
    }
}

impl ShadowKind {
    pub(crate) fn text(self) -> &'static str {
        match self {
            Self::Low => "SMEM shadow",
            Self::High => "SMEM high alias",
        }
    }

    pub(crate) fn fact(self) -> pengvin_core::diagnostics::gpu::Alias {
        use pengvin_core::diagnostics::gpu::Alias;
        match self {
            Self::Low => Alias::Shadow,
            Self::High => Alias::High,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowTarget {
    pub start: u64,
    pub len: u64,
    pub kind: ShadowKind,
    pub position: WindowPosition,
}

const ADDRESS_BITS: u64 = (1 << 48) - 1;

pub(crate) fn smem_shadow_target(at: u64, len: u64, mask: u64) -> Option<ShadowTarget> {
    let bit = smem_shadow_control_bit(mask)?;
    let (start, size) = super::context::fault_window(at, len);
    let start = start & ADDRESS_BITS;
    let last = start.checked_add(size - 1)?;
    if last > ADDRESS_BITS {
        return None;
    }
    let (lo, hi) = (crate::um::SPACE.0 as u64, crate::um::SPACE.1 as u64);
    if start < hi && lo <= last {
        return None;
    }
    if start >> bit != last >> bit {
        return None;
    }
    let (control, next) = ((start >> bit) & 1, (start >> (bit + 1)) & 1);
    if control == next {
        return None;
    }
    let target = start ^ mask;
    let end = target + size;
    let position = if end <= lo {
        WindowPosition::Below
    } else if target >= hi {
        WindowPosition::Above
    } else if target >= lo && end <= hi {
        WindowPosition::Inside
    } else {
        WindowPosition::Crossing
    };
    Some(ShadowTarget { start: target, len: size, kind: if control == 1 { ShadowKind::Low } else { ShadowKind::High }, position })
}
