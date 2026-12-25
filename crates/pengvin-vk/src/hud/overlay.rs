use super::SampledPanel;
use pengvin_canvas::ModFrame;

/// Where a panel of `size` at `origin` sits on an `output` picture, as fractions of it.
pub(super) fn placement(origin: (u32, u32), size: (u32, u32), output: (u32, u32)) -> [f32; 4] {
    let (x, y) = origin;
    let (w, h) = (output.0 as f32, output.1 as f32);
    [x as f32 / w, y as f32 / h, (x + size.0) as f32 / w, (y + size.1) as f32 / h]
}

impl SampledPanel {
    /// The mods' overlay painted on the CPU, for a card that can't paint it exactly (`mod_layer`).
    pub(super) fn from_frame(frame: ModFrame, output: (u32, u32)) -> Self {
        SampledPanel {
            placement: placement(frame.origin, frame.size, output),
            pixels: frame.pixels,
            size: frame.size,
        }
    }
}
