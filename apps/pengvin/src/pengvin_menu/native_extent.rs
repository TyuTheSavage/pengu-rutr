//! The discard table's sizes under `display.upscaler = "off"`, where no upscaling tells them.
use pengvin_game::resolution::Upscaler;

/// The extent to publish as render and output size ([0, 0]: unknown); None when the answer is not about the scene.
pub(super) fn extent(upscaler: Upscaler, applied: Option<(u32, u32)>, output: (u32, u32), render: (u32, u32)) -> Option<[u32; 2]> {
    if upscaler != Upscaler::Off || applied != Some(output) {
        return None;
    }
    let usable = |side: u32| side != 0 && side.is_multiple_of(2) && u16::try_from(side).is_ok();
    Some(if render == output && usable(output.0) && usable(output.1) { [output.0, output.1] } else { [0, 0] })
}
