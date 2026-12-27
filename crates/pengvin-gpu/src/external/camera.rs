use super::{buffer, upscaler_dispatches, words};
use crate::vk::ffi::VkImage;
use std::collections::VecDeque;
use std::sync::Mutex;

type Pose = [[f32; 3]; 4];

#[derive(Clone, Copy)]
struct View {
    /// Upscalings recorded before it was seen.
    sequence: u64,
    depth: [VkImage; 2],
    motion: VkImage,
    vertical_scale: f32,
    jitter_ndc: [f32; 2],
    pose: Pose,
    look: Option<pengvin_win32::look::Origin>,
}

/// The title can draw a frame before the one ahead of it is upscaled, so a few frames' cameras are kept, oldest first.
struct Views(VecDeque<View>);

const KEPT: usize = 4;

static VIEWS: Mutex<Views> = Mutex::new(Views(VecDeque::new()));

impl View {
    fn is(&self, depth: VkImage, motion: VkImage, render: [u32; 2], jitter: [f32; 2], fov: f32) -> bool {
        depth != 0
            && self.depth.contains(&depth)
            && motion != 0
            && self.motion == motion
            && (0..2).all(|i| (self.jitter_ndc[i] * render[i] as f32 * 0.5 - jitter[i]).abs() < 0.001)
            && (self.vertical_scale * (0.5 * fov).tan() - 1.0).abs() < 0.001
    }
}

impl Views {
    /// A frame's first camera stays: its later passes draw with the same one.
    fn see(&mut self, view: View) {
        self.0.retain(|v| v.sequence + KEPT as u64 > view.sequence);
        if self.0.iter().any(|v| {
            v.depth == view.depth
                && v.motion == view.motion
                && v.jitter_ndc == view.jitter_ndc
                && v.vertical_scale == view.vertical_scale
        }) {
            return;
        }
        if self.0.len() == KEPT {
            self.0.pop_front();
        }
        self.0.push_back(view);
    }

    /// The camera of the frame being upscaled, letting go of it and of those before it.
    fn take(&mut self, sequence: u64, matches: impl Fn(&View) -> bool) -> Option<View> {
        let at = self.0.iter().position(|v| v.sequence + KEPT as u64 > sequence && matches(v))?;
        self.0.drain(..=at).next_back()
    }
}

fn read(table: u32) -> Option<(Pose, f32, [f32; 2])> {
    const WORDS: usize = 52;
    let (constants, bytes) = buffer(table, 9)?;
    if bytes < WORDS as u64 * 4 {
        return None;
    }
    let data = words::<WORDS>(constants)?.map(f32::from_bits);
    if !data.iter().all(|v| v.is_finite())
        || data[12..16] != [0.0, 0.0, 0.0, 1.0]
        || data[16] <= 0.0
        || data[21] <= 0.0
        || data[27] != -1.0
        || data[51] != 1.0
    {
        return None;
    }
    let [right, up, back] = [0, 1, 2].map(|i| [data[i], data[4 + i], data[8 + i]]);
    for (axis, inverse) in [right, up, back].iter().zip(data[32..44].as_chunks::<4>().0) {
        if (axis.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() > 0.001
            || axis.iter().zip(inverse).any(|(a, b)| (a - b).abs() > 0.001)
        {
            return None;
        }
    }
    let direction = [
        up[1] * right[2] - up[2] * right[1],
        up[2] * right[0] - up[0] * right[2],
        up[0] * right[1] - up[1] * right[0],
    ];
    if direction
        .iter()
        .zip(back)
        .any(|(a, b)| (a + b).abs() > 0.001)
    {
        return None;
    }
    let position = [-data[48], -data[49], -data[50]];
    Some((
        [position, up, right, back.map(|v| -v)],
        data[21],
        [-data[24], data[25]],
    ))
}

pub(crate) fn observe(table: u32, depth: [VkImage; 2], motion: VkImage) {
    let Some((pose, vertical_scale, jitter_ndc)) = read(table) else {
        return;
    };
    let view = View {
        sequence: upscaler_dispatches(),
        depth,
        motion,
        vertical_scale,
        jitter_ndc,
        pose,
        look: pengvin_win32::look::origin(),
    };
    VIEWS.lock().unwrap_or_else(|e| e.into_inner()).see(view);
}

pub fn take(
    depth: VkImage,
    motion: VkImage,
    render: [u32; 2],
    jitter: [f32; 2],
    fov: f32,
) -> Option<(Pose, Option<pengvin_win32::look::Origin>)> {
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let view = views.take(upscaler_dispatches(), |v| v.is(depth, motion, render, jitter, fov))?;
    Some((view.pose, view.look))
}
