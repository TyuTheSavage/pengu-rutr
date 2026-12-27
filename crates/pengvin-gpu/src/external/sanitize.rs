//! The colour PengVIn renders for FSR 4 can hold NaN, infinite, and negative values (issue #40), and motion vectors can
//! hold non-finite values. A pass each copies the colour and the motion vectors without them into images of ours, which
//! FSR 4 reads instead. The title's images are never written.

use std::sync::{Arc, Once, OnceLock};

use pengvin_probe::Mutex;
use smallvec::SmallVec;

use super::dlss::guides::sampled;
use super::{FFX_R11G11B10_FLOAT, FFX_R16G16_FLOAT, FFX_R16G16B16A16_FLOAT, Image, Upscale, raw};
use crate::d3d12x::{backend, sync};
use crate::vk::compute::Storage;
use crate::vk::dlssg::{OwnImage, barrier, image_barrier};
use crate::vk::ffi::*;
use crate::vk::{NativeImage, VkContext};

const GROUP: u32 = 8;

/// In the order of `Upscale::inputs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Colour,
    Motion,
}

const INPUTS: usize = 2;

impl Input {
    /// The title's format, where it can hold a value FSR 4 must not read. RGB9E5 holds none.
    fn read(self, description: &[u32; 8]) -> Option<VkFormat> {
        match (self, description[1]) {
            (Self::Colour, FFX_R16G16B16A16_FLOAT) => Some(VK_FORMAT_R16G16B16A16_SFLOAT),
            (Self::Colour, FFX_R11G11B10_FLOAT) => Some(VK_FORMAT_B10G11R11_UFLOAT_PACK32),
            (Self::Motion, FFX_R16G16_FLOAT) => Some(VK_FORMAT_R16G16_SFLOAT),
            _ => None,
        }
    }

    /// The copy's format, for Vulkan and for FidelityFX.
    fn written(self) -> (VkFormat, u32) {
        match self {
            Self::Colour => (VK_FORMAT_R16G16B16A16_SFLOAT, FFX_R16G16B16A16_FLOAT),
            Self::Motion => (VK_FORMAT_R16G16_SFLOAT, FFX_R16G16_FLOAT),
        }
    }
}

type Pass = Storage<2, 0, 0, 1>;

fn pass(ctx: &'static VkContext, input: Input) -> Result<&'static Pass, String> {
    static PASSES: [OnceLock<Result<Pass, String>>; INPUTS] = [const { OnceLock::new() }; INPUTS];
    PASSES[input as usize]
        .get_or_init(|| {
            let (code, label): (&[u8], _) = match input {
                Input::Colour => (
                    include_bytes!(concat!(env!("OUT_DIR"), "/sanitize_colour.raw.spv")),
                    "FSR 4's colour repaired",
                ),
                Input::Motion => (
                    include_bytes!(concat!(env!("OUT_DIR"), "/sanitize_motion.raw.spv")),
                    "FSR 4's motion vectors repaired",
                ),
            };
            Pass::new(ctx, code, label).map_err(|why| why.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

type Target<T> = ([u32; 2], Arc<T>);

/// Every upscaling writes the same images, and only in a graphics list. Every graphics queue of the title maps to the
/// card's one graphics queue (`sync::pick_lane`), so the barriers in the lists order them.
static TARGETS: Mutex<[Option<Target<OwnImage>>; INPUTS]> = Mutex::new([const { None }; INPUTS]);

fn target(input: Input, size: [u32; 2]) -> Result<Arc<OwnImage>, String> {
    let slot = &mut TARGETS.lock().unwrap_or_else(|e| e.into_inner())[input as usize];
    sized(slot, size, || {
        let image = raw::own(size, input.written().0, "FSR 4's repaired input")?;
        tracing::info!(
            ?size,
            ?input,
            "FSR 4: an input is repaired in an image of ours"
        );
        Ok(image)
    })
}

/// What `slot` keeps for `size`, or a new one in its place.
fn sized<T>(
    slot: &mut Option<Target<T>>,
    size: [u32; 2],
    make: impl FnOnce() -> Result<Arc<T>, String>,
) -> Result<Arc<T>, String> {
    if let Some((_, kept)) = slot.as_ref().filter(|(old, _)| *old == size) {
        return Ok(kept.clone());
    }
    // The old one goes first, for its memory. Lists that use it hold it until the card is done with them.
    *slot = None;
    Ok(slot.insert((size, make()?)).1.clone())
}

struct Repair {
    pass: &'static Pass,
    source: Arc<NativeImage>,
    target: Arc<OwnImage>,
    groups: [u32; 3],
}

/// What repairs `given`, with the image FSR 4 then reads; `None` where it can hold nothing bad.
fn repair(
    ctx: &'static VkContext,
    input: Input,
    given: &Image,
    source: &Arc<NativeImage>,
) -> Result<Option<(Image, Repair)>, String> {
    let Some(format) = input.read(&given.description) else {
        return Ok(None);
    };
    let size = [given.description[2], given.description[3]];
    let source = sampled(source.clone(), format as i32, size)
        .ok_or("the title's image cannot be sampled as it is")?;
    let pass = pass(ctx, input)?;
    let target = target(input, size)?;
    let mut description = given.description;
    (description[1], description[7]) = (input.written().1, 0);
    let image = Image {
        image: target.image,
        description,
    };
    let groups = [size[0].div_ceil(GROUP), size[1].div_ceil(GROUP), 1];
    let repair = Repair {
        pass,
        source,
        target,
        groups,
    };
    Ok(Some((image, repair)))
}

/// Puts each input's repaired image in its place. One that cannot be repaired stays as it was, and so do all in a
/// list other than a graphics list (see `TARGETS`): the upscaling goes on either way.
fn replace<T>(
    graphics: bool,
    inputs: &mut [(Input, &mut Image)],
    mut repair: impl FnMut(Input, &Image) -> Result<Option<(Image, T)>, String>,
) -> SmallVec<[T; INPUTS]> {
    let mut repairs = SmallVec::new();
    if !graphics {
        static SAID: Once = Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                "FSR 4: an upscaling outside a graphics list reads the title's inputs unrepaired, and may glitter"
            )
        });
        return repairs;
    }
    for (input, image) in inputs {
        match repair(*input, image) {
            Ok(Some((repaired, pass))) => {
                **image = repaired;
                repairs.push(pass);
            }
            Ok(None) => {}
            Err(why) => {
                static SAID: [Once; INPUTS] = [const { Once::new() }; INPUTS];
                SAID[*input as usize].call_once(|| {
                    tracing::warn!(%why, ?input, "FSR 4: an input goes to it unrepaired, and may glitter")
                });
            }
        }
    }
    repairs
}

/// Records the repair of FSR 4's inputs in the title's list, if that is one of the `graphics` queue, and has `u` name
/// the repaired images. When `color_repaired` is set, the colour pass already ran inside `steady` and only motion
/// vectors are copied here.
pub(super) fn record(u: &mut Upscale, graphics: bool, color_repaired: bool) {
    let (Some(vk), Some(sources)) = (backend::get(), &u.inputs) else {
        return;
    };
    let ctx = vk.ctx;
    let repairs = if color_repaired {
        replace(
            graphics,
            &mut [(Input::Motion, &mut u.motion)],
            |input, given| repair(ctx, input, given, &sources[input as usize]),
        )
    } else {
        replace(
            graphics,
            &mut [
                (Input::Colour, &mut u.color),
                (Input::Motion, &mut u.motion),
            ],
            |input, given| repair(ctx, input, given, &sources[input as usize]),
        )
    };
    if repairs.is_empty() {
        return;
    }
    // Each image is written whole, so what it held may go. From UNDEFINED every time: a list that is dropped leaves
    // a new image as it was.
    let whole: SmallVec<[_; INPUTS]> = repairs
        .iter()
        .map(|r| {
            image_barrier(
                r.target.image,
                r.target.range(),
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
            )
        })
        .collect();
    barrier(ctx, u.cmd, &whole);
    for r in &repairs {
        let views = [r.source.default_view, r.target.view];
        // SAFETY: the title's recording command buffer; the images are in GENERAL and held until it retires.
        unsafe { r.pass.dispatch(u.cmd, views, [], [], r.groups) };
    }
    barrier(ctx, u.cmd, &[]);
    sync::hold(u.cmd, repairs);
}
