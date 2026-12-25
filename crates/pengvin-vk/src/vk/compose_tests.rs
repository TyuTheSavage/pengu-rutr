use super::super::harness::{Runner, SAMPLED};
use super::super::image::NativeImageDesc;
use super::super::retile::cmd_transition_image;
use super::*;

const W: u32 = 128;
const H: u32 = 72;
const HUD_W: u32 = W * 3 / 2;
const HUD_H: u32 = H * 3 / 2;

fn upload(
    ctx: &'static VkContext,
    runner: &Runner,
    desc: NativeImageDesc,
    data: &[u8],
) -> NativeImage {
    let image = runner.texture(desc, data).unwrap();
    ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
        cmd_transition_image(
            ctx,
            cmd,
            image.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            SAMPLED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        );
        Ok(())
    })
    .unwrap();
    image
}

const READ: VkImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

fn render(
    runner: &Runner,
    composer: &Composer,
    planes: &[Plane],
    mode: Composition,
    dxgi: u32,
) -> Vec<u8> {
    runner.canvas(&[dxgi], None, W, H).unwrap().capture(|cmd, image, view, extent| {
        composer.record_into(cmd, planes, image, view, extent, READ, mode, None, Overlays::default());
    })
}

fn pixel(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
    let at = ((y * W + x) * 4) as usize;
    bytes[at..at + 4].try_into().unwrap()
}

fn hud() -> Vec<u8> {
    (0..HUD_H)
        .flat_map(|y| {
            (0..HUD_W).flat_map(move |x| {
                if (HUD_W / 2..HUD_W * 7 / 8).contains(&x)
                    && (HUD_H / 4..HUD_H * 3 / 4).contains(&y)
                {
                    if x == HUD_W / 2 {
                        [48, 16, 0, 64]
                    } else if (HUD_W * 3 / 4..HUD_W * 3 / 4 + 3).contains(&x) {
                        [255, 255, 255, 255]
                    } else {
                        [96, 32, 0, 128]
                    }
                } else {
                    [0, 0, 0, 0]
                }
            })
        })
        .collect()
}

#[test]
fn present_direct_keeps_native_sdr_pixels_with_a_visible_hud() {
    let ctx = VkContext::global().unwrap();
    let runner = Runner::new(ctx).unwrap();
    let composer = Composer::new(ctx, VK_FORMAT_B8G8R8A8_UNORM, Output::Sdr).unwrap();
    let scene_bytes: Vec<_> = (0..H)
        .flat_map(|_| {
            (0..W).flat_map(|x| {
                if x < W / 2 && x % 2 == 0 {
                    [224, 176, 120, 255]
                } else {
                    [40, 80, 120, 255]
                }
            })
        })
        .collect();
    let scene = upload(
        ctx,
        &runner,
        NativeImageDesc::tex2d(28, W, H, 1),
        &scene_bytes,
    );
    let hud = upload(
        ctx,
        &runner,
        NativeImageDesc::tex2d(28, HUD_W, HUD_H, 1),
        &hud(),
    );
    for placement in [None, Some([0.25 + 0.5 / W as f32, 0.125, 0.95, 0.875])] {
        let planes = [
            Plane::new(&scene, Space::Srgb),
            Plane { placement, ..Plane::new(&hud, Space::Srgb) },
        ];
        let before = render(&runner, &composer, &planes, Composition::Legacy, 87);
        let after = render(&runner, &composer, &planes, Composition::PreserveNativeSdr, 87);
        let mut mislabeled = planes;
        mislabeled[1].space = Space::Pq;
        assert_eq!(
            render(&runner, &composer, &mislabeled, Composition::Legacy, 87),
            render(&runner, &composer,
                &mislabeled,
                Composition::PreserveNativeSdr,
                87
            ),
            "even an RGBA8 source of a PQ plane must stay on the grid"
        );
        let mut changed = 0;
        for y in 0..H {
            for x in 0..W / 4 {
                let [r, g, b, a] = pixel(&scene_bytes, x, y);
                assert_eq!(pixel(&after, x, y), [b, g, r, a], "uncovered scene {x},{y}");
                changed += usize::from(pixel(&before, x, y) != [b, g, r, a]);
            }
        }
        assert!(
            changed > 0,
            "the legacy grid must exercise the scene resampling"
        );
        let got = pixel(&after, W * 5 / 8 + 3, H / 2);
        let want = [60u8, 72, 116, 255];
        assert!(
            got.into_iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1),
            "HUD blend: {got:?}"
        );
    }
}
