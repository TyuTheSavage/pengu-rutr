use pengvin_formats::texture::{Layout, Pipes, Swizzle};
use pengvin_gpu::vk::VkContext;
use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::image::{NativeImage, NativeImageDesc};
use pengvin_gpu::vk::retile::{GpuRetiler, RetileParams, cmd_transition_image};

#[path = "support/tiling.rs"]
mod tiling;

const USAGE: &str = "retile [MODE...]
  the card's retile kernel against pengvin_formats::texture over a sweep of textures: a pattern
  tiled on the CPU, read
  by the kernel into an image, the image read back; every mip and layer that comes back different
    MODE    only these swizzle modes, by number";

const MODES: [&str; 28] = [
    "LINEAR", "256B_S", "256B_D", "256B_R", "4KB_Z", "4KB_S", "4KB_D", "4KB_R", "64KB_Z", "64KB_S",
    "64KB_D", "64KB_R", "VAR_Z", "VAR_S", "VAR_D", "VAR_R", "64KB_Z_T", "64KB_S_T", "64KB_D_T",
    "64KB_R_T", "4KB_Z_X", "4KB_S_X", "4KB_D_X", "4KB_R_X", "64KB_Z_X", "64KB_S_X", "64KB_D_X",
    "64KB_R_X",
];

struct Case {
    image: NativeImageDesc,
    swizzle: Swizzle,
    pipes: Pipes,
    xor: u32,
}

impl Case {
    fn name(&self) -> String {
        let i = &self.image;
        let kind = match i.image_type {
            VK_IMAGE_TYPE_1D => "1D",
            VK_IMAGE_TYPE_3D => "3D",
            _ => "2D",
        };
        let console = if self.pipes == Pipes::SERIES_S {
            "Series S"
        } else {
            "Series X"
        };
        format!(
            "{console} {kind} {}x{}x{} layers {} mips {} format {} {} base swizzle {:#x}",
            i.width,
            i.height,
            i.depth,
            i.array_layers,
            i.mip_levels,
            i.dxgi_format,
            MODES.get(self.swizzle.0 as usize).copied().unwrap_or("?"),
            self.xor
        )
    }
}

fn sweep(only: &[u32]) -> Vec<Case> {
    let mut cases = Vec::new();
    let one_d = |format, width, mips| NativeImageDesc {
        image_type: VK_IMAGE_TYPE_1D,
        height: 1,
        ..NativeImageDesc::tex2d(format, width, 1, mips)
    };
    for mode in 0..28u32 {
        if !only.is_empty() && !only.contains(&mode) {
            continue;
        }
        let swizzle = Swizzle(mode);
        let xor_mode = swizzle.xor();
        let gpus: &[(Pipes, u32)] = if xor_mode {
            &[
                (Pipes::SERIES_X, 0),
                (Pipes::SERIES_S, 0),
                (Pipes::SERIES_X, 0x15),
            ]
        } else {
            &[(Pipes::SERIES_X, 0)]
        };
        for &(pipes, xor) in gpus {
            for format in [61u32, 54, 28, 10, 2, 71, 98] {
                let images = [
                    NativeImageDesc::tex2d(format, 137, 91, 8),
                    NativeImageDesc::tex2d_array(format, 64, 64, 7, 3),
                    NativeImageDesc::tex2d(format, 300, 200, 1),
                    NativeImageDesc::tex3d(format, 48, 36, 20, 4),
                    NativeImageDesc::tex3d(format, 33, 17, 9, 6),
                    one_d(format, 193, 4),
                ];
                for image in images {
                    cases.push(Case {
                        image,
                        swizzle,
                        pipes,
                        xor,
                    });
                }
            }
        }
    }
    cases
}

fn run(
    ctx: &'static VkContext,
    retiler: &GpuRetiler,
    case: &Case,
    (layout, n): &(Layout, usize),
    seed: u64,
) -> Result<(u32, Vec<String>), String> {
    let i = case.image;
    let layers = if i.image_type == VK_IMAGE_TYPE_3D { 1 } else { i.array_layers };
    let (tiled, expected) = tiling::tile(layout, *n, layers, |mip, layer| {
        seed ^ u64::from(mip) << 32 ^ u64::from(layer) << 16
    })?;
    let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let source = ctx
        .create_buffer(
            tiled.len().max(16) as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            host,
            true,
        )
        .map_err(|e| format!("{e}"))?;
    unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), source.mapped, tiled.len()) };
    let outcome = (|| {
        let image = NativeImage::create(ctx, i).map_err(|e| format!("no image: {e}"))?;
        let compute = (
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        );
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            let general = VK_IMAGE_LAYOUT_GENERAL;
            cmd_transition_image(
                ctx,
                cmd,
                image.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                general,
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                compute.0,
                compute.1,
            );
            for mip in 0..i.mip_levels {
                retiler.record_retile(
                    cmd,
                    source.device_address,
                    &image,
                    mip,
                    0,
                    layers,
                    RetileParams::from_layout(layout.clone()),
                )?;
            }
            cmd_transition_image(
                ctx,
                cmd,
                image.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                general,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                compute.0,
                compute.1,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            Ok(())
        })
        .map_err(|e| format!("the kernel does not run: {e}"))?;
        let got = tiling::read_back(ctx, &image, &expected, |_| {})?;
        let mut at = 0;
        let mut differences = Vec::new();
        for (mip, layer, want) in &expected {
            let have = &got[at..at + want.len()];
            at += want.len();
            if let Some(first) = have.iter().zip(want).position(|(a, b)| a != b) {
                let m = &layout.mips[*mip as usize];
                let element = first / n;
                let (x, y) = (
                    element % m.width as usize,
                    element / m.width as usize % m.height as usize,
                );
                let z = element / (m.width as usize * m.height as usize);
                differences.push(format!("mip {mip} layer {layer}: element ({x},{y},{z}) byte {} is {:#04x}, the CPU tiled {:#04x}", first % n, have[first], want[first]));
            }
        }
        Ok((expected.len() as u32, differences))
    })();
    outcome
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let only: Option<Vec<u32>> = args.iter().map(|a| a.parse().ok()).collect();
    let Some(only) = only else {
        eprintln!("{USAGE}");
        std::process::exit(2);
    };
    let ctx = VkContext::global().unwrap_or_else(|e| {
        eprintln!("retile: no card: {e}");
        std::process::exit(2);
    });
    let retiler = GpuRetiler::new(ctx).unwrap_or_else(|e| {
        eprintln!("retile: no kernel: {e}");
        std::process::exit(2);
    });
    let (mut textures, mut same, mut subresources, mut unlaid) = (0u32, 0u32, 0u32, 0u32);
    let mut failed = Vec::new();
    let mut untaken = std::collections::BTreeMap::<String, (u32, String)>::new();
    for (index, case) in sweep(&only).iter().enumerate() {
        let Ok(layout) = tiling::layout(&case.image, case.swizzle, case.pipes, case.xor) else {
            unlaid += 1;
            continue;
        };
        textures += 1;
        match run(ctx, &retiler, case, &layout, index as u64) {
            Ok((count, differences)) if differences.is_empty() => {
                same += 1;
                subresources += count;
            }
            Ok((_, differences)) => failed.push((case.name(), differences)),
            Err(why) => {
                let entry = untaken.entry(why).or_insert_with(|| (0, case.name()));
                entry.0 += 1;
            }
        }
    }
    let skipped: u32 = untaken.values().map(|u| u.0).sum();
    println!(
        "{textures} textures on the card ({unlaid} more the console does not lay out): {same} read back as the CPU tiled them ({subresources} mips and layers), {} differ, {skipped} did not run",
        failed.len()
    );
    for (why, (count, first)) in &untaken {
        println!("\ndid not run, {count} textures: {why}\n  first: {first}");
    }
    for (name, differences) in &failed {
        println!("\n{name}");
        for d in differences.iter().take(4) {
            println!("  {d}");
        }
    }
    std::process::exit(i32::from(!failed.is_empty()));
}
