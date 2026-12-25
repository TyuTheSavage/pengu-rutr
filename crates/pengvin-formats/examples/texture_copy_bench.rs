use std::hint::black_box;
use std::time::Instant;

use pengvin_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

fn main() {
    for (name, format, swizzle) in [
        ("RGBA8 64KB_R_X", 28, Swizzle::SW_64KB_R_X),
        ("BC7 64KB_D", 98, Swizzle::SW_64KB_D),
        ("BC1 64KB_S", 71, Swizzle::SW_64KB_S),
        ("RGBA8 4KB_D", 28, Swizzle::SW_4KB_D),
        ("R8 64KB_S", 61, Swizzle::SW_64KB_S),
        ("RGBA8 linear", 28, Swizzle::LINEAR),
    ] {
        let texture = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth_or_array: 1,
            mips: 1,
            format,
            samples: 1,
            swizzle,
        })
        .unwrap();
        let layout = &texture.planes[0].layout;
        let mip = &layout.mips[0];
        let pitch = mip.width as usize * layout.desc.element_bytes as usize;
        let len = pitch * mip.height as usize;
        let mut tiled: Vec<_> = (0..layout.size)
            .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
            .collect();
        let mut linear = vec![0; len];
        for detile in [true, false] {
            let mut samples = [0.; 9];
            const COPIES: u32 = 64;
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..COPIES {
                    if detile {
                        layout
                            .detile(black_box(&tiled), 0, 0, black_box(&mut linear), pitch, len)
                            .unwrap();
                    } else {
                        layout
                            .tile(black_box(&mut tiled), 0, 0, black_box(&linear), pitch, len)
                            .unwrap();
                    }
                }
                *sample = start.elapsed().as_secs_f64() * 1e6 / f64::from(COPIES);
            }
            samples.sort_by(f64::total_cmp);
            let (action, output) = if detile {
                ("detile", &linear)
            } else {
                ("tile", &tiled)
            };
            let checksum = output.iter().fold(0u64, |acc, &v| {
                acc.rotate_left(7).wrapping_add(u64::from(v))
            });
            println!(
                "{name:15} {action:6} {:7.2} us/copy  {checksum:016x}",
                samples[4]
            );
        }
    }
}
