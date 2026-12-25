//! Recolours a fur mask's BC1 or an eye's BC7 DDS file the way the texture override does, and
//! times it.
//!
//! `cargo run --release -p pengvin-gpu --example texture_override_preview -- <file.dds> <item hex>
//!  <out.ppm> [z0|-] [z1|-] [z2|-] [eye|-] [raw_out]` (colours as rrggbb; an eye takes only `eye`). Writes
//! level 0 before and after, side by side, and prints the time of decode + recolour + encode for
//! the whole chain. Passing an 8th argument `raw_out` also writes level 0 decoded, RGBA, as is.

use pengvin_gpu::d3d12x::texture_override::{
    Colours, EYES, Kind, MASKS, bc1, bc7, recolour_blocks,
};

fn colour(arg: Option<&String>) -> Option<[u8; 3]> {
    let s = arg?.trim_start_matches('#');
    let v = u32::from_str_radix(s, 16).ok().filter(|_| s.len() == 6)?;
    Some([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: <file.dds> <item hex> <out.ppm> [z0] [z1] [z2] [eye]");
        std::process::exit(2);
    }
    let data = std::fs::read(&args[1]).expect("the DDS file");
    let item = u32::from_str_radix(args[2].trim_start_matches("0x"), 16).expect("an item id");
    let mask = MASKS.iter().chain(&EYES).find(|m| m.item == item).expect("a mask or an eye");
    let block = mask.kind.block_bytes();
    let decode = |bytes: &[u8], bw, bh| match mask.kind {
        Kind::FurMask => bc1::decode(bytes, bw, bh),
        Kind::OwnEye | Kind::CustomBc7 => bc7::decode(bytes, bw, bh),
    };
    let colours = Colours {
        zones: [colour(args.get(4)), colour(args.get(5)), colour(args.get(6))],
        eye: colour(args.get(7)),
        ..Colours::default()
    };
    let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().expect("4 bytes"));
    let (height, width, mips) = (u32_at(12) as usize, u32_at(16) as usize, u32_at(28).max(1));
    let start = if &data[84..88] == b"DX10" { 148 } else { 128 };
    let mut at = start;
    let mut chain = data.clone();
    let mut sides = None;
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 8);
    // The solid-colour tables are built once per process; not part of a recolour's time.
    let _ = bc1::encode_block(&[[1, 2, 3, 255]; 16]);
    let mut took = std::time::Duration::ZERO;
    for level in 0..mips {
        let (w, h) = ((width >> level).max(1), (height >> level).max(1));
        let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
        let len = bw * bh * block;
        if level == 0 {
            let before = decode(&data[at..at + len], bw, bh).expect("whole blocks");
            if let Some(raw) = args.get(8) {
                let bytes: Vec<u8> = before.iter().flatten().copied().collect();
                std::fs::write(raw, bytes).expect("the raw level written");
            }
            sides = Some((before, bw * 4, bh * 4));
        }
        let begun = std::time::Instant::now();
        recolour_blocks(mask, &colours, &mut chain[at..at + len], bw, bh, w, h, threads);
        took += begun.elapsed();
        at += len;
    }
    let (before, w, h) = sides.expect("level 0");
    let after = decode(&chain[start..], w / 4, h / 4).expect("whole blocks");
    let mut ppm = format!("P6\n{} {}\n255\n", w * 2, h).into_bytes();
    for y in 0..h {
        for side in [&before, &after] {
            for x in 0..w {
                ppm.extend_from_slice(&side[y * w + x][..3]);
            }
        }
    }
    std::fs::write(&args[3], ppm).expect("the picture written");
    println!("{} {}x{} {} levels: {:.2} ms", mask.label, width, height, mips, took.as_secs_f64() * 1e3);
}
