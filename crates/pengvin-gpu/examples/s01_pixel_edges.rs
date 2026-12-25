//! S01/S12 pixel parity using the maintainer's procedural smoke and edge controls.
#[allow(dead_code)]
#[path = "s01_fixture/gpu.rs"]
mod gpu;
use gpu::{ARGUMENTS, Commands, Draw, Pipeline, Targets, build_pipeline, production};
use pengvin_gpu::vk::descriptors::SamplerDesc;
use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::harness::{Runner as HardwareRunner, SAMPLED};
use pengvin_gpu::vk::{NativeImage, NativeImageDesc, VkContext};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[path = "s01_fixture/compare.rs"]
mod compare;
#[path = "s01_fixture/scene.rs"]
mod scene;
#[path = "s01_fixture/skin.rs"]
mod skin;
use compare::Frame;
use scene::{BASE, CASES, Push, SIDE};
const HIDDEN: usize = 63;
const MASKS: [u32; 5] = [1, 2, 4, 8, 6];
mod translate {
    pub fn hash(b: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(b))
    }
}
type Canvas = Targets;
type Pipes = Vec<[Pipeline; 2]>;
fn textures(
    runner: &Runner,
    side: usize,
) -> Result<(Vec<NativeImage>, [[u32; 8]; 5], [[u32; 4]; 2])> {
    let ctx = runner.gpu.context();
    let mut textures = Vec::new();
    let mut table = [[0; 8]; 5];
    for (i, slot) in table.iter_mut().enumerate() {
        let layers = if i == 4 { 4 } else { 1 };
        let mips = if i == 3 { 5 } else { 1 };
        let desc = NativeImageDesc::tex2d_array(28, side as u32, side as u32, layers, mips);
        let mut bytes = Vec::new();
        for mip in 0..mips {
            for layer in 0..layers {
                for y in 0..(side >> mip) {
                    for x in 0..(side >> mip) {
                        let a = if (x + y + i + layer as usize) % 3 == 0 {
                            255
                        } else if x % 4 == 0 {
                            0
                        } else {
                            87
                        };
                        let rgba = [
                            (19 * x + 7 * y + 13 * i + 31) as u8,
                            (101 + 7 * x + 5 * y + 41 * i) as u8,
                            (131 + 5 * y + layer as usize * 5 + 13 * i + 11 * mip as usize) as u8,
                            a,
                        ];
                        bytes.extend(rgba);
                    }
                }
            }
        }
        let image = runner.gpu.texture(desc, &bytes)?;
        let t = ctx
            .descriptors()
            .sampled_image_tsharp(image.default_view, SAMPLED);
        *slot = t;
        assert_ne!(t, [0; 8]);
        textures.push(image);
    }
    let linear = SamplerDesc::default();
    let nearest = SamplerDesc {
        mag_filter: 0,
        min_filter: 0,
        mipmap_mode: 0,
        address_u: 2,
        address_v: 2,
        address_w: 2,
        ..linear
    };
    let samplers = [
        ctx.descriptors().sampler_ssharp(&linear)?.1,
        ctx.descriptors().sampler_ssharp(&nearest)?.1,
    ];
    assert_ne!(samplers[0], samplers[1]);
    Ok((textures, table, samplers))
}
struct Input {
    _textures: Vec<NativeImage>,
    runs: Vec<(u64, Vec<u8>)>,
    sets: Vec<Vec<Push>>,
}
impl Input {
    fn new(r: Option<&Runner>, skinned: bool) -> Result<Self> {
        let mut images = Vec::new();
        let mut runs: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut end = BASE;
        let mut sets = Vec::new();
        for (tex, views) in [(16, &[0][..]), (256, &[64, 128, 256][..])] {
            let (held, table, samplers) = match r {
                Some(r) => textures(r, tex)?,
                None => (vec![], [[0; 8]; 5], [[0; 4]; 2]),
            };
            images.extend(held);
            for &size in views {
                let origin = end;
                let (mut bytes, mut pushes) = scene::build(origin, &table, &samplers);
                scene::check(origin, &bytes, &pushes);
                if size != 0 {
                    scene::dense(&mut bytes, &mut pushes, size)
                }
                if skinned {
                    skin::patch(&mut bytes, &pushes);
                }
                end += bytes.len() as u32;
                runs.push((u64::from(origin), bytes));
                sets.push(pushes);
            }
        }
        if let Some(r) = r {
            r.gpu.place(&runs)?;
        }
        Ok(Self {
            _textures: images,
            runs,
            sets,
        })
    }
    fn first(&self) -> &[u8] {
        &self.runs[0].1
    }
    fn restore(&self) {
        let mut same = true;
        for (at, memory) in &self.runs {
            let mapped =
                unsafe { std::slice::from_raw_parts_mut(*at as usize as *mut u8, memory.len()) };
            same &= mapped == memory.as_slice();
            mapped.copy_from_slice(memory);
        }
        assert!(same, "read-only input modified during render");
    }
}
#[derive(Clone, Copy)]
struct Tile {
    x: usize,
    y: usize,
    size: usize,
    id: usize,
    push: Push,
}
fn exact(label: &str, width: usize, a: &Frame, b: &Frame) -> Result<()> {
    assert_eq!((a.len(), b.len()), (7, 7));
    for k in 0..7 {
        assert_eq!(a[k].len(), width * width * 4);
        assert_eq!(a[k].len(), b[k].len());
        if a[k] != b[k] {
            let i = a[k].iter().zip(&b[k]).position(|(x, y)| x != y).unwrap() / 4;
            let at = 4 * i..4 * i + 4;
            return Err(format!(
                "{label} plane={k} x={} y={} a={:02x?} b={:02x?}",
                i % width,
                i / width,
                &a[k][at.clone()],
                &b[k][at]
            )
            .into());
        }
    }
    Ok(())
}
fn stencil(z: &[u8], st: &[u8]) -> Result<()> {
    assert_eq!(z.len(), st.len() * 4);
    for (i, (d, &v)) in z.chunks_exact(4).zip(st).enumerate() {
        let want = if d == [0; 4] { 90 } else { 0 };
        if v != want {
            return Err(format!("stencil pixel {i}: {v:02x} != {want:02x}").into());
        }
    }
    Ok(())
}
fn smoke(r: &Runner, canvas: &Canvas, pipes: &Pipes, input: &Input) -> Result<()> {
    for id in 0..pipes.len() {
        let mut report = compare::Report::new(false);
        let mut control = None;
        let push = &input.sets[0];
        for (case, mask) in (0..CASES.len())
            .map(|c| (c, 0))
            .chain(MASKS.map(|m| (15, m)))
        {
            let mut words = push[case];
            words[HIDDEN] = mask;
            let call = [Tile {
                x: 0,
                y: 0,
                size: SIDE,
                id,
                push: words,
            }];
            let draw = |arm| r.render(pipes, canvas, &call, arm);
            let a = draw(0)?;
            report.oracle(case, mask, &a)?;
            let b = draw(1)?;
            exact("materials", SIDE, &a, &b)?;
            report.compare(case, "NT/NN", &a, &b, false);
            if case == 15 && mask == 0 {
                control = Some(b)
            }
            if mask == 1 {
                let wrong = control.take().unwrap();
                assert!(a[6] != wrong[6] && a[0] != wrong[0]);
                assert!(exact("negative mask", SIDE, &a, &wrong).is_err());
                let mut bit = a.clone();
                bit[5][3] ^= 1;
                assert!(exact("negative rt5", SIDE, &a, &bit).is_err());
                for i in 0..7 {
                    let mut bad = a.clone();
                    bad[i][0] ^= 1;
                    assert!(exact("flipped", SIDE, &a, &bad).is_err());
                }
                let mut bytes: Vec<u8> = a[6]
                    .chunks_exact(4)
                    .map(|d| if d == [0; 4] { 90 } else { 0 })
                    .collect();
                assert!(bytes.contains(&90) && bytes.contains(&0));
                stencil(&a[6], &bytes)?;
                bytes[17] ^= 1;
                assert!(stencil(&a[6], &bytes).is_err());
                println!(
                    "negative shader={id} ignored_mask=detected rt0-5+depth+stencil_bit=detected"
                );
            }
        }
        assert!(report.finish(id == 1));
        for mask in 0..16u32 {
            let mut words = push[15];
            words[HIDDEN] = mask;
            let tile = [Tile {
                x: 0,
                y: 0,
                size: SIDE,
                id,
                push: words,
            }];
            let draw = |arm| r.render(pipes, canvas, &tile, arm);
            let a = draw(0)?;
            compare::coverage(&a[6], mask)?;
            let b = draw(1)?;
            exact("all masks", SIDE, &a, &b)?;
        }
        println!("all masks id={id} matched");
    }
    Ok(())
}

fn edge_cases(
    r: &Runner,
    canvas: &Canvas,
    pipes: &Pipes,
    input: &Input,
    skinned: bool,
) -> Result<()> {
    let mut cases = input.first()[..16 * scene::STRIDE].to_vec();
    let pushes = scene::edge(&mut cases, input.sets[0][15], skinned);
    let dest = unsafe { std::slice::from_raw_parts_mut(BASE as usize as *mut u8, cases.len()) };
    assert_eq!(dest.len(), cases.len());
    assert!(dest == &input.first()[..cases.len()]);
    dest.copy_from_slice(&cases);
    let mut run = || -> Result<()> {
        let width = 4 * SIDE;
        let tile_plane = |f: &Frame, plane: usize, k: usize| -> Vec<u8> {
            let x = (k % 4) * SIDE;
            let y = (k / 4) * SIDE;
            let mut tile = Vec::with_capacity(4 * SIDE * SIDE);
            for row in y..y + SIDE {
                tile.extend_from_slice(
                    &f[plane][4 * (row * width + x)..4 * (row * width + x + SIDE)],
                );
            }
            tile
        };
        for id in 0..pipes.len() {
            let mut anchor = None;
            for round in 0..=18usize {
                if round == 18 {
                    scene::change_bias(dest, 3.875);
                }
                let indices: [usize; 16] = std::array::from_fn(|k| match round {
                    16 => k ^ 1,
                    17 if k < 4 => k ^ 2,
                    _ => k,
                });
                let calls: Vec<_> = indices
                    .iter()
                    .enumerate()
                    .map(|(k, &i)| {
                        let mut push = pushes[i];
                        push[HIDDEN] = if round == 0 || round >= 16 {
                            0
                        } else {
                            1 + ((round - 1 + k) % 15) as u32
                        };
                        Tile {
                            x: (k % 4) * SIDE,
                            y: (k / 4) * SIDE,
                            size: SIDE,
                            id,
                            push,
                        }
                    })
                    .collect();
                let draw = |arm| r.render(pipes, canvas, &calls, arm);
                let a = draw(0)?;
                let b = draw(1)?;
                let name = format!("edge skinned={skinned} id={id} round={round}");
                for (k, t) in calls.iter().enumerate() {
                    let m = t.push[HIDDEN];
                    compare::coverage(&tile_plane(&a, 6, k), m).map_err(|e| {
                        format!("{name} {} mask={m:x}: {e}", scene::EDGE_NAMES[indices[k]])
                    })?;
                }
                if let Err(e) = exact(&name, width, &a, &b) {
                    for k in 0..16 {
                        let extract = |frame: &Frame| {
                            (0..7).map(|p| tile_plane(frame, p, k)).collect::<Frame>()
                        };
                        let aa = extract(&a);
                        let bb = extract(&b);
                        let info = format!(
                            "{name} case={} mask={:x}",
                            scene::EDGE_NAMES[indices[k]],
                            calls[k].push[HIDDEN]
                        );
                        if aa != bb {
                            exact(&info, SIDE, &aa, &bb)?;
                        }
                    }
                    return Err(e);
                }
                if round == 0 {
                    anchor = Some(a);
                } else if round >= 16 {
                    let base = anchor.as_ref().unwrap();
                    let (why, slots) = match round {
                        16 => ("gradient-alias-weights", &[0, 2, 10, 14][..]),
                        17 => ("emissive", &[0, 1][..]),
                        _ => ("mip-bias", &[10, 11][..]),
                    };
                    for &k in slots {
                        let changed: [usize; 6] = std::array::from_fn(|p| {
                            tile_plane(base, p, k)
                                .chunks_exact(4)
                                .zip(tile_plane(&a, p, k).chunks_exact(4))
                                .filter(|(x, y)| x != y)
                                .count()
                        });
                        println!(
                            "{name} probe={why} control={} delta={changed:?}",
                            scene::EDGE_NAMES[k]
                        );
                        if round == 16 && (k == 10 || k == 14 && !skinned) || round == 18 && id == 0
                        {
                            assert_eq!(changed, [0; 6], "equivalent control differs");
                        }
                        if id == 1
                            && (round == 16 && k == 0
                                || round == 17 && k == 0
                                || round == 18 && k == 10)
                        {
                            assert_ne!(changed, [0; 6], "inert probe: {why}");
                        }
                    }
                    if round == 18 {
                        scene::change_bias(dest, 0.625);
                    }
                }
            }
            println!("edge parity skinned={skinned} id={id} cases=16 masks=16 calls=304 exact");
        }
        Ok(())
    };
    let result = run();
    if result.is_ok() {
        assert!(dest == cases);
    }
    dest.copy_from_slice(&input.first()[..cases.len()]);
    result
}

struct Runner {
    gpu: HardwareRunner,
    commands: Commands,
}
impl Runner {
    fn render(&self, pipes: &Pipes, canvas: &Canvas, calls: &[Tile], arm: usize) -> Result<Frame> {
        let ctx = self.gpu.context();
        let pixels = (canvas.width * canvas.height) as usize;
        let back = self.commands.readback.at_least((29 * pixels) as u64)?;
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            canvas.transition(ctx, cmd, false);
            let tiles = calls.iter().map(|tile| {
                assert!(
                    tile.x + tile.size <= canvas.width as usize
                        && tile.y + tile.size <= canvas.height as usize
                );
                let mut push = tile.push;
                let hidden = std::mem::take(&mut push[HIDDEN]);
                assert!(hidden < 16);
                Draw {
                    pipeline: &pipes[tile.id][arm],
                    area: VkRect2D {
                        offset: VkOffset2D {
                            x: tile.x as i32,
                            y: tile.y as i32,
                        },
                        extent: VkExtent2D {
                            width: tile.size as u32,
                            height: tile.size as u32,
                        },
                    },
                    push,
                    mask: !hidden as u8 & 15,
                    draws: 1,
                }
            });
            self.commands.render(cmd, canvas, 0., 90, tiles);
            canvas.copy(ctx, cmd, back.buffer, 0);
            Ok(())
        })?;
        let bytes = unsafe { std::slice::from_raw_parts(back.mapped, 29 * pixels) };
        let frame: Frame = (0..7)
            .map(|i| bytes[4 * pixels * i..4 * pixels * (i + 1)].to_vec())
            .collect();
        stencil(&frame[6], &bytes[28 * pixels..29 * pixels])?;
        Ok(frame)
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    assert!(
        (2..=3).contains(&args.len()),
        "stock directory, candidate directory and optional --skinned required"
    );
    let skinned = match args.get(2) {
        None => false,
        Some(arg) if arg == "--skinned" => true,
        Some(_) => return Err("expected --skinned".into()),
    };
    let stock = std::path::Path::new(&args[0]);
    let candidate = std::path::Path::new(&args[1]);
    let mesh = production(stock, "ms");
    assert_eq!(mesh, production(candidate, "ms"));
    let pixels = [production(stock, "ps"), production(candidate, "ps")];
    for (label, words) in [
        ("mesh", &mesh),
        ("stock_pixel", &pixels[0]),
        ("candidate_pixel", &pixels[1]),
    ] {
        println!("{label} sha256={}", gpu::sha256(words));
    }
    let ctx = VkContext::global()?;
    let target = ctx.host().shader_target().ok_or("missing shader target")?;
    assert_eq!(target.gfx, pengvin_shader::HostGfx::Gfx11);
    assert!(target.gfx11_native_buffers && !target.quad_mask_word);
    let gpu = HardwareRunner::new(ctx)?;
    gpu.declare((4 << 20, 1 << 37))?;
    let mut arguments = vec![0u8; 4096];
    for (i, word) in [16u32, 1, 1].into_iter().enumerate() {
        arguments[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
    }
    gpu.place(&[(ARGUMENTS, arguments)])?;
    let r = Runner {
        gpu,
        commands: Commands::new(ctx)?,
    };
    compare::controls();
    let input = Input::new(Some(&r), skinned)?;
    let small = Targets::new(ctx, 64, 64);
    let edge = Targets::new(ctx, 256, 256);
    let build = |pixel: &[u32]| build_pipeline(ctx, &small, &mesh, pixel, VK_COMPARE_OP_GREATER_OR_EQUAL, 0);
    let pipes = vec![[build(&pixels[0])?, build(&pixels[1])?]];
    smoke(&r, &small, &pipes, &input)?;
    input.restore();
    edge_cases(&r, &edge, &pipes, &input, skinned)?;
    input.restore();
    drop(pipes);
    println!(
        "{} hardware-mask smoke and edge suite passed; stencil checked on every readback",
        if skinned { "S12" } else { "S01" }
    );
    Ok(())
}
