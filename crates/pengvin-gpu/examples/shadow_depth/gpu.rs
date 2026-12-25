use super::{
    Result, Stage,
    arena::Arena,
    scene::NO_POINTS,
    workloads::{Cases, Draw, SIZE, Sample},
};
use pengvin_gpu::vk::{
    VkBufferAlloc, VkContext, VkError,
    ffi::*,
    harness::{Call, Canvas, Drawn, Runner, STAGE_MESH, Shader},
    host,
};
use pengvin_shader::Target;

const PIXELS: usize = (SIZE * SIZE) as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    D16,
    D32,
}
const FORMATS: [Format; 2] = [Format::D16, Format::D32];

impl Format {
    fn dxgi(self) -> u32 {
        match self {
            Self::D16 => 55,
            Self::D32 => 40,
        }
    }
    fn clear(self) -> u32 {
        match self {
            Self::D16 => u16::MAX.into(),
            Self::D32 => 1f32.to_bits(),
        }
    }
    fn decode(self, bytes: &[u8]) -> Result<Vec<u32>> {
        match self {
            Self::D16 if bytes.len() == 2 * PIXELS || bytes.len() == 4 * PIXELS => Ok(bytes
                [..2 * PIXELS]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| u32::from(u16::from_le_bytes(pair)))
                .collect()),
            Self::D32 if bytes.len() == 4 * PIXELS => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| {
                    let f = f32::from_le_bytes(word);
                    if (0.0..=1.0).contains(&f) {
                        Ok(f.to_bits())
                    } else {
                        Err("invalid depth".into())
                    }
                })
                .collect(),
            _ => Err(format!("invalid {self:?} readback: {} bytes", bytes.len()).into()),
        }
    }
    fn nearer(self, left: u32, right: u32) -> bool {
        match self {
            Self::D16 => left < right,
            Self::D32 => f32::from_bits(left) < f32::from_bits(right),
        }
    }
}

fn compare(label: &str, a: &[u32], b: &[u32]) -> Result<()> {
    if a.len() != PIXELS || b.len() != PIXELS {
        return Err("incomplete depth image".into());
    }
    if let Some(p) = a.iter().zip(b).position(|(x, y)| x != y) {
        return Err(format!(
            "{label} depth mismatch at ({},{}): {:08x} vs {:08x}",
            p % SIZE as usize,
            p / SIZE as usize,
            a[p],
            b[p]
        )
        .into());
    }
    Ok(())
}

pub fn check_comparison() -> Result<()> {
    for format in FORMATS {
        let mut bytes = vec![0; 4 * PIXELS];
        let offset = match format {
            Format::D16 => {
                bytes[2 * PIXELS..].fill(0xff);
                2 * (PIXELS - 1)
            }
            Format::D32 => 4 * (PIXELS - 1),
        };
        let depths = format.decode(&bytes)?;
        assert_eq!(depths.len(), PIXELS);
        assert_eq!(depths[PIXELS - 1], 0);
        if format == Format::D16 {
            bytes[2 * PIXELS..].fill(0x77);
        }
        compare("equal", &depths, &format.decode(&bytes)?)?;
        bytes[offset] ^= 1;
        if compare("edited", &depths, &format.decode(&bytes)?).is_ok() {
            return Err(format!("one-bit {format:?} edit undetected").into());
        }
        println!("{format:?} comparator: identical accepted, one-bit edit rejected");
    }
    Ok(())
}

fn upload(buffer: &VkBufferAlloc, bytes: &[u8]) {
    assert!(bytes.len() <= buffer.size as usize);
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.mapped, bytes.len()) }
}

struct Lab<'a> {
    r: &'a Runner,
    single: Canvas,
    format: Format,
}

impl Lab<'_> {
    fn depth(&self, pipeline: &Drawn, draw: &Draw) -> Result<Vec<u32>> {
        let mut frames = self.r.draw(
            pipeline,
            &self.single,
            Some(&draw.push),
            &[],
            &Call::Mesh(draw.groups),
        )?;
        let frame = frames.pop().ok_or("missing depth attachment")?;
        self.format.decode(&frame)
    }

    fn read(&self, pipe: &Drawn, packed: bool, sample: &Sample) -> Result<Vec<u32>> {
        if packed {
            return self.depth(pipe, sample.rows.as_ref().unwrap());
        }
        let mut out = vec![self.format.clear(); PIXELS];
        for draw in &sample.singles {
            for (pixel, value) in out.iter_mut().zip(self.depth(pipe, draw)?) {
                if self.format.nearer(value, *pixel) {
                    *pixel = value
                }
            }
        }
        Ok(out)
    }

    fn verify(
        &self,
        label: &str,
        direct: &Drawn,
        candidates: &[(&str, &Drawn, bool)],
        cases: &[Sample],
    ) -> Result<()> {
        let mut digest = blake3::Hasher::new();
        let mut modes = Vec::new();
        let mut covered = 0;
        for (i, sample) in cases.iter().enumerate() {
            let a = self.read(direct, false, sample)?;
            let mut counts = [0; 16];
            for (p, &depth) in a.iter().enumerate() {
                let x = p % 128;
                let y = 127 - p / 128;
                if depth != self.format.clear() {
                    counts[x / 32 + 4 * (y / 32)] += 1;
                    covered += 1
                }
                match self.format {
                    Format::D16 => digest.update(&(depth as u16).to_le_bytes()),
                    Format::D32 => digest.update(&depth.to_le_bytes()),
                };
            }
            for (tile, &hits) in counts.iter().enumerate() {
                let threshold = if (12..=14).contains(&sample.probe) {
                    270
                } else {
                    400
                };
                let wanted = tile < sample.active as usize;
                if (wanted && hits < threshold) || (!wanted && hits > 0) {
                    return Err(format!("{label} {i}: bad reference mask {counts:?}").into());
                }
            }
            if self.format == Format::D32 && (13..=14).contains(&sample.probe) {
                let z = a[119 * 128 + 8];
                if z.abs_diff(0x3e978000) > 2 {
                    return Err(format!(
                        "{label} contraction reference z={z:08x} expected 3e978000 (fma 3e977fe8)"
                    )
                    .into());
                }
            }
            for &(arm, pipe, packed) in candidates
                .iter()
                .chain(candidates.iter().rev())
                .chain([("reference", direct, false)].iter())
            {
                let b = self.read(pipe, packed, sample)?;
                compare(
                    &format!("{label} sample={i} probe={} {arm}", sample.probe),
                    &a,
                    &b,
                )?;
            }
            if sample.rows.is_none() && sample.probe != NO_POINTS as u32 {
                modes.push(a)
            }
        }
        if modes.len() >= 16 {
            assert!(modes[1] == modes[15] && modes[13] == modes[14]);
        }
        for m in modes.chunks_exact(3).take(4) {
            assert!(m[0] == m[2]);
            assert!(m[0].iter().zip(&m[1]).any(|(x, y)| x != y));
        }
        if modes.len() > 16 {
            assert!(modes[16] == modes[17] && modes[18] == modes[19]);
            assert!(modes[16] != modes[18] && modes[21] == modes[0]);
        }
        println!(
            "{:?} {label} samples={} covered={covered} differences=0 blake3={}",
            self.format,
            cases.len(),
            digest.finalize()
        );
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    ctx: &'static VkContext,
    target: &Target,
    base: u32,
    stage: Stage,
    data: Vec<u8>,
    translator: (Vec<u32>, Option<Vec<u32>>),
    candidates: Vec<Vec<u32>>,
    timing: bool,
) -> Result<()> {
    if !ctx.extensions.mesh_shader {
        return Err("VK_EXT_mesh_shader unavailable".into());
    }
    let rebased = target.addresses == pengvin_shader::Addresses::Rebased;
    let lanes = host::wave_lanes(true, target.wave64);
    if ctx.subgroups.required(STAGE_MESH, lanes).is_none() {
        return Err(format!("{lanes}-lane mesh workgroups unavailable").into());
    }
    println!(
        "card={} candidates={} lanes={lanes} rebased={rebased}",
        ctx.device_name,
        candidates.len()
    );
    if candidates.is_empty() {
        println!("translator only: direct repeats and packed rows vs singles");
    }
    let bytes = data.len();
    let mut errors = Vec::new();
    if rebased {
        // The prefixes follow the scene in the arena, at title addresses like everything the shader reads.
        let pointers = u64::from(base) + bytes as u64;
        let cases = Cases::build(base, stage, pointers);
        let arena = Arena::new(ctx, &[(u64::from(base), &data), (pointers, &cases.prefixes)], 0, VK_SHADER_STAGE_ALL, &[])?;
        let r = Runner::new(ctx)?;
        for format in FORMATS {
            let compile = |words: &[u32], canvas: &Canvas| {
                r.drawn_title_bound(&[Shader { stage: STAGE_MESH, lanes: Some(lanes), words }], canvas, arena.layout, arena.set)
            };
            if let Err(e) = draw_format(&r, format, &cases, &translator, &candidates, timing, &compile) {
                errors.push(format!("{format:?}: {e}"));
            }
        }
    } else {
        let r = Runner::new(ctx)?;
        r.declare((4 << 20, 1 << 37))?;
        r.place(&[(u64::from(base), data)])?;
        let prefix = r.buffer(Cases::build(base, stage, 0).prefixes.len())?;
        let cases = Cases::build(base, stage, prefix.device_address);
        upload(&prefix, &cases.prefixes);
        for format in FORMATS {
            let compile = |words: &[u32], canvas: &Canvas| {
                r.drawn_title(&[Shader { stage: STAGE_MESH, lanes: Some(lanes), words }], canvas)
            };
            if let Err(e) = draw_format(&r, format, &cases, &translator, &candidates, timing, &compile) {
                errors.push(format!("{format:?}: {e}"));
            }
        }
        r.unplace(u64::from(base), bytes)?;
    }
    if !errors.is_empty() {
        return Err(errors.join("; ").into());
    }
    Ok(())
}

type TimedDraw = ([u32; 64], [u32; 3]);

const ROUNDS: usize = 9;
const ITERS: u32 = 100;
const WARM: u32 = 20_000;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Alternate two pipelines over the same draws in `ROUNDS` rounds of `ITERS` timed passes each, and report the
/// median pass of each and the median of the per-round ratios `second / first`. With the same pipeline in both arms
/// it is the control: its ratio shows the noise of the method.
fn time(
    r: &Runner,
    canvas: &Canvas,
    format: Format,
    label: &str,
    draws: &[TimedDraw],
    arms: [(&str, &Drawn); 2],
) -> Result<()> {
    let mut medians = [Vec::new(), Vec::new()];
    let mut ratios = Vec::new();
    for round in 0..ROUNDS {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut m = [0.0; 2];
        for k in order {
            m[k] = median(r.time_title_draws(arms[k].1, canvas, draws, 10, ITERS)?);
        }
        medians[0].push(m[0]);
        medians[1].push(m[1]);
        ratios.push(m[1] / m[0]);
    }
    let [a, b] = medians;
    println!(
        "{format:?} {label} timing: draws={} rounds={ROUNDS}x{ITERS} {}={:.2} us {}={:.2} us ratio={:.3} (rounds {:.3}..{:.3})",
        draws.len(),
        arms[0].0,
        median(a) / 1e3,
        arms[1].0,
        median(b) / 1e3,
        median(ratios.clone()),
        ratios.iter().copied().fold(f64::INFINITY, f64::min),
        ratios.iter().copied().fold(0.0, f64::max),
    );
    Ok(())
}

fn draw_format(
    r: &Runner,
    format: Format,
    cases: &Cases,
    translator: &(Vec<u32>, Option<Vec<u32>>),
    candidates: &[Vec<u32>],
    timing: bool,
    compile: &dyn Fn(&[u32], &Canvas) -> std::result::Result<Drawn, VkError>,
) -> Result<()> {
    let lab = Lab {
        r,
        format,
        single: r.canvas(&[], Some(format.dxgi()), SIZE, SIZE)?,
    };
    let mut pipes = Vec::new();
    let result = (|| -> Result<()> {
        // The translator's direct and rows modules, then the candidates' direct and rows.
        pipes.push(Some(compile(&translator.0, &lab.single)?));
        pipes.push(translator.1.as_deref().map(|rows| compile(rows, &lab.single)).transpose()?);
        for code in candidates {
            pipes.push(Some(compile(code, &lab.single)?));
        }
        let pipe = |k: usize| pipes.get(k).and_then(Option::as_ref);
        let mut direct = Vec::new();
        if let Some(candidate) = pipe(2) {
            direct.push(("candidate-direct", candidate, false));
        }
        let translator = pipe(0).unwrap();
        let original = |s: &Sample| s.probe < NO_POINTS as u32;
        let (direct_cases, no_points) = cases.direct.split_at(cases.direct.partition_point(original));
        lab.verify("direct", translator, &direct, direct_cases)?;
        if !no_points.is_empty() {
            lab.verify("direct-no-points", translator, &direct, no_points)?;
        }
        let mut batches = direct;
        if let Some(rows) = pipe(1) {
            batches.push(("translator-rows", rows, true));
        }
        if let Some(rows) = pipe(3) {
            batches.push(("candidate-rows", rows, true));
        }
        let (batch_cases, no_points_rows) = cases.batches.split_at(cases.batches.partition_point(original));
        lab.verify("batch", translator, &batches, batch_cases)?;
        if !no_points_rows.is_empty() {
            lab.verify("batch-no-points", translator, &batches, no_points_rows)?;
        }
        if !timing {
            return Ok(());
        }
        // Timing follows parity, so every timed sample has passed its coverage mask. Singles and packed rows are
        // timed apart: a rows module draws a batch in one call.
        let singles = |samples: &[Sample]| -> Vec<_> {
            samples.iter().flat_map(|s| &s.singles).map(|d| (d.push, d.groups)).collect()
        };
        let direct = singles(direct_cases);
        // Raise the clocks before the first timed pass: untimed passes until about a second of GPU work.
        r.time_title_draws(translator, &lab.single, &direct, WARM, 1)?;
        time(r, &lab.single, format, "direct singles control", &direct, [("translator", translator), ("translator", translator)])?;
        let by_size = |label: &str, draws: Vec<TimedDraw>, arms: [(&str, &Drawn); 2]| -> Result<()> {
            for (lo, hi, suffix) in [
                (0, 16, ""),
                (17, 128, " 17-128"),
                (129, 512, " 129-512"),
                (513, u32::MAX, " 513+"),
            ] {
                let batch: Vec<_> = draws.iter().copied()
                    .filter(|(_, groups)| (lo..=hi).contains(&groups[0]))
                    .collect();
                if !batch.is_empty() {
                    time(r, &lab.single, format, &format!("{label}{suffix}"), &batch, arms)?;
                }
            }
            Ok(())
        };
        if let Some(candidate) = pipe(2) {
            let arms = [("translator", translator), ("candidate", candidate)];
            time(r, &lab.single, format, "direct singles", &direct, arms)?;
            by_size("batch singles", singles(batch_cases), arms)?;
            if !no_points.is_empty() {
                time(r, &lab.single, format, "direct-no-points", &singles(no_points), arms)?;
            }
        }
        if let (Some(rows), Some(candidate)) = (pipe(1), pipe(3)) {
            let arms = [("translator-rows", rows), ("candidate-rows", candidate)];
            let packed = |samples: &[Sample]| -> Vec<_> {
                samples.iter().filter_map(|s| s.rows.as_ref()).map(|d| (d.push, d.groups)).collect()
            };
            by_size("batch packed rows", packed(batch_cases), arms)?;
            if !no_points_rows.is_empty() {
                time(r, &lab.single, format, "batch-no-points", &packed(no_points_rows), arms)?;
            }
        }
        Ok(())
    })();
    for pipe in pipes.into_iter().flatten() {
        r.destroy_drawn(pipe);
    }
    result
}
