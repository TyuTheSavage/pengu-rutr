use super::BASE;
use super::fixtures::{self, Case, PASS, SCENE};
use super::images::{self, Bind, Out, inputs, outputs};
use pengvin_gpu::vk::NativeImage;
use pengvin_gpu::vk::ffi::VkPipeline;
use pengvin_gpu::vk::harness::Runner;
use std::time::{Duration, Instant};

pub type Snapshot = Vec<(u32, Vec<u8>)>;

pub trait Arena {
    const INDEXED: bool;
    type Slots: Bind + Clone;
    fn runner(&self) -> &Runner;
    fn slots(&self) -> Self::Slots;
    fn submit(&self, pipe: VkPipeline, d: &[u32], slots: &Self::Slots, groups: [u32; 3]) -> bool;
    fn mip_view(&self, slots: &mut Self::Slots, incident: &NativeImage, base: u32) -> [u32; 8];
    fn sample(&self, pipe: VkPipeline, groups: [u32; 3], name: &str, warm: bool) -> Vec<f64>;
    fn patch(&self, _: &mut [u32]) {}
    fn ages(&self) -> bool {
        true
    }
    fn dump(&self) -> bool {
        false
    }
}

pub fn push() -> [u32; 64] {
    let mut push = [0; 64];
    push[4] = BASE as u32 + SCENE as u32;
    push[5] = BASE as u32 + PASS as u32;
    push
}

pub fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, extra) = bytes.as_chunks::<4>();
    assert!(extra.is_empty());
    words.iter().copied().map(u32::from_le_bytes).collect()
}

pub fn light(s: &Snapshot) -> &[u8] {
    &s.iter().find(|(off, _)| *off == 0x2c0).unwrap().1
}

pub fn changed(a: &Snapshot, b: &Snapshot) -> usize {
    light(a)
        .as_chunks::<4>()
        .0
        .iter()
        .zip(light(b).as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count()
}

pub fn same(label: &str, stock: &Snapshot, candidate: &Snapshot) {
    assert_eq!(stock.len(), candidate.len());
    for ((off, a), (other_off, b)) in stock.iter().zip(candidate) {
        assert_eq!(off, other_off);
        assert_eq!(a.len(), b.len());
        if let Some(i) = a.iter().zip(b).position(|(a, b)| a != b) {
            panic!(
                "{label}: output {off:x} byte {i}: stock {}, candidate {}",
                a[i], b[i]
            );
        }
    }
    println!("PASS {label}: all outputs and guards match");
}

pub fn run<A: Arena>(
    a: &A,
    pipe: VkPipeline,
    c: Case,
    d: &[u32],
    slots: &A::Slots,
    out: &[Out],
    groups: [u32; 3],
) -> Snapshot {
    assert!(
        a.submit(pipe, d, slots, groups),
        "{} modified a descriptor or constant buffer",
        c.name
    );
    out.iter()
        .map(|image| {
            let bytes = a.runner().read_image(&image.img).unwrap();
            check_writes(c, image, &bytes, a.ages());
            (image.off, bytes)
        })
        .collect()
}

pub fn mip_witness<A: Arena>(a: &A, pipe: VkPipeline, name: &str) -> Snapshot {
    let r = a.runner();
    let c = fixtures::mip_witness();
    let mut d = c.words();
    fixtures::unit_exposure(&mut d);
    let mut slots = a.slots();
    let _inputs = inputs(r, c, &mut d, 0, &mut slots);
    let incident = images::incident_mips(r);
    let out = outputs(r, c, &mut d, true, &mut slots);
    let loc = (PASS + 0x1e0) / 4;
    let mut runs: Vec<Snapshot> = Vec::new();
    let mut prior: Option<[u32; 8]> = None;
    for base in [1, 2] {
        let view = a.mip_view(&mut slots, &incident, base);
        d[loc..loc + 8].copy_from_slice(&view);
        if let Some(mut before) = prior.replace(view) {
            if A::INDEXED {
                assert_ne!(before[1], view[1]);
                before[1] = view[1];
            } else {
                before[3] ^= 3 << 12;
            }
            assert_eq!(before, view);
        }
        let snapshot = run(a, pipe, c, &d, &slots, &out, [1, 1, 1]);
        println!(
            "{name} base mip {base}, output 0x2c0 first pixel {:02x?}",
            &light(&snapshot)[..4]
        );
        runs.push(snapshot);
    }
    let n = changed(&runs[0], &runs[1]);
    assert_eq!(
        n, 32,
        "{name} must distinguish both base mips across the full group"
    );
    println!(
        "PASS {name} mip witness: {n} output pixels changed between base mip 1 and 2; all borders intact"
    );
    runs.concat()
}

pub fn compare<A: Arena>(
    a: &A,
    pipes: [VkPipeline; 2],
    c: Case,
    i: usize,
    mip: u32,
    timing: bool,
) -> Vec<Vec<u8>> {
    let r = a.runner();
    let mut d = c.words();
    let mut slots = a.slots();
    let _inputs = inputs(r, c, &mut d, mip, &mut slots);
    a.patch(&mut d);
    let extra = u32::from(!timing);
    let groups = [c.w.div_ceil(8) + extra, c.h.div_ceil(4) + extra, 1];
    let mut reference: Vec<Vec<u8>> = Vec::new();
    let mut kept = Vec::new();
    for (index, pipe) in pipes.into_iter().enumerate() {
        let mut arm = slots.clone();
        let out = outputs(r, c, &mut d, !timing, &mut arm);
        assert!(
            a.submit(pipe, &d, &arm, groups),
            "case {i} modified a descriptor or constant buffer"
        );
        let got: Vec<Vec<u8>> = out
            .iter()
            .map(|image| r.read_image(&image.img).unwrap())
            .collect();
        for (j, image) in out.iter().enumerate() {
            check_writes(c, image, &got[j], !timing && a.ages());
            if index == 0 {
                continue;
            }
            let expected = &reference[j];
            assert_eq!(expected.len(), got[j].len());
            let Some(k) = got[j].iter().zip(expected).position(|(x, y)| x != y) else {
                continue;
            };
            let pixel = k / image.bytes;
            let stride = image.img.desc.width as usize;
            let (x, y) = (pixel % stride, pixel / stride);
            if a.dump() {
                for (o, other) in out.iter().enumerate() {
                    let at = (y * other.img.desc.width as usize + x) * other.bytes;
                    if at + other.bytes <= got[o].len() {
                        println!(
                            "DUMP {:x} ({x},{y}) stock {:02x?} candidate {:02x?}",
                            other.off,
                            &reference[o][at..][..other.bytes],
                            &got[o][at..][..other.bytes]
                        );
                    }
                }
            }
            let at = pixel * image.bytes;
            let differing = got[j]
                .chunks(image.bytes)
                .zip(expected.chunks(image.bytes))
                .filter(|(x, y)| x != y)
                .count();
            panic!(
                "case {i} {} output {:x} ({x},{y}) expected {:02x?}, got {:02x?}; {differing} pixels differ",
                c.name,
                image.off,
                &expected[at..][..image.bytes],
                &got[j][at..][..image.bytes]
            );
        }
        if index == 0 {
            reference = got;
        }
        kept.push(out);
    }
    if timing {
        time(a, pipes, groups, c.name);
    }
    reference
}

pub fn check_writes(c: Case, out: &Out, bytes: &[u8], ages: bool) {
    let (w, h) = c.dimensions(out.off);
    let mut writes = 0usize;
    for (idx, pixel) in bytes.chunks_exact(out.bytes).enumerate() {
        let x = idx as u32 % out.img.desc.width;
        let y = idx as u32 / out.img.desc.width;
        if pixel.iter().any(|b| *b != out.fill) {
            assert!(
                x < w && y < h,
                "{} wrote past output {:x} ({x},{y})",
                c.name,
                out.off
            );
            writes += 1;
        }
        if out.off == 0x220 && x < w && y < h && ages {
            let interior = x + 1 < w && y + 1 < h;
            let age = match c.name {
                "reject-depth" | "reject-empty" | "reject-normal" | "reject-material"
                | "reject-confidence" | "cut" | "outside" | "faded" | "low-depth"
                | "low-material" | "low-cut" => 1,
                "steady" | "weak-normal" | "no-confidence" | "aux-only" | "caustics-only"
                | "diffuse-only" | "limited" | "packed-off" | "all-black" | "history-black" => {
                    if interior {
                        6
                    } else {
                        1
                    }
                }
                // This independent age witness uses small fixtures: a quarter
                // pixel exceeds the normalized motion threshold there. At
                // full resolution it need not, so use stock byte parity.
                "mixed-slow" | "mixed-fast" if c.w <= 64 => {
                    if interior && (x % 2 == 1) == (c.name == "mixed-slow") {
                        6
                    } else {
                        1
                    }
                }
                _ => continue,
            };
            assert_eq!(pixel[0] & 15, age, "{} age at ({x},{y})", c.name);
        }
    }
    if !c.filled() {
        let clear = match out.off {
            0x200 | 0x240 => true,
            0x280 | 0x2c0 if c.alias => true,
            0x280 | 0x2e0 => c.packed,
            0x2a0 | 0x2c0 => !c.packed,
            _ => false,
        };
        assert_eq!(
            writes,
            if clear { (w * h) as usize } else { 0 },
            "{} clear mask {:x}",
            c.name,
            out.off
        );
    }
    if out.off == 0x200 {
        assert!(writes > 0, "{} never wrote depth", c.name);
    }
}

pub fn dispatch_counts(name: &str) -> (u32, u32) {
    if name == "clear" { (32, 256) } else { (4, 32) }
}

// Reuse the same image set. Neither program samples the outputs and
// every timed dispatch is separated by a compute barrier.
fn time<A: Arena>(a: &A, pipes: [VkPipeline; 2], groups: [u32; 3], name: &str) {
    // Allocating the next full-size input set can idle the card long enough
    // to drop clocks. A fixed dispatch count under-warms the clear path.
    let precision = if A::INDEXED { 3 } else { 6 };
    if !A::INDEXED {
        let (warmup, samples) = dispatch_counts(name);
        println!("timing {name}: warmup {warmup}, samples {samples} per submission");
    }
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(3) {
        for p in pipes {
            a.sample(p, groups, name, true);
        }
    }
    // A0 and A1 are independent submissions of the same stock pipeline.
    // Bracket B with both controls, reversing order every round.
    for round in 0..48 {
        let order = if round % 2 == 0 {
            [0, 1, 2, 2, 1, 0]
        } else {
            [2, 1, 0, 0, 1, 2]
        };
        let mut us: [Vec<f64>; 3] = Default::default();
        for arm in order {
            let got = a.sample(pipes[usize::from(arm == 2)], groups, name, false);
            us[arm].resize(got.len(), 0.);
            for (sum, v) in us[arm].iter_mut().zip(got) {
                *sum += v / 2.;
            }
        }
        let mut line = format!("TRIPLE {name} {round}");
        for (stat, prefix) in ["", "p95_"].into_iter().enumerate().take(us[0].len()) {
            for (arm, label) in ["A0", "A1", "B"].into_iter().enumerate() {
                line += &format!(" {prefix}{label} {:.precision$}", us[arm][stat]);
            }
        }
        println!("{line}");
    }
}
