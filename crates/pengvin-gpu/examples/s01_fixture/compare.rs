use super::{
    Result,
    scene::{self, CASES, SIDE},
    translate,
};

const PIXELS: usize = SIDE * SIDE;
pub type Frame = Vec<Vec<u8>>;

fn pixels(target: &[u8]) -> impl Iterator<Item = u32> + '_ {
    assert_eq!(target.len(), PIXELS * 4);
    target
        .chunks_exact(4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
}

fn tile(i: usize) -> usize {
    i / SIDE / 16 * 4 + i % SIDE / 16
}

pub fn coverage(depth: &[u8], hidden: u32) -> Result<()> {
    for (i, d) in pixels(depth).enumerate() {
        let lane = (i & 1) | (((i / SIDE) & 1) << 1);
        let z = if hidden & (1 << lane) != 0 {
            0f32.to_bits()
        } else {
            scene::expected(tile(i), i % 16, i / SIDE % 16)
        };
        if d != z {
            return Err(format!(
                "D32 analytic mismatch xy=({}, {}) group={} expected={z:08x} got={d:08x}",
                i % SIDE,
                i / SIDE,
                tile(i)
            )
            .into());
        }
    }
    Ok(())
}

fn delta(a: &[u8], b: &[u8], width: usize) -> (usize, usize) {
    assert_eq!(a.len(), PIXELS * width);
    assert_eq!(b.len(), a.len());
    let mut changed = a
        .chunks_exact(width)
        .zip(b.chunks_exact(width))
        .enumerate()
        .filter(|(_, (p, q))| p != q);
    match changed.next() {
        Some((first, _)) => (1 + changed.count(), first),
        None => (0, 0),
    }
}

pub fn controls() {
    let mut oracle: Vec<u8> = (0..PIXELS)
        .flat_map(|i| scene::expected(tile(i), i % 16, i / SIDE % 16).to_le_bytes())
        .collect();
    coverage(&oracle, 0).unwrap();
    for (mask, live) in super::MASKS.into_iter().zip([720, 816, 816, 816, 576]) {
        assert!(coverage(&oracle, mask).is_err());
        let mut masked = oracle.clone();
        for (i, z) in masked.chunks_exact_mut(4).enumerate() {
            let lane = i % 2 + 2 * (i / SIDE % 2);
            if (mask >> lane) & 1 == 1 {
                z.copy_from_slice(&0f32.to_le_bytes());
            }
        }
        assert_eq!(
            pixels(&masked).filter(|&z| z != 0f32.to_bits()).count(),
            live
        );
        coverage(&masked, mask).unwrap();
        assert!(coverage(&masked, 0).is_err());
    }
    oracle[4 * (SIDE * 5 + 6) + 1] ^= 1;
    assert!(coverage(&oracle, 0).is_err());
    for width in [4, 8] {
        let clear = vec![0; PIXELS * width];
        let mut corrupt = clear.clone();
        for i in [0, 3, PIXELS - 1] {
            corrupt[width * (i + 1) - 1] = 1;
            assert_eq!(delta(&clear, &corrupt, width), (1, i));
            corrupt[width * (i + 1) - 1] = 0;
        }
    }
}

pub struct Report {
    width: usize,
    first: Option<Frame>,
    live: [usize; 6],
    pub differences: [usize; 7],
    pub unstable: [usize; 7],
    livery_response: [[usize; 6]; 2],
    pub texture_response: [usize; 6],
    pub varied: [bool; 6],
    pub pixels: usize,
}

impl Report {
    pub fn new(wide: bool) -> Self {
        Self {
            width: if wide { 8 } else { 4 },
            first: None,
            live: [0; 6],
            differences: [0; 7],
            unstable: [0; 7],
            livery_response: [[0; 6]; 2],
            texture_response: [0; 6],
            varied: [false; 6],
            pixels: 0,
        }
    }
    pub fn oracle(&mut self, case: usize, hidden: u32, frame: &Frame) -> Result<()> {
        assert_eq!(frame.len(), 7);
        coverage(&frame[6], hidden).map_err(|e| format!("reference {}: {e}", CASES[case].0))?;
        for (k, plane) in frame[..6].iter().enumerate() {
            assert_eq!(plane.len(), PIXELS * self.width);
            let mut last = None;
            for (rgba, z) in plane.chunks_exact(self.width).zip(pixels(&frame[6])) {
                let set = rgba.iter().any(|v| *v != 0);
                if z == 0f32.to_bits() {
                    assert!(!set, "nonzero clear at target {k}");
                    continue;
                }
                self.live[k] += usize::from(set);
                self.varied[k] |= last.is_some_and(|p| p != rgba);
                last = Some(rgba);
            }
        }
        if case == 0 {
            self.first = Some(frame.clone());
        }
        if case == 1 {
            let first = self.first.take().unwrap();
            for i in 0..6 {
                self.texture_response[i] = delta(&first[i], &frame[i], self.width).0;
            }
        }
        if case == 12 || case == 14 {
            self.first = Some(frame.clone())
        }
        if hidden == 0 && (case == 13 || case == 15) {
            let first = self.first.take().unwrap();
            let pair = (case - 13) / 2;
            self.livery_response[pair] =
                std::array::from_fn(|i| delta(&first[i], &frame[i], self.width).0);
            println!(
                "pair={}/{} reference_delta={:?}",
                CASES[case - 1].0,
                CASES[case].0,
                self.livery_response[pair]
            );
        }
        self.pixels += PIXELS;
        let bytes: Vec<_> = frame.iter().flatten().copied().collect();
        println!(
            "case={case} {} hidden={hidden:#x} coverage={} sha256={}",
            CASES[case].0,
            pixels(&frame[6]).filter(|&d| d != 0f32.to_bits()).count(),
            translate::hash(&bytes)
        );
        Ok(())
    }
    pub fn compare(&mut self, case: usize, label: &str, a: &Frame, b: &Frame, repeat: bool) {
        assert_eq!(a.len(), 7);
        assert_eq!(b.len(), 7);
        for i in 0..7 {
            let width = if i == 6 { 4 } else { self.width };
            let (n, at) = delta(&a[i], &b[i], width);
            if n == 0 {
                continue;
            }
            let target = if i == 6 {
                "D32".to_owned()
            } else {
                format!("MRT{i}")
            };
            let r = at * width..(at + 1) * width;
            println!(
                "mismatch case={} pair={label} repeat={repeat} target={target} count={n} first=({}, {}) group={} ref={:02x?} got={:02x?}",
                CASES[case].0,
                at % SIDE,
                at / SIDE,
                tile(at),
                &a[i][r.clone()],
                &b[i][r]
            );
            if repeat {
                self.unstable[i] += n;
            } else {
                self.differences[i] += n;
            }
        }
    }
    pub fn finish(&self, livery: bool) -> bool {
        let total: [usize; 6] =
            std::array::from_fn(|i| self.livery_response[0][i] + self.livery_response[1][i]);
        println!("livery={livery} reference_livery_delta={total:?}");
        println!(
            "pixels={} active={:?} varied={:?} texture_response={:?} mismatches={:?} nondeterministic={:?}",
            self.pixels,
            self.live,
            self.varied,
            self.texture_response,
            self.differences,
            self.unstable
        );
        self.livery_response
            .iter()
            .all(|pair| pair.iter().any(|n| *n != 0) == livery)
            && self.live.iter().all(|n| *n > 0)
            && self.varied[5]
            && self.varied.iter().filter(|x| **x).count() >= 2
            && self.texture_response.iter().any(|n| *n > 0)
            && self.differences == [0; 7]
            && self.unstable == [0; 7]
    }
}
