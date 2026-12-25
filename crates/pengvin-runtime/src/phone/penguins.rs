//! The folder's icon: one of PengVIn's penguins on a disc of a color.

use std::sync::OnceLock;

use resvg::{tiny_skia, usvg};

use super::Icon;

const SIDE: u32 = 128;

/// The colors, by the names they are kept under.
pub(super) const COLORS: [(&str, [u8; 3]); 12] = [
    ("red", [209, 20, 48]),
    ("orange", [240, 121, 43]),
    ("yellow", [242, 185, 47]),
    ("green", [63, 174, 90]),
    ("teal", [31, 167, 160]),
    ("sky", [58, 160, 232]),
    ("blue", [54, 87, 214]),
    ("purple", [138, 69, 216]),
    ("pink", [234, 90, 166]),
    ("white", [231, 233, 238]),
    ("gray", [91, 100, 115]),
    ("black", [43, 47, 60]),
];

macro_rules! penguins {
    ($($name:literal)*) => {
        [$((
            $name,
            include_bytes!(concat!("../../assets/penguins/", $name, ".svg")).as_slice(),
        )),*]
    };
}

/// The penguins, by the names they are kept under.
pub(super) const PENGUINS: [(&str, &[u8]); 12] = penguins!(
    "classic" "santa" "emperor" "rockhopper"
    "blue" "shades" "dj" "wizard"
    "crown" "cowboy" "beanie" "chick"
);

/// Which penguin on which color; the first of each is the usual one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Look {
    pub color: usize,
    pub penguin: usize,
}

impl Look {
    /// The look of the names, the usual color or penguin for one that is not known.
    pub(super) fn named(color: &str, penguin: &str) -> Self {
        let color = COLORS.iter().position(|(name, _)| *name == color);
        let penguin = PENGUINS.iter().position(|(name, _)| *name == penguin);
        Self {
            color: color.unwrap_or(0),
            penguin: penguin.unwrap_or(0),
        }
    }

    /// The look a new folder of `number` has.
    pub(super) fn numbered(number: u32) -> Self {
        // Steps that share no factor with the counts: neighbors look nothing alike.
        Self {
            color: number as usize * 5 % COLORS.len(),
            penguin: number as usize % PENGUINS.len(),
        }
    }

    pub(super) fn names(self) -> (&'static str, &'static str) {
        (COLORS[self.color].0, PENGUINS[self.penguin].0)
    }

    /// Its number among all looks.
    pub(super) fn number(self) -> u32 {
        (self.color * PENGUINS.len() + self.penguin) as u32
    }

    pub(super) fn icon(self) -> Icon {
        let ground = COLORS[self.color].1;
        let bird = bird(self.penguin);
        let middle = SIDE as f32 / 2.0;
        let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
        for (i, &[r, g, b, a]) in bird.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
            let far = (x as f32 + 0.5 - middle).hypot(y as f32 + 0.5 - middle);
            for (under, over) in ground.into_iter().zip([r, g, b]) {
                // The penguin's colors hold its alpha already.
                let under = u32::from(under) * u32::from(255 - a) / 255;
                rgba.push((under + u32::from(over)).min(255) as u8);
            }
            rgba.push(((middle - far + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        Icon {
            width: SIDE,
            height: SIDE,
            rgba,
        }
    }
}

/// Penguin `at` on nothing, its colors times its alpha; drawn at the first call.
fn bird(at: usize) -> &'static [u8] {
    static DRAWN: [OnceLock<Vec<u8>>; PENGUINS.len()] = [const { OnceLock::new() }; PENGUINS.len()];
    DRAWN[at].get_or_init(|| {
        let (name, svg) = PENGUINS[at];
        render(svg).unwrap_or_else(|| {
            tracing::warn!(name, "phone: a penguin cannot be drawn");
            vec![0; (SIDE * SIDE * 4) as usize]
        })
    })
}

fn render(svg: &[u8]) -> Option<Vec<u8>> {
    let tree = usvg::Tree::from_data(svg, &usvg::Options::default()).ok()?;
    let scale = SIDE as f32 / tree.size().width();
    let mut pixels = tiny_skia::Pixmap::new(SIDE, SIDE)?;
    let scale = tiny_skia::Transform::from_scale(scale, scale);
    resvg::render(&tree, scale, &mut pixels.as_mut());
    Some(pixels.take())
}
