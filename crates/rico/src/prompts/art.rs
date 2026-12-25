
use crate::gfx::{Contour, Edge, Point};

pub(super) const BLACK: [u8; 4] = [0, 0, 0, 0xFF];
pub(super) const WHITE: [u8; 4] = [0xFF; 4];
pub(super) const GREY: [u8; 4] = [104, 104, 104, 0xFF];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Face {
    Bold,
    Condensed,
}

pub(crate) enum Layer {
    Fill([u8; 4], &'static [(i16, i16)]),
    Text {
        colour: [u8; 4],
        text: &'static str,
        face: Face,
        cap: i16,
        centre: (i16, i16),
        width_permille: i16,
    },
}

pub(crate) struct Art {
    pub(super) name: &'static str,
    pub(super) layers: &'static [Layer],
}

#[derive(Clone, Debug)]
pub(crate) struct Outline {
    pub(crate) contours: Vec<Contour<[f64; 2]>>,
    pub(crate) advance: f64,
}

pub(crate) trait TextFonts {
    fn outline(&self, face: Face, character: char) -> Option<Outline>;
}

const WIDEST_TEXT_TWIPS: f64 = 980.0;

pub(crate) fn find(name: &str) -> Option<&'static Art> {
    super::art_data::ARTS.iter().find(|art| art.name == name)
}

// Two rows in the original icon cell. Draw the arrows as shapes so
// they do not depend on the title font containing arrow glyphs.
const fn vertical_keys(up: &'static str, down: &'static str) -> [Layer; 7] {
    [
        Layer::Fill(BLACK, &[(0, 100), (100, 0), (1180, 0), (1280, 100),
            (1280, 1180), (1180, 1280), (100, 1280), (0, 1180)]),
        Layer::Fill(WHITE, &[(48, 120), (120, 48), (1160, 48), (1232, 120),
            (1232, 612), (48, 612)]),
        Layer::Fill(WHITE, &[(48, 668), (1232, 668), (1232, 1160), (1160, 1232),
            (120, 1232), (48, 1160)]),
        Layer::Fill(BLACK, &[(90, 342), (242, 142), (394, 342), (300, 342),
            (300, 510), (184, 510), (184, 342)]),
        Layer::Fill(BLACK, &[(90, 938), (242, 1138), (394, 938), (300, 938),
            (300, 770), (184, 770), (184, 938)]),
        Layer::Text {
            colour: BLACK, text: up, face: Face::Condensed,
            cap: 340, centre: (803, 330), width_permille: 850,
        },
        Layer::Text {
            colour: BLACK, text: down, face: Face::Condensed,
            cap: 340, centre: (803, 950), width_permille: 850,
        },
    ]
}

static LIFT: Art = Art { name: "Lift", layers: &vertical_keys("Ctrl", "Shift") };
static SCROLL: Art = Art { name: "Scroll", layers: &vertical_keys("Num8", "Num5") };

pub(crate) fn for_token(token: &str) -> Option<(&'static Art, Option<&str>)> {
    let named = |name: &str| find(name).map(|art| (art, None));
    match token {
        "<LIFT>" => Some((&LIFT, None)),
        "<SCROLL>" => Some((&SCROLL, None)),
        "<SPACE>" => named("Space"),
        "<ENTER>" => named("Enter"),
        "<BKSP>" => named("Backspace"),
        "Esc" => named("Esc"),
        "Tab" => named("Tab"),
        "Shift" => named("L Shift"),
        "Ctrl" => find("Word").map(|art| (art, Some("L Ctrl"))),
        "Alt" => find("Word").map(|art| (art, Some("L Alt"))),
        "Caps" => find("Word").map(|art| (art, Some("Caps"))),
        "<LMB>" => named("Left click"),
        "<RMB>" => named("Right click"),
        "<MMB>" => named("Middle click"),
        "<MOUSE>" => named("Mouse"),
        "WASD" => match super::meaning(17)? {
            super::Meaning::Art(name) => named(name),
            super::Meaning::Key(token) => for_token(token),
        },
        "<UP>" => named("Up"),
        "<DOWN>" => named("Down"),
        "<LEFT>" => named("Left"),
        "<RIGHT>" => named("Right"),
        "<WHEELUP>" => named("Wheel up"),
        "<WHEELDOWN>" => named("Wheel down"),
        "<WHEELUD>" => named("Wheel up/down"),
        other if other.starts_with('<') || other.is_empty() => None,
        short if short.chars().count() <= 2 => find("Letter").map(|art| (art, Some(short))),
        word => find("Word").map(|art| (art, Some(word))),
    }
}

pub(crate) fn render(
    art: &Art,
    label: Option<&str>,
    fonts: &dyn TextFonts,
) -> Option<Vec<([u8; 4], Vec<Contour>)>> {
    let mut out = Vec::new();
    for layer in art.layers {
        match *layer {
            Layer::Fill(colour, points) => {
                let pts: Vec<Point> = points
                    .iter()
                    .map(|&(x, y)| Point {
                        x: i32::from(x),
                        y: i32::from(y),
                    })
                    .collect();
                out.push((colour, vec![polygon(&pts)?]));
            }
            Layer::Text {
                colour,
                text,
                face,
                cap,
                centre,
                width_permille,
            } => {
                let text = if text == "*" { label? } else { text };
                let contours = set_text(
                    text,
                    face,
                    f64::from(cap),
                    centre,
                    f64::from(width_permille) / 1000.0,
                    fonts,
                )?;
                out.push((colour, orient(contours)));
            }
        }
    }
    Some(out)
}

pub(super) fn polygon(points: &[Point]) -> Option<Contour> {
    let (&start, rest) = points.split_first()?;
    let mut edges: Vec<Edge> = rest.iter().map(|&p| Edge::Line(p)).collect();
    edges.push(Edge::Line(start));
    let contour = Contour { start, edges };
    Some(orient(vec![contour]).remove(0))
}

pub(super) fn set_text(
    text: &str,
    face: Face,
    cap: f64,
    centre: (i16, i16),
    width: f64,
    fonts: &dyn TextFonts,
) -> Option<Vec<Contour>> {
    let mut placed: Vec<Contour<[f64; 2]>> = Vec::new();
    let mut pen = 0.0;
    for character in text.chars() {
        if character == ' ' {
            pen += fonts.outline(face, ' ').map_or(0.25, |o| o.advance);
            continue;
        }
        let glyph = fonts.outline(face, character)?;
        placed.extend(glyph.contours.iter().map(|c| c.map(|[x, y]| [x + pen, y])));
        pen += glyph.advance;
    }
    let xs = placed
        .iter()
        .flat_map(|c| c.points().map(|[x, _]| x).collect::<Vec<_>>());
    let (lo, hi) = xs.fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
    if lo.is_nan() || hi.is_nan() || hi <= lo {
        return None;
    }
    let squeeze = (WIDEST_TEXT_TWIPS / ((hi - lo) * cap * width)).min(1.0);
    let (cx, cy) = (f64::from(centre.0), f64::from(centre.1));
    let to_twips = |[x, y]: [f64; 2]| Point {
        x: (cx + (x - (lo + hi) / 2.0) * cap * width * squeeze).round() as i32,
        y: (cy + (y + 0.5) * cap * squeeze).round() as i32,
    };
    Some(placed.iter().map(|c| c.map(to_twips)).collect())
}

fn ring(contour: &Contour) -> Vec<(f64, f64)> {
    std::iter::once(contour.start)
        .chain(contour.edges.iter().flat_map(|e| e.points()))
        .map(|p| (f64::from(p.x), f64::from(p.y)))
        .collect()
}

fn area(points: &[(f64, f64)]) -> f64 {
    points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .map(|(a, b)| a.0 * b.1 - b.0 * a.1)
        .sum()
}

fn contains(points: &[(f64, f64)], (x, y): (f64, f64)) -> bool {
    let mut inside = false;
    let n = points.len();
    for i in 0..n {
        let (a, b) = (points[i], points[(i + 1) % n]);
        if (a.1 > y) != (b.1 > y) && x < a.0 + (y - a.1) * (b.0 - a.0) / (b.1 - a.1) {
            inside = !inside;
        }
    }
    inside
}

fn reversed(contour: &Contour) -> Contour {
    let mut ends = vec![contour.start];
    ends.extend(contour.edges.iter().map(|e| e.points()[1]));
    // ends[i] -> ends[i+1] is edge i; reversed, edge i runs ends[i+1] -> ends[i].
    let n = contour.edges.len();
    let edges = (0..n)
        .rev()
        .map(|i| match contour.edges[i] {
            Edge::Line(_) => Edge::Line(ends[i]),
            Edge::Curve { control, .. } => Edge::Curve {
                control,
                to: ends[i],
            },
        })
        .collect();
    Contour {
        start: ends[n],
        edges,
    }
}

/// Every contour clockwise on screen (positive area, y down) when it lies inside an even number
/// of the others, counter-clockwise otherwise: outer shapes and holes the way the icon movie's
/// fills take them (see `drawn` in prompts.rs), whichever fill rule the runtime applies.
pub(crate) fn orient(contours: Vec<Contour>) -> Vec<Contour> {
    let rings: Vec<Vec<(f64, f64)>> = contours.iter().map(ring).collect();
    contours
        .iter()
        .enumerate()
        .map(|(i, contour)| {
            let probe = rings[i][0];
            let depth = rings
                .iter()
                .enumerate()
                .filter(|&(j, other)| j != i && contains(other, probe))
                .count();
            let clockwise = area(&rings[i]) > 0.0;
            if clockwise == (depth % 2 == 0) {
                contour.clone()
            } else {
                reversed(contour)
            }
        })
        .collect()
}
