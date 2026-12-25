//! A [`DrawList`] encoded for the card's painter (`pengvin-vk`'s `mod_layer.comp`).
//!
//! The card paints the same pixels [`DrawList::rasterize`] does, bit for bit. Everything that would need a
//! division, an `f64` glyph scale or any other step a shader can't promise to round alike (a triangle's winding and
//! `1 / area`, a gradient's `1 / (w - 1)`, a circle's edges, a scaled glyph's coverage) is worked out here by the
//! code the CPU painting uses and handed over; the shader only repeats the per-pixel steps, which are exact:
//! integer blending, and `f32` adds, multiplies and compares it rounds to nearest even (it declares
//! `RoundingModeRTE` and `SignedZeroInfNanPreserve`).
//!
//! The panel is cut into [`TILE`]-pixel squares. Each square lists, in draw order, the items whose pixels reach
//! it; one workgroup paints one square, one thread per pixel, walking that list.
//!
//! Item words, all little-endian `u32` (`f32` as bits), offsets in words:
//!
//! | word | meaning |
//! |---|---|
//! | 0 | kind, plus flags `<< 8` |
//! | 1..=4 | `x0, y0, x1, y1`: the panel pixels it visits, `x0 <= x < x1` (`i32`) |
//! | 5 | colour, `r | g << 8 | b << 16 | a << 24` |
//! | 6.. | the kind's own words, below |
//!
//! | kind | words from 6 |
//! |---|---|
//! | [`FILL`] | none: every pixel blended at full coverage |
//! | [`BOX`] | `ax, ay, aw, ah, radius, thickness` (`i32`) |
//! | [`GLYPH`] | `left, top, stride, base` (`i32`; `base` a byte offset in the texels) |
//! | [`ICON`] | `ax, ay, aw, ah, iw, ih, base` (`base` a word offset in the texels) |
//! | [`ICON_ADD`] | as [`ICON`], then the tint `r, g, b, a` (`f32`) |
//! | [`CIRCLE`] | `cx, cy, outer_edge, inner_edge` (`f32`); flag [`RING`] when `inner_edge` applies |
//! | [`TRIANGLE`] | `p0, p1, p2` (six `f32`); flags: [`TOP_LEFT`] bits per edge |
//! | [`MESH`] | three vertex word offsets, `inv_area` (`f32`), `iw, ih, base` (`iw == 0`: untextured); flags as [`TRIANGLE`] |
//! | [`GRADIENT`] | `ax, ay` (`i32`), `inv_w, inv_h`, then `tl, tr, br, bl` (four `f32` each) |
//!
//! A mesh vertex is eight words: `x, y` (panel pixels), `u, v`, then its clamped `r, g, b, a`, all `f32`.
use std::collections::HashMap;
use std::sync::Arc;

use super::font;
use super::overlay::{
    CircleSetup, DrawList, GlyphPlace, GradientSetup, Ink, MeshTriangle, TextSpec, Texture, TriangleSetup,
    glyph_places,
};
use super::paint::Colour;

/// Side of a tile, in pixels; the shader's workgroup is this square.
pub const TILE: u32 = 16;

pub const FILL: u32 = 1;
pub const BOX: u32 = 2;
pub const GLYPH: u32 = 3;
pub const ICON: u32 = 4;
pub const ICON_ADD: u32 = 5;
pub const CIRCLE: u32 = 6;
pub const TRIANGLE: u32 = 7;
pub const MESH: u32 = 8;
pub const GRADIENT: u32 = 9;

/// [`CIRCLE`] flag: a ring, `inner_edge` applies.
pub const RING: u32 = 1;
/// [`TRIANGLE`] and [`MESH`] flags: bit `i` set when edge `i` is a top or left edge.
pub const TOP_LEFT: u32 = 1;

/// A scaled glyph's coverage: it depends on these alone.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GlyphKey {
    /// Index in [`font::atlases`].
    pub atlas: usize,
    /// The glyph's texel rectangle in the atlas.
    pub rect: [u16; 4],
    /// `f64::to_bits` of the scale.
    pub factor: u64,
}

/// Where the card keeps the pixels items read. One buffer of `u32` words.
pub trait Texels {
    /// Word offset of `texture`'s pixels, one RGBA8 word per pixel (`r` lowest), rows packed.
    fn image(&mut self, texture: &Arc<Texture>) -> u32;
    /// Byte offset of `font::atlases()[atlas]`'s coverage, rows `width` bytes apart.
    fn atlas(&mut self, atlas: usize) -> u32;
    /// Byte offset of a scaled glyph's coverage, rows packed; `draw` gives it the first time.
    fn glyph(&mut self, key: GlyphKey, draw: &mut dyn FnMut() -> Vec<u8>) -> u32;
}

/// A frame for the card.
pub struct Encoded {
    /// The panel's top-left on the output, and its size: as [`DrawList::area`].
    pub origin: (u32, u32),
    pub size: (u32, u32),
    /// Tiles per row: `size.0` over [`TILE`], rounded up.
    pub tiles_x: u32,
    /// Items and mesh vertices.
    pub scene: Vec<u32>,
    /// One start per tile plus a last end, offsets into the entries after them; then the entries, item word
    /// offsets into `scene`, in draw order per tile.
    pub tiles: Vec<u32>,
}

fn packed(c: Colour) -> u32 {
    u32::from(c.0) | u32::from(c.1) << 8 | u32::from(c.2) << 16 | u32::from(c.3) << 24
}

struct Writer<'a> {
    scene: Vec<u32>,
    /// `(item offset, region)`.
    items: Vec<(u32, [i32; 4])>,
    texels: &'a mut dyn Texels,
}

impl Writer<'_> {
    fn item(&mut self, kind: u32, flags: u32, region: [i32; 4], colour: Colour, words: &[u32]) {
        if region[0] >= region[2] || region[1] >= region[3] {
            return;
        }
        let at = self.scene.len() as u32;
        self.scene.push(kind | flags << 8);
        self.scene.extend(region.map(|v| v as u32));
        self.scene.push(packed(colour));
        self.scene.extend_from_slice(words);
        self.items.push((at, region));
    }
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

fn i(v: i32) -> u32 {
    v as u32
}

fn top_left_flags(tri: &TriangleSetup) -> u32 {
    tri.top_left
        .iter()
        .enumerate()
        .map(|(edge, &set)| u32::from(set) * (TOP_LEFT << edge))
        .sum()
}

fn atlas_index(atlas: &'static font::Atlas) -> usize {
    font::atlases()
        .iter()
        .position(|a| std::ptr::eq(a, atlas))
        .expect("text atlas is one of font::atlases()")
}

impl DrawList {
    /// The list for the card's painter; `None` when nothing is drawn. `texels` places every image, atlas and
    /// scaled glyph the items read.
    pub fn encode(&self, texels: &mut dyn Texels) -> Option<Encoded> {
        let (origin, size) = self.area()?;
        let (l, t) = (origin.0 as i32, origin.1 as i32);
        let panel = (size.0 as i32, size.1 as i32);
        let mut out = Writer {
            scene: Vec::new(),
            items: Vec::new(),
            texels,
        };
        // A canvas drawn by several meshes is listed once per mesh; its vertices are written per mesh.
        for item in &self.items {
            let Some(clip) = item.local_clip((l, t), panel) else {
                continue;
            };
            let [cl, ct, cr, cb] = clip;
            let [x, y, w, h] = item.area;
            let (x, y) = (x - l, y - t);
            let c = item.tint;
            // The pixels of `[x, y, w, h]` within the clip, as the CPU loops visit them.
            let area_region = [x + (cl - x).max(0), y + (ct - y).max(0), x + (cr - x).min(w), y + (cb - y).min(h)];
            match &item.ink {
                Ink::Box(0, 0) => {
                    let region = [x.max(cl), y.max(ct), (x + w).min(cr), (y + h).min(cb)];
                    out.item(FILL, 0, region, c, &[]);
                }
                &Ink::Box(radius, thick) => {
                    out.item(BOX, 0, area_region, c, &[i(x), i(y), i(w), i(h), i(radius), i(thick)]);
                }
                &Ink::Line(dx, dy, thick) => {
                    let start = (x + (-dx).max(0), y + (-dy).max(0));
                    line_steps(start, (start.0 + dx, start.1 + dy), thick, clip, |region| {
                        out.item(FILL, 0, region, c, &[]);
                    });
                }
                Ink::Text(value, spec) => text(&mut out, (x, y), value, spec, c, clip),
                Ink::Icon(image) => {
                    let base = out.texels.image(image);
                    let words = [i(x), i(y), i(w), i(h), image.width(), image.height(), base];
                    out.item(ICON, 0, area_region, c, &words);
                }
                Ink::IconAdd(image, tint) => {
                    let base = out.texels.image(image);
                    let words = [
                        i(x),
                        i(y),
                        i(w),
                        i(h),
                        image.width(),
                        image.height(),
                        base,
                        f(tint[0]),
                        f(tint[1]),
                        f(tint[2]),
                        f(tint[3]),
                    ];
                    out.item(ICON_ADD, 0, area_region, c, &words);
                }
                &Ink::Circle {
                    cx,
                    cy,
                    radius,
                    thickness,
                } => {
                    let Some(circle) = CircleSetup::new(cx - l as f32, cy - t as f32, radius, thickness, clip) else {
                        continue;
                    };
                    let (flags, inner) = match circle.inner_edge {
                        Some(inner) => (RING, inner),
                        None => (0, 0.0),
                    };
                    let [x0, y0, x1, y1] = circle.region;
                    let words = [f(circle.cx), f(circle.cy), f(circle.outer_edge), f(inner)];
                    out.item(CIRCLE, flags, [x0, y0, x1, y1], c, &words);
                }
                &Ink::Triangle { p0, p1, p2 } => {
                    let local = |p: (f32, f32)| (p.0 - l as f32, p.1 - t as f32);
                    let Some(tri) = TriangleSetup::new(local(p0), local(p1), local(p2), clip) else {
                        continue;
                    };
                    let [a, b, d] = tri.p;
                    let words = [f(a.0), f(a.1), f(b.0), f(b.1), f(d.0), f(d.1)];
                    out.item(TRIANGLE, top_left_flags(&tri), tri.region, c, &words);
                }
                &Ink::RectGradient { tl, tr, br, bl } => {
                    let gradient = GradientSetup::new([x, y, w, h], clip);
                    let mut words = vec![i(x), i(y), f(gradient.inv_w), f(gradient.inv_h)];
                    for corner in [tl, tr, br, bl] {
                        words.extend(corner.map(f));
                    }
                    out.item(GRADIENT, 0, gradient.region, c, &words);
                }
                Ink::Mesh {
                    texture,
                    vertices,
                    indices,
                } => mesh(&mut out, (l as f32, t as f32), texture.as_ref(), vertices, indices, c, clip),
            }
        }
        let Writer { scene, items, .. } = out;
        let tiles_x = size.0.div_ceil(TILE);
        let tiles_y = size.1.div_ceil(TILE);
        Some(Encoded {
            origin,
            size,
            tiles_x,
            tiles: bin(&items, tiles_x, tiles_y),
            scene,
        })
    }
}

/// The FILL rectangles `paint_line` blends, in its order: one column of `thickness` pixels per Bresenham step.
fn line_steps(
    from: (i32, i32),
    to: (i32, i32),
    thickness: i32,
    clip: [i32; 4],
    mut step: impl FnMut([i32; 4]),
) {
    let [cl, ct, cr, cb] = clip;
    let (mut lx, mut ly) = from;
    let (dx, dy) = ((to.0 - lx).abs(), -(to.1 - ly).abs());
    let (sx, sy) = ((to.0 - lx).signum(), (to.1 - ly).signum());
    let mut error = dx + dy;
    loop {
        if lx >= cl && lx < cr {
            let y0 = ly.max(ct);
            let y1 = (ly + thickness).min(cb);
            if y0 < y1 {
                step([lx, y0, lx + 1, y1]);
            }
        }
        if (lx, ly) == to {
            break;
        }
        let twice = 2 * error;
        if twice >= dy {
            error += dy;
            lx += sx;
        }
        if twice <= dx {
            error += dx;
            ly += sy;
        }
    }
}

fn text(out: &mut Writer<'_>, at: (i32, i32), s: &str, spec: &TextSpec, c: Colour, clip: [i32; 4]) {
    let [cl, ct, cr, cb] = clip;
    let atlas = atlas_index(spec.atlas);
    for place in glyph_places(at, s, spec) {
        let [left, top, w, h] = place.rect;
        let region = [left.max(cl), top.max(ct), (left + w).min(cr), (top + h).min(cb)];
        if region[0] >= region[2] || region[1] >= region[3] {
            continue;
        }
        let g = place.glyph;
        let (stride, base) = if spec.factor == 1.0 {
            let width = spec.atlas.width;
            let base = out.texels.atlas(atlas) + u32::from(g.y) * width + u32::from(g.x);
            (width, base)
        } else {
            let key = GlyphKey {
                atlas,
                rect: [g.x, g.y, u16::from(g.w), u16::from(g.h)],
                factor: spec.factor.to_bits(),
            };
            let base = out.texels.glyph(key, &mut || scaled_glyph(&place, spec));
            (w as u32, base)
        };
        out.item(GLYPH, 0, region, c, &[i(left), i(top), stride, base]);
    }
}

/// A scaled glyph's coverage, rows packed, as `paint_text` samples it.
fn scaled_glyph(place: &GlyphPlace, spec: &TextSpec) -> Vec<u8> {
    let [_, _, w, h] = place.rect;
    (0..h)
        .flat_map(|row| (0..w).map(move |col| place.coverage(spec, row, col)))
        .collect()
}

fn mesh(
    out: &mut Writer<'_>,
    origin: (f32, f32),
    texture: Option<&Arc<Texture>>,
    vertices: &[pengvin_mod::overlay::MeshVertex],
    indices: &[u32],
    c: Colour,
    clip: [i32; 4],
) {
    let image = texture.map(|texture| (out.texels.image(texture), texture.width(), texture.height()));
    let (base, iw, ih) = image.unwrap_or((0, 0, 0));
    // Each vertex a triangle uses is written once per mesh, where the first such triangle needs it.
    let mut written: HashMap<u32, u32> = HashMap::new();
    for index in indices.as_chunks::<3>().0 {
        let Some(tri) = MeshTriangle::new(origin, vertices, *index, clip) else {
            continue;
        };
        let order = if tri.tri.swapped {
            [index[0], index[2], index[1]]
        } else {
            *index
        };
        let mut at = [0_u32; 3];
        for k in 0..3 {
            at[k] = *written.entry(order[k]).or_insert_with(|| {
                let offset = out.scene.len() as u32;
                let v = tri.vertices[k];
                let (x, y) = tri.tri.p[k];
                let [r, g, b, a] = tri.colours[k];
                out.scene.extend([f(x), f(y), f(v.u), f(v.v), f(r), f(g), f(b), f(a)]);
                offset
            });
        }
        let words = [at[0], at[1], at[2], f(tri.inv_area), iw, ih, base];
        out.item(MESH, top_left_flags(&tri.tri), tri.tri.region, c, &words);
    }
}

/// Tile lists for items of the given regions, in item order.
fn bin(items: &[(u32, [i32; 4])], tiles_x: u32, tiles_y: u32) -> Vec<u32> {
    let n = (tiles_x * tiles_y) as usize;
    let span = |region: [i32; 4]| {
        let t = TILE as i32;
        (region[0] / t, region[1] / t, (region[2] - 1) / t, (region[3] - 1) / t)
    };
    let mut starts = vec![0_u32; n + 1];
    for &(_, region) in items {
        let (tx0, ty0, tx1, ty1) = span(region);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                starts[ty as usize * tiles_x as usize + tx as usize + 1] += 1;
            }
        }
    }
    for k in 0..n {
        starts[k + 1] += starts[k];
    }
    let total = starts[n] as usize;
    let mut tiles = Vec::with_capacity(n + 1 + total);
    tiles.extend_from_slice(&starts);
    tiles.resize(n + 1 + total, 0);
    let mut next = starts;
    for &(at, region) in items {
        let (tx0, ty0, tx1, ty1) = span(region);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let tile = ty as usize * tiles_x as usize + tx as usize;
                tiles[n + 1 + next[tile] as usize] = at;
                next[tile] += 1;
            }
        }
    }
    tiles
}
