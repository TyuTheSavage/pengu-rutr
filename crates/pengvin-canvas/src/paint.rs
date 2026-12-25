//! A CPU picture of the HUD's panel: rectangles and the atlas' glyphs, blended over an opaque
//! background.

use super::font::{Atlas, Font};

/// sRGB, straight alpha.
#[derive(Clone, Copy)]
pub struct Colour(pub u8, pub u8, pub u8, pub u8);

impl Colour {
    pub const fn alpha(self, alpha: u8) -> Self {
        Self(self.0, self.1, self.2, alpha)
    }
}

#[derive(Clone, Copy)]
pub enum Align {
    Left,
    Center,
    Right,
}

#[derive(Clone)]
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    /// Rows top down, sRGB.
    pub pixels: Vec<[u8; 3]>,
    pub atlas: &'static Atlas,
    /// For a panel: how much of each pixel is still its background (the ground and the wells `fill` paints)
    /// and not a figure, line or graph drawn over it, 255 all of it. The background can be made more
    /// see-through than what is drawn on it (`display.perf_hud_background`).
    pub surface: Option<Vec<u8>>,
}

impl Canvas {
    pub fn new(width: usize, height: usize, ground: Colour, atlas: &'static Atlas) -> Canvas {
        let pixels = vec![[ground.0, ground.1, ground.2]; width * height];
        Canvas { width, height, pixels, atlas, surface: None }
    }

    /// A canvas whose `ground` is a background, with what is drawn over it told apart (`surface`).
    pub fn panel(width: usize, height: usize, ground: Colour, atlas: &'static Atlas) -> Canvas {
        Canvas { surface: Some(vec![255; width * height]), ..Canvas::new(width, height, ground, atlas) }
    }

    /// Keeps the top `height` rows.
    pub fn cut(&mut self, height: usize) {
        self.height = height.min(self.height);
        self.pixels.truncate(self.width * self.height);
        if let Some(surface) = &mut self.surface {
            surface.truncate(self.width * self.height);
        }
    }

    pub fn blend(&mut self, at: usize, c: Colour, coverage: u32) {
        let a = u32::from(c.3) * coverage / 255;
        let under = &mut self.pixels[at];
        for (under, over) in under.iter_mut().zip([c.0, c.1, c.2]) {
            *under = ((u32::from(over) * a + u32::from(*under) * (255 - a) + 127) / 255) as u8;
        }
        // What is drawn covers that much of the background under it.
        if let Some(surface) = &mut self.surface {
            surface[at] = ((u32::from(surface[at]) * (255 - a) + 127) / 255) as u8;
        }
    }

    pub fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: Colour) {
        for row in y.max(0)..(y + h).min(self.height as i32) {
            for col in x.max(0)..(x + w).min(self.width as i32) {
                self.blend(row as usize * self.width + col as usize, c, 255);
            }
        }
    }

    /// An opaque rectangle of background, such as a graph's well: what was drawn there is painted over.
    pub fn fill(&mut self, x: i32, y: i32, w: i32, h: i32, c: Colour) {
        for row in y.max(0)..(y + h).min(self.height as i32) {
            for col in x.max(0)..(x + w).min(self.width as i32) {
                let at = row as usize * self.width + col as usize;
                self.pixels[at] = [c.0, c.1, c.2];
                if let Some(surface) = &mut self.surface {
                    surface[at] = 255;
                }
            }
        }
    }

    pub fn fit_text(&self, font: Font, text: &str, width: i32) -> String {
        if self.text_width(font, text, 0) <= width {
            return text.into();
        }
        let mut line = String::new();
        let mut advance = self.text_width(font, "...", 0) * 64;
        for ch in text.chars() {
            advance += self.atlas.glyph(font, ch).advance_64;
            if (advance + 32) >> 6 > width {
                break;
            }
            line.push(ch);
        }
        line.push_str("...");
        line
    }

    pub fn line(
        &mut self,
        from: (i32, i32),
        to: (i32, i32),
        thickness: i32,
        colour: Colour,
    ) {
        let (mut x, mut y) = from;
        let (dx, dy) = ((to.0 - x).abs(), -(to.1 - y).abs());
        let (sx, sy) = ((to.0 - x).signum(), (to.1 - y).signum());
        let mut error = dx + dy;
        loop {
            self.rect(x, y, 1, thickness, colour);
            if (x, y) == to {
                break;
            }
            let twice = 2 * error;
            if twice >= dy {
                error += dy;
                x += sx;
            }
            if twice <= dx {
                error += dx;
                y += sy;
            }
        }
    }

    pub fn heading(
        &mut self,
        anchor: i32,
        baseline: i32,
        text: &str,
        colour: Colour,
        align: Align,
    ) -> i32 {
        self.scaled_text(anchor, baseline, Font::Value, 2.0, text, colour, align)
    }

    pub fn scaled_text_width(&self, font: Font, text: &str, mult: f64) -> i32 {
        let atlas = super::font::atlases().last().unwrap();
        let scale = f64::from(self.atlas.scale_milli) * mult / f64::from(atlas.scale_milli);
        let raw: f64 = text
            .chars()
            .map(|ch| f64::from(atlas.glyph(font, ch).advance_64) / 64.0)
            .sum();
        (raw * scale).round() as i32
    }

    pub fn fit_scaled_text(&self, font: Font, text: &str, mult: f64, width: i32) -> String {
        if self.scaled_text_width(font, text, mult) <= width {
            return text.into();
        }
        let atlas = super::font::atlases().last().unwrap();
        let scale = f64::from(self.atlas.scale_milli) * mult / f64::from(atlas.scale_milli);
        let ellipsis: f64 = "..."
            .chars()
            .map(|ch| f64::from(atlas.glyph(font, ch).advance_64) / 64.0)
            .sum();
        let mut advance = ellipsis;
        let mut line = String::new();
        for ch in text.chars() {
            let next = advance + f64::from(atlas.glyph(font, ch).advance_64) / 64.0;
            if (next * scale).round() as i32 > width {
                break;
            }
            advance = next;
            line.push(ch);
        }
        line.push_str("...");
        line
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scaled_text(
        &mut self,
        anchor: i32,
        baseline: i32,
        font: Font,
        mult: f64,
        text: &str,
        colour: Colour,
        align: Align,
    ) -> i32 {
        let atlas = super::font::atlases().last().unwrap();
        let scale = f64::from(self.atlas.scale_milli) * mult / f64::from(atlas.scale_milli);
        let scaled = |value: f64| (value * scale).round() as i32;
        let width = scaled(
            text.chars()
                .map(|ch| f64::from(atlas.glyph(font, ch).advance_64) / 64.0)
                .sum(),
        );
        let start = match align {
            Align::Left => anchor,
            Align::Center => anchor - width / 2,
            Align::Right => anchor - width,
        };
        let mut pen = 0.0;
        for ch in text.chars() {
            let g = atlas.glyph(font, ch);
            let left = start + scaled(pen + f64::from(g.left));
            let top = baseline + scaled(f64::from(g.top));
            let source = |pixel: i32, length: u8| {
                let edge = usize::from(length - 1);
                let coordinate = ((f64::from(pixel) + 0.5) / scale - 0.5).clamp(0.0, edge as f64);
                let low = coordinate as usize;
                (low, (low + 1).min(edge), coordinate.fract())
            };
            for y in 0..scaled(f64::from(g.h)) {
                let py = top + y;
                if !(0..self.height as i32).contains(&py) {
                    continue;
                }
                let (y0, y1, fy) = source(y, g.h);
                let row = |offset| (usize::from(g.y) + offset) * atlas.width as usize + usize::from(g.x);
                let (row0, row1) = (row(y0), row(y1));
                for x in 0..scaled(f64::from(g.w)) {
                    let px = left + x;
                    if (0..self.width as i32).contains(&px) {
                        let (x0, x1, fx) = source(x, g.w);
                        let sample = |row| {
                            let a = f64::from(atlas.coverage[row + x0]);
                            let b = f64::from(atlas.coverage[row + x1]);
                            a + (b - a) * fx
                        };
                        let (upper, lower) = (sample(row0), sample(row1));
                        let coverage = (upper + (lower - upper) * fy).round() as u32;
                        self.blend(py as usize * self.width + px as usize, colour, coverage);
                    }
                }
            }
            pen += f64::from(g.advance_64) / 64.0;
        }
        width
    }

    /// `tracking_64` is the extra space after each glyph, in 1/64 pixel.
    pub fn text_width(&self, font: Font, s: &str, tracking_64: i32) -> i32 {
        let pen: i32 = s.chars().map(|c| self.atlas.glyph(font, c).advance_64 + tracking_64).sum();
        if s.is_empty() { 0 } else { (pen - tracking_64 + 32) >> 6 }
    }

    /// Each glyph alone, on a pen kept in 1/64 pixel and snapped to a pixel per glyph. Returns the
    /// width.
    #[allow(clippy::too_many_arguments)]
    pub fn text(&mut self, x: i32, baseline: i32, font: Font, s: &str, c: Colour, align: Align, tracking_64: i32) -> i32 {
        let width = self.text_width(font, s, tracking_64);
        let mut pen = match align {
            Align::Left => x,
            Align::Center => x - width / 2,
            Align::Right => x - width,
        } * 64;
        let atlas = self.atlas;
        for ch in s.chars() {
            let g = atlas.glyph(font, ch);
            let (left, top) = (((pen + 32) >> 6) + i32::from(g.left), baseline + i32::from(g.top));
            for row in 0..i32::from(g.h) {
                for col in 0..i32::from(g.w) {
                    let (px, py) = (left + col, top + row);
                    if px < 0 || py < 0 || px >= self.width as i32 || py >= self.height as i32 {
                        continue;
                    }
                    let texel = (i32::from(g.y) + row) as usize * atlas.width as usize + (i32::from(g.x) + col) as usize;
                    let coverage = u32::from(atlas.coverage[texel]);
                    if coverage > 0 {
                        self.blend(py as usize * self.width + px as usize, c, coverage);
                    }
                }
            }
            pen += g.advance_64 + tracking_64;
        }
        width
    }

    pub fn text_row_bounds(&self, baseline: i32, font: Font, s: &str) -> (usize, usize) {
        let mut top = self.height as i32;
        let mut bottom = 0i32;
        for ch in s.chars() {
            let g = self.atlas.glyph(font, ch);
            if g.h == 0 {
                continue;
            }
            let y0 = baseline + i32::from(g.top);
            let y1 = y0 + i32::from(g.h);
            top = top.min(y0);
            bottom = bottom.max(y1);
        }
        let y0 = top.clamp(0, self.height as i32) as usize;
        let y1 = bottom.clamp(0, self.height as i32) as usize;
        if y0 >= y1 { (0, 0) } else { (y0, y1) }
    }
}
