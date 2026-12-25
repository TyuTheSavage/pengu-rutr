//! Text: two bundled-at-runtime weights (regular, semibold), a glyph cache, measuring, ellipsis and wrapping.
//! Sizes are in canvas pixels. Pen positions are fractional; glyphs are cached per quarter-pixel.

use std::cell::RefCell;
use std::collections::HashMap;

use cac_font::{Font, Glyph};

use crate::canvas::{Canvas, Color};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Weight {
    Regular,
    Semibold,
}

pub struct Text {
    regular: Font,
    semibold: Font,
    cache: HashMap<(Weight, char, u32, u8), Option<Glyph>>,
    /// `ellipsize` results by (weight, size bits, max width bits), then the string; cleared when it grows past
    /// ELLIPSIZE_CACHE_MAX strings.
    cut: RefCell<(usize, HashMap<(Weight, u32, u32), HashMap<String, String>>)>,
}

const ELLIPSIZE_CACHE_MAX: usize = 4096;

impl Text {
    pub fn new(regular: Vec<u8>, semibold: Vec<u8>) -> Result<Text, String> {
        Ok(Text { regular: Font::parse(regular)?, semibold: Font::parse(semibold)?, cache: HashMap::new(), cut: RefCell::new((0, HashMap::new())) })
    }

    /// The bundled Open Sans (Regular and Semibold), for the DLL.
    pub fn embedded() -> Result<Text, String> {
        Text::new(include_bytes!("../assets/OpenSans-Regular.ttf").to_vec(), include_bytes!("../assets/OpenSans-Semibold.ttf").to_vec())
    }

    fn font(&self, w: Weight) -> &Font {
        match w {
            Weight::Regular => &self.regular,
            Weight::Semibold => &self.semibold,
        }
    }

    pub fn ascent(&self, w: Weight, px: f32) -> f32 {
        self.font(w).metrics(px).ascent
    }

    /// Height of one line of text at this size.
    pub fn line_height(&self, w: Weight, px: f32) -> f32 {
        let m = self.font(w).metrics(px);
        (m.ascent + m.descent + m.line_gap).max(px * 1.2)
    }

    fn fallback(&self, w: Weight, ch: char) -> char {
        if self.font(w).has_glyph(ch) {
            ch
        } else {
            '?'
        }
    }

    pub fn measure(&self, s: &str, w: Weight, px: f32) -> f32 {
        let f = self.font(w);
        let mut x = 0.0;
        let mut prev: Option<char> = None;
        for ch in s.chars() {
            let ch = self.fallback(w, ch);
            if let Some(p) = prev {
                x += f.kern(p, ch, px);
            }
            x += f.advance(ch, px);
            prev = Some(ch);
        }
        x
    }

    /// `s` cut to fit `max_w`, with an ellipsis when something was cut.
    pub fn ellipsize(&self, s: &str, w: Weight, px: f32, max_w: f32) -> String {
        let key = (w, px.to_bits(), max_w.to_bits());
        if let Some(hit) = self.cut.borrow().1.get(&key).and_then(|m| m.get(s)) {
            return hit.clone();
        }
        let out = self.ellipsize_uncached(s, w, px, max_w);
        let mut c = self.cut.borrow_mut();
        if c.0 >= ELLIPSIZE_CACHE_MAX {
            c.0 = 0;
            c.1.clear();
        }
        c.0 += 1;
        c.1.entry(key).or_default().insert(s.to_string(), out.clone());
        out
    }

    fn ellipsize_uncached(&self, s: &str, w: Weight, px: f32, max_w: f32) -> String {
        if self.measure(s, w, px) <= max_w {
            return s.to_string();
        }
        let dots = self.measure("…", w, px);
        // the running width of the kept prefix, summed in the order `measure` sums it (same floats as measuring it)
        let f = self.font(w);
        let mut x = 0.0;
        let mut prev: Option<char> = None;
        let mut end = 0;
        for (at, ch) in s.char_indices() {
            let fb = self.fallback(w, ch);
            let mut nx = x;
            if let Some(p) = prev {
                nx += f.kern(p, fb, px);
            }
            nx += f.advance(fb, px);
            if nx + dots > max_w {
                break;
            }
            x = nx;
            prev = Some(fb);
            end = at + ch.len_utf8();
        }
        format!("{}…", s[..end].trim_end())
    }

    /// Word-wrapped lines, at most `max_lines`; the last line is ellipsized if text remains.
    pub fn wrap(&self, s: &str, w: Weight, px: f32, max_w: f32, max_lines: usize) -> Vec<String> {
        let mut lines: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut words = s.split_whitespace().peekable();
        while let Some(word) = words.next() {
            let t = if cur.is_empty() { word.to_string() } else { format!("{cur} {word}") };
            if self.measure(&t, w, px) <= max_w {
                cur = t;
                continue;
            }
            if cur.is_empty() {
                // one word longer than the line
                cur = self.ellipsize(word, w, px, max_w);
                lines.push(std::mem::take(&mut cur));
            } else {
                lines.push(std::mem::take(&mut cur));
                cur = word.to_string();
            }
            if lines.len() == max_lines {
                break;
            }
        }
        if lines.len() < max_lines && !cur.is_empty() {
            lines.push(cur);
        } else if lines.len() == max_lines {
            // text remains if there are more words or the loop stopped early
            if words.peek().is_some() || !cur.is_empty() {
                if let Some(last) = lines.last_mut() {
                    *last = self.ellipsize(&format!("{last} {cur} {}", words.collect::<Vec<_>>().join(" ")), w, px, max_w);
                }
            }
        }
        lines
    }

    /// Draws `s` with its baseline at `y`, starting at `x`.
    pub fn draw(&mut self, cv: &mut Canvas, s: &str, x: f32, baseline: f32, w: Weight, px: f32, c: Color) {
        let mut pen = x;
        let mut prev: Option<char> = None;
        let q = (px * 4.0).round() as u32;
        for ch in s.chars() {
            let ch = self.fallback(w, ch);
            if let Some(p) = prev {
                pen += self.font(w).kern(p, ch, px);
            }
            let ix = pen.floor();
            let sub = ((pen - ix) * 4.0).floor() as u8;
            let key = (w, ch, q, sub);
            if !self.cache.contains_key(&key) {
                let g = self.font(w).glyph(ch, px, sub as f32 / 4.0);
                self.cache.insert(key, g);
            }
            if let Some(Some(g)) = self.cache.get(&key) {
                if g.width > 0 {
                    cv.blit_coverage(ix as i32 + g.left, baseline.round() as i32 - g.top, g.width, g.height, &g.coverage, c);
                }
            }
            pen += self.font(w).advance(ch, px);
            prev = Some(ch);
        }
    }
}
