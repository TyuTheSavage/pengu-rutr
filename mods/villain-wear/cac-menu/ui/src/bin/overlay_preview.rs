//! Renders the studio in overlay mode (transparent centre, own pointer) over a stand-in "game scene" so the
//! transparency and anti-aliasing can be judged. Usage: overlay-preview <out.png> [w h]. Headless.

use std::sync::Arc;

use cac_core::{Catalog, Gender};
use cac_ui::app::{Hit, App, Input};
use cac_ui::canvas::Canvas;
use cac_ui::mock::MockBackend;
use cac_ui::text::Text;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).cloned().expect("out file");
    let (w, h): (u32, u32) = (args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1920), args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1080));
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
    let mut catalog = Catalog::new();
    for f in ["catalog-kerosene.tsv", "catalog-menyoo.tsv"] {
        catalog.merge(Catalog::from_tsv(&std::fs::read_to_string(format!("{base}/{f}")).unwrap()).unwrap());
    }
    let catalog = Arc::new(catalog);
    let start: Vec<u32> = ["T-Shirts & Tops", "Pants", "Shoes"].iter().filter_map(|c| catalog.search(Some(c), Some(Gender::Female), "").first().map(|i| i.id)).collect();
    let backend = MockBackend::new(catalog, &start, Gender::Female);
    let mut app = App::new(Box::new(backend), Text::embedded().unwrap(), Gender::Female);
    app.overlay = true;
    let mut cv = Canvas::new(w, h);
    let mut mouse = None;
    for step in 0..140 {
        if step == 6 {
            mouse = app.pos(Hit::Card(4));
        }
        app.frame(&Input { mouse, dt_ms: 16, ..Input::default() }, &mut cv);
    }
    // composite over a stand-in scene: sky, ground, a figure-ish silhouette in the middle
    let mut scene = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let t = y as f32 / h as f32;
            let (r, g, b) = if t < 0.6 { (60.0 + 80.0 * t, 90.0 + 90.0 * t, 140.0 + 70.0 * t) } else { (70.0 - 30.0 * (t - 0.6), 80.0 - 30.0 * (t - 0.6), 60.0 - 20.0 * (t - 0.6)) };
            let i = ((y * w + x) * 4) as usize;
            scene[i..i + 4].copy_from_slice(&[r as u8, g as u8, b as u8, 255]);
        }
    }
    let (cx, cy) = (w as f32 * 0.4, h as f32 * 0.55);
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = ((x as f32 - cx) / (h as f32 * 0.11), (y as f32 - cy) / (h as f32 * 0.3));
            if dx * dx + dy * dy < 1.0 {
                let i = ((y * w + x) * 4) as usize;
                scene[i..i + 3].copy_from_slice(&[200, 170, 150]);
            }
        }
    }
    for (s, o) in scene.chunks_exact_mut(4).zip(cv.px.chunks_exact(4)) {
        let a = o[3] as u32;
        for k in 0..3 {
            // straight alpha over opaque scene
            s[k] = ((o[k] as u32 * a + s[k] as u32 * (255 - a) + 127) / 255) as u8;
        }
    }
    std::fs::write(&out, cac_ui::png::encode(w, h, &scene)).unwrap();
    println!("wrote {out}");
}
