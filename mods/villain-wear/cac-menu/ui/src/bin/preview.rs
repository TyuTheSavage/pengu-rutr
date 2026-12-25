//! Renders the studio headlessly through scripted interactions on the mock game and writes PNG screenshots.
//! Usage: vw-preview <out-dir> [width height]. No game, GPU or Wine involved.

use std::sync::Arc;

use cac_core::{Catalog, Gender};
use cac_ui::app::{Hit, App, Btn, Input, Key, Tab};
use cac_ui::canvas::Canvas;
use cac_ui::mock::{MockBackend, MockControls};
use cac_ui::backend::{FrameWork, HookState};
use cac_ui::text::Text;

struct Rig {
    app: App,
    cv: Canvas,
    out: String,
    mouse: Option<(f32, f32)>,
}

impl Rig {
    fn step(&mut self, frames: u32, mut f: impl FnMut(&mut Input)) {
        for _ in 0..frames {
            let mut i = Input { mouse: self.mouse, dt_ms: 16, ..Input::default() };
            f(&mut i);
            self.app.frame(&i, &mut self.cv);
        }
    }
    fn idle(&mut self, frames: u32) {
        self.step(frames, |_| {});
    }
    fn move_to(&mut self, p: Option<(f32, f32)>) {
        self.mouse = p;
    }
    fn click(&mut self) {
        self.step(1, |i| i.click = true);
    }
    fn shot(&mut self, name: &str) {
        let path = format!("{}/{name}.png", self.out);
        std::fs::write(&path, cac_ui::png::encode(self.cv.w, self.cv.h, &self.cv.px)).unwrap();
        println!("wrote {path}");
    }
    fn goto(&mut self, t: Tab) {
        let p = self.app.pos(Hit::Tab(t)).unwrap();
        self.move_to(Some(p));
        self.idle(2);
        self.click();
        self.idle(4);
    }
}

fn find(catalog: &Catalog, cat: &str, name_part: &str, body: Gender) -> Option<u32> {
    catalog.search(Some(cat), Some(body), name_part).first().map(|i| i.id)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).cloned().expect("out dir");
    let (w, h): (u32, u32) = (args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1920), args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1080));
    std::fs::create_dir_all(&out).unwrap();
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
    let mut catalog = Catalog::new();
    for f in ["catalog-kerosene.tsv", "catalog-menyoo.tsv"] {
        let text = std::fs::read_to_string(format!("{base}/{f}")).unwrap();
        catalog.merge(Catalog::from_tsv(&text).unwrap());
    }
    let catalog = Arc::new(catalog);
    let body = Gender::Female;
    let start: Vec<u32> = [("T-Shirts & Tops", "Tee"), ("Pants", "Jeans"), ("Shoes", "Sneaker"), ("Hairstyles", "Bob")]
        .iter()
        .filter_map(|(c, n)| find(&catalog, c, n, body).or_else(|| catalog.search(Some(c), Some(body), "").first().map(|i| i.id)))
        .collect();
    let backend = MockBackend::new(catalog.clone(), &start, body);
    let tx = Text::embedded().expect("fonts");
    let mut rig = Rig { app: App::new(Box::new(backend), tx, body), cv: Canvas::new(w, h), out, mouse: None };

    rig.idle(30);
    rig.shot("01-clothing-idle");

    // hover a card: waiting, loading, previewing
    rig.idle(1);
    let card = 4;
    let p = rig.app.pos(Hit::Card(card)).expect("card visible");
    rig.move_to(Some(p));
    rig.idle(3);
    rig.shot("02-hover-just-started");
    rig.idle(12);
    rig.shot("03-trying-on-loading");
    rig.idle(90);
    rig.shot("04-previewing");
    // hold X: compare
    rig.step(20, |i| i.compare_held = true);
    rig.shot("05-compare-held");
    rig.idle(30);
    // keep with a click
    rig.click();
    rig.idle(80);
    rig.shot("06-kept-equipped");

    // category + variants strip
    let chip = rig.app.pos(rig.app.chip_named("Shoes")).or_else(|| rig.app.pos(rig.app.chip_named("Hats & Caps"))).expect("chip");
    rig.move_to(Some(chip));
    rig.idle(2);
    rig.click();
    rig.idle(10);
    // find a card with several colours: scan results
    let mut with_variants = 0;
    for i in 0..rig.app.result_count().min(30) {
        if let Some(p) = rig.app.pos(Hit::Card(i)) {
            rig.move_to(Some(p));
            rig.idle(2);
            if rig.app.status_view().preview.is_some() || rig.app.geo_has_strip() {
                with_variants = i;
                break;
            }
        }
    }
    let _ = with_variants;
    rig.idle(60);
    rig.shot("07-shoes-with-colour-strip");
    if let Some(sp) = rig.app.pos(Hit::Swatch(1)) {
        rig.move_to(Some(sp));
        rig.idle(60);
        rig.shot("08-colour-hover");
    }

    // search
    rig.move_to(Some((10.0, 10.0)));
    rig.idle(30);
    rig.step(1, |i| i.keys.push(Key::Search));
    rig.step(1, |i| i.typed = "jacket".into());
    rig.idle(20);
    rig.shot("09-search-jacket");
    rig.step(1, |i| i.keys.push(Key::Back));

    // hair: swatches
    rig.goto(Tab::Hair);
    rig.move_to(rig.app.pos(rig.app.chip_named("Hair Color")));
    rig.idle(2);
    rig.click();
    rig.idle(20);
    if let Some(p) = rig.app.pos(Hit::Card(3)) {
        rig.move_to(Some(p));
        rig.idle(120);
    }
    rig.shot("10-hair-colour-swatches");

    rig.goto(Tab::Tattoos);
    rig.idle(30);
    rig.shot("11-details");

    // pad: focus ring, keyboard navigation
    rig.goto(Tab::Clothing);
    rig.move_to(None);
    rig.step(1, |i| {
        i.pad = true;
        i.keys.push(Key::Right);
    });
    rig.step(1, |i| {
        i.pad = true;
        i.keys.push(Key::Down);
    });
    rig.step(40, |i| i.pad = true);
    rig.shot("12-controller-focus");

    // save a look, then Looks
    let b = rig.app.pos(Hit::Btn(Btn::Save)).unwrap();
    rig.move_to(Some(b));
    rig.idle(3);
    rig.click();
    rig.idle(10);
    rig.shot("13-saved-toast");
    rig.goto(Tab::Looks);
    rig.idle(20);
    rig.shot("14-looks");
    rig.goto(Tab::Body);
    rig.shot("15-body-locked");
    rig.goto(Tab::Face);
    rig.shot("16-face-locked");
    rig.goto(Tab::Character);
    rig.shot("17-character");

    // the look controls with a refused hook batch (Menyoo conflict) and the frame work on
    let mut controls = MockControls::new();
    controls.state.hooks = HookState::Refused { reason: "repeat filter".into(), other_tool: true };
    controls.state.saved_pieces = 38;
    let backend = MockBackend::new(catalog.clone(), &start, body).with_controls(Box::new(controls));
    let mut rig2 = Rig { app: App::new(Box::new(backend), Text::embedded().expect("fonts"), body), cv: Canvas::new(w, h), out: rig.out.clone(), mouse: None };
    rig2.idle(20);
    rig2.goto(Tab::Character);
    rig2.idle(20);
    rig2.shot("19-character-hooks-refused");
    rig2.goto(Tab::Looks);
    rig2.idle(20);
    rig2.shot("20-looks-saved-outfit");
    let _ = FrameWork::Off;
}
