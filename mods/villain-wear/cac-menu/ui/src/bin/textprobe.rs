use cac_ui::{canvas::*, gfx::*, text::*, theme::*};
fn main() {
    let mut tx = Text::embedded().unwrap();
    let mut cv = Canvas::new(960, 540);
    cv.clear(GRAPHITE);
    let mut g = Gfx { cv: &mut cv, tx: &mut tx, s: 0.5 };
    g.shadow(Rect::new(100.0, 100.0, 600.0, 400.0), 10.0, 40.0, 12.0, Color::rgba(0, 200));
    g.rrect(Rect::new(100.0, 100.0, 600.0, 400.0), 10.0, SLATE);
    g.stroke(Rect::new(100.0, 100.0, 600.0, 400.0), 10.0, 2.0, STEEL);
    g.text("VILLAIN WEAR", 130.0, 130.0, 30.0, Weight::Semibold, IVORY);
    g.text("Character Studio — Fit & Finish ’… é", 130.0, 180.0, 20.0, Weight::Regular, MIST);
    g.text("T-Shirts & Tops 247 Big Chug", 130.0, 220.0, 16.0, Weight::Regular, MIST_DIM);
    g.dashed(Rect::new(130.0, 280.0, 210.0, 150.0), 10.0, 2.5, 10.0, 7.0, 0.0, CHAMPAGNE);
    g.ring(500.0, 350.0, 30.0, 4.0, CHAMPAGNE);
    g.circle(500.0, 350.0, 10.0, SUCCESS);
    std::fs::write("/tmp/claude-1000/s/716371580890/scratchpad/probe.png", cac_ui::png::encode(960, 540, &cv.px)).unwrap();
}
