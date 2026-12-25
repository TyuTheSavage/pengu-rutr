//! Line icons (2 px strokes), drawn from primitives so they stay sharp at any scale. One set for
//! categories, one for actions and areas. `size` is the box edge in design units, centred on (cx, cy).

use crate::canvas::{Color, Rect};
use crate::gfx::Gfx;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    // areas
    Character,
    Body,
    Face,
    Hair,
    Clothing,
    Details,
    Looks,
    /// Random look / Random character: a die showing five.
    Dice,
    /// The Animations tab: a dancing figure.
    Dance,
    /// The Settings tab: a gear.
    Gear,
    // categories
    Hat,
    Glasses,
    Shirt,
    Jacket,
    Pants,
    Skirt,
    Dress,
    Shoe,
    Watch,
    Necklace,
    Mask,
    Tattoo,
    Nails,
    Makeup,
    Piercing,
    Outfit,
    Piece,
    // actions
    Check,
    Eye,
    /// A droplet with a highlight: the Skin tab.
    Skin,
    Search,
    Undo,
    Redo,
    Reset,
    Clean,
    Save,
    Lock,
    Close,
    Hanger,
}

pub fn icon(g: &mut Gfx, kind: Icon, cx: f32, cy: f32, size: f32, c: Color) {
    let u = size / 24.0; // the glyphs are drawn on a 24 unit grid
    let w = 2.0 * u.max(0.75);
    let p = |x: f32, y: f32| (cx + (x - 12.0) * u, cy + (y - 12.0) * u);
    let ln = |g: &mut Gfx, a: (f32, f32), b: (f32, f32)| {
        let (x0, y0) = p(a.0, a.1);
        let (x1, y1) = p(b.0, b.1);
        g.line(x0, y0, x1, y1, w, c);
    };
    let poly = |g: &mut Gfx, pts: &[(f32, f32)], closed: bool| {
        for i in 0..pts.len() - if closed { 0 } else { 1 } {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            let (x0, y0) = p(a.0, a.1);
            let (x1, y1) = p(b.0, b.1);
            g.line(x0, y0, x1, y1, w, c);
        }
    };
    let rr = |g: &mut Gfx, x: f32, y: f32, w_: f32, h: f32, r: f32| {
        let (x0, y0) = p(x, y);
        g.stroke(Rect::new(x0, y0, w_ * u, h * u), r * u, w, c);
    };
    let ring = |g: &mut Gfx, x: f32, y: f32, r: f32| {
        let (x0, y0) = p(x, y);
        g.ring(x0, y0, r * u, w, c);
    };
    let dot = |g: &mut Gfx, x: f32, y: f32, r: f32| {
        let (x0, y0) = p(x, y);
        g.circle(x0, y0, r * u, c);
    };
    match kind {
        Icon::Character => {
            ring(g, 12.0, 8.0, 4.0);
            poly(g, &[(4.0, 21.0), (5.0, 16.0), (8.0, 14.0), (16.0, 14.0), (19.0, 16.0), (20.0, 21.0)], false);
        }
        Icon::Body => {
            ring(g, 12.0, 4.5, 2.5);
            poly(g, &[(6.0, 10.0), (9.0, 8.5), (15.0, 8.5), (18.0, 10.0)], false);
            poly(g, &[(9.0, 8.5), (10.0, 14.0), (9.0, 22.0)], false);
            poly(g, &[(15.0, 8.5), (14.0, 14.0), (15.0, 22.0)], false);
        }
        Icon::Face => {
            rr(g, 5.0, 3.0, 14.0, 18.0, 7.0);
            dot(g, 9.0, 10.0, 1.2);
            dot(g, 15.0, 10.0, 1.2);
            poly(g, &[(9.0, 15.0), (12.0, 16.5), (15.0, 15.0)], false);
        }
        Icon::Hair => {
            poly(g, &[(5.0, 20.0), (5.0, 11.0), (8.0, 5.0), (12.0, 3.5), (16.0, 5.0), (19.0, 11.0), (19.0, 20.0)], false);
            poly(g, &[(9.0, 9.0), (12.0, 6.0), (15.0, 9.0)], false);
        }
        Icon::Clothing | Icon::Shirt | Icon::Hanger => {
            poly(g, &[(3.0, 9.0), (8.0, 4.0), (10.0, 5.0), (14.0, 5.0), (16.0, 4.0), (21.0, 9.0), (18.0, 12.0), (17.0, 11.0), (17.0, 20.0), (7.0, 20.0), (7.0, 11.0), (6.0, 12.0)], true);
        }
        Icon::Details => {
            poly(g, &[(12.0, 3.0), (14.0, 9.0), (20.0, 12.0), (14.0, 15.0), (12.0, 21.0), (10.0, 15.0), (4.0, 12.0), (10.0, 9.0)], true);
        }
        Icon::Gear => {
            ring(g, 12.0, 12.0, 3.0);
            ring(g, 12.0, 12.0, 6.5);
            for k in 0..8 {
                let a = k as f32 * std::f32::consts::FRAC_PI_4;
                poly(g, &[(12.0 + 6.5 * a.cos(), 12.0 + 6.5 * a.sin()), (12.0 + 9.5 * a.cos(), 12.0 + 9.5 * a.sin())], false);
            }
        }
        Icon::Dance => {
            ring(g, 12.0, 4.5, 2.5);
            poly(g, &[(5.0, 4.0), (8.0, 9.0), (12.0, 9.0), (16.0, 8.0), (20.0, 11.0)], false);
            poly(g, &[(12.0, 9.0), (12.0, 15.0), (8.0, 18.0), (9.0, 22.0)], false);
            poly(g, &[(12.0, 15.0), (16.0, 18.0), (19.0, 21.0)], false);
        }
        Icon::Dice => {
            rr(g, 4.0, 4.0, 16.0, 16.0, 3.5);
            for (x, y) in [(8.5, 8.5), (15.5, 8.5), (12.0, 12.0), (8.5, 15.5), (15.5, 15.5)] {
                dot(g, x, y, 1.4);
            }
        }
        Icon::Looks => {
            poly(g, &[(6.0, 3.0), (18.0, 3.0), (18.0, 21.0), (12.0, 16.5), (6.0, 21.0)], true);
        }
        Icon::Hat => {
            poly(g, &[(6.0, 15.0), (6.0, 11.0), (9.0, 6.0), (15.0, 6.0), (18.0, 11.0), (18.0, 15.0)], false);
            poly(g, &[(3.0, 16.0), (21.0, 16.0)], false);
        }
        Icon::Glasses => {
            ring(g, 7.0, 13.0, 4.0);
            ring(g, 17.0, 13.0, 4.0);
            ln(g, (11.0, 13.0), (13.0, 13.0));
        }
        Icon::Jacket => {
            poly(g, &[(3.0, 10.0), (8.0, 4.0), (12.0, 8.0), (16.0, 4.0), (21.0, 10.0), (18.0, 12.0), (17.0, 11.0), (17.0, 20.0), (7.0, 20.0), (7.0, 11.0), (6.0, 12.0)], true);
            ln(g, (12.0, 8.0), (12.0, 20.0));
        }
        Icon::Pants => {
            poly(g, &[(7.0, 3.0), (17.0, 3.0), (18.0, 21.0), (13.0, 21.0), (12.0, 10.0), (11.0, 21.0), (6.0, 21.0)], true);
        }
        Icon::Skirt => {
            poly(g, &[(8.0, 4.0), (16.0, 4.0), (21.0, 20.0), (3.0, 20.0)], true);
        }
        Icon::Dress => {
            poly(g, &[(9.0, 3.0), (15.0, 3.0), (14.0, 10.0), (20.0, 21.0), (4.0, 21.0), (10.0, 10.0)], true);
        }
        Icon::Shoe => {
            poly(g, &[(3.0, 17.0), (3.0, 9.0), (8.0, 9.0), (11.0, 13.0), (19.0, 14.0), (21.0, 17.0)], true);
        }
        Icon::Watch => {
            rr(g, 7.0, 7.0, 10.0, 10.0, 3.0);
            ln(g, (9.0, 3.0), (15.0, 3.0));
            ln(g, (9.0, 21.0), (15.0, 21.0));
            poly(g, &[(12.0, 9.5), (12.0, 12.0), (14.0, 13.0)], false);
        }
        Icon::Necklace => {
            poly(g, &[(4.0, 5.0), (8.0, 14.0), (12.0, 17.0), (16.0, 14.0), (20.0, 5.0)], false);
            dot(g, 12.0, 19.0, 2.0);
        }
        Icon::Mask => {
            poly(g, &[(3.0, 9.0), (21.0, 9.0), (19.0, 17.0), (12.0, 19.0), (5.0, 17.0)], true);
            dot(g, 8.5, 12.5, 1.2);
            dot(g, 15.5, 12.5, 1.2);
        }
        Icon::Tattoo => {
            poly(g, &[(12.0, 3.0), (18.0, 12.0), (12.0, 21.0), (6.0, 12.0)], true);
            ln(g, (12.0, 8.0), (12.0, 16.0));
        }
        Icon::Nails => {
            rr(g, 8.0, 3.0, 8.0, 18.0, 4.0);
            ln(g, (8.0, 9.0), (16.0, 9.0));
        }
        Icon::Makeup => {
            rr(g, 9.0, 11.0, 6.0, 10.0, 1.0);
            rr(g, 10.0, 3.0, 4.0, 8.0, 1.0);
        }
        Icon::Piercing => {
            ring(g, 12.0, 12.0, 7.0);
            dot(g, 12.0, 5.0, 2.0);
        }
        Icon::Outfit => {
            poly(g, &[(3.0, 12.0), (12.0, 5.0), (21.0, 12.0)], false);
            ln(g, (12.0, 5.0), (12.0, 3.0));
            rr(g, 5.0, 12.0, 14.0, 8.0, 1.5);
        }
        Icon::Piece => {
            rr(g, 5.0, 5.0, 14.0, 14.0, 3.0);
        }
        Icon::Check => {
            poly(g, &[(5.0, 12.5), (10.0, 17.0), (19.0, 7.0)], false);
        }
        Icon::Eye => {
            poly(g, &[(2.0, 12.0), (6.0, 7.0), (12.0, 5.0), (18.0, 7.0), (22.0, 12.0), (18.0, 17.0), (12.0, 19.0), (6.0, 17.0)], true);
            ring(g, 12.0, 12.0, 3.0);
        }
        Icon::Skin => {
            poly(g, &[(12.0, 3.0), (18.0, 11.0), (18.5, 15.0), (16.5, 19.0), (12.0, 21.0), (7.5, 19.0), (5.5, 15.0), (6.0, 11.0)], true);
            poly(g, &[(9.0, 15.0), (10.0, 17.5), (12.5, 18.5)], false);
        }
        Icon::Search => {
            ring(g, 10.5, 10.5, 6.0);
            ln(g, (15.0, 15.0), (21.0, 21.0));
        }
        Icon::Undo => {
            poly(g, &[(9.0, 5.0), (4.0, 10.0), (9.0, 15.0)], false);
            poly(g, &[(4.0, 10.0), (14.0, 10.0), (19.0, 13.0), (19.0, 18.0)], false);
        }
        Icon::Redo => {
            poly(g, &[(15.0, 5.0), (20.0, 10.0), (15.0, 15.0)], false);
            poly(g, &[(20.0, 10.0), (10.0, 10.0), (5.0, 13.0), (5.0, 18.0)], false);
        }
        Icon::Reset => {
            poly(g, &[(4.0, 12.0), (7.0, 6.0), (13.0, 4.0), (19.0, 7.0), (20.5, 13.0), (17.0, 18.0), (11.0, 20.0)], false);
            poly(g, &[(4.0, 5.0), (4.0, 12.0), (11.0, 12.0)], false);
        }
        Icon::Clean => {
            // Water droplet + sparkle
            poly(g, &[(11.0, 4.0), (16.5, 12.0), (16.5, 16.0), (14.0, 19.5), (11.0, 20.5), (8.0, 19.5), (5.5, 16.0), (5.5, 12.0)], true);
            ln(g, (19.0, 5.0), (19.0, 9.0));
            ln(g, (17.0, 7.0), (21.0, 7.0));
        }
        Icon::Save => {
            poly(g, &[(4.0, 4.0), (17.0, 4.0), (20.0, 7.0), (20.0, 20.0), (4.0, 20.0)], true);
            rr(g, 8.0, 4.0, 7.0, 5.0, 0.5);
            rr(g, 7.0, 13.0, 10.0, 7.0, 0.5);
        }
        Icon::Lock => {
            rr(g, 5.0, 10.0, 14.0, 11.0, 2.0);
            poly(g, &[(8.0, 10.0), (8.0, 7.0), (10.0, 4.0), (14.0, 4.0), (16.0, 7.0), (16.0, 10.0)], false);
        }
        Icon::Close => {
            ln(g, (6.0, 6.0), (18.0, 18.0));
            ln(g, (18.0, 6.0), (6.0, 18.0));
        }
    }
}

/// The icon for a catalog category name (case-insensitive substring match; the unknown get a plain tile).
pub fn category_icon(category: &str) -> Icon {
    let c = category.to_lowercase();
    let has = |s: &str| c.contains(s);
    if has("hair color") || has("brow") {
        Icon::Makeup
    } else if has("hairstyle") || has("facial hair") {
        Icon::Hair
    } else if has("hat") || has("helmet") || has("headphone") {
        Icon::Hat
    } else if has("glasses") {
        Icon::Glasses
    } else if has("jacket") || has("hoodie") || has("sweatshirt") || has("armor") {
        Icon::Jacket
    } else if has("shirt") || has("top") || has("bra") {
        Icon::Shirt
    } else if has("dress") || has("jumpsuit") || has("coverall") || has("bodysuit") || has("swimsuit") {
        Icon::Dress
    } else if has("skirt") {
        Icon::Skirt
    } else if has("pants") || has("shorts") || has("legging") || has("bottom") {
        Icon::Pants
    } else if has("shoe") || has("sock") {
        Icon::Shoe
    } else if has("watch") || has("bracelet") {
        Icon::Watch
    } else if has("necklace") {
        Icon::Necklace
    } else if has("mask") {
        Icon::Mask
    } else if has("tattoo") {
        Icon::Tattoo
    } else if has("nail") {
        Icon::Nails
    } else if has("makeup") {
        Icon::Makeup
    } else if has("pierc") || has("earring") {
        Icon::Piercing
    } else if has("underwear") {
        Icon::Shirt
    } else if has("outfit") || has("uniform") {
        Icon::Outfit
    } else {
        Icon::Piece
    }
}
