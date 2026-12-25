//! How PengVIn's windows on the phone look.

use std::sync::{Arc, Mutex};

use pengvin_canvas::ModCanvas;
use pengvin_mod::overlay::Overlay;

use super::folder::{
    APP_ROWS, BIRDS, COLUMNS, Entry, Inside, NEW, Of, On, PICTURE_ROWS, Page, Picture, SWATCHES,
    Spot, State, Target, Window,
};
use super::lock;
use super::open::Source;
use super::penguins::{COLORS, Look, PENGUINS};
use super::places::{Background, View};
use super::{ACCEPT, BACK, FIRST, Icon, SCREEN, SECOND, backgrounds, files};
use crate::mods::{self, PadVendor};

/// The window: the upper two thirds of the screen.
const LEFT_EDGE: f32 = 12.0;
const TOP_EDGE: f32 = 12.0;
pub(super) const WINDOW: (u32, u32) = (WIDTH, HEIGHT);
const WIDTH: u32 = 488;
const HEIGHT: u32 = 664;
const CORNER: f32 = 40.0;
const BORDER: f32 = 3.0;
const MIDDLE: f32 = LEFT_EDGE + WIDTH as f32 / 2.0;

const HEADING: f32 = 66.0;
const GEAR: (f32, f32) = (450.0, 66.0);
const GEAR_SIDE: f32 = 40.0;
const COLUMN: f32 = 150.0;
const APP_ROW: f32 = 174.0;
const FIRST_APP: f32 = 182.0;
const ICON: f32 = 100.0;
const NAME_WIDTH: f32 = 140.0;
/// A small background.
pub(super) const PICTURE: (u32, u32) = (128, 216);
const PICTURE_ROW: f32 = 250.0;
const FIRST_PICTURE: f32 = 238.0;
/// The line at the window's foot.
const FOOT: f32 = TOP_EDGE + HEIGHT as f32 - 28.0;

pub(super) const GROUND: [u8; 3] = [24, 27, 36];
const EDGE: [u8; 3] = [150, 155, 170];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const NAME: [f32; 4] = [0.86, 0.88, 0.92, 1.0];
const FADED: [f32; 4] = [0.86, 0.88, 0.92, 0.45];
const SHADE: [f32; 4] = [0.0, 0.0, 0.0, 0.6];
const BLANK: [f32; 4] = [0.23, 0.26, 0.34, 1.0];
const ROW: [f32; 4] = [0.12, 0.13, 0.18, 0.85];

/// How much of a point is in a rounded box: `x` and `y` from its middle, `half` its half sides.
fn within(x: f32, y: f32, half: (f32, f32), corner: f32) -> f32 {
    let (dx, dy) = (x.abs() - half.0 + corner, y.abs() - half.1 + corner);
    let out = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - corner;
    (0.5 - out).clamp(0.0, 1.0)
}

/// The whole screen with the empty window on it, over `picture` when it has one, and nothing round
/// it.
pub(super) fn window(picture: Option<&Icon>) -> Vec<u8> {
    let half = (WIDTH as f32 / 2.0, HEIGHT as f32 / 2.0);
    let mut rgba = Vec::with_capacity((SCREEN.0 * SCREEN.1 * 4) as usize);
    for y in 0..SCREEN.1 {
        for x in 0..SCREEN.0 {
            let (left, top) = (x as f32 - LEFT_EDGE, y as f32 - TOP_EDGE);
            let (dx, dy) = (left + 0.5 - half.0, top + 0.5 - half.1);
            let all = within(dx, dy, half, CORNER);
            if all == 0.0 {
                rgba.extend([0; 4]);
                continue;
            }
            let inner = (half.0 - BORDER, half.1 - BORDER);
            let inside = within(dx, dy, inner, CORNER - BORDER);
            let ground = picture.map_or(GROUND, |p| {
                let at = ((top as u32 * WIDTH + left as u32) * 4) as usize;
                // Darker, so that the names stay readable on any picture.
                std::array::from_fn(|c| (u32::from(p.rgba[at + c]) * 5 / 8) as u8)
            });
            for (edge, ground) in EDGE.into_iter().zip(ground) {
                let (edge, ground) = (f32::from(edge), f32::from(ground));
                rgba.push((edge + (ground - edge) * inside).round() as u8);
            }
            rgba.push((all * 255.0).round() as u8);
        }
    }
    rgba
}

/// The whole screen as `picture`, which is of its size.
pub(super) fn whole(picture: Option<Icon>) -> Vec<u8> {
    let plain = || {
        let [r, g, b] = GROUND;
        [r, g, b, 255].repeat((SCREEN.0 * SCREEN.1) as usize)
    };
    let mut rgba = picture.map_or_else(plain, |p| p.rgba);
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    rgba
}

/// The page that shows, drawn on `ground`.
pub(super) fn page(ground: &[u8], now: &Inside) -> Vec<u8> {
    let mut rgba = ground.to_vec();
    let mut canvas = ModCanvas::default();
    let Some(frame) = canvas.render(SCREEN, |o| draw(o, now)) else {
        return rgba;
    };
    let across = (SCREEN.0 * 4) as usize;
    let rows = rgba.chunks_exact_mut(across).skip(frame.origin.1 as usize);
    for (row, drawn) in rows.zip(frame.pixels.chunks_exact(frame.size.0.max(1) as usize)) {
        let row = row.as_chunks_mut::<4>().0.iter_mut();
        let row = row.skip(frame.origin.0 as usize);
        // What is drawn is all within the window, and holds its alpha already.
        for (under, [r, g, b, a]) in row.zip(drawn) {
            for (under, over) in under.iter_mut().zip([r, g, b]) {
                let left = u32::from(*under) * (255 - u32::from(*a)) / 255;
                *under = (u32::from(*over) + left).min(255) as u8;
            }
        }
    }
    rgba
}

/// `name` cut to `width` at `scale`, with an ellipsis when it was.
fn fitted(o: &Overlay, name: &str, scale: f32, width: f32) -> String {
    let fits = |text: &str| o.measure(text, scale).0 <= width;
    if fits(name) {
        return name.to_owned();
    }
    let mut end: Vec<char> = name.chars().collect();
    while end.pop().is_some() {
        let text = String::from_iter(&end).trim_end().to_owned() + "...";
        if fits(&text) {
            return text;
        }
    }
    String::new()
}

/// Text with a shade under it, `y` its middle.
fn text(o: &Overlay, x: f32, y: f32, text: &str, scale: f32, ink: [f32; 4], align: i32) {
    let y = y - o.measure(text, scale).1 / 2.0;
    o.text(x + 1.0, y + 2.0, text, scale, SHADE, align);
    o.text(x, y, text, scale, ink, align);
}

/// `icon` in the box of `width` by `height` round (`x`, `y`); whether it could be drawn.
fn image(o: &Overlay, icon: &Icon, (x, y): (f32, f32), (width, height): (f32, f32)) -> bool {
    o.canvas_create(icon.width, icon.height).is_some_and(|id| {
        let (left, top) = (x - width / 2.0, y - height / 2.0);
        o.canvas_update(id, &icon.rgba, icon.width * 4)
            && o.canvas_draw(id, left, top, width, height, WHITE)
    })
}

fn draw(o: &Overlay, now: &Inside) {
    let Some(page) = now.page() else { return };
    let heading = |name: &str| {
        let large = o.text_scale(0.034);
        text(
            o,
            MIDDLE,
            HEADING,
            &fitted(o, name, large, 330.0),
            large,
            WHITE,
            1,
        );
    };
    match page {
        Page::Apps(folder) => {
            if let Some(folder) = now.folder(*folder) {
                heading(&folder.name);
                draw_apps(o, folder);
            }
        }
        Page::Settings { folder, row } => {
            heading(if *folder == NEW {
                "New Folder"
            } else {
                "Folder Settings"
            });
            draw_settings(o, now, *folder, *row);
        }
        Page::Icon { folder, at } => {
            heading("Icon");
            let look = now.folder(*folder).map(|f| f.setup.icon);
            draw_icons(o, look.unwrap_or_default(), *at);
        }
        Page::Backgrounds { of, spot } => {
            heading("Background");
            draw_backgrounds(o, now, *of, *spot);
        }
        Page::Position { of, view, .. } => draw_position(o, *of, *view),
        Page::Move {
            name, targets, at, ..
        } => {
            heading(&format!("Move {name}"));
            draw_targets(o, targets, *at);
        }
        Page::Home { on, row } => {
            heading("Home Screen");
            draw_home(o, now, on, *row);
        }
    }
    if !matches!(page, Page::Position { .. }) {
        let hint = format!("{}  Back", button(BACK));
        let left = LEFT_EDGE + WIDTH as f32 - GEAR.0 + 4.0;
        text(o, left, FOOT, &hint, o.text_scale(0.0185), NAME, 0);
    }
}

/// What the button of `press` is called on what the player last used.
fn button(press: u8) -> &'static str {
    let source = super::open_apps(|o| o.source());
    name(press, source, mods::pad_vendor(0))
}

fn name(press: u8, source: Source, pad: PadVendor) -> &'static str {
    let [key, letter, shape] = match press {
        ACCEPT => ["Enter", "A", "Cross"],
        BACK => ["Esc", "B", "Circle"],
        FIRST => ["Space", "X", "Square"],
        _ => ["Tab", "Y", "Triangle"],
    };
    match (source, pad) {
        (Source::Keys | Source::Mouse, _) => key,
        (Source::Pad, PadVendor::PlayStation) => shape,
        (Source::Pad, _) => letter,
    }
}

/// The middle of column `i % COLUMNS`.
fn column(i: usize) -> f32 {
    MIDDLE + ((i % COLUMNS) as f32 - 1.0) * COLUMN
}

/// A mark for each way there are more rows than show.
fn more(o: &Overlay, top: usize, rows: usize, count: usize) {
    let (mid, low) = (MIDDLE, TOP_EDGE + HEIGHT as f32 - 14.0);
    if top > 0 {
        let y = 100.0;
        o.triangle(mid - 13.0, y + 12.0, mid + 13.0, y + 12.0, mid, y, NAME);
    }
    if count.div_ceil(COLUMNS) > top + rows {
        o.triangle(
            mid - 13.0,
            low - 12.0,
            mid + 13.0,
            low - 12.0,
            mid,
            low,
            NAME,
        );
    }
}

/// The title's icons read so far, by their keys.
static ICONS: Mutex<Vec<(u64, Option<Arc<Icon>>)>> = Mutex::new(Vec::new());

fn title_icon(key: u64) -> Option<Arc<Icon>> {
    if key == 0 {
        return None;
    }
    let side = ICON as u32;
    let mut icons = lock(&ICONS);
    if let Some((_, icon)) = icons.iter().find(|(of, _)| *of == key) {
        return icon.clone();
    }
    let icon = backgrounds::title(key)
        .map(|p| Arc::new(backgrounds::cover(&p, (side, side), View::default())));
    icons.push((key, icon.clone()));
    icon
}

/// Reads what the window of `folder` needs before it opens.
pub(super) fn ready(folder: &Window) {
    for entry in &folder.entries {
        if let Picture::Title(key) = entry.icon {
            title_icon(key);
        }
    }
}

fn draw_app(o: &Overlay, entry: &Entry, (x, y): (f32, f32), chosen: bool) {
    let (large, small) = (o.text_scale(0.034), o.text_scale(0.0205));
    let half = ICON / 2.0;
    let icon = match &entry.icon {
        Picture::None => None,
        Picture::Own(icon) => Some(icon.clone()),
        Picture::Title(key) => title_icon(*key),
    };
    if !icon.is_some_and(|icon| image(o, &icon, (x, y), (ICON, ICON))) {
        o.circle(x, y, half, BLANK, 0.0);
        let letter: String = entry.name.chars().take(1).collect();
        text(o, x, y, &letter, large, WHITE, 1);
    }
    if !entry.enabled {
        o.circle(x, y, half + 1.0, SHADE, 0.0);
    }
    if chosen {
        o.circle(x, y, half + 8.0, WHITE, 5.0);
    }
    let name = fitted(o, &entry.name, small, NAME_WIDTH);
    let ink = match (chosen, entry.enabled) {
        (_, false) => FADED,
        (true, _) => WHITE,
        (false, _) => NAME,
    };
    text(o, x, y + half + 28.0, &name, small, ink, 1);
}

fn draw_apps(o: &Overlay, folder: &Window) {
    let cog = image(o, &gear(), GEAR, (GEAR_SIDE, GEAR_SIDE));
    if folder.gear || !cog {
        o.circle(GEAR.0, GEAR.1, GEAR_SIDE / 2.0 + 9.0, WHITE, 4.0);
    }
    let top = folder.spot.top;
    let shown = folder.entries.iter().enumerate();
    for (i, entry) in shown.skip(top * COLUMNS).take(APP_ROWS * COLUMNS) {
        let y = FIRST_APP + (i / COLUMNS - top) as f32 * APP_ROW;
        let chosen = i == folder.spot.at && !folder.gear;
        draw_app(o, entry, (column(i), y), chosen);
    }
    more(o, top, APP_ROWS, folder.entries.len());
    let small = o.text_scale(0.0185);
    let hint = format!("{}  Move", button(SECOND));
    text(o, GEAR.0 + 20.0, FOOT, &hint, small, NAME, 2);
}

/// What the end of a row says.
enum End {
    Nothing,
    Text(String),
    Icon(Look),
}

/// Rows of `tall`, the one at `at` selected.
fn draw_rows(
    o: &Overlay,
    rows: &[(&str, End)],
    at: usize,
    tall: f32,
    faded: impl Fn(usize) -> bool,
) {
    let small = o.text_scale(0.0235);
    let (left, width) = (LEFT_EDGE + 26.0, WIDTH as f32 - 52.0);
    for (i, (what, end)) in rows.iter().enumerate() {
        let top = 112.0 + i as f32 * tall * 1.12;
        let (y, right) = (top + tall / 2.0, left + width - 24.0);
        let corner = tall * 0.26;
        o.rect(left, top, width, tall, ROW, corner);
        if i == at {
            o.outline(left, top, width, tall, WHITE, corner, 4.0);
        }
        let ink = if faded(i) { FADED } else { WHITE };
        let room = match end {
            End::Nothing => width - 48.0,
            _ => 230.0,
        };
        text(
            o,
            left + 24.0,
            y,
            &fitted(o, what, small, room),
            small,
            ink,
            0,
        );
        match end {
            End::Nothing => {}
            End::Text(end) => {
                text(o, right, y, &fitted(o, end, small, 190.0), small, NAME, 2);
            }
            End::Icon(look) => {
                image(o, &look.icon(), (right - 28.0, y), (56.0, 56.0));
            }
        }
    }
}

/// `background` in a few words.
fn words(background: &Background) -> String {
    match background {
        Background::Plain => "Plain".into(),
        Background::Phone => "Same as Phone".into(),
        Background::Title(name) if name.starts_with("0x") => "Phone Picture".into(),
        Background::Title(name) => {
            let number = name.rsplit('_').next().unwrap_or_default();
            format!("Picture {}", number.trim_start_matches('0'))
        }
        Background::File(name) => name.clone(),
    }
}

fn draw_settings(o: &Overlay, now: &Inside, number: u32, row: usize) {
    let Some(folder) = now.folder(number) else {
        return;
    };
    let last = if number == NEW {
        "Create Folder"
    } else {
        "Remove Folder"
    };
    // In the order of the rows' numbers.
    let rows = [
        ("Name", End::Text(folder.name.clone())),
        ("Icon", End::Icon(folder.setup.icon)),
        ("Background", End::Text(words(&folder.setup.background))),
        (last, End::Nothing),
    ];
    draw_rows(o, &rows, row, 76.0, |_| false);
}

fn draw_home(o: &Overlay, now: &Inside, on: &On, row: usize) {
    let mut rows = Vec::new();
    let moved;
    match on {
        On::Nothing => {}
        On::App(_, name) => {
            moved = format!("Move {name}");
            rows.push((moved.as_str(), End::Nothing));
        }
        On::Folder(number) => {
            let look = now.folder(*number).map(|f| f.setup.icon);
            rows.push(("Folder Settings", End::Icon(look.unwrap_or_default())));
        }
    }
    let background = match now.chosen(Of::Phone).0 {
        Background::File(name) => name,
        _ => "From Settings".into(),
    };
    rows.push(("Background", End::Text(background)));
    draw_rows(o, &rows, row, 76.0, |_| false);
}

fn draw_targets(o: &Overlay, targets: &[Target], at: usize) {
    let end = |target: &Target| match target.state {
        State::Free => End::Nothing,
        State::Here => End::Text("Here".into()),
        State::Full => End::Text("Full".into()),
    };
    let rows: Vec<(&str, End)> = targets.iter().map(|t| (&*t.name, end(t))).collect();
    draw_rows(o, &rows, at, 47.0, |i| targets[i].state != State::Free);
}

/// The buttons that move the picture, over its foot.
fn draw_position(o: &Overlay, of: Of, view: View) {
    let small = o.text_scale(0.0205);
    let (left, foot, width) = match of {
        Of::Phone => (24.0, SCREEN.1 as f32 - 24.0, SCREEN.0 as f32 - 48.0),
        Of::Folder(_) => {
            let width = WIDTH as f32 - 48.0;
            (LEFT_EDGE + 24.0, TOP_EDGE + HEIGHT as f32 - 24.0, width)
        }
    };
    let top = foot - 96.0;
    o.rect(left, top, width, 96.0, ROW, 22.0);
    let zoom = format!(
        "{} / {}  Zoom {}%",
        button(FIRST),
        button(SECOND),
        view.zoom
    );
    let lines = [
        ("Arrows  Move".to_owned(), zoom),
        (
            format!("{}  Save", button(ACCEPT)),
            format!("{}  Back", button(BACK)),
        ),
    ];
    for (i, (one, other)) in lines.iter().enumerate() {
        let y = top + 30.0 + i as f32 * 36.0;
        text(o, left + 22.0, y, one, small, WHITE, 0);
        text(o, left + width - 22.0, y, other, small, WHITE, 2);
    }
}

/// The icon as it is, the colors, and the penguins on the color it has.
fn draw_icons(o: &Overlay, icon: Look, at: usize) {
    image(o, &icon.icon(), (MIDDLE, 154.0), (108.0, 108.0));
    let spread = |i: usize, across: usize, step: f32| {
        MIDDLE + ((i % across) as f32 - (across - 1) as f32 / 2.0) * step
    };
    let ring = |x: f32, y: f32, half: f32, chosen: bool, has: bool| {
        if chosen {
            o.circle(x, y, half + 7.0, WHITE, 4.0);
        }
        if has {
            let (x, y) = (x + half * 0.72, y - half * 0.72);
            o.circle(x, y, 9.0, SHADE, 0.0);
            o.circle(x, y, 7.0, WHITE, 0.0);
        }
    };
    for (i, (_, color)) in COLORS.into_iter().enumerate() {
        let (x, y) = (
            spread(i, SWATCHES, 72.0),
            242.0 + (i / SWATCHES) as f32 * 56.0,
        );
        let [r, g, b] = color.map(|c| f32::from(c) / 255.0);
        o.circle(x, y, 20.0, [r, g, b, 1.0], 0.0);
        ring(x, y, 20.0, i == at, i == icon.color);
    }
    for penguin in 0..PENGUINS.len() {
        let (x, y) = (
            spread(penguin, BIRDS, 108.0),
            374.0 + (penguin / BIRDS) as f32 * 95.0,
        );
        let look = Look { penguin, ..icon };
        image(o, &look.icon(), (x, y), (78.0, 78.0));
        ring(
            x,
            y,
            39.0,
            COLORS.len() + penguin == at,
            penguin == icon.penguin,
        );
    }
}

fn draw_backgrounds(o: &Overlay, now: &Inside, of: Of, spot: Spot) {
    let small = o.text_scale(0.0205);
    let (width, height) = (PICTURE.0 as f32, PICTURE.1 as f32);
    let chosen = now.chosen(of).0;
    let count = now.backgrounds(of);
    for i in (0..count)
        .skip(spot.top * COLUMNS)
        .take(PICTURE_ROWS * COLUMNS)
    {
        let Some(background) = now.background(of, i) else {
            break;
        };
        let x = column(i);
        let y = FIRST_PICTURE + (i / COLUMNS - spot.top) as f32 * PICTURE_ROW;
        let (left, top) = (x - width / 2.0, y - height / 2.0);
        let words: &[&str] = match (&background, of) {
            (Background::Plain, _) => &["Plain"],
            (Background::Phone, Of::Folder(_)) => &["Same as", "Phone"],
            (Background::Phone, Of::Phone) => &["From", "Settings"],
            _ => &[],
        };
        let made = now.behind(&background).filter(|_| words.is_empty());
        let made = made.map(|behind| backgrounds::small(&behind));
        // One that cannot be read says so.
        let words = if matches!(made, Some(Some(None))) {
            &["Not a", "picture"]
        } else {
            words
        };
        let picture = made.flatten().flatten();
        if !picture.is_some_and(|p| image(o, &p, (x, y), (width, height))) {
            o.rect(left, top, width, height, BLANK, 0.0);
        }
        for (line, word) in words.iter().enumerate() {
            let y = y + (line as f32 - (words.len() - 1) as f32 / 2.0) * 28.0;
            text(o, x, y, word, small, WHITE, 1);
        }
        if background == chosen {
            o.circle(left + width - 16.0, top + 16.0, 11.0, SHADE, 0.0);
            o.circle(left + width - 16.0, top + 16.0, 9.0, WHITE, 0.0);
        }
        if i == spot.at {
            let (wide, tall) = (width + 12.0, height + 12.0);
            o.outline(left - 6.0, top - 6.0, wide, tall, WHITE, 12.0, 4.0);
        }
    }
    if now.files.is_empty() {
        let hint = format!("Add your own in {}", files::place());
        let hint = fitted(o, &hint, small, WIDTH as f32 - 60.0);
        text(o, MIDDLE, 104.0, &hint, small, NAME, 1);
    }
    more(o, spot.top, PICTURE_ROWS, count);
}

/// A square picture of `side`, each pixel `ink(x, y)` from its middle.
fn square(side: u32, ink: impl Fn(f32, f32) -> [f32; 4]) -> Icon {
    let half = side as f32 / 2.0;
    let mut rgba = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let ink = ink(x as f32 + 0.5 - half, y as f32 + 0.5 - half);
            rgba.extend(ink.map(|c| c.round() as u8));
        }
    }
    Icon {
        width: side,
        height: side,
        rgba,
    }
}

/// The settings button: a white gear.
fn gear() -> Icon {
    square(80, |x, y| {
        let (far, turn) = (x.hypot(y), y.atan2(x));
        let teeth = ((turn * 8.0).cos() * 4.0).clamp(-1.0, 1.0) * 4.5;
        let in_rim = (33.0 + teeth - far).clamp(0.0, 1.0);
        let out_of_hole = (far - 13.0).clamp(0.0, 1.0);
        [255.0, 255.0, 255.0, in_rim * out_of_hole * 255.0]
    })
}
