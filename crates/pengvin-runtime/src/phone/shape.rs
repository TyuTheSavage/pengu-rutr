//! How PengVIn's windows lie on the phone upright and on its side, and the pen that draws them in
//! one unit for both.

use pengvin_mod::overlay::Overlay;

use super::{Icon, SCREEN};

/// Where things are, in units: a pixel of the upright screen's width, the same both ways when the
/// phone is on its side. Its picture is then drawn larger and shrunk to the screen, whose pixels are
/// not square.
#[derive(Debug, PartialEq)]
pub(super) struct Shape {
    pub size: (f32, f32),
    /// The pixels of a unit.
    pub scale: f32,
    /// How high something as wide as a unit is, for it to look square on the phone.
    pub square: f32,
    /// The window's left, top, width and height.
    pub window: [f32; 4],
    /// From the window's top: its heading, the first rows of apps and of pictures, the first list
    /// row.
    pub heading: f32,
    pub first_app: f32,
    pub first_picture: f32,
    pub first_row: f32,
    pub columns: usize,
    /// How far apart the columns, the rows of apps and those of pictures are.
    pub column: f32,
    pub app_row: f32,
    pub picture_row: f32,
    /// The rows of apps, of pictures and of a long list that show at once.
    pub app_rows: usize,
    pub picture_rows: usize,
    pub list_rows: usize,
    /// A small background, in pixels.
    pub picture: (u32, u32),
}

/// The window is the upper two thirds of the screen.
pub(super) static UPRIGHT: Shape = Shape {
    size: (SCREEN.0 as f32, SCREEN.1 as f32),
    scale: 1.0,
    square: SCREEN.1 as f32 / SIDE.size.0,
    window: [12.0, 12.0, 488.0, 664.0],
    heading: 54.0,
    first_app: 170.0,
    first_picture: 226.0,
    first_row: 100.0,
    columns: 3,
    column: 150.0,
    app_row: 174.0,
    picture_row: 250.0,
    app_rows: 3,
    picture_rows: 2,
    list_rows: 10,
    picture: (128, 216),
};

/// The window has the home on both sides of it.
pub(super) static SIDE: Shape = Shape {
    size: (896.0, 512.0),
    scale: 1.5,
    square: 1.0,
    window: [100.0, 14.0, 696.0, 484.0],
    heading: 44.0,
    first_app: 138.0,
    first_picture: 150.0,
    first_row: 78.0,
    columns: 4,
    column: 160.0,
    app_row: 164.0,
    picture_row: 108.0,
    app_rows: 2,
    picture_rows: 3,
    list_rows: 7,
    picture: (210, 120),
};

impl Shape {
    /// The picture's size, in pixels.
    pub(super) fn pixels(&self) -> (u32, u32) {
        let pixels = |units: f32| (units * self.scale).round() as u32;
        (pixels(self.size.0), pixels(self.size.1))
    }

    /// The window's size, in pixels.
    pub(super) fn window_pixels(&self) -> (u32, u32) {
        let pixels = |units: f32| (units * self.scale).round() as u32;
        (pixels(self.window[2]), pixels(self.window[3]))
    }

    /// The window's middle across, and its foot.
    pub(super) fn middle(&self) -> f32 {
        self.window[0] + self.window[2] / 2.0
    }

    pub(super) fn foot(&self) -> f32 {
        self.window[1] + self.window[3]
    }

    /// What is `down` from the window's top.
    pub(super) fn down(&self, down: f32) -> f32 {
        self.window[1] + down
    }

    /// The middle of column `i % columns`.
    pub(super) fn column(&self, i: usize) -> f32 {
        let from = (i % self.columns) as f32 - (self.columns - 1) as f32 / 2.0;
        self.middle() + from * self.column
    }
}

/// Draws in the units of a [`Shape`].
pub(super) struct Pen<'a> {
    pub shape: &'static Shape,
    on: &'a Overlay,
}

impl<'a> Pen<'a> {
    pub(super) fn new(shape: &'static Shape, on: &'a Overlay) -> Self {
        Self { shape, on }
    }

    /// The scale of text of a `size` in the upright screen's heights.
    pub(super) fn text_scale(&self, size: f32) -> f32 {
        let pixels = size * UPRIGHT.size.1 * self.shape.scale;
        self.on.text_scale(pixels / self.on.height)
    }

    pub(super) fn measure(&self, text: &str, scale: f32) -> (f32, f32) {
        let (width, height) = self.on.measure(text, scale);
        (width / self.shape.scale, height / self.shape.scale)
    }

    pub(super) fn text(&self, x: f32, y: f32, text: &str, scale: f32, ink: [f32; 4], align: i32) {
        let k = self.shape.scale;
        self.on.text(x * k, y * k, text, scale, ink, align);
    }

    pub(super) fn rect(&self, x: f32, y: f32, w: f32, h: f32, ink: [f32; 4], corner: f32) {
        let k = self.shape.scale;
        self.on.rect(x * k, y * k, w * k, h * k, ink, corner * k);
    }

    pub(super) fn outline(&self, [x, y, w, h]: [f32; 4], ink: [f32; 4], corner: f32, thick: f32) {
        let k = self.shape.scale;
        let (x, y, w, h) = (x * k, y * k, w * k, h * k);
        self.on.outline(x, y, w, h, ink, corner * k, thick * k);
    }

    pub(super) fn circle(&self, x: f32, y: f32, radius: f32, ink: [f32; 4], thick: f32) {
        let k = self.shape.scale;
        self.on.circle(x * k, y * k, radius * k, ink, thick * k);
    }

    pub(super) fn triangle(&self, corners: [(f32, f32); 3], ink: [f32; 4]) {
        let k = self.shape.scale;
        let [(x0, y0), (x1, y1), (x2, y2)] = corners.map(|(x, y)| (x * k, y * k));
        self.on.triangle(x0, y0, x1, y1, x2, y2, ink);
    }

    /// A shade from the top down, `ink` at the top and nothing at `height`.
    pub(super) fn fall(&self, height: f32, ink: [f32; 4]) {
        let none = [ink[0], ink[1], ink[2], 0.0];
        let width = self.on.width;
        let height = height * self.shape.scale;
        self.on
            .rect_gradient(0.0, 0.0, width, height, &[ink, ink, none, none]);
    }

    /// `icon` in the box of `width` by `height` round (`x`, `y`); whether it could be drawn.
    pub(super) fn image(
        &self,
        icon: &Icon,
        (x, y): (f32, f32),
        (width, height): (f32, f32),
    ) -> bool {
        let k = self.shape.scale;
        let white = [1.0; 4];
        self.on
            .canvas_create(icon.width, icon.height)
            .is_some_and(|id| {
                let (left, top) = (x - width / 2.0, y - height / 2.0);
                self.on.canvas_update(id, &icon.rgba, icon.width * 4)
                    && self
                        .on
                        .canvas_draw(id, left * k, top * k, width * k, height * k, white)
            })
    }
}
