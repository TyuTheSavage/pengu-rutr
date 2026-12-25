//! The studio's own pointer. While the studio owns input the title's cursor is unusable (larp recentres or
//! clips it for mouse look), so the studio reads raw mouse motion and keeps its own position in canvas pixels.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
    Middle,
}

/// What the UI gets for one frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointerFrame {
    pub pos: Option<(f32, f32)>,
    pub click: bool,
    pub right_click: bool,
    pub middle_click: bool,
    /// Held state (level, not edge): true from the press until the release. Cleared by `deactivate`,
    /// `release_all` and by any release, even one that arrives while the pointer is deactivated.
    pub left_down: bool,
    pub right_down: bool,
    pub middle_down: bool,
    pub wheel: f32,
    pub typed: String,
}

pub struct Pointer {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    /// Last relative position seen while the canvas was non-empty (survives a 0x0 minimised backbuffer).
    rel: (f32, f32),
    /// Canvas pixels per raw mouse count.
    pub speed: f32,
    click: bool,
    right: bool,
    middle: bool,
    held: [bool; 3],
    wheel: f32,
    typed: String,
    active: bool,
}

impl Pointer {
    pub fn new(w: u32, h: u32) -> Pointer {
        Pointer { x: w as f32 / 2.0, y: h as f32 / 2.0, w: w as f32, h: h as f32, rel: (0.5, 0.5), speed: 1.0, click: false, right: false, middle: false, held: [false; 3], wheel: 0.0, typed: String::new(), active: false }
    }

    /// The studio opened: the pointer starts in the middle and the UI sees it.
    pub fn activate(&mut self) {
        self.x = self.w / 2.0;
        self.y = self.h / 2.0;
        self.active = true;
        self.click = false;
        self.right = false;
        self.middle = false;
        self.held = [false; 3];
        self.wheel = 0.0;
        self.typed.clear();
    }

    pub fn deactivate(&mut self) {
        self.active = false;
        self.held = [false; 3];
    }

    /// The window lost focus (or capture): no button can be considered held any more, so no drag sticks.
    pub fn release_all(&mut self) {
        self.held = [false; 3];
    }

    /// The backbuffer changed size: the pointer keeps its relative position.
    pub fn resize(&mut self, w: u32, h: u32) {
        let (nw, nh) = (w as f32, h as f32);
        if self.w > 0.0 && self.h > 0.0 {
            self.rel = (self.x / self.w, self.y / self.h);
        }
        self.x = self.rel.0 * nw;
        self.y = self.rel.1 * nh;
        self.w = nw;
        self.h = nh;
    }

    /// Puts the pointer where the system cursor is: `fx`, `fy` are its place in the window, 0..=1 (owner 2026-12-10:
    /// the drawn pointer drifted apart from the desktop cursor when it was moved by summed deltas).
    /// The canvas size in pixels (the frame the menu is drawn on).
    pub fn size(&self) -> (f32, f32) {
        (self.w, self.h)
    }

    pub fn place(&mut self, fx: f32, fy: f32) {
        if !self.active || !fx.is_finite() || !fy.is_finite() {
            return;
        }
        self.x = (fx * self.w).clamp(0.0, (self.w - 1.0).max(0.0));
        self.y = (fy * self.h).clamp(0.0, (self.h - 1.0).max(0.0));
    }

    pub fn motion(&mut self, dx: i32, dy: i32) {
        if !self.active {
            return;
        }
        let (nx, ny) = (self.x + dx as f32 * self.speed, self.y + dy as f32 * self.speed);
        if nx.is_finite() && ny.is_finite() {
            self.x = nx.clamp(0.0, (self.w - 1.0).max(0.0));
            self.y = ny.clamp(0.0, (self.h - 1.0).max(0.0));
        }
    }

    pub fn button(&mut self, b: Button, down: bool) {
        let i = match b {
            Button::Left => 0,
            Button::Right => 1,
            Button::Middle => 2,
        };
        if !down {
            // a release always clears the held state, even while deactivated
            self.held[i] = false;
        }
        if !self.active || !down {
            return;
        }
        self.held[i] = true;
        match b {
            Button::Left => self.click = true,
            Button::Right => self.right = true,
            Button::Middle => self.middle = true,
        }
    }

    pub fn wheel(&mut self, notches: f32) {
        if self.active {
            self.wheel += notches;
        }
    }

    pub fn typed(&mut self, c: char) {
        if self.active && !c.is_control() && self.typed.chars().count() < 32 {
            self.typed.push(c);
        }
    }

    pub fn position(&self) -> (f32, f32) {
        (self.x, self.y)
    }

    /// Takes the events of this frame (edge-triggered clicks fire once).
    pub fn drain(&mut self) -> PointerFrame {
        let f = PointerFrame {
            pos: self.active.then_some((self.x, self.y)),
            click: std::mem::take(&mut self.click),
            right_click: std::mem::take(&mut self.right),
            middle_click: std::mem::take(&mut self.middle),
            left_down: self.active && self.held[0],
            right_down: self.active && self.held[1],
            middle_down: self.active && self.held[2],
            wheel: std::mem::take(&mut self.wheel),
            typed: std::mem::take(&mut self.typed),
        };
        f
    }
}
