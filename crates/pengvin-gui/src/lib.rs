pub mod controller;
pub mod locale;
#[cfg(interpreted)]
mod interface;
pub mod navigation;
pub mod window;
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};

#[allow(clippy::all, clippy::todo)]
mod ui {
    #[cfg(interpreted)]
    include!(concat!(env!("OUT_DIR"), "/interface.rs"));
    #[cfg(not(interpreted))]
    slint::include_modules!();
}

pub use slint;
pub use ui::*;

pub const ICON: &[u8] = include_bytes!("../assets/icon-256.png");
pub const ICON_LARGE: &[u8] = include_bytes!("../assets/icon-512.png");
pub const TITLE_ICON: &[u8] = include_bytes!("../assets/title-256.png");
pub const TITLE_ICON_LARGE: &[u8] = include_bytes!("../assets/title-512.png");

pub fn pick_folder(title: &str) -> Option<PathBuf> {
    let _suspended = controller::NativeDialog::suspend();
    rfd::FileDialog::new().set_title(title).pick_folder()
}

pub fn pick_file(title: &str) -> Option<PathBuf> {
    let _suspended = controller::NativeDialog::suspend();
    rfd::FileDialog::new().set_title(title).pick_file()
}

pub fn pick_files(title: &str, kinds: &str, extensions: &[&str]) -> Vec<PathBuf> {
    let _suspended = controller::NativeDialog::suspend();
    rfd::FileDialog::new().set_title(title).add_filter(kinds, extensions).pick_files().unwrap_or_default()
}

pub fn pick_save_file(title: &str, name: &str) -> Option<PathBuf> {
    let _suspended = controller::NativeDialog::suspend();
    rfd::FileDialog::new().set_title(title).set_file_name(name).save_file()
}

struct Platform {
    surface: Rc<MinimalSoftwareWindow>,
    clipboard: Rc<RefCell<String>>,
    started: std::time::Instant,
    // Time a test skipped ahead: timers and animations see it as passed.
    skipped: Rc<Cell<std::time::Duration>>,
}

impl slint::platform::Platform for Platform {
    fn create_window_adapter(&self) -> Result<Rc<dyn slint::platform::WindowAdapter>, slint::PlatformError> {
        Ok(self.surface.clone())
    }

    fn duration_since_start(&self) -> std::time::Duration {
        self.started.elapsed() + self.skipped.get()
    }

    fn set_clipboard_text(&self, text: &str, clipboard: slint::platform::Clipboard) {
        if clipboard == slint::platform::Clipboard::DefaultClipboard {
            *self.clipboard.borrow_mut() = text.to_owned();
        }
    }

    fn clipboard_text(&self, clipboard: slint::platform::Clipboard) -> Option<String> {
        (clipboard == slint::platform::Clipboard::DefaultClipboard).then(|| self.clipboard.borrow().clone())
    }
}

pub struct Offscreen {
    surface: Rc<MinimalSoftwareWindow>,
    clipboard: Rc<RefCell<String>>,
    skipped: Rc<Cell<std::time::Duration>>,
    width: Cell<u32>,
    height: Cell<u32>,
}

impl Offscreen {
    pub fn new(width: u32, height: u32) -> Result<Self, slint::PlatformError> {
        let surface = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
        let clipboard = Rc::new(RefCell::new(String::new()));
        let skipped = Rc::new(Cell::new(std::time::Duration::ZERO));
        let platform = Platform { surface: surface.clone(), clipboard: clipboard.clone(), started: std::time::Instant::now(), skipped: skipped.clone() };
        slint::platform::set_platform(Box::new(platform)).map_err(|error| slint::PlatformError::Other(error.to_string()))?;
        surface.set_size(slint::PhysicalSize::new(width, height));
        Ok(Self { surface, clipboard, skipped, width: Cell::new(width), height: Cell::new(height) })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width.get(), self.height.get())
    }

    pub fn resize(&self, width: u32, height: u32) {
        self.surface.set_size(slint::PhysicalSize::new(width, height));
        self.width.set(width);
        self.height.set(height);
    }

    /// What the window last put on the clipboard: an offscreen window keeps its own.
    pub fn clipboard(&self) -> String {
        self.clipboard.borrow().clone()
    }

    /// The window as it shows now, row by row, after running due timers and animations.
    pub fn frame(&self) -> Vec<slint::Rgb8Pixel> {
        slint::platform::update_timers_and_animations();
        let mut pixels = vec![slint::Rgb8Pixel::default(); (self.width.get() * self.height.get()) as usize];
        self.surface.request_redraw();
        self.surface.draw_if_needed(|renderer| {
            renderer.render(&mut pixels, self.width.get() as usize);
        });
        pixels
    }

    /// Moves the clock timers and animations read forward by `duration` at once, and runs what came due.
    pub fn advance(&self, duration: std::time::Duration) {
        self.skipped.set(self.skipped.get() + duration);
        slint::platform::update_timers_and_animations();
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let pixels = self.frame();
        let bytes: Vec<u8> = pixels.iter().flat_map(|pixel| [pixel.r, pixel.g, pixel.b]).collect();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut encoder = png::Encoder::new(file, self.width.get(), self.height.get());
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .and_then(|mut writer| writer.write_image_data(&bytes))
            .map_err(std::io::Error::other)
    }
}
