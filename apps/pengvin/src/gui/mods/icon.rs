//! A mod's tile in the lists of the Mods page: the `icon.svg` or `icon.png` beside a package's
//! `mod.toml`, the one PengVIn keeps for a mod it builds, or else the mod's initial on a tint its
//! name picks.
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use pengvin_gui::slint::{Image, Rgba8Pixel, SharedPixelBuffer};

/// The files a package may keep its icon in, the first one there winning.
const FILES: [&str; 2] = ["icon.svg", "icon.png"];
const MAX_FILE: u64 = 1 << 20;
/// The longest icon a catalog may carry in its own text, which every catalog read downloads.
const MAX_CATALOG: usize = 64 << 10;
/// The widest and tallest PNG decoded: a package icon is shown at 40 pixels, Kerosene's banner is 1280 wide.
const MAX_SIDE: u32 = 2048;
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
/// As many as `Ink.tints` holds.
pub(super) const TINTS: u32 = 6;

/// An icon's file, read off the UI thread and decoded on it: a PNG, else an SVG.
#[derive(Clone)]
pub(super) struct Icon(Cow<'static, [u8]>);

thread_local! {
    /// The icons built into PengVIn, decoded once.
    static BUILT_IN: RefCell<HashMap<usize, Image>> = RefCell::default();
}

impl Icon {
    pub(super) const fn built_in(bytes: &'static [u8]) -> Self {
        Self(Cow::Borrowed(bytes))
    }

    /// The icon in the package folder `package`, unless it has none or it is too big.
    pub(super) fn find(package: &Path) -> Option<Self> {
        FILES.iter().find_map(|name| read(&package.join(name))).map(|bytes| Self(Cow::Owned(bytes)))
    }

    /// The SVG a catalog gives a mod as text, unless it gives none or one too long.
    pub(super) fn from_catalog(svg: &str) -> Option<Self> {
        (!svg.is_empty() && svg.len() <= MAX_CATALOG).then(|| Self(Cow::Owned(svg.as_bytes().to_vec())))
    }

    /// The picture, or nothing to show when it does not decode.
    pub(super) fn image(&self) -> Image {
        let Cow::Borrowed(bytes) = self.0 else { return decode(&self.0) };
        BUILT_IN.with_borrow_mut(|known| known.entry(bytes.as_ptr() as usize).or_insert_with(|| decode(bytes)).clone())
    }
}

/// A regular file of at most MAX_FILE bytes, and no link: a link could point anywhere, a device among them.
fn read(file: &Path) -> Option<Vec<u8>> {
    let file = File::options().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(file).ok()?;
    let info = file.metadata().ok()?;
    if !info.is_file() || info.len() > MAX_FILE {
        return None;
    }
    let mut bytes = Vec::new();
    (&file).read_to_end(&mut bytes).ok()?;
    Some(bytes)
}

fn decode(bytes: &[u8]) -> Image {
    if !bytes.starts_with(PNG) {
        return Image::load_from_svg_data(bytes).unwrap_or_default();
    }
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::Png);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    reader.limits(limits);
    let Ok(picture) = reader.decode() else { return Image::default() };
    let rgba = picture.into_rgba8();
    Image::from_rgba8(SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(rgba.as_raw(), rgba.width(), rgba.height()))
}

/// What a tile without a picture shows: the first letter or digit of `title`, as a capital.
pub(super) fn initial(title: &str) -> String {
    title.chars().find(|c| c.is_alphanumeric()).map(|c| c.to_uppercase().collect()).unwrap_or_default()
}

/// Which of `Ink.tints` a tile without a picture takes: always the same one for the same title.
pub(super) fn tint(title: &str) -> i32 {
    // FNV-1a: the same on every machine and in every release, unlike std's hasher.
    let hash = title.to_lowercase().bytes().fold(0x811c_9dc5_u32, |hash, byte| (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193));
    i32::try_from(hash % TINTS).unwrap_or(0)
}
