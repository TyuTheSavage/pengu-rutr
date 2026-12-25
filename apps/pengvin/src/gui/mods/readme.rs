//! A mod's own README on the Mods page: where it is, and its Markdown as blocks the page lays out.
//! It is written by whoever made the mod, so nothing in it is fetched, its pictures are read only
//! from its own folder, and what can't be shown is left as text. The pictures in `images/` beside
//! it are shown with it.
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Cursor, Read};
use std::os::fd::AsFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use image::{ImageReader, Limits};
use pengvin_gui::slint::{Image, ModelRc, Rgba8Pixel, SharedPixelBuffer, StyledText, VecModel};
use pengvin_gui::{BlockKind, ReadmeBlock};
use pengvin_runtime::mods::{self, ModFile};
use pulldown_cmark::{BlockQuoteKind, Event, Options, Parser, Tag, TagEnd};
use rustix::fs::{Mode, OFlags, ResolveFlags, openat2};

use super::{library, s};

/// A longer README shows its start.
const MAX_TEXT: u64 = 128 << 10;
const MAX_BLOCKS: usize = 500;
/// Characters in one block, so a file that is one long line still lays out at once.
const MAX_BLOCK: usize = 8_000;
/// Lists or quotes inside one another, and a table's columns, that the page has the width for.
const MAX_DEPTH: usize = 6;
const MAX_COLUMNS: usize = 12;
/// Characters of one HTML tag; a longer one is text.
const MAX_TAG: usize = 2_000;
const MAX_PICTURES: usize = 16;
/// The folder beside a README with the mod's own pictures, and how many of its files are tried.
const IMAGES: &str = "images";
const MAX_GALLERY: usize = 6;
const MAX_PICTURE: u64 = 8 << 20;
const MAX_SIDE: u32 = 8192;
const MAX_DECODED: u64 = 128 << 20;
/// A picture is kept no larger than the page can show it.
const SHOWN_SIDE: u32 = 1600;
/// Slint's placeholder for an argument in Markdown: alone in a text it is an error.
const PLACEHOLDER: char = '\u{e541}';

const PAD: char = '\u{a0}';

pub(super) type Picture = SharedPixelBuffer<Rgba8Pixel>;

/// What tells one version of a README from the next.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Stamp {
    modified: Option<SystemTime>,
    len: u64,
}

pub(super) struct Block {
    kind: BlockKind,
    /// A heading's level, or how many lists a block is in beside its own.
    level: usize,
    quote: usize,
    /// A table's heading row.
    head: bool,
    centred: bool,
    /// A list item's bullet or number, on its first block only.
    mark: String,
    /// Markdown of the inline styles only; a code block's own text.
    text: String,
    cells: Vec<String>,
    picture: Option<Picture>,
    size: Size,
    /// What it says without its styles; a picture's description.
    plain: String,
}

/// How large a picture's HTML tag asks for it to be: pixels, or a share of the page.
#[derive(Clone, Debug, Default, PartialEq)]
struct Size {
    width: Option<String>,
    height: Option<String>,
}

impl Size {
    fn share(&self) -> Option<f32> {
        let share = self.width.as_deref()?.trim().strip_suffix('%')?.parse::<f32>().ok()?;
        (share > 0.0).then_some(share.min(100.0) / 100.0)
    }

    /// Its width in pixels: the one asked for, the one that goes with the height, or its own.
    fn width(&self, picture: &Picture) -> f32 {
        let pixels = |side: &Option<String>| {
            let side = side.as_deref()?.trim();
            let side = side.strip_suffix("px").unwrap_or(side).parse::<f32>().ok()?;
            (side >= 1.0).then_some(side.min(MAX_SIDE as f32))
        };
        let (width, height) = (picture.width() as f32, picture.height() as f32);
        pixels(&self.width)
            .or_else(|| Some(pixels(&self.height)? * width / height))
            .unwrap_or(width)
    }
}

impl Block {
    pub(super) fn row(self) -> ReadmeBlock {
        let styled = |text: &str| {
            StyledText::from_markdown(text).unwrap_or_else(|_| StyledText::from_plain_text(text))
        };
        let code = self.kind == BlockKind::Code;
        ReadmeBlock {
            kind: self.kind,
            level: i32::try_from(self.level).unwrap_or(i32::MAX),
            quote: i32::try_from(self.quote).unwrap_or(i32::MAX),
            head: self.head,
            centred: self.centred,
            mark: s(self.mark),
            text: if code {
                StyledText::default()
            } else {
                styled(&self.text)
            },
            plain: s(if code { self.text } else { self.plain }),
            cells: ModelRc::new(VecModel::from(
                self.cells
                    .iter()
                    .map(|cell| styled(cell))
                    .collect::<Vec<_>>(),
            )),
            width: self.picture.as_ref().map_or(0.0, |picture| self.size.width(picture)),
            share: self.size.share().unwrap_or_default(),
            picture: self.picture.map(Image::from_rgba8).unwrap_or_default(),
        }
    }

    /// The README's own title, which the page already shows above it.
    pub(super) fn titles(&self, title: &str) -> bool {
        self.kind == BlockKind::Heading && self.level == 1 && self.plain.eq_ignore_ascii_case(title)
    }
}

/// Where a mod keeps its README: a package in its own folder; any other library in the data folder
/// the host gives it, if no other mod shares that folder, or beside itself under its own name.
pub(super) fn find(root: &Path, item: &ModFile) -> Option<PathBuf> {
    let folder = item.path.parent()?;
    if item.packaged {
        return named(folder, "README.md");
    }
    let library = if library::disabled(&item.path) {
        library::other_name(&item.path, false).ok()?
    } else {
        item.path.clone()
    };
    let stem = library.file_stem()?.to_str()?;
    mods::data_dir(root, &library)
        .filter(|data| data.file_name() == Some(OsStr::new(stem)))
        .and_then(|data| named(&data, "README.md"))
        .or_else(|| named(folder, &format!("{stem}.md")))
}

/// The file called `name` in `folder`, in any case; the exact name first.
pub(super) fn named(folder: &Path, name: &str) -> Option<PathBuf> {
    let mut found: Vec<_> = fs::read_dir(folder)
        .ok()?
        .filter_map(|entry| Some(entry.ok()?.file_name()))
        .filter(|file| {
            file.to_str()
                .is_some_and(|file| file.eq_ignore_ascii_case(name))
        })
        .collect();
    found.sort_by_key(|file| (file != name, file.clone()));
    found.first().map(|file| folder.join(file))
}

pub(super) type Pictures = &'static [(&'static str, &'static [u8])];

pub(super) enum Text {
    File(PathBuf),
    Inline(&'static str, Pictures),
}

impl Text {
    pub(super) fn read(self, known: Option<&Stamp>, gallery: bool) -> Option<(Stamp, Vec<Block>, Vec<Picture>)> {
        match self {
            Text::File(path) => read(&path, known, gallery),
            Text::Inline(text, pictures) => known.is_none().then(|| {
                let blocks = parse(text, &mut |dest| {
                    pictures
                        .iter()
                        .find(|(name, _)| *name == dest)
                        .and_then(|(_, bytes)| decode_picture(bytes))
                });
                (Stamp::default(), blocks, Vec::new())
            }),
        }
    }
}

/// The README at `path` and, when `gallery`, the pictures in `images/` beside it; `None` when it
/// can't be read or is the one in `known`.
pub(super) fn read(path: &Path, known: Option<&Stamp>, gallery: bool) -> Option<(Stamp, Vec<Block>, Vec<Picture>)> {
    let folder = File::options()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path.parent()?)
        .ok()?;
    let file = beneath(&folder, Path::new(path.file_name()?)).ok()?;
    let info = file.metadata().ok()?;
    let stamp = Stamp {
        modified: info.modified().ok(),
        len: info.len(),
    };
    if known == Some(&stamp) {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_TEXT).read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let mut left = MAX_PICTURES;
    let blocks = parse(text.trim_start_matches('\u{feff}'), &mut |dest| {
        left = left.checked_sub(1)?;
        picture(&folder, dest)
    });
    let pictures = if gallery { self::gallery(&folder, path.parent()?) } else { Vec::new() };
    Some((stamp, blocks, pictures))
}

/// The PNG and JPEG files in `images/` in `dir`, open as `folder`, by name. Only the first
/// [`MAX_GALLERY`] are tried; one that can't be read is left out.
fn gallery(folder: &File, dir: &Path) -> Vec<Picture> {
    let Ok(listed) = fs::read_dir(dir.join(IMAGES)) else { return Vec::new() };
    let mut names: Vec<String> = listed
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| {
            let extension = Path::new(name).extension().and_then(OsStr::to_str).unwrap_or_default();
            ["png", "jpg", "jpeg"].iter().any(|kind| extension.eq_ignore_ascii_case(kind))
        })
        .collect();
    names.sort();
    names.truncate(MAX_GALLERY);
    names.iter().filter_map(|name| picture_at(folder, &Path::new(IMAGES).join(name))).collect()
}

/// Opens a regular file inside `folder`. The kernel refuses a path that leaves it: an absolute one,
/// `..` or a link.
fn beneath(folder: &File, path: &Path) -> io::Result<File> {
    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
    let file = File::from(openat2(
        folder.as_fd(),
        path,
        flags,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_MAGICLINKS,
    )?);
    if !file.metadata()?.is_file() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    Ok(file)
}

fn decode_picture(bytes: &[u8]) -> Option<Picture> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(MAX_DECODED);
    reader.limits(limits);
    let mut image = reader.decode().ok()?;
    if image.width().max(image.height()) > SHOWN_SIDE {
        image = image.thumbnail(SHOWN_SIDE, SHOWN_SIDE);
    }
    let image = image.into_rgba8();
    Some(Picture::clone_from_slice(
        image.as_raw(),
        image.width(),
        image.height(),
    ))
}

/// The picture a README names, if it is a PNG or JPEG in the README's own folder. An address on the
/// web is only ever looked up as a path there.
fn picture(folder: &File, dest: &str) -> Option<Picture> {
    let path = decoded(dest.split(['?', '#']).next()?)?;
    picture_at(folder, Path::new(&path))
}

/// The picture at `path` inside `folder`.
fn picture_at(folder: &File, path: &Path) -> Option<Picture> {
    let file = beneath(folder, path)
        .ok()
        .filter(|file| file.metadata().is_ok_and(|info| info.len() <= MAX_PICTURE))?;
    let mut bytes = Vec::new();
    file.take(MAX_PICTURE).read_to_end(&mut bytes).ok()?;
    decode_picture(&bytes)
}

/// `%20` and the like in a path.
fn decoded(path: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(path.len());
    let mut rest = path.as_bytes();
    while let Some((&byte, after)) = rest.split_first() {
        let hex = after
            .get(..2)
            .filter(|_| byte == b'%')
            .and_then(|hex| u8::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok());
        bytes.push(hex.unwrap_or(byte));
        rest = if hex.is_some() { &after[2..] } else { after };
    }
    String::from_utf8(bytes).ok()
}

/// A link the page opens in the browser; any other target stays text.
pub(super) fn web(link: &str) -> bool {
    let scheme = link.split_once("://").map(|(scheme, _)| scheme);
    scheme.is_some_and(|scheme| {
        scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("http")
    }) && !link
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || "<>\\".contains(c))
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Style {
    strong: bool,
    emphasis: bool,
    strike: bool,
    link: Option<String>,
    code: bool,
}

#[derive(Clone, PartialEq)]
enum Mark {
    Strong,
    Emphasis,
    Strike,
    Link(String),
}

impl Style {
    /// The styles as Markdown nests them. A link is innermost: Slint gives its address to the first
    /// style that ends inside it.
    fn marks(&self) -> Vec<Mark> {
        let on = |on: bool, mark: Mark| on.then_some(mark);
        [
            on(self.strong, Mark::Strong),
            on(self.emphasis, Mark::Emphasis),
            on(self.strike, Mark::Strike),
            self.link.clone().map(Mark::Link),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

struct Span {
    text: String,
    style: Style,
}

/// The spans as the Markdown Slint reads. Styles that would not read back, such as two that touch
/// inside a word, are dropped for that block.
fn markdown(spans: &[Span]) -> String {
    let plain: String = spans.iter().map(|span| span.text.as_str()).collect();
    ['*', '_']
        .into_iter()
        .map(|emphasis| styled(spans, emphasis))
        .find(|text| read_back(text) == plain)
        .unwrap_or_else(|| escaped(&plain))
}

fn styled(spans: &[Span], emphasis: char) -> String {
    let mut out = String::new();
    let mut open: Vec<Mark> = Vec::new();
    // Spaces sit outside the marks, which must touch the text they style.
    let mut gap = String::new();
    let blank = |c: char| c == ' ' || c == '\n';
    for span in spans {
        let (lead, body, trail) = if span.style.code {
            ("", span.text.as_str(), "")
        } else {
            let body = span.text.trim_matches(blank);
            let start = span.text.len() - span.text.trim_start_matches(blank).len();
            (
                &span.text[..start],
                body,
                &span.text[(start + body.len()).min(span.text.len())..],
            )
        };
        if body.is_empty() {
            gap.push_str(lead);
            continue;
        }
        let want = span.style.marks();
        let kept = open.iter().zip(&want).take_while(|(a, b)| a == b).count();
        for mark in open.drain(kept..).rev() {
            out.push_str(&close(&mark, emphasis));
        }
        out.push_str(&escaped(&gap));
        out.push_str(&escaped(lead));
        for mark in &want[kept..] {
            match mark {
                Mark::Link(_) => out.push('['),
                mark => out.push_str(&close(mark, emphasis)),
            }
        }
        open = want;
        if span.style.code {
            out.push_str(&fenced(body))
        } else {
            out.push_str(&escaped(body))
        }
        gap = trail.to_owned();
    }
    for mark in open.iter().rev() {
        out.push_str(&close(mark, emphasis));
    }
    out
}

fn close(mark: &Mark, emphasis: char) -> String {
    match mark {
        Mark::Strong => "**".into(),
        Mark::Emphasis => emphasis.into(),
        Mark::Strike => "~~".into(),
        Mark::Link(to) => format!("](<{}>)", to.replace('&', "&amp;")),
    }
}

fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if c.is_ascii_punctuation() || c == '\n' {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Code between spaces that don't break: Slint's frame is as tight as the text in it.
fn fenced(code: &str) -> String {
    let longest = code.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let fence = "`".repeat(longest + 1);
    format!("{fence}{PAD}{code}{PAD}{fence}")
}

/// The text a reader of `markdown` shows.
fn read_back(markdown: &str) -> String {
    let mut out = String::new();
    for event in Parser::new_ext(markdown, Options::ENABLE_STRIKETHROUGH) {
        match event {
            Event::Text(text) | Event::InlineHtml(text) | Event::Html(text) => out.push_str(&text),
            Event::Code(text) => {
                let code = text.strip_prefix(PAD).and_then(|text| text.strip_suffix(PAD));
                out.push_str(code.unwrap_or(&text));
            }
            Event::SoftBreak | Event::HardBreak => out.push('\n'),
            _ => {}
        }
    }
    out
}

/// The README's Markdown as blocks. `picture` reads a picture by the target the README gives.
fn parse(text: &str, picture: &mut dyn FnMut(&str) -> Option<Picture>) -> Vec<Block> {
    let options = Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TABLES
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_GFM;
    let mut page = Page {
        picture,
        blocks: Vec::new(),
        spans: Vec::new(),
        strong: 0,
        emphasis: 0,
        strike: 0,
        code: 0,
        links: Vec::new(),
        heading: 0,
        quote: 0,
        lists: Vec::new(),
        mark: String::new(),
        listing: None,
        html: String::new(),
        cells: None,
        pictures: Vec::new(),
        centred: false,
        boxes: Vec::new(),
    };
    for event in Parser::new_ext(text, options) {
        if page.blocks.len() >= MAX_BLOCKS {
            break;
        }
        page.event(event);
    }
    page.flush();
    page.blocks.truncate(MAX_BLOCKS);
    page.blocks
}

struct Page<'a> {
    picture: &'a mut dyn FnMut(&str) -> Option<Picture>,
    blocks: Vec<Block>,
    spans: Vec<Span>,
    strong: usize,
    emphasis: usize,
    strike: usize,
    code: usize,
    links: Vec<Option<String>>,
    heading: usize,
    quote: usize,
    /// The number of the next item, in a numbered list.
    lists: Vec<Option<u64>>,
    mark: String,
    /// The text of the code block being read.
    listing: Option<String>,
    /// An HTML block as read so far.
    html: String,
    /// The cells of the table row being read.
    cells: Option<Vec<String>>,
    /// The pictures being read: the target and the description so far.
    pictures: Vec<(String, String)>,
    /// An HTML paragraph or heading that asks to be centred, and whether each box around it is.
    centred: bool,
    boxes: Vec<bool>,
}

impl Page<'_> {
    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) => self.text(&text),
            Event::Code(text) => {
                self.code += 1;
                self.text(&text);
                self.code -= 1;
            }
            Event::SoftBreak => self.text(" "),
            Event::HardBreak => self.line(),
            Event::Html(html) => self.html.push_str(&html),
            Event::InlineHtml(html) => self.html(&html),
            Event::Rule => self.rule(),
            Event::TaskListMarker(done) => self.text(if done { "[x] " } else { "[ ] " }),
            _ => {}
        }
    }

    fn start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Heading { level, .. } => {
                self.flush();
                self.heading = level as usize;
                self.strong += 1;
            }
            Tag::BlockQuote(kind) => {
                self.flush();
                self.quote += 1;
                let label = match kind {
                    None => return,
                    Some(BlockQuoteKind::Note) => "Note",
                    Some(BlockQuoteKind::Tip) => "Tip",
                    Some(BlockQuoteKind::Important) => "Important",
                    Some(BlockQuoteKind::Warning) => "Warning",
                    Some(BlockQuoteKind::Caution) => "Caution",
                };
                self.strong += 1;
                self.text(label);
                self.flush();
                self.strong -= 1;
            }
            Tag::List(first) => {
                self.flush();
                self.lists.push(first);
            }
            Tag::Item => {
                self.flush();
                self.mark = match self.lists.last_mut() {
                    Some(Some(number)) => {
                        let mark = format!("{number}.");
                        *number = number.saturating_add(1);
                        mark
                    }
                    _ => "•".into(),
                };
            }
            Tag::CodeBlock(_) => {
                self.flush();
                self.listing = Some(String::new());
            }
            Tag::TableHead => {
                self.flush();
                self.cells = Some(Vec::new());
                self.strong += 1;
            }
            Tag::TableRow => {
                self.flush();
                self.cells = Some(Vec::new());
            }
            Tag::Emphasis => self.emphasis += 1,
            Tag::Strong => self.strong += 1,
            Tag::Strikethrough => self.strike += 1,
            Tag::Link { dest_url, .. } => self.link(&dest_url),
            Tag::Image { dest_url, .. } => {
                self.pictures.push((dest_url.into_string(), String::new()))
            }
            Tag::HtmlBlock => self.html.clear(),
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => {
                self.flush();
                self.plain();
            }
            TagEnd::Heading(_) => {
                self.flush();
                self.plain();
            }
            TagEnd::BlockQuote(_) => {
                self.flush();
                self.quote -= 1;
            }
            TagEnd::List(_) => {
                self.flush();
                self.lists.pop();
            }
            TagEnd::Item => {
                self.flush();
                self.mark.clear();
            }
            TagEnd::CodeBlock => {
                let text = self.listing.take().unwrap_or_default();
                let text: String = text.trim_end().chars().take(MAX_BLOCK).collect();
                if !text.is_empty() {
                    self.push(BlockKind::Code, self.lists.len(), |block| block.text = text);
                }
            }
            TagEnd::TableCell => {
                let (text, _) = self.inline();
                if let Some(cells) = self
                    .cells
                    .as_mut()
                    .filter(|cells| cells.len() < MAX_COLUMNS)
                {
                    cells.push(text);
                }
            }
            TagEnd::TableHead | TagEnd::TableRow => {
                let cells = self.cells.take().unwrap_or_default();
                let head = tag == TagEnd::TableHead;
                self.push(BlockKind::Row, self.lists.len(), |block| {
                    (block.head, block.cells) = (head, cells)
                });
                if head {
                    self.strong -= 1;
                }
            }
            TagEnd::Emphasis => self.emphasis = self.emphasis.saturating_sub(1),
            TagEnd::Strong => self.strong = self.strong.saturating_sub(1),
            TagEnd::Strikethrough => self.strike = self.strike.saturating_sub(1),
            TagEnd::Link => {
                self.links.pop();
            }
            TagEnd::Image => {
                if let Some((dest, words)) = self.pictures.pop() {
                    self.image(&dest, &words, Size::default());
                }
            }
            TagEnd::HtmlBlock => {
                let html = std::mem::take(&mut self.html);
                self.html(&html);
                self.flush();
                self.plain();
            }
            _ => {}
        }
    }

    /// Ends every inline style, also those an HTML tag began and never ended.
    fn plain(&mut self) {
        (
            self.strong,
            self.emphasis,
            self.strike,
            self.code,
            self.heading,
            self.centred,
        ) = (0, 0, 0, 0, 0, false);
        self.links.clear();
    }

    fn link(&mut self, to: &str) {
        self.links.push(web(to).then(|| to.to_owned()));
    }

    fn text(&mut self, text: &str) {
        if let Some((_, words)) = self.pictures.last_mut() {
            words.push_str(text);
            return;
        }
        if let Some(listing) = &mut self.listing {
            listing.push_str(text);
            return;
        }
        let mut text: String = text
            .chars()
            .map(|c| if c == '\t' || c == '\n' { ' ' } else { c })
            .filter(|c| !c.is_control() && *c != PLACEHOLDER)
            .collect();
        if self
            .spans
            .last()
            .is_none_or(|span| span.text.ends_with('\n'))
        {
            text.drain(..text.len() - text.trim_start_matches(' ').len());
        }
        let style = Style {
            strong: self.strong > 0,
            emphasis: self.emphasis > 0,
            strike: self.strike > 0,
            link: self.links.last().cloned().flatten(),
            code: self.code > 0,
        };
        match self.spans.last_mut() {
            _ if text.is_empty() => {}
            Some(span) if span.style == style => span.text.push_str(&text),
            _ => self.spans.push(Span { text, style }),
        }
    }

    fn line(&mut self) {
        let Some(span) = self.spans.last_mut() else {
            return;
        };
        if span.style.code {
            self.spans.push(Span {
                text: "\n".into(),
                style: Style::default(),
            });
        } else {
            span.text
                .truncate(span.text.trim_end_matches([' ', '\n']).len());
            span.text.push('\n');
        }
    }

    fn image(&mut self, dest: &str, words: &str, size: Size) {
        // A picture inside another's description, or in a table, is its own description.
        let shown = if self.pictures.is_empty() && self.cells.is_none() {
            (self.picture)(dest)
        } else {
            None
        };
        match shown {
            Some(picture) => {
                self.flush();
                self.push(BlockKind::Picture, self.lists.len(), |block| {
                    block.picture = Some(picture);
                    block.plain = words.into();
                    block.size = size;
                });
            }
            // One on the web opens there, unless it is a link of its own.
            None if self.pictures.is_empty() && self.links.is_empty() && web(dest) => {
                self.link(dest);
                self.text(if words.trim().is_empty() { "Picture" } else { words });
                self.links.pop();
            }
            None => self.text(words),
        }
    }

    fn rule(&mut self) {
        self.flush();
        self.push(BlockKind::Rule, 0, |_| {});
    }

    /// The text since the last block: as Markdown and as it reads.
    fn inline(&mut self) -> (String, String) {
        let mut spans = std::mem::take(&mut self.spans);
        if let Some(last) = spans.last_mut() {
            last.text
                .truncate(last.text.trim_end_matches([' ', '\n']).len());
        }
        let mut left = MAX_BLOCK;
        for span in &mut spans {
            let end = span
                .text
                .char_indices()
                .nth(left)
                .map_or(span.text.len(), |(at, _)| at);
            span.text.truncate(end);
            left -= span.text.chars().count();
        }
        let plain = spans
            .iter()
            .map(|span| span.text.as_str())
            .collect::<String>()
            .replace('\n', " ");
        (markdown(&spans), plain)
    }

    fn flush(&mut self) {
        let (text, plain) = self.inline();
        if plain.trim().is_empty() {
            return;
        }
        let (kind, level) = if self.heading > 0 {
            (BlockKind::Heading, self.heading)
        } else if self.lists.is_empty() && self.mark.is_empty() {
            (BlockKind::Paragraph, 0)
        } else {
            (BlockKind::Item, self.lists.len().saturating_sub(1))
        };
        let mark = std::mem::take(&mut self.mark);
        self.push(kind, level, |block| {
            (block.mark, block.text, block.plain) = (mark, text, plain)
        });
    }

    fn push(&mut self, kind: BlockKind, level: usize, fill: impl FnOnce(&mut Block)) {
        let mut block = Block {
            kind,
            level: level.min(MAX_DEPTH),
            quote: self.quote.min(MAX_DEPTH),
            head: false,
            centred: self.centred || self.boxes.last() == Some(&true),
            mark: String::new(),
            text: String::new(),
            cells: Vec::new(),
            picture: None,
            size: Size::default(),
            plain: String::new(),
        };
        fill(&mut block);
        self.blocks.push(block);
    }

    /// The tags READMEs use beside Markdown: pictures, headings, breaks and inline styles. Others
    /// are dropped and the text in them kept.
    fn html(&mut self, html: &str) {
        let mut rest = html;
        while let Some(at) = rest.find('<') {
            self.words(&rest[..at]);
            rest = &rest[at..];
            if let Some(comment) = rest.strip_prefix("<!--") {
                rest = comment.split_once("-->").map_or("", |(_, after)| after);
                continue;
            }
            let Some((tag, after)) = tag(rest) else {
                self.words("<");
                rest = &rest[1..];
                continue;
            };
            rest = after;
            if matches!(tag.name.as_str(), "script" | "style") && !tag.closes {
                let end = format!("</{}", tag.name);
                rest = rest
                    .to_ascii_lowercase()
                    .find(&end)
                    .map_or("", |at| &rest[at..]);
                continue;
            }
            self.tag(&tag);
        }
        self.words(rest);
    }

    /// Text between HTML tags: its line breaks and runs of spaces are one space.
    fn words(&mut self, text: &str) {
        let mut words = text.split_ascii_whitespace().collect::<Vec<_>>().join(" ");
        if text.starts_with(|c: char| c.is_ascii_whitespace()) {
            words.insert(0, ' ');
        }
        if words.len() > 1 && text.ends_with(|c: char| c.is_ascii_whitespace()) {
            words.push(' ');
        }
        let named = [
            ("&lt;", "<"),
            ("&gt;", ">"),
            ("&quot;", "\""),
            ("&#39;", "'"),
            ("&nbsp;", " "),
            ("&amp;", "&"),
        ];
        self.text(
            &named
                .iter()
                .fold(words, |words, (name, c)| words.replace(name, c)),
        );
    }

    fn tag(&mut self, tag: &Html<'_>) {
        let turn = |count: &mut usize| {
            *count = if tag.closes {
                count.saturating_sub(1)
            } else {
                *count + 1
            }
        };
        match tag.name.as_str() {
            "br" => self.line(),
            "hr" => self.rule(),
            "img" => {
                let words = tag.value("alt").unwrap_or_default();
                let size = Size { width: tag.value("width"), height: tag.value("height") };
                self.image(&tag.value("src").unwrap_or_default(), &words, size);
            }
            "b" | "strong" => turn(&mut self.strong),
            "i" | "em" => turn(&mut self.emphasis),
            "s" | "del" | "strike" => turn(&mut self.strike),
            "code" | "kbd" => turn(&mut self.code),
            "a" if tag.closes => {
                self.links.pop();
            }
            "a" => self.link(&tag.value("href").unwrap_or_default()),
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                self.flush();
                turn(&mut self.strong);
                self.heading = if tag.closes {
                    0
                } else {
                    usize::from(tag.name.as_bytes()[1] - b'0')
                };
                self.centred = tag.centres();
            }
            "p" => {
                self.flush();
                self.centred = tag.centres();
            }
            "div" | "center" => {
                self.flush();
                if tag.closes {
                    self.boxes.pop();
                } else {
                    let within = self.boxes.last() == Some(&true) && tag.value("align").is_none();
                    self.boxes.push(within || tag.centres());
                }
            }
            "li" => {
                self.flush();
                self.mark = if tag.closes {
                    String::new()
                } else {
                    "•".into()
                };
            }
            "td" | "th" => self.text(" "),
            "ul" | "ol" | "table" | "tr" | "details" | "summary"
            | "blockquote" | "pre" | "section" => self.flush(),
            _ => {}
        }
    }
}

struct Html<'a> {
    name: String,
    closes: bool,
    attributes: &'a str,
}

/// The tag `html` starts with, and what follows it.
fn tag(html: &str) -> Option<(Html<'_>, &str)> {
    let inner = html.strip_prefix('<')?;
    let closes = inner.starts_with('/');
    let inner = inner.strip_prefix('/').unwrap_or(inner);
    let name = inner
        .find(|c: char| !c.is_ascii_alphanumeric())
        .unwrap_or(inner.len());
    if !inner.starts_with(|c: char| c.is_ascii_alphabetic()) {
        return None;
    }
    let mut quote = None;
    let end = inner
        .char_indices()
        .take(MAX_TAG)
        .find_map(|(at, c)| match quote {
            Some(open) => {
                quote = (c != open).then_some(open);
                None
            }
            None if c == '>' => Some(at),
            None => {
                quote = (c == '"' || c == '\'').then_some(c);
                None
            }
        })?;
    Some((
        Html {
            name: inner[..name].to_ascii_lowercase(),
            closes,
            attributes: &inner[name..end],
        },
        &inner[end + 1..],
    ))
}

impl Html<'_> {
    fn centres(&self) -> bool {
        let align = self.value("align");
        !self.closes && align.map_or(self.name == "center", |align| align.eq_ignore_ascii_case("center"))
    }

    fn value(&self, name: &str) -> Option<String> {
        let mut rest = self.attributes.trim_start();
        while !rest.is_empty() {
            let end = rest
                .find(|c: char| c == '=' || c.is_ascii_whitespace())
                .unwrap_or(rest.len());
            let found = rest[..end].eq_ignore_ascii_case(name);
            rest = rest[end..].trim_start();
            let Some(after) = rest.strip_prefix('=') else {
                // An attribute without a value, or a stray character that names none.
                if end == 0 {
                    return None;
                }
                continue;
            };
            let after = after.trim_start();
            let quoted = after.chars().next().filter(|c| matches!(c, '"' | '\''));
            let (value, next) = match quoted {
                Some(quote) => after[1..].split_once(quote)?,
                None => after.split_at(
                    after
                        .find(|c: char| c.is_ascii_whitespace())
                        .unwrap_or(after.len()),
                ),
            };
            if found {
                return Some(value.replace("&amp;", "&"));
            }
            rest = next.trim_start();
        }
        None
    }
}
