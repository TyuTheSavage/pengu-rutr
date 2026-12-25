//! Texture stores (`data/ttdb/**/*.ttpf`): one texture of a store, as pixels.
//!
//! A store starts with `RDS5`, its chunk count and, at +16, where its texture index is, in 256-byte
//! units; the chunk table is at +24. Entry `i` says where chunk `i` starts in the file and in the
//! store's own address space, and how it is packed; it runs to entry `i + 1` in both. The index is
//! `ETPF`, a count at +8, then from +16 that many 16-byte descriptions and their names' hashes. A
//! texture is a range of the address space: the tiled mips the console's GPU reads.
//!
//! The container's layout follows Kerosene's reader (MIT, ACDevkit and the Kerosene contributors)
//! and bcpack-rs (MIT OR Apache-2.0, Ahmet Dedeler), which take it from the SixNG format notes and
//! paryzius' ttpf-viewer.

use std::io::{self, Read};
use std::sync::OnceLock;

use crate::bcpack;
use crate::texture::{Desc, Dimension, Layout, Swizzle};

const HEAD: usize = 24;
const MOST_CHUNKS: usize = 1 << 22;
const MOST_TEXTURES: usize = 1 << 21;
const MOST_CHUNK: u64 = 64 << 20;
const MOST_SIDE: u32 = 4096;

/// Where a store's bytes are read.
pub trait Source {
    fn read_at(&self, at: u64, out: &mut [u8]) -> io::Result<()>;
}

impl Source for std::fs::File {
    fn read_at(&self, at: u64, out: &mut [u8]) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, out, at)
    }
}

impl Source for Vec<u8> {
    fn read_at(&self, at: u64, out: &mut [u8]) -> io::Result<()> {
        let from = usize::try_from(at).ok().and_then(|at| self.get(at..));
        let bytes = from.and_then(|b| b.get(..out.len()));
        out.copy_from_slice(bytes.ok_or(io::ErrorKind::UnexpectedEof)?);
        Ok(())
    }
}

#[derive(Debug)]
pub enum Error {
    Read(io::Error),
    /// The store is not as known, or damaged.
    Store(&'static str),
    /// The texture is of a kind that is not read.
    Unsupported(&'static str),
    /// Its DXGI format is not one that is read.
    Format(u32),
    Missing,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Read(why) => write!(f, "the texture store cannot be read: {why}"),
            Error::Store(what) => write!(f, "the texture store is not as known: {what}"),
            Error::Unsupported(what) => write!(f, "the texture is not one that is read: {what}"),
            Error::Format(format) => write!(f, "textures of DXGI format {format} are not read"),
            Error::Missing => f.write_str("the store has no such texture"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(why: io::Error) -> Self {
        Error::Read(why)
    }
}

/// A picture's rows, top first, as straight-alpha RGBA in the texture's own encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Chunk {
    file: u64,
    packed: u64,
    packing: u32,
    start: u64,
    end: u64,
}

#[derive(Clone, Copy)]
struct Texture {
    key: u64,
    words: [u32; 3],
}

/// How a texture's pixels are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Bc1,
    Bc2,
    Bc3,
    Bc7,
    Rgba,
    Bgra,
}

impl Format {
    /// The bytes of an element, and its texels a side.
    fn element(self) -> (u32, u32) {
        match self {
            Format::Bc1 => (8, 4),
            Format::Bc2 | Format::Bc3 | Format::Bc7 => (16, 4),
            Format::Rgba | Format::Bgra => (4, 1),
        }
    }
}

impl Texture {
    fn format(&self) -> Result<Format, Error> {
        Ok(match (self.words[1] & 0x3FF) >> 3 {
            27..=29 => Format::Rgba,
            70..=72 => Format::Bc1,
            73..=75 => Format::Bc2,
            76..=78 => Format::Bc3,
            87 | 90 | 91 => Format::Bgra,
            97..=99 => Format::Bc7,
            other => return Err(Error::Format(other)),
        })
    }

    fn size(&self) -> (u32, u32) {
        let side = |shift: u32| (self.words[0] >> shift & 0x3FFF) + 1;
        (side(0), side(14))
    }
}

/// A store, its tables read.
pub struct Store<S> {
    source: S,
    /// Those that hold something, by where they start.
    chunks: Vec<Chunk>,
    /// By key.
    textures: Vec<Texture>,
    tables: OnceLock<Result<bcpack::Tables, bcpack::Error>>,
}

fn words<const N: usize>(bytes: &[u8]) -> impl Iterator<Item = [u32; N]> + '_ {
    bytes.chunks_exact(4 * N).map(|b| {
        std::array::from_fn(|i| {
            u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
        })
    })
}

impl<S: Source> Store<S> {
    pub fn open(source: S) -> Result<Self, Error> {
        let read = |at: u64, len: usize| -> Result<Vec<u8>, Error> {
            let mut bytes = vec![0; len];
            source.read_at(at, &mut bytes)?;
            Ok(bytes)
        };
        let head = read(0, HEAD)?;
        if !head.starts_with(b"RDS5") {
            return Err(Error::Store("it does not start as one"));
        }
        let head: Vec<[u32; 1]> = words(&head).collect();
        let count = head[1][0] as usize;
        if !(2..=MOST_CHUNKS).contains(&count) {
            return Err(Error::Store("its chunk count"));
        }
        let entries: Vec<(u64, u32, u64)> = words::<2>(&read(HEAD as u64, count * 8)?)
            .map(|[a, b]| {
                (
                    u64::from(a & 0x3FF_FFFF) << 8,
                    a >> 24 & 0x3C,
                    u64::from(a >> 30 | (b & 0xF_FFFF) << 2) << 12,
                )
            })
            .collect();
        // Not every entry is a chunk, and the table is not in order throughout.
        let mut chunks: Vec<Chunk> = entries
            .windows(2)
            .filter(|w| w[1].2 > w[0].2 && w[1].0 >= w[0].0)
            .map(|w| Chunk {
                file: w[0].0,
                packed: w[1].0 - w[0].0,
                packing: w[0].1,
                start: w[0].2,
                end: w[1].2,
            })
            .collect();
        chunks.sort_by_key(|c| c.start);
        let index = u64::from(head[4][0]) << 8;
        let head = read(index, 16)?;
        if !head.starts_with(b"ETPF") {
            return Err(Error::Store("it has no texture index"));
        }
        let count = words::<4>(&head).next().map_or(0, |w| w[2] as usize);
        if count > MOST_TEXTURES {
            return Err(Error::Store("its texture count"));
        }
        let table = read(index + 16, count * 24)?;
        let (descriptions, keys) = table.split_at(count * 16);
        let mut textures: Vec<Texture> = words::<4>(descriptions)
            .zip(words::<2>(keys))
            .map(|([a, b, c, _], [low, high])| Texture {
                key: u64::from(low) | u64::from(high) << 32,
                words: [a, b, c],
            })
            .collect();
        textures.sort_by_key(|t| t.key);
        Ok(Self {
            source,
            chunks,
            textures,
            tables: OnceLock::new(),
        })
    }

    fn find(&self, key: u64) -> Option<&Texture> {
        let at = self.textures.binary_search_by_key(&key, |t| t.key).ok()?;
        self.textures.get(at)
    }

    /// The width and height of the texture of `key` ([`name_hash`]), if the store has it.
    pub fn size(&self, key: u64) -> Option<(u32, u32)> {
        self.find(key).map(Texture::size)
    }

    /// Whether the store has the texture of `key` in a format that is read.
    pub fn reads(&self, key: u64) -> bool {
        self.find(key).is_some_and(|t| t.format().is_ok())
    }

    /// The largest mip of the texture of `key`.
    pub fn picture(&self, key: u64) -> Result<Picture, Error> {
        let texture = self.find(key).ok_or(Error::Missing)?;
        let ((width, height), [first, second, third]) = (texture.size(), texture.words);
        let format = texture.format()?;
        let (element_bytes, block) = format.element();
        if width > MOST_SIDE || height > MOST_SIDE {
            return Err(Error::Unsupported("its size"));
        }
        if second >> 21 & 3 != 1 || second >> 10 & 0x7FF != 0 {
            return Err(Error::Unsupported("it is not one flat picture"));
        }
        let swizzle = match second >> 24 & 0xF {
            0 => Swizzle::SW_64KB_D,
            1..=3 => Swizzle::SW_4KB_S,
            _ => return Err(Error::Unsupported("its tiling")),
        };
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth: 1,
            mips: ((first >> 28) + (second & 7)).max(1),
            element_bytes,
            block,
            samples: 1,
            swizzle,
        })
        .map_err(|_why| Error::Unsupported("its layout"))?;
        // The mips the store keeps out of the tail must be out of it here.
        if layout.first_tail_mip < second & 7 {
            return Err(Error::Unsupported("its layout"));
        }
        let start = u64::from(third & 0x1F_FFFF) << 12;
        let tiled = self.range(start, layout.size, element_bytes)?;
        let (across, down) = (
            width.div_ceil(block) as usize,
            height.div_ceil(block) as usize,
        );
        let pitch = across * element_bytes as usize;
        let mut elements = vec![0; pitch * down];
        layout
            .detile(&tiled, 0, 0, &mut elements, pitch, pitch * down)
            .map_err(|_why| Error::Unsupported("its layout"))?;
        let rgba = match format {
            Format::Rgba => elements,
            Format::Bgra => {
                let swapped = elements.as_chunks::<4>().0.iter();
                swapped.flat_map(|&[b, g, r, a]| [r, g, b, a]).collect()
            }
            _ => pixels(&elements, format, width as usize, height as usize),
        };
        Ok(Picture {
            width,
            height,
            rgba,
        })
    }

    /// `len` bytes of the address space from `start`, of a texture whose blocks have `block` bytes.
    fn range(&self, start: u64, len: u64, block: u32) -> Result<Vec<u8>, Error> {
        if len > MOST_CHUNK {
            return Err(Error::Unsupported("its size"));
        }
        let (mut out, end) = (Vec::with_capacity(len as usize), start + len);
        let mut at = start;
        while at < end {
            let next = self.chunks.partition_point(|c| c.start <= at);
            let chunk = next.checked_sub(1).map(|i| &self.chunks[i]);
            let Some(chunk) = chunk.filter(|c| at < c.end) else {
                return Err(Error::Store("a texture is outside its chunks"));
            };
            let bytes = self.chunk(chunk, block)?;
            let to = end.min(chunk.end);
            out.extend(&bytes[(at - chunk.start) as usize..(to - chunk.start) as usize]);
            at = to;
        }
        Ok(out)
    }

    /// The bytes of `chunk`.
    fn chunk(&self, chunk: &Chunk, block: u32) -> Result<Vec<u8>, Error> {
        let len = chunk.end - chunk.start;
        if len > MOST_CHUNK || chunk.packed > MOST_CHUNK {
            return Err(Error::Store("a chunk's size"));
        }
        let mut bytes = vec![0; chunk.packed as usize];
        self.source.read_at(chunk.file, &mut bytes)?;
        let len = len as usize;
        match chunk.packing {
            0 if bytes.len() >= len => {
                bytes.truncate(len);
                Ok(bytes)
            }
            0x20 => {
                let mut out = vec![0; len];
                flate2::read::ZlibDecoder::new(bytes.as_slice()).read_exact(&mut out)?;
                Ok(out)
            }
            bc @ 0x04..=0x1C if len.is_multiple_of(block as usize) => {
                let tables = self.tables.get_or_init(bcpack::Tables::builtin);
                let tables = tables.as_ref().map_err(|why| Error::Store(why.0))?;
                let mut out = vec![0; len];
                bcpack::decode((bc >> 2) as u8, &bytes, &mut out, tables)
                    .map_err(|why| Error::Store(why.0))?;
                Ok(out)
            }
            _ => Err(Error::Store("a chunk's packing")),
        }
    }
}

/// The pixels of rows of `blocks` of a compressed `format`.
fn pixels(blocks: &[u8], format: Format, width: usize, height: usize) -> Vec<u8> {
    let block = format.element().0 as usize;
    let decode = match format {
        Format::Bc1 => bcdec_rs::bc1,
        Format::Bc2 => bcdec_rs::bc2,
        Format::Bc3 => bcdec_rs::bc3,
        _ => bcdec_rs::bc7,
    };
    let mut rgba = vec![0; width * height * 4];
    for (i, bytes) in blocks.chunks_exact(block).enumerate() {
        let (left, top) = (i % width.div_ceil(4) * 4, i / width.div_ceil(4) * 4);
        let mut texels = [0; 64];
        decode(bytes, &mut texels, 16);
        let across = (width - left).min(4) * 4;
        for (y, row) in texels
            .as_chunks::<16>()
            .0
            .iter()
            .enumerate()
            .take(height - top)
        {
            let at = ((top + y) * width + left) * 4;
            rgba[at..at + across].copy_from_slice(&row[..across]);
        }
    }
    rgba
}

/// The key of the texture called `name`: the low half of MurmurHash3 x64-128 (Austin Appleby, public
/// domain) of it in lower case.
pub fn name_hash(name: &str) -> u64 {
    const C1: u64 = 0x87C3_7B91_1142_53D5;
    const C2: u64 = 0x4CF5_AD43_2745_937F;
    let first = |k: u64| k.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    let second = |k: u64| k.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
    let finish = |mut k: u64| {
        k = (k ^ k >> 33).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        k = (k ^ k >> 33).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        k ^ k >> 33
    };
    let name = name.to_ascii_lowercase();
    let (mut a, mut b) = (0u64, 0u64);
    for part in name.as_bytes().chunks(16) {
        let mut both = [0; 16];
        both[..part.len()].copy_from_slice(part);
        let both = u128::from_le_bytes(both);
        a ^= first(both as u64);
        if part.len() == 16 {
            a = a.rotate_left(27).wrapping_add(b);
            a = a.wrapping_mul(5).wrapping_add(0x52DC_E729);
        }
        b ^= second((both >> 64) as u64);
        if part.len() == 16 {
            b = b.rotate_left(31).wrapping_add(a);
            b = b.wrapping_mul(5).wrapping_add(0x3849_5AB5);
        }
    }
    a ^= name.len() as u64;
    b ^= name.len() as u64;
    a = a.wrapping_add(b);
    b = b.wrapping_add(a);
    finish(a).wrapping_add(finish(b))
}
