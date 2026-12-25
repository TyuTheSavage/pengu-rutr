use std::ops::Range;

use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};

#[derive(Debug, Clone, Copy)]
pub struct Moved {
    pub rva: u32,
    pub len: u32,
    pub room: u32,
    pub sites: u32,
    pub extra: &'static [u32],
    pub fields: &'static [(u32, i32)],
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum MoveError {
    #[error("the image's headers cannot be read")]
    Headers,
    #[error("range {0} (title+{1:#x}) has {2} references in this image, not {3}")]
    Sites(usize, u32, u32, u32),
    #[error("an absolute pointer at title+{0:#x} points into range {1}")]
    Pointer(u32, usize),
    #[error("the operand at title+{0:#x} may address range {1} from the image base")]
    ImageRelative(u32, usize),
    #[error("the instruction at title+{0:#x} named for range {1} has no RIP-relative operand")]
    Extra(u32, usize),
    #[error("no room near the image for {0:#x} bytes")]
    NoRoom(usize),
    #[error("the block of ours is out of reach of the reference at title+{0:#x}")]
    Reach(u32),
    #[error("the code at title+{0:#x} cannot be made writable")]
    Protect(u32),
}

struct Layout {
    code: Vec<Range<u32>>,
    functions: Vec<(u32, u32)>,
    pointers: Vec<u32>,
}

unsafe fn layout(base: usize) -> Option<Layout> {
    unsafe {
        let u16_at = |at: usize| ((base + at) as *const u16).read_unaligned();
        let u32_at = |at: usize| ((base + at) as *const u32).read_unaligned();
        if u16_at(0) != 0x5A4D {
            return None;
        }
        let pe = u32_at(0x3C) as usize;
        if u32_at(pe) != 0x4550 || u16_at(pe + 24) != 0x20B {
            return None;
        }
        let sections = u16_at(pe + 6) as usize;
        let optional = pe + 24;
        let first = optional + u16_at(pe + 20) as usize;
        let directory = |i: usize| {
            (
                u32_at(optional + 112 + 8 * i),
                u32_at(optional + 112 + 8 * i + 4),
            )
        };
        let mut code = Vec::new();
        for s in 0..sections {
            let at = first + 40 * s;
            if u32_at(at + 36) & 0x2000_0000 != 0 {
                let start = u32_at(at + 12);
                let vsize = u32_at(at + 8);
                if vsize > 0 {
                    code.push(start..start + vsize);
                }
            }
        }
        let (table, size) = directory(3);
        let mut functions = Vec::new();
        if table != 0 && size >= 12 {
            functions = (0..size as usize / 12)
                .map(|i| {
                    (
                        u32_at(table as usize + 12 * i),
                        u32_at(table as usize + 12 * i + 4),
                    )
                })
                .filter(|&(b, e)| b < e)
                .collect();
            functions.sort_unstable();
        }
        let (relocations, size) = directory(5);
        let mut pointers = Vec::new();
        if relocations != 0 && size >= 8 {
            let mut at = relocations as usize;
            let end = at + size as usize;
            while at + 8 <= end {
                let (page, block) = (u32_at(at), u32_at(at + 4) as usize);
                if block < 8 || at + block > end {
                    break;
                }
                for e in (at + 8..at + block).step_by(2) {
                    let entry = u16_at(e);
                    if entry >> 12 == 10 {
                        pointers.push(page + u32::from(entry & 0xFFF));
                    }
                }
                at += block;
            }
        }
        Some(Layout {
            code,
            functions,
            pointers,
        })
    }
}

fn holder(ranges: &[(u32, u32, usize)], rva: u32) -> Option<usize> {
    let i = ranges.partition_point(|&(begin, ..)| begin <= rva);
    let (begin, len, index) = *ranges.get(i.checked_sub(1)?)?;
    (rva - begin < len).then_some(index)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Site {
    pub field: u32,
    pub range: usize,
}

fn rip_field(decoder: &Decoder<'_>, ins: &iced_x86::Instruction) -> Option<u32> {
    let offsets = decoder.get_constant_offsets(ins);
    (ins.memory_base() == Register::RIP && offsets.displacement_size() == 4)
        .then_some(offsets.displacement_offset() as u32)
}

pub unsafe fn search(
    base: usize,
    moved: &[Moved],
) -> Result<(Vec<Site>, u32, u32, Vec<Range<u32>>), MoveError> {
    let layout = unsafe { layout(base) }.ok_or(MoveError::Headers)?;
    let mut ranges: Vec<(u32, u32, usize)> = moved
        .iter()
        .enumerate()
        .map(|(i, m)| (m.rva, m.len, i))
        .collect();
    ranges.sort_unstable();
    let (lowest, highest) = match (ranges.first(), ranges.last()) {
        (Some(first), Some(last)) => (first.0, last.0 + last.1),
        _ => return Ok((Vec::new(), 0, 0, layout.code)),
    };

    for &at in &layout.pointers {
        let to = unsafe { ((base + at as usize) as *const u64).read_unaligned() };
        if let Some(range) = to
            .checked_sub(base as u64)
            .and_then(|rva| holder(&ranges, u32::try_from(rva).ok()?))
        {
            return Err(MoveError::Pointer(at, range));
        }
    }

    let mut candidates: Vec<u32> = Vec::new();
    for section in &layout.code {
        let code = unsafe {
            std::slice::from_raw_parts((base + section.start as usize) as *const u8, section.len())
        };
        for (i, w) in code.windows(4).enumerate() {
            let value = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            let next = section.start.wrapping_add(i as u32 + 4).wrapping_add(value);
            if next.wrapping_sub(lowest.wrapping_sub(4)) >= highest - lowest + 4
                && value.wrapping_sub(lowest) >= highest - lowest
            {
                continue;
            }
            if [0u32, 1, 2, 4]
                .iter()
                .any(|&tail| holder(&ranges, next.wrapping_add(tail)).is_some())
                || holder(&ranges, value).is_some()
            {
                candidates.push(section.start + i as u32);
            }
        }
    }

    let mut sites: Vec<Site> = Vec::new();
    let mut counts = vec![0u32; moved.len()];
    let mut done_until = 0u32;
    let mut c = 0usize;
    while c < candidates.len() {
        let at = candidates[c];
        if at < done_until {
            c += 1;
            continue;
        }
        let Some(section) = layout.code.iter().find(|s| s.contains(&at)) else {
            c += 1;
            continue;
        };
        let i = layout.functions.partition_point(|&(begin, _)| begin <= at);
        let (begin, end) = match i.checked_sub(1).map(|i| layout.functions[i]) {
            Some((begin, end)) if at < end => (begin, end),
            before => (
                before.map_or(section.start, |(_, end)| end.max(section.start)),
                layout
                    .functions
                    .get(i)
                    .map_or(section.end, |&(begin, _)| begin.min(section.end)),
            ),
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((base + begin as usize) as *const u8, (end - begin) as usize)
        };
        let mut decoder = Decoder::with_ip(64, bytes, u64::from(begin), DecoderOptions::NONE);
        let mut image_relative = None;
        while decoder.can_decode() {
            let at = decoder.position();
            let ins = decoder.decode();
            if ins.is_invalid() {
                decoder.set_position(at + 1).unwrap();
                decoder.set_ip(u64::from(begin) + at as u64 + 1);
                continue;
            }
            let rva = ins.ip32();
            if let Some(offset) = rip_field(&decoder, &ins) {
                if let Some(range) = u32::try_from(ins.ip_rel_memory_address()).ok().and_then(|to| holder(&ranges, to)) {
                    sites.push(Site { field: rva + offset, range });
                    counts[range] += 1;
                }
            } else if (ins.memory_base() != Register::None || ins.memory_index() != Register::None)
                && decoder.get_constant_offsets(&ins).displacement_size() == 4
                && let Some(range) = holder(&ranges, ins.memory_displacement32())
            {
                image_relative.get_or_insert((rva, range));
            }
        }
        if let Some((rva, range)) = image_relative {
            return Err(MoveError::ImageRelative(rva, range));
        }
        done_until = end;
        c += 1;
    }

    for (i, m) in moved.iter().enumerate() {
        if counts[i] != m.sites {
            return Err(MoveError::Sites(i, m.rva, counts[i], m.sites));
        }
    }

    let mut outside: Vec<Site> = Vec::new();
    for (range, m) in moved.iter().enumerate() {
        for &at in m.extra {
            let bytes =
                unsafe { std::slice::from_raw_parts((base + at as usize) as *const u8, 15) };
            let mut decoder = Decoder::new(64, bytes, DecoderOptions::NONE);
            let ins = decoder.decode();
            let field = at + rip_field(&decoder, &ins).ok_or(MoveError::Extra(at, range))?;
            outside.push(Site { field, range });
        }
        for &(field, value) in m.fields {
            if unsafe { ((base + field as usize) as *const i32).read_unaligned() } != value {
                return Err(MoveError::Extra(field, range));
            }
            outside.push(Site { field, range });
        }
    }
    sites.append(&mut outside);
    Ok((sites, lowest, highest, layout.code))
}

pub unsafe fn move_data(base: usize, moved: &[Moved]) -> Result<Vec<usize>, MoveError> {
    let (sites, lowest, highest, code) = unsafe { search(base, moved) }?;
    if moved.is_empty() {
        return Ok(Vec::new());
    }

    let span =
        |m: &Moved| ((m.rva & 63) as usize + m.room.max(m.len) as usize).next_multiple_of(64);
    let total: usize = moved.iter().map(span).sum();
    let reach = (base + lowest as usize)..(base + highest as usize).max(base + lowest as usize + 1);
    let block = pengvin_linux::mem::near(reach, total)
        .map_err(|_no_room| MoveError::NoRoom(total))?
        .as_ptr() as usize;
    let mut homes = Vec::with_capacity(moved.len());
    let mut next = block;
    for m in moved {
        homes.push(next + (m.rva & 63) as usize);
        next += span(m);
    }
    let aimed: Vec<(u32, i32)> = sites
        .iter()
        .map(|s| {
            let delta = homes[s.range] as i64 - (base + moved[s.range].rva as usize) as i64;
            let old = unsafe { ((base + s.field as usize) as *const i32).read_unaligned() };
            i32::try_from(old as i64 + delta)
                .map(|new| (s.field, new))
                .map_err(|_too_far| MoveError::Reach(s.field))
        })
        .collect::<Result<_, _>>()?;

    unsafe {
        for (m, &home) in moved.iter().zip(&homes) {
            std::ptr::copy_nonoverlapping(
                (base + m.rva as usize) as *const u8,
                home as *mut u8,
                m.len as usize,
            );
        }
        for section in &code {
            let start = base + section.start as usize;
            let len = (section.end - section.start) as usize;
            pengvin_linux::mem::patch(start, len, |bytes| {
                for &(field, new) in aimed.iter().filter(|(field, _)| section.contains(field)) {
                    let off = (field - section.start) as usize;
                    bytes[off..off + 4].copy_from_slice(&new.to_le_bytes());
                }
            })
            .map_err(|_refused| MoveError::Protect(section.start))?;
        }
    }
    tracing::debug!(
        ranges = moved.len(),
        references = aimed.len(),
        block = format_args!("{block:#x}"),
        bytes = total,
        "title data: moved"
    );
    Ok(homes)
}

pub unsafe fn function_ends(base: usize, starts: &[u32]) -> Vec<Option<u32>> {
    let Some(layout) = (unsafe { layout(base) }) else {
        return vec![None; starts.len()];
    };
    starts
        .iter()
        .map(|&start| {
            let i = layout
                .functions
                .partition_point(|&(begin, _)| begin < start);
            layout
                .functions
                .get(i)
                .filter(|&&(begin, _)| begin == start)
                .map(|&(_, end)| end)
                .or_else(|| {
                    let limit = layout
                        .functions
                        .get(i)
                        .map_or(u32::MAX, |&(begin, _)| begin)
                        .min(start.saturating_add(256));
                    layout
                        .functions
                        .get(i.wrapping_sub(1))
                        .is_none_or(|&(_, end)| end <= start)
                        .then_some(())?;
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            (base + start as usize) as *const u8,
                            (limit - start) as usize,
                        )
                    };
                    for ins in Decoder::with_ip(64, bytes, u64::from(start), DecoderOptions::NONE) {
                        if ins.is_invalid() {
                            return None;
                        }
                        if ins.mnemonic() == Mnemonic::Ret {
                            return Some(ins.next_ip32());
                        }
                    }
                    None
                })
        })
        .collect()
}
