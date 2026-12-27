const PTR: u32 = 2;
const ARRAY: u32 = 3;
const STRUCT: u32 = 4;
const UNION: u32 = 5;
const ENUM: u32 = 6;
pub const TYPEDEF: u32 = 8;
const VAR: u32 = 14;
const DATASEC: u32 = 15;
const ENUM64: u32 = 19;
pub const FUNC: u32 = 12;

pub struct Btf<'a> {
    bytes: &'a [u8],
    strings: usize,
    types: Vec<usize>,
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn until_nul(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes.iter().position(|&byte| byte == 0).unwrap_or(bytes.len())]
}

impl<'a> Btf<'a> {
    pub fn read(bytes: &'a [u8]) -> Option<Self> {
        if bytes.get(..2)? != [0x9f, 0xeb] {
            return None;
        }
        let header = word(bytes, 4)? as usize;
        let mut at = header + word(bytes, 8)? as usize;
        let end = at + word(bytes, 12)? as usize;
        let strings = header + word(bytes, 16)? as usize;
        let mut types = vec![0];
        while at < end {
            types.push(at);
            let info = word(bytes, at + 4)?;
            let many = (info & 0xffff) as usize;
            at += 12
                + match (info >> 24) & 0x1f {
                    1 | 14 | 17 => 4,
                    3 => 12,
                    4 | 5 | 15 | 19 => 12 * many,
                    6 | 13 => 8 * many,
                    _ => 0,
                };
        }
        Some(Self { bytes, strings, types })
    }

    pub fn text(&self, offset: u32) -> &'a [u8] {
        until_nul(self.bytes.get(self.strings + offset as usize..).unwrap_or_default())
    }

    fn head(&self, id: u32) -> Option<(usize, u32, usize, u32)> {
        let at = *self.types.get(id as usize).filter(|&&at| at != 0)?;
        let info = word(self.bytes, at + 4)?;
        Some((at + 12, (info >> 24) & 0x1f, (info & 0xffff) as usize, word(self.bytes, at + 8)?))
    }

    fn name(&self, id: u32) -> &'a [u8] {
        let named = self.types.get(id as usize).filter(|&&at| at != 0).and_then(|&at| word(self.bytes, at));
        named.map_or(&[], |name| self.text(name))
    }

    pub fn find(&self, kind: u32, name: &str) -> Option<u32> {
        (1..self.types.len() as u32).find(|&id| self.name(id) == name.as_bytes() && self.head(id).is_some_and(|head| head.1 == kind))
    }

    pub fn structure(&self, name: &str) -> Option<u32> {
        self.find(STRUCT, name)
    }

    pub fn size(&self, id: u32) -> Option<usize> {
        Some(self.head(id)?.3 as usize)
    }

    fn bare(&self, mut id: u32) -> u32 {
        while let Some((_, 8..=11 | 18, _, inner)) = self.head(id) {
            id = inner;
        }
        id
    }

    fn members(&self, id: u32) -> Vec<(&'a [u8], u32, u32)> {
        let Some((at, STRUCT | UNION, many, _)) = self.head(id) else { return Vec::new() };
        (0..many)
            .filter_map(|n| {
                let at = at + n * 12;
                let bits = word(self.bytes, at + 8)? & 0x00ff_ffff;
                Some((self.text(word(self.bytes, at)?), word(self.bytes, at + 4)?, bits / 8))
            })
            .collect()
    }

    pub fn position(&self, id: u32, member: &str) -> Option<usize> {
        self.members(id).iter().position(|(name, ..)| *name == member.as_bytes())
    }

    pub fn member(&self, id: u32, member: &[u8]) -> Option<(u32, u32)> {
        self.members(id).into_iter().find_map(|(name, kind, offset)| {
            if name == member {
                return Some((offset, self.bare(kind)));
            }
            let (inner, found) = name.is_empty().then(|| self.member(self.bare(kind), member))??;
            Some((offset + inner, found))
        })
    }

    pub fn moved(&self, kernel: &Btf, id: u32, path: &str) -> Option<u32> {
        let (mut ours, mut theirs) = (id, kernel.structure(std::str::from_utf8(self.name(id)).ok()?)?);
        let mut total = 0;
        for step in path.split(':').skip(1) {
            let (name, kind, _) = *self.members(ours).get(step.parse::<usize>().ok()?)?;
            let (offset, found) = kernel.member(theirs, name)?;
            total += offset;
            (ours, theirs) = (self.bare(kind), found);
        }
        Some(total)
    }

    pub fn value(&self, name: &str) -> Option<u64> {
        (1..self.types.len() as u32).find_map(|id| {
            let (at, kind @ (ENUM | ENUM64), many, _) = self.head(id)? else { return None };
            let step = if kind == ENUM { 8 } else { 12 };
            (0..many).map(|n| at + n * step).find_map(|at| {
                if self.text(word(self.bytes, at)?) != name.as_bytes() {
                    return None;
                }
                let low = u64::from(word(self.bytes, at + 4)?);
                let high = if kind == ENUM { 0 } else { u64::from(word(self.bytes, at + 8)?) };
                Some(high << 32 | low)
            })
        })
    }

    pub fn maps(&self) -> Vec<Map> {
        let Some((at, _, many, _)) = self.find(DATASEC, ".maps").and_then(|id| self.head(id)) else { return Vec::new() };
        (0..many)
            .filter_map(|n| {
                let var = word(self.bytes, at + n * 12)?;
                let (_, VAR, _, definition) = self.head(var)? else { return None };
                let mut map = Map { name: String::from_utf8_lossy(self.name(var)).into_owned(), ..Map::default() };
                for (field, pointer, _) in self.members(self.bare(definition)) {
                    let (_, PTR, _, target) = self.head(self.bare(pointer))? else { return None };
                    let target = self.bare(target);
                    let count = || match self.head(target) {
                        Some((at, ARRAY, ..)) => word(self.bytes, at + 8),
                        _ => None,
                    };
                    match field {
                        b"type" => map.kind = count()?,
                        b"map_flags" => map.flags = count()?,
                        b"max_entries" => map.entries = count()?,
                        b"key" => map.key = self.size(target)? as u32,
                        b"value" => map.value = self.size(target)? as u32,
                        _ => {}
                    }
                }
                Some(map)
            })
            .collect()
    }
}

#[derive(Default)]
pub struct Map {
    pub name: String,
    pub kind: u32,
    pub flags: u32,
    pub entries: u32,
    pub key: u32,
    pub value: u32,
}

pub fn storage(size: u32) -> Vec<u8> {
    let types: [&[u32]; 4] = [
        &[1, 1 << 24, 4, 1 << 24 | 32],
        &[1, 1 << 24, 1, 8],
        &[0, 3 << 24, 0, 2, 1, size],
        &[1, 4 << 24 | 1, size, 1, 3, 0],
    ];
    let types: Vec<u8> = types.concat().iter().flat_map(|word| word.to_le_bytes()).collect();
    let strings = b"\0task\0";
    let header = [0x0001_eb9f, 24, 0, types.len() as u32, types.len() as u32, strings.len() as u32];
    let mut all: Vec<u8> = header.iter().flat_map(|word| word.to_le_bytes()).collect();
    all.extend(types);
    all.extend(strings);
    all
}
