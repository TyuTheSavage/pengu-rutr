pub struct Section<'a> {
    pub name: &'a str,
    pub kind: u32,
    pub bytes: &'a [u8],
    pub size: usize,
    pub info: usize,
}

pub struct Symbol<'a> {
    pub name: &'a str,
    pub section: usize,
    pub value: u64,
}

pub struct Relocation {
    pub at: usize,
    pub symbol: usize,
}

pub struct Elf<'a> {
    pub sections: Vec<Section<'a>>,
    pub symbols: Vec<Symbol<'a>>,
}

const SYMBOLS: u32 = 2;
const EMPTY: u32 = 8;
const RELOCATIONS: u32 = 9;

fn number(bytes: &[u8], at: usize, wide: usize) -> Option<u64> {
    let mut all = [0; 8];
    all[..wide].copy_from_slice(bytes.get(at..at + wide)?);
    Some(u64::from_le_bytes(all))
}

fn text(table: &[u8], at: usize) -> Option<&str> {
    let rest = table.get(at..)?;
    std::str::from_utf8(&rest[..rest.iter().position(|&byte| byte == 0)?]).ok()
}

impl<'a> Elf<'a> {
    pub fn read(bytes: &'a [u8]) -> Option<Self> {
        let headers = number(bytes, 0x28, 8)? as usize;
        let count = number(bytes, 0x3c, 2)? as usize;
        let names = number(bytes, 0x3e, 2)? as usize;
        let mut raw = Vec::new();
        for n in 0..count {
            let at = headers + n * 64;
            let kind = number(bytes, at + 4, 4)? as u32;
            let (offset, size) = (number(bytes, at + 24, 8)? as usize, number(bytes, at + 32, 8)? as usize);
            let held = if kind == EMPTY { &[][..] } else { bytes.get(offset..offset + size)? };
            raw.push((number(bytes, at, 4)? as usize, kind, held, size, number(bytes, at + 40, 4)? as usize, number(bytes, at + 44, 4)? as usize));
        }
        let table = raw.get(names)?.2;
        let mut symbols = Vec::new();
        if let Some(&(_, _, held, _, link, _)) = raw.iter().find(|section| section.1 == SYMBOLS) {
            let strings = raw.get(link)?.2;
            for at in (0..held.len()).step_by(24) {
                symbols.push(Symbol {
                    name: text(strings, number(held, at, 4)? as usize)?,
                    section: number(held, at + 6, 2)? as usize,
                    value: number(held, at + 8, 8)?,
                });
            }
        }
        let sections = raw
            .iter()
            .map(|&(name, kind, bytes, size, _, info)| Some(Section { name: text(table, name)?, kind, bytes, size, info }))
            .collect::<Option<_>>()?;
        Some(Self { sections, symbols })
    }

    pub fn section(&self, name: &str) -> Option<&Section<'a>> {
        self.sections.iter().find(|section| section.name == name)
    }

    pub fn relocations(&self, section: usize) -> Vec<Relocation> {
        self.sections
            .iter()
            .filter(|of| of.kind == RELOCATIONS && of.info == section)
            .flat_map(|of| of.bytes.as_chunks::<16>().0)
            .filter_map(|entry| Some(Relocation { at: number(entry, 0, 8)? as usize, symbol: number(entry, 12, 4)? as usize }))
            .collect()
    }
}
