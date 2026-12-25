use super::*;
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PixelLayout {
    Graphics,
    File,
    FileShared,
}
impl PixelLayout {
    pub fn for_users(base: u32, count: u8) -> Option<Self> {
        match (base, count) {
            (32, 0..=15) => Some(Self::Graphics),
            (32, 30) => Some(Self::File),
            (0, 0..=30) => Some(Self::FileShared),
            _ => None,
        }
    }

    pub fn ordinal(self) -> u32 {
        match self {
            Self::Graphics => 47,
            Self::File | Self::FileShared => 62,
        }
    }

    pub fn address(self) -> (u32, u32) {
        match self {
            Self::Graphics => (48, 55),
            Self::File | Self::FileShared => (30, 31),
        }
    }

    fn user(self, n: u32) -> Option<u32> {
        let (base, end) = match self {
            Self::FileShared => (0, self.address().0),
            Self::Graphics | Self::File => (32, self.ordinal()),
        };
        (n < end - base).then(|| base + n)
    }
}

#[derive(Default)]
pub(super) struct Prefix<'a> {
    pub(super) body: Cow<'a, [u32]>,
    pub(super) inputs: BTreeMap<u32, u32>,
    pub(super) saved: BTreeMap<u32, (u32, u32)>,
}
impl<'a> Prefix<'a> {
    pub(super) fn new(
        lib: &Library,
        m: &Data,
        pre: &[u32],
        original: &'a [u32],
    ) -> Result<Self, SpirvError> {
        let ordinal = match lib.interface {
            Interface::Compute => {
                return Ok(Self {
                    body: Cow::Borrowed(original),
                    ..Self::default()
                });
            }
            Interface::Pixel(layout) => layout.ordinal(),
            Interface::Mesh => MESH_SELECTOR,
        };
        let mut ptr = HashMap::new();
        let mut loads = HashMap::new();
        let t = m.trace;
        for row in rows(pre) {
            if op(row) == OP_ACCESS_CHAIN
                && row.len() == 6
                && m.id(row[3]) == lib.push
                && lib.constants.get(&0) == Some(&m.id(row[4]))
            {
                ptr.insert(row[2], m.id(row[5]));
            }
            if op(row) == OP_LOAD
                && row.len() == 4
                && let Some(&word) = ptr.get(&row[3])
            {
                loads.insert(row[2], word);
            }
        }
        let (low, high) = lib.interface.address();
        if [low, high].iter().any(|k| {
            lib.constants
                .get(k)
                .is_some_and(|id| ptr.values().any(|n| n == id))
        }) || loads
            .get(&t.ordinal)
            .is_none_or(|id| Some(id) != lib.constants.get(&ordinal))
        {
            return Err(incompatible());
        }
        let mut p = Self::default();
        let mut visited = HashSet::new();
        let mut exec = None;
        let mut high_exec = None;
        let mut body = Vec::with_capacity(original.len());
        for row in rows(original) {
            if op(row) == OP_STORE && row.len() == 3 {
                let var = row[1];
                let value = row[2];
                if t.vars.get(&var) == Some(&(b's', 126)) {
                    exec = Some(value);
                }
                if t.vars.get(&var) == Some(&(b's', 127)) {
                    high_exec = Some(value);
                }
                if lib.interface.pixel().is_some()
                    && !t.vars.contains_key(&var)
                    && var != t.pc
                    && var != t.scc
                    && let Some(mask) = exec
                {
                    let n = p.saved.len() as u32;
                    if visited.contains(&var)
                        || match n {
                            0 => value != mask,
                            1 if lib.pixel_wave64 == Some(true) => high_exec != Some(value),
                            1 => lib.constants.get(&0) != Some(&m.id(value)),
                            _ => true,
                        }
                        || p.saved.insert(var, (n, value)).is_some()
                    {
                        return Err(incompatible());
                    }
                    continue;
                }
                if let Some(&(b's', n)) = t.vars.get(&var)
                    && let Some(word) = (match lib.interface {
                        Interface::Pixel(layout) => layout.user(n),
                        Interface::Mesh => n.checked_sub(8).filter(|&word| word < 31),
                        Interface::Compute => None,
                    })
                    && let Some(source) = loads.get(&value)
                {
                    if lib.constants.get(&word) != Some(source)
                        || visited.contains(&var)
                        || p.inputs.insert(var, value).is_some()
                    {
                        return Err(incompatible());
                    }
                    continue;
                }
            }
            if p.saved.len() == 1 {
                return Err(incompatible());
            }
            let mut safe = true;
            ids(row, |j| {
                let id = row[j];
                safe &= !p.inputs.contains_key(&id) && !p.saved.contains_key(&id);
                visited.insert(id);
            });
            if !safe {
                return Err(incompatible());
            }
            body.extend_from_slice(row);
        }
        if p.saved.len() == 1 {
            return Err(incompatible());
        }
        p.body = Cow::Owned(body);
        Ok(p)
    }
    pub(super) fn apply(
        &self,
        m: &Data,
        dst: &mut BTreeMap<u32, u32>,
        added: &mut admission::Added,
    ) -> Result<(), SpirvError> {
        for (&var, &value) in self
            .inputs
            .iter()
            .chain(self.saved.iter().map(|(k, (_, v))| (k, v)))
        {
            let (v, x) = (m.id(var), m.id(value));
            if v == 0 || x == 0 {
                return Err(incompatible());
            }
            added.bind(dst, v, x)?;
        }
        Ok(())
    }
}
