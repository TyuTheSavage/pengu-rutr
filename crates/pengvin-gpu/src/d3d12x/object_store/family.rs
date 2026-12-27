use std::io;

use super::ObjectStore;
use super::catalog::Key;

const MEMBER: &[u8] = b"a program's family of ray hits by wave";
const FAMILY: &[u8] = b"a family of ray hits by wave";
const HEAD: usize = 20;

pub(in crate::d3d12x) struct Family {
    pub members: Vec<Key>,
    pub width: u32,
    pub table: Vec<u32>,
    pub sketch: Vec<u32>,
    pub whole: bool,
    pub full: bool,
}

impl Family {
    fn encode(&self) -> Vec<u8> {
        let kind = u32::from(self.whole) | u32::from(self.full) << 1;
        let head = [self.members.len() as u32, self.width, self.table.len() as u32, self.sketch.len() as u32, kind];
        let words = head.iter().chain(&self.table).chain(&self.sketch);
        let mut bytes: Vec<u8> = words.flat_map(|word| word.to_le_bytes()).collect();
        bytes.extend_from_slice(self.members.as_flattened());
        bytes
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..)?.first_chunk().copied()?));
        let [members, width, table, sketch] = [word(0)?, word(4)?, word(8)?, word(12)?].map(|n| n as usize);
        let kind = word(16)?;
        let (words, keys) = bytes[HEAD..].split_at_checked(table.checked_add(sketch)?.checked_mul(4)?)?;
        let (keys, tail) = keys.as_chunks::<32>();
        if members == 0 || keys.len() != members || !tail.is_empty() || members.checked_mul(width) != Some(table) {
            return None;
        }
        let mut words: Vec<u32> = words.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let sketch = words.split_off(table);
        Some(Self { members: keys.to_vec(), width: width as u32, table: words, sketch, whole: kind & 1 != 0, full: kind & 2 != 0 })
    }
}

fn input(key: &Key, of: &[u8]) -> Key {
    *blake3::keyed_hash(key, of).as_bytes()
}

impl ObjectStore {
    pub(in crate::d3d12x) fn save_family(&self, key: &Key, family: &Family, proof: Option<&Key>) -> io::Result<()> {
        self.keep_record(&input(key, FAMILY), &family.encode(), proof)?;
        for member in &family.members {
            self.keep_record(&input(member, MEMBER), key, proof)?;
        }
        Ok(())
    }

    pub(in crate::d3d12x) fn family_of(&self, member: &Key) -> Option<Key> {
        self.kept_record(&input(member, MEMBER))?.try_into().ok()
    }

    pub(in crate::d3d12x) fn family(&self, key: &Key) -> Option<Family> {
        Family::decode(&self.kept_record(&input(key, FAMILY))?)
    }
}
