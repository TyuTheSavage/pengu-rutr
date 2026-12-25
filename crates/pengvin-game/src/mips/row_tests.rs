
use super::super::fake::{self, Memory, Said};
use super::*;

const H: u64 = streamed::HANDLE | 0x71;

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Rows {
    object: usize,
}

fn rows(memory: &mut Memory, t: &At, address: u64) -> Rows {
    let object = memory.alloc(0x30);
    let drawable = memory.alloc(0x20);
    let lists = memory.alloc(0x40);
    let list = memory.alloc(16);
    let tex = memory.alloc(0x80);
    let blocks: Vec<usize> = (0..4).map(|_| memory.alloc(0x100)).collect();
    // SAFETY: the tests' title memory.
    unsafe {
        put::<u64>(object + 8, 0xA0A0);
        put::<usize>(drawable + 0x10, lists);
        put::<usize>(lists + 0x30, list);
        put::<usize>(list, tex);
        put::<u64>(tex + 0x28, 0xBEEF);
        put::<u64>(tex + 0x18, address);
        put::<u16>(tex + 0x38, 13);
        put::<u64>(t.m.globals.default_view, 0xDEFA);
    }
    fake::answer("archetype_drawable", move |_| drawable as u64);
    let mut left = blocks;
    left.reverse();
    fake::answer("alloc_aligned", move |_| left.pop().unwrap_or(0) as u64);
    fake::answer("free", |_| 0);
    Rows { object }
}

fn kept(object: usize) -> Vec<Vec<u32>> {
    // SAFETY: the object's rows as ours wrote them.
    unsafe {
        let count = get::<u32>(object + 0x24) as usize;
        let at = get::<usize>(object + 0x28);
        (0..count)
            .map(|r| {
                let e = at + 16 * r;
                let n = get::<u32>(e) as usize;
                assert_eq!(get::<u32>(e + 4) as usize, n);
                let values = get::<usize>(e + 8);
                (0..n).map(|i| get::<u32>(values + 4 * i)).collect()
            })
            .collect()
    }
}

#[test]
fn loaded_rows_are_read_from_the_memory_as_it_was_placed_up_to_the_end_value() {
    let (rows_n, words_n) = loaded::row_dimensions(13);
    assert_eq!((rows_n, words_n), (1, 8));
    let (mut memory, t) = fake::title();
    let r = rows(&mut memory, &t, H);
    fake::layer(|l| {
        l.kinds.insert(H, Kind::Loaded);
        l.prefixes
            .insert(H, words(&[0x1234_5678, 9, ROW_END, 2, 3, 4, 5, 6]).into());
    });
    assert_eq!(rows_from_memory_with(&t, r.object), Ok(()));
    assert_eq!(kept(r.object), [vec![0x1234_5678, 9]]);
    assert!(matches!(fake::said().as_slice(), [Said::RowPrefix(H, 32)]));
    // SAFETY: the object's room.
    assert_eq!(unsafe { get::<u32>(r.object + 0x20) }, 1);
}

#[test]
fn a_short_placement_supplies_only_its_words_before_the_end_value() {
    let (mut memory, t) = fake::title();
    let r = rows(&mut memory, &t, H);
    fake::layer(|l| {
        l.kinds.insert(H, Kind::Loaded);
        l.prefixes.insert(H, words(&[42, ROW_END]).into());
    });
    assert_eq!(rows_from_memory_with(&t, r.object), Ok(()));
    assert_eq!(kept(r.object), [vec![42]]);
}
