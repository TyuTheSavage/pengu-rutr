use super::fake::{self, Said};
use super::*;

pub(super) struct ClassImage {
    pub(super) key: u32,
    pub(super) n: u32,
    pub(super) entries: u32,
    pub(super) late_view: bool,
    pub(super) offsets: [u16; 4],
    pub(super) pages: [u16; 4],
    pub(super) slices: u16,
    pub(super) stride: u16,
    pub(super) size: u32,
    pub(super) base: u16,
}

impl Default for ClassImage {
    fn default() -> Self {
        Self {
            key: 3,
            n: 2,
            entries: 4,
            late_view: false,
            offsets: [0, 4, 6, 7],
            pages: [8, 4, 2, 1],
            slices: 1,
            stride: 0,
            size: 8 << 12,
            base: 0,
        }
    }
}

impl ClassImage {
    pub(super) fn write(&self, t: &At) -> usize {
        let class = t.class_of(self.key).0;
        let d1 = self.entries & 7 | (self.n & 7) << 24 | u32::from(self.late_view) << 27;
        // SAFETY: the tests' class table, 56 bytes an entry.
        unsafe {
            put::<u32>(class, self.key);
            put::<u32>(class + 4, d1);
            for i in 0..4 {
                put::<u16>(class + 24 + 2 * i, self.offsets[i]);
                put::<u16>(class + 32 + 2 * i, self.pages[i]);
            }
            put::<u16>(class + 40, self.slices);
            put::<u16>(class + 42, self.stride);
            put::<u32>(class + 44, self.size);
            put::<u16>(class + 48, self.base);
        }
        class
    }
}

fn texinfo_of(key: u32) -> usize {
    let texinfo = Box::leak(Box::new([0u64; 2])).as_mut_ptr() as usize;
    // SAFETY: the leaked texinfo.
    unsafe { put::<u32>(texinfo, key) };
    texinfo
}

#[test]
fn a_read_goes_to_the_layers_destination() {
    let (_memory, t) = fake::title();
    let texinfo = texinfo_of(3);
    // SAFETY: the texinfo's file byte.
    unsafe { put::<u8>(texinfo + 4, 9) };
    fake::answer("file_offset", |_| 0x1000);
    fake::answer("file_object", |a| 0xF00 + a[0]);
    t.read(streamed::HANDLE | 1, texinfo, 2, 0x10, 0x3000, 0x2000);
    let said = fake::said();
    let Said::ReadInto(handle, offset, len) = said[0] else {
        panic!("the destination is asked first: {said:?}");
    };
    assert_eq!(
        (handle, offset, len),
        (streamed::HANDLE | 1, 0x3000, 0x2000)
    );
    assert_eq!(fake::calls_of("file_offset"), [vec![texinfo as u64, 2]]);
    assert_eq!(
        fake::calls_of("file_object"),
        [vec![9]],
        "the file of byte +4"
    );
    let read = &fake::calls_of("read")[0];
    assert_eq!(read[0], 0xF09);
    assert_eq!(read[1], 0x1010, "the entry's offset and the bytes into it");
    assert_ne!(read[2], 0, "the layer's destination");
    assert_eq!((read[3], read[4]), (0, 0x2000));
}
