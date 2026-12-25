use super::*;
use crate::d3d12x::descriptors::indexed::IndexedDescriptors;
use crate::resource::texture_words as words;
use pengvin_formats::texture::{Desc as ConsoleDesc, Dimension, LAYOUT_SWIZZLE, Pipes, Swizzle};

const UNNAMED: Content = Content { name_hash: 0 };
const DXGI: u32 = 28;
const SIDE: u32 = 64;
const LEVELS: u32 = 7;

fn description() -> Desc {
    let mut d = words(3, DXGI, (SIDE, SIDE), 1, LEVELS as u16);
    d[11] = LAYOUT_SWIZZLE | Swizzle::SW_4KB_S.0;
    d
}

fn console() -> Layout {
    let desc = ConsoleDesc {
        dimension: Dimension::Tex2d,
        width: SIDE,
        height: SIDE,
        depth: 1,
        mips: LEVELS,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    };
    Layout::for_gpu(&desc, Pipes::SERIES_X, 0).expect("a console layout")
}

pub(super) fn bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed;
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        chunk.copy_from_slice(&x.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes()[..chunk.len()]);
    }
    out
}

struct Source {
    tiled: Vec<u8>,
    plain: Vec<Vec<u8>>,
}

fn source(seed: u64) -> Source {
    let layout = console();
    let mut tiled = vec![0u8; layout.size as usize];
    let mut plain = Vec::new();
    for level in 0..LEVELS {
        let m = &layout.mips[level as usize];
        let row = (m.width * 4) as usize;
        let image = bytes(seed + u64::from(level), row * m.height as usize);
        layout
            .tile(&mut tiled, level, 0, &image, row, row * m.height as usize)
            .expect("tile a level");
        plain.push(image);
    }
    Source { tiled, plain }
}

fn rig() -> Front {
    let ctx = IndexedDescriptors::test_device();
    let set = Arc::new(IndexedDescriptors::for_test(ctx, 64).unwrap());
    let views = HandleViews::new(Card::Indexed(ctx, set), drop);
    let mut front = Front::new(HostTextures::new(ctx, drop), views, Maker::Here);
    front.submit = Some(Front::send);
    front
}

impl Front {
    fn send(&self) {
        static RETILER: OnceLock<GpuRetiler> = OnceLock::new();
        let ctx = IndexedDescriptors::test_device();
        let retiler = RETILER.get_or_init(|| GpuRetiler::new(ctx).unwrap());
        let mut recorded = None;
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            recorded = Some(self.record(retiler, cmd));
            Ok(())
        }).expect("the ops' submission");
        let (sent, shows) = self.submitted(recorded.unwrap());
        self.make_shows(shows, false);
        drop(sent);
    }

    fn land(&self, at: usize, bytes: &[u8]) {
        let half = bytes.len() / 2;
        for (a, b) in [(half, bytes.len()), (0, half)] {
            let into = self.model.destination(at + a, b - a);
            let Destination::Buffer(hold) = &into else {
                panic!("a read's destination is its buffer");
            };
            // SAFETY: the hold's bytes, which this request alone writes.
            unsafe { std::ptr::copy_nonoverlapping(bytes[a..].as_ptr(), hold.at(), b - a) };
            self.landed(into, true);
        }
    }
}

fn in_place(class: u64) -> Range {
    Range {
        kind: Kind::InPlace,
        texinfo: 0x1000,
        class,
        desc: description(),
        first: 0,
        size: console().size,
        levels: LEVELS,
        slices: 1,
        shifted: false,
    }
}

#[test]
fn a_mip_handle_is_handed_out_read_landed_shown_and_read_back_through_the_facade() {
    let table = rig();
    let f = &table;
    let src = source(1);
    let h = f.hand_out(&in_place(1), UNNAMED);
    assert_eq!(f.model.kind(h), Some(Kind::InPlace));
    assert_eq!(
        f.views.keys(),
        (0, 0),
        "its views' entry is open, with none yet"
    );
    let at = f.read_into(h, 0, src.tiled.len() as u64) as usize;
    assert!(f.model.reads_pending(h));
    table.land(at, &src.tiled);
    assert!(
        !f.model.reads_pending(h),
        "landed and staged on the landing thread"
    );
    assert_eq!(f.try_level(h, 0, 0).unwrap(), None, "not yet: not issued");
    f.issued(h);
    assert_eq!(f.try_level(h, 0, 0).unwrap(), None, "not yet: not sent");
    table.send();
    assert_eq!(f.model.shown(h).map(|(first, _)| first), Some(0));
    for level in 0..LEVELS {
        let plain = f.try_level(h, level, 0).unwrap().expect("sent");
        assert_eq!(plain.bytes, src.plain[level as usize], "level {level}");
    }
    assert_eq!(f.level(h, 3, 0).unwrap().bytes, src.plain[3]);
    assert!(matches!(
        f.level(h, LEVELS, 0),
        Err(ReadError::NotHeld { .. })
    ));
    let s = f.stats();
    assert_eq!(s.handed_out, [0, 1, 0]);
    assert_eq!(
        (s.reads_asked, s.issued, s.reads),
        (1, 1, LEVELS as u64 + 1)
    );
    assert_eq!((s.not_yet, s.reads_flushed, s.refused[2]), (2, 0, 1));
    assert_eq!((s.shows, s.hosts.uploads), (1, 1));
    f.release(&[h]);
    assert_eq!(f.model.kind(h), None);
    assert!(matches!(
        f.try_level(h, 0, 0),
        Err(ReadError::NotShown { .. })
    ));
    let s = f.stats();
    assert_eq!((s.released, s.refused[0]), (1, 1));
    assert_eq!(s.hosts.made, s.hosts.destroyed, "every texture let go");
}

#[test]
fn a_loaded_handle_is_staged_from_its_bytes_and_shown_at_the_next_submission() {
    let table = rig();
    let f = &table;
    let src = source(2);
    let h = f.hand_out_loaded(Loaded {
        texture: 0x2000,
        desc: description(),
        bytes: &|| &src.tiled,
        row_prefix: 256,
    }).unwrap();
    assert_eq!(f.model.kind(h), Some(Kind::Loaded));
    assert_eq!(
        f.try_level(h, 0, 0).unwrap(),
        None,
        "not yet: its show not sent"
    );
    assert_eq!(f.row_prefix(h, 256).as_deref(), Some(&src.tiled[..256]));
    assert_eq!(f.row_prefix(h, 512), None, "a prefix shorter than asked");
    table.send();
    for level in 0..LEVELS {
        let plain = f.try_level(h, level, 0).unwrap().expect("sent");
        assert_eq!(plain.bytes, src.plain[level as usize], "level {level}");
    }
    let first = f.cached_level0(h).unwrap();
    assert_eq!(first.bytes, src.plain[0]);
    assert!(
        Arc::ptr_eq(&first, &f.cached_level0(h).unwrap()),
        "read once"
    );
    assert_eq!(f.stats().handed_out, [0, 0, 1]);
    assert_eq!(f.stats().premises, [0; 7]);
    f.release(&[h]);
    assert_eq!(f.row_prefix(h, 16), None);
    assert!(f.cached_level0(h).is_err());
}
