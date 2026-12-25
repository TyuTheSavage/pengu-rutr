use std::cell::RefCell;
use std::rc::Rc;

use super::super::fake::{self, Memory, Said};
use super::*;

const H: u64 = streamed::HANDLE | 0x51;

struct Placing {
    tex: usize,
    srv: usize,
    bytes: Vec<u8>,
}

fn placing(memory: &mut Memory, size: u32, dim: u8) -> Placing {
    let tex = memory.alloc(0x80);
    let srv = memory.alloc(0x20);
    let bytes: Vec<u8> = (0..size).map(|i| i as u8).collect();
    let at = memory.alloc(size as usize);
    // SAFETY: the tests' title memory.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        put::<u32>(tex + 8, size);
        put::<u16>(tex + 0xC, 0x7001);
        put::<u16>(tex + 0xE, 0x88);
        put::<u64>(tex + 0x18, at as u64);
        put::<usize>(tex + 0x28, srv);
        put::<u16>(tex + 0x38, 13);
        put::<u16>(tex + 0x3A, 1);
        put::<u16>(tex + 0x3C, 1);
        put::<u8>(tex + 0x3E, dim);
        put::<u8>(tex + 0x3F, 28);
        put::<u8>(tex + 0x42, 5);
        put::<u16>(tex + 0x4C, 0x2A);
    }
    Placing { tex, srv, bytes }
}

type Placed = Rc<RefCell<Vec<(u64, u64)>>>;

fn setup() -> (Memory, At, Placed) {
    let (memory, t) = fake::title();
    // SAFETY: the tracked global.
    unsafe { put::<u16>(t.m.globals.tracked, 10) };
    fake::answer("plain_size", |_| 0);
    fake::answer("d3d_desc", |a| {
        describe(a[0] as usize, 2, (133, 1), 28, 1);
        0
    });
    let placed = Rc::new(RefCell::new(Vec::new()));
    let seen = placed.clone();
    fake::answer("create_resource", move |a| {
        // SAFETY: the texture and the placement block ours handed the stand-in.
        unsafe {
            let (address, size) = (
                get::<u64>(a[1] as usize + 0x10),
                get::<u64>(a[1] as usize + 0x18),
            );
            seen.borrow_mut().push((address, size));
            put::<u64>(a[0] as usize + 0x18, address);
        }
        1
    });
    (memory, t, placed)
}

#[test]
fn a_loaded_texture_is_handed_out_with_its_bytes_and_placed_at_the_handle() {
    let (mut memory, t, placed) = setup();
    let p = placing(&mut memory, 0x40, 1);
    // SAFETY: the title's 16 bytes of every level and slice.
    unsafe { put::<[u8; 16]>(t.m.globals.view_params_all, [9; 16]) };
    let params = Rc::new(RefCell::new((0, 0)));
    let seen = params.clone();
    fake::answer("view_params_clamp", move |a| {
        // SAFETY: the parameters block ours handed the stand-in.
        *seen.borrow_mut() = unsafe { (get::<u32>(a[2] as usize), get::<u32>(a[2] as usize + 4)) };
        0
    });
    assert_eq!(init_loaded_with(&t, p.tex, 0x3333), Ok(p.tex as u64));
    let said = fake::said();
    let Said::HandOutLoaded {
        texture,
        desc,
        bytes,
        row_prefix,
    } = &said[0]
    else {
        panic!("a loaded hand-out first: {said:?}");
    };
    assert_eq!(*texture, p.tex);
    assert_eq!(desc[8], 28, "the title's description of the texture");
    assert_eq!(*bytes, p.bytes, "count * stride bytes at its memory");
    assert_eq!(*row_prefix, 32, "one row of eight words");
    let handle = streamed::HANDLE | 1;
    assert_eq!(placed.borrow()[..], [(handle, 0x40)]);
    assert_eq!(said.len(), 1, "named by the memory field: kept");
    assert_eq!(fake::calls_of("place_base"), [vec![p.tex as u64, 0x3333]]);
    // SAFETY: the texture and its view object.
    unsafe {
        assert_eq!(get::<usize>(p.tex), t.m.globals.loaded_vtable);
        assert_eq!(get::<u64>(p.tex + 0x18), handle);
        assert_eq!(get::<usize>(p.srv + 8), p.tex);
        assert_eq!(get::<u8>(p.srv + 0x10), 0x41, "a 2D view of one slice");
        assert_eq!(get::<u32>(p.srv + 0x12), u32::MAX);
    }
    assert_eq!(fake::calls_of("view_params_clamp")[0][0], p.tex as u64);
    assert_eq!(
        *params.borrow(),
        (0x2A, 0x0909_0909),
        "word +0x4C, every level and slice"
    );
    assert_eq!(fake::calls_of("view_alloc").len(), 1, "the view written");
    assert!(fake::calls_of("alloc_state_track").is_empty());
}

fn describe(at: usize, dimension: u32, (width, height): (u64, u32), format: u32, samples: u32) {
    // SAFETY: the 56-byte block ours handed the stand-in.
    unsafe {
        put::<u32>(at, dimension);
        put::<u64>(at + 16, width);
        put::<u32>(at + 24, height);
        put::<u32>(at + 28, 0x1_0001);
        put::<u32>(at + 32, format);
        put::<u32>(at + 36, samples);
    }
}

fn releasing(memory: &mut Memory, memory_at: u64, flags: u16) -> usize {
    let tex = memory.alloc(0x80);
    // SAFETY: the tests' title memory.
    unsafe {
        put::<u16>(tex + 0x10, flags);
        put::<u32>(tex + 0x14, 0xD00D);
        put::<u64>(tex + 0x18, memory_at);
        put::<u64>(tex + 0x20, 0xAB00);
    }
    tex
}

#[test]
fn a_released_texture_gives_up_its_parts_and_its_loaded_handle() {
    let (mut memory, t, _) = setup();
    fake::layer(|l| {
        l.kinds.insert(H, Kind::Loaded);
    });
    locked(&t.state.ramp).insert(H, Arc::from(vec![1u8]));
    let tex = releasing(&mut memory, H, 0x41);
    let parts = Rc::new(RefCell::new(Vec::new()));
    let seen = parts.clone();
    fake::answer("release_parts", move |a| {
        *seen.borrow_mut() = (0..0x18)
            .map(|i| unsafe { get::<u8>(a[0] as usize + i) })
            .collect();
        0
    });
    assert_eq!(release_with(&t, tex), Ok(0));
    let parts = parts.borrow();
    assert_eq!(parts[..8], 0xAB00u64.to_le_bytes(), "the resource object");
    assert_eq!(parts[8..16], [0; 8], "no owned memory (flag 4 clear)");
    assert_eq!(parts[0x10..0x14], 0xD00Du32.to_le_bytes());
    assert_eq!((parts[0x14], parts[0x15]), (1, 1), "flags & 3, flag 0x40");
    // SAFETY: the texture's fields.
    unsafe {
        assert_eq!(get::<u64>(tex + 0x20), 0);
        assert_eq!(get::<u64>(tex + 0x18), H, "left as the title leaves it");
    }
    assert!(matches!(fake::said()[..], [Said::Release(H)]));
    assert!(
        locked(&t.state.ramp).is_empty(),
        "the ramp's image of it goes"
    );
}
