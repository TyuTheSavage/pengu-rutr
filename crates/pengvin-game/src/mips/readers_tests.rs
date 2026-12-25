
use super::super::fake::{self, Memory, Said, plain};
use super::*;

const H: u64 = streamed::HANDLE | 0x61;

fn setup() -> (Memory, At) {
    let (memory, t) = fake::title();
    fake::answer("bits_per_element", |_| 32);
    fake::answer("row_pitch", |_| 8);
    fake::answer("slice_pitch", |_| 16);
    fake::answer("level_extent", |_| 2);
    fake::answer("level_depth", |_| 1);
    (memory, t)
}

fn texture(memory: &mut Memory, address: u64) -> usize {
    let tex = memory.alloc(0x80);
    // SAFETY: the tests' title memory.
    unsafe {
        put::<u16>(tex + 0xE, 0x88);
        put::<u64>(tex + 0x18, address);
        put::<u16>(tex + 0x38, 2);
        put::<u16>(tex + 0x3A, 2);
        put::<u16>(tex + 0x3C, 1);
        put::<u8>(tex + 0x3E, 1);
        put::<u8>(tex + 0x3F, 28);
        put::<u8>(tex + 0x42, 1);
    }
    tex
}

fn loaded(handle: u64) {
    fake::layer(|l| l.kinds.insert(handle, Kind::Loaded));
}

fn title_layout(memory: &mut Memory, t: &At, entry: usize) -> usize {
    let layout = memory.alloc(72);
    // SAFETY: the tests' title memory.
    unsafe {
        put::<u32>(layout + 20, 0);
        put::<u32>(layout + 32, 8);
        put::<u32>(layout + 40, 2);
        put::<usize>(t.m.globals.view_layouts + 8 * entry, layout);
    }
    layout
}

fn global_texture(t: &At, index: usize, texture: usize) {
    let crate::hooks::ViewTexture::Global(at) = t.m.fills[index].texture else {
        panic!("fill {index} finds its texture by a getter");
    };
    // SAFETY: the tests' title global.
    unsafe { put::<usize>(at, texture) };
}

fn view(t: &At, index: usize) -> (u64, u64, usize) {
    let view = t.m.fills[index].view;
    // SAFETY: the tests' title view.
    unsafe { (get(view + 8), get(view + 16), get(view + 24)) }
}

#[test]
fn a_fill_of_a_loaded_texture_gives_its_view_the_level_laid_out_by_a_layout_of_ours() {
    let (mut memory, t) = setup();
    let tex = texture(&mut memory, H);
    loaded(H);
    let image = plain(2, 2, 4, 1);
    fake::layer(|l| l.levels.insert((H, 0), image.clone()));
    let title = title_layout(&mut memory, &t, 8);
    global_texture(&t, 0, tex);
    assert_eq!(fill(&t, 0), Ok(()));
    let (texels, size, layout) = view(&t, 0);
    assert_eq!(size, 2 << 32 | 2);
    assert_ne!(layout, title, "a layout of the group's");
    // SAFETY: the group's layout object and the image it kept.
    unsafe {
        let l = &*(layout as *const PlainLayout);
        assert_eq!((l.level, l.row, l.rows, l.size), (0, 8, 2, 16));
        let laid = std::slice::from_raw_parts(texels as *const u8, 16);
        assert_eq!(laid, image.bytes.as_slice());
    }
    assert!(matches!(fake::said().as_slice(), [Said::Level(H, 0, 0)]));
}

#[test]
fn the_ramps_image_outlives_a_release_until_the_sampling_threads_next_sample() {
    let (_memory, t) = setup();
    let other = H + 1;
    loaded(H);
    loaded(other);
    let image = plain(2, 2, 4, 3);
    fake::layer(|l| {
        l.levels.insert((H, 0), image.clone());
        l.levels.insert((other, 0), plain(2, 2, 4, 0x40));
    });
    let at = ramp_address_with(&t, H, 0).expect("sampled");
    let kept = Arc::downgrade(locked(&t.state.ramp).get(&H).expect("kept by handle"));
    locked(&t.state.ramp).remove(&H);
    assert!(kept.upgrade().is_some(), "the sampling thread still holds it");
    // SAFETY: the ramp's image, 16 bytes, still held.
    let laid = unsafe { std::slice::from_raw_parts(at as *const u8, 16) };
    assert_eq!(laid, image.bytes.as_slice());
    ramp_address_with(&t, other, 0).expect("sampled");
    assert!(kept.upgrade().is_none(), "gone once no sample can read it");
}
