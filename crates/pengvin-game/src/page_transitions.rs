use std::sync::atomic::{AtomicUsize, Ordering};

use pengvin_loader::detour;

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

const PLAY: Site = Site {
    at: 0x2a2_ecf0,
    what: "a page container's transition",
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x89, 0xcb, 0x48, 0x89,
        0xd1, 0x44, 0x89, 0xc7, 0x48, 0x89, 0xd6, 0xe8, 0x42, 0x3f, 0xad, 0xfe, 0x48, 0x8b, 0x8b, 0x08, 0x03, 0x00,
        0x00, 0xe8, 0x26, 0xd3, 0xff, 0xff, 0x48, 0x85, 0xc0, 0x0f, 0x84, 0x94, 0x00, 0x00, 0x00, 0x8b, 0x8b, 0xd8,
        0x02, 0x00, 0x00, 0x48, 0x8b, 0x93, 0xe0, 0x02, 0x00, 0x00, 0x49, 0x89, 0xc7, 0x4c, 0x8d, 0xb3, 0xd8, 0x02,
        0x00, 0x00, 0xe8, 0x61, 0x91, 0xb6, 0xfd, 0x84, 0xc0, 0x74, 0x08, 0x4c, 0x89, 0xf1, 0xe8, 0x75, 0x59, 0x00,
        0xff,
    ],
};
const ENTERS: Site = Site {
    at: 0x2a2_e99a,
    what: "a page container's call for the page that comes in",
    bytes: &[0xe8, 0x51, 0x03, 0x00, 0x00],
};
const LEAVES: Site = Site {
    at: 0x2a2_ebee,
    what: "a page container's call for the page that goes out",
    bytes: &[0xe8, 0xfd, 0x00, 0x00, 0x00],
};
const WIDGET_OF: Site = Site {
    at: 0x2a2_c040,
    what: "the widget a reference names",
    bytes: &[
        0x48, 0x85, 0xc9, 0x74, 0x09, 0x48, 0x8b, 0x49, 0x08, 0xe9, 0x12, 0x53, 0xb6, 0xfd, 0x31, 0xc0, 0xc3,
    ],
};
const ANIMATIONS_OF: Site = Site {
    at: 0x1a3_47f0,
    what: "the animations of a widget's screen",
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0xe8, 0x77, 0x77, 0xd3, 0xfe, 0x48, 0x89, 0xc1, 0x48, 0x83, 0xc4, 0x28, 0xe9, 0x6b,
        0x8c, 0x8d, 0x03,
    ],
};

const PLAYING: usize = 0x2d8;
const ANIMATED: usize = 0x308;

#[repr(C)]
struct Playing {
    id: u32,
    animations: usize,
}

const NOTHING: Playing = Playing { id: u32::MAX, animations: 0 };

type Play = unsafe extern "win64" fn(usize, usize, u32);
type Lookup = unsafe extern "win64" fn(usize) -> usize;

static BASE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn play(container: usize, started: usize, name: u32) {
    let base = BASE.load(Ordering::Acquire);
    let widget_of = unsafe { std::mem::transmute::<usize, Lookup>(base + WIDGET_OF.at) };
    let animations_of = unsafe { std::mem::transmute::<usize, Lookup>(base + ANIMATIONS_OF.at) };
    let original = unsafe { std::mem::transmute::<usize, Play>(base + PLAY.at) };
    unsafe {
        let animated = widget_of(*((container + ANIMATED) as *const usize));
        let playing = (container + PLAYING) as *mut Playing;
        if animated != 0 && (*playing).animations != 0 && (*playing).animations != animations_of(animated) {
            *playing = NOTHING;
            tracing::info!("page transitions: a page moved to another screen, its last animation is forgotten");
        }
        original(container, started, name);
    }
}

pub unsafe fn install(base: usize, size: usize) {
    for site in [&PLAY, &ENTERS, &LEAVES, &WIDGET_OF, &ANIMATIONS_OF] {
        if unsafe { matches(base, size, site) } != Patched::Done {
            tracing::warn!(what = site.what, "page transitions: the title's bytes are not the ones expected (another build?)");
            return;
        }
    }
    BASE.store(base, Ordering::Release);
    for call in [&ENTERS, &LEAVES] {
        let bytes = call.bytes.first_chunk().unwrap();
        if let Err(error) = unsafe { detour::call_site(base + call.at, bytes, play as *const () as usize) } {
            tracing::warn!(%error, what = call.what, "page transitions: a page that moved between screens can end the title");
        }
    }
}
