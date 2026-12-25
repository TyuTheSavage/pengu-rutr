use super::super::same;
use super::{Turn, at};
use pengvin_loader::replace::{Entry, ReplaceError, replace_all};
use std::sync::OnceLock;

static TURN: Turn = Turn::new(0);

const URGENT: usize = 0x745_5e70;
const WAITING: usize = 0xa02_dfb8;

struct Title {
    start: unsafe extern "win64" fn(*mut u8),
    clear_parts: unsafe extern "win64" fn(),
    release: unsafe extern "win64" fn(*mut u8, *mut u8),
}

static LOADING_TITLE: OnceLock<Title> = OnceLock::new();

unsafe extern "win64" fn start(pass: *mut u8) {
    unsafe {
        let ran = TURN.due() | (at::<u8>(URGENT) != 0);
        let title = LOADING_TITLE.get().unwrap();
        if ran {
            (title.start)(pass);
        } else {
            (title.clear_parts)();
            (title.release)(at(WAITING), std::ptr::null_mut());
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let same = |start, end, expected| unsafe { same(base, start, end, expected) };
    let known = same(
        0xca_3370,
        0xca_33d1,
        "0b9c3b9dd451257d18d01d2e378820b09710688e3590ecace12c255e8458c5e4",
    ) && same(
        0xca_33e0,
        0xca_3535,
        "c90a6d4ed783bb99a93e7e03edceee75bcaf6e3290622cbda4af0cd02f8a356a",
    ) && same(
        0x47_0a10,
        0x47_0a3a,
        "79119067744c356aa267b4edeae41fa06958ee2075f1d2fd8469eb6c8f48c16a",
    ) && same(
        0x5d_f580,
        0x5d_f5ef,
        "8f76a81991a794b297320c96fdd61f86d1f7577d1644f1990e9306408a058c97",
    ) && same(
        0x3e8_1640,
        0x3e8_168f,
        "65ec6663818f467fce02c27667f4821b6a6f9fc0589df30b35a04b53306891b8",
    ) && same(
        0x22a_1b50,
        0x22a_1b67,
        "5f8735d984856d9ea25c3376a37d96aaa5150de52080056a61cb8dc75e415f8e",
    ) && same(
        0x4a_b570,
        0x4a_b596,
        "fe242411c1951081a83946b2155a6f545afe2b2dda0d10f90d06bbbc03de96aa",
    ) && same(
        0x275_3410,
        0x275_345d,
        "e12ffdc9996626c262412686d576f6acd1067c4f45fbd2cee12be76c307d56ab",
    );
    if !known {
        tracing::warn!("loading pass: keeping the title's own");
        return Ok(());
    }
    let title = unsafe {
        Title {
            start: std::mem::transmute::<usize, unsafe extern "win64" fn(*mut u8)>(
                base + 0xca_33e0,
            ),
            clear_parts: std::mem::transmute::<usize, unsafe extern "win64" fn()>(
                base + 0x275_3410,
            ),
            release: std::mem::transmute::<usize, unsafe extern "win64" fn(*mut u8, *mut u8)>(
                base + 0x3e8_1640,
            ),
        }
    };
    if LOADING_TITLE.set(title).is_err() {
        return Ok(());
    }
    let entry = Entry {
        name: "loading_pass",
        at: base + 0xca_3390,
        expected: &[0xe9, 0x4b, 0x00, 0x00, 0x00],
        with: start as *const () as usize,
    };
    match unsafe { replace_all(&[entry], &[]) } {
        Ok(_) => Ok(()),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "loading pass: keeping the title's own");
            Ok(())
        }
    }
}
