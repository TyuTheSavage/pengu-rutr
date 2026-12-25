use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};
use pengvin_loader::{detour, near::absolute_jump};

const INACTIVE: Site = Site {
    at: 0x69_af23,
    what: "an entity's inactive component test",
    bytes: &[0xf6, 0x40, 0x20, 1, 0x0f, 0x94, 0xc0],
};
const WRITHE: Site = Site {
    at: 0x44f_41a4,
    what: "a ped's writhing state",
    bytes: &[0x8a, 0x80, 0x5d, 0x0e, 0, 0, 0x24, 0x40, 0xc0, 0xe8, 6],
};
const INHERIT: Site = Site {
    at: 0x8_f25b,
    what: "an entity's source for inherited opacity",
    bytes: &[
        0x45, 0x84, 0xff, 0x4c, 0x8d, 0xaf, 0xc4, 0, 0, 0, 0x4c, 0x0f, 0x44, 0xe3, 0x49, 0x8b, 0x44, 0x24, 0x28,
    ],
};
const LOCAL: Site = Site {
    at: 0x8_f2cd,
    what: "an entity's update without inherited opacity",
    bytes: &[0x48, 0x85, 0xf6, 0x0f, 0x84, 0xec, 0, 0, 0],
};

fn component_test(site: &Site, read_len: u8) -> Vec<u8> {
    let mut code = vec![0x48, 0x85, 0xc0, 0x74, read_len];
    code.extend(site.bytes);
    code.push(0xc3);
    code
}

fn opacity(base: usize) -> Vec<u8> {
    let (test, rest) = INHERIT.bytes.split_at(3);
    let (destination, source) = rest.split_at(7);
    let local = absolute_jump(base + LOCAL.at);
    let mut code = test.to_vec();
    code.extend(source);
    code.extend([0x48, 0x85, 0xc0, 0x75, local.len() as u8]);
    code.extend(local);
    code.extend(destination);
    code.extend(absolute_jump(base + INHERIT.at + INHERIT.bytes.len()));
    code
}

pub unsafe fn install(base: usize, size: usize) {
    for (site, read_len) in [(&INACTIVE, 4), (&WRITHE, 6)] {
        if unsafe { matches(base, size, site) } != Patched::Done {
            tracing::warn!(what = site.what, "entity components: the title's instructions were not recognized");
            continue;
        }
        let code = component_test(site, read_len);
        if let Err(error) = unsafe { detour::call_stub(base + site.at, site.bytes, &code) } {
            tracing::warn!(?error, what = site.what, "entity components: could not check for a missing component");
        }
    }
    for site in [&INHERIT, &LOCAL] {
        if unsafe { matches(base, size, site) } != Patched::Done {
            tracing::warn!(what = site.what, "entity components: the title's instructions were not recognized");
            return;
        }
    }
    if let Err(error) = unsafe { detour::jump_stub(base + INHERIT.at, INHERIT.bytes, &opacity(base)) } {
        tracing::warn!(?error, "entity components: could not check for a missing opacity source");
    }
}
