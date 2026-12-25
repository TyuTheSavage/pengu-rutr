//! Which executable this is, before any fixed-address hook is placed. Pure (a byte reader in, a verdict out) so it is
//! host-tested (`wears-pure`). The title is `game_scarlett_master.exe` of the Xbox version 1.0.2.1.
//!
//! Two layers: the PE header (machine, timestamp, size of image: identifies the file) and the code signatures at
//! every address a hook will touch (identifies the MAPPED image, not a copy of the file in memory, and shows that
//! the runtime has finished setting the code up). Both must hold; neither alone is enough.

/// The frame body's first bytes: `sub rsp, 0x28` (Villain Wear's frame hook is the call at `FRAME_SITE` inside it).
pub const FRAME_BODY: usize = 0x00b0_bed0;
pub const FRAME_BODY_PROLOGUE: [u8; 4] = [0x48, 0x83, 0xEC, 0x28];
pub const FRAME_SITE: usize = 0x00b0_bee3;

/// The make-the-player routine: `push rsi; push rdi; push rbx; sub rsp, 0x1c0`.
pub const CREATE_PLAYER: usize = 0x0267_38d0;
pub const CREATE_PLAYER_PROLOGUE: [u8; 10] = [0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xC0, 0x01, 0x00, 0x00];
pub const APPLY_OUTFIT: usize = 0x0277_8520;
pub const APPLY_OUTFIT_PROLOGUE: [u8; 19] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x08, 0x01, 0x00, 0x00];
pub const BUILD_PED: usize = 0x00dc_3fb0;
pub const BUILD_PED_PROLOGUE: [u8; 14] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x60];
/// The call of the dress routine in the title's wrapper `+0x19e4e60`.
pub const WRAPPER_DRESS_SITE: usize = 0x019e_4ec8;
/// The title's commit of a composed look.
pub const COMMIT: usize = 0x0277_43b0;
pub const COMMIT_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];

/// A code signature: these bytes at this RVA.
pub struct Signature {
    pub name: &'static str,
    pub rva: usize,
    pub bytes: &'static [u8],
    /// Which installer needs it: the frame hook or the look hooks.
    pub group: Group,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Frame,
    Look,
}

/// Every address a hook of ours touches, with the bytes this build has there. A call site another tool may have
/// redirected is not in here (see `CALL_SITES`).
pub const SIGNATURES: [Signature; 5] = [
    Signature { name: "frame body", rva: FRAME_BODY, bytes: &FRAME_BODY_PROLOGUE, group: Group::Frame },
    Signature { name: "APPLY_OUTFIT entry", rva: APPLY_OUTFIT, bytes: &APPLY_OUTFIT_PROLOGUE, group: Group::Look },
    Signature { name: "BUILD_PED entry", rva: BUILD_PED, bytes: &BUILD_PED_PROLOGUE, group: Group::Look },
    Signature { name: "CREATE_PLAYER entry", rva: CREATE_PLAYER, bytes: &CREATE_PLAYER_PROLOGUE, group: Group::Look },
    Signature { name: "COMMIT entry", rva: COMMIT, bytes: &COMMIT_PROLOGUE, group: Group::Look },
];

/// Call sites that must be a `call rel32` (E8). Where it goes is not part of the identity: another tool may have
/// put its own thunk there (Menyoo), which each installer handles itself.
pub const CALL_SITES: [(&str, usize, Group); 2] = [("frame hook site", FRAME_SITE, Group::Frame), ("repeat filter site", WRAPPER_DRESS_SITE, Group::Look)];

/// Checks every signature and call site of `group` (None: all) through `read(rva, buffer) -> readable`. `Err` names
/// the first one that does not match or cannot be read.
pub fn verify_group(group: Option<Group>, read: &mut dyn FnMut(usize, &mut [u8]) -> bool) -> Result<(), String> {
    for s in SIGNATURES.iter().filter(|s| group.is_none_or(|g| g == s.group)) {
        let mut b = vec![0u8; s.bytes.len()];
        if !read(s.rva, &mut b) {
            return Err(format!("{}: {:#x} is not readable", s.name, s.rva));
        }
        if b != s.bytes {
            return Err(format!("{}: bytes at {:#x} are {b:02x?}, this build has {:02x?}", s.name, s.rva, s.bytes));
        }
    }
    for (name, rva, g) in CALL_SITES.iter().filter(|c| group.is_none_or(|g| g == c.2)) {
        let _ = g;
        let mut b = [0u8; 1];
        if !read(*rva, &mut b) {
            return Err(format!("{name}: {rva:#x} is not readable"));
        }
        if b[0] != 0xE8 {
            return Err(format!("{name}: byte at {rva:#x} is {:#04x}, not a call", b[0]));
        }
    }
    Ok(())
}

/// What identifies the mapped image for the rest of the DLL (observe, runtime, overlay): the frame body and its call
/// site. The look entries are NOT required here: a tool that rewrites one of them must not make the DLL conclude the
/// game is not there; the look installer checks them itself and refuses.
pub fn verify_image(read: &mut dyn FnMut(usize, &mut [u8]) -> bool) -> Result<(), String> {
    verify_group(Some(Group::Frame), read)
}
