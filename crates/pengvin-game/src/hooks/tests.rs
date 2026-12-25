use super::*;

struct Synthetic(Vec<u8>);

impl Synthetic {
    fn of(hooks: &Hooks) -> Self {
        let mut image = vec![
            0u8;
            hooks
                .checks()
                .iter()
                .map(|c| c.rva + c.expect.len())
                .max()
                .unwrap()
        ];
        for c in hooks.checks() {
            image[c.rva..c.rva + c.expect.len()].copy_from_slice(c.expect);
        }
        Self(image)
    }
}

impl Image for Synthetic {
    fn bytes_at(&self, rva: usize, len: usize) -> Option<&[u8]> {
        self.0.get(rva..rva.checked_add(len)?)
    }
}

fn retail() -> &'static Hooks {
    identify(crate::RETAIL_BLAKE3).expect("a table for the retail build").0
}

fn refusal(hooks: &Hooks, rva: usize) -> Mismatch {
    let mut image = Synthetic::of(hooks);
    image.0[rva] ^= 1;
    let HookError::Mismatch(mut all) = hooks.verify(&image).unwrap_err() else {
        panic!("a mismatch")
    };
    assert_eq!(all.len(), 1);
    all.remove(0)
}

#[test]
fn one_wrong_byte_refuses_and_names_the_entry() {
    let broken = retail().stream_pager.unwrap().alloc_map;
    let m = refusal(retail(), broken.rva + 2);
    assert_eq!((m.group, m.entry.as_str(), m.rva), ("stream_pager", "alloc_map", broken.rva));
    assert_eq!(m.expected, broken.entry);
    assert!(m.to_string().starts_with("stream_pager.alloc_map at "));
}

#[test]
#[ignore = "reads the configured retail executable"]
fn the_configured_retail_image_passes_every_check_and_holds_the_drawable_vtable() {
    let game = pengvin_core::paths::configured("game").expect("game in config.toml");
    let data = std::fs::read(game.join("game_scarlett_master.exe")).expect("the executable");
    let image = FileImage::parse(&data).expect("a PE32+ image");
    let hooks = for_build(&blake3::hash(&data).to_hex(), &image).unwrap();
    let mesh = hooks.tree_lod.unwrap().mesh.target();
    // The drawable guard in tree_lod.rs must identify the class whose
    // mesh and fade methods call the two verified scale sites.
    for (slot, method) in [
        (0x60, 0x4EC_70C0),
        (0x178, 0x4E6_5350),
        (0x180, mesh),
        (0x188, hooks.tree_lod.unwrap().mesh_bands.rva),
    ] {
        let bytes = image.bytes_at(0x646_D6D0 + slot, 8).unwrap();
        assert_eq!(bytes, (0x140000000_u64 + method as u64).to_le_bytes());
    }
}

/// Every relative branch an executable section's bytes could hold, decoded at every byte offset
/// (so more than the code holds): `(source rva, target rva)`.
fn branches(data: &[u8], rva: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..data.len()).filter_map(move |i| {
        let b = &data[i..];
        let rel8 = |n: usize| Some((*b.get(n - 1)? as i8 as isize, n));
        let rel32 = |n: usize| Some((i32::from_le_bytes(b.get(n - 4..n)?.try_into().ok()?) as isize, n));
        let (d, n) = match b {
            [0xE8 | 0xE9, ..] => rel32(5)?,
            [0x0F, 0x80..=0x8F, ..] => rel32(6)?,
            [0xEB | 0x70..=0x7F | 0xE0..=0xE3, ..] => rel8(2)?,
            _ => return None,
        };
        Some((rva + i, (rva + i + n).wrapping_add_signed(d)))
    })
}

/// The branch forms the scan finds inside the sites that are no branch: a byte in the middle of
/// another instruction, `(its rva, that instruction's rva and bytes)`. Each `0x78` reads as
/// `js rel8`, `0x7a` as `jp rel8`, `0xe0` as `loopne rel8`.
const NOT_BRANCHES: [(usize, usize, &[u8]); 5] = [
    // `sub rsp, 0x78` in grcVertexBuffer_WritePackedVertex's prologue: its immediate.
    (0x9B_23CF, 0x9B_23CC, &[0x48, 0x83, 0xEC, 0x78]),
    // `movabs rdi, 0xe0c12d7a5d4884c5` in sub_141330a50 (0x141330a70), the hash both its
    // vtable calls take: two bytes of its immediate.
    (0x133_0A76, 0x133_0A70, &[0x48, 0xBF, 0xC5, 0x84, 0x48, 0x5D, 0x7A, 0x2D, 0xC1, 0xE0]),
    (0x133_0A79, 0x133_0A70, &[0x48, 0xBF, 0xC5, 0x84, 0x48, 0x5D, 0x7A, 0x2D, 0xC1, 0xE0]),
    // `vmovaps xmm12, [rsp+0x140]` and `vmovaps xmm13, [rsp+0x150]` of the tracked build's
    // exit: their VEX prefix's second byte.
    (0x336_1D0C, 0x336_1D0B, &[0xC5, 0x78, 0x28, 0xA4, 0x24, 0x40, 0x01, 0x00, 0x00]),
    (0x336_1D15, 0x336_1D14, &[0xC5, 0x78, 0x28, 0xAC, 0x24, 0x50, 0x01, 0x00, 0x00]),
];

/// No relative branch of the retail executable lands inside a title-write site past its first
/// byte, where the call or jump over it would be cut in two: every branch form found there is a
/// byte inside one of [`NOT_BRANCHES`]. Ignored by default, so a run that did not scan is not
/// counted as a pass; `cargo test -- --ignored` runs it and fails when config.toml names no game.
#[test]
#[ignore = "scans the title's executable in config.toml's game"]
fn the_title_write_sites_are_no_branch_target_in_the_retail_executable() {
    let game = pengvin_core::paths::configured("game").expect("game in config.toml");
    let path = game.join("game_scarlett_master.exe");
    let data = std::fs::read(&path).expect("the executable");
    let image = FileImage::parse(&data).expect("a PE32+ image");
    for (from, start, bytes) in NOT_BRANCHES {
        assert_eq!(image.bytes_at(start, bytes.len()), Some(bytes), "{start:#x}");
        assert!(start < from && from < start + bytes.len(), "{from:#x} inside the instruction");
    }
    let info = &image.info;
    let sites: Vec<(&str, std::ops::Range<usize>)> = retail()
        .title_writes
        .unwrap()
        .sites()
        .iter()
        .map(|(name, s)| (*name, s.site() + 1..s.site() + s.len))
        .collect();
    const EXECUTE: u32 = 0x2000_0000;
    let mut into = Vec::new();
    let mut scanned = 0;
    for s in info.sections.iter().filter(|s| s.characteristics & EXECUTE != 0) {
        let raw = s.file_offset as usize..(s.file_offset as usize + s.file_size.min(s.virtual_size) as usize);
        for (from, to) in branches(&data[raw], s.rva as usize) {
            scanned += 1;
            if let Some((name, _)) = sites.iter().find(|(_, inside)| inside.contains(&to)) {
                into.push((from, format!("{name}: {from:#x} -> {to:#x}")));
            }
        }
    }
    assert!(scanned > 1_000_000, "the code sections scanned ({scanned} branch forms)");
    let known: Vec<usize> = NOT_BRANCHES.iter().map(|n| n.0).collect();
    let found: Vec<usize> = into.iter().map(|i| i.0).collect();
    assert_eq!(found, known, "branch forms into sites: {into:#?}");
}
