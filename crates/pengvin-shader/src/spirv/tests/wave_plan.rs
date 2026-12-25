//! The wave plan for compute (`NV11a`): which 64-lane programs run as two plain 32-lane waves,
//! and those that do give the console's lanes, each module run as 32-lane subgroups against the
//! GFX10 interpreter running whole 64-lane waves.

use crate::gfx10::NULL;
use crate::harness::asm::Arg;

use super::super::cfg::Cfg;
use super::super::ops::{CAP_VULKAN_MEMORY_MODEL, OP_CAPABILITY};
use super::super::wave64::Wave64Vars;
use super::super::{ShaderOptions, Target, Wave64};
use super::{Item, asm, checked, console_lanes, link, stored_lanes, sopp, spirv_insts, store_by_lane, words_to_bytes};
use Item::{Br, I, L};

const OUT: u64 = 0x2000_0000;

fn a(name: &str, dst: Option<Arg>, src: &[Arg]) -> Item {
    I(asm(name, dst, src))
}

/// `items`, then `v2` stored at `OUT + 4 * v0`, then `s_endpgm`.
fn program(mut items: Vec<Item>) -> Vec<u8> {
    items.push(I(store_by_lane(4, 2, OUT)));
    words_to_bytes(&link(&items))
}

fn options(threads: u32) -> ShaderOptions {
    ShaderOptions {
        target: Target {
            wave64: Wave64::Paired,
            ..Target::default()
        },
        vgprs: 16,
        workgroup_size: [threads, 1, 1],
        ..ShaderOptions::default()
    }
}

fn apart(code: &[u8]) -> bool {
    let opts = options(128);
    let cfg = Cfg::build(code, true, opts.vgprs).unwrap();
    Wave64Vars::analyze(&cfg, &opts, &Default::default()).halves
}

/// Every lane's `v2` from the interpreter, whole 64-lane waves with every lane on.
fn console(code: &[u8], threads: usize) -> Vec<u32> {
    console_lanes(code, true, threads, &[], &[2]).remove(0)
}

/// Every invocation's `v2` from the module, run as 32-lane subgroups.
fn host(code: &[u8], threads: usize) -> Vec<u32> {
    run(&checked(code, &options(threads as u32)).words, threads)
}

/// The module's `v2` for the group's `threads`, every invocation of its whole 64-lane waves run:
/// each lane of the group stores its word once, and the padding nothing. A padding invocation's
/// `v0` wraps onto a lane of the group, so a store of the padding would be a second one there.
fn run(words: &[u32], threads: usize) -> Vec<u32> {
    stored_lanes(words, threads.next_multiple_of(64), threads, OUT)
}

/// `code`'s `v2` under the plan: the plan takes it, and the translation lowers it as the halves'
/// plain waves, without the Vulkan memory model that `Wave64::Paired` enables.
fn planned(code: &[u8], threads: usize, opts: &ShaderOptions) -> Vec<u32> {
    let words = checked(code, opts).words;
    let paired = spirv_insts(&words)
        .iter()
        .any(|&(op, a)| op == OP_CAPABILITY && a[0] == CAP_VULKAN_MEMORY_MODEL);
    assert!(!paired, "the translation lowers the halves");
    run(&words, threads)
}

/// An `s_cbranch_execz` on an exec nothing writes, around an arm that writes lanes only: the
/// shape the plan keeps. `vcc` (lanes past `edge`) picks the lanes the arm's result reaches.
fn exec_diamond(edge: u32) -> Vec<u8> {
    program(vec![
        a("v_mov_b32", Some(Arg::V(2)), &[Arg::Code(128)]),
        a("v_cmp_lt_u32", None, &[Arg::Lit(edge), Arg::V(0)]),
        Br(0x08, "skip"), // s_cbranch_execz
        a("v_add_nc_u32", Some(Arg::V(2)), &[Arg::Code(135), Arg::V(0)]),
        a("v_cndmask_b32", Some(Arg::V(2)), &[Arg::Code(128), Arg::V(2)]),
        L("skip"),
    ])
}

/// A branch on vcc around an arm that writes lanes only (no exec write, no scalar write), which
/// the plan refuses: each half would test its own 32 bits of `vcc`.
fn diamond(edge: u32) -> Vec<u8> {
    program(vec![
        a("v_mov_b32", Some(Arg::V(2)), &[Arg::Code(128)]),
        a("v_cmp_lt_u32", None, &[Arg::Lit(edge), Arg::V(0)]),
        Br(0x06, "skip"), // s_cbranch_vccz
        a("v_add_nc_u32", Some(Arg::V(2)), &[Arg::Code(135), Arg::V(0)]),
        L("skip"),
    ])
}

#[test]
fn a_program_whose_halves_never_meet_runs_as_plain_waves_and_matches_the_console() {
    for (name, code, threads) in [
        ("execz diamond, lanes past 20", exec_diamond(20), 128),
        ("execz diamond, lanes past 70", exec_diamond(70), 128),
        ("execz diamond, a part wave", exec_diamond(10), 100),
        ("execz diamond, a group of 32", exec_diamond(10), 32),
        ("execz diamond, a group of 96", exec_diamond(10), 96),
    ] {
        let host = planned(&code, threads, &options(threads as u32));
        assert_eq!(host, console(&code, threads), "{name}");
    }
}

/// Shapes of masks the plan takes, each lane past `edge` (20, a lane of each half; 40, of the
/// high half) given `v0 + 7` and the rest 0: a saveexec and its restore with no branch on exec,
/// lane selects from masks built by mask operations, and an exec narrowed and restored.
#[test]
fn the_planned_shapes_of_masks_match_the_console() {
    let add = || {
        a("v_add_nc_u32", Some(Arg::V(3)), &[Arg::Code(135), Arg::V(0)])
    };
    let past = |edge: u32| a("v_cmp_lt_u32", None, &[Arg::Lit(edge), Arg::V(0)]);
    let select = |mask: Arg| {
        a("v_cndmask_b32", Some(Arg::V(2)), &[Arg::Code(128), Arg::V(3), mask])
    };
    let zero = || a("v_mov_b32", Some(Arg::V(2)), &[Arg::Code(128)]);
    for edge in [20, 40] {
        let shapes: [(&str, Vec<Item>); 4] = [
            (
                "s_and_saveexec_b64, then exec restored",
                vec![
                    zero(),
                    past(edge),
                    a("s_and_saveexec_b64", Some(Arg::S(8)), &[Arg::S(106)]),
                    a("v_add_nc_u32", Some(Arg::V(2)), &[Arg::Code(135), Arg::V(0)]),
                    a("s_mov_b64", Some(Arg::S(126)), &[Arg::S(8)]),
                ],
            ),
            (
                "a lane select from s_and_b64 of exec and vcc",
                vec![
                    add(),
                    past(edge),
                    a("s_and_b64", Some(Arg::S(2)), &[Arg::S(126), Arg::S(106)]),
                    select(Arg::S(2)),
                ],
            ),
            (
                "a lane select from s_andn2_b64 of exec and an inverted compare",
                vec![
                    add(),
                    a("v_cmp_ge_u32", Some(Arg::S(4)), &[Arg::Lit(edge), Arg::V(0)]),
                    a("s_andn2_b64", Some(Arg::S(2)), &[Arg::S(126), Arg::S(4)]),
                    select(Arg::S(2)),
                ],
            ),
            (
                "exec narrowed by s_and_b64, then restored from a copy",
                vec![
                    zero(),
                    past(edge),
                    a("s_mov_b64", Some(Arg::S(8)), &[Arg::S(126)]),
                    a("s_and_b64", Some(Arg::S(126)), &[Arg::S(126), Arg::S(106)]),
                    a("v_add_nc_u32", Some(Arg::V(2)), &[Arg::Code(135), Arg::V(0)]),
                    a("s_mov_b64", Some(Arg::S(126)), &[Arg::S(8)]),
                ],
            ),
        ];
        let expected: Vec<u32> = (0..128).map(|l| if l > edge { l + 7 } else { 0 }).collect();
        for (name, items) in shapes {
            let code = program(items);
            assert_eq!(
                console(&code, 128),
                expected,
                "{name}, past {edge}: the console"
            );
            assert_eq!(
                planned(&code, 128, &options(128)),
                expected,
                "{name}, past {edge}"
            );
        }
    }
}

/// `v_mov_b32_dpp v2, v0` with control `ctrl`, `row_mask`, every bank, and `bound_ctrl` (a lane
/// whose source is outside its row reads 0).
fn dpp(ctrl: u32, row_mask: u32) -> Item {
    let I(w) = a("v_mov_b32", Some(Arg::V(2)), &[Arg::V(0)]) else {
        unreachable!()
    };
    I(vec![
        w[0] & !0x1FF | 0xFA,
        row_mask << 28 | 0xF << 24 | 1 << 19 | ctrl << 8,
    ])
}

/// [`dpp`] with `row_shr:1`.
fn dpp_row_shr(row_mask: u32) -> Item {
    dpp(0x111, row_mask)
}

#[test]
fn lds_exchange_between_halves_matches_the_console() {
    let code = program(vec![
        a("v_lshlrev_b32", Some(Arg::V(6)), &[Arg::Code(130), Arg::V(0)]),
        a("v_add_nc_u32", Some(Arg::V(1)), &[Arg::Code(129), Arg::V(0)]),
        a("ds_write_b32", None, &[Arg::V(6), Arg::V(1)]),
        I(vec![sopp(0x0C, 0)]), // s_waitcnt 0
        a("v_xor_b32", Some(Arg::V(7)), &[Arg::Code(160), Arg::V(0)]),
        a("v_lshlrev_b32", Some(Arg::V(7)), &[Arg::Code(130), Arg::V(7)]),
        a("ds_read_b32", Some(Arg::V(2)), &[Arg::V(7)]),
        I(vec![sopp(0x0C, 0)]),
    ]);
    let opts = ShaderOptions {
        lds_bytes: 1024,
        ..options(64)
    };
    let expected: Vec<_> = (0..64u32).map(|l| (l ^ 32) + 1).collect();
    assert_eq!(run(&checked(&code, &opts).words, 64), expected);
}

/// exec set by `pre`, then `s_cbranch_execz` (or `vccz`, after a `pre` that sets `vcc`) over a
/// scalar write read after the join, `vcc` being every lane before `pre` (44e00f2d should-fix 3,
/// 2afe03f8).
#[test]
fn exec_mask_branches_over_scalar_writes_match_the_console() {
    const EXEC_DST: Option<Arg> = Some(Arg::S(126));
    let shapes: [(&str, Vec<Item>, u32); 10] = [
        (
            "andn2 exec (exec's high word)",
            vec![a("s_andn2_b64", EXEC_DST, &[Arg::S(126), Arg::S(106)])],
            0x08,
        ),
        (
            "xor exec",
            vec![a("s_xor_b64", EXEC_DST, &[Arg::S(126), Arg::S(106)])],
            0x08,
        ),
        (
            "orn2 exec",
            vec![a("s_orn2_b64", EXEC_DST, &[Arg::Code(128), Arg::S(106)])],
            0x08,
        ),
        (
            "xnor exec",
            vec![a("s_xnor_b64", EXEC_DST, &[Arg::Code(128), Arg::S(106)])],
            0x08,
        ),
        (
            "nor exec",
            vec![a("s_nor_b64", EXEC_DST, &[Arg::Code(128), Arg::S(106)])],
            0x08,
        ),
        (
            "nand exec",
            vec![a("s_nand_b64", EXEC_DST, &[Arg::S(126), Arg::S(106)])],
            0x08,
        ),
        (
            "not exec",
            vec![a("s_not_b64", EXEC_DST, &[Arg::S(106)])],
            0x08,
        ),
        (
            "andn2 via sgpr",
            vec![
                a("s_andn2_b64", Some(Arg::S(2)), &[Arg::S(126), Arg::S(106)]),
                a("s_mov_b64", EXEC_DST, &[Arg::S(2)]),
            ],
            0x08,
        ),
        (
            "orn2 vcc",
            vec![a("s_orn2_b64", Some(Arg::S(106)), &[Arg::Code(128), Arg::S(106)])],
            0x06,
        ),
        (
            "and exec vcc",
            vec![a("s_and_b64", EXEC_DST, &[Arg::S(126), Arg::S(106)])],
            0x08,
        ),
    ];
    for (name, pre, br) in shapes {
        let mut items = vec![
            a("v_mov_b32", Some(Arg::V(2)), &[Arg::Code(128)]),
            a("s_mov_b32", Some(Arg::S(10)), &[Arg::Code(128)]),
            a("s_mov_b64", Some(Arg::S(126)), &[Arg::Code(193)]),
            a("v_cmp_le_u32", None, &[Arg::Code(128), Arg::V(0)]),
        ];
        items.extend(pre);
        items.extend([
            Br(br, "skip"),
            a("s_mov_b32", Some(Arg::S(10)), &[Arg::Code(133)]),
            L("skip"),
            a("s_mov_b64", Some(Arg::S(126)), &[Arg::Code(193)]),
            a("v_mov_b32", Some(Arg::V(2)), &[Arg::S(10)]),
        ]);
        matches_console(name, program(items));
    }
}

/// A loop on `s_cbranch_execnz` that turns off, by `s_andn2_b64` (44e00f2d) or `s_xor_b64`
/// (2afe03f8) of a compare, each lane after its `(v0 & 7) + 1` turns.
#[test]
fn execnz_mask_loops_end_with_the_consoles_lanes() {
    for op in ["s_andn2_b64", "s_xor_b64"] {
        let code = program(vec![
            a("v_mov_b32", Some(Arg::V(2)), &[Arg::Code(128)]),
            a("v_and_b32", Some(Arg::V(3)), &[Arg::Code(135), Arg::V(0)]),
            a("v_add_nc_u32", Some(Arg::V(3)), &[Arg::Code(129), Arg::V(3)]),
            a("s_mov_b64", Some(Arg::S(126)), &[Arg::Code(193)]),
            L("top"),
            a("v_add_nc_u32", Some(Arg::V(2)), &[Arg::Code(131), Arg::V(2)]),
            a("v_add_nc_u32", Some(Arg::V(3)), &[Arg::Code(193), Arg::V(3)]),
            a("v_cmp_eq_u32", None, &[Arg::Code(128), Arg::V(3)]),
            a(op, Some(Arg::S(126)), &[Arg::S(126), Arg::S(106)]),
            Br(0x09, "top"), // s_cbranch_execnz
            a("s_mov_b64", Some(Arg::S(126)), &[Arg::Code(193)]),
        ]);
        check_exec_loop(op, &code, 64);
    }
}

/// `s_and_saveexec_b64` of a compare, then `s_cbranch_execz` over a scalar write read after exec
/// is restored (2afe03f8), the compare true in no lane, in the high half only and in the low half
/// only.
#[test]
fn saveexec_diamonds_over_scalar_writes_match_the_console() {
    for (name, cmp, k) in [
        ("no lane", "v_cmp_le_u32", 192),
        ("the high half only", "v_cmp_le_u32", 160),
        ("the low half only", "v_cmp_ge_u32", 159),
    ] {
        let code = program(vec![
            a("v_mov_b32", Some(Arg::V(2)), &[Arg::Code(128)]),
            a("s_mov_b32", Some(Arg::S(10)), &[Arg::Code(128)]),
            a("s_mov_b64", Some(Arg::S(126)), &[Arg::Code(193)]),
            a(cmp, None, &[Arg::Code(k), Arg::V(0)]),
            a("s_and_saveexec_b64", Some(Arg::S(8)), &[Arg::S(106)]),
            Br(0x08, "skip"), // s_cbranch_execz
            a("s_mov_b32", Some(Arg::S(10)), &[Arg::Code(133)]),
            L("skip"),
            a("s_mov_b64", Some(Arg::S(126)), &[Arg::S(8)]),
            a("v_mov_b32", Some(Arg::V(2)), &[Arg::S(10)]),
        ]);
        matches_console(name, code);
    }
}

/// Branches on `vcc`, which each half would test by its own 32 bits (993c3c2f; the first, over a
/// scalar write, 2afe03f8).
#[test]
fn vcc_branches_match_the_console() {
    let low_half = || a("v_cmp_gt_u32", None, &[Arg::Lit(32), Arg::V(0)]);
    let cases = [
        (
            "vccz over a scalar write, vcc in the high half only",
            program(vec![
                a("v_mov_b32", Some(Arg::V(2)), &[Arg::Code(128)]),
                a("s_mov_b32", Some(Arg::S(10)), &[Arg::Code(128)]),
                a("v_cmp_le_u32", None, &[Arg::Code(160), Arg::V(0)]),
                Br(0x06, "skip"), // s_cbranch_vccz
                a("s_mov_b32", Some(Arg::S(10)), &[Arg::Code(133)]),
                L("skip"),
                a("v_mov_b32", Some(Arg::V(2)), &[Arg::S(10)]),
            ]),
        ),
        ("vccz, vcc in the high half only", diamond(31)),
        (
            "vccz, vcc in the low half only",
            vcc_branch_arm(low_half(), vec![], 0x06),
        ),
        (
            "vccnz, vcc in the low half only",
            vcc_branch_arm(low_half(), vec![], 0x07),
        ),
        (
            "vccz, every lane's vcc inverted by s_orn2_b64 (0 in all 64 bits)",
            vcc_branch_arm(
                a("v_cmp_le_u32", None, &[Arg::Code(128), Arg::V(0)]),
                vec![a("s_orn2_b64", Some(Arg::S(106)), &[Arg::Code(128), Arg::S(106)])],
                0x06,
            ),
        ),
    ];
    for (name, code) in cases {
        matches_console(name, code);
    }
}

fn matches_console(name: &str, code: Vec<u8>) {
    assert_eq!(host(&code, 64), console(&code, 64), "{name}");
}

fn check_exec_loop(name: &str, code: &[u8], threads: usize) {
    assert_eq!(host(code, threads), console(code, threads), "{name}, {threads} threads");
}

fn vcc_branch_arm(cmp: Item, pre: Vec<Item>, br: u32) -> Vec<u8> {
    let mut v = vec![a("v_mov_b32", Some(Arg::V(2)), &[Arg::Code(128)]), cmp];
    v.extend(pre);
    v.extend([
        Br(br, "skip"),
        a("v_add_nc_u32", Some(Arg::V(2)), &[Arg::Code(135), Arg::V(0)]),
        L("skip"),
    ]);
    program(v)
}

/// `vcc` = lanes 0-31, a mask operation over it whose SCC a branch reads (`scc0`, or `scc1`
/// with its sense flipped), around a lane-only arm. On the console the SCC is one bit for the
/// whole wave, so every lane goes the same way; split, the half whose own 32 bits are 0 goes the
/// other way.
#[test]
fn a_branch_on_the_scc_of_a_mask_op_matches_the_console() {
    for (name, op, br) in [
        ("s_and_b64 then scc0", "s_and_b64", 0x04),
        ("s_andn2_b64 then scc1", "s_andn2_b64", 0x05),
    ] {
        let cmp = a("v_cmp_gt_u32", None, &[Arg::Lit(32), Arg::V(0)]);
        // scc0 skips when exec & vcc is 0; scc1 skips when exec & ~vcc is not 0, which with
        // vcc = lanes 0-31 is so for the console's whole wave and for the high half alone.
        let pre = vec![a(op, Some(Arg::S(2)), &[Arg::S(126), Arg::S(106)])];
        matches_console(name, vcc_branch_arm(cmp, pre, br));
    }
}

#[test]
fn a_program_that_reads_the_other_half_keeps_the_pairing() {
    // `v_cmp_gt_u32 s[4:5], 32, v0`: a mask in s[4:5].
    let mask = || {
        a("v_cmp_gt_u32", Some(Arg::S(4)), &[Arg::Code(160), Arg::V(0)])
    };
    let s10 = || a("v_mov_b32", Some(Arg::V(2)), &[Arg::S(10)]);
    let scalar = |op, value| a(op, Some(Arg::S(10)), &[value]);
    for (name, items) in [
        ("v_mbcnt", vec![a("v_mbcnt_lo_u32_b32", Some(Arg::V(2)), &[Arg::Code(193), Arg::Code(128)])]),
        ("v_readlane", vec![a("v_readlane_b32", Some(Arg::S(10)), &[Arg::V(0), Arg::Code(168)]), s10()]),
        ("count exec", vec![scalar("s_bcnt1_i32_b64", Arg::S(126)), s10()]),
        ("first bit of copied mask", vec![
            a("v_cmp_eq_u32", None, &[Arg::Code(168), Arg::V(0)]),
            a("s_mov_b64", Some(Arg::S(20)), &[Arg::S(106)]),
            scalar("s_ff1_i32_b64", Arg::S(20)), s10(),
        ]),
        ("high word", vec![a("v_cmp_eq_u32", None, &[Arg::Code(168), Arg::V(0)]), a("v_mov_b32", Some(Arg::V(2)), &[Arg::S(107)])]),
        ("DPP rows 0, 1", vec![dpp_row_shr(3)]),
        ("DPP rows 2, 3", vec![dpp_row_shr(12)]),
        ("wave_shl", vec![dpp(0x130, 15)]),
        ("wave_rol", vec![dpp(0x134, 15)]),
        ("wave_shr", vec![dpp(0x138, 15)]),
        ("wave_ror", vec![dpp(0x13C, 15)]),
    ] {
        matches_console(name, program(items));
    }
    for (name, items) in [
        (
            "a lane-constant mask",
            vec![a("s_mov_b64", Some(Arg::S(126)), &[Arg::Lit(0xFFFF)])],
        ),
        (
            "a shared VGPR (v16 and up here), one 32-lane register for both halves",
            vec![a("v_mov_b32", Some(Arg::V(20)), &[Arg::V(0)])],
        ),
        (
            "a mask as a buffer load's offset",
            vec![mask(), no_tid(), buffer_load(OFFEN, 4)],
        ),
        (
            "the SCC of a mask operation as a buffer load's offset (src_scc)",
            vec![
                a("v_cmp_gt_u32", None, &[Arg::Code(160), Arg::V(0)]),
                a("s_and_b64", Some(Arg::S(4)), &[Arg::S(126), Arg::S(106)]),
                no_tid(),
                buffer_load(OFFEN, 253),
            ],
        ),
        (
            "a mask as a global load's base",
            // global_load_dword v2, v0, s[4:5]
            vec![mask(), I(vec![0xDC30_8000, 2 << 24 | 4 << 16])],
        ),
        (
            "a mask in an image's descriptor",
            // image_load v2, v0, s[4:11] dmask:0x1 dim:1D
            vec![mask(), I(vec![0xF000_0100, 1 << 16 | 2 << 8])],
        ),
        (
            "a pair read as a mask before a compare writes it",
            vec![
                a("v_cndmask_b32", Some(Arg::V(2)), &[Arg::Code(128), Arg::Code(133), Arg::S(4)]),
                mask(),
            ],
        ),
        (
            "a ttmp pair read as a mask before a compare writes it",
            vec![
                a("v_cndmask_b32", Some(Arg::V(2)), &[Arg::Code(128), Arg::Code(133), Arg::S(108)]),
                a("v_cmp_gt_u32", Some(Arg::S(108)), &[Arg::Code(160), Arg::V(0)]),
            ],
        ),
        ("s_memtime", vec![smem(0x24, 10)]),
        ("s_memrealtime", vec![smem(0x25, 10)]),
    ] {
        assert!(!apart(&program(items)), "{name}");
    }
    // A barrier where a half may skip it alone.
    let items = vec![
        a("v_cmp_lt_u32", None, &[Arg::Lit(20), Arg::V(0)]),
        a("s_and_saveexec_b64", Some(Arg::S(8)), &[Arg::S(106)]),
        Br(0x08, "skip"),
        I(vec![sopp(0x0A, 0)]), // s_barrier
        L("skip"),
        a("s_or_b64", Some(Arg::S(126)), &[Arg::S(126), Arg::S(8)]),
    ];
    assert!(
        !apart(&program(items)),
        "a barrier under a mask branch: kept paired"
    );
    // Barriers on the two arms of a scalar branch: the waves of a group may reach different
    // ones, which the console counts as one barrier and `Paired` lowers cooperatively.
    let items = vec![
        a("s_cmp_eq_u32", None, &[Arg::S(0), Arg::Code(128)]),
        Br(0x05, "other"), // s_cbranch_scc1
        I(vec![sopp(0x0A, 0)]),  // s_barrier
        Br(0x02, "join"),  // s_branch
        L("other"),
        I(vec![sopp(0x0A, 0)]),
        L("join"),
    ];
    assert!(
        !apart(&program(items)),
        "barriers on the two arms of a scalar branch: kept paired"
    );
}

const OFFEN: u32 = 1 << 12;

/// `buffer_load_dword v2, v0, s[8:11], soffset`, `v0` its offset (`OFFEN`) or its index (`IDXEN`);
/// `soffset` a source code.
fn buffer_load(addressing: u32, soffset: u32) -> Item {
    I(vec![
        0xE030_0000 | addressing,
        soffset << 24 | 2 << 16 | 2 << 8,
    ])
}

/// `s_mov_b32 s11, 0`: the descriptor in s[8:11] is known to leave ADD_TID_ENABLE (word 3, bit 23)
/// off.
fn no_tid() -> Item {
    a("s_mov_b32", Some(Arg::S(11)), &[Arg::Code(128)])
}

/// The SMEM instruction `op` with `sdata` and no address (`s_memtime`, `s_memrealtime`).
fn smem(op: u32, sdata: u32) -> Item {
    I(vec![
        0x3D << 26 | op << 18 | sdata << 6,
        u32::from(NULL) << 25,
    ])
}
