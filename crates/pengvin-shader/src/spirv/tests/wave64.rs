use std::collections::HashMap;

use crate::harness::asm::Arg;

use super::super::{ShaderOptions, ShaderStage, Target, Wave64, translate_gfx10_to_spirv};
use super::{Item, asm, checked, console_lanes, link, simt, sop1, sop2, sopc, sopp, store_by_lane, v_mov, vop1, vop2, vopc, words_to_bytes};

const OUT: u64 = 0x2000_0000;

/// What `words` stores through [`store_regs`] for `regs`, run as a workgroup of `threads` over
/// `memory`, against those registers in the interpreter.
fn agrees(code: &[u8], words: &[u32], wave64: bool, threads: usize, memory: &[(u64, u32)], regs: &[usize], what: &str) {
    let want = console_lanes(code, wave64, threads, memory, regs);
    let stride = (4 * regs.len()).next_power_of_two() as u64;
    let mut mem: HashMap<u64, u32> = memory.iter().copied().collect();
    let stores = simt::run_workgroup(words, threads, &mut mem);
    assert_eq!(stores.len(), threads * regs.len(), "{what}: wrong destination count");
    for (k, (&reg, lanes)) in regs.iter().zip(want).enumerate() {
        for (lane, value) in lanes.into_iter().enumerate() {
            let at = OUT + stride * lane as u64 + 4 * k as u64;
            assert_eq!((stores.get(&at), mem.get(&at)), (Some(&1), Some(&value)), "{what}: lane {lane}, v{reg}");
        }
    }
}

fn paired_target() -> Target {
    Target {
        wave64: Wave64::Paired,
        ..Target::default()
    }
}

/// A paired mesh program's options.
fn mesh_opts(threads: u32) -> ShaderOptions {
    ShaderOptions {
        stage: ShaderStage::Mesh,
        workgroup_size: [threads, 1, 1],
        mesh_max_vertices: threads,
        mesh_max_primitives: threads,
        target: paired_target(),
        ..ShaderOptions::default()
    }
}

#[test]
fn paired_ngg_publishes_proven_counts_before_allocating_mesh_outputs() {
    use super::super::{cfg::Cfg, flat_local_size, lower, ops::*, rayquery, task, wave64::Wave64Vars};
    use Item::{Br, I, L};
    let barrier = sopp(10, 0);
    let wait = sopp(12, 0);
    let dep = sopp(0x23, 0);
    let first = sop1(4, 126, 129);
    let all = sop1(4, 126, 193);
    let write = |v: u32, offset: u32| vec![0xd834_0000 | offset, v << 8 | 1];
    let read = |v: u32, offset: u32| vec![0xd8d8_0000 | offset, v << 24 | 1];
    let zero = vop1(1, 1, 128);
    let code = words_to_bytes(&link(&[
        // Broadcast the group number through LDS byte 8.
        I(vec![first, sop2(0xe, 10, 3, 255), 0x0f00_0000]), Br(5, "reader"),
        I(vec![vop2(0x16, 5, 135, 5), zero]), I(write(5, 8)), I(vec![dep, barrier]), Br(2, "counts"),
        L("reader"), I(vec![barrier, zero]), I(read(5, 8)),
        // s11 = 6 vertices, s12 = 2 primitives. v0 numbers lanes across both waves.
        L("counts"), I(vec![
            sop2(0x27, 10, 3, 255), 0x40018, sop2(0x1e, 13, 10, 134),
            sop2(0xe, 11, 133, 255), 127, sop2(0, 11, 11, 129),
            sop2(0xe, 12, 129, 255), 127, sop2(0, 12, 12, 129), all,
        ]),
        I(asm("v_mbcnt_lo_u32_b32", Some(Arg::V(0)), &[Arg::Code(193), Arg::S(13)])),
        I(asm("v_mbcnt_hi_u32_b32", Some(Arg::V(0)), &[Arg::Code(193), Arg::V(0)])),
        // Triangle (1, 2, 7) clamps to (1, 2, 5). All position components use v7 = 1.0.
        I(vec![vop1(1, 4, 129), vop1(1, 5, 130), vop1(1, 6, 135), vop1(1, 7, 242)]),
        Br(2, "exchange"),
        L("exchange"), I(vec![barrier, sopc(0, 10, 128)]), Br(4, "receive"),
        I(vec![first, vop1(1, 2, 12), zero, vop1(1, 3, 11)]),
        I(write(2, 0)), I(write(3, 4)),
        I(vec![all, dep, barrier, sop2(0x1e, 8, 12, 140), sop2(0x10, 124, 8, 11), sopp(16, 9)]),
        Br(2, "vertices"),
        L("receive"), I(vec![barrier, first, zero]), I(read(2, 0)), I(read(3, 4)),
        I(vec![wait, vop1(2, 12, 258), wait, vop1(2, 11, 259), all]),
        L("vertices"), I(vec![vopc(0x94, 11, 0)]), Br(8, "primitives"),
        I(vec![0xf800_08cf, 0x0707_0707]),
        L("primitives"), I(vec![all, vopc(0x94, 12, 0)]), Br(8, "end"),
        I(vec![sop2(0, 11, 11, 193), vop2(0x13, 4, 11, 4), vop2(0x13, 5, 11, 5), vop2(0x13, 6, 11, 6)]),
        I(asm("v_lshl_or_b32", Some(Arg::V(4)), &[Arg::V(5), Arg::Code(138), Arg::V(4)])),
        I(asm("v_lshl_or_b32", Some(Arg::V(4)), &[Arg::V(6), Arg::Code(148), Arg::V(4)])),
        I(vec![0xf800_0141, 4]), L("end"),
    ]));
    let opts = ShaderOptions {
        target: Target { nvidia_shapes: true, uniform_mesh_outputs: true, ..paired_target() },
        ngg_es_verts: 128,
        lds_bytes: 12,
        ..mesh_opts(128)
    };
    let module = checked(&code, &opts);
    super::validate_spirv(&module.as_bytes(), "vulkan1.4").unwrap();
    let trace = simt::run(&simt::prepare(&module.words), Some(128), &[], 0, &mut HashMap::new());
    assert_eq!(trace.mesh_outputs.len(), 128);
    for counts in trace.mesh_outputs {
        assert_eq!(counts, [6, 2]);
    }

    for (builtin, lanes, value) in [
        (BUILTIN_POSITION, 6, vec![1.0f32.to_bits(); 4]),
        (BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT, 2, vec![1, 2, 5]),
        (BUILTIN_CULL_PRIMITIVE_EXT, 2, vec![0]),
    ] {
        let expected: Vec<_> = (0..lanes).map(|i| (i, i, value.clone())).collect();
        assert_eq!(trace.mesh_stores.get(&builtin), Some(&expected), "builtin {builtin}");
    }

    // Earlier guest barriers cannot publish the two count stores.
    let ops = super::spirv_insts(&module.words);
    let at = ops.iter().position(|&(op, _)| op == OP_SET_MESH_OUTPUTS_EXT).unwrap();
    let constant = |id| ops.iter().find(|&&(op, a)| op == OP_CONSTANT && a[1] == id).unwrap().1[2];
    for &count in ops[at].1 {
        let load = ops[..at].iter().position(|&(op, a)| op == OP_LOAD && a[1] == count).unwrap();
        let ptr = ops[load].1[2];
        let store = ops[..load].iter().rposition(|&(op, a)| op == OP_STORE && a[0] == ptr).unwrap();
        assert!(ops[store..load].iter().any(|&(op, a)| op == OP_CONTROL_BARRIER
            && constant(a[0]) == SCOPE_WORKGROUP && constant(a[1]) == SCOPE_WORKGROUP
            && constant(a[2]) == MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY));
    }

    // The unsplit CFG proves the counts but leaves the barriers inside the
    // exchange arms, so the uniform schedule cannot replace the exchange.
    let cfg = Cfg::build(&code, opts.wave64, opts.vgprs).unwrap();
    let proof = task::paired_mesh(&cfg, &opts).unwrap();
    let plan = task::analyze(&cfg, &code, &opts).unwrap();
    let rq = rayquery::Plan::default();
    let wave = Wave64Vars::analyze(&cfg, &opts, &rq);
    let deferred = lower::lower_program(
        &cfg, &opts, &plan, &rq, flat_local_size(&opts), wave, Some(proof), None,
    ).unwrap();
    let stats = translate_gfx10_to_spirv(&code, &ShaderOptions { mesh_statistics: true, ..opts }).unwrap();
    for module in [stats, deferred] {
        super::assert_spirv_valid(&module.as_bytes());
        super::validate_spirv(&module.as_bytes(), "vulkan1.4").unwrap();
        let mut ops = super::spirv_ops(&module.words);
        let max = ops.find(|&(op, a)| op == OP_CONSTANT && a[2] == 128).unwrap().1[1];
        let mut allocations = ops.filter(|&(op, _)| op == OP_SET_MESH_OUTPUTS_EXT);
        assert_eq!(allocations.next().expect("missing OpSetMeshOutputsEXT").1, [max, max]);
        assert!(allocations.next().is_none());
    }
}

#[test]
fn paired_mesh_observes_both_halves_at_branches_and_loop_exits() {
    use Item::{Br, I, L};
    let opts = ShaderOptions { user_sgpr_count: 4, ..mesh_opts(128) };
    let compare = |name: &str, program: &[Item]| {
        let code = words_to_bytes(&[v_mov(2, 0), link(program)].concat());
        let shader = checked(&code, &opts);
        agrees(&code, &shader.words, true, 128, &[], &[2], name);
    };
    let output = || I([vec![sopp(0x0A, 0)], store_by_lane(4, 2, OUT)].concat());
    let all = || I(vec![sop1(4, 126, 193)]);
    compare("any lane", &[
        I(vec![vopc(0xC1, 168, 0), sop2(0x0F, 8, 106, 126)]),
        Br(0x04, "done"), I(vec![vop1(1, 2, 129)]), L("done"), output(),
    ]);
    compare("write before restoring exec", &[
        I(vec![sop1(4, 12, 126), sop1(3, 14, 168)]), L("next"),
        I(vec![sop1(4, 126, 12), vopc(0xC1, 14, 0), sop2(0x0F, 12, 12, 106)]),
        Br(4, "exit"), I(vec![vop1(1, 2, 129), sop1(3, 14, 193)]), Br(2, "next"),
        L("exit"), all(), output(),
    ]);
    compare("nested break", &[
        I(vec![sop1(3, 14, 128), vopc(0xC1, 160, 0), sop1(4, 12, 106)]), L("loop"),
        I(vec![vop2(0x25, 2, 129, 2), sop2(0x0F, 12, 12, 12)]), Br(5, "next"),
        I(vec![sopc(6, 14, 128)]), Br(5, "exit"), L("next"),
        I(vec![sop2(0, 14, 14, 129), sopc(0x0A, 14, 131)]), Br(5, "loop"), L("exit"), output(),
    ]);
    compare("first half inactive on entry", &[
        I(vec![sop1(4, 8, 126), vopc(0x91, 159, 0)]), L("loop"),
        I(vec![vop1(2, 10, 256), vopc(0xD2, 10, 0), vop1(1, 2, 10), sop1(0x3A, 8, 8)]),
        Br(5, "loop"), all(), output(),
    ]);
    compare("previous iteration's scalar", &[
        I(vec![sop1(3, 11, 128), sop1(4, 8, 126)]), L("loop"),
        I(vec![vop2(0x25, 2, 11, 2), vop1(2, 10, 256), vopc(0xD2, 10, 0),
            sop1(3, 11, 10), sop1(0x3A, 8, 8)]), Br(5, "loop"), all(), output(),
    ]);
    compare("first lane's accumulator", &[
        I(vec![vop1(6, 1, 256), 0xD52B_0001, (0xF4 << 9) | 0xF2, vop1(2, 10, 257), vop1(1, 2, 10)]),
        output(),
    ]);
    compare("zero ballot", &[
        I(vec![vopc(0xC4, 132, 0), sop2(0x0F, 126, 126, 251), vop1(1, 2, 129)]),
        all(), output(),
    ]);
}
