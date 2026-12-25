use pengvin_gpu::vk::VkContext;
use pengvin_shader::gfx10::exec::Program;
use pengvin_shader::harness::asm::{Arg, Mods, assemble, program};
use pengvin_shader::harness::dispatch::{self, Shadow};
use pengvin_shader::native::ComputeIo;
use pengvin_shader::{HostGfx, translate_gfx10_to_spirv};

#[path = "support/card.rs"]
mod card;

const OUT: u64 = 0x10_0300_0000;
const BYTES: usize = 64 * 4;
const PAGE: usize = 4096;
const SENTINEL: u32 = 0x5a5a_5a5a;
const INTERVALS: [(u32, u32); 5] = [(0, 33), (32, 64), (0, 64), (5, 6), (40, 41)];
const WEIGHTED_INTERVALS: [(u32, u32); 7] = [
    (0, 0),
    (0, 1),
    (30, 31),
    (31, 32),
    (32, 33),
    (63, 64),
    (31, 33),
];
const IO: ComputeIo = ComputeIo {
    rsrc2: 12 << 1 | 8 << 15,
    threads: [64, 1, 1],
};
const EXEC_LO: u8 = 126;
const EXEC_HI: u8 = 127;
const WAIT_LGKM: u32 = 0xBF8C_C07F;
const BARRIER: u32 = 0xBF8A_0000;

fn total((lower, upper): (u32, u32), weighted: bool) -> u32 {
    if weighted { (lower..upper).map(|lane| lane + 1).sum::<u32>() } else { upper - lower }
}

fn expected(lane: u32, interval: (u32, u32), weighted: bool) -> u32 {
    0xd267_0000 | lane << 8 | 1 << 7 | total(interval, weighted)
}

fn lanes(lower: u32, upper: u32) -> u64 {
    (lower..upper).fold(0, |mask, lane| mask | 1 << lane)
}

fn asm(name: &str, dst: Option<Arg>, src: &[Arg]) -> Vec<u32> {
    assemble(name, dst, src, Mods::default()).unwrap_or_else(|| panic!("{name} does not assemble"))
}

fn scalar(word: u32) -> Arg {
    match word {
        0 => Arg::Code(128),
        u32::MAX => Arg::Code(193),
        word => Arg::Lit(word),
    }
}

fn exec(mask: u64) -> Vec<Vec<u32>> {
    [(EXEC_LO, mask as u32), (EXEC_HI, (mask >> 32) as u32)]
        .iter()
        .map(|&(reg, word)| asm("s_mov_b32", Some(Arg::S(reg)), &[scalar(word)]))
        .collect()
}

/// The guest program for one interval. Registers: v0 is the lane, v1 the LDS address (0), v2 the
/// output offset (lane * 4), v4 the counter read back, v5 the word stored, v6 is 0, and v7 is the
/// increment (one or lane + 1).
fn code(interval: (u32, u32), weighted: bool) -> Vec<u8> {
    let mut insts = vec![
        asm("v_mov_b32", Some(Arg::V(1)), &[Arg::Code(128)]),
        asm("v_mov_b32", Some(Arg::V(6)), &[Arg::Code(128)]),
        asm("v_mov_b32", Some(Arg::V(7)), &[Arg::Code(129)]),
        asm(
            "v_lshlrev_b32",
            Some(Arg::V(2)),
            &[Arg::Code(130), Arg::V(0)],
        ),
    ];
    if weighted {
        insts.push(asm(
            "v_add_nc_u32",
            Some(Arg::V(7)),
            &[Arg::V(0), Arg::Code(129)],
        ));
    }
    insts.extend(exec(1));
    insts.push(vec![0xD834_0000, 6 << 8 | 1]); // ds_write_b32 LDS[v1] = v6
    insts.push(vec![WAIT_LGKM]);
    insts.extend(exec(u64::MAX));
    insts.push(vec![BARRIER]);
    insts.extend(exec(lanes(interval.0, interval.1)));
    insts.push(vec![0xD800_0000, 7 << 8 | 1]); // ds_add_u32 LDS[v1] += v7
    insts.push(vec![WAIT_LGKM]);
    insts.extend(exec(u64::MAX));
    insts.push(vec![BARRIER]);
    insts.push(vec![0xD8D8_0000, 4 << 24 | 1]); // ds_read_b32 v4 = LDS[v1]
    insts.push(vec![WAIT_LGKM]);
    insts.push(asm(
        "v_lshlrev_b32",
        Some(Arg::V(5)),
        &[Arg::Code(136), Arg::V(0)],
    ));
    insts.push(asm(
        "v_or_b32",
        Some(Arg::V(5)),
        &[Arg::Lit(0xd267_0080), Arg::V(5)],
    ));
    insts.push(asm("v_or_b32", Some(Arg::V(5)), &[Arg::V(4), Arg::V(5)]));
    insts.push(vec![0xDC70_8000, 2 << 16 | 5 << 8 | 2]); // global_store_dword OUT[v2] = v5 (s[2:3] = OUT)
    program(&insts)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn main() {
    let ctx = VkContext::global().expect("Vulkan");
    let host = ctx.host().generation().unwrap_or(HostGfx::Gfx12);
    let target = ctx.host().shader_facts.target(host);
    let runner = card::identity(ctx, &[(OUT, vec![0; PAGE])]).expect(card::MAPPED);
    println!(
        "this card is {host:?}; the pipeline asks for 64-lane subgroups; 64 lanes per group, one group"
    );

    let cases = INTERVALS.map(|i| (i, false)).into_iter().chain(WEIGHTED_INTERVALS.map(|i| (i, true)));
    let mut failed = 0;
    for (interval @ (lower, upper), weighted) in cases {
        let label = if weighted { "weighted " } else { "" };
        let bytes = code(interval, weighted);
        let decoded = Program::new(&bytes, true).expect("the program decodes");
        let names: Vec<&str> = decoded.insts.iter().filter_map(|i| i.name()).collect();
        for want in [
            "ds_write_b32",
            "ds_add_u32",
            "ds_read_b32",
            "global_store_dword",
            "s_barrier",
        ] {
            assert!(
                weighted || names.contains(&want),
                "{want} is not in the program: {names:?}"
            );
        }
        let options = card::compute(IO, true, 32, target);
        let compiled = translate_gfx10_to_spirv(&bytes, &options).expect("the program translates");
        let pipeline = runner
            .pipeline(&compiled.words, true)
            .expect("the program builds");
        let mut push = [0u32; 64];
        card::address(&mut push, 2, OUT);

        // The interpreter first: its shadow keeps the sentinel where a lane never stores.
        let page = unsafe { std::slice::from_raw_parts_mut(OUT as *mut u32, PAGE / 4) };
        page.fill(SENTINEL);
        let mut shadow = Shadow::new(card::mapped(&[(OUT, PAGE as u64)]));
        let ran = dispatch::Dispatch::new(&decoded, &IO, &push).run([1, 1, 1], &mut shadow, 1 << 16);
        let model = match (&ran.stuck, shadow.written.get(&OUT)) {
            (None, Some(written)) => words(&written.bytes[..BYTES]),
            (stuck, _) => {
                println!(
                    "{label}[{lower},{upper}): the interpreter stopped: {}",
                    stuck
                        .as_ref()
                        .map_or("no store".to_string(), |s| s.trap.to_string())
                );
                vec![SENTINEL; 64]
            }
        };
        let model_tail_ok = shadow
            .before
            .get(&OUT)
            .and_then(Option::as_deref)
            .is_some_and(|before| {
                before[BYTES..]
                    .as_chunks::<4>().0.iter()
                    .all(|word| u32::from_le_bytes(*word) == SENTINEL)
                    && shadow
                        .written
                        .get(&OUT)
                        .is_some_and(|written| (BYTES..PAGE).all(|at| !written.has(at)))
            });

        page.fill(SENTINEL);
        runner
            .dispatch_title(pipeline, &push, [1, 1, 1])
            .expect("the dispatch");
        let card = page[..64].to_vec();
        let card_tail_ok = page[64..].iter().all(|&word| word == SENTINEL);
        runner.destroy(pipeline);

        let count = |values: &[u32]| {
            (0..64u32)
                .filter(|&lane| values[lane as usize] == expected(lane, interval, weighted))
                .count()
        };
        let (card_ok, model_ok) = (count(&card), count(&model));
        let intact = |ok: bool| if ok { "intact" } else { "changed" };
        if weighted {
            println!(
                "weighted [{lower},{upper}) expected sum {}: card {card_ok}/64, interpreter {model_ok}/64; output-page sentinel card {}, interpreter {}",
                total(interval, true),
                intact(card_tail_ok),
                intact(model_tail_ok),
            );
        } else {
            let card_never = (0..64).filter(|&lane| card[lane] == SENTINEL).count();
            println!(
                "[{lower},{upper}) expected count {}: card {card_ok}/64 (never stored: {card_never}), interpreter {model_ok}/64",
                upper - lower
            );
        }
        for lane in (0..64u32)
            .filter(|&lane| {
                card[lane as usize] != expected(lane, interval, weighted)
                    || model[lane as usize] != expected(lane, interval, weighted)
            })
            .take(8)
        {
            println!(
                "  lane {lane}: expected {:08x}, card {:08x}, interpreter {:08x}",
                expected(lane, interval, weighted),
                card[lane as usize],
                model[lane as usize]
            );
        }
        if card_ok != 64 || model_ok != 64 || weighted && (!card_tail_ok || !model_tail_ok) {
            failed += 1;
        }
    }
    if failed == 0 {
        println!(
            "all {} cases: every lane matches on the card and in the interpreter",
            INTERVALS.len() + WEIGHTED_INTERVALS.len()
        );
    } else {
        println!(
            "{failed} of {} cases differ or stopped",
            INTERVALS.len() + WEIGHTED_INTERVALS.len()
        );
        std::process::exit(1);
    }
}
