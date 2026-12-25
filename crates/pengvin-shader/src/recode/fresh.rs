use std::collections::BTreeSet;

use super::*;

const LOADS: [&str; 5] = ["s_buffer_load_", "buffer_load_", "tbuffer_load_", "global_load_", "image_load"];

fn swaps(name: &str) -> bool {
    name.contains("_atomic_") && name.contains("cmpswap") && !name.starts_with("ds_")
}

/// Has the loads read past the first caches where what they look for can come from another wave: in a group that waits
/// for its other waves, as the translator does, and where a loop tries a swap until what it read is still there.
pub(crate) fn mark(program: &mut Program<'_>, decoded: &[gfx10::Instruction]) {
    let named = |start: &str| decoded.iter().any(|i| i.name().is_some_and(|n| n.starts_with(start)));
    let has = |part: &str| decoded.iter().any(|i| i.name().is_some_and(|n| !n.starts_with("ds_") && n.contains(part)));
    let threads: u32 = program.options.workgroup_size.iter().product();
    let waits = program.options.stage == ShaderStage::Compute
        && threads > if program.wave64() { 64 } else { 32 }
        && named("s_barrier")
        && !named("ds_")
        && (has("_store") || has("_atomic_"));
    let loads: BTreeSet<usize> =
        decoded.iter().filter(|i| i.name().is_some_and(|n| LOADS.iter().any(|l| n.starts_with(l)))).map(|i| i.offset).collect();
    let tries: BTreeSet<usize> = decoded.iter().filter(|i| i.name().is_some_and(swaps)).map(|i| i.offset).collect();
    let mut fresh = vec![waits; program.blocks.len()];
    if !waits && !tries.is_empty() {
        let blocks = &program.blocks;
        let mut loops: Vec<(usize, usize)> = blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| block.next.iter().filter(move |&&n| n <= b).map(move |&n| (n, b)))
            .filter(|&(from, to)| blocks[from..=to].iter().flat_map(|b| &b.insts).any(|x| tries.contains(&x.at)))
            .collect();
        loops.sort_unstable();
        loops.dedup();
        for &(from, to) in &loops {
            if !loops.iter().any(|&(a, b)| (a, b) != (from, to) && from <= a && b <= to) {
                fresh[from..=to].fill(true);
            }
        }
    }
    let mut count = 0;
    for x in program.blocks.iter_mut().zip(fresh).filter(|(_, fresh)| *fresh).flat_map(|(b, _)| &mut b.insts) {
        let reads = matches!(x.format, Format::Smem | Format::Mubuf | Format::Mtbuf | Format::Mimg | Format::Global);
        if reads && loads.contains(&x.at) && x.extra.0[1] & GLC == 0 {
            x.extra.0[1] |= GLC;
            count += 1;
        }
    }
    if count > 0 {
        *program.notes.entry("loads read past the first caches").or_default() += count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::Target;

    /// One load, then a loop that loads again and tries a swap until what it loaded was still there.
    const TRIES: [u32; 14] = [
        0xe030_1000, 0x8000_0400, 0xbe84_047e, 0xe030_1000, 0x8000_0200, 0xbf8c_3f70, 0x4a02_0481, 0x7e06_0302, 0xe0c4_5000,
        0x8000_0100, 0xbf8c_3f70, 0x7d2a_0701, 0xbf89_fff6, 0xbf81_0000,
    ];

    #[test]
    fn a_loop_that_tries_a_swap_reads_past_the_first_cache() {
        let code: Vec<u8> = TRIES.iter().flat_map(|w| w.to_le_bytes()).collect();
        let options = ShaderOptions {
            stage: ShaderStage::Compute,
            wave64: true,
            vgprs: 8,
            workgroup_size: [64, 1, 1],
            user_sgpr_count: 4,
            target: Target { gfx: HostGfx::Gfx12, recode: true, ..Target::default() },
            ..ShaderOptions::default()
        };
        let decoded = gfx10::decode(&code).unwrap();
        let mut program = flow::arrange(Card::Rdna4, &code, &options, &decoded).unwrap();
        mark(&mut program, &decoded);
        let reads: Vec<bool> = program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|x| x.format == Format::Mubuf && x.extra.0[1] & ATOMIC == 0)
            .map(|x| x.extra.0[1] & GLC != 0)
            .collect();
        assert_eq!(reads, [false, true]);
    }
}
