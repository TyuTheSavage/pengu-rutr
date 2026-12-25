//! Discriminating descriptor inputs, compared against the production translator.
use super::replay::{Snapshot, changed, light, run, same};
use super::{fixtures, images};
use fixtures::{Case, EXPOSURE, SCENE};
use pengvin_gpu::vk::{ffi::VkPipeline, harness::Runner};

fn parity(r: &Runner, pipes: [VkPipeline; 2], c: Case, words: &mut [u32], label: &str) -> Snapshot {
    let groups = [c.w.div_ceil(8) + 1, c.h.div_ceil(4) + 1, 1];
    let [stock, candidate] = pipes.map(|pipe| {
        let out = images::outputs(r, c, words, true, &mut images::Host);
        run(r, pipe, c, words, &images::Host, &out, groups)
    });
    same(label, &stock, &candidate);
    stock
}

pub fn descriptors(r: &Runner, pipes: [VkPipeline; 2]) {
    let mut c = fixtures::mip_witness();
    c.name = "sampler-probe";
    let mut d = c.words();
    fixtures::unit_exposure(&mut d);
    let _inputs = images::inputs(r, c, &mut d, 0, &mut images::Host);
    let mut snapshots = Vec::new();
    // A 2x2 RG16F motion texture sampled over 8x4 output pixels exposes
    // point/linear mistakes hidden by sampling only at matching texel centers.
    for values in [[0u32; 4], [0, 0x3400, 0x3400, 0]] {
        let data: Vec<_> = values.into_iter().flat_map(u32::to_le_bytes).collect();
        let motion = images::Input::new(r.context(), 34, 2, 2, &data, false, 0);
        d[(SCENE + 0x820) / 4..][..8].copy_from_slice(&motion.descriptor());
        snapshots.push(parity(r, pipes, c, &mut d, "motion sampler"));
    }
    let n = changed(&snapshots[0], &snapshots[1]);
    assert!(n > 0, "stock must react to the sampled motion texture");
    println!("PASS stock sampler witness: {n} diffuse pixels changed");

    let c = fixtures::mip_witness();
    let mut d = c.words();
    fixtures::unit_exposure(&mut d);
    let _inputs = images::inputs(r, c, &mut d, 0, &mut images::Host);
    let baseline = parity(r, pipes, c, &mut d, "constant baseline");
    d[EXPOSURE / 4] = 2.0f32.to_bits();
    let scaled = parity(r, pipes, c, &mut d, "constant scale");
    let n = changed(&baseline, &scaled);
    assert_eq!(
        n,
        (c.w * c.h) as usize,
        "stock must use the exposure constant"
    );
    println!("PASS stock constant witness: {n} diffuse pixels changed");
    d[EXPOSURE / 4] = 1.0f32.to_bits();

    let descriptor = (SCENE + 0x2e0) / 4;
    let original: [u32; 4] = d[descriptor..][..4].try_into().unwrap();
    let relocated = 0x9000;
    d[relocated / 4..][..2].copy_from_slice(&[1.0f32.to_bits(); 2]);
    d[descriptor] = super::BASE as u32 + relocated as u32;
    assert_eq!(
        baseline,
        parity(r, pipes, c, &mut d, "constant relocated address")
    );
    d[descriptor..][..4].copy_from_slice(&original);

    // Scalar constant-buffer normalization discards descriptor format/OOB
    // mode and high word-1 flags, but retains address, stride and extent.
    d[descriptor + 1] |= 0xc0000000;
    d[descriptor + 3] = 0;
    assert_eq!(
        baseline,
        parity(r, pipes, c, &mut d, "constant normalized flags")
    );
    d[descriptor..][..4].copy_from_slice(&original);
    for bound in [0, 1, 3, 4, 5, 7, 8, 9, 16] {
        d[descriptor + 1] = 0;
        d[descriptor + 2] = bound;
        let result = parity(r, pipes, c, &mut d, &format!("constant byte bound {bound}"));
        if bound >= 8 {
            assert_eq!(
                baseline, result,
                "both exposure words must remain accessible"
            );
        } else {
            assert_eq!(changed(&baseline, &result), (c.w * c.h) as usize);
            for row in light(&result)
                .chunks_exact((c.w as usize + 3) * 4)
                .take(c.h as usize)
            {
                assert!(row[..c.w as usize * 4].iter().all(|b| *b == 0));
            }
        }
        println!(
            "stock byte bound {bound}: first diffuse pixel {:02x?}",
            &light(&result)[..4]
        );
    }
}
