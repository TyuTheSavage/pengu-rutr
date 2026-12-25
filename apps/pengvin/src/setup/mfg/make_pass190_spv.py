#!/usr/bin/env python3
# make_pass190_spv.py <pass190.spvasm> <out.spvasm> <t> [--lean=P] [--decisive=Q] [--warp=N]
#
# A variant of AMD's ML frame interpolation compositor mlfi_{4k,8k}_pass190, on the SPIR-V that
# amd_fidelityfx_framegeneration_vk.dll 4.0.2 carries (spirv-dis text; same SSA ids in 4k and 8k).
#
#   pass190 blends, with per-pixel network weights h0..h4 (%140[0..4]):
#     h0 * %541  = mix(rgb0(p - s0), rgb1(p - s1), v1)    v1: 1->0.5 splat valid
#     h1 * %545  = mix(rgb1(p - s1), rgb0(p - s0), v0)    v0: 0->0.5 splat valid
#     h2 * %527  = rgb0(p + f0)
#     h3 * %537  = rgb1(p + f1)
#     h4/2 * (rgb0(p) + rgb1(p))                          (%572 + %577)
#   s0 %450, s1 %481: splatted flows; f0 %489, f1 %495: network flows to frame 0 / frame 1.
#
# Everything the network made (h, v, s, f) describes the frame at t = 1/2. With --warp=N, the pixel p of
# the frame at t is first moved to q, where its point is at t = 1/2: N fixed-point steps of
# q = p - (t - 1/2) (f1(q) - f0(q)) from q = p. h, v, s and f are read at q and followed unscaled
# (q - s0, q - s1, q + f0, q + f1). Without it, h, v, s and f are read at p and the flows scaled, frame-0
# flows by 2t and frame-1 flows by 2(1-t), which puts the network's silhouettes where they are at
# t = 1/2: around a moving object a band |t - 1/2| of its motion wide takes the wrong flow and warps.
# Either way, pairs (h1:h0) and (h2:h3) tilted (1-t)^P : t^P keeping their sum, then sharpened A^Q : B^Q;
# the h4 term weighted 2a0:2a1. At t = 1/2, P = 1, Q = 1 this is the original. Every edit checks its
# exact anchor line.
import re
import struct
import sys


WARP_TOL = 0.25  # pixels of residual the warp may leave before falling back toward p
WARP_RAMP = 0.75  # pixels over which it falls fully back
WARP_BIG = 12.0  # pixels of motion-edge band past which the warp hands over to the t = 1/2 frame
WARP_BIG_RAMP = 12.0  # pixels over which it hands over fully
WARP_SPLAT = True  # warp along the splatted (title) motion where it landed, the network's flow elsewhere


def f32(x):
    return "%.9g" % struct.unpack("<f", struct.pack("<f", x))[0]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    lean = next((float(a[7:]) for a in sys.argv if a.startswith("--lean=")), 1.0)
    decisive = next((int(a[11:]) for a in sys.argv if a.startswith("--decisive=")), 1)
    warp = next((int(a[7:]) for a in sys.argv if a.startswith("--warp=")), 0)
    if warp < 0:
        sys.exit(f"invalid --warp={warp}: expected >= 0")
    src, dst, t = args[0], args[1], float(args[2])
    a0, a1 = (1 - t) ** lean, t ** lean
    consts = {"w0": a0, "w1": a1,
              "guard": 1e-6 if lean == 1 else 1e-6 * min(a0, a1),
              "m0": 2 * a0 / (a0 + a1), "m1": 2 * a1 / (a0 + a1), "dguard": 1e-20}
    lines = open(src, encoding="utf-8").read().split("\n")
    idx = {}
    for i, l in enumerate(lines):
        m = re.match(r"^\s*(%\w+) = ", l)
        if m:
            idx[m.group(1)] = i
    ins = {}

    def expect(name, text):
        i = idx[name]
        got = re.sub(r"\s+", " ", lines[i].strip())
        if got != f"{name} = {text}":
            sys.exit(f"anchor mismatch at {name}: {got!r} != {text!r}")
        return i

    def sub(name, text, new_text, before=()):
        i = expect(name, text)
        lines[i] = f"  {name} = {new_text}"
        ins.setdefault(i, []).extend(before)

    if warp:
        consts["c"] = t - 0.5
        consts["tol"] = WARP_TOL
        consts["iramp"] = 1.0 / WARP_RAMP
        # frame 0 at p - t m, frame 1 at p + (1 - t) m: the nearer one, for the unsettled fallback
        consts["near"] = -t if t < 0.5 else 1.0 - t
        consts["bigc"] = abs(t - 0.5)
        consts["big"] = WARP_BIG
        consts["ibigr"] = 1.0 / WARP_BIG_RAMP
    else:
        consts["k0"] = 2 * t
        consts["k1"] = 2 * (1 - t)
    fn = expect("%mlfi_4k_pass190" if "%mlfi_4k_pass190" in idx else "%mlfi_8k_pass190", "OpFunction %void None %113")
    ins.setdefault(fn, []).extend(f"  %mfg_c_{k} = OpConstant %float {f32(v)}" for k, v in consts.items())
    if warp:
        ins[fn].append("  %mfg_one2 = OpConstantComposite %v2float %float_1 %float_1")

    if warp:
        # Everything the network made describes the frame at t = 1/2. A point that is at q then is at
        # p = q + (t - 1/2) m(q) at time t, m = f1 - f0 its motion from frame 0 to frame 1. Find q for this
        # pixel by fixed-point steps from q = p, then read the network's weights, validity, splats and flows
        # at q, and follow them unscaled: q - s0, q - s1 (splatted to 1/2), q + f0, q + f1.
        # Inserted at the start of the interpolation branch (%183) so reset / out-of-rect pixels skip the warp.
        at = expect("%188", "OpCompositeExtract %int %147 0")
        w = ["  %mfg_wi0 = OpLoad %type_2d_image_0 %rw_output_flow_0to05",
             "  %mfg_wi1 = OpLoad %type_2d_image_0 %rw_output_flow_1to05",
             "  %mfg_ws = OpLoad %type_sampler %g_sampler_linear",
             "  %mfg_wsi0 = OpSampledImage %type_sampled_image_1 %mfg_wi0 %mfg_ws",
             "  %mfg_wsi1 = OpSampledImage %type_sampled_image_1 %mfg_wi1 %mfg_ws"]
        if WARP_SPLAT:
            # the splatted flows (full size, 65504 where nothing landed) carry the title's own motion: exact
            # on thin wires and poles, where the network's flows are loose. Texel as pass190 fetches it.
            w += ["  %mfg_sx0 = OpLoad %type_2d_image_1 %r_input_packed_splatted0to05",
                  "  %mfg_sx1 = OpLoad %type_2d_image_1 %r_input_packed_splatted1to05",
                  "  %mfg_ssz = OpImageQuerySizeLod %v2uint %mfg_sx0 %int_0",
                  "  %mfg_ssf = OpConvertUToF %v2float %mfg_ssz",
                  "  %mfg_shr = OpFDiv %v2float %mfg_ssf %161",
                  "  %mfg_sho = OpVectorTimesScalar %v2float %mfg_shr %float_0_5"]

        def step(i, q):
            # m(q): motion from frame 0 to frame 1 of the point at q at t = 1/2; then q' = p - (t - 1/2) m(q)
            l = [f"  %mfg_a{i} = OpImageSampleExplicitLod %v4half %mfg_wsi0 {q} Lod %float_0",
                 f"  %mfg_b{i} = OpImageSampleExplicitLod %v4half %mfg_wsi1 {q} Lod %float_0",
                 f"  %mfg_ah{i} = OpVectorShuffle %v2half %mfg_a{i} %mfg_a{i} 0 1",
                 f"  %mfg_bh{i} = OpVectorShuffle %v2half %mfg_b{i} %mfg_b{i} 0 1",
                 f"  %mfg_af{i} = OpFConvert %v2float %mfg_ah{i}",
                 f"  %mfg_bf{i} = OpFConvert %v2float %mfg_bh{i}",
                 f"  %mfg_mn{i} = OpFSub %v2float %mfg_bf{i} %mfg_af{i}"]
            m = f"%mfg_mn{i}"
            if WARP_SPLAT:
                # frame 0 at q - s0, frame 1 at q - s1: m = s0 - s1 where both splats landed
                l += [f"  %mfg_sp{i} = OpFMul %v2float {q} %mfg_ssf",
                      f"  %mfg_so{i} = OpFSub %v2float %mfg_sp{i} %mfg_sho",
                      f"  %mfg_si{i} = OpConvertFToS %v2int %mfg_so{i}",
                      f"  %mfg_su{i} = OpBitcast %v2uint %mfg_si{i}",
                      f"  %mfg_x0{i} = OpImageFetch %v4uint %mfg_sx0 %mfg_su{i} Lod %uint_0",
                      f"  %mfg_x1{i} = OpImageFetch %v4uint %mfg_sx1 %mfg_su{i} Lod %uint_0",
                      f"  %mfg_y0{i} = OpCompositeExtract %uint %mfg_x0{i} 0",
                      f"  %mfg_y1{i} = OpCompositeExtract %uint %mfg_x1{i} 0",
                      f"  %mfg_s0{i} = OpExtInst %v2float %1 UnpackHalf2x16 %mfg_y0{i}",
                      f"  %mfg_s1{i} = OpExtInst %v2float %1 UnpackHalf2x16 %mfg_y1{i}",
                      f"  %mfg_e0{i} = OpCompositeExtract %float %mfg_s0{i} 0",
                      f"  %mfg_e1{i} = OpCompositeExtract %float %mfg_s1{i} 0",
                      f"  %mfg_k0{i} = OpFOrdNotEqual %bool %mfg_e0{i} %float_65504",
                      f"  %mfg_k1{i} = OpFOrdNotEqual %bool %mfg_e1{i} %float_65504",
                      f"  %mfg_k{i} = OpLogicalAnd %bool %mfg_k0{i} %mfg_k1{i}",
                      f"  %mfg_kv{i} = OpCompositeConstruct %v2bool %mfg_k{i} %mfg_k{i}",
                      f"  %mfg_ms{i} = OpFSub %v2float %mfg_s0{i} %mfg_s1{i}",
                      f"  %mfg_m{i} = OpSelect %v2float %mfg_kv{i} %mfg_ms{i} %mfg_mn{i}"]
                m = f"%mfg_m{i}"
            l += [f"  %mfg_d{i} = OpVectorTimesScalar %v2float {m} %mfg_c_c",
                  f"  %mfg_u{i} = OpFSub %v2float %162 %mfg_d{i}",
                  f"  %mfg_wq{i} = OpExtInst %v2float %1 FClamp %mfg_u{i} %81 %mfg_one2"]
            return l

        q = "%162"
        for i in range(warp):
            w += step(i, q)
            q = f"%mfg_wq{i}"
        # Where the flows are noisy (glossy reflections, denoised ones most) the steps need not settle and
        # q jumps between unrelated points. One more step measures the residual |q_N - q_N-1| in pixels;
        # past WARP_TOL pixels q falls back toward p, ramping fully back over WARP_RAMP more: there the
        # frame keeps the network's t = 1/2 frame, as at 2x, instead of tearing.
        pv = q
        n = warp
        w += step(n, q)
        w += [
              f"  %mfg_rd = OpFSub %v2float %mfg_wq{n} {pv}",
              "  %mfg_rp = OpFMul %v2float %mfg_rd %161",
              "  %mfg_rl = OpExtInst %float %1 Length %mfg_rp",
              "  %mfg_rt = OpFSub %float %mfg_rl %mfg_c_tol",
              "  %mfg_rr = OpFMul %float %mfg_rt %mfg_c_iramp",
              "  %mfg_rw = OpExtInst %float %1 FClamp %mfg_rr %float_0 %float_1",
              # Across a motion edge the steps must bridge a band |t - 1/2| |m(p) - m(q)| wide (the network's
              # smooth flows at both ends). Past WARP_BIG pixels of band they cannot be trusted (signs and
              # poles at speed broke into blocks or vanished): hand over to the network's own t = 1/2 frame,
              # whole as at 2x, ramping fully over WARP_BIG_RAMP more. A uniform pan, however fast, has no band.
              f"  %mfg_bm = OpFSub %v2float %mfg_mn0 %mfg_mn{n}",
              "  %mfg_bp = OpFMul %v2float %mfg_bm %161",
              "  %mfg_bl = OpExtInst %float %1 Length %mfg_bp",
              "  %mfg_bs = OpFMul %float %mfg_bl %mfg_c_bigc",
              "  %mfg_bt = OpFSub %float %mfg_bs %mfg_c_big",
              "  %mfg_bu = OpFMul %float %mfg_bt %mfg_c_ibigr",
              "  %mfg_bw = OpExtInst %float %1 FClamp %mfg_bu %float_0 %float_1",
              "  %mfg_qw = OpExtInst %float %1 FMax %mfg_rw %mfg_bw",
              "  %mfg_bn = OpFSub %float %float_1 %mfg_bw",
              "  %mfg_cw = OpFMul %float %mfg_rw %mfg_bn",
              "  %mfg_rw2 = OpCompositeConstruct %v2float %mfg_qw %mfg_qw",
              f"  %mfg_wqf = OpExtInst %v2float %1 FMix %mfg_wq{n} %162 %mfg_rw2"]
        q = "%mfg_wqf"
        w += [f"  %mfg_wqs = OpFMul %v2float {q} %161",
              "  %mfg_wqpx = OpFSub %v2float %mfg_wqs %47"]
        ins.setdefault(at, []).extend(w)
        # Where the steps do not settle, p swings between a fast edge and what is behind it: the point seen
        # at p at time t is covered at t = 1/2, so the network's frame there holds the edge (falling back to
        # it drew the edge as dashes beside poles). With straight motion a point uncovered at t and covered at
        # 1/2 is uncovered in the nearer real frame: take it from there along the slower of the two motions
        # (the background's), blended in by the same weight as the fallback.
        mv = (lambda i: f"%mfg_m{i}") if WARP_SPLAT else (lambda i: f"%mfg_mn{i}")
        near0 = t < 0.5
        fb = [f"  %mfg_ln0 = OpExtInst %float %1 Length {mv(n - 1)}",
              f"  %mfg_ln1 = OpExtInst %float %1 Length {mv(n)}",
              "  %mfg_lsl = OpFOrdLessThan %bool %mfg_ln0 %mfg_ln1",
              "  %mfg_lsv = OpCompositeConstruct %v2bool %mfg_lsl %mfg_lsl",
              f"  %mfg_mbg = OpSelect %v2float %mfg_lsv {mv(n - 1)} {mv(n)}",
              "  %mfg_fbo = OpVectorTimesScalar %v2float %mfg_mbg %mfg_c_near",
              "  %mfg_fbu = OpFAdd %v2float %162 %mfg_fbo",
              "  %mfg_fbc = OpExtInst %v2float %1 FClamp %mfg_fbu %500 %164",
              f"  %mfg_fbi = OpLoad %type_2d_image {'%r_input_rgb0' if near0 else '%r_input_rgb1'}",
              "  %mfg_fbs = OpLoad %type_sampler %g_sampler_linear",
              "  %mfg_fbsi = OpSampledImage %type_sampled_image %mfg_fbi %mfg_fbs",
              "  %mfg_fb4 = OpImageSampleExplicitLod %v4float %mfg_fbsi %mfg_fbc Lod %float_0",
              "  %mfg_fb = OpVectorShuffle %v3float %mfg_fb4 %mfg_fb4 0 1 2",
              "  %mfg_col = OpFAdd %v3float %573 %577",
              "  %mfg_rw3 = OpCompositeConstruct %v3float %mfg_cw %mfg_cw %mfg_cw"]
        sub("%578", "OpFAdd %v3float %573 %577", "OpExtInst %v3float %1 FMix %mfg_col %mfg_fb %mfg_rw3", fb)
        # the network's weights, bilinear from its quarter-size tensor around q
        sub("%189", "OpConvertSToF %float %188", "OpCompositeExtract %float %mfg_wqpx 0")
        sub("%195", "OpConvertSToF %float %194", "OpCompositeExtract %float %mfg_wqpx 1")
        for nm, text in (("%361", "OpImageGather %v4uint %360 {} %int_0 ConstOffset %66"),
                         ("%366", "OpImageGather %v4uint %365 {} %int_1 ConstOffset %66"),
                         ("%376", "OpFMul %v2float {} %375"),
                         ("%391", "OpImageGather %v4uint %390 {} %int_0 ConstOffset %66"),
                         ("%396", "OpImageGather %v4uint %395 {} %int_1 ConstOffset %66"),
                         ("%406", "OpFMul %v2float {} %405"),
                         ("%422", "OpFMul %v2float {} %421"),
                         ("%455", "OpFMul %v2float {} %454"),
                         ("%483", "OpFConvert %v2half {}"),
                         ("%498", "OpFSub %v2float {} %481"),
                         ("%510", "OpFSub %v2float {} %450"),
                         ("%520", "OpFAdd %v2float {} %489"),
                         ("%530", "OpFAdd %v2float {} %495")):
            sub(nm, text.format("%162"), text.format(q))
    else:
        # flows
        for nm, op, flow, k, tag in (("%498", "OpFSub", "%481", "k1", "s1"), ("%510", "OpFSub", "%450", "k0", "s0"),
                                     ("%520", "OpFAdd", "%489", "k0", "f0"), ("%530", "OpFAdd", "%495", "k1", "f1")):
            sub(nm, f"{op} %v2float %162 {flow}", f"{op} %v2float %162 %mfg_{tag}",
                [f"  %mfg_{tag} = OpVectorTimesScalar %v2float {flow} %mfg_c_{k}"])

    # weights, loaded up front after %549 and tilted
    after = expect("%549", "OpFConvert %float %548") + 1
    pre = []
    for k in range(4):
        pre += [f"  %mfg_h{k}p = OpAccessChain %_ptr_Function_half %140 %int_{k}",
                f"  %mfg_h{k}v = OpLoad %half %mfg_h{k}p",
                f"  %mfg_h{k} = OpFConvert %float %mfg_h{k}v"]

    def tilt(a, b, tag):   # a: rgb0 side, b: rgb1 side
        x = "x" if decisive > 1 else ""
        out = [f"  %mfg_{tag}s = OpFAdd %float {a} {b}",
               f"  %mfg_{tag}a = OpFMul %float {a} %mfg_c_w0",
               f"  %mfg_{tag}b = OpFMul %float {b} %mfg_c_w1",
               f"  %mfg_{tag}n = OpFAdd %float %mfg_{tag}a %mfg_{tag}b",
               f"  %mfg_{tag}m = OpExtInst %float %1 FMax %mfg_{tag}n %mfg_c_guard",
               f"  %mfg_{tag}r = OpFDiv %float %mfg_{tag}s %mfg_{tag}m",
               f"  %mfg_{tag}A{x} = OpFMul %float %mfg_{tag}a %mfg_{tag}r",
               f"  %mfg_{tag}B{x} = OpFMul %float %mfg_{tag}b %mfg_{tag}r"]
        if decisive == 1:
            return out
        for side in "AB":
            prev = f"%mfg_{tag}{side}x"
            for j in range(1, decisive):
                out.append(f"  %mfg_{tag}{side}p{j} = OpFMul %float {prev} %mfg_{tag}{side}x")
                prev = f"%mfg_{tag}{side}p{j}"
            out.append(f"  %mfg_{tag}{side}q = OpCopyObject %float {prev}")
        return out + [f"  %mfg_{tag}d = OpFAdd %float %mfg_{tag}Aq %mfg_{tag}Bq",
                      f"  %mfg_{tag}dm = OpExtInst %float %1 FMax %mfg_{tag}d %mfg_c_dguard",
                      f"  %mfg_{tag}k = OpFDiv %float %mfg_{tag}s %mfg_{tag}dm",
                      f"  %mfg_{tag}A = OpFMul %float %mfg_{tag}Aq %mfg_{tag}k",
                      f"  %mfg_{tag}B = OpFMul %float %mfg_{tag}Bq %mfg_{tag}k"]

    ins.setdefault(after, []).extend(pre + tilt("%mfg_h1", "%mfg_h0", "p") + tilt("%mfg_h2", "%mfg_h3", "q"))
    for nm, vec, old, new in (("%553", "%541", "%552", "%mfg_pB"), ("%557", "%545", "%556", "%mfg_pA"),
                              ("%562", "%527", "%561", "%mfg_qA"), ("%567", "%537", "%566", "%mfg_qB")):
        sub(nm, f"OpVectorTimesScalar %v3float {vec} {old}", f"OpVectorTimesScalar %v3float {vec} {new}")
    # average term: h4/2 * (m0 rgb0(p) + m1 rgb1(p))
    for nm, vec, k in (("%572", "%571", "m0"), ("%577", "%576", "m1")):
        sub(nm, f"OpVectorTimesScalar %v3float {vec} %549", f"OpVectorTimesScalar %v3float {vec} %mfg_{nm[1:]}",
            [f"  %mfg_{nm[1:]} = OpFMul %float %549 %mfg_c_{k}"])

    out = []
    for i, l in enumerate(lines):
        out += ins.get(i, [])
        out.append(l)
    if warp:
        # spirv-as numbers new names from the module's bound up, past ids the text names by number later on:
        # name every numbered id so the assembler numbers them all afresh.
        out = [re.sub(r"%(\d+)\b", r"%n\1", l) for l in out]
    open(dst, "w", encoding="utf-8", newline="\n").write("\n".join(out))


if __name__ == "__main__":
    main()
