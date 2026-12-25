import re
import struct

SCATTER_DEPTH, SCATTER_MOTION, SCATTER_FLOW, DISOCCLUSION, BLEND = "depth", "motion", "flow", "disocclusion", "blend"

SETUP, PYRAMID, INPAINT = "setup", "pyramid", "inpaint"
STOCK = (
    (SCATTER_DEPTH, 4460, 0xd63dd2103354abde), (SCATTER_DEPTH, 4460, 0x13189ea02fd1e1bc),
    (SCATTER_MOTION, 14952, 0xa2cb53b6c33bc3ce), (SCATTER_FLOW, 14828, 0xbe7a885409790b2d),
    (DISOCCLUSION, 11720, 0x7e6de2d1d43c0515), (DISOCCLUSION, 11720, 0x8f4727d7838a4b55),
    (BLEND, 19400, 0x3bc1f985d00cfacb), (SETUP, 3400, 0xf0bfbd164c5dce16),
    (PYRAMID, 43928, 0xba5cca351a5684a1), (INPAINT, 12232, 0x463fcaba9b5535de),
)

def f32(x):
    return "%.9g" % struct.unpack("<f", struct.pack("<f", x))[0]

def scaled(flow, tag, k):
    return f"  %mfg_{tag} = OpVectorTimesScalar %v2float {flow} %mfg_c_{k}"

EDITS = {
    SCATTER_DEPTH: [
        ("%83", "OpVectorTimesScalar %v2float %79 %float_0_5", "OpVectorTimesScalar %v2float %79 %mfg_c_c1", []),
    ],
    SCATTER_MOTION: [
        ("%151", "OpFAdd %v2float %121 %150", "OpFAdd %v2float %121 %mfg_to", [scaled("%149", "to", "c1")]),
        ("%158", "OpExtInst %float %1 Pow %157 %float_0_330000013", "OpExtInst %float %1 Pow %mfg_then %float_0_330000013", [
            "  %mfg_now2 = OpFSub %v2float %121 %29",
            "  %mfg_then2 = OpFSub %v2float %151 %29",
            "  %mfg_nowp = OpFMul %v2float %mfg_now2 %120",
            "  %mfg_thenp = OpFMul %v2float %mfg_then2 %120",
            "  %mfg_nowl = OpExtInst %float %1 Length %mfg_nowp",
            "  %mfg_thenl = OpExtInst %float %1 Length %mfg_thenp",
            "  %mfg_thenm = OpExtInst %float %1 FMax %mfg_thenl %mfg_c_one",
            "  %mfg_out = OpFDiv %float %mfg_nowl %mfg_thenm",
            "  %mfg_outc = OpExtInst %float %1 FClamp %mfg_out %mfg_c_least %mfg_c_most",
            "  %mfg_then = OpFMul %float %157 %mfg_outc",
        ]),
    ],
    SCATTER_FLOW: [
        ("%566", "OpFAdd %v2float %225 %226", "OpFAdd %v2float %225 %mfg_to", [scaled("%210", "to", "c1")]),
    ],
    DISOCCLUSION: [
        ("%194", "OpFAdd %v2float %101 %193", "OpFAdd %v2float %101 %mfg_before", [scaled("%193", "before", "k0")]),
        ("%311", "OpFSub %v2float %101 %193", "OpFSub %v2float %101 %mfg_after", [scaled("%193", "after", "k1")]),
        ("%425", "OpFAdd %v2float %101 %424", "OpFAdd %v2float %101 %mfg_before2", [scaled("%424", "before2", "k0")]),
        ("%437", "OpFSub %v2float %101 %424", "OpFSub %v2float %101 %mfg_after2", [scaled("%424", "after2", "k1")]),
    ],
}

def variant(asm, kind, t):
    """The spirv-dis text of a stock pass as its variant at time t."""
    consts = {"c1": 1 - t, "k0": 2 * t, "k1": 2 * (1 - t), "one": 1, "least": 0.5, "most": 3}
    lines = asm.split("\n")
    at = {m.group(1): i for i, l in enumerate(lines) if (m := re.match(r"^\s*(%\w+) = ", l))}
    before = {}
    for name, old, new, extra in EDITS[kind]:
        got = re.sub(r"\s+", " ", lines[at[name]].split("=", 1)[1].strip())
        if got != old:
            raise SystemExit(f"{kind}: anchor mismatch at {name}: {got!r} != {old!r}")
        lines[at[name]] = f"  {name} = {new}"
        before.setdefault(at[name], []).extend(extra)
    entry = next(i for i, l in enumerate(lines) if "OpFunction " in l)
    text = "\n".join(l for e in EDITS[kind] for l in [e[2]] + e[3])
    before[entry] = [f"  %mfg_c_{k} = OpConstant %float {f32(v)}" for k, v in consts.items() if f"%mfg_c_{k}" in text]
    return "\n".join(l for i, line in enumerate(lines) for l in before.get(i, []) + [line])
