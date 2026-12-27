use super::super::ops::*;
use super::*;

const BUILTIN_HELPER_INVOCATION: u32 = 23;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reach {
    Anywhere,
    Reads,
    Group,
    Pinned,
}

pub(super) fn reach(g: &Graph, i: Ins) -> Reach {
    let inst = g.inst(i);
    if inst.op.pure() || inst.op == Op::Copy {
        return Reach::Anywhere;
    }
    if inst.op.group() {
        return Reach::Group;
    }
    let loose = |access: u32| access & (MEM_ACCESS_VOLATILE | MEM_ACCESS_MAKE_POINTER_VISIBLE) == 0;
    match (inst.op, g.info_of(i)) {
        (Op::VarLoad, Info::Var { var, access, .. }) if loose(*access) => match g.var(*var).class {
            SC_INPUT if g.var(*var).builtin == Some(BUILTIN_HELPER_INVOCATION) => Reach::Reads,
            SC_INPUT | SC_PUSH_CONSTANT | SC_UNIFORM if g.args(i).iter().all(|&v| g.value(v).is_some()) => Reach::Anywhere,
            SC_INPUT | SC_PUSH_CONSTANT | SC_UNIFORM | SC_WORKGROUP | SC_FUNCTION => Reach::Reads,
            _ => Reach::Pinned,
        },
        (Op::Interpolate, _) => Reach::Anywhere,
        (Op::Load, Info::Global { access, .. }) if loose(*access) => Reach::Reads,
        (Op::Read, Info::Read { kind: Kind::Coherent, .. }) => Reach::Pinned,
        (Op::Read | Op::IsHelper, _) => Reach::Reads,
        (Op::ImageLoad, Info::Tex(t)) if t.operands & 0x800 == 0 => Reach::Reads,
        (Op::Tex, Info::Tex(t)) => match t.op {
            OP_IMAGE_SAMPLE_IMPLICIT_LOD | OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD => Reach::Group,
            _ => Reach::Reads,
        },
        (Op::ImageQuery, Info::Tex(t)) if t.op == OP_IMAGE_QUERY_LOD => Reach::Group,
        (Op::ImageQuery, _) => Reach::Reads,
        _ => Reach::Pinned,
    }
}

pub(super) fn of(g: &Graph, i: Ins) -> u32 {
    use Op::*;
    let inst = g.inst(i);
    let wide = inst.bits == 64 || g.args(i).first().is_some_and(|&v| g.bits(v) == 64);
    match inst.op {
        Undef | Const | Spec | Copy | Low | High | Pack | FNeg | FAbs => 0,
        Zext if inst.bits == 64 => 0,
        Not if inst.bits == 1 => 0,
        MulHiU | MulHiS | AlignByte | BfeS | Bfi | Ldexp => 2,
        Mul | MinU | MaxU | MinS | MaxS | Shl | Shr | Sar if wide => 4,
        op if op.pure() && wide => 2,
        Sqrt | Rsq | Exp2 | Log2 | Sin | Cos | FDiv | SinTurns | CosTurns | DivU | ModU | HalfRtz | TypedHalf => 8,
        op if op.pure() => 1,
        Interpolate | VarLoad => 2,
        _ => 6,
    }
}

pub(super) fn words(bits: u8) -> u32 {
    if bits == 64 { 2 } else { 1 }
}
