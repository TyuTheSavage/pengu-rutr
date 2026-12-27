use super::super::ops::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub(super) enum Op {
    Undef,
    Const,
    Spec,
    Phi,
    Copy,

    Add,
    Sub,
    Mul,
    MulHiU,
    MulHiS,
    DivU,
    ModU,
    Neg,
    Not,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    MinU,
    MaxU,
    MinS,
    MaxS,
    AbsS,
    BfeU,
    BfeS,
    Bfi,
    Rev,
    Count,
    Lsb,
    MsbU,
    MsbS,

    Low,
    High,
    Pack,
    Zext,
    Sext,

    Eq,
    Ne,
    LtU,
    GeU,
    LtS,
    GeS,
    Select,

    FAdd,
    FSub,
    FMul,
    FDiv,
    Fma,
    FNeg,
    FAbs,
    FMin,
    FMax,
    Floor,
    Ceil,
    Trunc,
    Round,
    Fract,
    Sqrt,
    Rsq,
    Exp2,
    Log2,
    Sin,
    Cos,
    Ldexp,
    FEq,
    FNe,
    FLt,
    FGe,
    F2U,
    F2S,
    U2F,
    S2F,
    F2F,
    PackHalf,
    PackSnorm,
    PackUnorm,
    UnpackSnorm,
    UnpackUnorm,
    Mantissa,
    Exponent,

    AlignByte,
    HalfRtz,
    TypedHalf,
    FAddRtz,
    FMulRtz,
    SinTurns,
    CosTurns,

    Load,
    Store,
    Atomic,
    VarLoad,
    VarStore,
    VarAtomic,
    Read,
    Write,

    Tex,
    ImageLoad,
    ImageStore,
    ImageAtomic,
    ImageQuery,
    Interpolate,

    Ballot,
    InverseBallot,
    Elect,
    Any,
    All,
    Broadcast,
    BroadcastFirst,
    Shuffle,
    ShuffleXor,
    QuadBroadcast,
    QuadSwap,
    BallotCount,
    BallotLsb,
    BallotMsb,
    Reduce,

    Barrier,
    MemoryBarrier,
    WaveBarrier,
    Demote,
    IsHelper,
    Clock,
    SetMeshOutputs,
    EmitVertex,
    EndPrimitive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    Int,
    Float,
    Bool,
}

impl Op {
    pub(super) fn pure(self) -> bool {
        (Op::Add..=Op::CosTurns).contains(&self)
    }

    pub(super) fn commutes(self) -> bool {
        use Op::*;
        matches!(
            self,
            Add | Mul | MulHiU | MulHiS | And | Or | Xor | MinU | MaxU | MinS | MaxS | Eq | Ne | FAdd | FMul | FEq | FNe | FAddRtz | FMulRtz
        )
    }

    pub(super) fn float_args(self) -> bool {
        use Op::*;
        (FAdd..=F2S).contains(&self) || matches!(self, F2F | PackHalf | PackSnorm | PackUnorm | Mantissa | Exponent | FAddRtz | FMulRtz | SinTurns | CosTurns)
    }

    pub(super) fn float_result(self) -> bool {
        use Op::*;
        (FAdd..=Ldexp).contains(&self) || matches!(self, U2F | S2F | F2F | UnpackSnorm | UnpackUnorm | Mantissa | FAddRtz | FMulRtz | SinTurns | CosTurns)
    }

    pub(super) fn effect(self) -> bool {
        use Op::*;
        matches!(
            self,
            Store | Write | Atomic | VarStore | VarAtomic | ImageStore | ImageAtomic | Barrier | MemoryBarrier | WaveBarrier | Demote | SetMeshOutputs
                | EmitVertex | EndPrimitive
        )
    }

    pub(super) fn group(self) -> bool {
        (Op::Ballot..=Op::Reduce).contains(&self)
    }

    pub(super) fn spirv(self) -> Option<(u32, Class, Class)> {
        use Class::*;
        use Op::*;
        Some(match self {
            Add => (OP_I_ADD, Int, Int),
            Sub => (OP_I_SUB, Int, Int),
            Mul => (OP_I_MUL, Int, Int),
            DivU => (OP_U_DIV, Int, Int),
            ModU => (OP_U_MOD, Int, Int),
            Neg => (OP_S_NEGATE, Int, Int),
            Not => (OP_NOT, Int, Int),
            And => (OP_BITWISE_AND, Int, Int),
            Or => (OP_BITWISE_OR, Int, Int),
            Xor => (OP_BITWISE_XOR, Int, Int),
            Shl => (OP_SHIFT_LEFT_LOGICAL, Int, Int),
            Shr => (OP_SHIFT_RIGHT_LOGICAL, Int, Int),
            Sar => (OP_SHIFT_RIGHT_ARITHMETIC, Int, Int),
            BfeU => (OP_BITFIELD_U_EXTRACT, Int, Int),
            Bfi => (OP_BITFIELD_INSERT, Int, Int),
            Rev => (OP_BIT_REVERSE, Int, Int),
            Count => (OP_BIT_COUNT, Int, Int),
            Low | Zext => (OP_U_CONVERT, Int, Int),
            Eq => (OP_I_EQUAL, Int, Bool),
            Ne => (OP_I_NOT_EQUAL, Int, Bool),
            LtU => (OP_U_LESS_THAN, Int, Bool),
            GeU => (OP_U_GREATER_THAN_EQUAL, Int, Bool),
            LtS => (OP_S_LESS_THAN, Int, Bool),
            GeS => (OP_S_GREATER_THAN_EQUAL, Int, Bool),
            FAdd => (OP_F_ADD, Float, Float),
            FSub => (OP_F_SUB, Float, Float),
            FMul => (OP_F_MUL, Float, Float),
            FDiv => (OP_F_DIV, Float, Float),
            FNeg => (OP_F_NEGATE, Float, Float),
            FEq => (OP_F_ORD_EQUAL, Float, Bool),
            FNe => (OP_F_UNORD_NOT_EQUAL, Float, Bool),
            FLt => (OP_F_ORD_LESS_THAN, Float, Bool),
            FGe => (OP_F_ORD_GREATER_THAN_EQUAL, Float, Bool),
            F2U => (OP_CONVERT_F_TO_U, Float, Int),
            U2F => (OP_CONVERT_U_TO_F, Int, Float),
            F2F => (OP_F_CONVERT, Float, Float),
            _ => return None,
        })
    }

    pub(super) fn glsl(self) -> Option<(u32, Class, Class)> {
        use Class::*;
        use Op::*;
        Some(match self {
            MinU => (GLSL_U_MIN, Int, Int),
            MaxU => (GLSL_U_MAX, Int, Int),
            Lsb => (GLSL_FIND_I_LSB, Int, Int),
            MsbU => (GLSL_FIND_U_MSB, Int, Int),
            Fma => (GLSL_FMA, Float, Float),
            FAbs => (GLSL_F_ABS, Float, Float),
            FMin => (GLSL_N_MIN, Float, Float),
            FMax => (GLSL_N_MAX, Float, Float),
            Floor => (GLSL_FLOOR, Float, Float),
            Ceil => (GLSL_CEIL, Float, Float),
            Trunc => (GLSL_TRUNC, Float, Float),
            Round => (GLSL_ROUND_EVEN, Float, Float),
            Fract => (GLSL_FRACT, Float, Float),
            Sqrt => (GLSL_SQRT, Float, Float),
            Rsq => (GLSL_INVERSE_SQRT, Float, Float),
            Exp2 => (GLSL_EXP2, Float, Float),
            Log2 => (GLSL_LOG2, Float, Float),
            Sin => (GLSL_SIN, Float, Float),
            Cos => (14, Float, Float),
            _ => return None,
        })
    }
}
