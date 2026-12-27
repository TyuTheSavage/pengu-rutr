pub(crate) mod alignment;
pub(crate) mod builder;
mod canonical;
mod constant_phis;
mod dead_code;
pub(crate) mod flow;
pub(crate) mod graph;
mod gvn;
mod invariants;
mod lane_values;
pub mod lift;
mod masks;
mod mem2reg;
pub(crate) mod nir;
pub mod numbered;
mod nvk;
pub(crate) mod ops;
pub(crate) mod predicates;
mod simplify;
pub(crate) mod spirv;

use std::collections::BTreeSet;

pub(crate) use mem2reg::{Promote, Registers};
use ops::*;

#[derive(Clone, Copy, Debug)]
pub struct Inst {
    pub op: u32,
    pub ty: u32,
    pub id: u32,
    at: u32,
    len: u32,
    #[cfg(feature = "op-tally")]
    pub owner: Option<crate::spirv::op_tally::Key>,
}

#[derive(Default, Clone, Debug)]
pub struct Code {
    pub insts: Vec<Inst>,
    args: Vec<u32>,
}

impl Code {
    pub fn with_capacity(insts: usize) -> Self {
        Self { insts: Vec::with_capacity(insts), args: Vec::with_capacity(3 * insts) }
    }

    pub fn len(&self) -> usize {
        self.insts.len()
    }

    pub fn args(&self, inst: &Inst) -> &[u32] {
        &self.args[inst.at as usize..][..inst.len as usize]
    }

    pub fn args_mut(&mut self, k: usize) -> &mut [u32] {
        let inst = self.insts[k];
        &mut self.args[inst.at as usize..][..inst.len as usize]
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Inst, &[u32])> {
        self.insts.iter().map(|inst| (inst, self.args(inst)))
    }

    #[inline]
    pub fn push(&mut self, op: u32, ty: u32, id: u32, args: &[u32]) {
        self.push_parts(op, ty, id, &[], args);
    }

    #[inline]
    pub fn push_parts(&mut self, op: u32, ty: u32, id: u32, head: &[u32], args: &[u32]) {
        let at = self.args.len() as u32;
        self.args.extend_from_slice(head);
        self.args.extend_from_slice(args);
        self.insts.push(Inst {
            op,
            ty,
            id,
            at,
            len: (head.len() + args.len()) as u32,
            #[cfg(feature = "op-tally")]
            owner: crate::spirv::op_tally::current(),
        });
    }

    pub fn push_for(&mut self, _source: &Inst, op: u32, ty: u32, id: u32, args: &[u32]) {
        self.push(op, ty, id, args);
        #[cfg(feature = "op-tally")]
        {
            self.insts.last_mut().unwrap().owner = _source.owner;
        }
    }

    pub fn copy(&mut self, from: &Self, inst: &Inst) {
        let at = self.args.len() as u32;
        self.args.extend_from_slice(from.args(inst));
        self.insts.push(Inst { at, ..*inst });
    }

    pub fn append(&mut self, other: &Self) {
        let base = self.args.len() as u32;
        self.args.extend_from_slice(&other.args);
        self.insts.extend(other.insts.iter().map(|inst| Inst { at: inst.at + base, ..*inst }));
    }

    pub fn retain(&mut self, mut keep: impl FnMut(usize, &mut Inst, &mut [u32]) -> bool) {
        let mut k = 0;
        let args = &mut self.args;
        self.insts.retain_mut(|inst| {
            let kept = keep(k, inst, &mut args[inst.at as usize..][..inst.len as usize]);
            k += 1;
            kept
        });
    }
}

#[derive(Clone, Debug)]
pub struct Module {
    pub bound: u32,
    pub glsl: u32,
    pub capabilities: BTreeSet<u32>,
    pub extensions: BTreeSet<String>,
    pub vulkan_memory_model: bool,
    pub model: u32,
    pub entry: u32,
    pub entry_name: String,
    pub interface: Vec<u32>,
    pub modes: Code,
    pub names: Code,
    pub annotations: Code,
    pub decls: Code,
    pub functions: Code,
    pub paired_waves: bool,
}

#[derive(Default)]
pub(crate) struct Passes {
    promote: Option<Promote>,
    registers: Option<(u32, Box<Registers>)>,
    masks: Option<masks::Types>,
    reuse_inputs: bool,
    constant_phis: bool,
}

impl Module {
    fn facts(&self) -> u32 {
        let mut apart = self.model == EXEC_MODEL_GL_COMPUTE;
        let mut barrier = false;
        for inst in &self.functions.insts {
            barrier |= inst.op == OP_CONTROL_BARRIER;
            apart &= !matches!(
                inst.op,
                OP_CONTROL_BARRIER..=OP_ATOMIC_XOR | 333..=366 | OP_UAV_ATOMIC | OP_BUFFER_ATOMIC | OP_BVH64_INTERSECT_RAY
                    | OP_READ_CLOCK_KHR | OP_RAY_QUERY_INITIALIZE_KHR | numbered::IMAGE_ATOMIC
                    | OP_GROUP_NON_UNIFORM_QUAD_ALL | OP_GROUP_NON_UNIFORM_QUAD_ANY | OP_DPDX_FINE..=OP_DPDY_COARSE
            );
        }
        for (inst, args) in self.annotations.iter() {
            apart &= !matches!((inst.op, args), (OP_DECORATE, [_, DEC_BUILTIN, 36..=41 | 4416..=4420]));
        }
        apart &= self.modes.iter().any(|(_, args)| {
            matches!(args, &[_, EXEC_MODE_LOCAL_SIZE, x, y, z] if crate::spirv::full_compute_waves([x, y, z]))
        });
        apart &= !self.capabilities.contains(&CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR);
        u32::from(apart) * nir::LANES_APART | u32::from(barrier) * nir::HAS_BARRIER
    }

    pub fn fresh(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    fn types(&self) -> Vec<u32> {
        let mut types = vec![0; self.bound as usize];
        for inst in &self.decls.insts {
            if inst.ty == 0 {
                types[inst.id as usize] = inst.op;
            }
        }
        types
    }

    pub(crate) fn optimize(&mut self, passes: Passes) {
        let Passes { promote, registers, masks, reuse_inputs, constant_phis } = passes;
        if registers.is_none() {
            simplify::run(self);
        }
        if let Some(promote) = promote {
            mem2reg::run(self, promote, registers.as_ref().map(|(entry, file)| (*entry, &**file)));
            if let Some(masks) = &masks {
                masks.project(self);
            }
            simplify::run(self);
            if reuse_inputs {
                canonical::run(self);
                simplify::run(self);
            }
            gvn::run(self, reuse_inputs);
            if reuse_inputs {
                canonical::simplify_paths(self);
            }
            if masks.is_some() && lane_values::run(self) {
                simplify::run(self);
            }
        }
        if constant_phis {
            constant_phis::run(self);
        }
        dead_code::run(self, reuse_inputs);
    }
}

pub(crate) const ANYWHERE: u8 = 1;
pub(crate) const IN_BLOCK: u8 = 2;
pub(crate) const DOMINATED: u8 = 4;
pub(crate) const UNREAD: u8 = 8;

pub(crate) const fn pure(op: u32) -> u8 {
    match op {
        OP_ACCESS_CHAIN | OP_COMPOSITE_CONSTRUCT | OP_COMPOSITE_EXTRACT | OP_VECTOR_EXTRACT_DYNAMIC | OP_SELECT
        | OP_BITCAST | OP_U_CONVERT | OP_S_CONVERT | OP_I_ADD | OP_I_SUB | OP_I_MUL | OP_S_NEGATE | OP_NOT
        | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC | OP_SHIFT_LEFT_LOGICAL | OP_BITWISE_OR
        | OP_BITWISE_XOR | OP_BITWISE_AND | OP_BITFIELD_INSERT | OP_BITFIELD_S_EXTRACT | OP_BITFIELD_U_EXTRACT
        | OP_BIT_COUNT | OP_I_EQUAL..=OP_S_LESS_THAN_EQUAL | OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL
        | OP_LOGICAL_OR | OP_LOGICAL_AND | OP_LOGICAL_NOT => ANYWHERE | IN_BLOCK | DOMINATED | UNREAD,
        OP_F_ADD | OP_F_SUB | OP_F_MUL | OP_F_NEGATE | OP_F_CONVERT | OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F
        | OP_IS_NAN | OP_IS_INF | OP_F_ORD_EQUAL..=OP_F_UNORD_GREATER_THAN_EQUAL => IN_BLOCK | DOMINATED | UNREAD,
        OP_F_DIV => DOMINATED | UNREAD,
        OP_VECTOR_INSERT_DYNAMIC | OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE | OP_I_ADD_CARRY | OP_I_SUB_BORROW
        | OP_U_MUL_EXTENDED | OP_S_MUL_EXTENDED | OP_BIT_REVERSE => DOMINATED,
        OP_GROUP_NON_UNIFORM_BALLOT | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT => UNREAD,
        OP_COPY_OBJECT | OP_PHI | OP_CONVERT_F_TO_U | OP_CONVERT_F_TO_S | OP_CONVERT_U_TO_PTR => UNREAD,
        OP_GLSL..=OP_GLSL_LAST => match op - OP_GLSL {
            GLSL_U_MIN | GLSL_S_MIN | GLSL_U_MAX | GLSL_S_MAX | GLSL_S_CLAMP => ANYWHERE | IN_BLOCK | DOMINATED | UNREAD,
            GLSL_F_ABS | GLSL_S_ABS | GLSL_F_MIN | GLSL_F_MAX | GLSL_N_MIN | GLSL_N_MAX | GLSL_F_CLAMP | GLSL_N_CLAMP
            | GLSL_FMA | GLSL_FIND_I_LSB | GLSL_FIND_U_MSB | GLSL_FIND_S_MSB | GLSL_PACK_HALF_2X16
            | GLSL_UNPACK_HALF_2X16 => DOMINATED | UNREAD,
            GLSL_MODF | GLSL_FREXP => 0,
            _ => UNREAD,
        },
        OP_TEX_SAMPLE | OP_TEX_FETCH | OP_TEX_QUERY | OP_UAV_LOAD | OP_BUFFER_LOAD => UNREAD,
        OP_NVK_ALIGN_BYTE | OP_NVK_I_MAD | OP_NVK_IMAGE_SLOT | OP_NVK_HALF_RTZ | OP_NVK_TYPED_HALF => {
            IN_BLOCK | DOMINATED | UNREAD
        }
        OP_NVK_HEAP_IMAGE | OP_NVK_HEAP_SAMPLER | OP_NVK_LOAD_SCALAR..=OP_NVK_LOAD_BOUNDED | OP_NVK_WARP_BLOCK
        | OP_NVK_READ_BLOCK | OP_NVK_INDEXED_ROW | OP_NVK_RAW_WORDS | OP_NVK_CONSTANT | OP_NVK_READ | OP_NVK_SHARED_READ => UNREAD,
        OP_SIN_TURNS | OP_COS_TURNS | OP_MIX_F16 | OP_F2I_SAT | OP_F2U_SAT | OP_F_ADD_RTZ | OP_F_MUL_RTZ => {
            IN_BLOCK | DOMINATED | UNREAD
        }
        numbered::CONSTANTS | numbered::FMULZ..=numbered::SHIFT_PAIR => IN_BLOCK | DOMINATED | UNREAD,
        OP_DPDX_FINE | OP_DPDY_FINE | OP_DPDX_COARSE | OP_DPDY_COARSE | numbered::LOAD_AT
        | numbered::SAMPLE..=numbered::IMAGE_LOAD => UNREAD,
        _ => 0,
    }
}

pub(crate) const fn has_result(op: u32) -> bool {
    pure(op) != 0
        || matches!(
            op,
            OP_LABEL | OP_LOAD | OP_FUNCTION | OP_FUNCTION_PARAMETER | OP_FUNCTION_CALL | OP_NVK..=OP_NVK_PAIR_FENCE
        )
}

pub(crate) fn value_operands(op: u32, n: usize) -> Option<impl Iterator<Item = usize>> {
    let (head, tail, step) = match op {
        OP_FUNCTION | OP_FUNCTION_PARAMETER | OP_FUNCTION_END | OP_LABEL | OP_SELECTION_MERGE | OP_LOOP_MERGE
        | OP_BRANCH | OP_RETURN | OP_UNREACHABLE | OP_EMIT_VERTEX | OP_END_PRIMITIVE
        | OP_DEMOTE_TO_HELPER_INVOCATION | OP_IS_HELPER_INVOCATION_EXT | OP_GROUP_NON_UNIFORM_ELECT
        | OP_READ_CLOCK_KHR => (0..0, n, 1),
        OP_RETURN_VALUE | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RAY_QUERY_TERMINATE_KHR
        | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR | OP_LOAD | OP_COMPOSITE_EXTRACT => (0..1, n, 1),
        OP_STORE | OP_MEMORY_BARRIER | OP_SET_MESH_OUTPUTS_EXT | OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => (0..2, n, 1),
        OP_CONTROL_BARRIER => (0..3, n, 1),
        numbered::FIRST..=numbered::LAST => {
            let (head, tail) = numbered::head(op);
            (head, tail.min(n), 1)
        }
        OP_BUFFER_LOAD | OP_BUFFER_STORE | OP_BUFFER_ATOMIC => (0..0, 2, 1),
        OP_VARIABLE | OP_FUNCTION_CALL | OP_TEX_SAMPLE | OP_TEX_FETCH | OP_TEX_QUERY | OP_UAV_LOAD | OP_UAV_STORE | OP_UAV_ATOMIC | OP_MIX_F16 => (0..0, 1, 1),
        OP_PHI => (0..0, 0, 2),
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT | OP_GROUP_NON_UNIFORM_I_ADD | OP_GROUP_NON_UNIFORM_S_MIN
        | OP_GROUP_NON_UNIFORM_U_MIN | OP_GROUP_NON_UNIFORM_S_MAX | OP_GROUP_NON_UNIFORM_U_MAX
        | OP_GROUP_NON_UNIFORM_BITWISE_AND | OP_GROUP_NON_UNIFORM_BITWISE_OR
        | OP_GROUP_NON_UNIFORM_BITWISE_XOR | OP_GROUP_NON_UNIFORM_F_ADD | OP_GROUP_NON_UNIFORM_F_MIN
        | OP_GROUP_NON_UNIFORM_F_MAX => (0..1, 2, 1),
        OP_IMAGE_SAMPLE_IMPLICIT_LOD | OP_IMAGE_SAMPLE_EXPLICIT_LOD | OP_IMAGE_FETCH | OP_IMAGE_READ => (0..2, 3, 1),
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD | OP_IMAGE_GATHER
        | OP_IMAGE_DREF_GATHER => (0..3, 4, 1),
        OP_IMAGE_WRITE => (0..3, 4, 1),
        OP_ACCESS_CHAIN | OP_COMPOSITE_CONSTRUCT | OP_VECTOR_EXTRACT_DYNAMIC | OP_COPY_OBJECT | OP_SAMPLED_IMAGE
        | OP_IMAGE_TEXEL_POINTER | OP_IMAGE_QUERY_SIZE_LOD | OP_IMAGE_QUERY_SIZE | OP_IMAGE_QUERY_LOD
        | OP_IMAGE_QUERY_LEVELS | OP_IMAGE_QUERY_SAMPLES | OP_CONVERT_F_TO_U | OP_CONVERT_F_TO_S
        | OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F | OP_U_CONVERT | OP_S_CONVERT | OP_F_CONVERT
        | OP_CONVERT_U_TO_PTR | OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR | OP_BITCAST | OP_S_NEGATE
        | OP_F_NEGATE | OP_I_ADD | OP_F_ADD | OP_I_SUB | OP_F_SUB | OP_I_MUL | OP_F_MUL | OP_U_DIV | OP_F_DIV
        | OP_U_MOD | OP_I_ADD_CARRY | OP_I_SUB_BORROW | OP_U_MUL_EXTENDED | OP_S_MUL_EXTENDED | OP_IS_NAN
        | OP_IS_INF | OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL | OP_LOGICAL_OR | OP_LOGICAL_AND | OP_LOGICAL_NOT
        | OP_SELECT | OP_I_EQUAL..=OP_F_UNORD_GREATER_THAN_EQUAL | OP_SHIFT_RIGHT_LOGICAL
        | OP_SHIFT_RIGHT_ARITHMETIC | OP_SHIFT_LEFT_LOGICAL | OP_BITWISE_OR | OP_BITWISE_XOR | OP_BITWISE_AND
        | OP_NOT | OP_BITFIELD_INSERT | OP_BITFIELD_S_EXTRACT | OP_BITFIELD_U_EXTRACT | OP_BIT_REVERSE
        | OP_BIT_COUNT | OP_ATOMIC_EXCHANGE | OP_ATOMIC_COMPARE_EXCHANGE | OP_ATOMIC_I_ADD | OP_ATOMIC_I_SUB
        | OP_ATOMIC_S_MIN | OP_ATOMIC_U_MIN | OP_ATOMIC_S_MAX | OP_ATOMIC_U_MAX | OP_ATOMIC_AND | OP_ATOMIC_OR
        | OP_ATOMIC_XOR | OP_GROUP_NON_UNIFORM_ANY | OP_GROUP_NON_UNIFORM_ALL | OP_GROUP_NON_UNIFORM_ALL_EQUAL
        | OP_GROUP_NON_UNIFORM_QUAD_ANY | OP_GROUP_NON_UNIFORM_QUAD_ALL | OP_DPDX_FINE | OP_DPDY_FINE
        | OP_DPDX_COARSE | OP_DPDY_COARSE | OP_GROUP_NON_UNIFORM_BROADCAST
        | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST | OP_GROUP_NON_UNIFORM_BALLOT | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT
        | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB
        | OP_GROUP_NON_UNIFORM_SHUFFLE | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
        | OP_GROUP_NON_UNIFORM_QUAD_SWAP | OP_RAY_QUERY_INITIALIZE_KHR | OP_EMIT_MESH_TASKS_EXT
        | OP_RAY_QUERY_PROCEED_KHR | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
        | OP_RAY_QUERY_GET_INTERSECTION_T_KHR | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR
        | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR
        | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_OFFSET_KHR
        | OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR | OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR
        | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR | OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR
        | OP_RAY_QUERY_GET_INTERSECTION_TRIANGLE_VERTEX_POSITIONS_KHR
        | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR | OP_GLSL..=OP_GLSL_LAST | OP_SIN_TURNS | OP_COS_TURNS
        | OP_F2I_SAT | OP_F2U_SAT | OP_F_ADD_RTZ | OP_F_MUL_RTZ | OP_BVH64_INTERSECT_RAY | OP_VECTOR_INSERT_DYNAMIC
        | OP_NVK..=OP_NVK_PAIR_FENCE => (0..0, 0, 1),
        _ => return None,
    };
    Some((head.start..head.end.min(n)).chain((tail..n).step_by(step)))
}

pub(crate) fn values(op: u32, args: &[u32]) -> impl Iterator<Item = u32> + '_ {
    let known = value_operands(op, args.len());
    let every = if known.is_some() { 0..0 } else { 0..args.len() };
    known.into_iter().flatten().chain(every).map(move |i| args[i])
}

pub(crate) fn opaque_ids(code: &Code, opaque: &mut [bool]) {
    for (inst, args) in code.iter() {
        if value_operands(inst.op, args.len()).is_some() {
            continue;
        }
        for &word in args {
            if let Some(slot) = opaque.get_mut(word as usize) {
                *slot = true;
            }
        }
    }
}

pub(crate) fn resolve(replace: &[u32], mut id: u32) -> u32 {
    while let Some(&next) = replace.get(id as usize)
        && next != 0
    {
        id = next;
    }
    id
}
