use super::ops::*;

fn memory(inst: &[u32], mask_at: usize) -> Option<usize> {
    let Some(&mask) = inst.get(mask_at) else {
        return (inst.len() == mask_at).then_some(mask_at);
    };
    let ids = MEM_ACCESS_MAKE_POINTER_AVAILABLE | MEM_ACCESS_MAKE_POINTER_VISIBLE;
    let known = ids | MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER | 4;
    let first = mask_at + 1 + usize::from(mask & MEM_ACCESS_ALIGNED != 0);
    (mask & !known == 0 && first + (mask & ids).count_ones() as usize == inst.len())
        .then_some(first)
}

fn image(inst: &[u32], mask_at: usize, required: bool) -> Option<usize> {
    let Some(&mask) = inst.get(mask_at) else {
        return (!required && inst.len() == mask_at).then_some(mask_at);
    };
    let ids = (mask & 0x1_03ff).count_ones() as usize + usize::from(mask & IMG_OP_GRAD != 0);
    (mask & !0x1_7fff == 0 && mask_at + 1 + ids == inst.len()).then_some(mask_at + 1)
}

pub(super) fn operands(inst: &[u32], mut id: impl FnMut(usize)) -> Option<Option<usize>> {
    let header = *inst.first()?;
    let op = header & 0xffff;
    let n = inst.len();
    if (header >> 16) as usize != n {
        return None;
    }
    let (result, skip, resume) = match (op, n) {
        (OP_CAPABILITY, 2) | (OP_EXTENSION, 2..) | (OP_MEMORY_MODEL, 3) => (None, 1, n),
        (OP_EXECUTION_MODE | OP_NAME, 3..) => (None, 2, n),
        (OP_ENTRY_POINT, 4..) => {
            let end = inst[3..]
                .iter()
                .position(|w| w.to_le_bytes().contains(&0))?
                + 4;
            id(2);
            (None, 1, end)
        }
        (OP_DECORATE, 3..) | (OP_MEMBER_DECORATE, 4..) => {
            let at = if op == OP_DECORATE { 2 } else { 3 };
            let count = match inst[at] {
                DEC_BLOCK
                | DEC_NO_PERSPECTIVE
                | DEC_FLAT
                | DEC_CENTROID
                | DEC_SAMPLE
                | DEC_NON_WRITABLE
                | DEC_PER_PRIMITIVE_EXT
                | DEC_PER_VERTEX_KHR
                | DEC_NON_UNIFORM
                | DEC_NO_CONTRACTION => 0,
                DEC_SPEC_ID | DEC_ARRAY_STRIDE | DEC_BUILTIN | DEC_LOCATION | DEC_COMPONENT
                | DEC_INDEX | DEC_BINDING | DEC_DESCRIPTOR_SET | DEC_OFFSET => 1,
                _ => return None,
            };
            if n != at + 1 + count {
                return None;
            }
            (None, 2, n)
        }
        (OP_EXT_INST_IMPORT, 3..) | (OP_TYPE_INT, 4) | (OP_TYPE_FLOAT, 3) => (Some(1), 2, n),
        (OP_TYPE_VECTOR | OP_TYPE_MATRIX, 4) | (OP_TYPE_IMAGE, 9 | 10) => (Some(1), 3, n),
        (OP_TYPE_POINTER, 4) => (Some(1), 2, 3),
        (
            OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_SAMPLER
            | OP_TYPE_RAY_QUERY_KHR
            | OP_TYPE_ACCELERATION_STRUCTURE_KHR
            | OP_LABEL,
            2,
        )
        | (OP_TYPE_SAMPLED_IMAGE | OP_TYPE_RUNTIME_ARRAY, 3)
        | (OP_TYPE_ARRAY, 4)
        | (OP_TYPE_FUNCTION, 3..)
        | (OP_TYPE_STRUCT, 2..) => (Some(1), n, n),
        (OP_CONSTANT | OP_SPEC_CONSTANT, 4 | 5) => (Some(2), 3, n),
        (OP_FUNCTION, 5) | (OP_VARIABLE, 4 | 5) => (Some(2), 3, 4),
        (OP_EXT_INST, 6..) if inst[3] == 1 && (1..=81).contains(&inst[4]) => (Some(2), 4, 5),
        (OP_LOAD, 4..) => (Some(2), 4, memory(inst, 4)?),
        (OP_STORE, 3..) => (None, 3, memory(inst, 3)?),
        (OP_COMPOSITE_EXTRACT, 5..) => (Some(2), 4, n),
        (OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE, 6..) => (Some(2), 5, n),
        (
            OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_FETCH
            | OP_IMAGE_READ,
            5..,
        ) => (
            Some(2),
            5,
            image(inst, 5, op == OP_IMAGE_SAMPLE_EXPLICIT_LOD)?,
        ),
        (
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER,
            6..,
        ) => (
            Some(2),
            6,
            image(inst, 6, op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD)?,
        ),
        (OP_IMAGE_WRITE, 4..) => (None, 4, image(inst, 4, false)?),
        (OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, 6)
        | (
            OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_S_MIN
            | OP_GROUP_NON_UNIFORM_U_MIN
            | OP_GROUP_NON_UNIFORM_S_MAX
            | OP_GROUP_NON_UNIFORM_U_MAX
            | OP_GROUP_NON_UNIFORM_BITWISE_AND
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR,
            6 | 7,
        ) => (Some(2), 4, 5),
        (OP_SELECTION_MERGE, 3) => (None, 2, n),
        (OP_LOOP_MERGE, 4) if inst[3] == LOOP_CONTROL_NONE => (None, 3, n),
        (OP_BRANCH_CONDITIONAL, 4 | 6) => (None, 4, n),
        (OP_SWITCH, 3..) if n % 2 == 1 => {
            id(1);
            id(2);
            for i in (4..n).step_by(2) {
                id(i);
            }
            return Some(None);
        }
        (OP_PHI, 5..) if n % 2 == 1 => (Some(2), n, n),
        (
            OP_FUNCTION_END
            | OP_RETURN
            | OP_UNREACHABLE
            | OP_EMIT_VERTEX
            | OP_END_PRIMITIVE
            | OP_DEMOTE_TO_HELPER_INVOCATION,
            1,
        )
        | (
            OP_RETURN_VALUE
            | OP_BRANCH
            | OP_RAY_QUERY_TERMINATE_KHR
            | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR,
            2,
        )
        | (OP_MEMORY_BARRIER | OP_SET_MESH_OUTPUTS_EXT, 3)
        | (OP_CONTROL_BARRIER, 4)
        | (OP_EMIT_MESH_TASKS_EXT, 4 | 5)
        | (OP_RAY_QUERY_INITIALIZE_KHR, 9) => (None, n, n),
        (
            OP_UNDEF
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT_NULL
            | OP_FUNCTION_PARAMETER
            | OP_IS_HELPER_INVOCATION_EXT,
            3,
        )
        | (OP_CONSTANT_COMPOSITE | OP_COMPOSITE_CONSTRUCT, 3..)
        | (OP_ACCESS_CHAIN | OP_FUNCTION_CALL, 4..)
        | (
            OP_IMAGE_QUERY_SIZE
            | OP_IMAGE_QUERY_LEVELS
            | OP_IMAGE_QUERY_SAMPLES
            | OP_COPY_OBJECT
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_U_TO_F
            | OP_U_CONVERT
            | OP_S_CONVERT
            | OP_F_CONVERT
            | OP_CONVERT_U_TO_PTR
            | OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR
            | OP_BITCAST
            | OP_S_NEGATE
            | OP_F_NEGATE
            | OP_IS_NAN
            | OP_IS_INF
            | OP_LOGICAL_NOT
            | OP_NOT
            | OP_BIT_REVERSE
            | OP_BIT_COUNT
            | OP_GROUP_NON_UNIFORM_ELECT
            | OP_READ_CLOCK_KHR
            | OP_RAY_QUERY_PROCEED_KHR,
            4,
        )
        | (
            OP_VECTOR_EXTRACT_DYNAMIC
            | OP_SAMPLED_IMAGE
            | OP_IMAGE_QUERY_SIZE_LOD
            | OP_IMAGE_QUERY_LOD
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | OP_U_DIV
            | OP_F_DIV
            | OP_U_MOD
            | OP_I_ADD_CARRY
            | OP_I_SUB_BORROW
            | OP_U_MUL_EXTENDED
            | OP_S_MUL_EXTENDED
            | OP_LOGICAL_EQUAL
            | OP_LOGICAL_NOT_EQUAL
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_I_EQUAL..=OP_F_UNORD_GREATER_THAN_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_GROUP_NON_UNIFORM_ANY
            | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT
            | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
            | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB
            | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_T_KHR..=OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_TRIANGLE_VERTEX_POSITIONS_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
            5,
        )
        | (
            OP_IMAGE_TEXEL_POINTER
            | OP_SELECT
            | OP_BITFIELD_S_EXTRACT
            | OP_BITFIELD_U_EXTRACT
            | OP_GROUP_NON_UNIFORM_BROADCAST
            | OP_GROUP_NON_UNIFORM_SHUFFLE
            | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            | OP_GROUP_NON_UNIFORM_QUAD_SWAP,
            6,
        )
        | (OP_BITFIELD_INSERT | OP_ATOMIC_EXCHANGE | OP_ATOMIC_I_ADD..=OP_ATOMIC_XOR, 7)
        | (OP_ATOMIC_COMPARE_EXCHANGE, 9) => (Some(2), n, n),
        _ => return None,
    };
    for i in (1..skip).chain(resume..n) {
        id(i);
    }
    Some(result)
}
