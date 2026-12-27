use std::collections::{BTreeSet, HashMap, HashSet};

use super::ops::*;
use super::{ANYWHERE, Code, IN_BLOCK, Module, Passes, Promote, has_result, pure};
use crate::spirv::{indexed_abi::*, op_tally};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeKey {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(u32, u32),
    Matrix(u32, u32),
    Array(u32, u32),
    RuntimeArray(u32),
    Image {
        sampled_ty: u32,
        dim: u32,
        depth: u32,
        arrayed: u32,
        ms: u32,
        sampled: u32,
        format: u32,
    },
    Sampler,
    SampledImage(u32),
    Struct(Vec<u32>, StructKind),
    Pointer(u32, u32),
    Function(u32, Vec<u32>),
    AccelerationStructure,
    RayQuery,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StructKind {
    PushConstants,
    IndexedGlobals,
    PhysBufBlock(u32),
    CarryResult,
    FrexpResult(u32),
    MeshVertexBlock,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    Bool(bool),
    U16(u16),
    U32(u32),
    I32(i32),
    U64(u64),
    F16(u16),
    F32(u32),
    F64(u64),
    Null(u32),
}

#[derive(Clone, Copy)]
enum Invariant {
    U32(u32),
    I32(i32),
    F32(u32),
    Other,
}

#[derive(Default)]
pub struct Body {
    overwritten: Vec<u32>,
    pending: Vec<u32>,
    committed: u32,
    code: Code,
}

impl std::ops::Deref for Body {
    type Target = Code;
    fn deref(&self) -> &Code {
        &self.code
    }
}

impl std::ops::DerefMut for Body {
    fn deref_mut(&mut self) -> &mut Code {
        &mut self.code
    }
}

impl Body {
    fn flush_into(&self, out: &mut Code) {
        if self.overwritten.is_empty() {
            out.append(&self.code);
            return;
        }
        let mut skipped = self.overwritten.clone();
        skipped.sort_unstable();
        let mut skipped = skipped.into_iter().peekable();
        for (k, inst) in self.code.insts.iter().enumerate() {
            if skipped.next_if(|&end| end as usize == k + 1).is_none() {
                out.copy(&self.code, inst);
            }
        }
    }
}

pub struct HelperFuncState {
    fn_id: u32,
    ret_ty: u32,
    fn_ty: u32,
    control: u32,
    params: Vec<(u32, u32)>,
    entry_label: u32,
    saved_local_vars: Body,
    saved_prelude: Body,
    saved_hoisted: HashMap<(u32, u32, Vec<u32>), u32>,
    saved_hoisted_ids: HashSet<u32>,
    saved_in_block: HashMap<(u32, u32, Vec<u32>), u32>,
    saved_body: Body,
    saved_cur_label: u32,
    _tally: op_tally::OpGuard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootLanes {
    Constant,
    One,
    Two,
    Four,
}

impl RootLanes {
    pub(crate) const fn count(self) -> u32 {
        match self {
            Self::Constant | Self::Four => 4,
            Self::Two => 2,
            Self::One => 1,
        }
    }

    const fn class(self) -> u32 {
        match self {
            Self::Constant => SC_UNIFORM,
            _ => SC_STORAGE_BUFFER,
        }
    }
}

pub struct Builder {
    pub(crate) facts: crate::spirv::facts::Facts,
    value_types: Vec<u32>,
    pub(crate) address_bits: Option<Vec<super::alignment::LowBits>>,
    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<String>,
    exec_model: u32,
    entry_point_id: u32,
    entry_point_name: String,
    interface_vars: Vec<u32>,
    exec_modes: Code,
    debug_names: Code,
    annotations: Code,
    types_consts_globals: Code,
    types: HashMap<TypeKey, u32>,
    consts: HashMap<ConstKey, u32>,
    bitcast_src: HashMap<u32, (u32, u32)>,
    undefs: HashMap<u32, u32>,
    local_vars: Body,
    /// Instructions of the current function's entry block, after its variables.
    prelude: Body,
    hoisting: bool,
    /// Ids whose value is the same everywhere in an invocation: constants, and the variables of
    /// storage classes the shader cannot write.
    invariant: HashMap<u32, Invariant>,
    /// Instructions computed from invariant ids alone, emitted once in the current function's
    /// prelude: key (opcode, type, operands) to result.
    hoisted: HashMap<(u32, u32, Vec<u32>), u32>,
    hoisted_ids: HashSet<u32>,
    /// Instructions of the current block with no side effect, key (opcode, type, operands) to
    /// result: an earlier one in the same block dominates a later one.
    in_block: HashMap<(u32, u32, Vec<u32>), u32>,
    body: Body,
    helper_funcs: Code,
    glsl: u32,
    vulkan_memory_model: bool,
    push_constants_var: Option<u32>,
    indexed_globals_var: Option<u32>,
    root_blocks: [Option<u32>; 4],
    root_vars: std::collections::BTreeMap<u32, u32>,
    indexed_sampler_array: Option<u32>,
    texel_arrays: [Option<(u32, u32)>; 5],
    cell_arrays: [Option<(u32, u32)>; 2],
    indexed_sampled_arrays: HashMap<(u32, u32), (u32, u32)>,
    indexed_storage_arrays: HashMap<(u32, u32), (u32, u32)>,
    pub(crate) preserve_loop_vars: bool,
    cur_label: u32,
    dominator_cse: bool,
    pub(crate) project_masks: bool,
    pub(crate) own_ir: bool,
    pub(crate) reuse_inputs: bool,
    pub(crate) constant_phis: bool,
    pub(crate) paired_waves: bool,
    pub(crate) upper_half: HashSet<u32>,
    registers: Option<Box<super::mem2reg::Registers>>,
}

impl Builder {
    pub fn new(exec_model: u32, entry_point_name: &str) -> Self {
        let mut b = Self {
            facts: crate::spirv::facts::Facts::default(),
            value_types: vec![0],
            address_bits: None,
            capabilities: BTreeSet::new(),
            extensions: BTreeSet::new(),
            exec_model,
            entry_point_id: 0,
            entry_point_name: entry_point_name.to_string(),
            interface_vars: Vec::new(),
            exec_modes: Code::default(),
            debug_names: Code::default(),
            annotations: Code::default(),
            types_consts_globals: Code::default(),
            types: HashMap::new(),
            consts: HashMap::new(),
            bitcast_src: HashMap::new(),
            undefs: HashMap::new(),
            local_vars: Body::default(),
            prelude: Body::default(),
            hoisting: true,
            invariant: HashMap::new(),
            hoisted: HashMap::new(),
            hoisted_ids: HashSet::new(),
            in_block: HashMap::new(),
            body: Body::default(),
            helper_funcs: Code::default(),
            preserve_loop_vars: false,
            cur_label: 0,
            glsl: 0,
            vulkan_memory_model: false,
            push_constants_var: None,
            indexed_globals_var: None,
            root_blocks: [None; 4],
            root_vars: Default::default(),
            indexed_sampler_array: None,
            texel_arrays: [None; 5],
            cell_arrays: [None; 2],
            indexed_sampled_arrays: HashMap::new(),
            indexed_storage_arrays: HashMap::new(),
            dominator_cse: false,
            project_masks: false,
            own_ir: false,
            reuse_inputs: false,
            constant_phis: false,
            paired_waves: false,
            upper_half: HashSet::new(),
            registers: None,
        };
        b.add_capability(CAP_SHADER);
        b.add_capability(CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        b.add_capability(CAP_INT64);
        b.glsl = b.alloc_id();
        b.entry_point_id = b.alloc_id();
        b
    }

    pub fn alloc_id(&mut self) -> u32 {
        self.typed_id(0)
    }

    fn typed_id(&mut self, ty: u32) -> u32 {
        let id = self.value_types.len() as u32;
        self.value_types.push(ty);
        id
    }

    pub fn add_capability(&mut self, cap: u32) {
        self.capabilities.insert(cap);
    }

    pub fn add_extension(&mut self, ext: &str) {
        self.extensions.insert(ext.to_string());
    }

    pub fn enable_vulkan_memory_model(&mut self) {
        self.vulkan_memory_model = true;
        self.add_capability(CAP_VULKAN_MEMORY_MODEL);
        self.add_capability(CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
    }

    pub fn texel_operands(&self, coherent: bool, sample: Option<u32>) -> Vec<u32> {
        let mut mask = if sample.is_some() { IMG_OP_SAMPLE } else { IMG_OP_NONE };
        if coherent && self.vulkan_memory_model {
            mask |= IMG_OP_NON_PRIVATE_TEXEL | IMG_OP_VOLATILE_TEXEL;
        }
        if mask == IMG_OP_NONE { Vec::new() } else { std::iter::once(mask).chain(sample).collect() }
    }

    pub fn enable_dominator_cse(&mut self) {
        self.dominator_cse = true;
    }

    pub fn add_execution_mode(&mut self, mode: u32, operands: &[u32]) {
        self.exec_modes.push_parts(OP_EXECUTION_MODE, 0, 0, &[self.entry_point_id, mode], operands);
    }

    pub fn add_interface_var(&mut self, var_id: u32) {
        if !self.interface_vars.contains(&var_id) {
            self.interface_vars.push(var_id);
        }
    }

    pub fn decorate(&mut self, target: u32, dec: u32, operands: &[u32]) {
        self.annotations.push_parts(OP_DECORATE, 0, 0, &[target, dec], operands);
    }

    pub fn workgroup_uniform_u32(&mut self, value: u32) -> u32 {
        let ty = self.ty_u32();
        let scope = self.const_u32(SCOPE_WORKGROUP);
        let id = self.alloc_id();
        self.define(OP_COPY_OBJECT, ty, id, &[value]);
        self.annotations.push(OP_DECORATE_ID, 0, 0, &[id, DEC_UNIFORM_ID, scope]);
        id
    }

    pub fn member_decorate(&mut self, struct_ty: u32, member: u32, dec: u32, operands: &[u32]) {
        self.annotations.push_parts(OP_MEMBER_DECORATE, 0, 0, &[struct_ty, member, dec], operands);
    }

    pub fn name(&mut self, target: u32, s: &str) {
        self.debug_names.push_parts(OP_NAME, 0, 0, &[target], &encode_string(s));
    }

    fn declare(&mut self, key: TypeKey) -> u32 {
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        use TypeKey::*;
        match key {
            Int(8, _) => self.add_capability(CAP_INT8),
            Int(16, _) => self.add_capability(CAP_INT16),
            Int(64, _) => self.add_capability(CAP_INT64),
            Float(16) => self.add_capability(CAP_FLOAT16),
            Float(64) => self.add_capability(CAP_FLOAT64),
            RuntimeArray(_) => self.add_capability(CAP_RUNTIME_DESCRIPTOR_ARRAY),
            AccelerationStructure => {
                self.add_capability(CAP_RAY_QUERY_KHR);
                self.add_extension("SPV_KHR_ray_query");
            }
            RayQuery => {
                self.ty_acceleration_structure();
            }
            _ => {}
        }
        let id = self.alloc_id();
        let buf = &mut self.types_consts_globals;
        match key {
            Void => buf.push(OP_TYPE_VOID, 0, id, &[]),
            Bool => buf.push(OP_TYPE_BOOL, 0, id, &[]),
            Int(width, signed) => buf.push(OP_TYPE_INT, 0, id, &[width, u32::from(signed)]),
            Float(width) => buf.push(OP_TYPE_FLOAT, 0, id, &[width]),
            Matrix(ty, count) => buf.push(OP_TYPE_MATRIX, 0, id, &[ty, count]),
            Vector(ty, count) => buf.push(OP_TYPE_VECTOR, 0, id, &[ty, count]),
            Array(ty, len) => buf.push(OP_TYPE_ARRAY, 0, id, &[ty, len]),
            RuntimeArray(ty) => buf.push(OP_TYPE_RUNTIME_ARRAY, 0, id, &[ty]),
            Pointer(class, ty) => buf.push(OP_TYPE_POINTER, 0, id, &[class, ty]),
            Struct(ref members, _) => buf.push(OP_TYPE_STRUCT, 0, id, members),
            Function(ret, ref params) => buf.push_parts(OP_TYPE_FUNCTION, 0, id, &[ret], params),
            Image { sampled_ty, dim, depth, arrayed, ms, sampled, format } => {
                buf.push(OP_TYPE_IMAGE, 0, id, &[sampled_ty, dim, depth, arrayed, ms, sampled, format]);
            }
            Sampler => buf.push(OP_TYPE_SAMPLER, 0, id, &[]),
            SampledImage(ty) => buf.push(OP_TYPE_SAMPLED_IMAGE, 0, id, &[ty]),
            AccelerationStructure => buf.push(OP_TYPE_ACCELERATION_STRUCTURE_KHR, 0, id, &[]),
            RayQuery => buf.push(OP_TYPE_RAY_QUERY_KHR, 0, id, &[]),
        }
        self.types.insert(key, id);
        id
    }

    pub fn ty_void(&mut self) -> u32 {
        self.declare(TypeKey::Void)
    }

    pub fn ty_bool(&mut self) -> u32 {
        self.declare(TypeKey::Bool)
    }

    pub fn ty_acceleration_structure(&mut self) -> u32 {
        self.declare(TypeKey::AccelerationStructure)
    }

    pub fn ty_matrix(&mut self, col_ty: u32, col_count: u32) -> u32 {
        self.declare(TypeKey::Matrix(col_ty, col_count))
    }

    pub fn ty_mat4x3_f32(&mut self) -> u32 {
        let v3 = self.ty_vec3_f32();
        self.ty_matrix(v3, 4)
    }

    pub fn ty_ray_query(&mut self) -> u32 {
        self.declare(TypeKey::RayQuery)
    }

    pub fn ty_int(&mut self, width: u32, signed: bool) -> u32 {
        self.declare(TypeKey::Int(width, signed))
    }

    pub fn ty_u8(&mut self) -> u32 {
        self.ty_int(8, false)
    }
    pub fn ty_u16(&mut self) -> u32 {
        self.ty_int(16, false)
    }
    pub fn ty_u32(&mut self) -> u32 {
        self.ty_int(32, false)
    }
    pub fn ty_i32(&mut self) -> u32 {
        self.ty_int(32, true)
    }
    pub fn ty_u64(&mut self) -> u32 {
        self.ty_int(64, false)
    }

    pub fn ty_float(&mut self, width: u32) -> u32 {
        self.declare(TypeKey::Float(width))
    }

    pub fn ty_f16(&mut self) -> u32 {
        self.ty_float(16)
    }
    pub fn ty_f32(&mut self) -> u32 {
        self.ty_float(32)
    }
    pub fn ty_f64(&mut self) -> u32 {
        self.ty_float(64)
    }

    pub fn ty_vec(&mut self, elem_ty: u32, count: u32) -> u32 {
        self.declare(TypeKey::Vector(elem_ty, count))
    }

    pub fn ty_vec2_f32(&mut self) -> u32 {
        let f = self.ty_f32();
        self.ty_vec(f, 2)
    }
    pub fn ty_vec3_f32(&mut self) -> u32 {
        let f = self.ty_f32();
        self.ty_vec(f, 3)
    }
    pub fn ty_vec4_f32(&mut self) -> u32 {
        let f = self.ty_f32();
        self.ty_vec(f, 4)
    }
    pub fn ty_uvec2(&mut self) -> u32 {
        let u = self.ty_u32();
        self.ty_vec(u, 2)
    }
    pub fn ty_uvec3(&mut self) -> u32 {
        let u = self.ty_u32();
        self.ty_vec(u, 3)
    }
    pub fn ty_uvec4(&mut self) -> u32 {
        let u = self.ty_u32();
        self.ty_vec(u, 4)
    }
    pub fn ty_uvec8(&mut self) -> u32 {
        let u = self.ty_u32();
        self.ty_vec(u, 8)
    }
    pub fn ty_ivec4(&mut self) -> u32 {
        let i = self.ty_i32();
        self.ty_vec(i, 4)
    }

    pub fn ty_array(&mut self, elem_ty: u32, len: u32) -> u32 {
        let len_c = self.const_u32(len);
        self.declare(TypeKey::Array(elem_ty, len_c))
    }

    pub fn ty_struct(&mut self, members: Vec<u32>, kind: StructKind) -> u32 {
        self.declare(TypeKey::Struct(members, kind))
    }

    pub fn ty_ptr(&mut self, storage_class: u32, pointee: u32) -> u32 {
        self.declare(TypeKey::Pointer(storage_class, pointee))
    }

    pub fn ty_func(&mut self, ret: u32, params: Vec<u32>) -> u32 {
        self.declare(TypeKey::Function(ret, params))
    }

    pub fn ty_phys_buf_block(&mut self, elem_ty: u32, tag: u32) -> u32 {
        if tag & 0xfff == 1 {
            self.add_capability(CAP_STORAGE_BUFFER_8BIT_ACCESS);
        } else if tag & 0xfff == 2 {
            self.add_capability(CAP_STORAGE_BUFFER_16BIT_ACCESS);
        }
        let key = TypeKey::Struct(vec![elem_ty], StructKind::PhysBufBlock(tag));
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = self.declare(key);
        self.decorate(id, DEC_BLOCK, &[]);
        self.member_decorate(id, 0, DEC_OFFSET, &[0]);
        if tag & READ_ONLY_BLOCK != 0 {
            self.member_decorate(id, 0, DEC_NON_WRITABLE, &[]);
        }
        id
    }

    pub fn ty_carry_result(&mut self) -> u32 {
        let u = self.ty_u32();
        self.ty_struct(vec![u, u], StructKind::CarryResult)
    }

    pub fn ty_frexp_result(&mut self, float_ty: u32, width: u32) -> u32 {
        let i = self.ty_i32();
        self.ty_struct(vec![float_ty, i], StructKind::FrexpResult(width))
    }

    pub fn push_constants_var(&mut self) -> u32 {
        if let Some(id) = self.push_constants_var {
            return id;
        }
        let var_id = self.push_constants_var_len(64);
        self.push_constants_var = Some(var_id);
        var_id
    }

    pub fn push_constants_var_len(&mut self, words: u32) -> u32 {
        let u32_ty = self.ty_u32();
        let len = self.const_u32(words);
        let arr_ty = self.alloc_id();
        self.types_consts_globals.push(OP_TYPE_ARRAY, 0, arr_ty, &[u32_ty, len]);
        self.decorate(arr_ty, DEC_ARRAY_STRIDE, &[4]);

        let struct_ty = self.ty_struct(vec![arr_ty], StructKind::PushConstants);
        self.decorate(struct_ty, DEC_BLOCK, &[]);
        self.member_decorate(struct_ty, 0, DEC_OFFSET, &[0]);

        let ptr_ty = self.ty_ptr(SC_PUSH_CONSTANT, struct_ty);
        let var_id = self.global_var(ptr_ty, SC_PUSH_CONSTANT);
        self.name(var_id, "pc");
        var_id
    }

    pub fn ty_runtime_array(&mut self, elem_ty: u32) -> u32 {
        self.declare(TypeKey::RuntimeArray(elem_ty))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ty_image(
        &mut self,
        sampled_ty: u32,
        dim: u32,
        depth: u32,
        arrayed: u32,
        ms: u32,
        sampled: u32,
        format: u32,
    ) -> u32 {
        if dim == IMG_DIM_1D {
            if sampled == 2 {
                self.add_capability(CAP_IMAGE_1D);
            } else {
                self.add_capability(CAP_SAMPLED_1D);
            }
        }
        if dim == IMG_DIM_CUBE && arrayed != 0 {
            if sampled == 2 {
                self.add_capability(CAP_IMAGE_CUBE_ARRAY);
            } else {
                self.add_capability(CAP_SAMPLED_CUBE_ARRAY);
            }
        }
        if ms != 0 && arrayed != 0 {
            self.add_capability(CAP_IMAGE_MS_ARRAY);
        }
        if ms != 0 && sampled == 2 {
            self.add_capability(CAP_STORAGE_IMAGE_MULTISAMPLE);
        }
        self.declare(TypeKey::Image { sampled_ty, dim, depth, arrayed, ms, sampled, format })
    }

    pub fn ty_sampler(&mut self) -> u32 {
        self.declare(TypeKey::Sampler)
    }

    pub fn ty_sampled_image(&mut self, img_ty: u32) -> u32 {
        self.declare(TypeKey::SampledImage(img_ty))
    }

    pub fn indexed_globals_var(&mut self) -> u32 {
        if let Some(id) = self.indexed_globals_var {
            return id;
        }
        let u64_ty = self.ty_u64();
        let u32_ty = self.ty_u32();
        let st = self.ty_struct(
            vec![u64_ty, u64_ty, u32_ty, u32_ty, u64_ty, u32_ty, u32_ty],
            StructKind::IndexedGlobals,
        );
        self.decorate(st, DEC_BLOCK, &[]);
        self.member_decorate(st, 0, DEC_OFFSET, &[0]);
        self.member_decorate(st, 1, DEC_OFFSET, &[8]);
        self.member_decorate(st, 2, DEC_OFFSET, &[16]);
        self.member_decorate(st, 3, DEC_OFFSET, &[20]);
        self.member_decorate(st, 4, DEC_OFFSET, &[24]);
        self.member_decorate(st, 5, DEC_OFFSET, &[32]);
        self.member_decorate(st, 6, DEC_OFFSET, &[36]);
        let ptr_ty = self.ty_ptr(SC_UNIFORM, st);
        let var_id = self.global_var(ptr_ty, SC_UNIFORM);
        self.decorate(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var_id, DEC_BINDING, &[BINDING_GLOBALS]);
        self.name(var_id, "indexed_globals");
        self.add_interface_var(var_id);
        self.indexed_globals_var = Some(var_id);
        var_id
    }


    fn root_lane_type(&mut self, lanes: RootLanes) -> u32 {
        match lanes {
            RootLanes::Constant | RootLanes::Four => self.ty_uvec4(),
            RootLanes::Two => self.ty_uvec2(),
            RootLanes::One => self.ty_u32(),
        }
    }

    fn root_var(&mut self, binding: u32, lanes: RootLanes) -> u32 {
        if let Some(&var) = self.root_vars.get(&binding) {
            return var;
        }
        let constants = lanes == RootLanes::Constant;
        let class = lanes.class();
        let block = self.root_blocks[lanes as usize].unwrap_or_else(|| {
            let element = self.root_lane_type(lanes);
            let rows = constants.then(|| self.const_u32(crate::spirv::MOST_CONSTANT_BYTES / 16));
            let array = self.alloc_id();
            match rows {
                Some(rows) => self.types_consts_globals.push(OP_TYPE_ARRAY, 0, array, &[element, rows]),
                None => self.types_consts_globals.push(OP_TYPE_RUNTIME_ARRAY, 0, array, &[element]),
            }
            self.decorate(array, DEC_ARRAY_STRIDE, &[4 * lanes.count()]);
            let block = self.alloc_id();
            self.types_consts_globals.push(OP_TYPE_STRUCT, 0, block, &[array]);
            self.decorate(block, DEC_BLOCK, &[]);
            self.member_decorate(block, 0, DEC_OFFSET, &[0]);
            if !constants {
                self.member_decorate(block, 0, DEC_NON_WRITABLE, &[]);
            }
            block
        });
        self.root_blocks[lanes as usize] = Some(block);
        let ptr = self.ty_ptr(class, block);
        let var = self.alloc_id();
        self.types_consts_globals.push(OP_VARIABLE, ptr, var, &[class]);
        self.decorate(var, DEC_DESCRIPTOR_SET, &[crate::spirv::ROOT_SET]);
        self.decorate(var, DEC_BINDING, &[binding]);
        self.add_interface_var(var);
        self.root_vars.insert(binding, var);
        var
    }

    pub(crate) fn root_row(&mut self, binding: u32, lanes: RootLanes, row: u32) -> u32 {
        let var = self.root_var(binding, lanes);
        let ty = self.root_lane_type(lanes);
        let member = self.ty_ptr(lanes.class(), ty);
        let zero = self.const_u32(0);
        let ptr = self.access_chain(member, var, &[zero, row]);
        self.load(ty, ptr)
    }

    pub(crate) fn root_word(&mut self, binding: u32, lanes: RootLanes, row: u32, lane: u32) -> u32 {
        let var = self.root_var(binding, lanes);
        let ty = self.ty_u32();
        let member = self.ty_ptr(lanes.class(), ty);
        let zero = self.const_u32(0);
        let ptr = self.access_chain(member, var, &[zero, row, lane]);
        self.load(ty, ptr)
    }

    pub(crate) fn words_block(&mut self, class: u32, set: u32, binding: u32, count: Option<u32>) -> u32 {
        let element = self.ty_u32();
        let count = count.map(|n| self.const_u32(n));
        let array = self.alloc_id();
        match count {
            Some(n) => self.types_consts_globals.push(OP_TYPE_ARRAY, 0, array, &[element, n]),
            None => self.types_consts_globals.push(OP_TYPE_RUNTIME_ARRAY, 0, array, &[element]),
        }
        self.decorate(array, DEC_ARRAY_STRIDE, &[4]);
        let block = self.alloc_id();
        self.types_consts_globals.push(OP_TYPE_STRUCT, 0, block, &[array]);
        self.decorate(block, DEC_BLOCK, &[]);
        self.member_decorate(block, 0, DEC_OFFSET, &[0]);
        if class == SC_STORAGE_BUFFER {
            self.member_decorate(block, 0, DEC_NON_WRITABLE, &[]);
        }
        let ptr = self.ty_ptr(class, block);
        let var = self.global_var(ptr, class);
        self.decorate(var, DEC_DESCRIPTOR_SET, &[set]);
        self.decorate(var, DEC_BINDING, &[binding]);
        self.add_interface_var(var);
        var
    }

    pub(crate) fn cell_array(&mut self, binding: u32, written: bool) -> (u32, u32) {
        self.add_capability(if written { CAP_IMAGE_BUFFER } else { CAP_SAMPLED_BUFFER });
        if written {
            self.add_capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            self.add_capability(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        }
        self.add_capability(CAP_RUNTIME_DESCRIPTOR_ARRAY);
        let float = self.ty_f32();
        let image = self.ty_image(float, IMG_DIM_BUFFER, 0, 0, 0, if written { 2 } else { 1 }, 0);
        let array = self.ty_runtime_array(image);
        let ptr = self.ty_ptr(SC_UNIFORM_CONSTANT, array);
        let var = self.global_var(ptr, SC_UNIFORM_CONSTANT);
        self.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var, DEC_BINDING, &[binding]);
        self.add_interface_var(var);
        (var, image)
    }

    pub(crate) fn texel_array(&mut self, binding: u32, scalar: u32) -> (u32, u32) {
        if let Some(pair) = self.texel_arrays[binding as usize] {
            return pair;
        }
        let writable = binding >= 3;
        if writable {
            self.add_capability(CAP_IMAGE_BUFFER);
            self.add_capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            self.add_capability(CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
        } else {
            self.add_capability(CAP_SAMPLED_BUFFER);
            self.add_capability(CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
        }
        self.add_capability(CAP_SHADER_NON_UNIFORM);
        self.add_capability(CAP_RUNTIME_DESCRIPTOR_ARRAY);
        let image = self.ty_image(scalar, IMG_DIM_BUFFER, 0, 0, 0, if writable { 2 } else { 1 }, 0);
        let array = self.ty_runtime_array(image);
        let ptr = self.ty_ptr(SC_UNIFORM_CONSTANT, array);
        let var = self.global_var(ptr, SC_UNIFORM_CONSTANT);
        self.decorate(var, DEC_DESCRIPTOR_SET, &[crate::spirv::texel::SET]);
        self.decorate(var, DEC_BINDING, &[binding]);
        if writable {
            self.decorate(var, DEC_NON_READABLE, &[]);
        }
        self.add_interface_var(var);
        self.texel_arrays[binding as usize] = Some((var, image));
        (var, image)
    }

    pub(crate) fn cell_handle(&mut self, slot: u32, stored: bool) -> u32 {
        let (array, image) = match self.cell_arrays[usize::from(stored)] {
            Some(pair) => pair,
            None => {
                if stored {
                    self.add_capability(CAP_IMAGE_BUFFER);
                    self.add_capability(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
                    self.add_capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
                    self.add_capability(CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
                } else {
                    self.add_capability(CAP_SAMPLED_BUFFER);
                    self.add_capability(CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
                }
                self.add_capability(CAP_RUNTIME_DESCRIPTOR_ARRAY);
                let float = self.ty_f32();
                let image = self.ty_image(float, IMG_DIM_BUFFER, 0, 0, 0, if stored { 2 } else { 1 }, 0);
                let array = self.ty_runtime_array(image);
                let ptr = self.ty_ptr(SC_UNIFORM_CONSTANT, array);
                let var = self.global_var(ptr, SC_UNIFORM_CONSTANT);
                self.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
                self.decorate(var, DEC_BINDING, &[if stored { BINDING_STORED_CELLS } else { BINDING_CELLS }]);
                self.add_interface_var(var);
                self.cell_arrays[usize::from(stored)] = Some((var, image));
                (var, image)
            }
        };
        let ptr_ty = self.ty_ptr(SC_UNIFORM_CONSTANT, image);
        let ptr = self.access_chain(ptr_ty, array, &[slot]);
        self.load(image, ptr)
    }

    pub fn indexed_sampler_array_var(&mut self) -> u32 {
        if let Some(id) = self.indexed_sampler_array {
            return id;
        }
        let samp_ty = self.ty_sampler();
        let arr_ty = self.ty_runtime_array(samp_ty);
        let ptr_ty = self.ty_ptr(SC_UNIFORM_CONSTANT, arr_ty);
        let var_id = self.global_var(ptr_ty, SC_UNIFORM_CONSTANT);
        self.decorate(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var_id, DEC_BINDING, &[BINDING_SAMPLERS]);
        self.add_interface_var(var_id);
        self.indexed_sampler_array = Some(var_id);
        var_id
    }

    pub fn heap_image_type(&mut self, element: u32, dim: u32, storage: bool) -> u32 {
        let (dim, arrayed, ms) = if storage {
            match dim {
                UDIM_1D => (IMG_DIM_1D, 0, 0),
                UDIM_3D => (IMG_DIM_3D, 0, 0),
                UDIM_1D_ARRAY => (IMG_DIM_1D, 1, 0),
                UDIM_2D_ARRAY => (IMG_DIM_2D, 1, 0),
                UDIM_2DMS => (IMG_DIM_2D, 0, 1),
                UDIM_2DMS_ARRAY => (IMG_DIM_2D, 1, 1),
                _ => (IMG_DIM_2D, 0, 0),
            }
        } else {
            match dim {
                SDIM_1D => (IMG_DIM_1D, 0, 0),
                SDIM_3D => (IMG_DIM_3D, 0, 0),
                SDIM_CUBE => (IMG_DIM_CUBE, 0, 0),
                SDIM_1D_ARRAY => (IMG_DIM_1D, 1, 0),
                SDIM_2D_ARRAY => (IMG_DIM_2D, 1, 0),
                SDIM_CUBE_ARRAY => (IMG_DIM_CUBE, 1, 0),
                SDIM_2DMS => (IMG_DIM_2D, 0, 1),
                SDIM_2DMS_ARRAY => (IMG_DIM_2D, 1, 1),
                _ => (IMG_DIM_2D, 0, 0),
            }
        };
        self.ty_image(element, dim, 0, arrayed, ms, if storage { 2 } else { 1 }, IMG_FMT_UNKNOWN)
    }

    pub fn indexed_sampled_image_array_var(&mut self, num_class: u32, sdim: u32) -> (u32, u32) {
        if let Some(&hit) = self.indexed_sampled_arrays.get(&(num_class, sdim)) {
            return hit;
        }
        let sampled_ty = match num_class {
            NUM_U32 => self.ty_u32(),
            NUM_I32 => self.ty_i32(),
            _ => self.ty_f32(),
        };
        let (dim, arrayed, ms) = match sdim {
            SDIM_1D => (IMG_DIM_1D, 0, 0),
            SDIM_2D => (IMG_DIM_2D, 0, 0),
            SDIM_3D => (IMG_DIM_3D, 0, 0),
            SDIM_CUBE => (IMG_DIM_CUBE, 0, 0),
            SDIM_1D_ARRAY => (IMG_DIM_1D, 1, 0),
            SDIM_2D_ARRAY => (IMG_DIM_2D, 1, 0),
            SDIM_CUBE_ARRAY => (IMG_DIM_CUBE, 1, 0),
            SDIM_2DMS => (IMG_DIM_2D, 0, 1),
            SDIM_2DMS_ARRAY => (IMG_DIM_2D, 1, 1),
            _ => (IMG_DIM_2D, 0, 0),
        };
        let img_ty = self.ty_image(sampled_ty, dim, 0, arrayed, ms, 1, IMG_FMT_UNKNOWN);
        let arr_ty = self.ty_runtime_array(img_ty);
        let ptr_ty = self.ty_ptr(SC_UNIFORM_CONSTANT, arr_ty);
        let var_id = self.global_var(ptr_ty, SC_UNIFORM_CONSTANT);
        self.decorate(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var_id, DEC_BINDING, &[sampled_binding(num_class, sdim)]);
        self.add_interface_var(var_id);
        self.indexed_sampled_arrays
            .insert((num_class, sdim), (var_id, img_ty));
        (var_id, img_ty)
    }

    pub fn indexed_storage_image_array_var(&mut self, ufam: u32, udim: u32) -> (u32, u32) {
        if let Some(&hit) = self.indexed_storage_arrays.get(&(ufam, udim)) {
            return hit;
        }
        let (sampled_ty, format) = match ufam {
            UFAM_U32_UNKNOWN => (self.ty_u32(), IMG_FMT_UNKNOWN),
            UFAM_I32_UNKNOWN => (self.ty_i32(), IMG_FMT_UNKNOWN),
            UFAM_R32UI => (self.ty_u32(), IMG_FMT_R32UI),
            UFAM_R32I => (self.ty_i32(), IMG_FMT_R32I),
            _ => (self.ty_f32(), IMG_FMT_UNKNOWN),
        };
        let (dim, arrayed, ms) = match udim {
            UDIM_1D => (IMG_DIM_1D, 0, 0),
            UDIM_2D => (IMG_DIM_2D, 0, 0),
            UDIM_3D => (IMG_DIM_3D, 0, 0),
            UDIM_1D_ARRAY => (IMG_DIM_1D, 1, 0),
            UDIM_2D_ARRAY => (IMG_DIM_2D, 1, 0),
            UDIM_2DMS => (IMG_DIM_2D, 0, 1),
            UDIM_2DMS_ARRAY => (IMG_DIM_2D, 1, 1),
            _ => (IMG_DIM_2D, 0, 0),
        };
        let img_ty = self.ty_image(sampled_ty, dim, 0, arrayed, ms, 2, format);
        let arr_ty = self.ty_runtime_array(img_ty);
        let ptr_ty = self.ty_ptr(SC_UNIFORM_CONSTANT, arr_ty);
        let var_id = self.global_var(ptr_ty, SC_UNIFORM_CONSTANT);
        self.decorate(var_id, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var_id, DEC_BINDING, &[storage_binding(ufam, udim)]);
        self.add_interface_var(var_id);
        self.indexed_storage_arrays
            .insert((ufam, udim), (var_id, img_ty));
        (var_id, img_ty)
    }

    pub fn ty_ivec2(&mut self) -> u32 {
        let i = self.ty_i32();
        self.ty_vec(i, 2)
    }

    pub fn ty_ivec3(&mut self) -> u32 {
        let i = self.ty_i32();
        self.ty_vec(i, 3)
    }

    fn constant(&mut self, key: ConstKey) -> u32 {
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        use ConstKey::*;
        let ty = match key {
            Bool(_) => self.ty_bool(),
            U16(_) => self.ty_u16(),
            U32(_) => self.ty_u32(),
            I32(_) => self.ty_i32(),
            U64(_) => self.ty_u64(),
            F16(_) => self.ty_f16(),
            F32(_) => self.ty_f32(),
            F64(_) => self.ty_f64(),
            Null(ty) => ty,
        };
        let value = match key {
            U32(v) => Invariant::U32(v),
            I32(v) => Invariant::I32(v),
            F32(v) => Invariant::F32(v),
            _ => Invariant::Other,
        };
        let id = match value {
            Invariant::Other => self.alloc_id(),
            _ => self.typed_id(ty),
        };
        let buf = &mut self.types_consts_globals;
        match key {
            Bool(true) => buf.push(OP_CONSTANT_TRUE, ty, id, &[]),
            Bool(false) => buf.push(OP_CONSTANT_FALSE, ty, id, &[]),
            U16(v) | F16(v) => buf.push(OP_CONSTANT, ty, id, &[u32::from(v)]),
            U32(v) | F32(v) => buf.push(OP_CONSTANT, ty, id, &[v]),
            I32(v) => buf.push(OP_CONSTANT, ty, id, &[v as u32]),
            U64(v) | F64(v) => buf.push(OP_CONSTANT, ty, id, &[v as u32, (v >> 32) as u32]),
            Null(_) => buf.push(OP_CONSTANT_NULL, ty, id, &[]),
        }
        if self.address_bits.is_some() {
            let bits = match key {
                U16(v) => u32::from(v),
                U32(v) => v,
                I32(v) => v as u32,
                U64(v) => v as u32,
                Null(_) => 0,
                F16(v) => u32::from(v),
                F32(v) => v,
                F64(v) => v as u32,
                Bool(v) => u32::from(v),
            };
            self.record_low_bits(id, OP_CONSTANT, &[bits]);
        }
        self.consts.insert(key, id);
        self.invariant.insert(id, value);
        id
    }

    pub fn const_u32_val(&self, id: u32) -> Option<u32> {
        match *self.invariant.get(&id)? {
            Invariant::U32(v) => Some(v),
            _ => None,
        }
    }

    pub fn const_f32_val(&self, id: u32) -> Option<u32> {
        match *self.invariant.get(&id)? {
            Invariant::F32(bits) => Some(bits),
            _ => None,
        }
    }

    pub fn spec_const_u32(&mut self, spec_id: u32, default_val: u32) -> u32 {
        let ty = self.ty_u32();
        let id = self.alloc_id();
        self.types_consts_globals.push(OP_SPEC_CONSTANT, ty, id, &[default_val]);
        self.invariant.insert(id, Invariant::Other);
        self.decorate(id, DEC_SPEC_ID, &[spec_id]);
        id
    }

    pub fn const_composite(&mut self, ty: u32, elems: &[u32]) -> u32 {
        let id = self.alloc_id();
        self.types_consts_globals.push(OP_CONSTANT_COMPOSITE, ty, id, elems);
        self.invariant.insert(id, Invariant::Other);
        id
    }

    pub fn const_bool(&mut self, v: bool) -> u32 {
        self.constant(ConstKey::Bool(v))
    }

    pub fn const_u16(&mut self, v: u16) -> u32 {
        self.constant(ConstKey::U16(v))
    }

    pub fn const_u32(&mut self, v: u32) -> u32 {
        self.constant(ConstKey::U32(v))
    }

    pub fn const_i32(&mut self, v: i32) -> u32 {
        self.constant(ConstKey::I32(v))
    }

    pub fn const_u64(&mut self, v: u64) -> u32 {
        self.constant(ConstKey::U64(v))
    }

    pub fn const_f16_bits(&mut self, v: u16) -> u32 {
        self.constant(ConstKey::F16(v))
    }

    pub fn const_f32_bits(&mut self, v: u32) -> u32 {
        self.constant(ConstKey::F32(v))
    }

    pub fn const_f64_bits(&mut self, v: u64) -> u32 {
        self.constant(ConstKey::F64(v))
    }

    pub fn const_null(&mut self, v: u32) -> u32 {
        self.constant(ConstKey::Null(v))
    }

    pub fn const_f32(&mut self, v: f32) -> u32 {
        self.const_f32_bits(v.to_bits())
    }

    pub fn undef(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.undefs.get(&ty) {
            return id;
        }
        let id = self.alloc_id();
        self.types_consts_globals.push(OP_UNDEF, ty, id, &[]);
        self.undefs.insert(ty, id);
        id
    }

    pub fn global_var(&mut self, ptr_ty: u32, storage_class: u32) -> u32 {
        let id = self.alloc_id();
        self.types_consts_globals.push(OP_VARIABLE, ptr_ty, id, &[storage_class]);
        // read-only for a whole invocation: the only `Uniform` variable is the globals block
        if matches!(storage_class, SC_INPUT | SC_UNIFORM | SC_PUSH_CONSTANT) {
            self.invariant.insert(id, Invariant::Other);
        }
        id
    }

    pub(crate) fn enable_register_ssa(&mut self) {
        self.enable_dominator_cse();
        self.registers = Some(Box::default());
    }

    pub(crate) fn register(&mut self, ty: u32, init: Option<u32>) -> u32 {
        if self.registers.is_none() {
            return match init {
                Some(value) => self.local_var_init(ty, value),
                None => self.local_var(ty),
            };
        }
        let value = init.unwrap_or_else(|| self.undef(ty));
        let file = self.registers.as_mut().unwrap();
        let slot = file.initial.len() as u32;
        file.initial.push((ty, value));
        slot
    }

    pub(crate) fn write_register(&mut self, slot: u32, value: u32) {
        if let Some(file) = &mut self.registers {
            file.outputs.entry(self.cur_label).or_default().insert(slot, value);
        } else {
            self.assign(slot, value);
        }
    }

    pub(crate) fn read_register(&mut self, ty: u32, slot: u32) -> u32 {
        let Some(file) = &mut self.registers else {
            return self.reload(ty, slot);
        };
        if let Some(value) = file.outputs.get(&self.cur_label).and_then(|out| out.get(&slot)) {
            return *value;
        }
        let init = file.initial[slot as usize].1;
        let id = self.typed_id(ty);
        self.body.push(OP_COPY_OBJECT, ty, id, &[init]);
        self.registers.as_mut().unwrap().inputs.insert(id, slot);
        id
    }

    pub fn local_var(&mut self, elem_ty: u32) -> u32 {
        let ptr_ty = self.ty_ptr(SC_FUNCTION, elem_ty);
        let id = self.alloc_id();
        self.local_vars.push(OP_VARIABLE, ptr_ty, id, &[SC_FUNCTION]);
        id
    }

    pub fn local_var_init(&mut self, elem_ty: u32, init: u32) -> u32 {
        let ptr_ty = self.ty_ptr(SC_FUNCTION, elem_ty);
        let id = self.alloc_id();
        self.local_vars.push(OP_VARIABLE, ptr_ty, id, &[SC_FUNCTION, init]);
        id
    }

    /// The arena's base and size from the globals block. Hoisted, so loaded once per function.
    pub fn arena_and_size(&mut self) -> (u32, u32) {
        let u64_ty = self.ty_u64();
        let globals = self.indexed_globals_var();
        let member = self.ty_ptr(SC_UNIFORM, u64_ty);
        let [arena, size] = [0, 1].map(|k| {
            let at = self.const_u32(k);
            let ptr = self.access_chain(member, globals, &[at]);
            self.load(u64_ty, ptr)
        });
        (arena, size)
    }

    /// Hoisting on or off: off while building code for a function whose prelude is not this one.
    pub fn set_hoisting(&mut self, on: bool) {
        self.hoisting = on;
    }

    pub fn temp_var(&mut self, elem_ty: u32, init: u32) -> u32 {
        let id = self.local_var_init(elem_ty, init);
        self.store(id, init);
        id
    }

    pub fn emit(&mut self, op: u32, operands: &[u32]) {
        debug_assert!(!has_result(op), "{op} names its result: define or emit_res");
        self.body.push(op, 0, 0, operands);
    }

    pub fn define(&mut self, op: u32, ty: u32, id: u32, operands: &[u32]) {
        self.body.push(op, ty, id, operands);
    }

    pub fn emit_res(&mut self, op: u32, ty: u32, operands: &[u32]) -> u32 {
        if self.hoistable(op, operands) {
            let key = (op, ty, operands.to_vec());
            if let Some(&id) = self.hoisted.get(&key) {
                return id;
            }
            let id = self.typed_id(ty);
            if self.address_bits.is_some() {
                self.record_low_bits(id, op, operands);
            }
            self.prelude.push(op, ty, id, operands);
            self.hoisted.insert(key, id);
            self.hoisted_ids.insert(id);
            return id;
        }
        let key = Self::reusable_in_block(op).then(|| (op, ty, operands.to_vec()));
        if let Some(id) = key.as_ref().and_then(|key| self.in_block.get(key)) {
            return *id;
        }
        let id = self.typed_id(ty);
        if self.address_bits.is_some() {
            self.record_low_bits(id, op, operands);
        }
        self.body.push(op, ty, id, operands);
        if matches!(op, OP_F_ADD | OP_F_SUB | OP_F_MUL | OP_F_DIV | OP_F_CONVERT) {
            self.decorate(id, DEC_NO_CONTRACTION, &[]);
        }
        if let Some(key) = key {
            self.in_block.insert(key, id);
        }
        id
    }

    pub fn label(&mut self, label_id: u32) {
        self.in_block.clear();
        self.body.committed = self.body.len() as u32;
        self.body.push(OP_LABEL, 0, label_id, &[]);
        self.cur_label = label_id;
    }

    pub fn enter_entry_block(&mut self, label_id: u32) {
        self.cur_label = label_id;
    }

    pub fn current_label(&self) -> u32 {
        self.cur_label
    }

    pub fn phi(&mut self, ty: u32, incoming: &[(u32, u32)]) -> u32 {
        let ops: Vec<u32> = incoming.iter().flat_map(|&(v, l)| [v, l]).collect();
        self.emit_res(OP_PHI, ty, &ops)
    }

    pub fn branch(&mut self, target: u32) {
        self.emit(OP_BRANCH, &[target]);
    }

    pub fn branch_cond(&mut self, cond: u32, true_lbl: u32, false_lbl: u32) {
        self.emit(OP_BRANCH_CONDITIONAL, &[cond, true_lbl, false_lbl]);
    }

    pub fn selection_merge(&mut self, merge_lbl: u32) {
        self.emit(OP_SELECTION_MERGE, &[merge_lbl, SELECTION_CONTROL_NONE]);
    }

    /// A selection on whether this lane is active, which the console runs under its exec mask: kept a branch,
    /// so the host writes its values under its own exec mask too and the inactive lanes keep theirs in the same
    /// registers, where a flattened one selects every value that outlives it.
    pub fn selection_merge_lanes(&mut self, merge_lbl: u32) {
        self.emit(OP_SELECTION_MERGE, &[merge_lbl, SELECTION_CONTROL_DONT_FLATTEN]);
    }

    pub fn loop_merge(&mut self, merge_lbl: u32, continue_lbl: u32) {
        self.emit(OP_LOOP_MERGE, &[merge_lbl, continue_lbl, LOOP_CONTROL_NONE]);
    }

    pub fn switch(&mut self, selector: u32, default_lbl: u32, cases: &[(u32, u32)]) {
        let mut ops = Vec::with_capacity(2 + cases.len() * 2);
        ops.push(selector);
        ops.push(default_lbl);
        for &(lit, lbl) in cases {
            ops.push(lit);
            ops.push(lbl);
        }
        self.emit(OP_SWITCH, &ops);
    }

    pub fn ret(&mut self) {
        self.emit(OP_RETURN, &[]);
    }

    pub fn ret_val(&mut self, val: u32) {
        self.emit(OP_RETURN_VALUE, &[val]);
    }

    pub fn func_call(&mut self, ret_ty: u32, fn_id: u32, args: &[u32]) -> u32 {
        let mut ops = Vec::with_capacity(1 + args.len());
        ops.push(fn_id);
        ops.extend_from_slice(args);
        self.body.committed = self.body.len() as u32;
        self.emit_res(OP_FUNCTION_CALL, ret_ty, &ops)
    }

    pub fn unreachable(&mut self) {
        self.emit(OP_UNREACHABLE, &[]);
    }

    pub(crate) fn result_var(&mut self, ty: u32, init: u32) -> u32 {
        let var = self.local_var_init(ty, init);
        self.assign(var, init);
        var
    }

    pub(crate) fn assign(&mut self, var: u32, value: u32) {
        self.store(var, value);
        let body = &mut self.body;
        let id = var as usize;
        if id >= body.pending.len() {
            body.pending.resize(id + 1, 0);
        }
        let end = body.code.len() as u32;
        let prior = std::mem::replace(&mut body.pending[id], end);
        if prior > body.committed {
            body.overwritten.push(prior);
        }
    }

    pub(crate) fn reload(&mut self, ty: u32, var: u32) -> u32 {
        if let Some(prev) = self.body.pending.get_mut(var as usize) {
            *prev = 0;
        }
        self.load(ty, var)
    }

    pub fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        self.emit_res(OP_LOAD, ty, &[ptr])
    }

    pub fn load_workgroup(&mut self, ty: u32, ptr: u32) -> u32 {
        if self.vulkan_memory_model {
            self.emit_res(OP_LOAD, ty, &[ptr, MEM_ACCESS_NON_PRIVATE_POINTER])
        } else {
            self.emit_res(OP_LOAD, ty, &[ptr])
        }
    }

    pub fn load_aligned(&mut self, ty: u32, ptr: u32, align: u32) -> u32 {
        if self.vulkan_memory_model {
            self.emit_res(
                OP_LOAD,
                ty,
                &[
                    ptr,
                    MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
                    align,
                ],
            )
        } else {
            self.emit_res(OP_LOAD, ty, &[ptr, MEM_ACCESS_ALIGNED, align])
        }
    }

    pub fn store(&mut self, ptr: u32, val: u32) {
        self.emit(OP_STORE, &[ptr, val]);
    }

    pub fn store_workgroup(&mut self, ptr: u32, val: u32) {
        if self.vulkan_memory_model {
            self.emit(OP_STORE, &[ptr, val, MEM_ACCESS_NON_PRIVATE_POINTER]);
        } else {
            self.emit(OP_STORE, &[ptr, val]);
        }
    }

    pub fn store_aligned(&mut self, ptr: u32, val: u32, align: u32) {
        if self.vulkan_memory_model {
            self.emit(
                OP_STORE,
                &[
                    ptr,
                    val,
                    MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
                    align,
                ],
            );
        } else {
            self.emit(OP_STORE, &[ptr, val, MEM_ACCESS_ALIGNED, align]);
        }
    }

    /// A load other waves' stores reach at once: the driver gives a volatile access the whole
    /// device's cache scope, where a plain one sees only its own compute unit's.
    pub fn load_coherent(&mut self, ty: u32, ptr: u32, align: u32) -> u32 {
        if self.vulkan_memory_model {
            let dev = self.const_u32(SCOPE_DEVICE);
            self.emit_res(
                OP_LOAD,
                ty,
                &[
                    ptr,
                    MEM_ACCESS_ALIGNED
                        | MEM_ACCESS_MAKE_POINTER_VISIBLE
                        | MEM_ACCESS_NON_PRIVATE_POINTER,
                    align,
                    dev,
                ],
            )
        } else {
            self.emit_res(
                OP_LOAD,
                ty,
                &[ptr, MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED, align],
            )
        }
    }

    pub fn store_coherent(&mut self, ptr: u32, val: u32, align: u32) {
        if self.vulkan_memory_model {
            let dev = self.const_u32(SCOPE_DEVICE);
            self.emit(
                OP_STORE,
                &[
                    ptr,
                    val,
                    MEM_ACCESS_ALIGNED
                        | MEM_ACCESS_MAKE_POINTER_AVAILABLE
                        | MEM_ACCESS_NON_PRIVATE_POINTER,
                    align,
                    dev,
                ],
            );
        } else {
            self.emit(
                OP_STORE,
                &[ptr, val, MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED, align],
            );
        }
    }

    pub fn access_chain(&mut self, res_ptr_ty: u32, base: u32, indices: &[u32]) -> u32 {
        let mut ops = Vec::with_capacity(1 + indices.len());
        ops.push(base);
        ops.extend_from_slice(indices);
        self.emit_res(OP_ACCESS_CHAIN, res_ptr_ty, &ops)
    }

    pub fn bitcast(&mut self, dst_ty: u32, val: u32) -> u32 {
        let source_ty = self.value_types.get(val as usize).copied().unwrap_or(0);
        if source_ty == dst_ty {
            return val;
        }
        if let Some(&(source, source_ty)) = self.bitcast_src.get(&val)
            && source_ty == dst_ty
        {
            return source;
        }
        let bits = match self.invariant.get(&val) {
            Some(&(Invariant::U32(v) | Invariant::F32(v))) => Some(v),
            Some(&Invariant::I32(v)) => Some(v as u32),
            _ => None,
        };
        if let Some(bits) = bits {
            if self.types.get(&TypeKey::Int(32, false)) == Some(&dst_ty) {
                return self.const_u32(bits);
            }
            if self.types.get(&TypeKey::Float(32)) == Some(&dst_ty) {
                return self.const_f32_bits(bits);
            }
            if self.types.get(&TypeKey::Int(32, true)) == Some(&dst_ty) {
                return self.const_i32(bits as i32);
            }
        }
        let id = self.emit_res(OP_BITCAST, dst_ty, &[val]);
        if source_ty != 0 {
            self.bitcast_src.insert(id, (val, source_ty));
        }
        id
    }

    pub fn select(&mut self, ty: u32, cond: u32, a: u32, b: u32) -> u32 {
        self.emit_res(OP_SELECT, ty, &[cond, a, b])
    }

    pub fn composite_construct(&mut self, ty: u32, elems: &[u32]) -> u32 {
        self.emit_res(OP_COMPOSITE_CONSTRUCT, ty, elems)
    }

    pub fn composite_extract(&mut self, ty: u32, comp: u32, index: u32) -> u32 {
        self.emit_res(OP_COMPOSITE_EXTRACT, ty, &[comp, index])
    }

    pub fn composite_extract_chain(&mut self, ty: u32, comp: u32, indices: &[u32]) -> u32 {
        let mut ops = Vec::with_capacity(1 + indices.len());
        ops.push(comp);
        ops.extend_from_slice(indices);
        self.emit_res(OP_COMPOSITE_EXTRACT, ty, &ops)
    }

    /// Whether an instruction gives the same value wherever the function computes it: integer,
    /// logical and copying instructions with no side effect and no undefined behaviour, and loads
    /// through invariant pointers, all of invariant or already hoisted operands. No float arithmetic:
    /// a value is reused only where computing it again could not give other bits.
    fn hoistable(&self, op: u32, operands: &[u32]) -> bool {
        if !self.hoisting || !self.pure_shape(op, operands) {
            return false;
        }
        let ids = match op {
            OP_COMPOSITE_EXTRACT => &operands[..1],
            _ => operands,
        };
        ids.iter().all(|id| self.invariant.contains_key(id) || self.hoisted_ids.contains(id))
    }

    /// The instructions that may be computed once for several uses: integer, logical and copying
    /// instructions with no side effect and no undefined behaviour, and plain loads.
    fn pure_shape(&self, op: u32, operands: &[u32]) -> bool {
        match op {
            OP_LOAD => operands.len() == 1,
            _ => pure(op) & ANYWHERE != 0,
        }
    }

    /// Whether an instruction of the current block can stand for a later identical one: no side
    /// effect and a result fixed by its operands. Of float instructions only those Vulkan defines
    /// exactly: correctly rounded add, subtract, multiply and conversions to float, which the
    /// emitter always decorates `NoContraction` alike, and negation and comparisons. Not reused:
    /// loads, and float-to-integer conversions, whose result out of range is undefined, so two of
    /// them may differ.
    fn reusable_in_block(op: u32) -> bool {
        pure(op) & IN_BLOCK != 0
    }

    pub fn glsl(&mut self, ty: u32, op: u32, args: &[u32]) -> u32 {
        let id = self.emit_res(OP_GLSL + op, ty, args);
        if op == GLSL_FMA {
            self.decorate(id, DEC_NO_CONTRACTION, &[]);
        }
        id
    }

    pub fn append_body(&mut self, body: &Body) {
        self.in_block.clear();
        self.body.committed = self.body.len() as u32;
        body.flush_into(&mut self.body.code);
    }

    pub fn take_body(&mut self) -> Body {
        self.in_block.clear();
        std::mem::take(&mut self.body)
    }

    pub fn put_body(&mut self, body: Body) {
        self.in_block.clear();
        self.body = body;
    }

    /// `name` is the function's own key in the op tally: its body is charged to it, not to the op that first called it.
    pub fn begin_helper_function(
        &mut self,
        name: &'static str,
        ret_ty: u32,
        param_tys: &[u32],
        control: u32,
    ) -> (HelperFuncState, Vec<u32>) {
        let fn_ty = self.ty_func(ret_ty, param_tys.to_vec());
        let fn_id = self.alloc_id();
        let mut params = Vec::with_capacity(param_tys.len());
        let mut param_ids = Vec::with_capacity(param_tys.len());
        for &pty in param_tys {
            let pid = self.alloc_id();
            params.push((pty, pid));
            param_ids.push(pid);
        }
        let entry_label = self.alloc_id();
        let state = HelperFuncState {
            fn_id,
            ret_ty,
            fn_ty,
            control,
            params,
            entry_label,
            saved_local_vars: std::mem::take(&mut self.local_vars),
            saved_prelude: std::mem::take(&mut self.prelude),
            saved_hoisted: std::mem::take(&mut self.hoisted),
            saved_hoisted_ids: std::mem::take(&mut self.hoisted_ids),
            saved_in_block: std::mem::take(&mut self.in_block),
            saved_body: std::mem::take(&mut self.body),
            saved_cur_label: self.cur_label,
            _tally: op_tally::function(name),
        };
        self.cur_label = entry_label;
        (state, param_ids)
    }

    pub fn end_helper_function(&mut self, state: HelperFuncState) -> u32 {
        let out = &mut self.helper_funcs;
        out.push(OP_FUNCTION, state.ret_ty, state.fn_id, &[state.control, state.fn_ty]);
        for &(ty, id) in &state.params {
            out.push(OP_FUNCTION_PARAMETER, ty, id, &[]);
        }
        out.push(OP_LABEL, 0, state.entry_label, &[]);
        for part in [&self.local_vars, &self.prelude, &self.body] {
            part.flush_into(out);
        }
        out.push(OP_FUNCTION_END, 0, 0, &[]);

        self.local_vars = state.saved_local_vars;
        self.prelude = state.saved_prelude;
        self.hoisted = state.saved_hoisted;
        self.hoisted_ids = state.saved_hoisted_ids;
        self.in_block = state.saved_in_block;
        self.body = state.saved_body;
        self.cur_label = state.saved_cur_label;
        state.fn_id
    }

    fn module(mut self, entry_label: u32, wrapper: Option<(Body, Body)>) -> (Module, Passes) {
        let void_ty = self.ty_void();
        let fn_ty = self.ty_func(void_ty, vec![]);
        let masks = self.project_masks.then(|| super::masks::Types::new(&mut self));
        let mut functions = std::mem::take(&mut self.helper_funcs);
        let body_fn = match &wrapper {
            Some(_) => self.alloc_id(),
            None => self.entry_point_id,
        };
        if let Some((before, after)) = &wrapper {
            let label = self.alloc_id();
            let called = self.alloc_id();
            functions.push(OP_FUNCTION, void_ty, self.entry_point_id, &[FUNC_CONTROL_NONE, fn_ty]);
            functions.push(OP_LABEL, 0, label, &[]);
            before.flush_into(&mut functions);
            functions.push(OP_FUNCTION_CALL, void_ty, called, &[body_fn]);
            after.flush_into(&mut functions);
            functions.push(OP_FUNCTION_END, 0, 0, &[]);
        }
        functions.push(OP_FUNCTION, void_ty, body_fn, &[FUNC_CONTROL_NONE, fn_ty]);
        functions.push(OP_LABEL, 0, entry_label, &[]);
        for part in [&self.local_vars, &self.prelude, &self.body] {
            part.flush_into(&mut functions);
        }
        functions.push(OP_FUNCTION_END, 0, 0, &[]);
        let passes = Passes {
            promote: self
                .dominator_cse
                .then_some(Promote { keep_across_loops: self.preserve_loop_vars, undefined: false }),
            registers: self.registers.map(|file| (entry_label, file)),
            masks,
            reuse_inputs: self.reuse_inputs,
            constant_phis: self.constant_phis,
        };
        let module = Module {
            bound: self.value_types.len() as u32,
            glsl: self.glsl,
            capabilities: self.capabilities,
            extensions: self.extensions,
            vulkan_memory_model: self.vulkan_memory_model,
            model: self.exec_model,
            entry: self.entry_point_id,
            entry_name: self.entry_point_name,
            interface: self.interface_vars,
            modes: self.exec_modes,
            names: self.debug_names,
            annotations: self.annotations,
            decls: self.types_consts_globals,
            functions,
            paired_waves: self.paired_waves,
        };
        (module, passes)
    }

    pub(crate) fn plain(self, entry_label: u32) -> Module {
        self.module(entry_label, None).0
    }

    pub(crate) fn unoptimized(self, entry_label: u32) -> Vec<u32> {
        super::spirv::write(self.module(entry_label, None).0)
    }

    pub fn finish(self, entry_label: u32) -> Vec<u32> {
        super::spirv::write(self.build(entry_label, None))
    }

    pub fn build(mut self, entry_label: u32, wrapper: Option<(Body, Body)>) -> Module {
        let facts = self.own_ir.then(|| std::mem::take(&mut self.facts));
        let (mut module, passes) = self.module(entry_label, wrapper);
        if let Some(facts) = facts {
            match super::graph::module(&module, &facts) {
                Ok(module) => return module,
                Err(why) => super::graph::refused(why),
            }
        }
        module.optimize(passes);
        module
    }
}

pub fn encode_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let word_len = (bytes.len() + 1).div_ceil(4);
    let mut words = vec![0u32; word_len];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << (8 * (i % 4));
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A load is hoisted only from a variable no instruction, invocation or stage can write while
    /// the invocation runs. Of one the shader writes, the hoisted load would read the value from
    /// before the store (an output's or payload's initial value, not 7).
    #[test]
    fn a_load_of_memory_the_shader_can_write_is_not_hoisted() {
        let classes = [
            (SC_INPUT, true),
            (SC_UNIFORM, true),
            (SC_PUSH_CONSTANT, true),
            (SC_OUTPUT, false),
            (SC_TASK_PAYLOAD_WORKGROUP_EXT, false),
            (SC_WORKGROUP, false),
            (SC_STORAGE_BUFFER, false),
            (SC_PRIVATE, false),
        ];
        for (class, read_only) in classes {
            let mut b = Builder::new(EXEC_MODEL_VERTEX, "main");
            let u32_ty = b.ty_u32();
            let ptr_ty = b.ty_ptr(class, u32_ty);
            let var = b.global_var(ptr_ty, class);
            let before = b.load(u32_ty, var);
            if !read_only {
                let seven = b.const_u32(7);
                b.store(var, seven);
            }
            let after = b.load(u32_ty, var);
            assert_eq!(before == after, read_only, "storage class {class}");
        }
    }
}
