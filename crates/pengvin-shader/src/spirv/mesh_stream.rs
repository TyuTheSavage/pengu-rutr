use crate::gfx10::{self, Encoding, Fields};

use super::builder::Builder;
use super::ops::*;
use super::{MeshTopology, ShaderOptions, ShaderStage, SpirvError};

pub const STREAM_ADDRESS: u32 = 32;
pub const STREAM_FIRST_GROUP: u32 = STREAM_ADDRESS + 2;
/// The address, two words, of the word holding where in the stream the dispatch's first group goes.
pub const STREAM_BASE: u32 = STREAM_ADDRESS + 3;
pub const STREAM_STEP: u32 = STREAM_BASE + 2;
pub const STREAM_RECORD: u32 = 36;
pub const STREAM_INDEXED: u32 = 1 << 15;

#[derive(Clone, Copy, Debug)]
pub struct MeshStream {
    pub topology: MeshTopology,
    pub primitives: u32,
    vertices: u32,
    clip: u32,
    cull: u32,
    params: u32,
    writes_memory: bool,
    reads_images: bool,
    indexed: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Place {
    group: u32,
    vertices: u32,
    first: u32,
}

impl MeshStream {
    pub fn new(code: &[u8], opts: &ShaderOptions) -> Result<Self, SpirvError> {
        if opts.stage != ShaderStage::Mesh || opts.payload_bytes != 0 || opts.ngg_es_verts == 0 {
            return Err(SpirvError::Lowering(
                "mesh streams require a standalone NGG mesh program".into(),
            ));
        }
        let (clip, cull) = if opts.vs_pos_format == 0 {
            (0, 0)
        } else {
            crate::native::clip_distances(opts.vs_pos_format, opts.vs_clip_cntl)
                .map_err(|e| SpirvError::Lowering(e.to_string()))?
        };
        let mut params = 0u32;
        let mut writes = false;
        let mut images = false;
        for inst in gfx10::decode(code)? {
            writes |= writes_memory(&inst);
            images |= inst.encoding == Encoding::Mimg;
            if inst.encoding == Encoding::Exp
                && let Fields::Exp { target: t @ 32..=63, .. } = inst.fields(opts.wave64)
            {
                params |= 1 << (t - 32);
            }
        }
        // The vertex reader can map one export to several locations, including halves
        // and per-primitive inputs. Use its map and keep the full layout for unknown reads.
        if opts.target.compact_mesh_streams() && opts.pixel_reads.0.is_some() {
            let mut remaining = params;
            while remaining != 0 {
                let param = remaining.trailing_zeros() as u8;
                remaining &= remaining - 1;
                if !super::lower::param_places(opts, param).iter().any(|p| p.read) {
                    params &= !(1 << param);
                }
            }
        }
        let indexed = opts.target.nvk_ir
            && opts.mesh_topology == MeshTopology::Triangles
            && (0..32u8).filter(|&k| params >> k & 1 != 0).all(|k| {
                super::lower::param_places(opts, k).iter().all(|place| !(place.per_primitive && place.read))
            });
        Ok(Self {
            topology: opts.mesh_topology,
            primitives: opts.mesh_max_primitives.clamp(1, 256),
            vertices: opts.mesh_max_vertices.clamp(1, 256),
            clip,
            cull,
            params,
            writes_memory: writes,
            reads_images: images,
            indexed,
        })
    }

    pub fn whole(self, code: &[u8], opts: &ShaderOptions) -> Result<Self, SpirvError> {
        let mut opts = opts.clone();
        opts.pixel_reads.0 = None;
        Ok(Self { params: Self::new(code, &opts)?.params, ..self })
    }

    pub fn indexed(self) -> bool {
        self.indexed
    }

    fn corners(self) -> u32 {
        match self.topology {
            MeshTopology::Points => 1,
            MeshTopology::Lines => 2,
            MeshTopology::Triangles => 3,
        }
    }

    pub fn draw_vertices(self) -> u32 {
        self.primitives * self.corners()
    }

    pub fn record_vertices(self) -> u32 {
        self.draw_vertices() | if self.indexed { STREAM_INDEXED } else { 0 }
    }

    pub(crate) fn lanes(self) -> u32 {
        self.vertices.max(self.primitives)
    }

    fn vectors(self) -> u32 {
        1 + (self.clip + self.cull).div_ceil(4)
    }

    fn array(self, words: u32) -> u32 {
        self.primitives.next_multiple_of(4) * 4 + words * self.lanes() * 4
    }

    fn words(self, before: u32) -> u32 {
        4 * (self.vectors() + (self.params & before).count_ones())
    }

    pub(crate) fn channels(self, param: u8) -> u8 {
        if self.params >> param & 1 != 0 { 15 } else { 0 }
    }

    fn vertex_bytes(self) -> u32 {
        4 * self.words(u32::MAX)
    }

    pub fn group_bytes(self) -> u32 {
        if self.indexed {
            4 * self.draw_vertices() + (self.lanes() + 1) * self.vertex_bytes()
        } else {
            self.array(self.words(u32::MAX))
        }
    }

    pub(crate) fn advance(b: &mut Builder, base: u32, element: u32, step: u32) -> u32 {
        let word = b.ty_u32();
        let long = b.ty_u64();
        let stride = b.const_u32(step);
        let bytes = b.emit_res(OP_I_MUL, word, &[element, stride]);
        let offset = b.emit_res(OP_U_CONVERT, long, &[bytes]);
        b.emit_res(OP_I_ADD, long, &[base, offset])
    }

    pub(crate) fn slot(self, target: u8) -> Option<u32> {
        match target {
            12..=14 if u32::from(target - 12) < self.vectors() => Some(4 * u32::from(target - 12)),
            32..=63 => {
                let bit = 1 << (target - 32);
                (self.params & bit != 0)
                    .then(|| self.words(bit - 1))
            }
            _ => None,
        }
    }

    /// Whether the program writes memory besides its stream: its dispatches keep their place among the draws.
    pub fn writes_memory(self) -> bool {
        self.writes_memory
    }

    pub fn reads_images(self) -> bool {
        self.reads_images
    }

    fn start(b: &mut Builder, pc: u32) -> u32 {
        let lo = push(b, pc);
        let hi = push(b, pc + 1);
        let pair = b.ty_uvec2();
        let address = b.composite_construct(pair, &[lo, hi]);
        let long = b.ty_u64();
        b.bitcast(long, address)
    }

    pub(crate) fn open(self, b: &mut Builder, group: u32) -> Place {
        let word = b.ty_u32();
        let base = record(b, STREAM_RECORD - 4);
        let stream = Self::start(b, STREAM_ADDRESS);
        if !self.indexed {
            let start = Self::advance(b, stream, base, self.group_bytes());
            let group = Self::advance(b, start, group, self.group_bytes());
            return Place { group, vertices: group, first: 0 };
        }
        let groups = record(b, 0);
        let bytes = b.const_u32(self.group_bytes());
        let start = b.emit_res(OP_I_MUL, word, &[base, bytes]);
        let listed = b.const_u32(4 * self.draw_vertices());
        let lists = b.emit_res(OP_I_MUL, word, &[groups, listed]);
        let end = b.emit_res(OP_I_ADD, word, &[start, lists]);
        let round = b.const_u32(self.vertex_bytes() - 1);
        let end = b.emit_res(OP_I_ADD, word, &[end, round]);
        let size = b.const_u32(self.vertex_bytes());
        let ahead = b.emit_res(OP_U_DIV, word, &[end, size]);
        let lanes = b.const_u32(self.lanes());
        let own = b.emit_res(OP_I_MUL, word, &[group, lanes]);
        let first = b.emit_res(OP_I_ADD, word, &[ahead, own]);
        let list = b.emit_res(OP_I_MUL, word, &[group, listed]);
        let list = b.emit_res(OP_I_ADD, word, &[start, list]);
        let group = Self::advance(b, stream, list, 1);
        let vertices = Self::advance(b, stream, first, self.vertex_bytes());
        Place { group, vertices, first }
    }

    fn at(b: &mut Builder, base: u32, element: u32, stride: u32, start: u32, ty: u32, align: u32) -> u32 {
        let word = b.ty_u32();
        let long = b.ty_u64();
        let stride = b.const_u32(stride);
        let offset = b.emit_res(OP_I_MUL, word, &[element, stride]);
        let start = b.const_u32(start);
        let offset = b.emit_res(OP_I_ADD, word, &[offset, start]);
        let offset = b.emit_res(OP_U_CONVERT, long, &[offset]);
        let address = b.emit_res(OP_I_ADD, long, &[base, offset]);
        let block = b.ty_phys_buf_block(ty, align);
        let ptr = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, block);
        let block = b.emit_res(OP_CONVERT_U_TO_PTR, ptr, &[address]);
        let ptr = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty);
        let zero = b.const_u32(0);
        b.access_chain(ptr, block, &[zero])
    }

    pub(crate) fn pointer(self, b: &mut Builder, place: Place, lane: u32, target: u8) -> Option<u32> {
        let slot = self.slot(target)?;
        let four = b.ty_vec4_f32();
        Some(if self.indexed {
            Self::at(b, place.vertices, lane, self.vertex_bytes(), 4 * slot, four, 16)
        } else {
            Self::at(b, place.group, lane, 16, self.array(slot), four, 16)
        })
    }

    pub(crate) fn store_primitive(self, b: &mut Builder, place: Place, lane: u32, corners: &[u32], alive: u32) {
        let word = b.ty_u32();
        if self.indexed {
            let last = b.const_u32(self.vertices - 1);
            for (k, &corner) in corners.iter().enumerate() {
                let corner = b.glsl(word, GLSL_U_MIN, &[corner, last]);
                let vertex = b.emit_res(OP_I_ADD, word, &[place.first, corner]);
                let vertex = b.select(word, alive, vertex, place.first);
                let to = Self::at(b, place.group, lane, 12, 4 * k as u32, word, 4);
                b.store_aligned(to, vertex, 4);
            }
            return;
        }
        let mut packed = corners[0];
        for (k, &corner) in corners[1..].iter().enumerate() {
            let at = b.const_u32(10 * (k as u32 + 1));
            let moved = b.emit_res(OP_SHIFT_LEFT_LOGICAL, word, &[corner, at]);
            packed = b.emit_res(OP_BITWISE_OR, word, &[packed, moved]);
        }
        let gone = b.const_u32(1 << 31);
        let packed = b.select(word, alive, packed, gone);
        let to = Self::at(b, place.group, lane, 4, 0, word, 4);
        b.store_aligned(to, packed, 4);
    }

    pub(crate) fn store_packed(self, b: &mut Builder, place: Place, lane: u32, packed: u32) {
        let word = b.ty_u32();
        if !self.indexed {
            let to = Self::at(b, place.group, lane, 4, 0, word, 4);
            b.store_aligned(to, packed, 4);
            return;
        }
        let nine = b.const_u32(9);
        let corners = [0, 10, 20].map(|at| {
            let at = b.const_u32(at);
            b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[packed, at, nine])
        });
        let boolean = b.ty_bool();
        let gone = b.const_u32(1 << 31);
        let alive = b.emit_res(OP_U_LESS_THAN, boolean, &[packed, gone]);
        self.store_primitive(b, place, lane, &corners, alive);
    }

    pub fn vertex(self, opts: &ShaderOptions) -> Vec<u32> {
        let mut b = Builder::new(EXEC_MODEL_VERTEX, "main");
        let entry = b.alloc_id();
        b.enter_entry_block(entry);
        let word = b.ty_u32();
        let boolean = b.ty_bool();
        let vec4 = b.ty_vec4_f32();
        let vertex = input(&mut b, BUILTIN_VERTEX_INDEX);
        let stream = Self::start(&mut b, 0);
        if self.indexed {
            let pos = output(&mut b, vec4, DEC_BUILTIN, BUILTIN_POSITION);
            let place = Place { group: stream, vertices: stream, first: 0 };
            self.pass_on(&mut b, opts, place, vertex, vertex, pos);
            b.ret();
            return b.finish(entry);
        }
        let instance = input(&mut b, BUILTIN_INSTANCE_INDEX);
        let group = Self::advance(&mut b, stream, instance, self.group_bytes());
        let corners = b.const_u32(self.corners());
        let primitive = b.emit_res(OP_U_DIV, word, &[vertex, corners]);
        let corner = b.emit_res(OP_U_MOD, word, &[vertex, corners]);
        let ptr = Self::at(&mut b, group, primitive, 4, 0, word, 4);
        let packed = b.load_aligned(word, ptr, 4);
        let cull = b.const_u32(1 << 31);
        let mut live = b.emit_res(OP_U_LESS_THAN, boolean, &[packed, cull]);
        let width = b.const_u32(9);
        let limit = b.const_u32(self.vertices);
        for i in 0..self.corners() {
            let shift = b.const_u32(i * 10);
            let idx = b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[packed, shift, width]);
            let valid = b.emit_res(OP_U_LESS_THAN, boolean, &[idx, limit]);
            live = b.emit_res(OP_LOGICAL_AND, boolean, &[live, valid]);
        }
        let ten = b.const_u32(10);
        let shift = b.emit_res(OP_I_MUL, word, &[corner, ten]);
        let idx = b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[packed, shift, width]);
        let pos = output(&mut b, vec4, DEC_BUILTIN, BUILTIN_POSITION);
        let draw = b.alloc_id();
        let skip = b.alloc_id();
        let done = b.alloc_id();
        b.selection_merge(done);
        b.branch_cond(live, draw, skip);
        b.label(skip);
        let one = b.const_f32(1.0);
        let two = b.const_f32(2.0);
        let outside = b.const_composite(vec4, &[two, two, two, one]);
        b.store(pos, outside);
        b.branch(done);
        b.label(draw);
        self.pass_on(&mut b, opts, Place { group, vertices: group, first: 0 }, idx, primitive, pos);
        b.branch(done);
        b.label(done);
        b.ret();
        b.finish(entry)
    }

    fn pass_on(self, b: &mut Builder, opts: &ShaderOptions, place: Place, idx: u32, primitive: u32, pos: u32) {
        let vec4 = b.ty_vec4_f32();
        let read = |b: &mut Builder, lane, target| {
            let ptr = self.pointer(b, place, lane, target).unwrap();
            b.load_aligned(vec4, ptr, 16)
        };
        let position = read(b, idx, 12);
        b.store(pos, position);
        let distances: Vec<_> = (1..self.vectors())
            .map(|k| read(b, idx, 12 + k as u8))
            .collect();
        for (len, first, cap, builtin) in [
            (self.clip, 0, CAP_CLIP_DISTANCE, BUILTIN_CLIP_DISTANCE),
            (
                self.cull,
                self.clip,
                CAP_CULL_DISTANCE,
                BUILTIN_CULL_DISTANCE,
            ),
        ] {
            if len == 0 {
                continue;
            }
            b.add_capability(cap);
            let float = b.ty_f32();
            let array = b.ty_array(float, len);
            let out = output(b, array, DEC_BUILTIN, builtin);
            let values: Vec<_> = (first..first + len)
                .map(|n| b.composite_extract(float, distances[n as usize / 4], n % 4))
                .collect();
            let value = b.composite_construct(array, &values);
            b.store(out, value);
        }
        for param in 0..32 {
            if self.params & (1 << param) == 0 {
                continue;
            }
            let mut value = None;
            let mut halves = None;
            for place in super::lower::param_places(opts, param).into_iter().filter(|p| p.read) {
                let lane = if place.per_primitive { primitive } else { idx };
                let val = *value.get_or_insert_with(|| read(b, lane, 32 + param));
                let (ty, stored) = match place.half {
                    None => (vec4, val),
                    Some(high) => {
                        let narrow = opts.target.storage_input_output16;
                        let (lo, hi) = *halves.get_or_insert_with(|| super::lower::unpack_halves(b, val, narrow));
                        let ty = if narrow {
                            let half = b.ty_f16();
                            b.ty_vec(half, 4)
                        } else {
                            vec4
                        };
                        (ty, if high { hi } else { lo })
                    }
                };
                let out = output(b, ty, DEC_LOCATION, place.location);
                if place.per_primitive {
                    b.decorate(out, DEC_FLAT, &[]);
                }
                b.store(out, stored);
            }
        }
    }
}

/// Whether `inst` stores to or is atomic on a buffer, an image or plain memory; not scratch, LDS or GDS.
pub(crate) fn writes_memory(inst: &gfx10::Instruction) -> bool {
    use crate::gfx10::effects::{self, Spaces};
    let Some(name) = inst.name() else { return false };
    effects::memory(inst, &inst.fields(false), name).write.has(Spaces::GLOBAL.or(Spaces::SCALAR))
}

fn record(b: &mut Builder, at: u32) -> u32 {
    let last = MeshStream::start(b, STREAM_BASE);
    let long = b.ty_u64();
    let back = b.const_u64(u64::from(STREAM_RECORD - 4 - at));
    let address = b.emit_res(OP_I_SUB, long, &[last, back]);
    let word = b.ty_u32();
    let block = b.ty_phys_buf_block(word, 4);
    let ptr = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, block);
    let block = b.emit_res(OP_CONVERT_U_TO_PTR, ptr, &[address]);
    let ptr = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, word);
    let zero = b.const_u32(0);
    let at = b.access_chain(ptr, block, &[zero]);
    b.load_aligned(word, at, 4)
}

pub(crate) fn push(b: &mut Builder, index: u32) -> u32 {
    let word = b.ty_u32();
    let ty = b.ty_ptr(SC_PUSH_CONSTANT, word);
    let pc = b.push_constants_var();
    b.add_interface_var(pc);
    let zero = b.const_u32(0);
    let at = b.const_u32(index);
    let ptr = b.access_chain(ty, pc, &[zero, at]);
    b.load(word, ptr)
}

fn input(b: &mut Builder, builtin: u32) -> u32 {
    let word = b.ty_u32();
    let ptr = b.ty_ptr(SC_INPUT, word);
    let var = b.global_var(ptr, SC_INPUT);
    b.decorate(var, DEC_BUILTIN, &[builtin]);
    b.add_interface_var(var);
    b.load(word, var)
}

fn output(b: &mut Builder, ty: u32, decoration: u32, value: u32) -> u32 {
    let ptr = b.ty_ptr(SC_OUTPUT, ty);
    let var = b.global_var(ptr, SC_OUTPUT);
    b.decorate(var, decoration, &[value]);
    b.add_interface_var(var);
    var
}
