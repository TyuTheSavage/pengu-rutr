use super::*;
use crate::spirv::{MESH_OFFSET, ShaderStage, Target, Wave64};

pub(super) const MESH_ADDRESS: u32 = 56;
pub(in crate::spirv) const MESH_SELECTOR: u32 = MESH_ADDRESS + 2;
const LIMIT: usize = 32;

fn supported(ms: &ShaderOptions) -> bool {
    ms.stage == ShaderStage::Mesh
        && ms.wave64
        && ms.target.wave64 == Wave64::Paired
        && ms.target.nvidia_shapes
        && ms.target.uniform_mesh_outputs
        && ms.target.quad_mask_word
        && ms.ngg_es_verts != 0
        && ms.payload_bytes == 0
        && ms.scratch_bytes == 0
        && !ms.dispatch_threads
        && !ms.long_sun_depth
        && !ms.separate_sun_depth
        && ms.card_missed.is_none()
        && ms.card_check.is_none()
        && ms.card_range.is_none()
        && ms.rq_part_off.is_none()
        && ms.rq_null_tlas_counter.is_none()
        && !ms.mesh_rows
        && !ms.mesh_table
        && !ms.mesh_statistics
        && ms.user_sgpr_base == 0
        && ms.user_sgpr_count < 32
        && ms.variants.is_none()
        && ms.harness.is_none()
        && ms.probe.is_none()
        && ms.pixel_offsets.is_none()
        && ms
            .workgroup_size
            .iter()
            .try_fold(1u32, |a, &b| a.checked_mul(b.max(1)))
            .is_some_and(|n| (64..=1024).contains(&n) && n.is_multiple_of(64))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MeshPush([u32; 3]);

impl MeshPush {
    pub fn supports(ms: &ShaderOptions, ps: &ShaderOptions) -> bool {
        supported(ms)
            && ps.stage == ShaderStage::Pixel
            && ps.target == ms.target
            && ps.user_sgpr_base == 0
            && ps.user_sgpr_count == ms.user_sgpr_count
            && ps.variants.is_none()
            && ps.mesh_offset.is_none()
            && !ps.mesh_rows
            && !ps.mesh_statistics
            && ps.harness.is_none()
            && ps.probe.is_none()
    }

    pub fn new(
        address: u64,
        ordinal: u32,
        count: u32,
        ms: &ShaderOptions,
        ps: &ShaderOptions,
    ) -> Option<Self> {
        (Self::supports(ms, ps)
            && address != 0
            && address & 15 == 0
            && address.checked_add(16 * u64::from(count)).is_some()
            && (2..=LIMIT as u32).contains(&count)
            && ordinal < count)
            .then_some(Self([address as u32, (address >> 32) as u32, ordinal]))
    }

    pub fn apply(self, words: &mut [u32; 64]) {
        words[MESH_ADDRESS as usize..=MESH_SELECTOR as usize].copy_from_slice(&self.0);
    }
}

#[derive(Default)]
pub struct MeshFamily {
    library: Library,
    interface: Option<(Target, [u32; 3], u32, u8)>,
    rejected: bool,
}

impl MeshFamily {
    pub fn add(&mut self, code: &[u8], ms: &ShaderOptions) -> Result<(), SpirvError> {
        let result = self.try_add(code, ms);
        self.rejected |= result.is_err();
        result
    }

    pub fn try_add(&mut self, code: &[u8], ms: &ShaderOptions) -> Result<(), SpirvError> {
        if std::mem::replace(&mut self.rejected, true) {
            return Err(incompatible());
        }
        let result = self.admit(code, ms);
        self.rejected = false;
        result
    }

    fn admit(&mut self, code: &[u8], ms: &ShaderOptions) -> Result<(), SpirvError> {
        if self.library.programs.len() >= LIMIT || !supported(ms) {
            return Err(incompatible());
        }
        self.library.interface = Interface::Mesh;
        let mut trace = Trace::default();
        let shader = crate::spirv::translate(code, ms, Some(&mut trace))?;
        let interface = (
            ms.target,
            shader.workgroup_size,
            shader.lds_dwords,
            ms.user_sgpr_count,
        );
        if self.interface.is_some_and(|old| old != interface)
            || shader.uses_bvh64
            || shader.uses_demote
            || trace.ordinal == 0
            || trace.steps.is_empty()
        {
            return Err(incompatible());
        }
        trace.record_samplers(&shader)?;
        trace.prepare_mesh(&shader.words, ms.user_sgpr_count)?;
        self.library.load(&shader.words, &trace)?;
        self.interface = Some(interface);
        Ok(())
    }

    pub fn link(self) -> Result<LinkedFamily, SpirvError> {
        if self.rejected || self.library.ring.is_none() {
            return Err(incompatible());
        }
        self.library.link()
    }
}

pub(in crate::spirv) struct MeshTrace {
    pub(in crate::spirv) head: usize,
    pub(in crate::spirv) stream: usize,
    pub(in crate::spirv) tail: usize,
    pub(in crate::spirv) current: u32,
    pub(in crate::spirv) state: u32,
    pub(in crate::spirv) yielded: u32,
    pub(in crate::spirv) resume: u32,
    pub(in crate::spirv) merge: u32,
    pub(in crate::spirv) yes: u32,
    pub(in crate::spirv) wait: u32,
    pub(in crate::spirv) done: u32,
    pub(in crate::spirv) end: u32,
}

const STORE: u32 = 3 << 16 | OP_STORE;
const BRANCH: u32 = 2 << 16 | OP_BRANCH;
const LABEL: u32 = 2 << 16 | OP_LABEL;

impl Trace {
    fn prepare_mesh(&mut self, words: &[u32], users: u8) -> Result<(), SpirvError> {
        let t = self.mesh.as_ref().ok_or_else(incompatible)?;
        let bx = words
            .len()
            .checked_sub(self.len + 1)
            .filter(|&n| n >= 5)
            .ok_or_else(incompatible)?;
        let w = &words[bx..bx + self.len];
        if !(self.offset < t.head && t.head < t.stream && t.stream < t.tail && t.tail < self.len) {
            return Err(incompatible());
        }
        let mut constants = HashMap::new();
        let mut push = None;
        let mut selector = None;
        let mut loaded = false;
        let mut barriers = Vec::new();
        let mut outputs = 0;
        let mut at = 5;
        for row in rows(&words[5..]) {
            match op(row) {
                OP_DECORATE | OP_MEMBER_DECORATE if operands(row, |_| {}).is_none() => {
                    return Err(incompatible());
                }
                OP_CONSTANT if row.len() == 4 => {
                    constants.insert(row[2], row[3]);
                }
                OP_VARIABLE if row[3] == SC_PUSH_CONSTANT => {
                    if push.replace(row[2]).is_some() {
                        return Err(incompatible());
                    }
                }
                OP_ACCESS_CHAIN if Some(row[3]) == push => {
                    if row.len() != 6 || constants.get(&row[4]) != Some(&0) {
                        return Err(incompatible());
                    }
                    match constants.get(&row[5]).copied() {
                        Some(word) if word < u32::from(users) || word == MESH_OFFSET => {}
                        Some(MESH_SELECTOR) if at < bx && selector.replace(row[2]).is_none() => {}
                        _ => return Err(incompatible()),
                    }
                }
                OP_LOAD if row[2] == self.ordinal => {
                    if selector != Some(row[3]) || at >= bx {
                        return Err(incompatible());
                    }
                    loaded = true;
                }
                OP_SET_MESH_OUTPUTS_EXT => {
                    if !(bx..bx + self.offset).contains(&at) {
                        return Err(incompatible());
                    }
                    outputs += 1;
                }
                OP_CONTROL_BARRIER => {
                    if row.len() != 4
                        || constants.get(&row[1]) != Some(&SCOPE_WORKGROUP)
                        || row[1] != row[2]
                        || constants.get(&row[3])
                            != Some(&(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY))
                    {
                        return Err(incompatible());
                    }
                    barriers.push(at);
                }
                OP_RETURN | OP_RETURN_VALUE if (bx..bx + t.tail).contains(&at) => {
                    return Err(incompatible());
                }
                _ => {}
            }
            at += row.len();
        }
        if !loaded
            || outputs != 1
            || barriers.len() != 2
            || !(bx..bx + self.offset).contains(&barriers[0])
            || barriers[1] < bx + t.tail
            || constants.get(&t.wait) != Some(&1)
            || constants.get(&t.done) != Some(&2)
            || constants.get(&t.end) != Some(&u32::MAX)
            || rows(&w[self.offset..t.head])
                .filter(|r| op(r) == OP_LOOP_MERGE)
                .count()
                != 2
            || !rows(&w[self.offset..t.head])
                .last()
                .is_some_and(|r| op(r) == OP_LOAD && r[2..] == [t.current, self.pc])
            || !w[t.tail..].starts_with(&[LABEL, t.resume])
            || w.last() != Some(&(1 << 16 | OP_RETURN))
        {
            return Err(incompatible());
        }
        let mut selection = rows(&w[t.head..t.stream]);
        if selection.next() != Some(&[3 << 16 | OP_SELECTION_MERGE, t.merge, 0][..]) {
            return Err(incompatible());
        }
        let switch = selection.next().ok_or_else(incompatible)?;
        if switch.len() < 5
            || op(switch) != OP_SWITCH
            || switch[1] != t.current
            || selection.next().is_some()
        {
            return Err(incompatible());
        }
        let mut cases: HashMap<_, _> = switch[3..].chunks_exact(2).map(|a| (a[1], a[0])).collect();
        if cases.len() * 2 + 3 != switch.len() {
            return Err(incompatible());
        }
        let mut used = HashSet::new();
        let mut cursor = t.stream;
        let mut entry = true;
        let mut block = 0;
        for mut step in std::mem::take(&mut self.steps) {
            if entry {
                let &[LABEL, dst] = w.get(cursor..cursor + 2).ok_or_else(incompatible)? else {
                    return Err(incompatible());
                };
                block = cases.remove(&dst).ok_or_else(incompatible)?;
                if block != step.block || !used.insert(block) {
                    return Err(incompatible());
                }
                cursor += 2;
                entry = false;
            }
            step.start += t.stream;
            step.end += t.stream;
            if step.start != cursor || step.end > t.tail {
                return Err(incompatible());
            }
            let raw = w.get(step.start..step.end).ok_or_else(incompatible)?;
            step.block = block;
            cursor = step.end;
            if let Some((a, b)) = step.targets {
                let &[STORE, pc, value] = raw.last_chunk::<3>().ok_or_else(incompatible)? else {
                    return Err(incompatible());
                };
                if pc != self.pc || !w[cursor..].starts_with(&[BRANCH, t.merge]) {
                    return Err(incompatible());
                }
                if a == b {
                    if constants.get(&value) != Some(&a) {
                        return Err(incompatible());
                    }
                    if a == u32::MAX {
                        if raw
                            != [
                                STORE, t.state, t.done, STORE, t.yielded, t.yes, STORE, self.pc,
                                t.end,
                            ]
                        {
                            return Err(incompatible());
                        }
                    } else if raw.len() != 3 {
                        return Err(incompatible());
                    }
                } else {
                    let sel = raw.last_chunk::<9>().ok_or_else(incompatible)?;
                    if sel[0] != (6 << 16 | OP_SELECT)
                        || sel[2] != value
                        || constants.get(&sel[4]) != Some(&a)
                        || constants.get(&sel[5]) != Some(&b)
                    {
                        return Err(incompatible());
                    }
                }
                self.steps.push(step);
                entry = true;
                cursor += 2;
                continue;
            }
            let mut start = step.start;
            let mut label = step.label;
            let mut pos = start;
            for row in rows(raw) {
                if op(row) == OP_STORE && row[1] == self.pc {
                    let next = *constants.get(&row[2]).ok_or_else(incompatible)?;
                    if pos < start
                        || row.len() != 3
                        || !w[pos + 3..].starts_with(&[STORE, t.yielded, t.yes])
                    {
                        return Err(incompatible());
                    }
                    let mut cut = pos + 6;
                    if w[cut..].starts_with(&[STORE, t.state, t.wait]) {
                        cut += 3;
                    }
                    if cut + 4 > step.end || !w[cut..].starts_with(&[BRANCH, t.merge, LABEL]) {
                        return Err(incompatible());
                    }
                    let dest = w[cut + 3];
                    if cases.remove(&dest) != Some(next) || !used.insert(next) {
                        return Err(incompatible());
                    }
                    if start < pos {
                        self.steps.push(Step {
                            block,
                            start,
                            end: pos,
                            label,
                            targets: None,
                        });
                    }
                    self.steps.push(Step {
                        block,
                        start: pos,
                        end: cut,
                        label: 0,
                        targets: Some((next, next)),
                    });
                    block = next;
                    start = cut + 4;
                    label = dest;
                }
                pos += row.len();
            }
            if start < step.end {
                self.steps.push(Step {
                    block,
                    start,
                    end: step.end,
                    label,
                    targets: None,
                });
            }
        }
        if !entry
            || !cases.is_empty()
            || self.steps.first().is_none_or(|s| s.block != 0)
            || w.get(cursor..t.tail)
                != Some(
                    &[
                        LABEL, switch[2], STORE, self.pc, t.end, STORE, t.state, t.done, STORE,
                        t.yielded, t.yes, BRANCH, t.merge, LABEL, t.merge, BRANCH, t.resume,
                    ][..],
                )
        {
            return Err(incompatible());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Controls {
    pub(super) pc: u32,
    pub(super) state: u32,
    pub(super) yielded: u32,
    pub(super) resume: u32,
    pub(super) yes: u32,
    pub(super) done: u32,
    pc_var: u32,
}

pub(super) struct Ring {
    pub(super) head: W,
    pub(super) tail: W,
    pub(super) controls: Controls,
    locals: W,
}

impl Library {
    pub(super) fn mesh_subset(&self, a: &[u32], b: &[u32]) -> bool {
        let (small, large) = if a.len() < b.len() { (a, b) } else { (b, a) };
        small.iter().all(|id| large.binary_search(id).is_ok())
            && large
                .iter()
                .filter(|id| small.binary_search(id).is_err())
                .all(|&id| {
                    let Some(&[_, ptr, _, storage]) =
                        rows(&self.types).find(|r| op(r) == OP_VARIABLE && r[2] == id)
                    else {
                        return false;
                    };
                    let mut attrs = rows(&self.attributes).filter(|r| r[1] == id);
                    match storage {
                        SC_INPUT => {
                            self.decl.get(&(OP_TYPE_POINTER, SC_INPUT, self.ut)) == Some(&ptr)
                                && attrs.next()
                                    == Some(
                                        &[
                                            4 << 16 | OP_DECORATE,
                                            id,
                                            DEC_BUILTIN,
                                            BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
                                        ][..],
                                    )
                                && attrs.next().is_none()
                        }
                        SC_WORKGROUP if attrs.next().is_none() => rows(&self.types).any(|r| {
                            op(r) == OP_TYPE_ARRAY
                                && r[2] == self.ut
                                && self.decl.get(&(OP_TYPE_POINTER, SC_WORKGROUP, r[1]))
                                    == Some(&ptr)
                        }),
                        _ => false,
                    }
                })
    }

    pub(super) fn mesh_ring(
        &mut self,
        m: &mut Data,
        w: &[u32],
        scratch: &mut Scratch,
    ) -> Result<(), SpirvError> {
        let trace = m.trace;
        let t = trace.mesh.as_ref().ok_or_else(incompatible)?;
        let head = &w[trace.offset..t.head];
        let tail = &w[t.tail..trace.len];
        let frame = [head, tail].concat();
        m.normalize(&frame, 0, true, 0, scratch)?;
        if !scratch.args.is_empty() || !scratch.shape.attrs.is_empty() {
            return Err(incompatible());
        }
        let mut local = W::new();
        for row in rows(&frame) {
            if let Some(i) = operands(row, |_| {}).ok_or_else(incompatible)? {
                local.push(row[i]);
            }
        }
        let controls = |m: &Data| Controls {
            pc: m.id(t.current),
            state: m.id(t.state),
            yielded: m.id(t.yielded),
            resume: m.id(t.resume),
            yes: m.id(t.yes),
            done: m.id(t.done),
            pc_var: m.id(trace.pc),
        };
        if let Some(ring) = &self.ring {
            if ring.locals.len() != local.len() + 1 {
                return Err(incompatible());
            }
            for (&id, &mapped) in local.iter().zip(&ring.locals[1..]) {
                m.map[id as usize] = mapped;
            }
            if ring.controls != controls(m)
                || ring.head != flatten(head, |id| m.id(id))
                || ring.tail != flatten(tail, |id| m.id(id))
            {
                return Err(incompatible());
            }
        } else {
            let (mut code, locals) = self.shape(&scratch.shape, 0, &[]);
            if !self.programs.is_empty() || locals.len() != local.len() + 1 {
                return Err(incompatible());
            }
            for (&id, &mapped) in local.iter().zip(&locals[1..]) {
                m.map[id as usize] = mapped;
            }
            let tail = code.split_off(head.len());
            self.ring = Some(Ring {
                head: code,
                tail,
                controls: controls(m),
                locals,
            });
        }
        Ok(())
    }
}
