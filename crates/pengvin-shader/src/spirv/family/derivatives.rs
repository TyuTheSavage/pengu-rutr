use super::super::{
    Descriptors, ShaderOptions, ShaderStage, SpirvError, Target, Wave64, builder::Builder,
    ops::*,
};
use super::{Trace, incompatible, op, operands, rows};
use std::collections::{HashMap, VecDeque};

const QUAD_CONTROL: u32 = 5087;
const QUAD_DERIVATIVES: u32 = 5088;
const MAXIMAL_RECONVERGENCE: u32 = 6023;

#[derive(Clone, Copy, Debug)]
pub struct PixelDerivatives(Target);

impl PixelDerivatives {
    pub fn new(target: &Target, enabled: bool) -> Option<Self> {
        (enabled
            && target.nvidia_shapes
            && target.guarded_lane_shuffle
            && target.descriptors == Descriptors::Indexed
            && target.wave64 == Wave64::Paired)
            .then_some(Self(*target))
    }

    pub fn allows(self, opts: &ShaderOptions) -> bool {
        opts.stage == ShaderStage::Pixel
            && opts.target == self.0
            && opts.variants.is_none()
            && opts.harness.is_none()
            && opts.probe.is_none()
    }

    pub(in crate::spirv) fn enable(
        self,
        b: &mut Builder,
        opts: &ShaderOptions,
    ) -> Result<(), SpirvError> {
        if !self.allows(opts) {
            return Err(incompatible());
        }
        b.add_extension("SPV_KHR_maximal_reconvergence");
        b.add_extension("SPV_KHR_quad_control");
        b.add_capability(QUAD_CONTROL);
        b.add_execution_mode(MAXIMAL_RECONVERGENCE, &[]);
        b.add_execution_mode(QUAD_DERIVATIVES, &[]);
        Ok(())
    }

    pub(super) fn verify(self, words: &[u32], trace: &Trace) -> Result<(), SpirvError> {
        Proof::check(words, trace).ok_or_else(incompatible)
    }
}

fn derivative(tag: u32) -> bool {
    matches!(
        tag,
        OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_QUERY_LOD
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER
    )
}

fn pure(i: &[u32]) -> bool {
    match op(i) {
        OP_BITCAST
        | OP_COPY_OBJECT
        | OP_COMPOSITE_CONSTRUCT
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_INSERT
        | OP_VECTOR_EXTRACT_DYNAMIC
        | OP_VECTOR_SHUFFLE
        | OP_ACCESS_CHAIN
        | OP_CONVERT_U_TO_PTR
        | OP_I_ADD
        | OP_I_SUB
        | OP_I_MUL
        | OP_U_DIV
        | OP_U_MOD
        | OP_U_CONVERT
        | OP_S_CONVERT
        | OP_BITWISE_AND
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_NOT
        | OP_BIT_COUNT
        | OP_BIT_REVERSE
        | OP_BITFIELD_INSERT
        | OP_BITFIELD_U_EXTRACT
        | OP_BITFIELD_S_EXTRACT
        | OP_SHIFT_LEFT_LOGICAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_LOGICAL_NOT
        | OP_LOGICAL_AND
        | OP_LOGICAL_OR
        | OP_LOGICAL_EQUAL
        | OP_LOGICAL_NOT_EQUAL
        | OP_I_EQUAL
        | OP_I_NOT_EQUAL
        | OP_U_LESS_THAN
        | OP_U_GREATER_THAN
        | OP_U_LESS_THAN_EQUAL
        | OP_U_GREATER_THAN_EQUAL
        | OP_S_LESS_THAN
        | OP_S_GREATER_THAN
        | OP_S_LESS_THAN_EQUAL
        | OP_S_GREATER_THAN_EQUAL
        | OP_U_MUL_EXTENDED
        | OP_S_MUL_EXTENDED
        | OP_I_ADD_CARRY
        | OP_I_SUB_BORROW
        | OP_S_NEGATE
        | OP_SAMPLED_IMAGE
        | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
        | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB => true,
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => i[4] == 0,
        OP_EXT_INST => matches!(
            i[4],
            GLSL_FIND_I_LSB
                | GLSL_FIND_U_MSB
                | GLSL_U_MAX
                | GLSL_U_MIN
                | GLSL_S_MAX
                | GLSL_S_MIN
                | GLSL_S_CLAMP
        ),
        _ => false,
    }
}

struct Proof {
    uniform: Vec<bool>,
    slot: Vec<usize>,
    output: Vec<bool>,
    guards: HashMap<u32, (u32, u32)>,
    shuffles: HashMap<u32, (u32, u32)>,
}

struct Block<'a> {
    body: &'a [u32],
    successors: [u32; 2],
    incoming: Option<Vec<bool>>,
    queued: bool,
}

impl Proof {
    fn run(&mut self, code: &[u32], locals: &mut [bool]) -> Option<()> {
        let mut merge = None;
        let mut stack = Vec::new();
        let mut control = true;
        for i in rows(code) {
            let tag = op(i);
            let mut inputs = true;
            let result = operands(i, |j| {
                if j >= 3 && !(tag == OP_EXT_INST && j == 3) {
                    inputs &= self.uniform[i[j] as usize];
                }
            })?;
            match tag {
                OP_LABEL => {
                    if stack.last().is_some_and(|&(id, _)| id == i[1]) {
                        (_, control) = stack.pop()?;
                    }
                    continue;
                }
                OP_VARIABLE | OP_DEMOTE_TO_HELPER_INVOCATION => continue,
                OP_SELECTION_MERGE if merge.is_none() => {
                    merge = Some(i[1]);
                    continue;
                }
                OP_BRANCH_CONDITIONAL | OP_SWITCH => {
                    stack.push((merge.take()?, control));
                    control &= self.uniform[i[1] as usize];
                    continue;
                }
                OP_BRANCH if stack.last()?.0 == i[1] => continue,
                OP_STORE => {
                    let address = i[1] as usize;
                    if self.output[address] {
                        continue;
                    }
                    let slot = locals.get_mut(self.slot[address])?;
                    *slot = control && self.uniform[i[2] as usize] && (stack.is_empty() || *slot);
                    continue;
                }
                OP_LOOP_MERGE | OP_GROUP_NON_UNIFORM_BROADCAST => return None,
                _ => {}
            }
            let id = i[result?];
            let value = |k: usize| self.uniform[i[k] as usize];
            if derivative(tag) && !(control && value(3)) {
                return None;
            }
            if (OP_GROUP_NON_UNIFORM_ELECT..=OP_GROUP_NON_UNIFORM_QUAD_SWAP).contains(&tag)
                && !control
            {
                return None;
            }
            let ok = match tag {
                OP_LOAD => locals
                    .get(self.slot[i[3] as usize])
                    .copied()
                    .unwrap_or_else(|| value(3)),
                OP_GROUP_NON_UNIFORM_BALLOT
                | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                | OP_GROUP_NON_UNIFORM_ANY => true,
                OP_GROUP_NON_UNIFORM_SHUFFLE => {
                    if let Some(&guard) = self.guards.get(&i[5]) {
                        self.shuffles.insert(id, guard);
                    }
                    false
                }
                OP_SELECT => {
                    self.guards.insert(id, (i[3], i[4]));
                    let same = self
                        .shuffles
                        .get(&i[4])
                        .is_some_and(|&(guard, lane)| guard == i[3] && self.uniform[lane as usize]);
                    value(3) && (value(4) || same) && value(5)
                }
                _ => pure(i) && inputs,
            };
            self.uniform[id as usize] = control && ok;
        }
        (stack.is_empty() && merge.is_none()).then_some(())
    }

    fn check(words: &[u32], t: &Trace) -> Option<()> {
        let size = *words.get(3)? as usize;
        let bx = words.len().checked_sub(t.len)?.checked_sub(1)?;
        if size == 0 || size > words.len() || bx < 5 || t.offset > t.len || t.steps.is_empty() {
            return None;
        }
        let mut proof = Self {
            uniform: vec![false; size],
            slot: vec![usize::MAX; size],
            output: vec![false; size],
            guards: HashMap::new(),
            shuffles: HashMap::new(),
        };
        let mut entry = None;
        let mut active = None;
        let mut helper_locals = std::collections::HashSet::new();
        let mut modes = 0;
        let mut locals = Vec::new();
        let mut at = 5;
        for i in rows(&words[5..bx]) {
            at += i.len();
            match op(i) {
                OP_ENTRY_POINT if entry.is_none() && i[1] == 4 => entry = Some(i[2]),
                OP_ENTRY_POINT => return None,
                OP_EXECUTION_MODE if Some(i[1]) == entry => match i[2] {
                    QUAD_DERIVATIVES => modes |= 1,
                    MAXIMAL_RECONVERGENCE => modes |= 2,
                    _ => {}
                },
                OP_VARIABLE if active.is_none() => {
                    proof.uniform[i[2] as usize] =
                        matches!(i[3], SC_PUSH_CONSTANT | SC_UNIFORM_CONSTANT | SC_UNIFORM);
                    proof.output[i[2] as usize] = i[3] == SC_OUTPUT;
                }
                OP_CONSTANT
                | OP_CONSTANT_COMPOSITE
                | OP_CONSTANT_TRUE
                | OP_CONSTANT_FALSE
                | OP_CONSTANT_NULL
                | OP_SPEC_CONSTANT => proof.uniform[i[2] as usize] = true,
                OP_FUNCTION => {
                    active = Some(i[2]);
                    if active == entry {
                        break;
                    }
                }
                OP_FUNCTION_END => {
                    active = None;
                    helper_locals.clear();
                }
                OP_VARIABLE if active.is_some() && i[3] == SC_FUNCTION => {
                    helper_locals.insert(i[2]);
                }
                OP_STORE if active.is_some() && helper_locals.contains(&i[1]) => {}
                tag if active.is_some() => {
                    if derivative(tag)
                        || (OP_GROUP_NON_UNIFORM_ELECT..=OP_GROUP_NON_UNIFORM_QUAD_SWAP)
                            .contains(&tag)
                        || matches!(
                            tag,
                            OP_IMAGE_WRITE | OP_DEMOTE_TO_HELPER_INVOCATION | OP_STORE
                        )
                    {
                        return None;
                    }
                    operands(i, |_| {})?;
                }
                _ => {}
            }
        }
        if entry.is_none() || active != entry || modes != 3 {
            return None;
        }
        let prefix = words.get(at..bx + t.offset)?;
        for i in rows(prefix) {
            if op(i) == OP_VARIABLE {
                if i[3] != SC_FUNCTION {
                    return None;
                }
                proof.slot[i[2] as usize] = locals.len();
                locals.push(i.get(4).is_some_and(|&init| proof.uniform[init as usize]));
            }
        }
        proof.run(prefix, &mut locals)?;
        let pc = proof.slot[t.pc as usize];
        if !*locals.get(pc)? || !proof.uniform[t.ordinal as usize] {
            return None;
        }
        let mut blocks = HashMap::new();
        let mut start = None;
        let mut tail = t.offset;
        let mut current = 0;
        for step in &t.steps {
            if step.end <= step.start || step.end > t.len || step.start < tail {
                return None;
            }
            if start.is_none() {
                current = step.block;
                start = Some(step.start);
            } else if current != step.block || tail != step.start {
                return None;
            }
            tail = step.end;
            if let Some((a, b)) = step.targets {
                let body = words.get(bx + start.take()?..bx + tail)?;
                let store = body.get(body.len().checked_sub(3)?..)?;
                if op(store) != OP_STORE || store[1] != t.pc {
                    return None;
                }
                let block = Block {
                    body,
                    successors: [a, b],
                    incoming: None,
                    queued: false,
                };
                if blocks.insert(current, block).is_some() {
                    return None;
                }
            }
        }
        if start.is_some() {
            return None;
        }
        for i in rows(&words[bx + tail..]) {
            if derivative(op(i))
                || (OP_GROUP_NON_UNIFORM_ELECT..=OP_GROUP_NON_UNIFORM_QUAD_SWAP).contains(&op(i))
            {
                return None;
            }
        }
        let mut work = VecDeque::from([0]);
        let first = blocks.get_mut(&0)?;
        first.incoming = Some(locals);
        first.queued = true;
        while let Some(index) = work.pop_front() {
            let block = blocks.get_mut(&index)?;
            block.queued = false;
            let mut state = block.incoming.clone()?;
            proof.run(block.body, &mut state)?;
            if !state[pc] {
                return None;
            }
            for j in block.successors {
                if j == u32::MAX {
                    continue;
                }
                let next = blocks.get_mut(&j)?;
                let mut changed = false;
                if let Some(old) = &mut next.incoming {
                    for (bit, &uniform) in old.iter_mut().zip(&state) {
                        changed |= *bit && !uniform;
                        *bit &= uniform;
                    }
                } else {
                    next.incoming = Some(state.clone());
                    changed = true;
                }
                if changed && !next.queued {
                    work.push_back(j);
                    next.queued = true;
                }
            }
        }
        Some(())
    }
}
