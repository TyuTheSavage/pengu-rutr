use super::super::ops::*;
use super::tree::Shape;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(super) enum Level {
    #[default]
    Draw,
    Warp,
    Quad,
    Lane,
}

pub(super) struct Facts {
    pub(super) bits: Vec<Bits>,
    pub(super) nums: Vec<Num>,
}

const PASSES: usize = 3;

impl Facts {
    pub(super) fn new(g: &Graph) -> Self {
        let mut f = Self { bits: Vec::new(), nums: Vec::new() };
        f.grow(g);
        f.region(g, &g.body);
        f
    }

    fn region(&mut self, g: &Graph, region: &[Node]) {
        for node in region {
            match *node {
                Node::Block(b) => {
                    for &i in &g.blocks[b as usize].insts {
                        self.learn(g, i);
                    }
                }
                Node::If(i) => g.ifs[i as usize].arms.iter().for_each(|a| self.region(g, a)),
                Node::Loop(l) => self.cycle(g, &g.loops[l as usize].body),
            }
        }
    }

    fn cycle(&mut self, g: &Graph, body: &[Node]) {
        let head = Graph::first(body);
        let list: Vec<Ins> = phis(g, head).collect();
        for &i in &list {
            let first = g.args(i)[0] as usize;
            self.set(g.inst(i).out, self.bits[first], self.nums[first]);
        }
        for pass in 0.. {
            for &i in &g.blocks[head as usize].insts[list.len()..] {
                self.learn(g, i);
            }
            self.region(g, &body[1..]);
            let mut changed = false;
            for &i in &list {
                changed |= self.widen(g, i, pass >= PASSES);
            }
            if !changed {
                break;
            }
        }
    }

    fn widen(&mut self, g: &Graph, i: Ins, tired: bool) -> bool {
        let out = g.inst(i).out as usize;
        let bits = g.inst(i).bits;
        let (old, was) = (self.bits[out], self.nums[out]);
        let (mut new, mut num) = (old, was);
        for &v in g.args(i) {
            new = new.join(self.bits[v as usize]);
            num = num.join(self.nums[v as usize]);
        }
        if new != old {
            if new.lo < old.lo {
                new.lo = 0;
            }
            if new.hi > old.hi {
                new.hi = mask(bits);
            }
            new = new.meet(Bits::any(bits));
            self.bits[out] = if tired { Bits::any(bits) } else { new };
        }
        if num != was {
            if num.lo < was.lo {
                num.lo = f64::NEG_INFINITY;
            }
            if num.hi > was.hi {
                num.hi = f64::INFINITY;
            }
            self.nums[out] = if tired { num::ANY } else { num };
        }
        self.bits[out] != old || self.nums[out] != was
    }

    pub(super) fn grow(&mut self, g: &Graph) {
        let from = self.bits.len();
        for v in from..g.defs.len() {
            let d = g.defs[v];
            let i = g.inst(d.ins);
            let mut b = Bits::any(d.bits);
            if i.op == Op::Const {
                b = Bits::exact(g.literals[i.info as usize]);
            }
            self.bits.push(b);
            self.nums.push(num::seen(num::ANY, b, d.bits));
        }
    }

    fn set(&mut self, v: Val, b: Bits, n: Num) {
        self.bits[v as usize] = b;
        self.nums[v as usize] = n;
    }

    pub(super) fn learn(&mut self, g: &Graph, i: Ins) {
        let inst = *g.inst(i);
        let args = g.args(i);
        if inst.op == Op::Phi {
            let mut b = self.bits[args[0] as usize];
            let mut n = self.nums[args[0] as usize];
            for &v in &args[1..] {
                b = b.join(self.bits[v as usize]);
                n = n.join(self.nums[v as usize]);
            }
            self.keep(g, inst.out, b, n);
            return;
        }
        if inst.op.pure() {
            let from = g.bits(args[0]);
            let mut ints = [Bits::exact(0); 4];
            let mut nums = [num::ANY; 4];
            for (k, &v) in args.iter().enumerate() {
                ints[k] = self.bits[v as usize];
                nums[k] = self.nums[v as usize];
            }
            let mut b = bits::of(inst.op, inst.bits, from, &ints[..args.len()]);
            let mut n = num::ANY;
            if inst.op.float_result() || inst.op == Op::Select || inst.op == Op::Copy {
                n = num::of(inst.op, inst.bits, &nums[..args.len()], &ints[..args.len()], from);
                if n.lo >= 0. && !n.minus && !n.nan && inst.op.float_result() {
                    b = b.meet(positive(n, inst.bits));
                }
            }
            if inst.bits == 1
                && let Some(v) = compare(inst.op, nums[0], nums[1], args)
            {
                b = Bits::exact(v.into());
            }
            self.keep(g, inst.out, b, n);
            return;
        }
        for k in 0..inst.n {
            let v = inst.out + Val::from(k);
            self.keep(g, v, source(g, i, k), num::ANY);
        }
    }

    fn keep(&mut self, g: &Graph, v: Val, b: Bits, n: Num) {
        let bits = g.bits(v);
        let mut b = b.meet(Bits::any(bits));
        if let Some(hints) = g.hints.get(&v) {
            for hint in hints {
                match *hint {
                    Hint::Between(lo, hi) => b = b.meet(Bits::between(lo, hi)),
                    Hint::Aligned(n) if n.is_power_of_two() => b = b.meet(Bits::known(u64::from(n) - 1, 0)),
                    _ => {}
                }
            }
        }
        self.set(v, b, num::seen(n, b, bits));
    }
}

fn positive(n: Num, bits: u8) -> Bits {
    let sign = 1u64 << (bits - 1);
    let top = match bits {
        32 => u64::from((n.hi as f32).to_bits()),
        64 => n.hi.to_bits(),
        _ => sign - 1,
    };
    if n.tiny && bits != 32 { Bits::between(0, sign - 1) } else { Bits::between(0, top.min(sign - 1)) }
}

pub(super) fn compare(op: Op, a: Num, b: Num, args: &[Val]) -> Option<bool> {
    let clean = !a.nan && !b.nan;
    match op {
        Op::FNe if args[0] == args[1] => (!a.nan).then_some(false),
        Op::FEq if args[0] == args[1] => (!a.nan).then_some(true),
        Op::FLt if a.lo >= b.hi => Some(false),
        Op::FLt if clean && a.hi < b.lo && !a.tiny && !b.tiny => Some(true),
        Op::FGe if a.hi < b.lo && !a.tiny && !b.tiny => Some(false),
        Op::FGe if clean && a.lo >= b.hi => Some(true),
        Op::FEq if (a.hi < b.lo || b.hi < a.lo) && !a.tiny && !b.tiny => Some(false),
        Op::FNe if (a.hi < b.lo || b.hi < a.lo) && !a.tiny && !b.tiny => Some(true),
        _ => None,
    }
}

fn source(g: &Graph, i: Ins, k: u8) -> Bits {
    let inst = g.inst(i);
    let any = Bits::any(inst.bits);
    let [x, y, z] = g.local.map(|n| u64::from(n.max(1)));
    match (inst.op, g.info_of(i)) {
        (Op::VarLoad, Info::Var { var, path, .. }) => {
            let k = match path[..] {
                [] => k,
                _ => match g.args(i).first().and_then(|&v| g.value(v)) {
                    Some(n) => n as u8,
                    None => return any,
                },
            };
            match g.var(*var).builtin {
                Some(BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID) => Bits::between(0, 31),
                Some(BUILTIN_LOCAL_INVOCATION_INDEX) => Bits::between(0, x * y * z - 1),
                Some(BUILTIN_LOCAL_INVOCATION_ID) => Bits::between(0, [x, y, z][usize::from(k.min(2))] - 1),
                Some(BUILTIN_SUBGROUP_ID) => Bits::between(0, (x * y * z).div_ceil(32) - 1),
                Some(BUILTIN_SAMPLE_ID) => Bits::between(0, 31),
                _ => any,
            }
        }
        (Op::Read, Info::Read { kind: Kind::Place | Kind::Coherent, mode, .. }) if mode & READ_BYTES < 4 && mode & READ_SIGNED == 0 => {
            Bits::between(0, mask(8 * (mode & READ_BYTES) as u8))
        }
        (Op::Ballot, _) if k > 0 => Bits::exact(0),
        (Op::BallotCount, _) => Bits::between(0, 32),
        _ => any,
    }
}

pub(super) fn phis(g: &Graph, b: Blk) -> impl Iterator<Item = Ins> + '_ {
    g.blocks[b as usize].insts.iter().copied().take_while(|&i| g.inst(i).op == Op::Phi)
}

pub(super) struct Levels {
    of: Vec<Level>,
    loops: Vec<u32>,
    up: Vec<u32>,
    breaks: Vec<Level>,
    turns: Vec<Level>,
    fixed: Set<u32>,
}

impl Levels {
    pub(super) fn new(g: &Graph, shape: &Shape) -> Self {
        let mut up = vec![NONE; g.loops.len()];
        nesting(g, &g.body, NONE, &mut up);
        let mut stored = Set::default();
        for &b in &shape.order {
            for &i in &g.blocks[b as usize].insts {
                if matches!(g.inst(i).op, Op::VarStore | Op::VarAtomic)
                    && let Info::Var { var, .. } = g.info_of(i)
                {
                    stored.insert(*var);
                }
            }
        }
        let fixed = g.vars.iter().filter(|v| v.local && !stored.contains(&v.id)).map(|v| v.id).collect();
        let mut l = Self {
            of: vec![Level::Draw; g.defs.len()],
            loops: shape.loops.clone(),
            up,
            breaks: vec![Level::Draw; g.loops.len()],
            turns: vec![Level::Draw; g.loops.len()],
            fixed,
        };
        l.region(g, &g.body, NONE, Level::Draw, &mut false);
        l
    }

    pub(super) fn together(&self, l: u32) -> bool {
        self.breaks[l as usize].max(self.turns[l as usize]) <= Level::Warp
    }

    pub(super) fn grow(&mut self, g: &Graph) {
        for v in self.of.len()..g.defs.len() {
            let i = g.source(v as Val);
            let inst = g.inst(i);
            let level = match inst.op {
                Op::Const | Op::Undef | Op::Spec => Level::Draw,
                op if op.pure() && (inst.block as usize) < self.loops.len() => g.args(i).iter().map(|&a| self.at(g, a, inst.block)).max().unwrap_or_default(),
                _ => Level::Lane,
            };
            self.of.push(level);
        }
    }

    pub(super) fn raw(&self, v: Val) -> Level {
        self.of.get(v as usize).copied().unwrap_or(Level::Lane)
    }

    pub(super) fn at(&self, g: &Graph, v: Val, b: Blk) -> Level {
        let mut level = self.raw(v);
        let home = g.def(v).block;
        if home >= self.loops.len() as u32 {
            return level;
        }
        let mut inner = self.loops[home as usize];
        let outer = self.loops[b as usize];
        while inner != NONE && !self.within(outer, inner) {
            level = level.max(self.breaks[inner as usize]);
            inner = self.up[inner as usize];
        }
        level
    }

    fn within(&self, mut inner: u32, outer: u32) -> bool {
        while inner != NONE {
            if inner == outer {
                return true;
            }
            inner = self.up[inner as usize];
        }
        false
    }

    fn raise(&mut self, v: Val, level: Level, changed: &mut bool) {
        let old = &mut self.of[v as usize];
        if level > *old {
            *old = level;
            *changed = true;
        }
    }

    fn region(&mut self, g: &Graph, region: &[Node], inner: u32, under: Level, changed: &mut bool) {
        let mut joining = Level::Draw;
        for (k, node) in region.iter().enumerate() {
            match *node {
                Node::Block(b) => {
                    let head = k == 0 && inner != NONE && Graph::first(&g.loops[inner as usize].body) == b;
                    let merge = if head { self.turns[inner as usize] } else { joining };
                    for &i in &g.blocks[b as usize].insts {
                        self.inst(g, i, b, merge, changed);
                    }
                    let slot = match g.blocks[b as usize].jump {
                        Jump::Break => Some(&mut self.breaks),
                        Jump::Continue => Some(&mut self.turns),
                        _ => None,
                    };
                    if let Some(list) = slot
                        && list[inner as usize] < under
                    {
                        list[inner as usize] = under;
                        *changed = true;
                    }
                }
                Node::If(i) => {
                    let branch = &g.ifs[i as usize];
                    let before = match region.get(k.wrapping_sub(1)) {
                        Some(&Node::Block(b)) => b,
                        _ => unreachable!(),
                    };
                    let cond = self.at(g, branch.cond, before);
                    for arm in &branch.arms {
                        self.region(g, arm, inner, under.max(cond), changed);
                    }
                    joining = cond;
                }
                Node::Loop(l) => {
                    loop {
                        let mut again = false;
                        self.region(g, &g.loops[l as usize].body, l, Level::Draw, &mut again);
                        *changed |= again;
                        if !again {
                            break;
                        }
                    }
                    joining = self.breaks[l as usize];
                }
            }
        }
    }

    fn inst(&mut self, g: &Graph, i: Ins, b: Blk, merge: Level, changed: &mut bool) {
        let inst = *g.inst(i);
        let args = g.args(i);
        let mut top = Level::Draw;
        if inst.op == Op::Phi {
            let preds = &g.blocks[b as usize].preds;
            for (&v, &p) in args.iter().zip(preds) {
                top = top.max(self.at(g, v, p));
            }
            if args.iter().any(|&v| v != args[0]) {
                top = top.max(merge);
            }
            self.raise(inst.out, top, changed);
            return;
        }
        for &v in args {
            top = top.max(self.at(g, v, b));
        }
        let level = match (inst.op, g.info_of(i)) {
            (op, _) if op.pure() => top,
            (Op::VarLoad, Info::Var { var, .. }) => {
                let v = g.var(*var);
                match (v.class, v.builtin) {
                    (SC_PUSH_CONSTANT | SC_UNIFORM, _) => top,
                    (SC_INPUT, Some(BUILTIN_NUM_WORKGROUPS)) => top,
                    (SC_INPUT, Some(BUILTIN_WORKGROUP_ID | BUILTIN_SUBGROUP_ID)) => top.max(Level::Warp),
                    (SC_INPUT, Some(BUILTIN_FRONT_FACING | BUILTIN_PRIMITIVE_ID | BUILTIN_LAYER)) => Level::Quad,
                    (SC_WORKGROUP, _) => top.max(Level::Warp),
                    (SC_FUNCTION, _) if self.fixed.contains(var) => top,
                    _ => Level::Lane,
                }
            }
            (Op::Load, Info::Global { access, .. }) if access & (MEM_ACCESS_VOLATILE | MEM_ACCESS_MAKE_POINTER_VISIBLE) == 0 => top.max(Level::Warp),
            (Op::Read, Info::Read { kind, mode, .. }) => match kind {
                Kind::Scalar | Kind::WarpBlock | Kind::Constant => top.min(Level::Warp),
                Kind::Place if mode & READ_UNIFORM != 0 => top.min(Level::Warp),
                Kind::BoundedScalar if g.stage == EXEC_MODEL_GL_COMPUTE => top.min(Level::Warp),
                Kind::BoundedScalar | Kind::Invariant => top,
                _ => top.max(Level::Warp),
            },
            (Op::Tex | Op::ImageQuery, _) => top,
            (Op::ImageLoad, _) => top.max(Level::Warp),
            (Op::Ballot | Op::Any | Op::All | Op::Broadcast | Op::BroadcastFirst, _) => Level::Warp,
            (Op::BallotLsb | Op::BallotMsb, _) => top,
            (Op::BallotCount, Info::Group { how: GROUP_OPERATION_REDUCE, .. }) => top,
            (Op::Reduce, Info::Group { how: GROUP_OPERATION_REDUCE, .. }) => Level::Warp,
            (Op::QuadBroadcast, _) => top.min(Level::Quad),
            (Op::Shuffle | Op::ShuffleXor | Op::QuadSwap, _) if self.at(g, args[0], b) <= Level::Warp => self.at(g, args[0], b),
            _ => Level::Lane,
        };
        for k in 0..Val::from(inst.n) {
            self.raise(inst.out + k, level, changed);
        }
    }
}

fn nesting(g: &Graph, region: &[Node], inner: u32, up: &mut [u32]) {
    for node in region {
        match *node {
            Node::Block(_) => {}
            Node::If(i) => g.ifs[i as usize].arms.iter().for_each(|a| nesting(g, a, inner, up)),
            Node::Loop(l) => {
                up[l as usize] = inner;
                nesting(g, &g.loops[l as usize].body, l, up);
            }
        }
    }
}
