use super::*;
struct Arm {
    tag: u32,
    label: u32,
    weight: usize,
    payload: W,
}

struct Dispatch {
    tag: u32,
    step: u32,
    end: u32,
}
impl Dispatch {
    pub(super) fn emit(&self, k: &mut Library, arms: &[Arm], join: u32, depth: usize) {
        let n = arms.len();
        if n <= 4 {
            let invalid = k.alloc();
            let mut sw = vec![self.tag, invalid];
            for arm in arms {
                sw.extend([arm.tag, arm.label]);
            }
            k.emit(OP_SELECTION_MERGE, &[join, SELECTION_CONTROL_DONT_FLATTEN]);
            k.emit(OP_SWITCH, &sw);
            for arm in arms {
                k.body.extend_from_slice(&arm.payload);
                k.emit(OP_BRANCH, &[self.step]);
            }
            k.emit(OP_LABEL, &[invalid]);
            if let Some(c) = k.ring.as_ref().map(|r| r.controls) {
                k.emit(OP_STORE, &[c.state, c.done]);
                k.emit(OP_STORE, &[c.yielded, c.yes]);
            }
            k.emit(OP_STORE, &[k.pc, self.end]);
            k.emit(OP_BRANCH, &[join]);
            return;
        }

        let split = if depth < 11 {
            let total: usize = arms.iter().map(|a| a.weight).sum();
            let mut prefix = 0;
            (1..n)
                .min_by_key(|&i| {
                    prefix += arms[i - 1].weight;
                    ((2 * prefix).abs_diff(total), (2 * i).abs_diff(n))
                })
                .unwrap()
        } else {
            n / 2
        };
        let pivot = k.lit(arms[split].tag);
        let test = k.op(OP_U_LESS_THAN, k.boolean, &[self.tag, pivot]);

        let left = k.alloc();
        let right = k.alloc();
        k.emit(OP_SELECTION_MERGE, &[join, SELECTION_CONTROL_DONT_FLATTEN]);
        k.emit(OP_BRANCH_CONDITIONAL, &[test, left, right]);
        for (label, group) in [(left, &arms[..split]), (right, &arms[split..])] {
            let merge = k.alloc();
            k.emit(OP_LABEL, &[label]);
            self.emit(k, group, merge, depth + 1);
            k.emit(OP_LABEL, &[merge]);
            k.emit(OP_BRANCH, &[join]);
        }
    }
}
impl Library {
    pub(super) fn emit(&mut self, tag: u32, args: &[u32]) {
        put(&mut self.body, tag, args);
    }
    pub(super) fn lit(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.constants.get(&v) {
            return id;
        }
        let id = self.alloc();
        put(&mut self.types, OP_CONSTANT, &[self.ut, id, v]);
        self.constants.insert(v, id);
        id
    }
    fn addr(&mut self, sc: u32, ty: u32) -> u32 {
        let k = (OP_TYPE_POINTER, sc, ty);
        if let Some(&id) = self.decl.get(&k) {
            return id;
        }
        let id = self.alloc();
        put(&mut self.types, OP_TYPE_POINTER, &[id, sc, ty]);
        self.decl.insert(k, id);
        id
    }
    pub(super) fn op(&mut self, tag: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.alloc();
        self.body.push(((args.len() + 3) as u32) << 16 | tag);
        self.body.push(ty);
        self.body.push(id);
        self.body.extend_from_slice(args);
        id
    }
    fn half(&mut self, index: u32) -> u32 {
        let zero = self.lit(0);
        let word = self.lit(index);
        let ptr = self.addr(SC_PUSH_CONSTANT, self.ut);
        let p = self.op(OP_ACCESS_CHAIN, ptr, &[self.push, zero, word]);
        let x = self.op(OP_LOAD, self.ut, &[p]);
        self.op(OP_U_CONVERT, self.ul, &[x])
    }
    fn advance(&mut self, base: u32, index: u32) -> u32 {
        let shift = self.lit(4);
        let delta = self.op(OP_U_CONVERT, self.ul, &[index]);
        let scaled = self.op(OP_SHIFT_LEFT_LOGICAL, self.ul, &[delta, shift]);
        self.op(OP_I_ADD, self.ul, &[base, scaled])
    }
    pub(super) fn read(&mut self, base: u32, index: u32) -> u32 {
        let address = self.advance(base, index);
        let ptr = self.addr(SC_PHYSICAL_STORAGE_BUFFER, self.v4);
        let p = self.op(OP_CONVERT_U_TO_PTR, ptr, &[address]);
        self.op(OP_LOAD, self.v4, &[p, MEM_ACCESS_ALIGNED, 16])
    }
    pub(super) fn emit_all(&mut self) -> W {
        let (params, plan) = self.fold();
        assert!(self.regs < 1024 && self.programs.len() <= 2048);
        if self.v4 == 0 {
            self.v4 = self.alloc();
            put(&mut self.types, OP_TYPE_VECTOR, &[self.v4, self.ut, 4]);
        }
        for x in [
            self.ut,
            self.ul,
            self.boolean,
            self.ptr,
            self.push,
            self.scc,
            self.pc,
            self.ordinal,
        ] {
            assert_ne!(x, 0);
        }
        let size = self.lit(self.regs + 1);
        let a = self.alloc();
        put(&mut self.types, OP_TYPE_ARRAY, &[a, self.ut, size]);
        let ptr = self.addr(SC_FUNCTION, a);
        let bank = self.alloc();
        put(&mut self.vars, OP_VARIABLE, &[ptr, bank, SC_FUNCTION]);
        let valid = self.lit(self.programs.len() as u32);
        let cmp = self.op(OP_U_LESS_THAN, self.boolean, &[self.ordinal, valid]);
        let begin = self.alloc();
        let abort = self.alloc();
        self.emit(OP_SELECTION_MERGE, &[begin, 0]);
        self.emit(OP_BRANCH_CONDITIONAL, &[cmp, begin, abort]);
        self.emit(OP_LABEL, &[abort]);
        self.emit(OP_RETURN, &[]);
        self.emit(OP_LABEL, &[begin]);
        let init: HashSet<u32> = rows(&self.prefix)
            .filter(|i| op(i) == OP_STORE)
            .map(|i| i[1])
            .collect();
        let values: Vec<_> = rows(&self.vars)
            .filter_map(|i| Some((i[2], *self.initial.get(&i[2])?, i.get(4).copied())))
            .collect();
        for (id, n, default) in values {
            let v = if init.contains(&id) {
                self.op(OP_LOAD, self.ut, &[id])
            } else if let Some(x) = default {
                x
            } else {
                continue;
            };
            let slot = self.lit(n);
            let ptr = self.op(OP_ACCESS_CHAIN, self.ptr, &[bank, slot]);
            self.emit(OP_STORE, &[ptr, v]);
        }
        let (low, high) = self.interface.address();
        let lo = self.half(low);
        let hi = self.half(high);
        let s32 = self.lit(32);
        let upper = self.op(OP_SHIFT_LEFT_LOGICAL, self.ul, &[hi, s32]);
        let base = self.op(OP_BITWISE_OR, self.ul, &[lo, upper]);
        let token = self.read(base, self.ordinal);
        let start = self.op(OP_COMPOSITE_EXTRACT, self.ut, &[token, 0]);
        let count = self.op(OP_COMPOSITE_EXTRACT, self.ut, &[token, 1]);
        let base = self.advance(base, start);
        let [header, test, after, step, exit] = if self.ring.is_some() {
            [0, 0, self.alloc(), 0, 0]
        } else {
            std::array::from_fn(|_| self.alloc())
        };
        self.alloc();
        let zero = self.lit(0);
        let one = self.lit(1);
        let mask = self.lit(4095);
        let ten = self.lit(10);
        let end = self.lit(u32::MAX);
        let (pc, step, guarded) = if let Some(ring) = &self.ring {
            self.body.extend_from_slice(&ring.head);
            let c = ring.controls;
            let valid = self.op(OP_U_LESS_THAN, self.boolean, &[c.pc, count]);
            (c.pc, c.resume, Some(valid))
        } else {
            self.emit(OP_STORE, &[self.pc, zero]);
            self.emit(OP_BRANCH, &[header]);
            self.emit(OP_LABEL, &[header]);
            let pc = self.op(OP_LOAD, self.ut, &[self.pc]);
            let keep = self.op(OP_U_LESS_THAN, self.boolean, &[pc, count]);
            self.emit(OP_LOOP_MERGE, &[exit, step, 0]);
            self.emit(OP_BRANCH_CONDITIONAL, &[keep, test, exit]);
            self.emit(OP_LABEL, &[test]);
            (pc, step, None)
        };
        let index = if let Some(ok) = guarded {
            self.op(OP_SELECT, self.ut, &[ok, pc, zero])
        } else {
            pc
        };
        let record = self.read(base, index);
        let word = self.op(OP_COMPOSITE_EXTRACT, self.ut, &[record, 0]);
        let code = self.op(OP_BITWISE_AND, self.ut, &[word, mask]);
        let tag = if let Some(ok) = guarded {
            self.op(OP_SELECT, self.ut, &[ok, code, zero])
        } else {
            code
        };
        let next = self.op(OP_I_ADD, self.ut, &[pc, one]);
        self.select_packet(
            &plan,
            tag,
            pack::PacketPath {
                bank,
                base,
                pc,
                first: record,
                step,
            },
        );
        let micro = std::mem::take(&mut self.micro);
        let labels: Vec<_> = (0..micro.len()).map(|_| self.alloc()).collect();
        let shared = (0..2)
            .map(|j| {
                let bit = self.lit(if j == 0 { 12 } else { 22 });
                let reg = self.op(OP_BITFIELD_U_EXTRACT, self.ut, &[word, bit, ten]);
                self.op(OP_ACCESS_CHAIN, self.ptr, &[bank, reg])
            })
            .collect::<Vec<_>>();
        self.emit(OP_STORE, &[self.pc, next]);
        let mut arms = Vec::with_capacity(micro.len());
        for (((shape, n, len), lab), fields) in micro.iter().zip(labels).zip(&params) {
            let start = self.body.len();
            self.emit(OP_LABEL, &[lab]);
            let mut bindings = shared[..(*n).min(shared.len())].to_vec();
            let mut last = (0, word);
            let mut rec = record;
            for i in shared.len()..*n {
                let k = (i + 1) / 3;
                let bit = self.lit((((i + 1) % 3) * 10) as u32);
                if k != last.0 {
                    if k % 4 == 0 {
                        let inc = self.lit((k / 4) as u32);
                        let idx = self.op(OP_I_ADD, self.ut, &[pc, inc]);
                        rec = self.read(base, idx);
                    }
                    last = (
                        k,
                        self.op(OP_COMPOSITE_EXTRACT, self.ut, &[rec, (k % 4) as u32]),
                    );
                }
                let reg = self.op(OP_BITFIELD_U_EXTRACT, self.ut, &[last.1, bit, ten]);
                bindings.push(self.op(OP_ACCESS_CHAIN, self.ptr, &[bank, reg]));
            }
            for (num, &ty) in fields.iter().enumerate() {
                let raw = self.op(OP_COMPOSITE_EXTRACT, self.ut, &[record, 3 - num as u32]);
                let field = if ty == self.ut {
                    raw
                } else {
                    self.op(OP_BITCAST, ty, &[raw])
                };
                bindings.push(field);
            }
            let (code, ids) = self.shape(shape, lab, &bindings);
            self.body.extend_from_slice(&code);
            let target = match shape.exit {
                1 => self.op(OP_COMPOSITE_EXTRACT, self.ut, &[record, 1]),
                2 => {
                    let left = self.op(OP_COMPOSITE_EXTRACT, self.ut, &[record, 1]);
                    let right = self.op(OP_COMPOSITE_EXTRACT, self.ut, &[record, 2]);
                    let cond = ids[(shape.cond - LOCAL) as usize];
                    self.op(OP_SELECT, self.ut, &[cond, left, right])
                }
                _ if *len > 1 => {
                    let delta = self.lit(*len);
                    self.op(OP_I_ADD, self.ut, &[pc, delta])
                }
                _ => next,
            };
            if target != next {
                self.emit(OP_STORE, &[self.pc, target]);
            }
            arms.push(Arm {
                tag: arms.len() as u32 + 1,
                label: lab,
                weight: plan.weights[arms.len()],
                payload: self.body.split_off(start),
            });
        }
        Dispatch { tag, step, end }.emit(self, &arms, after, 0);
        self.emit(OP_LABEL, &[after]);
        self.emit(OP_BRANCH, &[step]);
        if let Some(ring) = &self.ring {
            self.body.extend_from_slice(&ring.tail);
        } else {
            self.emit(OP_LABEL, &[step]);
            self.emit(OP_BRANCH, &[header]);
            self.emit(OP_LABEL, &[exit]);
            self.emit(OP_RETURN, &[]);
        }
        self.emit(OP_FUNCTION_END, &[]);
        self.header[3] = self.high + 1;
        [
            &self.header,
            &self.front,
            &self.imports,
            &self.mem,
            &self.entry,
            &self.mode,
            &self.attributes,
            &self.types,
            &self.helpers,
            &self.fun,
            &self.vars,
            &self.pre,
            &self.prefix,
            &self.body,
        ]
        .into_iter()
        .flat_map(|s| s.iter().copied())
        .collect()
    }
}
