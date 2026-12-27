use super::{Instruction, LoweringCtx, NULL, Operand, RegKey, SpirvError};
use crate::spirv::mask_views::{Bit, Form, MaskOp, Split};
use crate::spirv::ops::*;

impl LoweringCtx<'_> {
    #[inline]
    pub(crate) fn lane_masks(&self) -> bool {
        self.mask_views.is_some()
    }

    pub(super) fn mask_op_at(&self, offset: usize) -> MaskOp {
        self.mask_views.as_ref().and_then(|v| v.op(offset)).unwrap_or_default()
    }

    fn mask_var(&mut self, code: u8) -> u32 {
        let at = usize::from(code & 0x7f);
        if let Some(var) = self.mask_vars[at] {
            return var;
        }
        let flag = self.b.ty_bool();
        let start = self.b.const_bool(false);
        let var = self.b.register(flag, Some(start));
        self.mask_vars[at] = Some(var);
        var
    }

    pub(crate) fn read_mask(&mut self, code: u8) -> u32 {
        let key = RegKey::M(code & 0x7f);
        if let Some(&bit) = self.cache.get(&key) {
            return bit;
        }
        let var = self.mask_var(code);
        let flag = self.b.ty_bool();
        let bit = self.b.read_register(flag, var);
        self.cache.insert(key, bit);
        bit
    }

    pub(crate) fn write_mask(&mut self, code: u8, bit: u32) {
        let code = code & 0x7f;
        self.track_written(|w| w.set_mask(code));
        let var = self.mask_var(code);
        self.b.write_register(var, bit);
        self.cache.insert(RegKey::M(code), bit);
        if code == 126 {
            self.cache.remove(&RegKey::S(126));
            self.cache.remove(&RegKey::S(127));
            self.track_written(|w| {
                w.set_sgpr(126);
                w.set_sgpr(127);
            });
        }
    }

    pub(crate) fn mask_words(&mut self, bit: u32) -> (u32, u32) {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let word = self.b.ty_u32();
        let vector = self.b.ty_uvec4();
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let ballot = self.b.emit_res(OP_GROUP_NON_UNIFORM_BALLOT, vector, &[scope, bit]);
        let low = self.b.composite_extract(word, ballot, 0);
        (low, self.b.const_u32(0))
    }

    pub(crate) fn exec_word(&mut self, code: u8) -> u32 {
        let key = RegKey::S(code);
        if let Some(&word) = self.cache.get(&key) {
            return word;
        }
        let bit = self.exec_bit();
        let (low, high) = self.mask_words(bit);
        self.cache.insert(RegKey::S(126), low);
        self.cache.insert(RegKey::S(127), high);
        if code == 126 { low } else { high }
    }

    pub(crate) fn exec_bit(&mut self) -> u32 {
        self.read_mask(126)
    }

    pub(crate) fn some_lane(&mut self, bit: u32) -> u32 {
        let yes = self.b.const_bool(true);
        let no = self.b.const_bool(false);
        if bit == yes || bit == no {
            return bit;
        }
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
        let flag = self.b.ty_bool();
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        self.b.emit_res(OP_GROUP_NON_UNIFORM_ANY, flag, &[scope, bit])
    }

    pub(super) fn no_lane(&mut self, code: u8) -> u32 {
        let bit = self.read_mask(code);
        let any = self.some_lane(bit);
        self.flag_logic("not", any, any)
    }

    pub(super) fn split_test(&mut self, split: &Split) -> u32 {
        let end = crate::spirv::thread_masks::block_end(self.last_block.unwrap_or(0));
        match self.thread_masks.as_ref().and_then(|t| t.known(end, split.test)) {
            Some(value) => self.b.const_bool(value),
            None => self.read_base(split.test),
        }
    }

    pub(super) fn split_here(&self) -> Option<Split> {
        self.mask_views.as_ref().zip(self.last_block).and_then(|(v, b)| v.split(b)).cloned()
    }

    fn read_base(&mut self, base: usize) -> u32 {
        if base < 128 {
            return self.read_mask(base as u8);
        }
        let Some((reg, lane)) = self.mask_views.as_ref().and_then(|v| v.slot(base)) else {
            return self.b.const_bool(false);
        };
        let flag = self.b.ty_bool();
        let var = self.mask_slot(reg, lane);
        self.b.read_register(flag, var)
    }

    pub(super) fn write_base(&mut self, base: usize, bit: u32) {
        if base < 128 {
            self.write_mask(base as u8, bit);
        } else if let Some((reg, lane)) = self.mask_views.as_ref().and_then(|v| v.slot(base)) {
            let var = self.mask_slot(reg, lane);
            self.b.write_register(var, bit);
        }
    }

    pub(super) fn fix_masks(&mut self, fixes: &[(usize, Bit)], going: u32) {
        let mut ready = Vec::with_capacity(fixes.len());
        for &(base, bit) in fixes {
            let old = self.read_base(base);
            let new = match bit {
                Bit::Clear => self.b.const_bool(false),
                Bit::Set => self.b.const_bool(true),
                Bit::Is(other) => self.read_base(other),
                Bit::Any => old,
            };
            let flag = self.b.ty_bool();
            ready.push((base, self.b.select(flag, going, new, old)));
        }
        for (base, value) in ready {
            self.write_base(base, value);
        }
    }

    pub(crate) fn known_mask(&mut self, code: u8) -> u32 {
        let known = self.thread_masks.as_ref().zip(self.cursor).and_then(|(t, at)| t.known(at, usize::from(code)));
        match known {
            Some(value) => self.b.const_bool(value),
            None => self.read_mask(code),
        }
    }

    pub(super) fn tests_lanes(&self) -> bool {
        self.mask_views.as_ref().zip(self.last_block).is_some_and(|(v, b)| v.tests_lanes(b))
    }

    pub(crate) fn mask_from_words(&mut self, low: u32, high: u32) -> u32 {
        match self.b.const_u32_val(low) {
            Some(0) => self.b.const_bool(false),
            Some(u32::MAX) => self.b.const_bool(true),
            _ => self.lane_bit_from_mask(low, high),
        }
    }

    fn mask_source(&mut self, op: &Operand, part: usize) -> u32 {
        match *op {
            Operand::Scalar { code: NULL, .. } | Operand::Const(128) | Operand::Literal(0) => self.b.const_bool(false),
            Operand::Scalar { code, .. } if usize::from(code) + part == 126 => self.exec_active(),
            Operand::Scalar { code, .. } => self.known_mask(code + part as u8),
            Operand::Const(193) => self.b.const_bool(true),
            Operand::Literal(u32::MAX) => self.b.const_bool(part == 0),
            _ => {
                let low = self.read_op_u32(op);
                let high = self.b.const_u32(0);
                self.mask_from_words(low, high)
            }
        }
    }

    pub(super) fn flag_logic(&mut self, op: &str, a: u32, b: u32) -> u32 {
        let flag = self.b.ty_bool();
        let yes = self.b.const_bool(true);
        let no = self.b.const_bool(false);
        let not = |ctx: &mut Self, x: u32| {
            if x == yes {
                no
            } else if x == no {
                yes
            } else {
                ctx.b.emit_res(OP_LOGICAL_NOT, flag, &[x])
            }
        };
        let and = |ctx: &mut Self, a: u32, b: u32| match (a, b) {
            _ if a == no || b == no => no,
            _ if a == yes || a == b => b,
            _ if b == yes => a,
            _ => ctx.b.emit_res(OP_LOGICAL_AND, flag, &[a, b]),
        };
        let or = |ctx: &mut Self, a: u32, b: u32| match (a, b) {
            _ if a == yes || b == yes => yes,
            _ if a == no || a == b => b,
            _ if b == no => a,
            _ => ctx.b.emit_res(OP_LOGICAL_OR, flag, &[a, b]),
        };
        match op {
            "mov" => a,
            "not" => not(self, a),
            "and" => and(self, a, b),
            "or" => or(self, a, b),
            "andn2" => {
                let b = not(self, b);
                and(self, a, b)
            }
            "andn1" => {
                let a = not(self, a);
                and(self, a, b)
            }
            "orn2" => {
                let b = not(self, b);
                or(self, a, b)
            }
            "orn1" => {
                let a = not(self, a);
                or(self, a, b)
            }
            "nand" => {
                let both = and(self, a, b);
                not(self, both)
            }
            "nor" => {
                let either = or(self, a, b);
                not(self, either)
            }
            _ => {
                let same = op == "xnor";
                match (a, b) {
                    _ if a == yes || a == no => {
                        if (a == yes) == same { b } else { not(self, b) }
                    }
                    _ if b == yes || b == no => {
                        if (b == yes) == same { a } else { not(self, a) }
                    }
                    _ => self.b.emit_res(if same { OP_LOGICAL_EQUAL } else { OP_LOGICAL_NOT_EQUAL }, flag, &[a, b]),
                }
            }
        }
    }

    pub(super) fn quad_any(&mut self, bit: u32) -> u32 {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_QUAD);
        let flag = self.b.ty_bool();
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let mut any = bit;
        for direction in 0..2 {
            let direction = self.b.const_u32(direction);
            let other = self.b.emit_res(OP_GROUP_NON_UNIFORM_QUAD_SWAP, flag, &[scope, any, direction]);
            any = self.b.emit_res(OP_LOGICAL_OR, flag, &[any, other]);
        }
        any
    }

    fn put_mask(&mut self, code: u8, bit: u32, lane: bool, word: bool) -> Option<u32> {
        if code == NULL || code > 127 {
            return None;
        }
        if lane || code == 126 {
            self.write_mask(code, bit);
        }
        if !word || code == 126 {
            return None;
        }
        let (low, high) = self.mask_words(bit);
        self.write_sgpr(code, low);
        if self.wave64 {
            self.write_sgpr(code.saturating_add(1), high);
        }
        Some(low)
    }

    pub(crate) fn define_mask(&mut self, code: u8, bit: u32) {
        let op = self.mask_op_at(self.at as usize);
        self.put_mask(code, bit, op.lane != [false; 2], op.word != [false; 2]);
    }

    pub(crate) fn lower_mask_op(
        &mut self,
        inst: &Instruction,
        name: &str,
        dst: Option<Operand>,
        src: &[Operand],
    ) -> Result<bool, SpirvError> {
        let Some(op) = self.mask_views.as_ref().and_then(|v| v.op(inst.offset)) else {
            return Ok(false);
        };
        let Some(Operand::Scalar { code, .. }) = dst else { return Ok(false) };
        let wide = name.ends_with("_b64");
        let base = name[2..name.len() - 4].to_owned();
        let parts = if wide && !self.wave64 { 2 } else { 1 };
        let splits = base == "mov";
        let word = op.form[..parts].contains(&Form::Word);
        if word && (!splits || op.form[..parts] == [Form::Word; 2][..parts]) {
            return Ok(false);
        }
        if let Some((logic, saves)) = base.strip_suffix("_saveexec").map(|l| (l, true))
            .or_else(|| base.strip_suffix("_wrexec").map(|l| (l, false)))
        {
            let old = self.exec_active();
            let mask = self.mask_source(&src[0], 0);
            let next = self.flag_logic(logic, mask, old);
            if code != 126 {
                self.put_mask(code, if saves { old } else { next }, op.lane[0], op.word[0]);
            }
            self.write_mask(126, next);
            if op.scc {
                let any = self.some_lane(next);
                self.write_scc(any);
            }
            return Ok(true);
        }
        let mut results = Vec::with_capacity(2);
        for part in 0..parts {
            if splits && op.form[part] == Form::Word {
                results.push(None);
                continue;
            }
            let a = self.mask_source(&src[0], part);
            let bit = match base.as_str() {
                "cselect" | "cmov" => {
                    let b = match src.get(1) {
                        Some(other) => self.mask_source(other, part),
                        None => self.read_mask(code + part as u8),
                    };
                    let scc = self.read_scc();
                    let yes = self.b.const_bool(true);
                    let no = self.b.const_bool(false);
                    let flag = self.b.ty_bool();
                    match (a, b) {
                        _ if a == b => a,
                        _ if a == yes && b == no => scc,
                        _ if a == no && b == yes => self.b.emit_res(OP_LOGICAL_NOT, flag, &[scc]),
                        _ => self.b.select(flag, scc, a, b),
                    }
                }
                "wqm" => self.quad_any(a),
                logic => {
                    let b = match src.get(1) {
                        Some(other) => self.mask_source(other, part),
                        None => a,
                    };
                    self.flag_logic(logic, a, b)
                }
            };
            results.push(Some(bit));
        }
        let mut words = [None; 2];
        for part in 0..parts {
            if splits && op.form[part] != Form::Lane && (op.form[part] == Form::Word || op.word[part]) {
                words[part] = Some([0, 1].map(|k| self.mask_part_word(&src[0], part + k)));
            }
        }
        let mut free = false;
        let mut low = None;
        for part in 0..parts {
            let target = code + part as u8;
            if let Some([word, high]) = words[part] {
                self.write_sgpr(target, word);
                if self.wave64 {
                    self.write_sgpr(target + 1, high);
                }
            }
            let Some(bit) = results[part] else { continue };
            if op.form[part] == Form::Free {
                if op.lane[part] {
                    self.put_mask(target, bit, true, false);
                }
                free |= !splits && op.word[part] || op.scc;
            } else {
                low = self.put_mask(target, bit, op.lane[part], op.word[part]).or(low);
            }
        }
        if free {
            return Ok(false);
        }
        if op.scc {
            let flag = self.b.ty_bool();
            let any = match (parts, low) {
                (1, Some(low)) => {
                    let zero = self.b.const_u32(0);
                    self.b.emit_res(OP_I_NOT_EQUAL, flag, &[low, zero])
                }
                _ => {
                    let bits: Vec<u32> = results.into_iter().flatten().collect();
                    let either = bits.into_iter().reduce(|a, b| self.flag_logic("or", a, b));
                    let either = either.unwrap_or_else(|| self.b.const_bool(false));
                    self.some_lane(either)
                }
            };
            self.write_scc(any);
        }
        Ok(true)
    }

    fn mask_part_word(&mut self, op: &Operand, part: usize) -> u32 {
        match *op {
            Operand::Scalar { code, dwords } if part < usize::from(dwords) => self.read_sgpr(code + part as u8),
            Operand::Scalar { .. } => self.b.const_u32(0),
            Operand::Literal(value) => self.b.const_u32(if part == 0 { value } else { 0 }),
            Operand::Const(c) => match crate::gfx10::inline(c, 64) {
                Some(value) => self.b.const_u32(value.checked_shr(32 * part as u32).unwrap_or(0) as u32),
                None if part == 0 => self.read_op_u32(op),
                None => self.b.const_u32(0),
            },
            _ => self.b.const_u32(0),
        }
    }

    pub(super) fn rebuild_masks(&mut self, offset: usize) {
        let Some(views) = self.mask_views.clone() else { return };
        for &base in views.rebuilt(offset) {
            if self.thread_masks.as_ref().is_some_and(|t| t.unused(offset, usize::from(base))) {
                continue;
            }
            self.rebuild_mask(base);
        }
    }

    fn rebuild_mask(&mut self, base: u8) {
        let low = self.read_sgpr(base);
        let high = if self.wave64 { self.read_sgpr(base + 1) } else { self.b.const_u32(0) };
        let bit = self.mask_from_words(low, high);
        self.write_mask(base, bit);
    }

    pub(super) fn start_masks(&mut self) {
        let Some(views) = self.mask_views.clone() else { return };
        for &base in views.at_start() {
            self.rebuild_mask(base);
        }
    }

    pub(super) fn mask_slot(&mut self, reg: u8, lane: u8) -> u32 {
        if let Some(&var) = self.mask_slots.get(&(reg, lane)) {
            return var;
        }
        let flag = self.b.ty_bool();
        let start = self.b.const_bool(false);
        let var = self.b.register(flag, Some(start));
        self.mask_slots.insert((reg, lane), var);
        var
    }

    pub(crate) fn save_lane(&mut self, slot: (u8, u8), value: &Operand) {
        let op = self.mask_op_at(self.at as usize);
        let var = self.lane_slot(slot.0, slot.1);
        let mask = self.mask_slot(slot.0, slot.1);
        match op.form[0] {
            Form::Word => {
                let word = self.read_op_u32(value);
                self.b.store(var, word);
                if op.lane[0] {
                    let none = self.b.const_u32(0);
                    let bit = self.mask_from_words(word, none);
                    self.b.write_register(mask, bit);
                }
            }
            form => {
                if op.lane[0] || form == Form::Lane {
                    let bit = self.mask_source(value, 0);
                    self.b.write_register(mask, bit);
                    if op.word[0] && form == Form::Lane {
                        let (word, _) = self.mask_words(bit);
                        self.b.store(var, word);
                    }
                }
                if op.word[0] && form == Form::Free {
                    let word = self.read_op_u32(value);
                    self.b.store(var, word);
                }
            }
        }
    }

    pub(crate) fn load_lane(&mut self, slot: (u8, u8), code: u8) {
        let op = self.mask_op_at(self.at as usize);
        let word_ty = self.b.ty_u32();
        if op.form[0] == Form::Word || op.form[0] == Form::Free && op.word[0] {
            let var = self.lane_slot(slot.0, slot.1);
            let word = self.b.load(word_ty, var);
            self.write_sgpr(code, word);
            if op.form[0] == Form::Word {
                return;
            }
        }
        if op.lane[0] || op.word[0] || code == 126 {
            let flag = self.b.ty_bool();
            let var = self.mask_slot(slot.0, slot.1);
            let bit = self.b.read_register(flag, var);
            self.put_mask(code, bit, op.lane[0], op.word[0] && op.form[0] == Form::Lane);
        }
    }
}
