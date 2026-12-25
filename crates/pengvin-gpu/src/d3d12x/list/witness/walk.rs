use pengvin_shader::gfx10::{Encoding, Fields, NULL, Operand, decode};

const VCC: u8 = 106;
const EXEC: u8 = 126;
const REACH: u64 = 256 << 20;
const STEPS: u32 = 1 << 16;
const TURNS: u8 = 48;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(in crate::d3d12x) enum Usage {
    Table = 0,
    Constant = 1,
    ConstantBuffer = 2,
    BufferRead = 3,
    BufferWrite = 4,
    BufferAtomic = 5,
    ImageRead = 6,
    ImageWrite = 7,
    ImageAtomic = 8,
    Tree = 9,
    PointerRead = 10,
    PointerWrite = 11,
    PointerAtomic = 12,
    Index = 13,
    Arguments = 14,
    Count = 15,
    Color = 16,
    Depth = 17,
    CopySource = 18,
    CopyTarget = 19,
    Fill = 20,
    Clear = 21,
    Marker = 22,
    Wait = 23,
    Barrier = 24,
    Scratch = 25,
    Vertices = 26,
}

pub(in crate::d3d12x) const USAGES: [&str; 27] = [
    "table", "constant", "constant buffer", "buffer read", "buffer write", "buffer atomic", "image read", "image write", "image atomic",
    "ray structure", "pointer read", "pointer write", "pointer atomic", "index", "arguments", "count", "color", "depth", "copy source",
    "copy target", "fill", "clear", "marker", "wait", "barrier", "scratch", "vertices",
];

#[derive(Clone, Copy, Debug)]
pub(in crate::d3d12x) struct Seen<'a> {
    pub usage: Usage,
    pub known: bool,
    pub at: u64,
    pub bytes: u64,
    pub from: u32,
    pub words: &'a [u32],
}

struct Step {
    at: u32,
    next: u32,
    name: &'static str,
    fields: Fields,
}

pub(in crate::d3d12x) struct Walk {
    steps: Box<[Step]>,
}

#[derive(Clone)]
struct State {
    s: [u32; 128],
    known: u128,
    scc: Option<bool>,
}

fn inline(code: u8, wide: bool) -> Option<u64> {
    const FLOATS: [f64; 8] = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
    let whole = |n: i64| if wide { n as u64 } else { u64::from(n as u32) };
    Some(match code {
        128..=192 => whole(i64::from(code) - 128),
        193..=208 => whole(192 - i64::from(code)),
        240..=247 if wide => FLOATS[usize::from(code - 240)].to_bits(),
        240..=247 => u64::from((FLOATS[usize::from(code - 240)] as f32).to_bits()),
        248 if wide => 0x3fc4_5f30_6dc9_c882,
        248 => 0x3e22_f983,
        _ => return None,
    })
}

impl State {
    fn new(user: &[(u8, u32)]) -> Self {
        let mut state = Self { s: [0; 128], known: 0, scc: None };
        for &(code, value) in user {
            state.set(code, Some(value));
        }
        state
    }

    fn get(&self, code: u8) -> Option<u32> {
        match code {
            NULL => Some(0),
            0..128 => (self.known >> code & 1 != 0).then(|| self.s[usize::from(code)]),
            _ => None,
        }
    }

    fn set(&mut self, code: u8, value: Option<u32>) {
        if code >= 128 || code == NULL {
            return;
        }
        match value {
            Some(value) => {
                self.s[usize::from(code)] = value;
                self.known |= 1 << code;
            }
            None => self.known &= !(1 << code),
        }
    }

    fn put(&mut self, code: u8, value: Option<u64>, wide: bool) {
        self.set(code, value.map(|v| v as u32));
        if wide {
            self.set(code.saturating_add(1), value.map(|v| (v >> 32) as u32));
        }
    }

    fn forget(&mut self, operand: Option<Operand>) {
        if let Some(Operand::Scalar { code, dwords }) = operand {
            (0..dwords).for_each(|k| self.set(code.saturating_add(k), None));
        }
    }

    fn pair(&self, code: u8) -> Option<u64> {
        Some(u64::from(self.get(code)?) | u64::from(self.get(code.checked_add(1)?)?) << 32)
    }

    fn words<const N: usize>(&self, code: u8, dwords: u8) -> ([u32; N], bool) {
        let mut out = [0; N];
        let mut whole = true;
        for (k, word) in out.iter_mut().enumerate().take(usize::from(dwords)) {
            match self.get(code.saturating_add(k as u8)) {
                Some(value) => *word = value,
                None => whole = false,
            }
        }
        (out, whole)
    }

    fn value(&self, operand: Option<&Operand>, wide: bool, signed: bool) -> Option<u64> {
        match *operand? {
            Operand::Scalar { code, dwords } if wide && dwords >= 2 => self.pair(code),
            Operand::Scalar { code, .. } => self.get(code).map(u64::from),
            Operand::Literal(x) if wide && signed => Some(i64::from(x as i32) as u64),
            Operand::Literal(x) => Some(u64::from(x)),
            Operand::Const(253) => self.scc.map(u64::from),
            Operand::Const(code) => inline(code, wide),
            _ => None,
        }
    }

    fn compared(op: &str, order: std::cmp::Ordering) -> Option<bool> {
        Some(match op {
            "eq" => order.is_eq(),
            "lg" => order.is_ne(),
            "gt" => order.is_gt(),
            "ge" => order.is_ge(),
            "lt" => order.is_lt(),
            "le" => order.is_le(),
            _ => return None,
        })
    }

    fn immediate(&mut self, name: &str, dst: Option<Operand>, src: &[Operand], imm: u16) {
        let signed = i32::from(imm as i16) as u32;
        let code = match dst {
            Some(Operand::Scalar { code, .. }) => code,
            _ => NULL,
        };
        if let Some((op, kind)) = name.strip_prefix("s_cmpk_").and_then(|rest| rest.rsplit_once('_')) {
            self.scc = self.value(src.first(), false, false).and_then(|x| {
                let x = x as u32;
                Self::compared(op, if kind == "i32" { (x as i32).cmp(&(signed as i32)) } else { x.cmp(&u32::from(imm)) })
            });
            return;
        }
        match name {
            "s_movk_i32" => self.set(code, Some(signed)),
            "s_cmovk_i32" => match self.scc {
                Some(true) => self.set(code, Some(signed)),
                Some(false) => {}
                None => self.set(code, None),
            },
            "s_addk_i32" => {
                let sum = self.get(code).map(|old| (old as i32).overflowing_add(signed as i32));
                self.set(code, sum.map(|(r, _)| r as u32));
                self.scc = sum.map(|(_, over)| over);
            }
            "s_mulk_i32" => {
                let product = self.get(code).map(|old| old.wrapping_mul(signed));
                self.set(code, product);
            }
            _ => self.forget(dst),
        }
    }

    fn scalar(&mut self, name: &str, dst: Option<Operand>, src: &[Operand], imm: Option<u16>) {
        if let Some(imm) = imm {
            return self.immediate(name, dst, src, imm);
        }
        let code = match dst {
            Some(Operand::Scalar { code, .. }) => code,
            _ => NULL,
        };
        if name.contains("saveexec") || name.contains("wrexec") {
            self.forget(dst);
            self.put(EXEC, None, true);
            self.scc = None;
            return;
        }
        let wide = name.ends_with("64");
        let signed = name.ends_with("i64");
        let bits: u32 = if wide { 64 } else { 32 };
        let mask = u64::MAX >> (64 - bits);
        let (a, b) = (self.value(src.first(), wide, signed), self.value(src.get(1), wide, signed));
        let both = a.zip(b);
        let small = b.map(|b| b as u32 & (bits - 1));
        let sext = |v: u64| if wide { v as i64 } else { i64::from(v as u32 as i32) };
        if let Some((op, kind)) = name.strip_prefix("s_cmp_").and_then(|rest| rest.rsplit_once('_')) {
            self.scc = both.and_then(|(a, b)| {
                Self::compared(op, if kind == "i32" { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) })
            });
            return;
        }
        let stem = name.strip_prefix("s_").and_then(|n| n.strip_suffix(if wide { "_b64" } else { "_b32" })).unwrap_or("");
        let logic = match stem {
            "and" => Some(if a == Some(0) || b == Some(0) { Some(0) } else { both.map(|(a, b)| a & b) }),
            "or" => Some(both.map(|(a, b)| a | b)),
            "xor" => Some(both.map(|(a, b)| a ^ b)),
            "andn2" => Some(both.map(|(a, b)| a & !b)),
            "orn2" => Some(both.map(|(a, b)| a | !b)),
            "nand" => Some(both.map(|(a, b)| !(a & b))),
            "nor" => Some(both.map(|(a, b)| !(a | b))),
            "xnor" => Some(both.map(|(a, b)| !(a ^ b))),
            "not" => Some(a.map(|a| !a)),
            _ => None,
        };
        if let Some(result) = logic {
            let result = result.map(|r| r & mask);
            self.put(code, result, wide);
            self.scc = result.map(|r| r != 0);
            return;
        }
        let tested = |state: &mut Self, result: Option<u64>, wide: bool| {
            state.put(code, result, wide);
            state.scc = result.map(|r| r != 0);
        };
        match name {
            "s_mov_b32" | "s_mov_b64" => self.put(code, a, wide),
            "s_cmov_b32" | "s_cmov_b64" => match self.scc {
                Some(true) => self.put(code, a, wide),
                Some(false) => {}
                None => self.put(code, None, wide),
            },
            "s_cselect_b32" | "s_cselect_b64" => {
                let picked = match self.scc {
                    Some(true) => a,
                    Some(false) => b,
                    None => both.filter(|(a, b)| a == b).map(|(a, _)| a),
                };
                self.put(code, picked, wide);
            }
            "s_brev_b32" | "s_brev_b64" => self.put(code, a.map(|a| a.reverse_bits() >> (64 - bits)), wide),
            "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => tested(self, a.map(|a| a.count_ones().into()), false),
            "s_ff1_i32_b32" | "s_ff1_i32_b64" => self.put(code, a.map(|a| if a == 0 { u64::from(u32::MAX) } else { a.trailing_zeros().into() }), false),
            "s_flbit_i32_b32" | "s_flbit_i32_b64" => {
                self.put(code, a.map(|a| if a == 0 { u64::from(u32::MAX) } else { (a.leading_zeros() - (64 - bits)).into() }), false);
            }
            "s_sext_i32_i8" => self.put(code, a.map(|a| i32::from(a as u8 as i8) as u32 as u64), false),
            "s_sext_i32_i16" => self.put(code, a.map(|a| i32::from(a as u16 as i16) as u32 as u64), false),
            "s_abs_i32" => tested(self, a.map(|a| u64::from((a as i32).wrapping_abs() as u32)), false),
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let old = self.get(code).zip(a);
                let result = old.map(|(old, a)| if name == "s_bitset0_b32" { old & !(1 << (a & 31)) } else { old | 1 << (a & 31) });
                self.set(code, result);
            }
            "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" => {
                let result = both.map(|(a, b)| {
                    let (a, b) = (a as u32, b as u32);
                    match name {
                        "s_add_u32" => a.overflowing_add(b),
                        "s_sub_u32" => a.overflowing_sub(b),
                        "s_add_i32" => (a.wrapping_add(b), (a as i32).checked_add(b as i32).is_none()),
                        _ => (a.wrapping_sub(b), (a as i32).checked_sub(b as i32).is_none()),
                    }
                });
                self.set(code, result.map(|(r, _)| r));
                self.scc = result.map(|(_, carry)| carry);
            }
            "s_addc_u32" | "s_subb_u32" => {
                let result = both.zip(self.scc).map(|((a, b), carry)| {
                    let (a, b, carry) = (a as i64, b as i64, i64::from(carry));
                    if name == "s_addc_u32" { a + b + carry } else { a - b - carry }
                });
                self.set(code, result.map(|r| r as u32));
                self.scc = result.map(|r| r >> 32 != 0);
            }
            "s_min_i32" | "s_min_u32" | "s_max_i32" | "s_max_u32" => {
                let result = both.map(|(a, b)| {
                    let (x, y) = (a as u32, b as u32);
                    let first = match name {
                        "s_min_i32" => (x as i32) < (y as i32),
                        "s_min_u32" => x < y,
                        "s_max_i32" => (x as i32) > (y as i32),
                        _ => x > y,
                    };
                    (if first { x } else { y }, first)
                });
                self.set(code, result.map(|(r, _)| r));
                self.scc = result.map(|(_, first)| first);
            }
            "s_lshl_b32" | "s_lshl_b64" => tested(self, a.zip(small).map(|(a, n)| a << n & mask), wide),
            "s_lshr_b32" | "s_lshr_b64" => tested(self, a.zip(small).map(|(a, n)| a >> n), wide),
            "s_ashr_i32" | "s_ashr_i64" => tested(self, a.zip(small).map(|(a, n)| (sext(a) >> n) as u64 & mask), wide),
            "s_bfm_b32" | "s_bfm_b64" => {
                self.put(code, both.map(|(a, b)| ((1u64 << (a as u32 & (bits - 1))) - 1) << (b as u32 & (bits - 1)) & mask), wide);
            }
            "s_mul_i32" => self.put(code, both.map(|(a, b)| u64::from((a as u32).wrapping_mul(b as u32))), false),
            "s_mul_hi_u32" => self.put(code, both.map(|(a, b)| u64::from(a as u32) * u64::from(b as u32) >> 32), false),
            "s_mul_hi_i32" => {
                self.put(code, both.map(|(a, b)| (i64::from(a as i32) * i64::from(b as i32) >> 32) as u32 as u64), false);
            }
            "s_bfe_u32" | "s_bfe_i32" | "s_bfe_u64" | "s_bfe_i64" => {
                let field = self.value(src.get(1), false, false);
                let result = a.zip(field).map(|(a, field)| {
                    let (at, width) = (field as u32 & (bits - 1), field as u32 >> 16 & 0x7f);
                    let taken = if name == "s_bfe_i32" { (sext(a) >> at) as u64 & mask } else { a >> at };
                    match width {
                        0 => 0,
                        width if width >= bits => taken,
                        width if name.contains("_i") => ((taken << (64 - width)) as i64 >> (64 - width)) as u64 & mask,
                        width => taken & ((1 << width) - 1),
                    }
                });
                tested(self, result, wide);
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let n = u32::from(name.as_bytes()[6] - b'0');
                let result = both.map(|(a, b)| (u64::from(a as u32) << n) + u64::from(b as u32));
                self.set(code, result.map(|r| r as u32));
                self.scc = result.map(|r| r >> 32 != 0);
            }
            "s_pack_ll_b32_b16" => self.put(code, both.map(|(a, b)| a & 0xffff | (b & 0xffff) << 16), false),
            "s_pack_lh_b32_b16" => self.put(code, both.map(|(a, b)| a & 0xffff | b & 0xffff_0000), false),
            "s_pack_hh_b32_b16" => self.put(code, both.map(|(a, b)| a >> 16 & 0xffff | b & 0xffff_0000), false),
            "s_bitcmp0_b32" | "s_bitcmp0_b64" => self.scc = a.zip(small).map(|(a, n)| a >> n & 1 == 0),
            "s_bitcmp1_b32" | "s_bitcmp1_b64" => self.scc = a.zip(small).map(|(a, n)| a >> n & 1 != 0),
            _ => {
                self.forget(dst);
                if dst.is_none() || !name.contains("getpc") {
                    self.scc = None;
                }
            }
        }
    }

    fn branch(&self, name: &str, wave64: bool) -> Option<bool> {
        match name {
            "s_branch" => Some(true),
            "s_cbranch_scc0" => self.scc.map(|scc| !scc),
            "s_cbranch_scc1" => self.scc,
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                let mask = if wave64 { self.pair(VCC) } else { self.get(VCC).map(u64::from) };
                mask.map(|mask| (mask == 0) == (name == "s_cbranch_vccz"))
            }
            _ => None,
        }
    }
}

fn buffer(words: [u32; 4]) -> (u64, u64) {
    let base = u64::from(words[0]) | u64::from(words[1] & 0xffff) << 32;
    let stride = u64::from(words[1] >> 16 & 0x3fff);
    let records = u64::from(words[2]);
    let bytes = match words[3] >> 28 & 3 {
        3 => records,
        2 if records != 0 => u64::MAX,
        _ => records * stride.max(1),
    };
    (base, bytes.min(REACH))
}

fn access(name: &str, read: Usage, write: Usage, atomic: Usage) -> Usage {
    if name.contains("atomic") {
        atomic
    } else if name.contains("store") {
        write
    } else {
        read
    }
}

impl Walk {
    pub(in crate::d3d12x) fn new(code: &[u8], wave64: bool) -> Self {
        let Ok(insts) = decode(code) else {
            return Self { steps: Box::default() };
        };
        let steps = insts
            .iter()
            .filter(|inst| {
                inst.may_write_scalar()
                    || matches!(
                        inst.encoding,
                        Encoding::Sopc | Encoding::Sopp | Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Flat | Encoding::Global
                    )
            })
            .filter(|inst| inst.encoding != Encoding::Sopp || inst.name().is_some_and(|name| name.contains("branch") || name.starts_with("s_endpgm")))
            .map(|inst| Step {
                at: inst.offset as u32,
                next: (inst.offset + 4 * inst.words.len()) as u32,
                name: inst.name().unwrap_or(""),
                fields: inst.fields(wave64),
            })
            .collect();
        Self { steps }
    }

    pub(in crate::d3d12x) fn run(&self, wave64: bool, user: &[(u8, u32)], mut read: impl FnMut(u64, &mut [u32]) -> bool, mut seen: impl FnMut(Seen<'_>)) {
        let steps = &self.steps;
        let mut visits = vec![0u8; steps.len()];
        let mut pending = vec![(0usize, State::new(user))];
        let mut budget = STEPS;
        while let Some((mut i, mut state)) = pending.pop() {
            let mut turns = 1;
            while let Some(step) = steps.get(i) {
                if visits[i] >= turns || budget == 0 {
                    break;
                }
                visits[i] += 1;
                budget -= 1;
                i += 1;
                match &step.fields {
                    Fields::Sop { dst, src, imm } => state.scalar(step.name, *dst, src, *imm),
                    Fields::Sopp { imm } => {
                        if step.name.starts_with("s_endpgm") {
                            break;
                        }
                        let target = i64::from(step.next) + 4 * i64::from(*imm as i16);
                        let to = steps.partition_point(|s| i64::from(s.at) < target);
                        match state.branch(step.name, wave64) {
                            Some(true) => {
                                if to < i {
                                    turns = if step.name == "s_branch" { turns } else { TURNS };
                                }
                                i = to;
                            }
                            Some(false) => {}
                            None => pending.push((to, state.clone())),
                        }
                    }
                    Fields::Smem { data, base, offset, soffset, .. } => {
                        let Some(Operand::Scalar { code: into, dwords }) = *data else { continue };
                        let Operand::Scalar { code: from, dwords: width } = *base else { continue };
                        let shift = state.value(Some(soffset), false, false).map(|s| i64::from(*offset) + s as i64);
                        let (start, usage) = if width == 4 {
                            let (words, whole) = state.words::<4>(from, 4);
                            let (at, bytes) = buffer(words);
                            seen(Seen { usage: Usage::ConstantBuffer, known: whole, at: if whole { at } else { 0 }, bytes: if whole { bytes } else { 0 }, from: step.at, words: &words });
                            (whole.then_some(at), Usage::Constant)
                        } else {
                            (state.pair(from).map(|at| at & 0xffff_ffff_ffff), Usage::Table)
                        };
                        let count = usize::from(dwords.min(16));
                        let mut words = [0u32; 16];
                        let at = start.zip(shift).map(|(at, shift)| at.wrapping_add_signed(shift) & !3).filter(|&at| at != 0);
                        let got = at.is_some_and(|at| read(at, &mut words[..count]));
                        seen(Seen { usage, known: at.is_some(), at: at.unwrap_or(0), bytes: 4 * count as u64, from: step.at, words: if got { &words[..count] } else { &[] } });
                        for k in 0..dwords {
                            state.set(into.saturating_add(k), (got && usize::from(k) < count).then(|| words[usize::from(k)]));
                        }
                    }
                    Fields::Valu(valu) => {
                        let copied = matches!(step.name, "v_readfirstlane_b32" | "v_readlane_b32")
                            .then(|| state.value(valu.src.first(), false, false).map(|v| v as u32))
                            .flatten();
                        state.forget(valu.dst);
                        state.forget(valu.carry);
                        if let Some(Operand::Scalar { code, .. }) = valu.dst
                            && copied.is_some()
                        {
                            state.set(code, copied);
                        }
                    }
                    Fields::Buffer { rsrc: Operand::Scalar { code, .. }, soffset, offset, offen, idxen, .. } => {
                        let (words, whole) = state.words::<4>(*code, 4);
                        let (mut at, mut bytes) = buffer(words);
                        if whole && !offen && !idxen && let Some(shift) = state.value(Some(soffset), false, false) {
                            let shift = shift + u64::from(*offset);
                            (at, bytes) = (at + shift, bytes.saturating_sub(shift).min(16));
                        }
                        let usage = access(step.name, Usage::BufferRead, Usage::BufferWrite, Usage::BufferAtomic);
                        seen(Seen { usage, known: whole, at: if whole { at } else { 0 }, bytes: if whole { bytes } else { 0 }, from: step.at, words: &words });
                    }
                    Fields::Image { rsrc: Operand::Scalar { code, dwords }, .. } => {
                        let (words, _) = state.words::<8>(*code, *dwords);
                        let (_, whole) = state.words::<4>(*code, 4);
                        let at = (u64::from(words[0]) | u64::from(words[1] & 0xff) << 32) << 8;
                        let usage = if step.name.contains("bvh") {
                            Usage::Tree
                        } else {
                            access(step.name, Usage::ImageRead, Usage::ImageWrite, Usage::ImageAtomic)
                        };
                        seen(Seen { usage, known: whole, at: if whole { at } else { 0 }, bytes: 0, from: step.at, words: &words[..usize::from(*dwords).min(8)] });
                    }
                    Fields::Flat { saddr, offset, .. } => {
                        let base = match saddr {
                            Some(Operand::Scalar { code, dwords: 2 }) if *code != NULL => state.pair(*code),
                            _ => None,
                        };
                        let usage = access(step.name, Usage::PointerRead, Usage::PointerWrite, Usage::PointerAtomic);
                        let at = base.map_or(0, |at| at.wrapping_add_signed(i64::from(*offset)));
                        seen(Seen { usage, known: base.is_some(), at, bytes: 0, from: step.at, words: &[] });
                    }
                    _ => {}
                }
            }
        }
    }
}
