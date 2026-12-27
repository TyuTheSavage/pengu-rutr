use super::build::{EXEC, Lane, M0, Reg, VCC, saves_exec};
use super::ir::*;
use super::{Refused, refuse};
use crate::gfx10::{Dpp, NULL, Operand, Valu, inline};

type Done = Result<(), Refused>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Word,
    Float,
    Half,
    Short,
}

enum Value {
    Word(V),
    Half(V),
    Short(V),
    Wide([V; 2]),
}

fn order(cond: &str) -> Option<(Cmp, bool)> {
    Some(match cond {
        "lt" => (Cmp::Lt, true),
        "eq" => (Cmp::Eq, true),
        "le" => (Cmp::Le, true),
        "gt" => (Cmp::Gt, true),
        "lg" => (Cmp::Ne, true),
        "ge" => (Cmp::Ge, true),
        "nge" => (Cmp::Lt, false),
        "nlg" => (Cmp::Eq, false),
        "ngt" => (Cmp::Le, false),
        "nle" => (Cmp::Gt, false),
        "neq" => (Cmp::Ne, false),
        "nlt" => (Cmp::Ge, false),
        _ => return None,
    })
}

fn whole(cond: &str) -> Option<Cmp> {
    Some(match cond {
        "lt" => Cmp::Lt,
        "eq" => Cmp::Eq,
        "le" => Cmp::Le,
        "gt" => Cmp::Gt,
        "ne" | "lg" => Cmp::Ne,
        "ge" => Cmp::Ge,
        _ => return None,
    })
}

impl Lane<'_> {
    fn word(&mut self, bits: u32) -> V {
        self.f.word(bits)
    }

    fn set_scc(&mut self, v: V) {
        self.define(Reg::Scc, v);
    }

    fn scc_nonzero(&mut self, words: &[V]) {
        let v = self.f.b(Op::ScalarNonzero, words);
        self.set_scc(v);
    }

    fn mask_logic(&mut self, op: &str, a: V, b: V) -> Result<V, Refused> {
        Ok(match op {
            "and" => self.f.and(a, b),
            "or" => self.f.or(a, b),
            "xor" => self.f.b(Op::BXor, &[a, b]),
            "nand" => {
                let v = self.f.and(a, b);
                self.f.not(v)
            }
            "nor" => {
                let v = self.f.or(a, b);
                self.f.not(v)
            }
            "xnor" => {
                let v = self.f.b(Op::BXor, &[a, b]);
                self.f.not(v)
            }
            "andn2" => {
                let b = self.f.not(b);
                self.f.and(a, b)
            }
            "orn2" => {
                let b = self.f.not(b);
                self.f.or(a, b)
            }
            "andn1" => {
                let a = self.f.not(a);
                self.f.and(a, b)
            }
            "orn1" => {
                let a = self.f.not(a);
                self.f.or(a, b)
            }
            _ => return refuse("a mask operation"),
        })
    }

    fn word_logic(&mut self, op: &str, a: V, b: V) -> Option<V> {
        Some(match op {
            "and" => self.f.u(Op::And, &[a, b]),
            "or" => self.f.u(Op::Or, &[a, b]),
            "xor" => self.f.u(Op::Xor, &[a, b]),
            "nand" => {
                let v = self.f.u(Op::And, &[a, b]);
                self.f.u(Op::Not, &[v])
            }
            "nor" => {
                let v = self.f.u(Op::Or, &[a, b]);
                self.f.u(Op::Not, &[v])
            }
            "xnor" => {
                let v = self.f.u(Op::Xor, &[a, b]);
                self.f.u(Op::Not, &[v])
            }
            "andn2" => {
                let b = self.f.u(Op::Not, &[b]);
                self.f.u(Op::And, &[a, b])
            }
            "orn2" => {
                let b = self.f.u(Op::Not, &[b]);
                self.f.u(Op::Or, &[a, b])
            }
            "andn1" => return self.word_logic("andn2", b, a),
            "orn1" => return self.word_logic("orn2", b, a),
            _ => return None,
        })
    }

    fn told(&mut self, onto: &Operand, op: &str, src: &[&Operand]) -> Result<Option<[V; 2]>, Refused> {
        if !self.far(onto) {
            return Ok(None);
        }
        let words: Vec<[V; 2]> = src.iter().map(|op| self.mask_words(op)).collect::<Result<_, _>>()?;
        let mut out = words[0];
        for (k, word) in out.iter_mut().enumerate() {
            *word = match (op, &words[..]) {
                ("mov", _) => *word,
                ("not", _) => self.f.u(Op::Not, &[*word]),
                ("cselect", [a, b]) => {
                    let scc = self.read(Reg::Scc);
                    self.f.select(scc, a[k], b[k])
                }
                (_, [a, b]) => match self.word_logic(op, a[k], b[k]) {
                    Some(word) => word,
                    None => return Ok(None),
                },
                _ => return Ok(None),
            };
        }
        Ok(Some(out))
    }

    fn wqm(&mut self, a: V) -> V {
        if self.f.constant(a).is_some() || self.f.op(a) == Op::Input(Input::Live) {
            return self.f.yes(!self.f.is(a, 0));
        }
        self.f.anchor(self.at, Op::QuadAny, Ty::Bool, &[a])
    }

    fn count(&mut self, op: &Operand) -> Result<V, Refused> {
        let mask = self.mask(op)?;
        let one = self.word(1);
        let zero = self.word(0);
        let mine = self.f.select(mask, one, zero);
        if self.alone {
            return Ok(mine);
        }
        Ok(self.f.anchor(self.at, Op::Reduce(Reduce::Add), Ty::U32, &[mine]))
    }

    pub fn salu(&mut self, name: &str, dst: Option<&Operand>, src: &[Operand], imm: Option<u16>) -> Done {
        let wave = if self.wave64 { "_b64" } else { "_b32" };
        let nowhere = Operand::Scalar { code: NULL, dwords: 1 };
        let dst = dst.unwrap_or(&nowhere);
        let exec = Operand::Scalar { code: EXEC, dwords: 1 + u8::from(self.wave64) };
        if let Some((op, saves)) = saves_exec(name) {
            let old = self.exec();
            let s = self.mask(&src[0])?;
            let next = self.mask_logic(op, s, old)?;
            let words = self.told(&exec, op, &[&src[0], &exec])?;
            let held = if saves { self.told(dst, "mov", &[&exec])? } else { self.told(dst, op, &[&src[0], &exec])? };
            self.write_mask_of(&exec, next, words);
            self.write_mask_of(dst, if saves { old } else { next }, held);
            let any = self.any(next);
            self.set_scc(any);
            return Ok(());
        }
        let base = name.strip_prefix("s_").unwrap_or(name);
        if let Some(op) = base.strip_suffix(wave) {
            let onto_mask = matches!(dst, Operand::Scalar { code: EXEC, .. });
            let masks = |s: &Self| {
                src.iter().any(|o| matches!(o, Operand::Scalar { .. }) && s.is_mask(o)) && !src.iter().any(super::build::plain)
            };
            match op {
                "mov" if onto_mask || masks(self) => {
                    let words = self.exact_words(dst, src)?;
                    let v = self.mask(&src[0])?;
                    let told = self.told(dst, op, &[&src[0]])?;
                    self.write_mask_of(dst, v, told);
                    if let Some(words) = words {
                        self.write_exact_words(dst, words[0]);
                    }
                    return Ok(());
                }
                "not" if onto_mask || masks(self) => {
                    let v = self.mask(&src[0])?;
                    let v = self.f.not(v);
                    let words = self.told(dst, op, &[&src[0]])?;
                    self.write_mask_of(dst, v, words);
                    let any = self.any(v);
                    self.set_scc(any);
                    return Ok(());
                }
                "wqm" => {
                    let v = self.mask(&src[0])?;
                    let v = self.wqm(v);
                    self.write_mask(dst, v);
                    let any = self.any(v);
                    self.set_scc(any);
                    return Ok(());
                }
                "cselect" if onto_mask || masks(self) || src.iter().all(|o| self.is_mask(o)) => {
                    let scc = self.read(Reg::Scc);
                    let (a, b) = (self.mask(&src[0])?, self.mask(&src[1])?);
                    let v = self.f.select(scc, a, b);
                    let words = self.told(dst, op, &[&src[0], &src[1]])?;
                    self.write_mask_of(dst, v, words);
                    return Ok(());
                }
                "and" | "or" | "xor" | "nand" | "nor" | "xnor" | "andn2" | "orn2" if onto_mask || masks(self) => {
                    let words = if op == "xor" { self.exact_words(dst, src)? } else { None };
                    let (a, b) = (self.mask(&src[0])?, self.mask(&src[1])?);
                    let v = self.mask_logic(op, a, b)?;
                    let told = self.told(dst, op, &[&src[0], &src[1]])?;
                    self.write_mask_of(dst, v, told);
                    if let Some(words) = words {
                        let words = [0, 1].map(|k| self.f.u(Op::Xor, &[words[0][k], words[1][k]]));
                        self.write_exact_words(dst, words);
                    }
                    let any = self.any(v);
                    self.set_scc(any);
                    return Ok(());
                }
                _ => {}
            }
        }
        if matches!(name, "s_bcnt1_i32_b64" | "s_bcnt1_i32_b32") && self.is_mask(&src[0]) && name.ends_with(wave) {
            let v = self.count(&src[0])?;
            self.write_words(dst, &[v]);
            let zero = self.word(0);
            let any = self.f.b(Op::UCmp(Cmp::Ne), &[v, zero]);
            self.set_scc(any);
            return Ok(());
        }
        if let Some(op) = base.strip_suffix("_b64")
            && let [a, b] = src
            && matches!(op, "and" | "or" | "xor" | "nand" | "nor" | "xnor" | "andn2" | "orn2")
        {
            let (a, b) = (self.scalar64(a)?, self.scalar64(b)?);
            let lo = self.word_logic(op, a[0], b[0]).unwrap();
            let hi = self.word_logic(op, a[1], b[1]).unwrap();
            self.write_words(dst, &[lo, hi]);
            self.scc_nonzero(&[lo, hi]);
            return Ok(());
        }
        if let Some(op) = base.strip_suffix("_b32")
            && let [a, b] = src
            && matches!(op, "and" | "or" | "xor" | "nand" | "nor" | "xnor" | "andn2" | "orn2")
        {
            let (a, b) = (self.scalar32(a)?, self.scalar32(b)?);
            let v = self.word_logic(op, a, b).unwrap();
            self.write_words(dst, &[v]);
            self.scc_nonzero(&[v]);
            return Ok(());
        }
        let sext = |k: u16| k as i16 as i32 as u32;
        if let Some(k) = imm {
            return self.salu_immediate(name, dst, src, k, sext(k));
        }
        match name {
            "s_mov_b64" => {
                let v = self.scalar64(&src[0])?;
                self.write_words(dst, &v);
            }
            "s_mov_b32" => {
                let v = self.scalar32(&src[0])?;
                self.write_words(dst, &[v]);
            }
            "s_cmov_b32" => {
                let scc = self.read(Reg::Scc);
                let v = self.scalar32(&src[0])?;
                let old = self.scalar32(dst)?;
                let v = self.f.select(scc, v, old);
                self.write_words(dst, &[v]);
            }
            "s_cselect_b32" => {
                let scc = self.read(Reg::Scc);
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let v = self.f.select(scc, a, b);
                self.write_words(dst, &[v]);
            }
            "s_cselect_b64" => {
                let scc = self.read(Reg::Scc);
                let (a, b) = (self.scalar64(&src[0])?, self.scalar64(&src[1])?);
                let lo = self.f.select(scc, a[0], b[0]);
                let hi = self.f.select(scc, a[1], b[1]);
                self.write_words(dst, &[lo, hi]);
            }
            "s_not_b32" => {
                let a = self.scalar32(&src[0])?;
                let v = self.f.u(Op::Not, &[a]);
                self.write_words(dst, &[v]);
                self.scc_nonzero(&[v]);
            }
            "s_not_b64" => {
                let a = self.scalar64(&src[0])?;
                let v = a.map(|a| self.f.u(Op::Not, &[a]));
                self.write_words(dst, &v);
                self.scc_nonzero(&v);
            }
            "s_brev_b32" => self.scalar_unary(dst, &src[0], Op::Reverse)?,
            "s_brev_b64" => {
                let [low, high] = self.scalar64(&src[0])?.map(|a| self.f.u(Op::Reverse, &[a]));
                self.write_words(dst, &[high, low]);
            }
            "s_ff1_i32_b32" if !self.is_mask(&src[0]) => self.scalar_unary(dst, &src[0], Op::LowBit)?,
            "s_ff1_i32_b32" | "s_ff1_i32_b64" if self.is_mask(&src[0]) && name.ends_with(wave) => {
                let mask = self.mask(&src[0])?;
                let lane = self.lane();
                let none = self.word(u32::MAX);
                let mine = self.f.select(mask, lane, none);
                let v = if self.alone { mine } else { self.f.anchor(self.at, Op::Reduce(Reduce::UMin), Ty::U32, &[mine]) };
                self.write_words(dst, &[v]);
            }
            "s_flbit_i32_b32" => {
                let a = self.scalar32(&src[0])?;
                let v = self.leading(a);
                self.write_words(dst, &[v]);
            }
            "s_flbit_i32_b64" => {
                let [lo, hi] = self.scalar64(&src[0])?;
                let (low, high) = (self.leading(lo), self.leading(hi));
                let (zero, step, none) = (self.word(0), self.word(32), self.word(u32::MAX));
                let past = self.f.u(Op::IAdd, &[low, step]);
                let some = self.f.b(Op::UCmp(Cmp::Ne), &[lo, zero]);
                let past = self.f.select(some, past, none);
                let top = self.f.b(Op::UCmp(Cmp::Ne), &[hi, zero]);
                let v = self.f.select(top, high, past);
                self.write_words(dst, &[v]);
            }
            "s_bcnt1_i32_b32" => {
                let a = self.scalar32(&src[0])?;
                let v = self.f.u(Op::BitCount, &[a]);
                self.write_words(dst, &[v]);
                self.scc_nonzero(&[v]);
            }
            "s_bcnt1_i32_b64" => {
                let a = self.scalar64(&src[0])?;
                let (lo, hi) = (self.f.u(Op::BitCount, &[a[0]]), self.f.u(Op::BitCount, &[a[1]]));
                let v = self.f.u(Op::IAdd, &[lo, hi]);
                self.write_words(dst, &[v]);
                self.scc_nonzero(&[v]);
            }
            "s_abs_i32" => {
                let a = self.scalar32(&src[0])?;
                let v = self.absolute(a);
                self.write_words(dst, &[v]);
                self.scc_nonzero(&[v]);
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let a = self.scalar32(&src[0])?;
                let n = self.word(if name.ends_with("i8") { 8 } else { 16 });
                let zero = self.word(0);
                let v = self.f.u(Op::SBits, &[a, zero, n]);
                self.write_words(dst, &[v]);
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let a = self.scalar32(&src[0])?;
                let old = self.scalar32(dst)?;
                let one = self.word(1);
                let bit = self.shift(Op::Shl, one, a);
                let v = if name == "s_bitset1_b32" {
                    self.f.u(Op::Or, &[old, bit])
                } else {
                    let keep = self.f.u(Op::Not, &[bit]);
                    self.f.u(Op::And, &[old, keep])
                };
                self.write_words(dst, &[v]);
            }
            "s_bitreplicate_b64_b32" => {
                let Some(bits) = self.scalar32(&src[0]).ok().and_then(|v| self.f.constant(v)) else {
                    return refuse("s_bitreplicate of a value");
                };
                let wide = (0..32).fold(0u64, |w, k| w | u64::from(bits >> k & 1) * 3 << (2 * k));
                let v = [self.word(wide as u32), self.word((wide >> 32) as u32)];
                self.write_words(dst, &v);
            }
            "s_bitcmp0_b32" | "s_bitcmp1_b32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let one = self.word(1);
                let bit = match self.f.constant(b) {
                    Some(n) => {
                        let mask = self.word(1 << (n & 31));
                        self.f.u(Op::And, &[a, mask])
                    }
                    None => {
                        let bit = self.shift(Op::Shl, one, b);
                        self.f.u(Op::And, &[a, bit])
                    }
                };
                let zero = self.word(0);
                let cmp = if name == "s_bitcmp1_b32" { Cmp::Ne } else { Cmp::Eq };
                let v = self.f.b(Op::UCmp(cmp), &[bit, zero]);
                self.set_scc(v);
            }
            "s_add_u32" | "s_addc_u32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let (v, carry) = if name == "s_addc_u32" {
                    let c = self.read(Reg::Scc);
                    self.add_with(a, b, c)
                } else {
                    (self.f.u(Op::IAdd, &[a, b]), self.f.b(Op::Carry, &[a, b]))
                };
                self.write_words(dst, &[v]);
                self.set_scc(carry);
            }
            "s_sub_u32" | "s_subb_u32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let (v, borrow) = if name == "s_subb_u32" {
                    let c = self.read(Reg::Scc);
                    self.sub_with(a, b, c)
                } else {
                    (self.f.u(Op::ISub, &[a, b]), self.f.b(Op::Borrow, &[a, b]))
                };
                self.write_words(dst, &[v]);
                self.set_scc(borrow);
            }
            "s_add_i32" | "s_sub_i32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let sub = name == "s_sub_i32";
                let v = self.f.u(if sub { Op::ISub } else { Op::IAdd }, &[a, b]);
                self.write_words(dst, &[v]);
                let x = self.f.u(Op::Xor, &[a, v]);
                let y = if sub { self.f.u(Op::Xor, &[a, b]) } else { self.f.u(Op::Xor, &[b, v]) };
                let both = self.f.u(Op::And, &[x, y]);
                let zero = self.word(0);
                let over = self.f.b(Op::SCmp(Cmp::Lt), &[both, zero]);
                self.set_scc(over);
            }
            "s_mul_i32" => self.scalar_binary(dst, src, Op::IMul)?,
            "s_mul_hi_u32" => self.scalar_binary(dst, src, Op::UMulHigh)?,
            "s_mul_hi_i32" => self.scalar_binary(dst, src, Op::SMulHigh)?,
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let (op, first) = match name {
                    "s_min_u32" => (Op::UMin, Op::UCmp(Cmp::Lt)),
                    "s_max_u32" => (Op::UMax, Op::UCmp(Cmp::Gt)),
                    "s_min_i32" => (Op::SMin, Op::SCmp(Cmp::Lt)),
                    _ => (Op::SMax, Op::SCmp(Cmp::Gt)),
                };
                let v = self.f.u(op, &[a, b]);
                let scc = self.f.b(first, &[a, b]);
                self.write_words(dst, &[v]);
                self.set_scc(scc);
            }
            "s_absdiff_i32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let d = self.f.u(Op::ISub, &[a, b]);
                let v = self.absolute(d);
                self.write_words(dst, &[v]);
                self.scc_nonzero(&[v]);
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let op = match name {
                    "s_lshl_b32" => Op::Shl,
                    "s_lshr_b32" => Op::Shr,
                    _ => Op::Sar,
                };
                let v = self.shift(op, a, b);
                self.write_words(dst, &[v]);
                self.scc_nonzero(&[v]);
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let (a, b) = (self.scalar64(&src[0])?, self.scalar32(&src[1])?);
                let op = match name {
                    "s_lshl_b64" => Op::Shl64,
                    "s_lshr_b64" => Op::Shr64,
                    _ => Op::Sar64,
                };
                let a = self.sign_literal(op, a, &src[0]);
                let v = self.shift64(op, a, b);
                self.write_words(dst, &v);
                self.scc_nonzero(&v);
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let by = u32::from(name.as_bytes()[6] - b'0');
                let (n, up, zero) = (self.word(by), self.word(32 - by), self.word(0));
                let gone = self.f.u(Op::Shr, &[a, up]);
                let gone = self.f.b(Op::UCmp(Cmp::Ne), &[gone, zero]);
                let a = self.f.u(Op::Shl, &[a, n]);
                let v = self.f.u(Op::IAdd, &[a, b]);
                let carry = self.f.b(Op::Carry, &[a, b]);
                let carry = self.f.or(gone, carry);
                self.write_words(dst, &[v]);
                self.set_scc(carry);
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let (at, n) = self.field(b);
                let v = self.bits(name == "s_bfe_i32", a, at, n);
                self.write_words(dst, &[v]);
                self.scc_nonzero(&[v]);
            }
            "s_bfe_u64" => {
                let (a, b) = (self.scalar64(&src[0])?, self.scalar32(&src[1])?);
                let Some(k) = self.f.constant(b) else { return refuse("s_bfe_u64 of a variable field") };
                let (at, n) = (self.word(k & 63), k >> 16 & 127);
                let wide = self.shift64(Op::Shr64, a, at);
                let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
                let (lo, hi) = (self.word(mask as u32), self.word((mask >> 32) as u32));
                let v = [self.f.u(Op::And, &[wide[0], lo]), self.f.u(Op::And, &[wide[1], hi])];
                self.write_words(dst, &v);
                self.scc_nonzero(&v);
            }
            "s_bfm_b32" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let v = self.field_mask(a, b);
                self.write_words(dst, &[v]);
            }
            "s_bfm_b64" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                if self.wave64 && self.f.is(b, 0) {
                    let lane = self.lane();
                    let k = self.word(63);
                    let a = self.f.u(Op::And, &[a, k]);
                    let v = self.f.b(Op::UCmp(Cmp::Lt), &[lane, a]);
                    self.write_mask(dst, v);
                } else {
                    let one = [self.word(1), self.word(0)];
                    let top = self.shift64(Op::Shl64, one, a);
                    let all = self.word(u32::MAX);
                    let lo = self.f.u(Op::IAdd, &[top[0], all]);
                    let borrow = self.word(0);
                    let was = self.f.b(Op::UCmp(Cmp::Eq), &[top[0], borrow]);
                    let less = self.f.u(Op::IAdd, &[top[1], all]);
                    let hi = self.f.select(was, less, top[1]);
                    let v = self.shift64(Op::Shl64, [lo, hi], b);
                    self.write_words(dst, &v);
                }
            }
            "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => {
                let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                let sel = &name[7..9];
                let v = self.pack16(a, sel.starts_with('h'), b, sel.ends_with('h'));
                self.write_words(dst, &[v]);
            }
            "s_getpc_b64" => {
                let next = [self.word(self.offset as u32 + 4), self.word(super::mem::CODE_HIGH)];
                self.write_words(dst, &next);
            }
            "s_setpc_b64" | "s_swappc_b64" => return refuse("a jump through a register"),
            _ if name.starts_with("s_cmp_") => {
                let rest = &name[6..];
                let (cond, ty) = rest.split_once('_').ok_or(Refused("a scalar compare".into()))?;
                let cmp = whole(cond).ok_or(Refused("a scalar compare".into()))?;
                let v = if ty.ends_with("64") {
                    let (a, b) = (self.scalar64(&src[0])?, self.scalar64(&src[1])?);
                    let lo = self.f.u(Op::Xor, &[a[0], b[0]]);
                    let hi = self.f.u(Op::Xor, &[a[1], b[1]]);
                    let differ = if self.is_mask(&src[0]) && self.f.is(b[0], 0) && self.f.is(b[1], 0) {
                        let mask = self.mask(&src[0])?;
                        self.any(mask)
                    } else {
                        self.f.b(Op::ScalarNonzero, &[lo, hi])
                    };
                    if cmp == Cmp::Eq { self.f.not(differ) } else { differ }
                } else {
                    let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
                    self.f.b(if ty.starts_with('i') { Op::SCmp(cmp) } else { Op::UCmp(cmp) }, &[a, b])
                };
                self.set_scc(v);
            }
            _ => return Err(Refused(format!("{name} is not translated"))),
        }
        Ok(())
    }

    fn salu_immediate(&mut self, name: &str, dst: &Operand, src: &[Operand], raw: u16, wide: u32) -> Done {
        match name {
            "s_movk_i32" => {
                let v = self.word(wide);
                self.write_words(dst, &[v]);
            }
            "s_cmovk_i32" => {
                let scc = self.read(Reg::Scc);
                let (v, old) = (self.word(wide), self.scalar32(dst)?);
                let v = self.f.select(scc, v, old);
                self.write_words(dst, &[v]);
            }
            "s_addk_i32" => {
                let (a, b) = (self.scalar32(dst)?, self.word(wide));
                let v = self.f.u(Op::IAdd, &[a, b]);
                self.write_words(dst, &[v]);
                let x = self.f.u(Op::Xor, &[a, v]);
                let y = self.f.u(Op::Xor, &[b, v]);
                let both = self.f.u(Op::And, &[x, y]);
                let zero = self.word(0);
                let over = self.f.b(Op::SCmp(Cmp::Lt), &[both, zero]);
                self.set_scc(over);
            }
            "s_mulk_i32" => {
                let (a, b) = (self.scalar32(dst)?, self.word(wide));
                let v = self.f.u(Op::IMul, &[a, b]);
                self.write_words(dst, &[v]);
            }
            _ if name.starts_with("s_waitcnt") || name.starts_with("s_setreg") => {}
            _ if name.starts_with("s_cmpk_") => {
                let (cond, ty) = name[7..].split_once('_').ok_or(Refused("a scalar compare".into()))?;
                let cmp = whole(cond).ok_or(Refused("a scalar compare".into()))?;
                let signed = ty == "i32";
                let a = self.scalar32(&src[0])?;
                let b = self.word(if signed { wide } else { u32::from(raw) });
                let v = self.f.b(if signed { Op::SCmp(cmp) } else { Op::UCmp(cmp) }, &[a, b]);
                self.set_scc(v);
            }
            _ => return Err(Refused(format!("{name} is not translated"))),
        }
        Ok(())
    }

    pub fn sopp(&mut self, name: &str, imm: u16) -> Done {
        match name {
            "s_sendmsg" | "s_sendmsghalt" => return self.message(imm),
            "s_barrier" => {
                self.f.anchor(self.at, Op::Barrier, Ty::None, &[]);
            }
            "s_nop" | "s_waitcnt" | "s_clause" | "s_inst_prefetch" | "s_waitcnt_depctr" | "s_round_mode" | "s_denorm_mode"
            | "s_ttracedata" | "s_ttracedata_imm" | "s_code_end" | "s_icache_inv" | "s_sleep" | "s_setprio" => {}
            _ => return Err(Refused(format!("{name} is not translated"))),
        }
        Ok(())
    }

    fn scalar_unary(&mut self, dst: &Operand, src: &Operand, op: Op) -> Done {
        let a = self.scalar32(src)?;
        let v = self.f.u(op, &[a]);
        self.write_words(dst, &[v]);
        Ok(())
    }

    fn scalar_binary(&mut self, dst: &Operand, src: &[Operand], op: Op) -> Done {
        let (a, b) = (self.scalar32(&src[0])?, self.scalar32(&src[1])?);
        let v = self.f.u(op, &[a, b]);
        self.write_words(dst, &[v]);
        Ok(())
    }

    fn absolute(&mut self, a: V) -> V {
        let zero = self.word(0);
        let minus = self.f.u(Op::ISub, &[zero, a]);
        self.f.u(Op::SMax, &[a, minus])
    }

    fn leading(&mut self, a: V) -> V {
        let high = self.f.u(Op::HighBit, &[a]);
        let top = self.word(31);
        let n = self.f.u(Op::ISub, &[top, high]);
        let (zero, none) = (self.word(0), self.word(u32::MAX));
        let any = self.f.b(Op::UCmp(Cmp::Ne), &[a, zero]);
        self.f.select(any, n, none)
    }

    pub fn shift(&mut self, op: Op, a: V, n: V) -> V {
        let mask = self.word(31);
        let n = self.f.u(Op::And, &[n, mask]);
        self.f.u(op, &[a, n])
    }

    fn sign_literal(&mut self, op: Op, a: [V; 2], from: &Operand) -> [V; 2] {
        match *from {
            Operand::Literal(bits) if op == Op::Sar64 => [a[0], self.word((bits as i32 >> 31) as u32)],
            _ => a,
        }
    }

    pub(super) fn shift64(&mut self, op: Op, a: [V; 2], n: V) -> [V; 2] {
        let mask = self.word(63);
        let n = self.f.u(Op::And, &[n, mask]);
        let wide = self.f.pure(Op::Join64, Ty::U64, &a);
        let v = self.f.pure(op, Ty::U64, &[wide, n]);
        [self.f.u(Op::Low64, &[v]), self.f.u(Op::High64, &[v])]
    }

    fn field(&mut self, k: V) -> (V, V) {
        if let Some(k) = self.f.constant(k) {
            return (self.word(k & 31), self.word((k >> 16 & 127).min(32)));
        }
        let (m, s, n) = (self.word(31), self.word(16), self.word(7));
        (self.f.u(Op::And, &[k, m]), self.f.u(Op::UBits, &[k, s, n]))
    }

    fn bits(&mut self, signed: bool, a: V, at: V, n: V) -> V {
        if self.f.is(n, 0) {
            return self.word(0);
        }
        let op = if signed { Op::SBits } else { Op::UBits };
        if let (Some(from), Some(count)) = (self.f.constant(at), self.f.constant(n))
            && from + count > 32
        {
            let left = self.word(32 - from);
            return self.f.u(op, &[a, at, left]);
        }
        if self.f.most(at, 6).saturating_add(self.f.most(n, 6)) <= 32 {
            return self.f.u(op, &[a, at, n]);
        }
        if let Some(count) = self.f.constant(n).filter(|&n| !signed && n < 32) {
            let (low, mask) = (self.f.u(Op::Shr, &[a, at]), self.word((1 << count) - 1));
            return self.f.u(Op::And, &[low, mask]);
        }
        let whole = self.word(32);
        let left = self.f.u(Op::ISub, &[whole, at]);
        let n = self.f.u(Op::UMin, &[n, left]);
        self.f.u(op, &[a, at, n])
    }

    fn picked_bytes(&mut self, high: V, low: V, picks: u32) -> V {
        let picks = picks.to_le_bytes();
        let ones = picks.iter().zip(0u32..).filter(|&(&p, _)| p >= 13).fold(0, |all, (_, k)| all | 0xff << (8 * k));
        let mut out = self.word(ones);
        let mut k = 0;
        while k < 4 {
            let pick = picks[k];
            let to = 8 * k as u32;
            let mut n = 1;
            let part = match pick {
                0..=7 => {
                    while k + n < 4 && picks[k + n] == pick + n as u8 && picks[k + n] & 3 != 0 {
                        n += 1;
                    }
                    let (word, from, bits) = (if pick < 4 { low } else { high }, 8 * u32::from(pick & 3), 8 * n as u32);
                    let field = if bits == 32 { u32::MAX } else { (1 << bits) - 1 };
                    if from == to {
                        let mask = self.word(field << to);
                        self.f.u(Op::And, &[word, mask])
                    } else {
                        let (from, bits, to) = (self.word(from), self.word(bits), self.word(to));
                        let part = self.f.u(Op::UBits, &[word, from, bits]);
                        self.f.u(Op::Shl, &[part, to])
                    }
                }
                8..=11 => {
                    let word = if pick < 10 { low } else { high };
                    let (from, one, mask) = (self.word(if pick & 1 == 0 { 15 } else { 31 }), self.word(1), self.word(0xff << to));
                    let sign = self.f.u(Op::SBits, &[word, from, one]);
                    self.f.u(Op::And, &[sign, mask])
                }
                _ => {
                    k += 1;
                    continue;
                }
            };
            out = self.f.u(Op::Or, &[out, part]);
            k += n;
        }
        out
    }

    fn field_mask(&mut self, n: V, at: V) -> V {
        let one = self.word(1);
        let top = self.shift(Op::Shl, one, n);
        let all = self.word(u32::MAX);
        let ones = self.f.u(Op::IAdd, &[top, all]);
        self.shift(Op::Shl, ones, at)
    }

    pub fn pack16(&mut self, a: V, a_high: bool, b: V, b_high: bool) -> V {
        let half = |s: &mut Self, v: V, high: bool| {
            let (n, m) = (s.word(16), s.word(0xffff));
            if high { s.f.u(Op::Shr, &[v, n]) } else { s.f.u(Op::And, &[v, m]) }
        };
        if self.f.op(a) == Op::HalfBits || self.f.op(b) == Op::HalfBits {
            let lo = self.f.pure(Op::HalfOf(u8::from(a_high)), Ty::Half, &[a]);
            let hi = self.f.pure(Op::HalfOf(u8::from(b_high)), Ty::Half, &[b]);
            return self.f.u(Op::PackHalves, &[lo, hi]);
        }
        let a = half(self, a, a_high);
        let n = self.word(16);
        let b = if b_high { half(self, b, true) } else { b };
        let b = self.f.u(Op::Shl, &[b, n]);
        self.f.u(Op::Or, &[a, b])
    }

    fn add_with(&mut self, a: V, b: V, c: V) -> (V, V) {
        let sum = self.f.u(Op::IAdd, &[a, b]);
        let first = self.f.b(Op::Carry, &[a, b]);
        let one = self.f.cast(c, Ty::U32);
        let v = self.f.u(Op::IAdd, &[sum, one]);
        let second = self.f.b(Op::Carry, &[sum, one]);
        (v, self.f.or(first, second))
    }

    fn sub_with(&mut self, a: V, b: V, c: V) -> (V, V) {
        let d = self.f.u(Op::ISub, &[a, b]);
        let first = self.f.b(Op::Borrow, &[a, b]);
        let one = self.f.cast(c, Ty::U32);
        let v = self.f.u(Op::ISub, &[d, one]);
        let second = self.f.b(Op::Borrow, &[d, one]);
        (v, self.f.or(first, second))
    }

    pub fn lane(&mut self) -> V {
        self.f.u(Op::Input(Input::LaneInWave), &[])
    }

    fn source_bits(&mut self, v: &Valu, k: usize) -> Result<V, Refused> {
        match v.dpp {
            Some(dpp) if k == 0 => {
                let value = self.raw32(&v.src[k])?;
                self.permute(value, dpp)
            }
            _ => self.scalar32(&v.src[k]),
        }
    }

    fn source_word(&mut self, v: &Valu, k: usize) -> Result<V, Refused> {
        let mut value = self.source_bits(v, k)?;
        if k < 2
            && let Some(sdwa) = v.sdwa
        {
            let signed = sdwa.sext >> k & 1 != 0;
            let (at, n) = match sdwa.src_sel[k] {
                s @ 0..=3 => (8 * u32::from(s), 8),
                s @ 4..=5 => (16 * u32::from(s - 4), 16),
                _ => (0, 32),
            };
            if n < 32 {
                let (at, n) = (self.word(at), self.word(n));
                value = self.f.u(if signed { Op::SBits } else { Op::UBits }, &[value, at, n]);
            }
        }
        Ok(value)
    }

    fn source_float(&mut self, v: &Valu, k: usize) -> Result<V, Refused> {
        let word = self.source_word(v, k)?;
        let f = self.f.cast(word, Ty::F32);
        Ok(self.modified(f, v, k))
    }

    fn modified(&mut self, f: V, v: &Valu, k: usize) -> V {
        let ty = self.f.ty(f);
        let f = if v.abs >> k & 1 != 0 { self.f.pure(Op::FAbs, ty, &[f]) } else { f };
        if v.neg >> k & 1 != 0 { self.f.pure(Op::FNeg, ty, &[f]) } else { f }
    }

    fn half_at(&mut self, op: &Operand, high: bool) -> Result<V, Refused> {
        Ok(match *op {
            Operand::Vector { reg, .. } => self.seen(if high { Reg::High(reg) } else { Reg::Low(reg) }),
            Operand::Const(code) if code != 253 => {
                let bits = inline(code, 16).ok_or(Refused("a special half source".into()))?;
                let word = self.word(bits as u32 & 0xffff);
                self.f.pure(Op::HalfOf(0), Ty::Half, &[word])
            }
            _ => {
                let word = self.scalar32(op)?;
                self.f.pure(Op::HalfOf(u8::from(high)), Ty::Half, &[word])
            }
        })
    }

    fn picked_half(&mut self, op: &Operand, high: bool) -> Result<V, Refused> {
        let Operand::Const(code) = *op else { return self.half_at(op, high) };
        let bits = inline(code, if code < 240 { 32 } else { 16 }).ok_or(Refused("a special half source".into()))?;
        let word = self.word(bits as u32);
        Ok(self.f.pure(Op::HalfOf(u8::from(high)), Ty::Half, &[word]))
    }

    fn source_half(&mut self, v: &Valu, k: usize) -> Result<V, Refused> {
        let high = match v.sdwa {
            Some(s) if k < 2 => match s.src_sel[k] {
                5 => true,
                4 | 6 => false,
                _ => return refuse("a byte read as a half"),
            },
            _ => v.opsel >> k & 1 != 0,
        };
        if v.dpp.is_some() && k == 0 {
            let word = self.raw32(&v.src[0])?;
            let word = self.permute(word, v.dpp.unwrap())?;
            let h = self.f.pure(Op::HalfOf(u8::from(high)), Ty::Half, &[word]);
            return Ok(self.modified(h, v, k));
        }
        let h = self.half_at(&v.src[k], high)?;
        Ok(self.modified(h, v, k))
    }

    fn source_short(&mut self, v: &Valu, k: usize, signed: bool) -> Result<V, Refused> {
        let word = self.source_bits(v, k)?;
        let extend = if signed { Op::SBits } else { Op::UBits };
        let at = match v.sdwa {
            Some(s) if k < 2 && s.src_sel[k] < 4 => {
                let long = s.sext >> k & 1 != 0;
                let (at, n) = (self.word(8 * u32::from(s.src_sel[k])), self.word(8));
                let byte = self.f.u(if long { Op::SBits } else { Op::UBits }, &[word, at, n]);
                let mask = self.word(0xffff);
                return Ok(if long && !signed { self.f.u(Op::And, &[byte, mask]) } else { byte });
            }
            Some(s) if k < 2 => s.src_sel[k] == 5,
            _ => v.opsel >> k & 1 != 0 && !matches!(v.src[k], Operand::Const(_)),
        };
        let (at, n) = (self.word(if at { 16 } else { 0 }), self.word(16));
        Ok(self.f.u(extend, &[word, at, n]))
    }

    fn row_place(&mut self) -> [V; 2] {
        let lane = self.lane();
        let (row, place) = (self.word(16), self.word(15));
        [self.f.u(Op::And, &[lane, row]), self.f.u(Op::And, &[lane, place])]
    }

    fn in_row(&mut self, ctrl: u32) -> V {
        let [_, place] = self.row_place();
        let n = ctrl & 15;
        if ctrl < 0x110 {
            let end = self.word(16 - n);
            self.f.b(Op::UCmp(Cmp::Lt), &[place, end])
        } else {
            let n = self.word(n);
            self.f.b(Op::UCmp(Cmp::Ge), &[place, n])
        }
    }

    fn outside_holes(&mut self, rows: u8, banks: u8) -> V {
        let kept = |rows: u8| (0..32u32).filter(|k| rows >> (k >> 4) & 1 != 0 && banks >> (k >> 2 & 3) & 1 != 0).fold(0, |all, k| all | 1 << k);
        let (low, high) = (kept(rows & 3), kept(rows >> 2));
        let lane = self.lane();
        let mut kept = self.word(low);
        if self.wave64 && high != low {
            let (half, upper) = (self.word(32), self.word(high));
            let above = self.f.b(Op::UCmp(Cmp::Ge), &[lane, half]);
            kept = self.f.select(above, upper, kept);
        }
        let (last, one, zero) = (self.word(31), self.word(1), self.word(0));
        let at = self.f.u(Op::And, &[lane, last]);
        let bit = self.f.u(Op::Shr, &[kept, at]);
        let bit = self.f.u(Op::And, &[bit, one]);
        self.f.b(Op::UCmp(Cmp::Ne), &[bit, zero])
    }

    fn shuffled(&mut self, value: V, from: V) -> V {
        self.f.anchor(self.at, Op::Shuffle, Ty::U32, &[value, from])
    }

    fn permute(&mut self, value: V, dpp: Dpp) -> Result<V, Refused> {
        if self.alone {
            return Ok(value);
        }
        let swap = |s: &mut Self, by: u32| {
            if by == 0 {
                return value;
            }
            if by < 4 {
                let ctrl = (0..4).fold(0, |all, k| all | (k ^ by) << (2 * k));
                return s.f.anchor(s.at, Op::QuadLane(ctrl as u8), Ty::U32, &[value]);
            }
            s.f.anchor(s.at, Op::LaneXor(by as u8), Ty::U32, &[value])
        };
        let (ctrl, zeroes) = match dpp {
            Dpp::Lanes { sel, .. } => {
                if self.even(value) {
                    return Ok(value);
                }
                let from = |k: u32| sel >> (3 * k) & 7;
                let by = from(0);
                if (0..8).all(|k| from(k) == k ^ by) {
                    return Ok(swap(self, by));
                }
                let lane = self.lane();
                let (seven, group, three) = (self.word(7), self.word(24), self.word(3));
                let place = self.f.u(Op::And, &[lane, seven]);
                let at = self.f.u(Op::IMul, &[place, three]);
                let list = self.word(sel);
                let pick = self.f.u(Op::UBits, &[list, at, three]);
                let base = self.f.u(Op::And, &[lane, group]);
                let from = self.f.u(Op::Or, &[base, pick]);
                return Ok(self.shuffled(value, from));
            }
            Dpp::Row { ctrl, bound_ctrl, .. } => (u32::from(ctrl), bound_ctrl),
        };
        let shifts = matches!(ctrl, 0x101..=0x10f | 0x111..=0x11f);
        if self.even(value) && !(shifts && zeroes) {
            return Ok(value);
        }
        Ok(match ctrl {
            0..=0xff => {
                let from = |k: u32| ctrl >> (2 * k) & 3;
                let by = from(0);
                if (0..4).all(|k| from(k) == k ^ by) {
                    swap(self, by)
                } else {
                    self.f.anchor(self.at, Op::QuadLane(ctrl as u8), Ty::U32, &[value])
                }
            }
            0x140 => swap(self, 15),
            0x141 => swap(self, 7),
            0x128 => swap(self, 8),
            0x160..=0x16f => swap(self, ctrl & 15),
            0x101..=0x10f | 0x111..=0x11f => {
                let (lane, n, last) = (self.lane(), self.word(ctrl & 15), self.word(31));
                let from = self.f.u(if ctrl < 0x110 { Op::IAdd } else { Op::ISub }, &[lane, n]);
                let from = self.f.u(Op::And, &[from, last]);
                let moved = if self.even(value) { value } else { self.shuffled(value, from) };
                if !zeroes {
                    return Ok(moved);
                }
                let (inside, zero) = (self.in_row(ctrl), self.word(0));
                self.f.select(inside, moved, zero)
            }
            0x121..=0x12f => {
                let [row, place] = self.row_place();
                let (n, last) = (self.word(16 - (ctrl & 15)), self.word(15));
                let from = self.f.u(Op::IAdd, &[place, n]);
                let from = self.f.u(Op::And, &[from, last]);
                let from = self.f.u(Op::Or, &[row, from]);
                self.shuffled(value, from)
            }
            0x150..=0x15f => {
                let [row, _] = self.row_place();
                let k = self.word(ctrl & 15);
                let from = self.f.u(Op::Or, &[row, k]);
                self.shuffled(value, from)
            }
            _ => return refuse("a dpp row permutation"),
        })
    }

    fn finish_float(&mut self, v: &Valu, value: V) -> V {
        let ty = self.f.ty(value);
        let scale = [1.0, 2.0, 4.0, 0.5][usize::from(v.omod & 3)];
        let value = if v.omod & 3 != 0 {
            let k = if ty == Ty::Half { self.f.half(scale) } else { self.f.float(scale) };
            self.f.pure(Op::FMul, ty, &[value, k])
        } else {
            value
        };
        if v.clamp { self.f.pure(Op::FSat, ty, &[value]) } else { value }
    }

    fn put(&mut self, v: &Valu, value: Value) -> Done {
        let Some(dst) = v.dst else { return Ok(()) };
        let reg = match dst {
            Operand::Vector { reg, .. } => reg,
            Operand::Scalar { .. } => {
                let words = match value {
                    Value::Word(w) => vec![w],
                    Value::Wide(w) => w.to_vec(),
                    Value::Half(h) | Value::Short(h) => vec![self.f.cast(h, Ty::U32)],
                };
                self.write_words(&dst, &words);
                return Ok(());
            }
            _ => return refuse("a result with nowhere to go"),
        };
        if let Some(s) = v.sdwa
            && s.dst_sel != 6
        {
            let (at, n) = match s.dst_sel {
                k @ 0..=3 => (8 * u32::from(k), 8u32),
                k => (16 * u32::from(k - 4), 16),
            };
            if let Value::Half(h) = value
                && n == 16
                && s.dst_unused == 2
            {
                self.write_half(reg, at == 16, h);
                return Ok(());
            }
            let word = match value {
                Value::Word(w) => w,
                Value::Half(h) | Value::Short(h) => self.f.cast(h, Ty::U32),
                Value::Wide(_) => return refuse("a part of a 64-bit result"),
            };
            if n == 16 && s.dst_unused == 2 && matches!(self.f.op(word), Op::And | Op::HalfBits | Op::Bits | Op::UBits | Op::Shr) {
                let mask = self.word(0xffff);
                let low = self.f.u(Op::And, &[word, mask]);
                let half = self.f.pure(Op::HalfOf(0), Ty::Half, &[low]);
                if self.f.op(half) != Op::HalfOf(0) {
                    self.write_half(reg, at == 16, half);
                    return Ok(());
                }
            }
            let shift = self.word(at);
            let result = match s.dst_unused {
                2 => {
                    let old = self.read(Reg::Word(reg));
                    self.f.u(Op::Insert(at as u8, n as u8), &[old, word])
                }
                1 => {
                    let zero = self.word(0);
                    let n = self.word(n);
                    let wide = self.f.u(Op::SBits, &[word, zero, n]);
                    self.f.u(Op::Shl, &[wide, shift])
                }
                _ => {
                    let mask = self.word((1u32 << n) - 1);
                    let part = self.f.u(Op::And, &[word, mask]);
                    self.f.u(Op::Shl, &[part, shift])
                }
            };
            self.write(reg, result);
            return Ok(());
        }
        let value = match value {
            Value::Half(h) | Value::Short(h) if v.sdwa.is_some() => {
                let (word, mask) = (self.f.cast(h, Ty::U32), self.word(0xffff));
                Value::Word(self.f.u(Op::And, &[word, mask]))
            }
            value => value,
        };
        match value {
            Value::Word(w) => self.write(reg, w),
            Value::Wide([lo, hi]) => {
                self.write(reg, lo);
                self.write(reg.wrapping_add(1), hi);
            }
            Value::Half(h) => self.write_half(reg, v.opsel & 8 != 0, h),
            Value::Short(s) => {
                let old = self.read(Reg::Word(reg));
                let at = if v.opsel & 8 != 0 { 16 } else { 0 };
                let word = self.f.u(Op::Insert(at, 16), &[old, s]);
                self.write(reg, word);
            }
        }
        Ok(())
    }

    pub fn toward_zero(&self) -> bool {
        self.cuts.contains(&self.offset)
    }

    pub fn exact_halves(&self) -> bool {
        self.opts.target.nvk_ir && super::mesh::geometry(self.opts)
    }

    pub fn to_half(&mut self, x: V, cut: bool) -> V {
        let x = self.f.cast(x, Ty::F32);
        if self.exact_halves() {
            let packed = self.f.u(Op::ConvertHalves(cut), &[x]);
            return self.f.cast(packed, Ty::Half);
        }
        if cut { self.f.pure(Op::CutHalf, Ty::Half, &[x]) } else { self.f.cast(x, Ty::Half) }
    }

    fn rounded(&mut self, value: V) -> V {
        let cut = self.toward_zero();
        if cut || self.exact_halves() { self.to_half(value, cut) } else { value }
    }

    fn put_float(&mut self, v: &Valu, value: V) -> Done {
        let value = self.finish_float(v, value);
        match self.f.ty(value) {
            Ty::Half => {
                let value = self.rounded(value);
                self.put(v, Value::Half(value))
            }
            _ => self.put(v, Value::Word(value)),
        }
    }

    pub fn valu(&mut self, name: &str, v: &Valu) -> Done {
        if self.alone && v.dpp.is_some() && !super::lone::repeats(name) {
            return refuse("lanes trading where each stands alone");
        }
        if let Some(Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, .. }) = v.dpp
            && let shifts = (!bound_ctrl && matches!(ctrl, 0x101..=0x10f | 0x111..=0x11f))
            && let holes = (row_mask != 15 || bank_mask != 15)
            && (shifts || holes)
            && !self.alone
        {
            let exec = self.exec();
            let mut some = exec;
            if shifts {
                let inside = self.in_row(ctrl.into());
                some = self.f.and(some, inside);
            }
            if holes {
                let kept = self.outside_holes(row_mask, bank_mask);
                some = self.f.and(some, kept);
            }
            let onto = Operand::Scalar { code: EXEC, dwords: 1 };
            self.write_mask(&onto, some);
            self.moved(name, v)?;
            let left = self.exec();
            if left == some {
                self.write_mask(&onto, exec);
            }
            return Ok(());
        }
        self.moved(name, v)
    }

    fn moved(&mut self, name: &str, v: &Valu) -> Done {
        if let Some(rest) = name.strip_prefix("v_cmpx_") {
            return self.compare(rest, v, true);
        }
        if let Some(rest) = name.strip_prefix("v_cmp_") {
            return self.compare(rest, v, false);
        }
        if let Some(rest) = name.strip_prefix("v_pk_") {
            return self.packed(rest, v);
        }
        match name {
            "v_nop" | "v_pipeflush" | "v_clrexcp" => return Ok(()),
            "v_readfirstlane_b32" => {
                let a = self.scalar32(&v.src[0])?;
                let first = if self.alone || self.even(a) { a } else { self.effect(Op::First, Ty::U32, &[a]) };
                return self.put(v, Value::Word(first));
            }
            "v_readlane_b32" => return self.read_lane(v),
            "v_writelane_b32" => return self.write_lane(v),
            "v_swap_b32" => {
                let (Some(Operand::Vector { reg: a, .. }), Operand::Vector { reg: b, .. }) = (v.dst, v.src[0]) else {
                    return refuse("a swap of scalars");
                };
                let (x, y) = (self.read(Reg::Word(a)), self.read(Reg::Word(b)));
                self.write(a, y);
                self.write(b, x);
                return Ok(());
            }
            "v_permlanex16_b32" | "v_permlane16_b32" => return self.across(v, name == "v_permlanex16_b32"),
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => return self.lane_count(name, v),
            "v_cndmask_b32" => {
                let mask = self.mask(&v.src[2])?;
                let float = v.neg & 3 != 0 || v.abs & 3 != 0;
                let (a, b) = if float {
                    (self.source_float(v, 0)?, self.source_float(v, 1)?)
                } else {
                    (self.source_word(v, 0)?, self.source_word(v, 1)?)
                };
                let r = self.f.select(mask, b, a);
                return self.put(v, Value::Word(r));
            }
            "v_add_nc_u16" | "v_add_nc_i16" | "v_sub_nc_u16" | "v_sub_nc_i16" if !v.clamp && v.sdwa.is_none() => {
                let Some(Operand::Vector { reg, .. }) = v.dst else { return refuse("a half result in a scalar") };
                let (a, b) = (self.source_short(v, 0, false)?, self.source_short(v, 1, false)?);
                let r = self.f.u(if name.starts_with("v_add") { Op::IAdd } else { Op::ISub }, &[a, b]);
                let h = self.f.pure(Op::HalfOf(0), Ty::Half, &[r]);
                self.write_half(reg, v.opsel >> 3 & 1 != 0, h);
                return Ok(());
            }
            "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" if !v.clamp => {
                let Some(Operand::Vector { reg, .. }) = v.dst else { return refuse("a half result in a scalar") };
                let (n, x) = (self.source_short(v, 0, false)?, self.source_short(v, 1, name == "v_ashrrev_i16")?);
                let most = self.word(15);
                let n = self.f.u(Op::And, &[n, most]);
                let op = match name {
                    "v_lshlrev_b16" => Op::Shl,
                    "v_lshrrev_b16" => Op::Shr,
                    _ => Op::Sar,
                };
                let r = self.f.u(op, &[x, n]);
                let h = self.f.pure(Op::HalfOf(0), Ty::Half, &[r]);
                self.write_half(reg, v.opsel >> 3 & 1 != 0, h);
                return Ok(());
            }
            "v_mov_b32" => {
                if let (Some(s), Operand::Vector { reg, .. }, Some(Operand::Vector { reg: to, .. })) = (v.sdwa, v.src[0], v.dst)
                    && matches!(s.src_sel[0], 4 | 5)
                    && matches!(s.dst_sel, 4 | 5)
                    && s.dst_unused == 2
                    && v.neg == 0
                    && v.abs == 0
                {
                    let half = self.seen(if s.src_sel[0] == 5 { Reg::High(reg) } else { Reg::Low(reg) });
                    self.write_half(to, s.dst_sel == 5, half);
                    return Ok(());
                }
                let r = if v.neg & 1 != 0 || v.abs & 1 != 0 { self.source_float(v, 0)? } else { self.source_word(v, 0)? };
                return self.put(v, Value::Word(r));
            }
            "v_accvgpr_read_b32" | "v_accvgpr_write_b32" => return refuse("an accumulation register"),
            _ if name.starts_with("v_interp_") => return self.interpolate_half(name, v),
            _ => {}
        }
        if matches!(name, "v_mad_u64_u32" | "v_mad_i64_i32") {
            return self.mad_long(name == "v_mad_i64_i32", v);
        }
        if name.contains("_co_") {
            return self.carried(name, v);
        }
        if let Some(rest) = name.strip_prefix("v_fma_mix") {
            return self.mixed(rest, v);
        }
        if let Some(base) = name.strip_prefix("v_").and_then(|n| n.strip_suffix("_f32"))
            && let Some(value) = self.float_op(base, v, Kind::Float)?
        {
            return self.put_float(v, value);
        }
        if let Some(base) = name.strip_prefix("v_").and_then(|n| n.strip_suffix("_f16"))
            && let Some(value) = self.float_op(base, v, Kind::Half)?
        {
            return self.put_float(v, value);
        }
        if let Some(rest) = name.strip_prefix("v_cvt_") {
            return self.convert(rest, v);
        }
        self.integer(name, v)
    }

    fn source(&mut self, v: &Valu, k: usize, kind: Kind) -> Result<V, Refused> {
        match kind {
            Kind::Half => self.source_half(v, k),
            _ => self.source_float(v, k),
        }
    }

    fn quad_read(&self, mut v: V) -> Option<(u8, V)> {
        while self.f.op(v) == Op::Bits {
            v = self.f.args(v)[0];
        }
        match self.f.op(v) {
            Op::QuadLane(ctrl) => {
                let mut of = self.f.args(v)[0];
                while self.f.op(of) == Op::Bits {
                    of = self.f.args(of)[0];
                }
                Some((ctrl, of))
            }
            _ => None,
        }
    }

    fn slope(&mut self, a: V, b: V) -> Option<V> {
        if !self.pixel() && self.quads.is_none() {
            return None;
        }
        let (more, less) = if self.f.op(b) == Op::FNeg {
            (a, self.f.args(b)[0])
        } else if self.f.op(a) == Op::FNeg {
            (b, self.f.args(a)[0])
        } else {
            return None;
        };
        let ((to, x), (from, y)) = (self.quad_read(more)?, self.quad_read(less)?);
        if x != y {
            return None;
        }
        let (down, coarse) = match (to, from) {
            (0xf5, 0xa0) => (false, false),
            (0xee, 0x44) => (true, false),
            (0x55, 0x00) => (false, true),
            (0xaa, 0x00) => (true, true),
            _ => return None,
        };
        let x = self.f.cast(x, Ty::F32);
        Some(self.f.anchor(self.at, Op::Slope { down, coarse }, Ty::F32, &[x]))
    }

    fn legacy(&mut self, ty: Ty, a: V, b: V, c: Option<V>) -> V {
        let plain = self.f.span(a, 5).finite() && self.f.span(b, 5).finite();
        match c {
            None => self.f.pure(if plain { Op::FMul } else { Op::FMulLegacy }, ty, &[a, b]),
            Some(c) => self.f.pure(if plain { Op::Fma } else { Op::FmaLegacy }, ty, &[a, b, c]),
        }
    }

    fn fraction(&mut self, ty: Ty, a: V) -> V {
        let r = self.f.pure(Op::Fract, ty, &[a]);
        let most = if ty == Ty::Half { self.f.half(half_value(0x3bff)) } else { self.f.float_bits(0x3f7f_ffff) };
        self.f.pure(Op::FMin, ty, &[r, most])
    }

    fn turned_once(&mut self, ty: Ty, a: V) -> V {
        if self.f.span(a, 5).within(1.0) {
            return a;
        }
        let whole = self.f.pure(Op::Round, ty, &[a]);
        let less = self.f.pure(Op::FNeg, ty, &[whole]);
        let was = std::mem::replace(&mut self.f.exact, true);
        let part = self.f.pure(Op::FAdd, ty, &[a, less]);
        self.f.exact = was;
        part
    }

    /// The console's reciprocal is rarely above the true value, and the title relies on that to compare two
    /// sizes: it rounds `1968 * rcp(984)` up to get 2. NVIDIA's is one step too large for 984, which gives 3.
    fn exact_quotient(&mut self, ty: Ty, a: V) -> V {
        let bare = |f: &Func, mut v: V| {
            while f.op(v) == Op::Bits {
                v = f.args(v)[0];
            }
            v
        };
        let quotient = bare(&self.f, a);
        let nvidia = self.opts.target.nvk_ir || self.opts.target.nvidia_shapes;
        if !nvidia || ty != Ty::F32 || self.f.op(quotient) != Op::FMul {
            return a;
        }
        let of = [0, 1].map(|k| bare(&self.f, self.f.args(quotient)[k]));
        let Some(k) = of.iter().position(|&v| self.f.op(v) == Op::Rcp) else { return a };
        let (by, over) = (of[k], self.f.args(quotient)[1 - k]);
        let less = self.f.args(by)[0];
        let less = self.f.pure(Op::FNeg, ty, &[less]);
        let was = std::mem::replace(&mut self.f.exact, true);
        let rest = self.f.pure(Op::Fma, ty, &[less, quotient, over]);
        let near = self.f.pure(Op::Fma, ty, &[by, rest, quotient]);
        self.f.exact = was;
        let known = self.f.b(Op::FCmp(Cmp::Eq, true), &[near, near]);
        self.f.select(known, near, quotient)
    }

    fn float_op(&mut self, base: &str, v: &Valu, kind: Kind) -> Result<Option<V>, Refused> {
        let ty = if kind == Kind::Half { Ty::Half } else { Ty::F32 };
        let binary = match base {
            "add" => Some((Op::FAdd, false, false)),
            "sub" => Some((Op::FAdd, false, true)),
            "subrev" => Some((Op::FAdd, true, false)),
            "mul" => Some((Op::FMul, false, false)),
            "mul_legacy" => Some((Op::FMulLegacy, false, false)),
            "min" => Some((Op::FMin, false, false)),
            "max" => Some((Op::FMax, false, false)),
            _ => None,
        };
        if let Some((op, first, second)) = binary {
            let mut a = self.source(v, 0, kind)?;
            let mut b = self.source(v, 1, kind)?;
            if base == "add" {
                b = self.sun_mask(v, b, true);
            }
            if first {
                a = self.f.pure(Op::FNeg, ty, &[a]);
            }
            if second {
                b = self.f.pure(Op::FNeg, ty, &[b]);
            }
            if op == Op::FMulLegacy {
                return Ok(Some(self.legacy(ty, a, b, None)));
            }
            if let Some(whole) = self.reduced(op, a, b) {
                return Ok(Some(whole));
            }
            if op == Op::FAdd
                && kind != Kind::Half
                && let Some(slope) = self.slope(a, b)
            {
                return Ok(Some(slope));
            }
            return Ok(Some(self.f.pure(op, ty, &[a, b])));
        }
        let unary = match base {
            "rcp" | "rcp_iflag" | "rcp_legacy" => Some(Op::Rcp),
            "rsq" | "rsq_legacy" => Some(Op::Rsq),
            "sqrt" => Some(Op::Sqrt),
            "exp" => Some(Op::Exp2),
            "log" => Some(Op::Log2),
            "sin" => Some(Op::Sin),
            "cos" => Some(Op::Cos),
            "floor" => Some(Op::Floor),
            "ceil" => Some(Op::Ceil),
            "trunc" => Some(Op::Trunc),
            "rndne" => Some(Op::Round),
            "fract" => Some(Op::Fract),
            _ => None,
        };
        if let Some(op) = unary {
            let a = self.source(v, 0, kind)?;
            let a = match op {
                Op::Sin | Op::Cos => self.turned_once(ty, a),
                Op::Ceil => self.exact_quotient(ty, a),
                _ => a,
            };
            return Ok(Some(if op == Op::Fract { self.fraction(ty, a) } else { self.f.pure(op, ty, &[a]) }));
        }
        Ok(Some(match base {
            "fma" | "mad" | "mad_legacy" | "fma_legacy" => {
                let (a, b, c) = (self.source(v, 0, kind)?, self.source(v, 1, kind)?, self.source(v, 2, kind)?);
                let b = if base == "fma" { self.sun_mask(v, b, false) } else { b };
                if base.ends_with("_legacy") { self.legacy(ty, a, b, Some(c)) } else { self.f.pure(Op::Fma, ty, &[a, b, c]) }
            }
            "fmac" | "mac" | "fmac_legacy" | "mac_legacy" => {
                let (a, b) = (self.source(v, 0, kind)?, self.source(v, 1, kind)?);
                let c = match v.src.get(2) {
                    Some(_) => self.source(v, 2, kind)?,
                    None => {
                        let Some(dst @ Operand::Vector { .. }) = v.dst else { return refuse("an accumulating scalar") };
                        if kind == Kind::Half {
                            self.half_at(&dst, v.opsel & 8 != 0)?
                        } else {
                            let word = self.scalar32(&dst)?;
                            self.f.cast(word, Ty::F32)
                        }
                    }
                };
                if base.ends_with("_legacy") { self.legacy(ty, a, b, Some(c)) } else { self.f.pure(Op::Fma, ty, &[a, b, c]) }
            }
            "fmamk" | "fmaak" | "madmk" | "madak" => {
                let (a, b, c) = (self.source(v, 0, kind)?, self.source(v, 1, kind)?, self.source(v, 2, kind)?);
                self.f.pure(Op::Fma, ty, &[a, b, c])
            }
            "min3" | "max3" => {
                let op = if base == "min3" { Op::FMin } else { Op::FMax };
                let (a, b, c) = (self.source(v, 0, kind)?, self.source(v, 1, kind)?, self.source(v, 2, kind)?);
                let ab = self.f.pure(op, ty, &[a, b]);
                self.f.pure(op, ty, &[ab, c])
            }
            "med3" => {
                let (a, b, c) = (self.source(v, 0, kind)?, self.source(v, 1, kind)?, self.source(v, 2, kind)?);
                let known = |s: &Self, x: V| s.f.constant(x).map(f32::from_bits);
                let all = [a, b, c];
                let fixed: Vec<usize> = (0..3).filter(|&k| known(self, all[k]).is_some()).collect();
                if let [p, q] = fixed[..] {
                    let free = all[3 - p - q];
                    let (x, y) = (known(self, all[p]).unwrap(), known(self, all[q]).unwrap());
                    let (lo, hi) = if x <= y { (all[p], all[q]) } else { (all[q], all[p]) };
                    if x.min(y) == 0.0 && x.max(y) == 1.0 {
                        return Ok(Some(self.f.pure(Op::FSat, ty, &[free])));
                    }
                    let up = self.f.pure(Op::FMax, ty, &[free, lo]);
                    return Ok(Some(self.f.pure(Op::FMin, ty, &[up, hi])));
                }
                if self.clamps(a, b, c) {
                    let up = self.f.pure(Op::FMax, ty, &[a, b]);
                    return Ok(Some(self.f.pure(Op::FMin, ty, &[up, c])));
                }
                if all.iter().any(|&x| self.f.span(x, 5).nan) {
                    let [ab, bc, ca] = [(a, b), (b, c), (c, a)].map(|(x, y)| self.f.pure(Op::FMax, ty, &[x, y]));
                    let two = self.f.pure(Op::FMin, ty, &[ab, bc]);
                    return Ok(Some(self.f.pure(Op::FMin, ty, &[two, ca])));
                }
                let least = self.f.pure(Op::FMin, ty, &[a, b]);
                let most = self.f.pure(Op::FMax, ty, &[a, b]);
                let cap = self.f.pure(Op::FMin, ty, &[most, c]);
                self.f.pure(Op::FMax, ty, &[least, cap])
            }
            "cubeid" | "cubesc" | "cubetc" | "cubema" => {
                let (x, y, z) = (self.source(v, 0, kind)?, self.source(v, 1, kind)?, self.source(v, 2, kind)?);
                let op = match base {
                    "cubeid" => Op::CubeFace,
                    "cubesc" => Op::CubeS,
                    "cubetc" => Op::CubeT,
                    _ => Op::CubeMajor,
                };
                self.f.pure(op, ty, &[x, y, z])
            }
            "ldexp" => {
                let a = self.source(v, 0, kind)?;
                let n = if kind == Kind::Half { self.source_short(v, 1, true)? } else { self.source_word(v, 1)? };
                self.f.pure(Op::Ldexp, ty, &[a, n])
            }
            _ => return Ok(None),
        }))
    }

    fn clamps(&self, x: V, lo: V, hi: V) -> bool {
        self.f.constant(x).is_none() && self.f.constant(hi).is_none() && (self.f.ty(lo) != Ty::U32 || self.f.constant(lo).is_some())
    }

    fn class_of(&mut self, word: V, half: bool, abs: bool, neg: bool) -> V {
        let (sign, top, quiet) = if half { (0x8000, 0x7c00, 0x200) } else { (1 << 31, 0x7f80_0000, 0x40_0000) };
        let least = if half { 0x400 } else { 0x80_0000 };
        let [zero, sign, top, quiet, least] = [0, sign, top, quiet, least].map(|n| self.word(n));
        let rest = self.word(if half { 0x7fff } else { 0x7fff_ffff });
        let size = self.f.u(Op::And, &[word, rest]);
        let mut minus = self.f.u(Op::And, &[word, sign]);
        if abs {
            minus = zero;
        }
        let mut minus = self.f.b(Op::UCmp(Cmp::Ne), &[minus, zero]);
        if neg {
            minus = self.f.not(minus);
        }
        let pick = |s: &mut Self, on: u32, off: u32| {
            let (on, off) = (s.word(on), s.word(off));
            s.f.select(minus, on, off)
        };
        let [none, small, plain, endless] = [(5, 6), (4, 7), (3, 8), (2, 9)].map(|(on, off)| pick(self, on, off));
        let loud = self.f.u(Op::And, &[size, quiet]);
        let loud = self.f.b(Op::UCmp(Cmp::Ne), &[loud, zero]);
        let (one, no) = (self.word(1), self.word(0));
        let nan = self.f.select(loud, one, no);
        let is_none = self.f.b(Op::UCmp(Cmp::Eq), &[size, zero]);
        let is_small = self.f.b(Op::UCmp(Cmp::Lt), &[size, least]);
        let is_plain = self.f.b(Op::UCmp(Cmp::Lt), &[size, top]);
        let is_endless = self.f.b(Op::UCmp(Cmp::Eq), &[size, top]);
        let r = self.f.select(is_endless, endless, nan);
        let r = self.f.select(is_plain, plain, r);
        let r = self.f.select(is_small, small, r);
        self.f.select(is_none, none, r)
    }

    fn compare(&mut self, rest: &str, v: &Valu, onto_exec: bool) -> Done {
        let exec = self.exec();
        let (cond, ty) = rest.rsplit_once('_').ok_or(Refused("a compare".into()))?;
        if matches!(ty, "i64" | "u64") && v.sdwa.is_none() && v.dpp.is_none() {
            let test = self.compare_long(cond, ty == "i64", v)?;
            return self.compared(v, exec, test, onto_exec);
        }
        let kind = match ty {
            "f32" => Kind::Float,
            "f16" => Kind::Half,
            "i32" | "u32" => Kind::Word,
            "i16" | "u16" => Kind::Short,
            _ => return Err(Refused(format!("a compare of {ty}"))),
        };
        let test = match (cond, kind) {
            ("t" | "tru", _) => self.f.yes(true),
            ("f", _) => self.f.yes(false),
            ("class", Kind::Float | Kind::Half) => {
                let a = self.source(v, 0, kind)?;
                let mask = self.source_word(v, 1)?;
                let distinct = |bits: u32| {
                    let edges = bits ^ (bits >> 1);
                    let nan = edges & 1 != 0;
                    let zero = edges & (1 << 4 | 1 << 6) != 0;
                    let small = kind == Kind::Half && edges & (1 << 3 | 1 << 7) != 0;
                    self.exact_halves() && (nan || zero || small)
                };
                if let Some(mask) = self.f.constant(mask).filter(|&bits| !distinct(bits)) {
                    self.f.b(Op::FClass(mask as u16 & 0x3ff), &[a])
                } else {
                    let word = match (kind, v.src[0]) {
                        (Kind::Half, Operand::Const(code)) if code != 253 => {
                            let half = self.half_at(&v.src[0], false)?;
                            self.f.cast(half, Ty::U32)
                        }
                        (Kind::Half, _) => self.source_short(v, 0, false)?,
                        _ => self.source_word(v, 0)?,
                    };
                    let class = self.class_of(word, kind == Kind::Half, v.abs & 1 != 0, v.neg & 1 != 0);
                    let (one, zero) = (self.word(1), self.word(0));
                    let held = self.f.u(Op::Shr, &[mask, class]);
                    let held = self.f.u(Op::And, &[held, one]);
                    self.f.b(Op::UCmp(Cmp::Ne), &[held, zero])
                }
            }
            ("o" | "u", Kind::Float | Kind::Half) => {
                let (a, b) = (self.source(v, 0, kind)?, self.source(v, 1, kind)?);
                let (x, y) = (self.f.b(Op::FClass(3), &[a]), self.f.b(Op::FClass(3), &[b]));
                let nan = self.f.or(x, y);
                if cond == "u" { nan } else { self.f.not(nan) }
            }
            (_, Kind::Float | Kind::Half) => {
                let (cmp, ordered) = order(cond).ok_or(Refused(format!("a compare {cond}")))?;
                let (a, b) = (self.source(v, 0, kind)?, self.source(v, 1, kind)?);
                let b = if rest == "ge_f32" && !onto_exec { self.sun_margin(v, b) } else { b };
                self.f.b(Op::FCmp(cmp, ordered), &[a, b])
            }
            _ => {
                let cmp = whole(cond).ok_or(Refused(format!("a compare {cond}")))?;
                let signed = ty.starts_with('i');
                let (a, b) = if kind == Kind::Short {
                    (self.source_short(v, 0, signed)?, self.source_short(v, 1, signed)?)
                } else {
                    (self.source_word(v, 0)?, self.source_word(v, 1)?)
                };
                self.f.b(if signed { Op::SCmp(cmp) } else { Op::UCmp(cmp) }, &[a, b])
            }
        };
        self.compared(v, exec, test, onto_exec)
    }

    fn compare_long(&mut self, cond: &str, signed: bool, v: &Valu) -> Result<V, Refused> {
        let cmp = match cond {
            "t" | "tru" => return Ok(self.f.yes(true)),
            "f" => return Ok(self.f.yes(false)),
            _ => whole(cond).ok_or(Refused(format!("a compare {cond}")))?,
        };
        let ([a0, a1], [b0, b1]) = (self.scalar64(&v.src[0])?, self.scalar64(&v.src[1])?);
        let (low, high) = (self.f.b(Op::UCmp(Cmp::Eq), &[a0, b0]), self.f.b(Op::UCmp(Cmp::Eq), &[a1, b1]));
        let same = self.f.and(low, high);
        Ok(match cmp {
            Cmp::Eq => same,
            Cmp::Ne => self.f.not(same),
            _ => {
                let strict = if matches!(cmp, Cmp::Lt | Cmp::Le) { Cmp::Lt } else { Cmp::Gt };
                let top = self.f.b(if signed { Op::SCmp(strict) } else { Op::UCmp(strict) }, &[a1, b1]);
                let rest = self.f.b(Op::UCmp(cmp), &[a0, b0]);
                let rest = self.f.and(high, rest);
                self.f.or(top, rest)
            }
        })
    }

    fn compared(&mut self, v: &Valu, exec: V, test: V, onto_exec: bool) -> Done {
        let held = self.f.and(exec, test);
        if onto_exec {
            self.write_mask(&Operand::Scalar { code: EXEC, dwords: 1 }, held);
        } else {
            let dst = v.dst.unwrap_or(Operand::Scalar { code: VCC, dwords: 1 });
            self.write_mask(&dst, held);
        }
        Ok(())
    }

    fn carried(&mut self, name: &str, v: &Valu) -> Done {
        let (a, b) = (self.source_word(v, 0)?, self.source_word(v, 1)?);
        let (a, b) = if name.starts_with("v_subrev") { (b, a) } else { (a, b) };
        let sub = name.starts_with("v_sub");
        let (r, out) = if name.contains("_co_ci_") {
            let c = self.mask(v.src.get(2).unwrap_or(&Operand::Scalar { code: VCC, dwords: 1 }))?;
            if sub { self.sub_with(a, b, c) } else { self.add_with(a, b, c) }
        } else if sub {
            (self.f.u(Op::ISub, &[a, b]), self.f.b(Op::Borrow, &[a, b]))
        } else {
            (self.f.u(Op::IAdd, &[a, b]), self.f.b(Op::Carry, &[a, b]))
        };
        let r = if v.clamp {
            let end = self.word(if sub { 0 } else { u32::MAX });
            self.f.select(out, end, r)
        } else {
            r
        };
        let exec = self.exec();
        let out = self.f.and(exec, out);
        self.put(v, Value::Word(r))?;
        let to = v.carry.unwrap_or(Operand::Scalar { code: VCC, dwords: 1 });
        self.write_mask(&to, out);
        Ok(())
    }

    fn mad_long(&mut self, signed: bool, v: &Valu) -> Done {
        let (a, b) = (self.source_word(v, 0)?, self.source_word(v, 1)?);
        let [low, high] = self.scalar64(&v.src[2])?;
        let product = self.f.u(Op::IMul, &[a, b]);
        let top = self.f.u(if signed { Op::SMulHigh } else { Op::UMulHigh }, &[a, b]);
        let (r, up) = (self.f.u(Op::IAdd, &[product, low]), self.f.b(Op::Carry, &[product, low]));
        let (top, out) = self.add_with(top, high, up);
        let exec = self.exec();
        let out = self.f.and(exec, out);
        self.put(v, Value::Wide([r, top]))?;
        if let Some(to) = v.carry {
            self.write_mask(&to, out);
        }
        Ok(())
    }

    fn mixed(&mut self, rest: &str, v: &Valu) -> Done {
        let mut args = [self.f.float(0.0); 3];
        for (k, slot) in args.iter_mut().enumerate() {
            let half = v.opsel_hi >> k & 1 != 0;
            let f = if half {
                let h = self.picked_half(&v.src[k], v.opsel >> k & 1 != 0)?;
                self.f.cast(h, Ty::F32)
            } else {
                let w = self.scalar32(&v.src[k])?;
                self.f.cast(w, Ty::F32)
            };
            let f = if v.neg_hi >> k & 1 != 0 { self.f.f(Op::FAbs, &[f]) } else { f };
            *slot = if v.neg >> k & 1 != 0 { self.f.f(Op::FNeg, &[f]) } else { f };
        }
        let r = self.f.f(Op::Fma, &args);
        let r = if v.clamp { self.f.f(Op::FSat, &[r]) } else { r };
        let Some(Operand::Vector { reg, .. }) = v.dst else { return refuse("a mixed result in a scalar") };
        match rest {
            "_f32" => self.write(reg, r),
            "lo_f16" | "hi_f16" => {
                let cut = self.toward_zero();
                let h = self.to_half(r, cut);
                self.write_half(reg, rest.starts_with('h'), h);
            }
            _ => return refuse("a mixed form"),
        }
        Ok(())
    }

    fn paired(&mut self, base: &str, reg: u8, v: &Valu) -> Result<Option<V>, Refused> {
        const KEEPS_HALF_DENORMALS: u8 = 3 << 6;
        let (kind, count) = match base {
            "add" => (Pair::Add, 2),
            "mul" => (Pair::Mul, 2),
            "fma" | "fmac" => (Pair::Fma, 3),
            _ => return Ok(None),
        };
        let plain = self.opts.float_mode & KEEPS_HALF_DENORMALS == KEEPS_HALF_DENORMALS;
        let used = (1u8 << v.src.len()) - 1;
        if !plain || v.clamp || v.dpp.is_some() || v.sdwa.is_some() || self.toward_zero() || (v.neg ^ v.neg_hi) & used != 0 {
            return Ok(None);
        }
        let mut words = Vec::with_capacity(count);
        for op in &v.src {
            words.push(match *op {
                Operand::Const(code) if code != 253 => {
                    let bits = inline(code, if code < 240 { 32 } else { 16 }).ok_or(Refused("a special half source".into()))?;
                    self.word(bits as u32)
                }
                _ => self.scalar32(op)?,
            });
        }
        if words.len() < count {
            words.push(self.seen(Reg::Word(reg)));
        }
        let high = if base == "fmac" { [0, 7] } else { [v.opsel, v.opsel_hi] };
        let picks = Picks::new(high, v.neg & used);
        Ok(Some(self.f.u(Op::Paired(kind, picks), &words)))
    }

    fn packed(&mut self, rest: &str, v: &Valu) -> Done {
        let Some(Operand::Vector { reg, .. }) = v.dst else { return refuse("a packed result in a scalar") };
        if let Some((op, signed)) = match rest {
            "lshlrev_b16" => Some((Op::Shl, false)),
            "lshrrev_b16" => Some((Op::Shr, false)),
            "ashrrev_i16" => Some((Op::Sar, true)),
            _ => None,
        } {
            for lane in 0..2 {
                let sel = if lane == 0 { v.opsel } else { v.opsel_hi };
                let mut args = [self.word(0); 2];
                for (k, slot) in args.iter_mut().enumerate() {
                    let h = self.picked_half(&v.src[k], sel >> k & 1 != 0)?;
                    *slot = self.f.cast(h, Ty::U32);
                }
                let [n, value] = args;
                let (most, zero, sixteen) = (self.word(15), self.word(0), self.word(16));
                let n = self.f.u(Op::And, &[n, most]);
                let value = if signed { self.f.u(Op::SBits, &[value, zero, sixteen]) } else { value };
                let r = self.f.u(op, &[value, n]);
                let h = self.f.pure(Op::HalfOf(0), Ty::Half, &[r]);
                self.write_half(reg, lane == 1, h);
            }
            return Ok(());
        }
        let Some(base) = rest.strip_suffix("_f16") else { return Err(Refused(format!("v_pk_{rest} is not translated"))) };
        if let Some(word) = self.paired(base, reg, v)? {
            self.write(reg, word);
            return Ok(());
        }
        let mut out = [self.f.half(0.0); 2];
        for (lane, slot) in out.iter_mut().enumerate() {
            let sel = match (base, lane) {
                ("fmac", 0) => 0,
                ("fmac", _) => 7,
                (_, 0) => v.opsel,
                _ => v.opsel_hi,
            };
            let neg = if lane == 0 { v.neg } else { v.neg_hi };
            let n = v.src.len().max(if base == "fmac" { 3 } else { 0 });
            let mut args = Vec::new();
            for k in 0..n {
                let h = match v.src.get(k) {
                    Some(op) => self.picked_half(op, sel >> k & 1 != 0)?,
                    None => self.seen(if lane == 1 { Reg::High(reg) } else { Reg::Low(reg) }),
                };
                args.push(if neg >> k & 1 != 0 { self.f.pure(Op::FNeg, Ty::Half, &[h]) } else { h });
            }
            let op = match base {
                "add" => Op::FAdd,
                "mul" => Op::FMul,
                "min" => Op::FMin,
                "max" => Op::FMax,
                "fma" | "fmac" => Op::Fma,
                _ => return Err(Refused(format!("v_pk_{rest} is not translated"))),
            };
            let r = self.f.pure(op, Ty::Half, &args);
            let r = if v.clamp { self.f.pure(Op::FSat, Ty::Half, &[r]) } else { r };
            *slot = self.rounded(r);
        }
        self.write_half(reg, false, out[0]);
        self.write_half(reg, true, out[1]);
        Ok(())
    }

    fn convert(&mut self, rest: &str, v: &Valu) -> Done {
        let value = match rest {
            "f32_u32" => {
                let a = self.source_word(v, 0)?;
                self.f.f(Op::UToF, &[a])
            }
            "f32_i32" => {
                let a = self.source_word(v, 0)?;
                self.f.f(Op::SToF, &[a])
            }
            "f32_ubyte0" | "f32_ubyte1" | "f32_ubyte2" | "f32_ubyte3" => {
                let a = self.source_word(v, 0)?;
                let k = u32::from(rest.as_bytes()[rest.len() - 1] - b'0');
                let (at, n) = (self.word(8 * k), self.word(8));
                let byte = self.f.u(Op::UBits, &[a, at, n]);
                self.f.f(Op::UToF, &[byte])
            }
            "u32_f32" | "i32_f32" => {
                let a = self.source_float(v, 0)?;
                let r = self.f.u(if rest == "u32_f32" { Op::FToU } else { Op::FToS }, &[a]);
                return self.put(v, Value::Word(r));
            }
            "flr_i32_f32" | "rpi_i32_f32" => {
                let a = self.source_float(v, 0)?;
                let a = if rest == "flr_i32_f32" {
                    self.f.f(Op::Floor, &[a])
                } else {
                    let whole = self.f.f(Op::Floor, &[a]);
                    let less = self.f.f(Op::FNeg, &[whole]);
                    let was = std::mem::replace(&mut self.f.exact, true);
                    let rest = self.f.f(Op::FAdd, &[a, less]);
                    self.f.exact = was;
                    let (half, one, zero) = (self.f.float(0.5), self.f.float(1.0), self.f.float(0.0));
                    let up = self.f.b(Op::FCmp(Cmp::Ge, true), &[rest, half]);
                    let step = self.f.select(up, one, zero);
                    self.f.f(Op::FAdd, &[whole, step])
                };
                let r = self.f.u(Op::FToS, &[a]);
                return self.put(v, Value::Word(r));
            }
            "f16_f32" => {
                let a = self.source_float(v, 0)?;
                self.f.cast(a, Ty::Half)
            }
            "f32_f16" => {
                let a = self.source_half(v, 0)?;
                self.f.cast(a, Ty::F32)
            }
            "f16_u16" | "f16_i16" => {
                let signed = rest == "f16_i16";
                let a = self.source_short(v, 0, signed)?;
                let r = self.f.f(if signed { Op::SToF } else { Op::UToF }, &[a]);
                self.f.cast(r, Ty::Half)
            }
            "u16_f16" | "i16_f16" => {
                let a = self.source_half(v, 0)?;
                let a = self.f.cast(a, Ty::F32);
                let r = if rest == "u16_f16" {
                    let (r, most) = (self.f.u(Op::FToU, &[a]), self.word(0xffff));
                    self.f.u(Op::UMin, &[r, most])
                } else {
                    let (r, least, most) = (self.f.u(Op::FToS, &[a]), self.word(-0x8000i32 as u32), self.word(0x7fff));
                    let r = self.f.u(Op::SMax, &[r, least]);
                    self.f.u(Op::SMin, &[r, most])
                };
                return self.put(v, Value::Short(r));
            }
            "pkrtz_f16_f32" => {
                let (a, b) = (self.source_float(v, 0)?, self.source_float(v, 1)?);
                let (a, b) = (self.to_half(a, true), self.to_half(b, true));
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    let r = self.f.u(Op::PackHalves, &[a, b]);
                    return self.put(v, Value::Word(r));
                };
                self.write_half(reg, false, a);
                self.write_half(reg, true, b);
                return Ok(());
            }
            "pknorm_u16_f32" | "pknorm_i16_f32" => {
                let signed = rest.starts_with("pknorm_i");
                let (least, most) = (self.f.float(if signed { -1.0 } else { 0.0 }), self.f.float(1.0));
                let (scale, none) = (self.f.float(if signed { 32767.0 } else { 65535.0 }), self.f.float(0.0));
                let mut halves = [none; 2];
                for (k, half) in halves.iter_mut().enumerate() {
                    let a = self.source_float(v, k)?;
                    let nan = self.f.b(Op::FClass(3), &[a]);
                    let a = self.f.select(nan, none, a);
                    let a = self.f.f(Op::FMax, &[a, least]);
                    let a = self.f.f(Op::FMin, &[a, most]);
                    let a = self.f.f(Op::FMul, &[a, scale]);
                    let a = self.f.f(Op::Round, &[a]);
                    *half = self.f.u(if signed { Op::FToS } else { Op::FToU }, &[a]);
                }
                let low = self.word(0xffff);
                let low = self.f.u(Op::And, &[halves[0], low]);
                let r = self.f.u(Op::Insert(16, 16), &[low, halves[1]]);
                return self.put(v, Value::Word(r));
            }
            "pk_u16_u32" | "pk_i16_i32" => {
                let (a, b) = (self.source_word(v, 0)?, self.source_word(v, 1)?);
                let mut halves = [a, b];
                for half in &mut halves {
                    *half = if rest == "pk_u16_u32" {
                        let most = self.word(0xffff);
                        self.f.u(Op::UMin, &[*half, most])
                    } else {
                        let (least, most) = (self.word(i32::from(i16::MIN) as u32), self.word(0x7fff));
                        let v = self.f.u(Op::SMax, &[*half, least]);
                        self.f.u(Op::SMin, &[v, most])
                    };
                }
                let low = self.word(0xffff);
                let low = self.f.u(Op::And, &[halves[0], low]);
                let r = self.f.u(Op::Insert(16, 16), &[low, halves[1]]);
                return self.put(v, Value::Word(r));
            }
            "pk_u8_f32" => {
                let a = self.source_float(v, 0)?;
                let at = self.source_word(v, 1)?;
                let old = self.source_word(v, 2)?;
                let Some(at) = self.f.constant(at) else { return refuse("a byte placed at run time") };
                let top = self.f.float(255.0);
                let zero = self.f.float(0.0);
                let a = self.f.f(Op::FMax, &[a, zero]);
                let a = self.f.f(Op::FMin, &[a, top]);
                let a = self.f.f(Op::Round, &[a]);
                let byte = self.f.u(Op::FToU, &[a]);
                let r = self.f.u(Op::Insert(8 * (at & 3) as u8, 8), &[old, byte]);
                return self.put(v, Value::Word(r));
            }
            "off_f32_i4" => return refuse("v_cvt_off_f32_i4 is not translated"),
            _ => return Err(Refused(format!("v_cvt_{rest} is not translated"))),
        };
        self.put_float(v, value)
    }

    fn narrowed(&mut self, base: &str, a: V) -> V {
        if base.ends_with("_u24") {
            let low = self.word(0xff_ffff);
            return self.f.u(Op::And, &[a, low]);
        }
        if base.ends_with("_i24") {
            let (zero, n) = (self.word(0), self.word(24));
            return self.f.u(Op::SBits, &[a, zero, n]);
        }
        a
    }

    fn integer(&mut self, name: &str, v: &Valu) -> Done {
        let base = name.strip_prefix("v_").unwrap_or(name);
        if v.clamp {
            let (a, b) = match base {
                "add_nc_u32" | "add_u32" | "sub_nc_u32" | "sub_u32" => (self.source_word(v, 0)?, self.source_word(v, 1)?),
                "subrev_nc_u32" | "subrev_u32" => (self.source_word(v, 1)?, self.source_word(v, 0)?),
                _ => return Err(Refused(format!("{name} saturating"))),
            };
            let r = if base.starts_with("add") {
                let room = self.f.u(Op::Not, &[a]);
                let b = self.f.u(Op::UMin, &[b, room]);
                self.f.u(Op::IAdd, &[a, b])
            } else {
                let b = self.f.u(Op::UMin, &[a, b]);
                self.f.u(Op::ISub, &[a, b])
            };
            return self.put(v, Value::Word(r));
        }
        let binary = match base {
            "add_nc_u32" | "add_u32" => Some((Op::IAdd, false)),
            "sub_nc_u32" | "sub_u32" => Some((Op::ISub, false)),
            "subrev_nc_u32" | "subrev_u32" => Some((Op::ISub, true)),
            "mul_lo_u32" | "mul_lo_i32" | "mul_u32_u24" | "mul_i32_i24" => Some((Op::IMul, false)),
            "mul_hi_u32" | "mul_hi_u32_u24" => Some((Op::UMulHigh, false)),
            "mul_hi_i32" | "mul_hi_i32_i24" => Some((Op::SMulHigh, false)),
            "min_u32" => Some((Op::UMin, false)),
            "max_u32" => Some((Op::UMax, false)),
            "min_i32" => Some((Op::SMin, false)),
            "max_i32" => Some((Op::SMax, false)),
            "and_b32" => Some((Op::And, false)),
            "or_b32" => Some((Op::Or, false)),
            "xor_b32" => Some((Op::Xor, false)),
            _ => None,
        };
        if let Some((op, swapped)) = binary {
            let (a, b) = (self.source_word(v, 0)?, self.source_word(v, 1)?);
            let (a, b) = if swapped { (b, a) } else { (a, b) };
            let (a, b) = (self.narrowed(base, a), self.narrowed(base, b));
            if let Some(whole) = self.reduced(op, a, b) {
                return self.put(v, Value::Word(whole));
            }
            let r = self.f.u(op, &[a, b]);
            return self.put(v, Value::Word(r));
        }
        let three = |s: &mut Self| -> Result<[V; 3], Refused> {
            Ok([s.source_word(v, 0)?, s.source_word(v, 1)?, s.source_word(v, 2)?])
        };
        let r = match base {
            "lshlrev_b32" | "lshrrev_b32" | "ashrrev_i32" | "lshl_b32" | "lshr_b32" | "ashr_i32" => {
                let (a, b) = (self.source_word(v, 0)?, self.source_word(v, 1)?);
                let (n, x) = if base.contains("rev") { (a, b) } else { (b, a) };
                let op = if base.starts_with("lshl") {
                    Op::Shl
                } else if base.starts_with("lshr") {
                    Op::Shr
                } else {
                    Op::Sar
                };
                self.shift(op, x, n)
            }
            "lshlrev_b64" | "lshrrev_b64" | "ashrrev_i64" => {
                let n = self.scalar32(&v.src[0])?;
                let x = self.scalar64(&v.src[1])?;
                let op = match base {
                    "lshlrev_b64" => Op::Shl64,
                    "lshrrev_b64" => Op::Shr64,
                    _ => Op::Sar64,
                };
                let x = self.sign_literal(op, x, &v.src[1]);
                let r = self.shift64(op, x, n);
                return self.put(v, Value::Wide(r));
            }
            "not_b32" => {
                let a = self.source_word(v, 0)?;
                self.f.u(Op::Not, &[a])
            }
            "xnor_b32" => {
                let (a, b) = (self.source_word(v, 0)?, self.source_word(v, 1)?);
                let x = self.f.u(Op::Xor, &[a, b]);
                self.f.u(Op::Not, &[x])
            }
            "bfrev_b32" => {
                let a = self.source_word(v, 0)?;
                self.f.u(Op::Reverse, &[a])
            }
            "ffbl_b32" => {
                let a = self.source_word(v, 0)?;
                let low = self.f.u(Op::LowBit, &[a]);
                self.sun_cascade(a, low)
            }
            "ffbh_u32" => {
                let a = self.source_word(v, 0)?;
                self.leading(a)
            }
            "ffbh_i32" => {
                let a = self.source_word(v, 0)?;
                let k = self.word(31);
                let sign = self.f.u(Op::Sar, &[a, k]);
                let a = self.f.u(Op::Xor, &[a, sign]);
                self.leading(a)
            }
            "bcnt_u32_b32" => {
                let (a, b) = (self.source_word(v, 0)?, self.source_word(v, 1)?);
                let n = self.f.u(Op::BitCount, &[a]);
                self.f.u(Op::IAdd, &[n, b])
            }
            "bfm_b32" => {
                let (a, b) = (self.source_word(v, 0)?, self.source_word(v, 1)?);
                self.field_mask(a, b)
            }
            "add3_u32" => {
                let [a, b, c] = three(self)?;
                let x = self.f.u(Op::IAdd, &[a, b]);
                self.f.u(Op::IAdd, &[x, c])
            }
            "xad_u32" => {
                let [a, b, c] = three(self)?;
                let x = self.f.u(Op::Xor, &[a, b]);
                self.f.u(Op::IAdd, &[x, c])
            }
            "lshl_add_u32" | "lshl_or_b32" => {
                let [a, b, c] = three(self)?;
                let x = self.shift(Op::Shl, a, b);
                self.f.u(if base == "lshl_add_u32" { Op::IAdd } else { Op::Or }, &[x, c])
            }
            "add_lshl_u32" => {
                let [a, b, c] = three(self)?;
                let x = self.f.u(Op::IAdd, &[a, b]);
                self.shift(Op::Shl, x, c)
            }
            "and_or_b32" => {
                let [a, b, c] = three(self)?;
                let x = self.f.u(Op::And, &[a, b]);
                self.f.u(Op::Or, &[x, c])
            }
            "or3_b32" => {
                let [a, b, c] = three(self)?;
                let x = self.f.u(Op::Or, &[a, b]);
                self.f.u(Op::Or, &[x, c])
            }
            "xor3_b32" => {
                let [a, b, c] = three(self)?;
                let x = self.f.u(Op::Xor, &[a, b]);
                self.f.u(Op::Xor, &[x, c])
            }
            "mad_u32_u24" | "mad_i32_i24" => {
                let [a, b, c] = three(self)?;
                let (a, b) = (self.narrowed(base, a), self.narrowed(base, b));
                let x = self.f.u(Op::IMul, &[a, b]);
                self.f.u(Op::IAdd, &[x, c])
            }
            "mad_u32_u16" | "mad_i32_i16" => {
                let signed = base == "mad_i32_i16";
                let (a, b) = (self.source_short(v, 0, signed)?, self.source_short(v, 1, signed)?);
                let c = self.source_word(v, 2)?;
                let x = self.f.u(Op::IMul, &[a, b]);
                self.f.u(Op::IAdd, &[x, c])
            }
            "bfe_u32" | "bfe_i32" => {
                let [a, at, n] = three(self)?;
                let m = self.word(31);
                let (at, n) = (self.f.u(Op::And, &[at, m]), self.f.u(Op::And, &[n, m]));
                self.bits(base == "bfe_i32", a, at, n)
            }
            "bfi_b32" => {
                let [m, a, b] = three(self)?;
                if let Some(bits) = self.f.constant(m)
                    && bits != 0
                    && (bits >> bits.trailing_zeros()).trailing_ones() == bits.count_ones()
                {
                    let at = bits.trailing_zeros();
                    let shift = self.word(at);
                    let part = self.f.u(Op::Shr, &[a, shift]);
                    self.f.u(Op::Insert(at as u8, bits.count_ones() as u8), &[b, part])
                } else {
                    let x = self.f.u(Op::And, &[m, a]);
                    let keep = self.f.u(Op::Not, &[m]);
                    let y = self.f.u(Op::And, &[keep, b]);
                    self.f.u(Op::Or, &[x, y])
                }
            }
            "alignbit_b32" | "alignbyte_b32" => {
                let [hi, lo, n] = three(self)?;
                let n = if base == "alignbyte_b32" {
                    let three = self.word(3);
                    self.f.u(Op::Shl, &[n, three])
                } else {
                    n
                };
                let mask = self.word(31);
                let amount = self.f.u(Op::And, &[n, mask]);
                if let Some(n) = self.f.constant(amount) {
                    if n == 0 {
                        lo
                    } else {
                        let up = self.word(32 - n);
                        let x = self.f.u(Op::Shr, &[lo, amount]);
                        let y = self.f.u(Op::Shl, &[hi, up]);
                        self.f.u(Op::Or, &[x, y])
                    }
                } else {
                    self.shift64(Op::Shr64, [lo, hi], amount)[0]
                }
            }
            "perm_b32" => {
                let [high, low, picks] = three(self)?;
                let Some(picks) = self.f.constant(picks) else { return refuse("bytes picked at run time") };
                self.picked_bytes(high, low, picks)
            }
            "min3_u32" | "max3_u32" | "min3_i32" | "max3_i32" => {
                let [a, b, c] = three(self)?;
                let op = match base {
                    "min3_u32" => Op::UMin,
                    "max3_u32" => Op::UMax,
                    "min3_i32" => Op::SMin,
                    _ => Op::SMax,
                };
                let x = self.f.u(op, &[a, b]);
                self.f.u(op, &[x, c])
            }
            "med3_u32" | "med3_i32" => {
                let [a, b, c] = three(self)?;
                let (min, max) = if base == "med3_u32" { (Op::UMin, Op::UMax) } else { (Op::SMin, Op::SMax) };
                let value = |s: &Self, x: V| s.f.constant(x).map(|k| if base == "med3_u32" { i64::from(k) } else { i64::from(k as i32) });
                let all = [a, b, c];
                let fixed: Vec<usize> = (0..3).filter(|&k| value(self, all[k]).is_some()).collect();
                if let [p, q] = fixed[..] {
                    let free = all[3 - p - q];
                    let (lo, hi) = if value(self, all[p]) <= value(self, all[q]) { (all[p], all[q]) } else { (all[q], all[p]) };
                    let up = self.f.u(max, &[free, lo]);
                    self.f.u(min, &[up, hi])
                } else if self.clamps(a, b, c) {
                    let up = self.f.u(max, &[a, b]);
                    self.f.u(min, &[up, c])
                } else if let Some(free) = (0..3).find(|&k| (0..3).all(|j| j == k || self.f.uniform(all[j]))) {
                    let (p, q) = (all[(free + 1) % 3], all[(free + 2) % 3]);
                    let (lo, hi) = (self.f.u(min, &[p, q]), self.f.u(max, &[p, q]));
                    let up = self.f.u(max, &[all[free], lo]);
                    self.f.u(min, &[up, hi])
                } else {
                    let least = self.f.u(min, &[a, b]);
                    let most = self.f.u(max, &[a, b]);
                    let cap = self.f.u(min, &[most, c]);
                    self.f.u(max, &[least, cap])
                }
            }
            "pack_b32_f16" => {
                let (a, b) = (self.source_half(v, 0)?, self.source_half(v, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else { return refuse("halves packed in a scalar") };
                self.write_half(reg, false, a);
                self.write_half(reg, true, b);
                return Ok(());
            }
            "ldexp_f16" => return refuse("v_ldexp_f16 is not translated"),
            _ => return Err(Refused(format!("{name} is not translated"))),
        };
        self.put(v, Value::Word(r))
    }

    fn read_lane(&mut self, v: &Valu) -> Done {
        let Operand::Vector { reg, .. } = v.src[0] else { return refuse("a lane read from a scalar") };
        let lane = self.scalar32(&v.src[1])?;
        if let Some(k) = self.f.constant(lane).map(|k| k & if self.wave64 { 63 } else { 31 })
            && (self.spills.contains(&reg) || self.kept.contains(&(reg, k as u8)))
        {
            let slot = Reg::Slot(reg, k as u8);
            let held = self.read(slot);
            if !self.f.undefined(held) {
                return self.put(v, Value::Word(held));
            }
        }
        let a = self.read(Reg::Word(reg));
        let r = self.lane_value(a, lane);
        self.put(v, Value::Word(r))
    }

    fn at_lane(&self, mut a: V, lane: V) -> V {
        let last = if self.wave64 { 63 } else { 31 };
        let Some(lane) = self.f.constant(lane).map(|lane| lane & last) else { return a };
        while self.f.op(a) == Op::Select {
            let [c, x, rest] = [self.f.args(a)[0], self.f.args(a)[1], self.f.args(a)[2]];
            if self.f.op(c) != Op::UCmp(Cmp::Eq) || self.f.op(self.f.args(c)[0]) != Op::Input(Input::LaneInWave) {
                break;
            }
            let Some(own) = self.f.constant(self.f.args(c)[1]) else { break };
            a = if own == lane { x } else { rest };
        }
        a
    }

    fn lane_value(&mut self, a: V, lane: V) -> V {
        let a = self.at_lane(a, lane);
        if self.alone || self.even(a) {
            return a;
        }
        if let Op::Reduce(Reduce::UMin) = self.f.op(lane) {
            let mine = self.f.args(lane)[0];
            if self.f.op(mine) == Op::Select && self.f.op(self.f.args(mine)[1]) == Op::Input(Input::LaneInWave) {
                let mask = self.f.args(mine)[0];
                let v = self.f.anchor(self.at, Op::First, Ty::U32, &[a]);
                if !self.f.is(mask, 1) {
                    self.f.only_where(v, Some(mask));
                }
                return v;
            }
        }
        self.f.anchor(self.at, Op::ReadLane, Ty::U32, &[a, lane])
    }

    fn write_lane(&mut self, v: &Valu) -> Done {
        let Some(Operand::Vector { reg, .. }) = v.dst else { return refuse("a lane written to a scalar") };
        let value = self.scalar32(&v.src[0])?;
        let lane = self.scalar32(&v.src[1])?;
        if let Some(k) = self.f.constant(lane).map(|k| k & if self.wave64 { 63 } else { 31 })
            && (self.spills.contains(&reg) || self.kept.contains(&(reg, k as u8)))
        {
            self.define(Reg::Slot(reg, k as u8), value);
        }
        let last = self.word(if self.wave64 { 63 } else { 31 });
        let (own, place) = (self.lane(), self.f.u(Op::And, &[lane, last]));
        let here = self.f.b(Op::UCmp(Cmp::Eq), &[own, place]);
        let old = self.read(Reg::Word(reg));
        let word = self.f.select(here, value, old);
        self.set(reg, word);
        Ok(())
    }

    fn lane_count(&mut self, name: &str, v: &Valu) -> Done {
        let base = self.source_word(v, 1)?;
        let high = name.contains("_hi_");
        let whole = self.is_mask(&v.src[0]);
        let lane = self.lane();
        let limit = self.word(32);
        if matches!(v.src[0], Operand::Const(193)) {
            let n = match (self.wave64, high) {
                (false, false) => lane,
                (false, true) => self.word(0),
                (true, false) => self.f.u(Op::UMin, &[lane, limit]),
                (true, true) => {
                    let top = self.f.u(Op::UMax, &[lane, limit]);
                    self.f.u(Op::ISub, &[top, limit])
                }
            };
            let low = |s: &Self, v: V| s.f.op(v) == Op::UMin && s.f.args(v).contains(&lane);
            let rest = (self.wave64 && high && self.f.op(base) == Op::IAdd)
                .then(|| Args::from_slice(self.f.args(base)))
                .and_then(|of| (0..2).find(|&k| low(self, of[k])).map(|k| of[1 - k]));
            let r = if self.wave64 && high && low(self, base) {
                lane
            } else if let Some(rest) = rest {
                self.f.u(Op::IAdd, &[lane, rest])
            } else {
                self.f.u(Op::IAdd, &[n, base])
            };
            return self.put(v, Value::Word(r));
        }
        if whole {
            if high && self.wave64 {
                return self.put(v, Value::Word(base));
            }
            let code = match v.src[0] {
                Operand::Scalar { code, .. } => code,
                _ => return refuse("lanes counted under a mask"),
            };
            if self.alone {
                return self.put(v, Value::Word(base));
            }
            let mask = self.read(Reg::Mask(code));
            let n = self.f.anchor(self.at, Op::Prefix, Ty::U32, &[mask]);
            let r = self.f.u(Op::IAdd, &[n, base]);
            return self.put(v, Value::Word(r));
        }
        let word = self.source_word(v, 0)?;
        let one = self.word(1);
        let k = self.word(31);
        let at = self.f.u(Op::And, &[lane, k]);
        let top = self.f.u(Op::Shl, &[one, at]);
        let all = self.word(u32::MAX);
        let below = self.f.u(Op::IAdd, &[top, all]);
        let below = if self.wave64 {
            let upper = self.f.b(Op::UCmp(Cmp::Ge), &[lane, limit]);
            let zero = self.word(0);
            if high { self.f.select(upper, below, zero) } else { self.f.select(upper, all, below) }
        } else if high {
            self.word(0)
        } else {
            below
        };
        let bits = self.f.u(Op::And, &[word, below]);
        let n = self.f.u(Op::BitCount, &[bits]);
        let r = self.f.u(Op::IAdd, &[n, base]);
        self.put(v, Value::Word(r))
    }

    fn across(&mut self, v: &Valu, other: bool) -> Done {
        let a = self.raw32(&v.src[0])?;
        if self.alone || self.even(a) {
            return self.put(v, Value::Word(a));
        }
        let (b, c) = (self.scalar32(&v.src[1])?, self.scalar32(&v.src[2])?);
        let whole = (self.f.constant(b), self.f.constant(c));
        let same = matches!(self.partial.get(&self.bare(a)), Some(&(_, level, _)) if level >= 4)
            && matches!(whole, (Some(0), Some(0)) | (Some(u32::MAX), Some(u32::MAX)));
        if other && (same || whole == (Some(0x7654_3210), Some(0xfedc_ba98))) {
            let r = self.f.anchor(self.at, Op::LaneXor(16), Ty::U32, &[a]);
            return self.put(v, Value::Word(r));
        }
        let [row, place] = self.row_place();
        let (eight, seven, two, four) = (self.word(8), self.word(7), self.word(2), self.word(4));
        let high = self.f.b(Op::UCmp(Cmp::Ge), &[place, eight]);
        let list = self.f.select(high, c, b);
        let at = self.f.u(Op::And, &[place, seven]);
        let at = self.f.u(Op::Shl, &[at, two]);
        let pick = self.f.u(Op::UBits, &[list, at, four]);
        let base = if other {
            let sixteen = self.word(16);
            self.f.u(Op::Xor, &[row, sixteen])
        } else {
            row
        };
        let from = self.f.u(Op::Or, &[base, pick]);
        let r = self.shuffled(a, from);
        self.put(v, Value::Word(r))
    }

    fn reduction(op: Op) -> Option<Reduce> {
        Some(match op {
            Op::IAdd | Op::FAdd => Reduce::Add,
            Op::And => Reduce::And,
            Op::Or => Reduce::Or,
            Op::Xor => Reduce::Xor,
            Op::UMin => Reduce::UMin,
            Op::UMax => Reduce::UMax,
            Op::SMin => Reduce::SMin,
            Op::SMax => Reduce::SMax,
            Op::FMin => Reduce::Min,
            Op::FMax => Reduce::Max,
            _ => return None,
        })
    }

    fn bare(&self, mut v: V) -> V {
        while self.f.op(v) == Op::Bits {
            v = self.f.args(v)[0];
        }
        v
    }

    fn reduced(&mut self, op: Op, a: V, b: V) -> Option<V> {
        let kind = Self::reduction(op)?;
        let ty = self.f.ty(a);
        let (x, y) = (self.bare(a), self.bare(b));
        for (moved, kept) in [(x, y), (y, x)] {
            let step = match self.f.op(moved) {
                Op::QuadLane(0xb1) => 1,
                Op::QuadLane(0x4e) => 2,
                Op::LaneXor(4 | 7) => 3,
                Op::LaneXor(8 | 15) => 4,
                Op::LaneXor(16) => 5,
                _ => continue,
            };
            if self.bare(self.f.args(moved)[0]) != kept {
                continue;
            }
            let from = if step == 1 {
                kept
            } else {
                match self.partial.get(&kept) {
                    Some(&(from, level, k)) if level + 1 == step && k == kind => from,
                    _ => continue,
                }
            };
            let word = if step == 5 {
                let from = self.f.cast(from, ty);
                let op = if self.wave64 { Op::ReduceHalf(kind) } else { Op::Reduce(kind) };
                self.f.anchor(self.at, op, ty, &[from])
            } else {
                self.f.pure(op, ty, &[a, b])
            };
            let bare = self.bare(word);
            self.partial.insert(bare, (from, step, kind));
            return Some(word);
        }
        None
    }

    pub fn m0(&mut self) -> V {
        self.read(Reg::Scalar(M0))
    }
}
