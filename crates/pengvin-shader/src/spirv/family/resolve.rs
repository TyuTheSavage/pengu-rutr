use crate::spirv::cfg::Cond;
use crate::gfx10::effects;
use crate::gfx10::{Fields, Operand};

use super::super::cfg::Terminator::{Branch, End, Jump};
use super::super::cfg::{BasicBlock, Cfg, Region};

const CMPX_GT_U32: u32 = 0x7da8_0102;
const SAVE_EXEC: u32 = 0xbeea_037e;
const RESTORE_EXEC: u32 = 0xbefe_036a;
const VCC: usize = 106;

struct Entry {
    branch: usize,
    exit: usize,
    end: usize,
}

fn entry(code: &[u8]) -> Option<Entry> {
    let word = |at: usize| Some(u32::from_le_bytes(code.get(at..)?.first_chunk().copied()?));
    for at in [0, 12, 24] {
        if word(at)? >> 16 != 0xd580 || word(at + 4)? >> 18 != 0xff {
            return None;
        }
    }
    if word(136)? != CMPX_GT_U32 {
        return None;
    }
    let branch = match (word(140)?, word(144)?) {
        (x, _) if x >> 16 == 0xbf88 => 140,
        (SAVE_EXEC, 0xbf88_0010) if word(212)? == RESTORE_EXEC => 216,
        (SAVE_EXEC, 0xbf88_0019) if word(248)? == RESTORE_EXEC => 252,
        _ => return None,
    };
    let op = word(branch)?;
    if op >> 16 != 0xbf88 {
        return None;
    }
    let target = |at: usize, op: u32| {
        (at + 4)
            .checked_add_signed(4 * isize::from(op as i16))
            .filter(|&dst| dst > branch + 4)
    };
    let exit = target(branch, op)?;
    let end = match word(exit)? {
        0xbf81_0000 => exit,
        jump if branch == 216 && jump >> 16 == 0xbf82 => {
            let end = target(exit, jump)?;
            (word(end)? == 0xbf81_0000).then_some(end)?
        }
        _ => return None,
    };
    Some(Entry { branch, exit, end })
}

pub fn resolve_prefix(code: &[u8]) -> Option<&[u8]> {
    code.get(36..entry(code)?.branch)
}

fn preserves_mask(load: &BasicBlock) -> Option<()> {
    let mut saved = [false; 128];
    saved[VCC] = true;
    for inst in &load.insts {
        let name = inst.name()?;
        let fields = inst.fields(false);
        if effects::exec(inst, &fields, name, false).write {
            return None;
        }
        let writes = effects::sgprs(&fields, name, false).write;
        let mut copy = None;
        if name == "s_mov_b32"
            && let Fields::Sop {
                dst: Some(Operand::Scalar { code: to, .. }),
                src,
                ..
            } = fields
            && let [Operand::Scalar { code: from, .. }] = src.as_slice()
            && saved[usize::from(*from)]
        {
            copy = Some(usize::from(to));
        }
        for (reg, slot) in saved.iter_mut().enumerate() {
            if writes.has(reg) {
                *slot = copy == Some(reg);
            }
        }
    }
    saved[VCC].then_some(())
}

pub(in crate::spirv) fn resolve_head(code: &[u8], cfg: &Cfg) -> Option<(usize, Region)> {
    let proof = entry(code)?;
    let blocks = &cfg.blocks;
    let entry = blocks.first()?;
    if entry.offset != 0
        || !entry
            .insts
            .iter()
            .any(|i| i.offset == 136 && i.name() == Some("v_cmpx_gt_u32"))
    {
        return None;
    }
    let mut head = Vec::new();
    let header = if proof.branch == 140 {
        0
    } else {
        let Branch {
            cond_op: Cond::Op("s_cbranch_execz"),
            taken: 2,
            not_taken: 1,
        } = entry.term
        else {
            return None;
        };
        let load = blocks.get(1)?;
        let Jump(2) = load.term else { return None };
        let check = blocks.get(2)?;
        if entry.insts.last()?.offset != 140
            || load.offset != 148
            || check.offset != proof.branch - 4
            || check.insts.len() != 1
            || check.insts[0].name() != Some("s_mov_b32")
        {
            return None;
        }
        preserves_mask(load)?;
        head.push(Region::If {
            header: 0,
            cond_op: Cond::Op("s_cbranch_execz"),
            then_body: Box::new(Region::Seq(Vec::new())),
            else_body: Some(Box::new(Region::Block(1))),
        });
        2
    };
    let Branch {
        cond_op: Cond::Op("s_cbranch_execz"),
        taken,
        not_taken,
    } = blocks[header].term
    else {
        return None;
    };
    let first = header + 1;
    if not_taken != first || blocks.get(first)?.offset != proof.branch + 4 {
        return None;
    }
    let exit = blocks.get(taken)?;
    if exit.offset != proof.exit || !exit.insts.is_empty() {
        return None;
    }
    let end = if proof.exit == proof.end {
        exit
    } else {
        let Jump(to) = exit.term else { return None };
        blocks.get(to)?
    };
    if end.offset != proof.end || !matches!(end.term, End) || !end.insts.is_empty() {
        return None;
    }
    let body = first..blocks.len();
    for block in &blocks[first..] {
        match block.term {
            Jump(to) if body.contains(&to) => {}
            Branch {
                taken, not_taken, ..
            } if body.contains(&taken) && body.contains(&not_taken) => {}
            End => {}
            _ => return None,
        }
    }
    head.push(Region::If {
        header,
        cond_op: Cond::Op("s_cbranch_execz"),
        then_body: Box::new(Region::Return),
        else_body: None,
    });
    Some((first, Region::Seq(head)))
}
