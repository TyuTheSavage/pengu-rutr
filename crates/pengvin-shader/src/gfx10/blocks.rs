use super::{control, isa, Fields, Flow, Instruction, Operand};
use crate::ShaderError;
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Cond {
    Op(&'static str),
    Variant(u32),
    Guarded(u32, &'static str),
}

#[derive(Debug, Clone)]
pub enum Terminator {
    Jump(usize),
    Branch {
        cond_op: Cond,
        taken: usize,
        not_taken: usize,
    },
    Call {
        dst_sgpr: u8,
        target: usize,
        ret_block: usize,
    },
    IndirectJump {
        src_sgpr: u8,
    },
    End,
}

impl Terminator {
    pub(crate) fn returns<'a>(terms: impl ExactSizeIterator<Item = &'a Self>) -> Vec<usize> {
        let n = terms.len();
        terms.filter_map(|t| match *t {
            Self::Call { ret_block, .. } if ret_block < n => Some(ret_block),
            _ => None,
        }).collect()
    }

    pub(crate) fn outgoing<'a>(&'a self, returns: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
        let (first, rest): (Option<usize>, &[usize]) = match self {
            Self::End => (None, &[]),
            Self::Jump(b) | Self::Call { target: b, .. } => (Some(*b), &[]),
            Self::Branch { taken, not_taken, .. } => ((*taken != *not_taken).then_some(*taken), std::slice::from_ref(not_taken)),
            Self::IndirectJump { .. } => (None, returns),
        };
        first.into_iter().chain(rest.iter().copied())
    }
}

pub(crate) struct Forward<S, F> {
    pub inputs: Vec<Option<S>>,
    pending: Vec<usize>,
    queued: Vec<bool>,
    join: F,
}

impl<S: Clone, F: FnMut(usize, &mut S, &S) -> bool> Forward<S, F> {
    pub fn new(n: usize, entry: S, join: F) -> Self {
        let mut walk = Self { inputs: vec![None; n], pending: Vec::new(), queued: vec![false; n], join };
        walk.send(0, &entry);
        walk
    }

    pub fn next(&mut self) -> Option<(usize, S)> {
        let b = self.pending.pop()?;
        self.queued[b] = false;
        Some((b, self.inputs[b].clone().unwrap()))
    }

    pub fn earliest(&mut self) -> Option<(usize, S)> {
        let at = (0..self.pending.len()).min_by_key(|&at| self.pending[at])?;
        let last = self.pending.len() - 1;
        self.pending.swap(at, last);
        self.next()
    }

    pub fn send(&mut self, next: usize, state: &S) {
        let Some(slot) = self.inputs.get_mut(next) else { return };
        if let Some(old) = slot {
            if !(self.join)(next, old, state) {
                return;
            }
        } else {
            *slot = Some(state.clone());
        }
        if !self.queued[next] {
            self.pending.push(next);
            self.queued[next] = true;
        }
    }
}

fn flood(mut stack: Vec<usize>, edges: &[Vec<usize>]) -> Vec<bool> {
    let mut seen = vec![false; edges.len()];
    while let Some(b) = stack.pop() {
        if !std::mem::replace(&mut seen[b], true) {
            stack.extend(&edges[b]);
        }
    }
    seen
}

pub(crate) fn endless<'a>(terms: impl Iterator<Item = &'a Terminator>) -> Vec<(usize, Terminator)> {
    let terms: Vec<&Terminator> = terms.collect();
    let returns = Terminator::returns(terms.iter().copied());
    let out: Vec<Vec<usize>> = terms.iter().map(|term| term.outgoing(&returns).collect()).collect();
    let mut into = vec![Vec::new(); out.len()];
    for (b, ways) in out.iter().enumerate() {
        ways.iter().for_each(|&to| into[to].push(b));
    }
    let ends = flood((0..out.len()).filter(|&b| out[b].is_empty()).collect(), &into);
    let mut freed = Vec::new();
    for b in (0..out.len()).filter(|&b| ends[b]) {
        let (head, skip) = match *terms[b] {
            Terminator::Branch { cond_op: Cond::Op("s_cbranch_execz"), taken, not_taken } => (not_taken, taken),
            Terminator::Branch { cond_op: Cond::Op("s_cbranch_execnz"), taken, not_taken } => (taken, not_taken),
            _ => continue,
        };
        if ends[head] {
            continue;
        }
        let inside = flood(vec![head], &out);
        let way = |to: usize| if to == head { skip } else { to };
        for &latch in into[head].iter().filter(|&&p| inside[p]) {
            let term = match *terms[latch] {
                Terminator::Jump(to) => Terminator::Jump(way(to)),
                Terminator::Branch { cond_op, taken, not_taken } => {
                    Terminator::Branch { cond_op, taken: way(taken), not_taken: way(not_taken) }
                }
                _ => continue,
            };
            freed.push((latch, term));
        }
    }
    freed
}

pub(crate) struct Block {
    pub range: Range<usize>,
    pub body_len: usize,
    pub term: Terminator,
}

pub(crate) fn split(insts: &[Instruction], len: usize, wave64: bool) -> Result<Vec<Block>, ShaderError> {
    let mut starts = vec![false; insts.len() + 1];
    starts[0] = true;
    let mut exits = Vec::new();
    for (k, inst) in insts.iter().enumerate() {
        let flow = control(inst, len, |at| insts[..insts.partition_point(|i| i.offset < at)].last())?;
        if flow == Flow::Next {
            continue;
        }
        if let Flow::Jump(t) | Flow::Branch(t) = flow {
            let target = insts.binary_search_by_key(&t, |i| i.offset)
                .map_err(|_| isa(inst.offset, "missing branch target"))?;
            starts[target] = true;
        }
        starts[k + 1] = true;
        exits.push((k, flow));
    }
    let mut blocks: Vec<_> = (0..insts.len()).filter(|&k| starts[k]).map(|k| Block {
        range: k..k, body_len: 0, term: Terminator::End,
    }).collect();
    let mut exits = exits.into_iter().peekable();
    for b in 0..blocks.len() {
        let next = blocks.get(b + 1).map(|block| block.range.start);
        let end = next.unwrap_or(insts.len());
        let target = |off| blocks.binary_search_by_key(&off, |blk| insts[blk.range.start].offset).unwrap();
        let tail = exits.next_if(|&(k, _)| k + 1 == end);
        let term = match tail {
            None => next.map_or(Terminator::End, |_| Terminator::Jump(b + 1)),
            Some((_, Flow::Jump(t))) => Terminator::Jump(target(t)),
            Some((k, Flow::Branch(t))) if insts[k].name() == Some("s_call_b64") => {
                let dst_sgpr = match insts[k].fields(wave64) {
                    Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. } => code,
                    _ => 0,
                };
                Terminator::Call { dst_sgpr, target: target(t), ret_block: next.map_or(usize::MAX, |_| b + 1) }
            }
            Some((k, Flow::Branch(t))) => Terminator::Branch {
                cond_op: Cond::Op(insts[k].name().unwrap()),
                taken: target(t), not_taken: next.map_or_else(|| target(t), |_| b + 1),
            },
            Some((k, Flow::Stop)) if insts[k].name() == Some("s_setpc_b64") => {
                let src_sgpr = match insts[k].fields(wave64) {
                    Fields::Sop { src, .. } => match src.first() {
                        Some(&Operand::Scalar { code, .. }) => code,
                        _ => 0,
                    },
                    _ => 0,
                };
                Terminator::IndirectJump { src_sgpr }
            }
            Some((_, Flow::Stop)) => Terminator::End,
            Some((_, Flow::Next)) => unreachable!(),
        };
        let block = &mut blocks[b];
        block.range.end = end;
        block.body_len = block.range.len() - usize::from(tail.is_some());
        block.term = term;
    }
    Ok(blocks)
}
