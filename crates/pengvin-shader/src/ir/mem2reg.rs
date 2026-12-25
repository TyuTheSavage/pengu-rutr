use std::collections::HashMap;

use super::flow::{Flow, blocks_of, functions};
use super::ops::*;
use super::{Code, Module, opaque_ids, resolve, value_operands, values};

#[derive(Default)]
pub(crate) struct Registers {
    pub initial: Vec<(u32, u32)>,
    pub inputs: HashMap<u32, u32>,
    pub outputs: HashMap<u32, HashMap<u32, u32>>,
}

struct CandidateVar {
    var_id: u32,
    var_k: usize,
    pointee_ty: u32,
    init_id: Option<u32>,
    eligible: bool,
    load_count: u32,
}

struct PendingPhi {
    phi_id: u32,
    res_ty: u32,
    var_live_idx: usize,
    incomings: Vec<(u32, u32)>,
    dropped: bool,
}

#[inline]
fn bit_get(bits: &[u64], idx: usize) -> bool {
    (bits[idx / 64] & (1u64 << (idx % 64))) != 0
}

#[inline]
fn bit_set(bits: &mut [u64], idx: usize) {
    bits[idx / 64] |= 1u64 << (idx % 64);
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Promote {
    pub keep_across_loops: bool,
    pub undefined: bool,
}

pub(super) fn run(module: &mut Module, promote: Promote, registers: Option<(u32, &Registers)>) {
    let bound = module.bound as usize;
    let mut pointee: HashMap<u32, u32> = HashMap::new();
    for (inst, args) in module.decls.iter() {
        if inst.op == OP_TYPE_POINTER {
            pointee.insert(inst.id, args[1]);
        }
    }
    let mut decorated = vec![false; bound];
    for (inst, args) in module.annotations.iter() {
        if matches!(inst.op, OP_DECORATE | OP_DECORATE_ID)
            && let Some(d) = decorated.get_mut(args[0] as usize)
        {
            *d = true;
        }
    }
    let code = &module.functions;
    let mut pinned = vec![false; bound];
    opaque_ids(code, &mut pinned);

    let mut next_id = module.bound;
    let mut replace = vec![0u32; bound];
    let mut drop_inst = vec![false; code.len()];
    let mut dropped_ids = vec![false; bound];
    let mut label_phis: HashMap<usize, Vec<PendingPhi>> = HashMap::new();
    let mut any_changed = false;
    let mut undefined: HashMap<u32, u32> = HashMap::new();
    let mut settled: Vec<(usize, u32)> = Vec::new();

    for (fn_begin, fn_end) in functions(code) {
        let blocks = blocks_of(code, fn_begin, fn_end);
        if blocks.is_empty() {
            continue;
        }
        let nblk = blocks.len();
        let flow = Flow::new(blocks);
        let df = flow.frontiers();
        let Flow { blocks, rpo, reachable, children: dom_children, .. } = flow;
        let blocked_phis: Vec<bool> = blocks
            .iter()
            .map(|b| {
                b.preds.iter().any(|&p| !reachable[p])
                    || promote.keep_across_loops
                        && code.insts[b.start..b.end].iter().any(|inst| inst.op == OP_LOOP_MERGE)
            })
            .collect();

        let mut cands: Vec<CandidateVar> = Vec::new();
        let mut var_to_cand: HashMap<u32, usize> = HashMap::new();
        for k in blocks[0].start + 1..blocks[0].end {
            let inst = &code.insts[k];
            let (OP_VARIABLE, [SC_FUNCTION, init @ ..]) = (inst.op, code.args(inst)) else { continue };
            let Some(&pointee_ty) = pointee.get(&inst.ty) else { continue };
            if decorated[inst.id as usize] || pinned[inst.id as usize] {
                continue;
            }
            var_to_cand.insert(inst.id, cands.len());
            cands.push(CandidateVar {
                var_id: inst.id,
                var_k: k,
                pointee_ty,
                init_id: init.first().copied().or_else(|| {
                    promote.undefined.then(|| {
                        *undefined.entry(pointee_ty).or_insert_with(|| {
                            next_id += 1;
                            next_id - 1
                        })
                    })
                }),
                eligible: true,
                load_count: 0,
            });
        }
        let file = registers
            .filter(|&(label, _)| label == blocks[0].label)
            .map(|(_, file)| file);
        if cands.is_empty() && file.is_none() {
            continue;
        }

        for (bi, blk) in blocks.iter().enumerate() {
            for inst in &code.insts[blk.start + 1..blk.end] {
                match (inst.op, code.args(inst)) {
                    (OP_VARIABLE, _) => {}
                    (OP_LOAD, &[ptr]) => {
                        if let Some(&ci) = var_to_cand.get(&ptr) {
                            if !reachable[bi] || decorated[inst.id as usize] || pinned[inst.id as usize] {
                                cands[ci].eligible = false;
                            } else {
                                cands[ci].load_count += 1;
                            }
                        }
                    }
                    (OP_STORE, &[ptr, value]) => {
                        if let Some(&ci) = var_to_cand.get(&value) {
                            cands[ci].eligible = false;
                        }
                        if let Some(&ci) = var_to_cand.get(&ptr)
                            && !reachable[bi]
                        {
                            cands[ci].eligible = false;
                        }
                    }
                    (op, args) => {
                        for w in values(op, args) {
                            if let Some(&ci) = var_to_cand.get(&w) {
                                cands[ci].eligible = false;
                            }
                        }
                    }
                }
            }
        }

        let mut write_only_cands: Vec<usize> = Vec::new();
        let mut live_cands: Vec<usize> = Vec::new();
        let mut cand_to_live: Vec<usize> = vec![usize::MAX; cands.len()];
        for (ci, c) in cands.iter().enumerate() {
            if !c.eligible {
                continue;
            }
            if c.load_count == 0 {
                write_only_cands.push(ci);
            } else {
                cand_to_live[ci] = live_cands.len();
                live_cands.push(ci);
            }
        }

        if !write_only_cands.is_empty() {
            let mut is_wo = vec![false; cands.len()];
            for &ci in &write_only_cands {
                is_wo[ci] = true;
                drop_inst[cands[ci].var_k] = true;
                dropped_ids[cands[ci].var_id as usize] = true;
                any_changed = true;
            }
            for blk in &blocks {
                for k in (blk.start + 1)..blk.end {
                    let inst = &code.insts[k];
                    if let (OP_STORE, [ptr, _]) = (inst.op, code.args(inst))
                        && var_to_cand.get(ptr).is_some_and(|&ci| is_wo[ci])
                    {
                        drop_inst[k] = true;
                    }
                }
            }
        }

        let first_reg = live_cands.len();
        let registers = file.map_or(&[][..], |f| f.initial.as_slice());
        let register_input = |id: u32| {
            file.and_then(|f| f.inputs.get(&id)).map(|&slot| first_reg + slot as usize)
        };
        let m = first_reg + registers.len();
        if m == 0 {
            continue;
        }

        let wpb = m.div_ceil(64);
        let mut use_before_def = vec![0u64; nblk * wpb];
        let mut def_in = vec![0u64; nblk * wpb];
        let mut def_blocks: Vec<Vec<usize>> = vec![Vec::new(); m];

        for &bi in &rpo {
            let blk = &blocks[bi];
            let base = bi * wpb;
            for &slot in file.and_then(|file| file.outputs.get(&blk.label)).into_iter().flat_map(HashMap::keys) {
                let li = first_reg + slot as usize;
                bit_set(&mut def_in[base..base + wpb], li);
                def_blocks[li].push(bi);
            }
            for inst in &code.insts[blk.start + 1..blk.end] {
                if inst.op == OP_COPY_OBJECT && let Some(li) = register_input(inst.id) {
                    bit_set(&mut use_before_def[base..base + wpb], li);
                    continue;
                }
                let (ptr, load) = match (inst.op, code.args(inst)) {
                    (OP_LOAD, [ptr]) => (ptr, true),
                    (OP_STORE, [ptr, _]) => (ptr, false),
                    _ => continue,
                };
                let Some(&ci) = var_to_cand.get(ptr) else { continue };
                let li = cand_to_live[ci];
                if li == usize::MAX || bit_get(&def_in[base..base + wpb], li) {
                    continue;
                }
                if load {
                    bit_set(&mut use_before_def[base..base + wpb], li);
                } else {
                    bit_set(&mut def_in[base..base + wpb], li);
                    def_blocks[li].push(bi);
                }
            }
        }

        let mut live_in = use_before_def.clone();
        let mut live_out = vec![0u64; nblk * wpb];
        let mut changed = true;
        while changed {
            changed = false;
            for &bi in rpo.iter().rev() {
                let base = bi * wpb;
                for &s in &blocks[bi].succs {
                    if !reachable[s] {
                        continue;
                    }
                    let sbase = s * wpb;
                    for w in 0..wpb {
                        live_out[base + w] |= live_in[sbase + w];
                    }
                }
                for w in 0..wpb {
                    let new_in = use_before_def[base + w] | (live_out[base + w] & !def_in[base + w]);
                    if new_in != live_in[base + w] {
                        live_in[base + w] = new_in;
                        changed = true;
                    }
                }
            }
        }

        let mut live_active = vec![true; m];
        for (li, &ci) in live_cands.iter().enumerate() {
            if cands[ci].init_id.is_none() && bit_get(&live_in[0..wpb], li) {
                live_active[li] = false;
            }
        }

        let mut block_phi_vars: Vec<Vec<usize>> = vec![Vec::new(); nblk];
        let mut has_phi_mark = vec![0u32; nblk];
        let mut mark_gen = 0u32;
        let mut wl = Vec::new();

        for li in 0..m {
            if !live_active[li] {
                continue;
            }
            mark_gen += 1;
            wl.clear();
            for &db in &def_blocks[li] {
                wl.push(db);
            }
            let mut placed: Vec<usize> = Vec::new();
            let mut ok = true;
            while let Some(b) = wl.pop() {
                for &y in &df[b] {
                    if has_phi_mark[y] == mark_gen {
                        continue;
                    }
                    if !bit_get(&live_in[y * wpb..(y + 1) * wpb], li) {
                        continue;
                    }
                    if li < first_reg && blocked_phis[y] {
                        ok = false;
                        break;
                    }
                    has_phi_mark[y] = mark_gen;
                    placed.push(y);
                    if !bit_get(&def_in[y * wpb..(y + 1) * wpb], li) {
                        wl.push(y);
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                live_active[li] = false;
            } else {
                for y in placed {
                    block_phi_vars[y].push(li);
                }
            }
        }

        if !live_active.iter().any(|&a| a) {
            continue;
        }

        let mut fn_phis: Vec<PendingPhi> = Vec::new();
        let mut block_phi_indices: Vec<Vec<usize>> = vec![Vec::new(); nblk];
        for (bi, vars) in block_phi_vars.iter().enumerate() {
            for &li in vars {
                let phi_id = next_id;
                next_id += 1;
                let idx = fn_phis.len();
                let mut incomings = Vec::with_capacity(blocks[bi].preds.len());
                let res_ty = if li < first_reg {
                    cands[live_cands[li]].pointee_ty
                } else {
                    let (ty, init) = registers[li - first_reg];
                    for &p in &blocks[bi].preds {
                        if !reachable[p] {
                            incomings.push((init, blocks[p].label));
                        }
                    }
                    ty
                };
                fn_phis.push(PendingPhi {
                    phi_id,
                    res_ty,
                    var_live_idx: li,
                    incomings,
                    dropped: false,
                });
                block_phi_indices[bi].push(idx);
            }
        }
        if (next_id as usize) > replace.len() {
            replace.resize(next_id as usize, 0);
        }

        let mut current_val: Vec<u32> = live_cands
            .iter()
            .map(|&ci| cands[ci].init_id.unwrap_or(0))
            .chain(registers.iter().map(|&(_, value)| value))
            .collect();
        let mut undo: Vec<(usize, u32)> = Vec::new();
        enum Frame {
            Enter(usize),
            Leave(usize),
        }
        let mut dfs: Vec<Frame> = vec![Frame::Enter(0)];

        while let Some(frame) = dfs.pop() {
            match frame {
                Frame::Leave(mark) => {
                    while undo.len() > mark {
                        if let Some((li, prev)) = undo.pop() {
                            current_val[li] = prev;
                        }
                    }
                }
                Frame::Enter(b) => {
                    let mark = undo.len();
                    dfs.push(Frame::Leave(mark));

                    for &pi in &block_phi_indices[b] {
                        let li = fn_phis[pi].var_live_idx;
                        let phi_id = fn_phis[pi].phi_id;
                        undo.push((li, current_val[li]));
                        current_val[li] = phi_id;
                    }

                    let blk = &blocks[b];
                    for k in (blk.start + 1)..blk.end {
                        let inst = &code.insts[k];
                        if inst.op == OP_COPY_OBJECT && let Some(li) = register_input(inst.id) {
                            let id = inst.id as usize;
                            let value = resolve(&replace, current_val[li]);
                            if pinned[id] || decorated[id] {
                                settled.push((k, value));
                            } else {
                                replace[id] = value;
                                drop_inst[k] = true;
                                dropped_ids[id] = true;
                            }
                            any_changed = true;
                            continue;
                        }
                        let (ptr, stored) = match (inst.op, code.args(inst)) {
                            (OP_LOAD, &[ptr]) => (ptr, None),
                            (OP_STORE, &[ptr, value]) => (ptr, Some(value)),
                            _ => continue,
                        };
                        let Some(&ci) = var_to_cand.get(&ptr) else { continue };
                        let li = cand_to_live[ci];
                        if li == usize::MAX || !live_active[li] {
                            continue;
                        }
                        drop_inst[k] = true;
                        any_changed = true;
                        if let Some(value) = stored {
                            undo.push((li, current_val[li]));
                            current_val[li] = resolve(&replace, value);
                        } else {
                            let value = resolve(&replace, current_val[li]);
                            debug_assert_ne!(value, 0, "live promoted load had undefined value");
                            replace[inst.id as usize] = value;
                            dropped_ids[inst.id as usize] = true;
                        }
                    }

                    if let Some(out) = file.and_then(|f| f.outputs.get(&blk.label)) {
                        for (&slot, &value) in out {
                            let li = first_reg + slot as usize;
                            undo.push((li, current_val[li]));
                            current_val[li] = resolve(&replace, value);
                        }
                    }
                    let b_lbl = blk.label;
                    for &s in &blk.succs {
                        for &pi in &block_phi_indices[s] {
                            let li = fn_phis[pi].var_live_idx;
                            let val = resolve(&replace, current_val[li]);
                            debug_assert_ne!(val, 0, "pruned phi incoming had undefined value");
                            fn_phis[pi].incomings.push((val, b_lbl));
                        }
                    }

                    for &child in dom_children[b].iter().rev() {
                        dfs.push(Frame::Enter(child));
                    }
                }
            }
        }

        let mut phi_changed = true;
        while phi_changed {
            phi_changed = false;
            for phi in &mut fn_phis {
                if phi.dropped {
                    continue;
                }
                let mut unique: Option<u32> = None;
                let mut trivial = true;
                for &(val, _) in &phi.incomings {
                    let r = resolve(&replace, val);
                    if r == phi.phi_id {
                        continue;
                    }
                    match unique {
                        None => unique = Some(r),
                        Some(u) if u == r => {}
                        Some(_) => {
                            trivial = false;
                            break;
                        }
                    }
                }
                if trivial
                    && let Some(target) = unique
                    && target != 0
                {
                    replace[phi.phi_id as usize] = target;
                    phi.dropped = true;
                    phi_changed = true;
                }
            }
        }

        for (li, &ci) in live_cands.iter().enumerate() {
            if live_active[li] {
                drop_inst[cands[ci].var_k] = true;
                dropped_ids[cands[ci].var_id as usize] = true;
                any_changed = true;
            }
        }

        let mut phi_slots: Vec<Option<PendingPhi>> = fn_phis.into_iter().map(Some).collect();
        for (bi, pis) in block_phi_indices.into_iter().enumerate() {
            let mut kept_phis = Vec::new();
            for pi in pis {
                if let Some(phi) = phi_slots[pi].take()
                    && !phi.dropped
                {
                    kept_phis.push(phi);
                }
            }
            if !kept_phis.is_empty() {
                label_phis.insert(blocks[bi].start, kept_phis);
            }
        }
    }

    for (ty, id) in undefined {
        module.decls.push(OP_UNDEF, ty, id, &[]);
    }
    module.bound = next_id;
    if !any_changed {
        return;
    }

    for (k, value) in settled {
        module.functions.args_mut(k)[0] = value;
    }
    let code = &module.functions;
    let mut out = Code::with_capacity(code.len());
    for (k, inst) in code.insts.iter().enumerate() {
        if drop_inst[k] {
            continue;
        }
        out.copy(code, inst);
        let at = out.len() - 1;
        let args = out.args_mut(at);
        if let Some(read) = value_operands(inst.op, args.len()) {
            for i in read {
                args[i] = resolve(&replace, args[i]);
            }
        }
        for phi in label_phis.get(&k).into_iter().flatten() {
            let edges: Vec<u32> =
                phi.incomings.iter().flat_map(|&(value, from)| [resolve(&replace, value), from]).collect();
            out.push(OP_PHI, phi.res_ty, phi.phi_id, &edges);
            #[cfg(feature = "op-tally")]
            {
                out.insts.last_mut().unwrap().owner = inst.owner;
            }
        }
    }
    module.functions = out;
    let dropped = |id: u32| dropped_ids.get(id as usize).is_some_and(|&d| d);
    module.names.retain(|_, inst, args| inst.op != OP_NAME || !dropped(args[0]));
    module.annotations.retain(|_, inst, args| !matches!(inst.op, OP_DECORATE | OP_DECORATE_ID) || !dropped(args[0]));
}
