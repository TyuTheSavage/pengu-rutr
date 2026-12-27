use super::build::Lane;
use super::flow::swap_values;
use super::ir::*;
use super::{Refused, refuse};
use crate::lane::maps::HashMap;
use crate::recode::table::{ROWS_ADDRESS, WORDS};
use crate::spirv::{DISPATCH_TABLE, DispatchCell, DispatchRow, ShaderOptions, ShaderStage};

type Done = Result<(), Refused>;

pub const ROWS: usize = 32;
pub const ENDS: usize = 32;
pub const PUSH_WORDS: usize = ENDS + ROWS;

const ROW_SHIFT: u32 = 6;
const ROW_BYTES: u32 = 1 << ROW_SHIFT;
const _: () = assert!(4 * (WORDS.end - WORDS.start) == ROW_BYTES as usize && ROWS.is_power_of_two());

pub(super) fn covers(opts: &ShaderOptions) -> Done {
    if opts.dispatch_rows {
        return joins(opts);
    }
    if !opts.mesh_table && opts.row_param.is_none() {
        return Ok(());
    }
    let target = &opts.target;
    if !target.nvk_ir || target.mesh_via_compute || target.quad_mask_word {
        return refuse("a table of meshes on this driver");
    }
    if opts.stage != ShaderStage::Mesh || opts.row_param.is_some() || opts.user_sgpr_base != 0 {
        return refuse("a row of a table past its mesh");
    }
    if opts.mesh_rows || opts.mesh_draws || opts.mesh_statistics || opts.mesh_offset.is_some() {
        return refuse("a table of meshes drawn in another form as well");
    }
    Ok(())
}

fn joins(opts: &ShaderOptions) -> Done {
    if !super::module(opts) {
        return refuse("a table of dispatches on this driver");
    }
    if opts.stage != ShaderStage::Compute || opts.dispatch_threads || opts.user_sgpr_base != 0 {
        return refuse("a dispatch no row holds");
    }
    if usize::from(opts.user_sgpr_count) > DispatchRow::USERS {
        return refuse("a dispatch with more words than a row");
    }
    Ok(())
}

fn cell(f: &mut Func) -> [V; 2] {
    let index = f.pure(Op::Input(Input::GroupId(2)), Ty::U32, &[]);
    let (line, rest, wide) = (f.word(!(DispatchCell::LINE - 1)), f.word(DispatchCell::LINE - 1), f.word(DispatchCell::BYTES));
    let [line, rest] = [line, rest].map(|mask| f.u(Op::And, &[index, mask]));
    let [line, rest] = [line, rest].map(|cells| f.u(Op::IMul, &[cells, wide]));
    let table = past_table(f, DISPATCH_TABLE as usize, line);
    let size = f.word(DispatchCell::LINE * DispatchCell::BYTES / 16);
    let words = f.pure(Op::Block { dwords: 2, offset: 0 }, Ty::Words(2), &[table, size, rest]);
    [0, 1].map(|k| f.part(words, k))
}

fn past_table(f: &mut Func, address: usize, bytes: V) -> V {
    let [low, high] = [0, 1].map(|k| f.u(Op::Push((address + k) as u8), &[]));
    let whole = f.word(!(ROW_BYTES - 1));
    let low = f.u(Op::And, &[low, whole]);
    let low = f.u(Op::IAdd, &[low, bytes]);
    f.pure(Op::Join64, Ty::U64, &[low, high])
}

impl Lane<'_> {
    pub fn begin_table(&mut self) -> Option<V> {
        if self.opts.dispatch_rows {
            return Some(cell(&mut self.f)[0]);
        }
        (self.opts.stage == ShaderStage::Mesh && self.opts.mesh_table).then(|| self.find_row())
    }

    pub fn held_words(&self) -> std::ops::Range<usize> {
        if self.opts.dispatch_rows { 0..DispatchRow::USERS } else { WORDS }
    }

    fn find_row(&mut self) -> V {
        let group = self.input(Input::MeshGroup);
        let none = self.f.word(0);
        let (mut row, mut base) = (none, none);
        let mut half = ROWS as u32 / 2;
        while half != 0 {
            let middle = self.f.word(ENDS as u32 + half - 1);
            let at = self.f.u(Op::IAdd, &[row, middle]);
            let end = self.f.u(Op::PushAt, &[at]);
            let past = self.f.b(Op::UCmp(Cmp::Ge), &[group, end]);
            let step = self.f.word(half);
            let next = self.f.u(Op::IAdd, &[row, step]);
            row = self.f.select(past, next, row);
            base = self.f.select(past, end, base);
            half /= 2;
        }
        let own = self.f.u(Op::ISub, &[group, base]);
        self.rows = Some((own, self.f.yes(true)));
        let shift = self.f.word(ROW_SHIFT);
        self.f.u(Op::Shl, &[row, shift])
    }
}

pub(super) fn spread(f: &mut Func, opts: &ShaderOptions) -> usize {
    let dwords = if opts.target.nvidia_sm >= 120 { 4 } else { 2 };
    let (address, start) = if opts.dispatch_rows { (DISPATCH_TABLE as usize, 0) } else { (ROWS_ADDRESS, WORDS.start) };
    let mut swaps = HashMap::default();
    for k in 0..f.insts.len() {
        let v = V(k as u32);
        let Op::Row(word) = f.op(v) else { continue };
        let row = f.args(v)[0];
        let word = usize::from(word) - start;
        let first = word - word % usize::from(dwords);
        let none = f.word(0);
        let (before, size, more) = if opts.dispatch_rows { (row, 1, none) } else { (none, ROWS as u32, row) };
        let table = past_table(f, address, before);
        let size = f.word(size * ROW_BYTES / 16);
        let words = f.pure(Op::Block { dwords, offset: 4 * first as u32 }, Ty::Words(dwords), &[table, size, more]);
        swaps.insert(v, f.part(words, (word - first) as u8));
    }
    if opts.dispatch_rows {
        let place = cell(f)[1];
        for (k, from) in [(0, 0), (1, 16)] {
            let group = f.pure(Op::Input(Input::GroupId(k)), Ty::U32, &[]);
            let (from, bits) = (f.word(from), f.word(16));
            let own = f.u(Op::UBits, &[place, from, bits]);
            swaps.insert(group, own);
        }
    }
    swap_values(f, &swaps);
    swaps.len()
}
