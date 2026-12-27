use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use pengvin_shader::spirv::Order;

use super::{Binding, CompactCompute, Program, Recipe, backend, cached, compute_options, store_objects};

#[derive(Default)]
pub(super) struct Cell {
    asked: AtomicBool,
    pair: OnceLock<Option<Pair>>,
}

pub(in crate::d3d12x) struct Pair {
    pub keys: Arc<Binding>,
    pub body: Arc<Binding>,
    pub worth: Arc<Worth>,
}

pub(in crate::d3d12x) struct Worth {
    rest: AtomicU32,
    windows: AtomicU32,
}

impl Worth {
    const REST: u32 = 512;
    const LEAST: u32 = 8;
    const FIRST: u32 = 512;

    fn now(&self) -> bool {
        self.rest.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |rest| rest.checked_sub(1)).is_err()
    }

    pub(in crate::d3d12x) fn windows(&self) -> u32 {
        self.windows.load(Ordering::Relaxed)
    }

    pub(in crate::d3d12x) fn learn(&self, spared: u32, warps: u32, windows: u32) {
        let pays = Self::LEAST * spared >= warps;
        self.rest.store(if pays { 0 } else { Self::REST }, Ordering::Relaxed);
        let held = self.windows();
        self.windows.store(windows.max(held - held / 4), Ordering::Relaxed);
    }
}

impl Binding {
    pub(in crate::d3d12x) fn ordered(&self, program: &Arc<CompactCompute>) -> Option<&Pair> {
        if !self.order.asked.load(Ordering::Relaxed) && !self.order.asked.swap(true, Ordering::Relaxed) {
            let bound = &self.bound;
            if bound.native_compute || bound.compute_special || bound.pending_batch || bound.variant().is_some() {
                let _ = self.order.pair.set(None);
            } else {
                let (cell, program) = (Arc::clone(&self.order), Arc::clone(program));
                crate::d3d12x::compiler::specialize(move || {
                    let pair = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| split(&program))).ok().flatten();
                    let _ = cell.pair.set(pair);
                });
            }
        }
        self.order.pair.get()?.as_ref().filter(|pair| pair.worth.now())
    }
}

fn split(cs: &CompactCompute) -> Option<Pair> {
    let vk = backend::get()?;
    if !pengvin_shader::lane::traces(&cs.patched()) {
        return None;
    }
    let mut made = Vec::with_capacity(2);
    let mut bindings = Vec::with_capacity(2);
    for which in [Order::Keys, Order::Body] {
        let mut recipe = Recipe::resolve(cs.patched(), cs.stage, compute_options(cs, false));
        if !matches!(recipe.program, Program::Title) || !recipe.options.target.joins_groups() {
            return None;
        }
        recipe.options.order = Some(which);
        if let Err(why) = &cached(&recipe, recipe.translation()).words {
            tracing::debug!(program = format_args!("{:08x}", recipe.id), ?which, %why, "keeps the title's own order of rays");
            return None;
        }
        let stage = recipe.make(vk, &mut |_| {}).ok()?;
        let bound = recipe.bind(Arc::clone(&stage.object), [recipe.id, 0, 0, 0])?;
        if !bound.roots().is_empty() {
            return None;
        }
        bindings.push(Binding::new_compute(bound));
        made.push(stage);
    }
    if let Err(why) = store_objects(vk, &made) {
        tracing::warn!(%why, "the ordered rays of a program could not be saved");
    }
    let body = bindings.pop()?;
    let keys = bindings.pop()?;
    let worth = Arc::new(Worth { rest: AtomicU32::new(0), windows: AtomicU32::new(Worth::FIRST) });
    Some(Pair { keys, body, worth })
}
