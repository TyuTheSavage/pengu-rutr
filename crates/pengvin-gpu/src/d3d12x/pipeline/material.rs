use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use pengvin_shader::lane::{MaterialField, MaterialValue};

use super::{Binding, Bound, CompactCompute, FixedStateRef, GraphicsPrograms, HwStage, Made, MadeStage, PipelineState, Program, Recipe, Root, Staging, Targets, backend, store_objects};
use crate::d3d12x::compiler;
use crate::vk::ffi::VkShaderEXT;

enum Source {
    Graphics(GraphicsPrograms, FixedStateRef, Targets, i16),
    Compute(Arc<CompactCompute>),
}

#[derive(Default)]
struct Variant {
    votes: AtomicU64,
    ready: OnceLock<Option<Box<Bound>>>,
}

struct Selector {
    field: MaterialField,
    variants: [Variant; 2],
    limit: usize,
}

pub(super) struct Material {
    source: Source,
    shaders: Box<[VkShaderEXT]>,
    selector: OnceLock<Option<Selector>>,
    roots: Arc<[Root]>,
    ids: [u32; 4],
    timed: Option<u32>,
}

impl Source {
    fn selector(&self, words: u32) -> Option<Selector> {
        let choose = |recipe: &Recipe<'_>| {
            let o = &recipe.options;
            if !matches!(recipe.program, Program::Title) || o.mesh_rows || o.variants.is_some() {
                return None;
            }
            pengvin_shader::lane::material_word(recipe.source(), o, words)
        };
        let field = match self {
            Self::Compute(cs) => choose(&Recipe::compute(cs.as_ref(), false))?,
            Self::Graphics(programs, state, targets, mip_bias) => {
                let staging = Staging::new(programs, state, targets, *mip_bias);
                let pixel = staging.staged.iter().find(|s| s.recipe.stage == HwStage::Ps)?;
                choose(&pixel.recipe)?
            }
        };
        let limit = if pengvin_core::gpu::nvidia::plan().is_some_and(|p| p.l2_bytes >= 16 << 20 && p.vram_bytes >= 10 << 30) { 2 } else { 1 };
        Some(Selector { field, variants: Default::default(), limit })
    }
}

impl Material {
    fn build(&self, variant: MaterialValue) -> Option<Bound> {
        let vk = backend::initialized()?;
        let (mut bound, stages) = match &self.source {
            Source::Compute(cs) => {
                let mut recipe = Recipe::compute(cs.as_ref(), false);
                recipe.options.material_word = Some(variant);
                let stage = recipe.make(vk, &mut |_| {}).ok()?;
                let bound = recipe.bind(Arc::clone(&stage.object), self.ids)?;
                (bound, vec![stage])
            }
            Source::Graphics(programs, state, targets, mip_bias) => {
                let mut staging = Staging::new(programs, state, targets, *mip_bias);
                let pixel = staging.staged.iter_mut().find(|s| s.recipe.stage == HwStage::Ps)?;
                pixel.recipe.options.material_word = Some(variant);
                pixel.key = pixel.recipe.translation();
                let (stages, roots) = staging.stages(vk, || staging.key(), |plan, make| {
                    let stages = plan.iter().map(make).collect::<Result<Vec<MadeStage>, _>>().ok()?;
                    let roots = staging.roots(plan, &stages);
                    Some((stages, roots))
                }).ok()??;
                let objects = stages.iter().map(|s| Arc::clone(&s.object)).collect();
                let bound = Bound::graphics(vk.stage_set(), objects).ok()?.with_roots(roots).of_programs(self.ids);
                (bound, stages)
            }
        };
        if bound.roots().as_ref() != self.roots.as_ref()
            || bound.shaders().len() != self.shaders.len()
            || bound.shaders() == self.shaders.as_ref()
        {
            return None;
        }
        let changed = match &self.source {
            Source::Graphics(..) => super::VK_SHADER_STAGE_FRAGMENT_BIT,
            Source::Compute(_) => super::VK_SHADER_STAGE_COMPUTE_BIT,
        };
        for ((stage, before), after) in bound.stages().iter().zip(self.shaders.iter()).zip(bound.shaders()) {
            if before != after && *stage != changed {
                return None;
            }
        }
        bound.timed_pixel = self.timed;
        for stage in &stages {
            if stage.made != Made::Registry {
                compiler::built(true, stage.made != Made::Compiled);
            }
        }
        if let Err(why) = store_objects(vk, &stages) {
            tracing::warn!(%why, "a material variant could not be saved");
        }
        Some(bound)
    }

    fn select(self: &Arc<Self>, words: u32, user: &[u32]) -> Option<&Bound> {
        const PROMOTE: u32 = 32;
        let selector = self.selector.get()?.as_ref()?;
        let word = selector.field.word;
        if words & (1 << word) == 0 {
            return None;
        }
        let (value, variant) = selector.field.classify(*user.get(word as usize)?)?;
        let mut candidate = None;
        let mut least = PROMOTE;
        for (index, slot) in selector.variants[..selector.limit].iter().enumerate() {
            let old = slot.votes.load(Relaxed);
            let count = old as u32;
            if count != 0 && value == (old >> 32) as u32 {
                if count >= PROMOTE {
                    return slot.ready.get()?.as_deref();
                }
                candidate = Some((index, old));
                break;
            }
            if count < least {
                least = count;
                candidate = Some((index, old));
            }
        }
        let (index, old) = candidate?;
        let count = old as u32;
        let slot = &selector.variants[index];
        if count != 0 && value != (old >> 32) as u32 {
            let _ = slot.votes.compare_exchange(old, old - 1, Relaxed, Relaxed);
            return None;
        }
        let next = u64::from(value) << 32 | u64::from(count + 1);
        if slot.votes.compare_exchange(old, next, Relaxed, Relaxed).is_ok() && count == PROMOTE - 1 {
            pengvin_probe::total!("material promotions", 1);
            let weak = Arc::downgrade(self);
            compiler::specialize(move || {
                if let Some(material) = weak.upgrade() {
                    let bound = material.build(variant);
                    if bound.is_some() {
                        pengvin_probe::total!("material variants ready", 1);
                    }
                    if let Some(Some(s)) = material.selector.get() {
                        let _ = s.variants[index].ready.set(bound.map(Box::new));
                    }
                }
            });
        }
        None
    }
}

impl Binding {
    pub(in crate::d3d12x) fn timed_material(&self, words: u32, user: &[u32], bound: &Bound) -> Option<crate::d3d12x::pass_time::Selection> {
        let selector = self.material.get()?.as_ref()?.selector.get()?.as_ref()?;
        let word = selector.field.word;
        let mask = selector.field.mask;
        if words & (1 << word) == 0 {
            return None;
        }
        let raw = *user.get(word as usize)?;
        selector.field.classify(raw)?;
        Some(crate::d3d12x::pass_time::Selection {
            word,
            mask,
            value: raw & mask,
            specialized: !std::ptr::eq(bound, &self.bound),
        })
    }

    pub(in crate::d3d12x) fn material(&self, pso: &PipelineState, targets: Option<Targets>, words: u32, user: &[u32]) -> &Bound {
        if words == 0 || self.may_specialize() || self.bound.variant().is_some() {
            return &self.bound;
        }
        const WARM: u32 = 64;
        if self.material.get().is_none() && (self.material_calls.load(Relaxed) >= WARM
            || self.material_calls.fetch_add(1, Relaxed) != WARM - 1)
        {
            return &self.bound;
        }
        let material = self.material.get_or_init(|| {
            let source = if let Some(targets) = targets {
                if targets.rect || targets.mesh_rows || self.bound.mesh_stream().is_some() {
                    return None;
                }
                let template = pso.graphics_template()?;
                if !template.programs.iter().any(|(stage, ..)| *stage == HwStage::Ps) {
                    return None;
                }
                Source::Graphics(Arc::clone(&template.programs), template.state.clone(), targets, template.mip_bias())
            } else {
                if self.bound.compute_special || self.bound.native_compute {
                    return None;
                }
                Source::Compute(Arc::clone(&pso.compute_template()?.program))
            };
            let material = Arc::new(Material {
                source,
                shaders: self.bound.shaders().into(),
                selector: OnceLock::new(),
                roots: Arc::clone(self.bound.roots()),
                ids: self.bound.programs(),
                timed: self.bound.timed_pixel,
            });
            let weak = Arc::downgrade(&material);
            compiler::specialize(move || {
                if let Some(material) = weak.upgrade() {
                    let _ = material.selector.set(material.source.selector(words));
                }
            });
            Some(material)
        });
        if let Some(material) = material {
            pengvin_probe::total!("material opportunities", 1);
            if let Some(bound) = material.select(words, user) {
                pengvin_probe::total!("material hits", 1);
                return bound;
            }
        }
        &self.bound
    }
}
