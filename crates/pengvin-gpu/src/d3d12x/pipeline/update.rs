use super::{
    Arc, Cow, HwStage, Made, MadeStage, Ordering, Program, Recipe, StageInput, StageObject,
    backend, cached, objects,
};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU8, AtomicUsize};
use std::time::Instant;

static TRANSITIONS: AtomicUsize = AtomicUsize::new(0);
static PROMOTIONS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

pub(super) fn stats() -> (usize, usize) {
    (
        TRANSITIONS.load(Ordering::Relaxed),
        PROMOTIONS.load(Ordering::Relaxed),
    )
}

struct PreviousTags {
    hash: blake3::Hasher,
    old_windows: bool,
}

impl Hasher for PreviousTags {
    fn write(&mut self, bytes: &[u8]) {
        self.hash.update(match bytes {
            b"pengvin-nvk-ir-v2" => b"pengvin-nvk-ir-v1",
            b"pengvin-nvk-waves-v4" => b"pengvin-nvk-waves-v3",
            b"pengvin-nvk-texel-windows-v4" if self.old_windows => b"pengvin-nvk-texel-windows-v3",
            _ => bytes,
        });
    }

    fn finish(&self) -> u64 {
        0
    }
}

fn previous_input(recipe: &Recipe<'_>, input: &StageInput, old_windows: bool) -> [u8; 32] {
    let mut tags = PreviousTags {
        hash: blake3::Hasher::new(),
        old_windows,
    };
    recipe.options.hash(&mut tags);
    let translation = recipe.translation_for(tags.hash);
    StageInput {
        translation,
        ..*input
    }
    .key()
}

fn recover(
    vk: &backend::VkBackend,
    recipe: &Recipe<'_>,
    input: &StageInput,
    live_only: bool,
) -> Option<(StageInput, Arc<StageObject>, Made)> {
    let options = &recipe.options;
    let generation = vk.ctx.host().shader_facts.nvk_shader_version;
    if !matches!(generation, 6 | 7)
        || options.target.nvk_texel_slots != (generation == 7)
        || !options.target.nvk_vectors
        || !options.target.nvk_ir
        || !options.target.nvk_constants
        || !options.target.nvk_blocks
        || !matches!(recipe.stage, HwStage::Cs | HwStage::Ms | HwStage::Ps)
        || !matches!(recipe.program, Program::Title)
        || options.harness.is_some()
        || options.probe.is_some()
        || options.card_range.is_some()
        || options.card_check.is_some()
        || options.card_missed.is_some()
        || options.variants.is_some()
        || options.rq_part_off.is_some()
        || options.strip_custom_ext_for_validation
        || input.subgroups.flags
            & crate::vk::ffi::VK_SHADER_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT_EXT
            != 0
    {
        return None;
    }
    let mut prior = Recipe {
        code: Cow::Borrowed(&recipe.code),
        options: options.clone(),
        program: Program::Title,
        stage: recipe.stage,
        id: recipe.id,
        full_groups: recipe.full_groups,
        mip_bias: recipe.mip_bias,
    };
    prior.options.target.nvk_texel_slots = false;
    let check_layout = options.target.nvk_texel_slots;
    let mut last = input.translation;
    for vectors in [true, false] {
        if vectors && !options.target.nvk_texel_slots {
            continue;
        }
        prior.options.target.nvk_vectors = vectors;
        let translation = prior.translation();
        if translation == last {
            continue;
        }
        last = translation;
        let certified = if check_layout {
            *blake3::keyed_hash(&translation, b"pengvin-nvk-set-zero-v1").as_bytes()
        } else {
            translation
        };
        let stage = StageInput {
            translation: certified,
            ..*input
        };
        if let Some((object, made)) = objects::warm::recover_prior(
            vk,
            &stage,
            live_only,
            check_layout,
            || {
                let store = &vk.object_store;
                let unscoped = StageInput {
                    translation,
                    ..*input
                };
                (check_layout && store.has_prior_binary(&unscoped.key()))
                    || store.has_prior_binary(&previous_input(&prior, input, false))
                    || (!vectors
                        && options.target.texel_windows
                        && !options.table_views.is_empty()
                        && store.has_prior_binary(&previous_input(&prior, input, true)))
            },
            || cached(&prior, certified),
        ) {
            return Some((stage, object, made));
        }
    }
    None
}

pub(super) fn anticipate(
    vk: &backend::VkBackend,
    recipe: &Recipe<'_>,
    input: &StageInput,
    live_only: bool,
) -> Option<(Arc<StageObject>, Made)> {
    let (_, object, made) = recover(vk, recipe, input, live_only)?;
    Some((object, made))
}

pub(super) fn select(
    vk: &backend::VkBackend,
    recipe: &Recipe<'_>,
    input: &StageInput,
) -> Option<MadeStage> {
    if !recipe.options.target.nvk_vectors
        || !vk.keeps_objects()
        || !objects::warm::listing()
        || objects::warm::background()
        || objects::warm::current_ready(vk, input)
    {
        return None;
    }
    let start = Instant::now();
    let (prior, object, made) = recover(vk, recipe, input, false)?;
    objects::warm::asked(&prior, &object);
    Some(MadeStage {
        object,
        made,
        took: start.elapsed(),
        program: recipe.id,
    })
}

#[derive(Default)]
pub(super) struct Promotion(AtomicU8);

const LIMIT: usize = 2;
const HOT: u8 = 3;
const SUBMITTED: u8 = HOT + 1;

impl Promotion {
    pub(super) fn start(&self) {
        self.0.store(1, Ordering::Relaxed);
        TRANSITIONS.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn pending(&self) -> bool {
        self.0.load(Ordering::Relaxed) != 0
    }

    pub(super) fn due(&self) -> bool {
        match self.0.load(Ordering::Relaxed) {
            0 | SUBMITTED => false,
            HOT => ACTIVE.load(Ordering::Relaxed) < LIMIT,
            n => {
                let _ = self
                    .0
                    .compare_exchange(n, n + 1, Ordering::Relaxed, Ordering::Relaxed);
                false
            }
        }
    }

    pub(super) fn claim(&self) -> Option<Ticket> {
        ACTIVE
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < LIMIT).then_some(n + 1)
            })
            .ok()?;
        let ticket = Ticket;
        self.0
            .compare_exchange(HOT, SUBMITTED, Ordering::Relaxed, Ordering::Relaxed)
            .ok()?;
        Some(ticket)
    }
}

pub(super) struct Ticket;

impl Ticket {
    pub(super) fn completed(&self) {
        PROMOTIONS.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(1, Ordering::Relaxed);
    }
}
