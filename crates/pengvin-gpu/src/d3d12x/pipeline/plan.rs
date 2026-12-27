use std::sync::{atomic::AtomicUsize, mpsc};

use super::*;
use crate::d3d12x::first_use;

struct Queue {
    sender: OnceLock<mpsc::Sender<Held>>,
    receiver: Mutex<Option<mpsc::Receiver<Held>>>,
}

static QUEUE: Queue = Queue {
    sender: OnceLock::new(),
    receiver: Mutex::new(None),
};

type Known = std::collections::HashMap<[u8; 32], Vec<(u8, Targets)>>;

static KNOWN: OnceLock<Known> = OnceLock::new();

/// Pipelines whose shaders were started when the title created them.
static AHEAD: AtomicUsize = AtomicUsize::new(0);

/// What a pipeline gets between its creation and its first draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Early {
    /// The journal's stage objects are looked up, so the first draw only binds them.
    Planned,
    /// Its shaders are made for the targets it declares.
    Made,
    Nothing,
}

/// Plans are AMD's only: NVK can also take a stage from an older cache, which a plan does not know.
/// Nothing is early on NVIDIA's own driver (`nvidia_shapes`). Its compiles share a gate that does not
/// know a job's priority, so a draw could wait there behind compiles that nothing waits for.
fn early(target: &pengvin_shader::Target, keeps_objects: bool, unlisted: bool) -> Early {
    if !keeps_objects || target.nvidia_shapes {
        Early::Nothing
    } else if unlisted {
        Early::Made
    } else if target.nvk_ir || target.nvk_vectors {
        Early::Nothing
    } else {
        Early::Planned
    }
}

enum Shape {
    Graphics { timed_pixel: Option<u32> },
    Compute { native: bool },
}

pub(super) struct Plan {
    key: [u8; 32],
    inputs: smallvec::SmallVec<[(StageInput, u32); 3]>,
    shape: Shape,
}

impl Plan {
    pub(super) fn bind(&self, programs: [u32; 4]) -> Option<([u8; 32], Bound)> {
        let vk = backend::get()?;
        let kind = match self.shape {
            Shape::Graphics { .. } => "graphics",
            Shape::Compute { .. } => "compute",
        };
        let name = || {
            programs
                .iter()
                .filter(|&&id| id != 0)
                .map(|id| format!("{id:08x}"))
                .collect::<Vec<_>>()
                .join("/")
        };
        let _naming = backend::naming(|| {
            format!(
                "key={} programs={}",
                crate::d3d12x::precompile::hex(&self.key),
                name()
            )
        });
        let stages = self
            .inputs
            .iter()
            .map(|&(input, program)| {
                let _making = match self.shape {
                    Shape::Graphics { .. } => {
                        pengvin_probe::span!("pipeline: a graphics stage is made")
                    }
                    Shape::Compute { .. } => {
                        pengvin_probe::span!("pipeline: a compute program is made")
                    }
                };
                let started = std::time::Instant::now();
                let absent = || objects::Spirv::plain(Err(String::new()));
                let (object, made) = objects::stage(
                    vk,
                    &input,
                    &|key| vk.stored_object(key),
                    &|key| vk.stored_object_by_spirv(key),
                    &absent,
                )
                .ok()?;
                Some(MadeStage {
                    object,
                    made,
                    took: started.elapsed(),
                    program,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        used_in_title(&stages, &name(), kind, || self.key);
        let mut objects: Vec<_> = stages.into_iter().map(|stage| stage.object).collect();
        let bound = match self.shape {
            Shape::Graphics { timed_pixel } => {
                let mut bound = Bound::graphics(vk.stage_set(), objects).ok()?;
                bound.timed_pixel = timed_pixel;
                bound
            }
            Shape::Compute { native } => {
                let mut bound = Bound::compute(objects.pop()?).ok()?;
                bound.native_compute = native;
                bound
            }
        };
        pengvin_probe::tally!("pipeline: bound from its plan", 1);
        Some((self.key, bound.of_programs(programs)))
    }
}

pub(in crate::d3d12x) fn open() {
    let (sender, receiver) = mpsc::channel();
    if QUEUE.sender.set(sender).is_ok() {
        *QUEUE.receiver.lock().unwrap_or_else(|e| e.into_inner()) = Some(receiver);
    }
}

pub(super) fn created(this: This) {
    let (Some(queue), Some(pso)) = (QUEUE.sender.get(), inspect(this)) else {
        return;
    };
    let pso = Held::new(pso);
    match KNOWN.get() {
        Some(known) if pso.unlisted(known) => ahead(pso),
        _ => drop(queue.send(pso)),
    }
}

fn ahead(pso: Held) {
    let Some(targets) = declared(&pso) else {
        return;
    };
    let Some(template) = pso.graphics_template() else {
        return;
    };
    let ahead = Ahead {
        priority: crate::d3d12x::compiler::StagePriority::behind(),
        key: OnceLock::new(),
        done: super::Done::default(),
    };
    if template.variant(targets).cell.ahead.set(Box::new(ahead)).is_err() {
        return;
    }
    crate::d3d12x::compiler::submit_ahead(move || {
        let pso = pso;
        pso.graphics_ahead(&targets);
    });
    AHEAD.fetch_add(1, Ordering::Relaxed);
}

pub(in crate::d3d12x) fn run(vk: &'static backend::VkBackend) {
    let Some(receiver) = QUEUE
        .receiver
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    else {
        return;
    };
    let (target, keeps) = (backend::shader_target(), vk.keeps_objects());
    if early(&target, keeps, true) == Early::Nothing {
        return;
    }
    let known = KNOWN.get_or_init(first_use::by_origin);
    let (mut created, mut planned) = (0usize, 0usize);
    let mut took = std::time::Duration::ZERO;
    let mut told: Option<(std::time::Instant, usize)> = None;
    loop {
        let pso = match receiver.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(pso) => pso,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let unlisted = AHEAD.load(Ordering::Relaxed);
                if created != 0 && told.is_none_or(|(at, count)| count != unlisted && at.elapsed().as_secs() >= 60) {
                    told = Some((std::time::Instant::now(), unlisted));
                    tracing::info!(
                        created,
                        known = known.len(),
                        planned,
                        unlisted,
                        ms = took.as_millis() as u64,
                        "pipelines: the known ones planned and the unlisted ones made ahead of their first draw"
                    );
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let started = std::time::Instant::now();
        created += 1;
        match early(&target, keeps, pso.unlisted(known)) {
            Early::Made => {
                ahead(pso);
                continue;
            }
            Early::Nothing => continue,
            Early::Planned => {}
        }
        for (kind, targets) in pso
            .origin()
            .and_then(|id| known.get(&id))
            .into_iter()
            .flatten()
        {
            planned += usize::from(pso.plan(vk, *kind, targets));
        }
        took += started.elapsed();
    }
}

impl PipelineState {
    fn unlisted(&self, known: &Known) -> bool {
        self.derived_parts.is_none()
            && self
                .source
                .as_ref()
                .is_some_and(|source| !source.archived() && !known.contains_key(&source.id))
    }

    fn origin(&self) -> Option<[u8; 32]> {
        let source = self.source.as_ref()?;
        Some(match (self.derived_parts, self.graphics_template()) {
            (Some(parts), Some(t)) => {
                first_use::Origin::derived(source, &canonical_patches(&t.state, parts)).id
            }
            _ => source.id,
        })
    }

    fn plan(&self, vk: &'static backend::VkBackend, kind: u8, targets: &Targets) -> bool {
        let (cell, plan) = match (&self.kind, kind) {
            (PipelineKind::Compute(c), first_use::COMPUTE | first_use::COUNTED) => {
                let counted = kind == first_use::COUNTED;
                let cell = c.cell(counted);
                if cell.made() {
                    return false;
                }
                let recipe = Recipe::compute(&c.program, counted);
                if recipe.material(vk) {
                    return false;
                }
                let plan = Plan {
                    key: recipe.key(),
                    inputs: smallvec::smallvec![(recipe.input(vk), recipe.id)],
                    shape: Shape::Compute {
                        native: matches!(recipe.program, Program::Native(_)),
                    },
                };
                (cell, plan)
            }
            (PipelineKind::Graphics(t), first_use::GRAPHICS) => {
                let cell = &t.variant(*targets).cell;
                if cell.made() {
                    return false;
                }
                let staging = t.staging(targets);
                let stages = staging.plan(vk);
                if stages.is_empty()
                    || staging.fills_rect
                    || stages.iter().any(|s| s.input.stage == VK_SHADER_STAGE_COMPUTE_BIT)
                {
                    return false;
                }
                let plan = Plan {
                    key: staging.key(),
                    inputs: stages
                        .iter()
                        .map(|s| (s.input, s.program(&t.programs)))
                        .collect(),
                    shape: Shape::Graphics {
                        timed_pixel: staging.timed_pixel(),
                    },
                };
                (cell, plan)
            }
            _ => return false,
        };
        cell.plan.set(Box::new(plan)).is_ok()
    }
}
