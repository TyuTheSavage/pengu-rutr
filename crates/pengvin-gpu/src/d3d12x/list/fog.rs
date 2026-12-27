//! The title's own passes over fog and smoke, run again for the pixels they leave out (`external::every`).
//!
//! The title records them over two lists. Each is noted as it is recorded, by the title's table of the frame that all of
//! them share, and the last one runs the others again.

use std::sync::{Arc, Mutex};

use super::deferred::DrawCall;
use super::{CommandList, PipelineRef, RootPlan, UNRESOLVED, USER_DATA};
use crate::d3d12x::{RootLayout, backend};
use crate::d3d12x::pipeline::PipelineState;
use crate::external::every::{self, OTHERS, Others, Step, Tables};
use crate::external::rr::Role;
use crate::vk::dlssg::barrier;

const GLOBAL: usize = 4;
const PASS: usize = 5;
/// The frames whose passes may be noted at once.
const FRAMES: usize = 4;
const PASSES: usize = 128;

struct Noted {
    step: Step,
    pso: PipelineRef,
    user: [u32; USER_DATA],
    root: RootPlan,
    layout: Option<Arc<RootLayout>>,
    given: u64,
    call: DrawCall,
}

// SAFETY: a pipeline is counted by atomics and never changes once it is made.
unsafe impl Send for Noted {}

struct Frame {
    global: u32,
    times: u32,
    passes: Vec<Noted>,
}

static NOTED: Mutex<Vec<Frame>> = Mutex::new(Vec::new());

fn noted() -> std::sync::MutexGuard<'static, Vec<Frame>> {
    NOTED.lock().unwrap_or_else(|e| e.into_inner())
}

fn tables(passes: &[Noted]) -> Option<Tables> {
    let of = |step| passes.iter().filter(move |noted| noted.step == step).map(|noted| noted.user[PASS]);
    let one = |step| {
        let mut all = of(step);
        all.next().filter(|first| all.all(|table| table == *first))
    };
    let mut sorts = of(Step::Sort);
    Some(Tables {
        global: passes.first()?.user[GLOBAL],
        reset: one(Step::Reset)?,
        choose: one(Step::Choose)?,
        classify: one(Step::Classify)?,
        sorts: [sorts.next()?, sorts.next()?],
        fog: one(Step::Fog)?,
        lamps: one(Step::LastLamps)?,
        rebuild: one(Step::Rebuild)?,
    })
}

impl CommandList {
    #[inline]
    pub(super) fn note_fog(&mut self, pso: &PipelineState, role: Role, call: DrawCall) {
        let step = match role {
            Role::FogRays(step) => step,
            Role::Fog(1) => Step::Rebuild,
            _ => return,
        };
        if every::runs() {
            self.note_fog_pass(pso, step, call);
        }
    }

    #[cold]
    fn note_fog_pass(&mut self, pso: &PipelineState, step: Step, call: DrawCall) {
        let global = self.compute_user[GLOBAL];
        let mut frames = noted();
        frames.retain(|frame| frame.times == every::times() && (step != Step::Reset || frame.global != global));
        if step == Step::Reset {
            if frames.len() == FRAMES {
                frames.remove(0);
            }
            frames.push(Frame { global, times: every::times(), passes: Vec::with_capacity(PASSES) });
        }
        let Some(frame) = frames.iter_mut().find(|frame| frame.global == global) else { return };
        if frame.passes.len() < PASSES {
            let pso = PipelineRef::new(std::ptr::from_ref(pso).cast());
            frame.passes.push(Noted { step, pso, user: self.compute_user, root: self.compute.root, layout: self.compute_layout.clone(), given: self.compute.given, call });
        }
    }

    pub(super) fn keep_fog_lamps(&mut self) {
        let Err(why) = every::keep(self.cmd, self.compute_user[PASS]) else { return };
        static REFUSED: std::sync::Once = std::sync::Once::new();
        REFUSED.call_once(|| tracing::warn!(%why, "every pixel of fog and smoke: the light of the title's rays is not kept"));
    }

    /// Runs the title's passes again for the pixels they left out in this frame.
    pub(super) fn trace_fog(&mut self) {
        let global = self.compute_user[GLOBAL];
        let frame = {
            let mut frames = noted();
            frames.iter().position(|frame| frame.global == global).map(|at| frames.remove(at))
        };
        // The setting may have come on after the frame's first pass.
        let Some(frame) = frame else {
            tracing::debug!("every pixel of fog and smoke: a frame whose passes were not seen from the first");
            return;
        };
        let done = self.with_tables(|list| list.trace_fog_again(&frame.passes));
        if let Err(why) = done {
            static REFUSED: std::sync::Once = std::sync::Once::new();
            REFUSED.call_once(|| tracing::warn!(%why, "every pixel of fog and smoke: one in four is left as the title traces it"));
        }
    }

    /// Runs `run`, which binds what it likes for compute, and binds what the title had.
    fn with_tables<R>(&mut self, run: impl FnOnce(&mut Self) -> R) -> R {
        let (user, root, given, layout) = (self.compute_user, self.compute.root, self.compute.given, self.compute_layout.clone());
        let done = run(self);
        self.compute_user = user;
        (self.compute.root, self.compute.given, self.compute_layout) = (root, given, layout);
        self.compute.spill_dirty = true;
        self.compute.resolved = UNRESOLVED;
        self.compute_clobbered();
        done
    }

    /// Lays the fog over the picture. Whether it did: the title's own pass is to do it otherwise.
    pub(super) fn lay_fog(&mut self, pso: &PipelineState, call: DrawCall) -> bool {
        self.end_rendering();
        self.title_work_outside();
        self.rest_begun();
        let (cmd, tables) = (self.cmd, [self.compute_user[GLOBAL], self.compute_user[PASS]]);
        let list = std::cell::RefCell::new(&mut *self);
        let laid = crate::external::lay_fog(cmd, tables, |bytes| list.borrow_mut().transient(bytes), |bytes| list.borrow_mut().gpu_output(bytes));
        let [global, pass] = match laid {
            Ok(tables) => tables,
            Err(why) => {
                static REFUSED: std::sync::Once = std::sync::Once::new();
                REFUSED.call_once(|| tracing::warn!(%why, "fog and smoke: laid over the picture as the title does it"));
                return false;
            }
        };
        self.compute_clobbered();
        self.with_tables(|list| {
            (list.compute_user[GLOBAL], list.compute_user[PASS]) = (global, pass);
            list.compute.spill_dirty = true;
            list.compute.resolved = UNRESOLVED;
            list.cmd_pushed_pso = 0;
            list.dispatch_here(pso, None, call);
        });
        true
    }

    fn trace_fog_again(&mut self, passes: &[Noted]) -> Result<(), String> {
        let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
        let tables = tables(passes).ok_or("not all of its passes are there")?;
        let cmd = self.cmd;
        let list = std::cell::RefCell::new(&mut *self);
        let mut others = Others::new(cmd, tables, |bytes| list.borrow_mut().transient(bytes), |bytes| list.borrow_mut().gpu_output(bytes))?;
        // All tables first: a pass that is refused halfway would leave a picture of two frames.
        let mut again = Vec::with_capacity(passes.len());
        for noted in passes.iter().filter(|noted| noted.step != Step::Choose) {
            let tables = others.table(noted.step, noted.user[PASS], |bytes| list.borrow_mut().transient(bytes))?;
            let calls = match noted.call {
                DrawCall::DispatchIndirect { va, stride, count } => {
                    others.groups(noted.step, va)?.map(|va| DrawCall::DispatchIndirect { va, stride, count })
                }
                call => [call; OTHERS],
            };
            again.push((noted, tables, calls));
        }
        again.sort_by_key(|(noted, ..)| if noted.step == Step::LastLamps { Step::Lamps } else { noted.step });
        others.turn(cmd)?;
        others.choose(cmd)?;
        others.mark(cmd)?;
        barrier(ctx, cmd, &[]);
        self.compute_clobbered();
        let mut last = Step::Reset;
        for (noted, tables, calls) in again {
            let step = if noted.step == Step::LastLamps { Step::Lamps } else { noted.step };
            if step != last {
                barrier(ctx, cmd, &[]);
                let own = match step {
                    Step::Sort => Some(others.cull(cmd)),
                    Step::Motion => Some(others.lamps(cmd)),
                    Step::Rebuild => Some(others.fill(cmd)),
                    _ => None,
                };
                if let Some(done) = own {
                    done?;
                    self.compute_clobbered();
                    barrier(ctx, cmd, &[]);
                }
                last = step;
            }
            for (k, (table, call)) in tables.into_iter().zip(calls).enumerate() {
                self.compute_user = noted.user;
                self.compute_user[GLOBAL] = others.globals[k];
                self.compute_user[PASS] = table;
                (self.compute.root, self.compute.given) = (noted.root, noted.given);
                self.compute_layout.clone_from(&noted.layout);
                self.compute.spill_dirty = true;
                self.compute.resolved = UNRESOLVED;
                self.cmd_pushed_pso = 0;
                self.dispatch_here(&noted.pso, None, call);
            }
        }
        barrier(ctx, cmd, &[]);
        others.pick(cmd)?;
        barrier(ctx, cmd, &[]);
        static TRACED: std::sync::Once = std::sync::Once::new();
        TRACED.call_once(|| tracing::info!(passes = passes.len(), "every pixel of fog and smoke is traced"));
        Ok(())
    }
}
