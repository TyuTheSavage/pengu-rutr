use super::super::{
    DrawCall, USER_DATA, can_direct_indirect, commands, console_mesh_groups, deferred, dispatch_groups,
    push_diff_range, same_mesh_state,
};
use super::{BTreeMap, CommandList, Frame, Input, List, MAX_COMMANDS, Step, Stream};
use crate::d3d12x::{barriers, indirect};
use crate::vk::{ffi::DrawCommands, recorded};
use pengvin_shader::spirv::{MATERIAL_WORDS, MESH_ROW_WORDS};
use serde::{Deserialize, Serialize};

impl Frame {
    fn executions(&self) -> impl Iterator<Item = u32> + '_ {
        self.steps
            .iter()
            .flat_map(|step| match step {
                Step::Execute { lists, .. } => lists.as_slice(),
                Step::Fence { .. } => &[],
            })
            .copied()
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        let mut seen = 0usize;
        for (n, index) in self.executions().enumerate() {
            if index as usize > seen || n >= MAX_COMMANDS {
                return Err("invalid list execution order".into());
            }
            if index as usize == seen {
                seen += 1;
            }
        }
        if seen != self.lists.len() {
            return Err("missing list recording or execution".into());
        }
        let mut count = 0;
        let mut records = 0;
        let mut indirect_calls = 0u64;
        for stream in self.lanes.values().flat_map(|l| &l.prologues) {
            if stream.calls.iter().any(|&(_, id)| id as usize >= stream.names.len()) {
                return Err("invalid prologue command".into());
            }
        }
        for (id, list) in self.lists.iter().enumerate() {
            count += list.inputs.len();
            if id >= 4096
                || count > MAX_COMMANDS
                || !matches!(list.inputs.first(), Some(Input::Begin))
                || !matches!(list.inputs.last(), Some(Input::Close))
                || list.stream.buffers.is_empty()
                || list
                    .stream
                    .calls
                    .iter()
                    .any(|&(tag, name)| tag as usize >= list.inputs.len() || name as usize >= list.stream.names.len())
            {
                return Err(format!("invalid command stream in list {id}"));
            }
            for (i, input) in list.inputs.iter().enumerate() {
                let valid = match input {
                    Input::Raster(state) => state.valid(),
                    Input::Bind(bind) => bind.id.fits(bind.stages.len()) && (!bind.compute || bind.stages.len() == 1),
                    Input::Emit(DrawCall::DispatchIndirect { va, stride, count }) => {
                        indirect_calls += u64::from(*count);
                        indirect_calls <= MAX_COMMANDS as u64
                            && stride
                                .checked_mul(u64::from(*count))
                                .and_then(|len| va.checked_add(len))
                                .is_some()
                    }
                    Input::Begin => i == 0,
                    Input::Close => i + 1 == list.inputs.len(),
                    Input::Root { start, words, .. } => *start as usize + words.len() <= USER_DATA,
                    Input::Records(table) => {
                        records += table.rows();
                        table.rows() > 0 && records <= MAX_COMMANDS
                    }
                    Input::Table { n, max, packed, .. } => (1..=65535).contains(n) && (!packed || *max <= 16),
                    Input::Push {
                        previous, next, valid, ..
                    } => {
                        previous.len() == next.len()
                            && (1..=64).contains(&next.len())
                            && *valid <= 256
                            && valid % 4 == 0
                    }
                    Input::MeshRow { previous, next, .. } => previous.len() == 32 && next.len() == 32,
                    Input::Targets(t) => t.count as usize <= t.colors.len(),
                    _ => true,
                };
                if !valid {
                    return Err(format!("invalid input at list {id}, operation {i}"));
                }
            }
        }
        if count == 0 {
            return Err("no executable lists in this frame".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Decision {
    #[default]
    None,
    Commands(Vec<String>),
    Bind(u32),
    Root(bool),
    Push(Option<(u32, u32)>),
    MeshRow(bool),
    Direct(bool),
    Mesh([u32; 3]),
    TableMode(bool, bool),
    Grid([u32; 3]),
    Dispatch([u32; 3]),
    Stages(Option<[u64; 4]>),
    Scope(Option<[u64; 4]>),
}

#[inline(never)]
fn translate(
    state: &mut CommandList,
    list: &List,
    out: &mut [Decision],
    fns: &DrawCommands,
    offset: usize,
    scratch: &mut [u8],
) {
    let mut table_mode = None;
    for (op, (input, result)) in list.inputs.iter().zip(out).enumerate() {
        *result = match input {
            Input::Begin | Input::ClearState => {
                state.reset_api_state();
                Decision::None
            }
            Input::Bind(bind) => {
                let mut count = 0;
                bind.id.replay(&bind.stages, bind.previous.as_ref(), |stages, shaders| {
                    count = stages.len() as u32;
                    unsafe { (fns.cmd_bind_shaders)(offset + op, count, stages.as_ptr(), shaders.as_ptr()) };
                });
                Decision::Bind(count)
            }
            Input::Raster(raster) => {
                state.cmd = offset + op;
                raster.record(state, fns);
                state.cmd = 0;
                Decision::None
            }
            Input::Emit(call) => {
                deferred::record(fns, offset + op, *call, None, None);
                Decision::None
            }
            Input::Reset => {
                state.reset_cmd_vulkan_state();
                Decision::None
            }
            Input::Root {
                graphics,
                parameter,
                start,
                words,
                ..
            } => Decision::Root(state.write_root(*graphics, *parameter, *start as usize, words)),
            Input::Heaps(heaps) => {
                state.descriptor_heaps = *heaps;
                Decision::None
            }
            Input::Targets(targets) => {
                state.targets = *targets;
                Decision::None
            }
            Input::Push {
                previous, next, valid, ..
            } => {
                let mut words = [0; 64];
                words[..next.len()].copy_from_slice(next);
                state.cmd_pushed[..previous.len()].copy_from_slice(previous);
                let range = push_diff_range(&state.cmd_pushed, *valid, &words, 4 * next.len() as u32);
                if let Some((first, last)) = range {
                    let changed = &words[first as usize..=last as usize];
                    super::super::record_push(fns, 0, offset + op, first * 4, changed);
                    state.cmd_pushed[first as usize..=last as usize].copy_from_slice(changed);
                }
                Decision::Push(range)
            }
            Input::MeshRow {
                material,
                previous,
                next,
                ..
            } => Decision::MeshRow(same_mesh_state(
                previous,
                next,
                if *material { MATERIAL_WORDS } else { MESH_ROW_WORDS },
            )),
            Input::Mesh { raw: [x, y, z], .. } => Decision::Mesh(console_mesh_groups(*x, *y, *z)),
            Input::Dispatch {
                threads: Some((threads, size)),
                ..
            } => Decision::Dispatch(dispatch_groups(*threads, *size)),
            Input::Records(table) => {
                let (parallel, packed) = table.replay(scratch);
                table_mode = Some((parallel, packed));
                Decision::TableMode(parallel, packed)
            }
            Input::Table {
                at,
                n,
                max,
                parallel,
                packed,
                ..
            } => {
                let (parallel, packed) = table_mode.unwrap_or((*parallel, *packed));
                if packed && *max > 16 {
                    Decision::None
                } else {
                    let grid = commands::record_grid(*n, *max, parallel, packed);
                    commands::record_chunk(fns, 0, offset + op, *at, *n, packed, grid);
                    Decision::Grid(grid)
                }
            }
            Input::Indirect {
                kind,
                va,
                stride,
                count,
                ..
            } => Decision::Direct(can_direct_indirect(*kind, *va, u64::from(*stride), *count)),
            Input::Prune {
                dirty, image, masks, ..
            } => {
                let [ss, sa, ds, da] = *masks;
                let result = if *image {
                    dirty.prune_image(ss, sa, ds, da)
                } else {
                    dirty.prune(ss, sa, ds, da)
                };
                Decision::Scope(result.map(|(ss, sa, ds, da)| [ss, sa, ds, da]))
            }
            Input::ResourceBarrier {
                kind,
                before,
                after,
                flags,
                ..
            } => Decision::Stages(
                (*flags != 1).then(|| barriers::resource_scope(list.queue, list.rt, *kind, *before, *after)),
            ),
            Input::Enhanced { masks, .. } => {
                let queue = if list.kind == 2 {
                    super::backend::QueueKind::Compute
                } else {
                    list.queue
                };
                Decision::Stages(barriers::enhanced_scope(queue, list.rt, *masks))
            }
            _ => Decision::None,
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn valgrind(request: usize) -> usize {
    let args = [request, 0, 0, 0, 0, 0];
    let result;
    unsafe {
        std::arch::asm!(
            "rol rdi, 3", "rol rdi, 13", "rol rdi, 61", "rol rdi, 51", "xchg rbx, rbx",
            in("rax") args.as_ptr(), inout("rdx") 0usize => result, options(nostack),
        );
    }
    result
}

#[cfg(not(target_arch = "x86_64"))]
fn valgrind(_: usize) -> usize {
    0
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub frame: u64,
    pub boundary: u64,
    pub elapsed_ns: u64,
    pub recording: String,
    pub captured: Counts,
    pub vulkan: Counts,
    pub regenerated_vulkan: Counts,
    pub pm4: Counts,
    pub lanes: BTreeMap<usize, Counts>,
    pub replayed: Counts,
    pub passes: BTreeMap<String, Counts>,
    pub shaders: BTreeMap<String, Counts>,
    pub functions: Counts,
    pub first_mismatch: Option<String>,
    pub checked: u64,
    decisions: Vec<(u32, u32, Decision)>,
}

type Counts = BTreeMap<String, u64>;

fn add(counts: &mut Counts, name: &str, value: u64) {
    if let Some(count) = counts.get_mut(name) {
        *count = count.saturating_add(value);
    } else {
        counts.insert(name.to_owned(), value);
    }
}

fn add_group(groups: &mut BTreeMap<String, Counts>, name: &str, metric: &str, n: u64) {
    let row = match groups.get_mut(name) {
        Some(row) => row,
        None => groups.entry(name.to_owned()).or_default(),
    };
    add(row, metric, n);
}

fn shader_key(programs: &[u32; 4]) -> String {
    programs
        .iter()
        .filter(|&&v| v != 0)
        .map(|v| format!("{v:08x}"))
        .collect::<Vec<_>>()
        .join("+")
}

impl Report {
    pub fn first_difference(&self, other: &Self) -> Option<String> {
        let mut a = self.decisions.iter();
        let mut b = other.decisions.iter();
        loop {
            let (before, after) = (a.next(), b.next());
            if before != after {
                let (list, op, _) = before.or(after)?;
                return Some(format!(
                    "list {list}, operation {op}: {:?} -> {:?}",
                    before.map(|v| &v.2),
                    after.map(|v| &v.2)
                ));
            }
            before?;
        }
    }

    fn stream(&mut self, stream: &Stream, uses: u64) {
        add(&mut self.captured, "command_buffers", stream.buffers.len() as u64);
        add(
            &mut self.captured,
            "executed_buffers",
            stream.buffers.len() as u64 * uses,
        );
        add(
            &mut self.captured,
            "retile_source_bytes",
            stream.converted.saturating_mul(uses),
        );
        for (opcode, n) in &stream.packets {
            add(&mut self.pm4, &format!("0x{opcode:02x}"), n.saturating_mul(uses));
        }
        for buffer in &stream.buffers {
            match buffer {
                Some([bytes, packets, unread]) => {
                    add(&mut self.captured, "radv_bytes", bytes.saturating_mul(uses));
                    add(&mut self.captured, "pm4_packets", packets.saturating_mul(uses));
                    add(&mut self.captured, "unparsed_bytes", unread.saturating_mul(uses));
                }
                None => add(&mut self.captured, "unmeasured_buffers", uses),
            }
        }
        for &(_, name) in &stream.calls {
            add(&mut self.vulkan, &stream.names[name as usize], 1);
            add(&mut self.captured, "vulkan_calls", 1);
            if matches!(
                stream.names[name as usize].as_str(),
                "vkCmdPipelineBarrier2" | "vkCmdPipelineBarrier2KHR" | "vkCmdBufferScopePENGVIN"
            ) {
                add(&mut self.captured, "vulkan_barriers", 1);
                add(&mut self.captured, "executed_barriers", uses);
            }
        }
    }

    fn describe(&mut self, id: u32, list: &List, uses: u64, results: &[Decision], generated: &[Vec<&str>]) {
        let stream = &list.stream;
        add(&mut self.captured, "lists", 1);

        let mut calls = vec![Vec::new(); list.inputs.len()];
        for &(tag, name) in &stream.calls {
            calls[tag as usize].push(stream.names[name as usize].as_str());
        }
        let mut shaders = [String::new(), String::new()];
        let mut point = 0;
        let mut pass = None;
        let mut passes = 0;
        for (op, ((input, decision), emitted)) in list.inputs.iter().zip(results).zip(calls).enumerate() {
            match input {
                Input::Pass { colors, depth } => {
                    passes += 1;
                    pass = Some(format!("{id}:{passes} colors={colors} depth={depth}"));
                }
                Input::ClearState => shaders = Default::default(),
                Input::Bind(bind) => {
                    point = usize::from(bind.compute);
                    if bind.programs != [0; 4] {
                        shaders[point] = shader_key(&bind.programs);
                    }
                }
                Input::Pipeline { compute, programs, .. } => {
                    point = usize::from(*compute);
                    shaders[point] = shader_key(programs);
                }
                Input::Draw { .. } | Input::Mesh { .. } => point = 0,
                Input::Dispatch { .. } => {
                    point = 1;
                    add(&mut self.captured, "dispatches", uses);
                }
                Input::Indirect { kind, max, stride, .. } => {
                    point = usize::from(matches!(*kind, indirect::ARG_DISPATCH | indirect::ARG_DISPATCH_SINGLE));
                    add(&mut self.captured, "indirect_calls", uses);
                    add(
                        &mut self.captured,
                        "indirect_argument_span",
                        (u64::from(*max) * u64::from(*stride)).saturating_mul(uses),
                    );
                    if point == 1 {
                        add(&mut self.captured, "dispatch_limit", u64::from(*max) * uses);
                    }
                }
                Input::ResourceBarrier { .. } | Input::Enhanced { .. } => {
                    add(&mut self.captured, "barrier_entries", uses)
                }
                Input::Barrier { count, .. } => add(&mut self.captured, "barrier_entries", u64::from(*count) * uses),
                Input::Copy { bytes, .. } => add(&mut self.captured, "buffer_copy_bytes", bytes.saturating_mul(uses)),
                Input::Fill { bytes, .. } => add(&mut self.captured, "fill_bytes", bytes.saturating_mul(uses)),
                Input::ImageCopy { bytes, .. } => {
                    add(&mut self.captured, "image_copy_span", bytes.saturating_mul(uses))
                }
                _ => {}
            }
            let expected = match input {
                Input::Prune { expected, .. } => Some(Decision::Scope(*expected)),
                Input::ResourceBarrier { expected, .. } | Input::Enhanced { expected, .. } => {
                    Some(Decision::Stages(*expected))
                }
                Input::Root { changed, .. } => Some(Decision::Root(*changed)),
                Input::Push { range, .. } => Some(Decision::Push(*range)),
                Input::MeshRow { compatible, .. } => Some(Decision::MeshRow(*compatible)),
                Input::Mesh { groups, .. } => Some(Decision::Mesh(*groups)),
                Input::Dispatch {
                    groups,
                    threads: Some(_),
                    ..
                } => Some(Decision::Dispatch(*groups)),
                Input::Indirect { direct, .. } => Some(Decision::Direct(*direct)),
                Input::Records(table) => {
                    let (parallel, packed) = table.expected();
                    Some(Decision::TableMode(parallel, packed))
                }
                Input::Table { grid, .. } => Some(Decision::Grid(*grid)),
                _ => None,
            };
            if let Some(expected) = expected {
                self.checked += 1;
                if self.first_mismatch.is_none() && *decision != expected {
                    self.first_mismatch = Some(format!("list {id}, operation {op}: {expected:?} -> {decision:?}"));
                }
            }
            let mut count = |metric: &str, n: u64| {
                if !shaders[point].is_empty() {
                    add_group(&mut self.shaders, &shaders[point], metric, n);
                }
                if let Some(name) = &pass {
                    add_group(&mut self.passes, name, metric, n);
                }
            };
            for name in &emitted {
                count(name, 1);
            }
            if matches!(
                input,
                Input::Bind(_) | Input::Emit(_) | Input::Raster(_) | Input::Push { .. } | Input::Table { .. }
            ) {
                add(&mut self.captured, "replayable_vulkan_calls", emitted.len() as u64);
                let calls = &generated[op];
                self.checked += 1;
                if self.first_mismatch.is_none() && *calls != emitted {
                    self.first_mismatch = Some(format!("list {id}, operation {op}: {emitted:?} -> {calls:?}"));
                }
                let n = calls.len() as u64;
                add(&mut self.replayed, "vulkan_calls", n);
                count("vulkan_calls", n);
                for &name in calls {
                    add(&mut self.regenerated_vulkan, name, 1);
                    count(&format!("replayed:{name}"), 1);
                }
                self.decisions.push((
                    id,
                    op as u32,
                    Decision::Commands(calls.iter().map(|s| s.to_string()).collect()),
                ));
            }
            if !matches!(decision, Decision::None) {
                self.decisions.push((id, op as u32, decision.clone()));
            }
            let (metric, value) = match decision {
                Decision::Commands(_) => unreachable!(),
                Decision::Bind(n) => ("shader_stages_bound", u64::from(*n)),
                Decision::Root(true) => ("changed_root_writes", 1),
                Decision::Root(false) => ("redundant_root_writes", 1),
                Decision::Direct(true) => ("direct_indirect_layouts", 1),
                Decision::Direct(false) => ("non_native_indirect_layouts", 1),
                Decision::Push(Some((first, last))) => {
                    add(&mut self.replayed, "push_updates", 1);
                    ("push_bytes", u64::from(last - first + 1) * 4)
                }
                Decision::Push(None) => ("redundant_pushes", 1),
                Decision::MeshRow(true) => ("compatible_mesh_rows", 1),
                Decision::MeshRow(false) => ("incompatible_mesh_rows", 1),
                Decision::Scope(None) => ("pruned_barrier_scopes", 1),
                Decision::Scope(Some(_)) if matches!(input, Input::Prune { image: true, .. }) => {
                    ("kept_image_scopes", 1)
                }
                Decision::Scope(Some(_)) => ("kept_memory_scopes", 1),
                Decision::Stages(Some(_)) => ("translated_barrier_scopes", 1),
                Decision::Stages(None) if matches!(input, Input::ResourceBarrier { flags: 1, .. }) => {
                    ("deferred_barrier_scopes", 1)
                }
                Decision::Stages(None) => ("unsupported_barrier_scopes", 1),
                Decision::Mesh(groups) => ("mesh_workgroups", u64::from(groups[0]) * uses),
                Decision::TableMode(_, _) => {
                    let Input::Records(table) = input else { unreachable!() };
                    (
                        "indirect_table_bytes",
                        table.rows() as u64 * crate::d3d12x::kernels::RECORD_ROW,
                    )
                }
                Decision::Grid([x, y, _]) => (
                    "record_workgroups",
                    (u64::from(*x) * u64::from(*y)).saturating_mul(uses),
                ),
                Decision::Dispatch(groups) => (
                    "dispatch_workgroups",
                    groups.iter().fold(uses, |n, &x| n.saturating_mul(u64::from(x))),
                ),
                Decision::None => {
                    if matches!(input, Input::EndPass) {
                        pass = None;
                    }
                    continue;
                }
            };
            add(&mut self.replayed, metric, value);
            count(metric, value);
        }
    }
}

fn run<const COLLECT: bool>(frame: &Frame) -> Vec<Decision> {
    const CACHEGRIND_START: usize = 0x4347_0000;
    const CACHEGRIND_STOP: usize = 0x4347_0001;
    let mut state = CommandList::new_boxed(0);
    let mut fns = DrawCommands::offline::<COLLECT>();
    if let Some(raster) = frame.lists.iter().flat_map(|l| &l.inputs).find_map(|i| match i {
        Input::Raster(raster) => Some(raster),
        _ => None,
    }) {
        raster.configure(&mut fns);
    }
    let mut results = vec![Decision::None; frame.lists.iter().map(|l| l.inputs.len()).sum()];
    let rows = frame
        .lists
        .iter()
        .flat_map(|l| &l.inputs)
        .filter_map(|i| match i {
            Input::Records(table) => Some(table.rows()),
            _ => None,
        })
        .max()
        .unwrap_or_default();
    let mut scratch = vec![0; rows * crate::d3d12x::kernels::RECORD_ROW as usize];
    let mut offset = 0;
    if !COLLECT {
        valgrind(CACHEGRIND_START);
    }
    for list in frame.lists.iter() {
        state.kind = list.kind;
        let end = offset + list.inputs.len();
        translate(&mut state, list, &mut results[offset..end], &fns, offset, &mut scratch);
        offset = end;
    }
    if !COLLECT {
        valgrind(CACHEGRIND_STOP);
    }
    results
}

pub fn replay(frame: &Frame, recording: &str) -> Report {
    const RUNNING_ON_VALGRIND: usize = 0x1001;
    let measured = (valgrind(RUNNING_ON_VALGRIND) != 0).then(|| run::<false>(frame));
    let capacity = frame.lists.iter().map(|l| l.stream.calls.len()).sum();
    let old = recorded::collect(Vec::with_capacity(capacity));
    let decisions = run::<true>(frame);
    let mut generated = vec![Vec::new(); decisions.len()];
    for (op, name) in recorded::collect(old) {
        generated[op].push(name);
    }
    let mut report = Report {
        frame: frame.number,
        boundary: frame.boundary,
        elapsed_ns: frame.elapsed_ns,
        first_mismatch: None,
        checked: 0,
        recording: recording.to_owned(),
        captured: Counts::new(),
        vulkan: Counts::new(),
        regenerated_vulkan: Counts::new(),
        pm4: Counts::new(),
        lanes: BTreeMap::new(),
        replayed: Counts::new(),
        passes: BTreeMap::new(),
        shaders: BTreeMap::new(),
        functions: Counts::new(),
        decisions: Vec::new(),
    };
    let mut providers = BTreeMap::new();
    for (&id, delivery) in &frame.lanes {
        for batch in delivery.submits.iter().flatten() {
            for p in &batch.signals {
                if p.value != 0 {
                    providers.insert((p.semaphore, p.value), id);
                }
            }
        }
    }
    for (&id, delivery) in &frame.lanes {
        for stream in &delivery.prologues {
            report.stream(stream, 1);
        }
        let lane = report.lanes.entry(id).or_default();
        add(lane, "prologue_buffers", delivery.prologues.len() as u64);
        add(lane, "title_submits", delivery.submits.len() as u64);
        for b in delivery.submits.iter().flatten() {
            add(lane, "submission_batches", 1);
            add(lane, "submitted_buffers", u64::from(b.commands));
            add(lane, "semaphore_signals", b.signals.len() as u64);
            add(lane, "semaphore_waits", b.waits.len() as u64);
            for wait in &b.waits {
                let metric = match providers.get(&(wait.semaphore, wait.value)) {
                    Some(&source) if source == id => "same_lane_waits",
                    Some(_) => "cross_lane_waits",
                    None => "unmatched_waits",
                };
                add(lane, metric, 1);
            }
        }
        for (name, &n) in lane.iter() {
            add(&mut report.captured, name, n);
        }
    }
    let mut uses = vec![0; frame.lists.len()];
    for id in frame.executions() {
        uses[id as usize] += 1;
        add(&mut report.captured, "list_executions", 1);
    }
    for step in &frame.steps {
        match step {
            Step::Execute { batches, draws, .. } => {
                add(&mut report.captured, "executes", 1);
                add(&mut report.captured, "batches", *batches);
                add(&mut report.captured, "draws", *draws);
            }
            Step::Fence { signal, .. } => add(&mut report.captured, if *signal { "signals" } else { "waits" }, 1),
        }
    }
    if let Some(&batches) = report.captured.get("batches") {
        let sent = report.captured.get("title_submits").copied().unwrap_or(0);
        if sent < batches {
            add(&mut report.captured, "unconfirmed_batches", batches - sent);
        }
    }
    let mut start = 0;
    for (id, list) in frame.lists.iter().enumerate() {
        let end = start + list.inputs.len();
        if let Some(reference) = &measured
            && let Some(op) = decisions[start..end]
                .iter()
                .zip(&reference[start..end])
                .position(|(a, b)| a != b)
        {
            report.first_mismatch = Some(format!("list {id}, operation {op}: observation changed the replay"));
        }
        report.stream(&list.stream, uses[id]);
        report.describe(
            id as u32,
            list,
            uses[id],
            &decisions[start..end],
            &generated[start..end],
        );
        start = end;
    }
    report
}
