mod abreast;
mod alu;
mod arms;
mod atomics;
mod build;
mod collectives;
mod coordinates;
mod emit;
mod exchange;
mod family;
mod flow;
pub mod fuse;
mod graph;
mod halves;
mod heap;
mod interval;
mod io;
mod ir;
mod lean;
mod locality;
mod lone;
mod meet;
mod maps;
mod mem;
pub mod merge;
mod mesh;
mod near;
mod ours;
mod pass;
mod pixel;
mod rays;
mod reorder;
mod room;
mod sun;
pub mod table;
mod tex;
mod title;
mod unseen;
mod warp;

use std::cell::RefCell;
use crate::lane::maps::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

use crate::gfx10::Instruction;
use crate::spirv::{CompiledShader, LiteralSamplerSlot, MESH_ROW_WORDS, ShaderOptions, ShaderStage, mesh_row};

pub use family::{Covered, covered};
pub use pixel::{PixelWork, pixel_work};

pub const VERSION: u32 = 36;

const LANE_SAMPLER: &str = "a sampler of the title's heap picked lane by lane";
const FAMILIES: u32 = 0;
const WAVE_INDEX: u32 = 8;
pub(crate) const SLOT_CHECKS: u32 = 24;
const CONSTANT_STEPS: u32 = 25;
const RECORD_STEPS: u32 = 26;
const TABLE_STEPS: u32 = 27;
pub(crate) const LEAN_MESHES: u32 = 28;
pub(crate) const PLIED_MESHES: u32 = 29;

fn specialized(opts: &ShaderOptions, bit: u32) -> bool {
    opts.stage == ShaderStage::Compute && opts.target.nvidia_sm >= 75 && opts.target.tunes(bit)
}

thread_local! {
    static REFUSAL: RefCell<Option<String>> = const { RefCell::new(None) };
}

static CLOSING: OnceLock<fn() -> bool> = OnceLock::new();

pub fn stop_when(closing: fn() -> bool) {
    let _ = CLOSING.set(closing);
}

pub(crate) fn title_closes() -> bool {
    CLOSING.get().is_some_and(|closing| closing())
}

fn stop_if_closing() {
    if CLOSING.get().is_some_and(|closing| closing()) {
        std::panic::resume_unwind(Box::new("the title is closing"));
    }
}

type Literals = Vec<([u32; 4], bool)>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused(pub String);

impl Refused {
    fn at(self, inst: &Instruction) -> Self {
        Self(format!("{} at {:#x} ({})", self.0, inst.offset, inst.name().unwrap_or("?")))
    }
}

enum Stop {
    Refused(Refused),
    Torn(HashSet<usize>, Refused),
    Own(mem::Own),
}

impl From<Refused> for Stop {
    fn from(why: Refused) -> Self {
        Self::Refused(why)
    }
}

fn refuse<T>(why: &str) -> Result<T, Refused> {
    Err(Refused(why.to_owned()))
}

pub(crate) fn module(opts: &ShaderOptions) -> bool {
    opts.target.nir || opts.target.nvk_ir
}

pub fn refusal() -> Option<String> {
    REFUSAL.take()
}

pub use locality::{MaterialField, MaterialValue};
pub use lone::{Lists, lists};

struct Raised {
    f: ir::Func,
    literals: Literals,
    quads: Option<(u32, u32)>,
    shapes: mesh::Shapes,
    strides: HashMap<u8, u32>,
}

pub fn traces(code: &[u8]) -> bool {
    crate::gfx10::decode(code).is_ok_and(|insts| insts.iter().any(rays::is_ray))
}

pub fn joins_draws(code: &[u8], opts: &ShaderOptions) -> bool {
    let words = usize::from(opts.user_sgpr_count);
    let fits = opts.stage == ShaderStage::Mesh
        && opts.mesh_rows
        && opts.target.lane_ir
        && opts.user_sgpr_base == 0
        && (MESH_ROW_WORDS.start + 1..=mesh_row(1).start).contains(&words);
    fits && crate::gfx10::decode(code).is_ok_and(|insts| mesh::still(&insts)) && translated(code, opts).is_ok()
}

pub fn material_word(code: &[u8], opts: &ShaderOptions, words: u32) -> Option<MaterialField> {
    if words == 0 || !opts.target.nvk_ir || !opts.target.lane_ir || !opts.target.tunes(20) {
        return None;
    }
    let raised = caught(|| raise(code, opts, false)).ok()?;
    locality::selector(&raised.f, opts, words)
}

pub fn translate(code: &[u8], opts: &ShaderOptions) -> Result<CompiledShader, Refused> {
    let made = translated(code, opts);
    if made.is_err() {
        pixel::report(None);
    }
    REFUSAL.set(made.as_ref().err().map(|why| why.0.clone()));
    made
}

fn translated(code: &[u8], opts: &ShaderOptions) -> Result<CompiledShader, Refused> {
    let mut plain = !family::runs(opts);
    let mut short = false;
    family::report(Covered::default());
    loop {
        match caught(|| lower(raise_as(code, opts, short, plain)?, opts, code, short)) {
            Err(why) if why.0 == LANE_SAMPLER && !short => short = true,
            Err(why) if !plain => {
                family::regret(&why);
                plain = true;
            }
            made => return made,
        }
    }
}

fn caught<T>(make: impl FnOnce() -> Result<T, Refused>) -> Result<T, Refused> {
    catch_unwind(AssertUnwindSafe(make)).unwrap_or_else(|panic| {
        let why = panic.downcast_ref::<String>().map(String::as_str).or_else(|| panic.downcast_ref::<&str>().copied());
        Err(Refused(format!("a panic: {}", why.unwrap_or("of no message"))))
    })
}

fn raise(code: &[u8], opts: &ShaderOptions, short: bool) -> Result<Raised, Refused> {
    raise_as(code, opts, short, !family::runs(opts))
}

fn raise_as(code: &[u8], opts: &ShaderOptions, short: bool, plain: bool) -> Result<Raised, Refused> {
    if opts.strip_custom_ext_for_validation && module(opts) {
        return refuse("a module no validator reads");
    }
    if module(opts) && !opts.target.image_handles {
        return refuse("a driver that gives images no numbers");
    }
    if opts.harness.is_some() || opts.probe.is_some() || opts.variants.is_some() {
        return refuse("a translation for something other than the card");
    }
    if opts.loop_cap.is_some() {
        return refuse("a count of every loop's turns");
    }
    mesh::covers(opts)?;
    table::covers(opts)?;
    let insts = crate::gfx10::decode(code).map_err(|e| Refused(e.to_string()))?;
    let roots = crate::spirv::roots::chosen(code, opts).map_err(|e| Refused(e.to_string()))?;
    let mut together = HashSet::default();
    let mut own = mem::Own::default();
    loop {
        match woven(code, opts, &insts, &roots, &together, &own, short, plain) {
            Ok(made) => return Ok(made),
            Err(Stop::Refused(why)) => return Err(why),
            Err(Stop::Own(more)) => own.extend(more),
            Err(Stop::Torn(ways, why)) => {
                let known = together.len();
                together.extend(ways);
                if together.len() == known {
                    return Err(why);
                }
            }
        }
    }
}

fn woven(
    code: &[u8],
    opts: &ShaderOptions,
    insts: &[Instruction],
    roots: &crate::spirv::roots::Chosen,
    together: &HashSet<usize>,
    own: &mem::Own,
    short: bool,
    plain: bool,
) -> Result<Raised, Stop> {
    let mut lane = build::Lane::new(opts, roots, code);
    lane.f.by_slot = !module(opts) && !opts.target.image_handles;
    lane.f.paired = opts.stage == ShaderStage::Compute && opts.wave64;
    lane.together.clone_from(together);
    lane.own.clone_from(own);
    let geometry = mesh::geometry(opts);
    lane.still = geometry && mesh::still(insts);
    if lane.exact_halves()
        && (opts.float_mode & 12 != 0 || insts.iter().any(|i| matches!(i.name(), Some("s_round_mode" | "s_setreg_imm32_b32" | "s_setreg_b32"))))
    {
        let cfg = crate::spirv::cfg::Cfg::build(code, opts.wave64, opts.vgprs).map_err(|e| Refused(e.to_string()))?;
        lane.cuts = crate::spirv::halves_cut(&cfg, opts.float_mode).into_iter().collect();
    }
    lane.calm = opts.stage == ShaderStage::Pixel && mesh::still(insts);
    if opts.stage == ShaderStage::Mesh && opts.target.mesh_via_compute {
        lane.stream = Some(crate::spirv::MeshStream::new(code, opts).map_err(|e| Refused(e.to_string()))?);
    }
    if opts.stage == ShaderStage::Compute {
        let (cfg, plan) = crate::spirv::lifted(code, opts).map_err(|e| Refused(e.to_string()))?;
        lane.cuts = crate::spirv::halves_cut(&cfg, opts.float_mode).into_iter().collect();
        if opts.sun_alpha {
            let insts = cfg.blocks.iter().flat_map(|block| &block.insts);
            lane.cone = crate::spirv::sun_alpha::cone_reads(insts, opts.wave64).into_iter().flatten().collect();
        }
        if opts.raw_reflections {
            lane.raw = crate::spirv::raw_reflections::edits(crate::spirv::program_id(code), code);
        }
        lane.walks = rays::Walks::of(plan);
        lane.alone = lone::allowed(insts, opts);
        let size = opts.workgroup_size.map(|n| n.max(1));
        let size = crate::spirv::flat_local_size(opts).map_or(size, |n| [n, 1, 1]);
        lane.quads = crate::spirv::quad_derivatives(&cfg, opts, size);
    }
    if opts.stage == ShaderStage::Pixel {
        let (cfg, _) = crate::spirv::lifted(code, opts).map_err(|e| Refused(e.to_string()))?;
        lane.cuts = crate::spirv::halves_cut(&cfg, opts.float_mode).into_iter().collect();
        let inputs = crate::spirv::psin::PsInputs {
            input_addr: opts.ps_input_addr,
            cntl: &opts.ps_input_cntl,
            in_control: opts.ps_in_control,
            prim_mask: opts.user_sgpr_count,
            splits: &opts.ps_input_splits,
        };
        let plan = crate::spirv::psin::plan(&cfg, &inputs, opts.wave64, |_| false).map_err(|e| Refused(e.to_string()))?;
        lane.plan = Some(plan);
    }
    let entry = lane.block();
    lane.at = entry;
    lane.begin()?;
    lane.run(insts, code.len())?;
    if !lane.torn.is_empty() {
        return Err(Stop::Torn(lane.torn, Refused("lanes of a mask counted where only some of them go".into())));
    }
    let more = lane.own_views();
    if !more.is_empty() {
        return Err(Stop::Own(more));
    }
    let mut literals = std::mem::take(&mut lane.literals);
    let mut quads = lane.quads;
    let shapes = mesh::Shapes::new(lane.stream);
    let mut f = std::mem::take(&mut lane.f);
    lone::read_when_off(&mut f, &lane.guarded);
    f = if geometry { mesh::settle(f, opts)? } else { pass::clean(f) };
    if let Some(which) = opts.order {
        if quads.is_some() || !opts.target.joins_groups() {
            return Err(Refused("an order the card's driver cannot split".into()).into());
        }
        f = reorder::part(&f, opts, which)?;
    }
    if meet::count_whole_waves(&mut f) != 0 {
        f = pass::clean(f);
    }
    if meet::numbers(&mut f)? != 0 {
        f = pass::clean(f);
    }
    if opts.stage == ShaderStage::Pixel && opts.target.nvidia_sm != 0 && pixel::take_helpers_along(&mut f) {
        f = pass::clean(f);
    }
    let settled = if opts.texture_mirror() { heap::settle(&mut f, &mut literals, short, !opts.target.tunes(SLOT_CHECKS))? } else { pass::settle_slots(&mut f, &mut literals)? };
    if settled != 0 {
        f = pass::clean(f);
    }
    if locality::resources(&mut f, opts) {
        f = pass::clean(f);
    }
    if !plain && f.joined == 0 {
        f = family::apply(f, opts, &mut literals, quads.is_some());
        quads = quads.filter(|_| family::sloped(&f));
    }
    if meet::join(&mut f, opts, plain)? != 0 {
        f = pass::clean(f);
    }
    if lane.alone {
        lone::resolve(&mut f, opts.target.nvidia_sm);
    }
    if locality::material(&mut f, opts) {
        f = pass::clean(f);
    }
    let strides = roots.list.iter().map(|r| (r.binding, r.stride())).collect();
    Ok(Raised { f, literals, quads, shapes, strides })
}

fn lower(raised: Raised, opts: &ShaderOptions, code: &[u8], short: bool) -> Result<CompiledShader, Refused> {
    let Raised { mut f, literals, quads, shapes, strides } = raised;
    if opts.stage == ShaderStage::Pixel && opts.target.nvidia_sm != 0 {
        pixel::read_in_quads(&mut f);
    }
    let geometry = mesh::geometry(opts);
    if halves::settle(&mut f) != 0 {
        f = pass::clean(f);
    }
    flow::guard_regions(&mut f);
    atomics::turn_floats(&mut f);
    if opts.stage == ShaderStage::Pixel {
        pass::visible_results(&mut f);
    }
    title::hold(&mut f, opts);
    pass::check_slots(&mut f, opts);
    table::spread(&mut f, opts);
    f = pass::clean(f);
    if opts.target.nvidia_sm != 0 && lean::drop_unread_bits(&mut f) != 0 {
        f = pass::clean(f);
    }
    if matches!(opts.stage, ShaderStage::Compute | ShaderStage::Pixel) && opts.target.nvidia_sm != 0 && lean::fuse_sums(&mut f) != 0 {
        f = pass::clean(f);
    }
    if flow::sink_choices(&mut f) != 0 {
        f = pass::clean(f);
    }
    if unseen::forget_unseen(&mut f) != 0 {
        f = pass::clean(f);
    }
    if room::share(&mut f, opts) != 0 {
        f = pass::clean(f);
    }
    if locality::constants(&mut f, opts) {
        f = pass::rebuild(&f);
        pass::settle_uniform(&mut f);
    }
    if flow::narrow(&mut f) != 0 {
        f = pass::rebuild(&f);
        pass::settle_uniform(&mut f);
    }
    flow::straighten(&mut f);
    if f.parted {
        arms::keep_apart(&mut f);
    }
    let mut pixels = if opts.stage == ShaderStage::Pixel { pixel::plan(&mut f, &opts.target) } else { None };
    let shape = flow::shape(&mut f)?;
    let (at, live) = flow::place(&f, opts.stage == ShaderStage::Mesh);
    mem::astray(&f, &live)?;
    let stuck = flow::stuck(&f, &at, &live);
    if let Some(work) = &mut pixels {
        work.early_depth = opts.target.tunes(23) && pixel::can_test_early(&f, &live);
    }
    let early = pixels.is_some_and(|work| work.early_depth);
    let mut out = emit::Emit::new(&f, opts, at, live, stuck, &strides, opts.target.image_handles, quads, shapes, code);
    out.short = short;
    let (words, specs) = out.run(&shape, early)?;
    let value_at = crate::ir::nir::specialized_words(&words, &specs);
    let literal_samplers = specs
        .iter()
        .zip(&literals)
        .map(|(id, &(ssharp, compare))| {
            let word_offset = value_at.get(id).copied().ok_or(Refused("a sampler of its own with no word".into()))?;
            Ok(LiteralSamplerSlot { ssharp, compare, word_offset })
        })
        .collect::<Result<_, Refused>>()?;
    let lds_dwords = match opts.stage {
        ShaderStage::Compute => f.shared.unwrap_or(opts.lds_bytes / 4),
        ShaderStage::Mesh if f.insts.iter().any(|i| i.op == ir::Op::StoreShared) => mesh::group_words(opts),
        _ => 0,
    };
    pixel::report(pixels);
    Ok(CompiledShader {
        stage: opts.stage,
        words,
        entry_point: opts.entry_point.clone(),
        workgroup_size: if geometry { mesh::group_size(&f, opts) } else { f.size.unwrap_or(opts.workgroup_size.map(|n| n.max(1))) },
        lds_dwords,
        uses_raw_desc: false,
        uses_bvh64: false,
        uses_demote: false,
        wave64: opts.wave64,
        harness_points: Vec::new(),
        literal_samplers,
    })
}
