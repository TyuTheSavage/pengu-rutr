use std::cmp::{Ordering, Reverse};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, OnceLock};
use std::time::Instant;

use pengvin_probe::{Mutex, MutexGuard};
use pengvin_shader::lane::merge::{self, Gathered, Leaf, MOST_HELD, MOST_VARIANTS};
use pengvin_shader::lane::{Lists, lists};

use super::{
    Binding, CompactCompute, MadeStage, NativeProgram, Program, Recipe, StageInput, StageIo, VK_SHADER_STAGE_COMPUTE_BIT, backend,
    build_compute_pso, compute_options, objects, store_objects,
};
use crate::d3d12x::compiler;
use crate::d3d12x::object_store::family::Family as Kept;
use crate::vk::VkBufferAlloc;
use crate::vk::ffi::{VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VkShaderEXT};

type Key = [u8; 32];

const QUIET: u64 = 240;
const SPARE: u64 = 3 << 30;
const AT_ONCE: usize = 3;
const KEPT_LEAVES: usize = 3_000_000;
const FAMILY_WORDS: usize = 500_000;
const FAMILIES: &str = "ray-families.txt";

pub(in crate::d3d12x) struct Family {
    pub shader: VkShaderEXT,
    pub constants: u64,
    pub whole: bool,
    full: bool,
    members: Vec<Key>,
    sketch: Vec<u32>,
    _object: Arc<objects::StageObject>,
    _constants: VkBufferAlloc,
}

#[derive(Clone)]
pub(in crate::d3d12x) struct Hit {
    pub family: Arc<Family>,
    pub variant: u32,
    pub lists: Lists,
}

struct Member {
    key: Key,
    id: u32,
    lists: Lists,
    program: Arc<CompactCompute>,
    sketch: OnceLock<Vec<u32>>,
    size: AtomicUsize,
    leaf: Mutex<Option<Arc<Leaf>>>,
    passed: AtomicBool,
    gathering: AtomicBool,
    seat: Mutex<Option<(Arc<Family>, u32)>>,
}

#[derive(Default)]
pub(super) struct Cell {
    asked: AtomicBool,
    member: OnceLock<Option<Arc<Member>>>,
}

struct Cluster {
    members: Vec<Arc<Member>>,
    old: usize,
    sketch: Vec<u32>,
}

struct Book {
    members: HashMap<Key, Arc<Member>>,
    families: HashMap<Key, Arc<OnceLock<Option<Arc<Family>>>>>,
    waiting: Vec<Arc<Member>>,
    most: usize,
}

static BOOK: LazyLock<Mutex<Book>> = LazyLock::new(|| {
    Mutex::new(Book { members: HashMap::new(), families: HashMap::new(), waiting: Vec::new(), most: MOST_VARIANTS })
});
static WAITING: AtomicUsize = AtomicUsize::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);
static GATHERING: AtomicUsize = AtomicUsize::new(0);
static HELD: AtomicUsize = AtomicUsize::new(0);

fn book() -> MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

fn told(program: &CompactCompute) -> Recipe<'_> {
    Recipe::resolve(program.patched(), program.stage, compute_options(program, false))
}

fn input(vk: &backend::VkBackend, translation: Key) -> StageInput {
    StageInput {
        translation,
        stage: VK_SHADER_STAGE_COMPUTE_BIT,
        link: objects::Link::default(),
        subgroups: vk.shader_object_subgroups(VK_SHADER_STAGE_COMPUTE_BIT, false),
    }
}

fn shared(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => (i, j, count) = (i + 1, j + 1, count + 1),
        }
    }
    count
}

fn united(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut all = Vec::with_capacity(a.len().max(b.len()));
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        all.push(a[i].min(b[j]));
        let order = a[i].cmp(&b[j]);
        i += usize::from(order != Ordering::Greater);
        j += usize::from(order != Ordering::Less);
    }
    all.extend_from_slice(&a[i..]);
    all.extend_from_slice(&b[j..]);
    all
}

impl Member {
    fn of(program: &Arc<CompactCompute>, recipe: &Recipe<'_>, lists: Lists) -> Arc<Self> {
        Arc::new(Self {
            key: recipe.translation(),
            id: recipe.id,
            lists,
            program: Arc::clone(program),
            sketch: OnceLock::new(),
            size: AtomicUsize::new(0),
            leaf: Mutex::new(None),
            passed: AtomicBool::new(false),
            gathering: AtomicBool::new(false),
            seat: Mutex::new(None),
        })
    }

    fn sketch(&self) -> &[u32] {
        self.sketch.get().map_or(&[], Vec::as_slice)
    }

    fn size(&self) -> usize {
        self.size.load(Relaxed)
    }

    fn read(&self) -> Result<Arc<Leaf>, String> {
        let mut held = self.leaf.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(leaf) = held.as_ref() {
            return Ok(Arc::clone(leaf));
        }
        let recipe = told(&self.program);
        let leaf = merge::leaf(&merge::Member { code: recipe.source(), options: &recipe.options }).map_err(|why| why.0)?;
        let (leaf, size) = (Arc::new(leaf), self.size.load(Relaxed));
        if size == 0 {
            self.size.store(leaf.size(), Relaxed);
            let _ = self.sketch.set(merge::sketch(&leaf));
        }
        if HELD.load(Relaxed) + leaf.size() <= KEPT_LEAVES {
            HELD.fetch_add(leaf.size(), Relaxed);
            *held = Some(Arc::clone(&leaf));
        }
        Ok(leaf)
    }

    fn forget(&self) {
        if let Some(leaf) = self.leaf.lock().unwrap_or_else(|e| e.into_inner()).take() {
            HELD.fetch_sub(leaf.size(), Relaxed);
        }
    }

    fn seat(&self) -> MutexGuard<'_, Option<(Arc<Family>, u32)>> {
        self.seat.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn sit(&self, family: &Arc<Family>, variant: u32) {
        let mut seat = self.seat();
        if seat.as_ref().is_none_or(|(held, _)| held.members.len() < family.members.len()) {
            *seat = Some((Arc::clone(family), variant));
        }
    }
}

impl Binding {
    pub(in crate::d3d12x) fn hit(&self, program: &Arc<CompactCompute>) -> Option<Hit> {
        let shape = !program.wave64 && matches!(&program.io, StageIo::Cs(io) if io.threads == [32, 1, 1]);
        if !shape {
            return None;
        }
        let cell = &self.hits;
        if !cell.asked.load(Relaxed) && !cell.asked.swap(true, Relaxed) {
            let (cell, program) = (Arc::clone(cell), Arc::clone(program));
            compiler::specialize_soon(move || {
                let _ = cell.member.set(find(&program));
            });
        }
        let member = cell.member.get()?.as_ref()?;
        let (family, variant) = member.seat().clone()?;
        Some(Hit { family, variant, lists: member.lists })
    }
}

fn find(program: &Arc<CompactCompute>) -> Option<Arc<Member>> {
    let vk = backend::get()?;
    let recipe = told(program);
    if !matches!(recipe.program, Program::Title) {
        return None;
    }
    let lists = lists(recipe.source(), &recipe.options)?;
    let member = {
        let mut book = book();
        if let Some(known) = book.members.get(&recipe.translation()) {
            return Some(Arc::clone(known));
        }
        let member = Member::of(program, &recipe, lists);
        book.members.insert(member.key, Arc::clone(&member));
        member
    };
    if !restored(vk, &member) {
        match member.read() {
            Ok(_) => {
                let mut book = book();
                book.waiting.push(Arc::clone(&member));
                WAITING.store(book.waiting.len(), Relaxed);
                LAST.store(crate::frame::current(), Relaxed);
            }
            Err(why) => tracing::debug!(program = format_args!("{:08x}", recipe.id), %why, "shades its ray hits alone"),
        }
    }
    Some(member)
}

fn restored(vk: &'static backend::VkBackend, member: &Arc<Member>) -> bool {
    let near = {
        let book = book();
        let made = book.families.values().filter_map(|cell| cell.get()?.as_ref());
        made.filter(|family| family.members.contains(&member.key)).max_by_key(|family| family.members.len()).cloned()
    };
    let family = near.or_else(|| {
        let key = vk.object_store.family_of(&member.key)?;
        let cell = Arc::clone(book().families.entry(key).or_default());
        cell.get_or_init(|| restore(vk, key)).clone()
    });
    if let Some(family) = &family {
        seat(family);
    }
    member.seat().is_some()
}

fn restore(vk: &'static backend::VkBackend, key: Key) -> Option<Arc<Family>> {
    let kept = vk.object_store.family(&key)?;
    let input = input(vk, key);
    let (object, _) = objects::stored_stage(vk, &input, || vk.stored_object(&input.key()))?;
    objects::warm::asked(&input, &object);
    place(vk, object, kept)
}

fn place(vk: &'static backend::VkBackend, object: Arc<objects::StageObject>, kept: Kept) -> Option<Arc<Family>> {
    let Kept { members, table, sketch, whole, full, .. } = kept;
    let bytes = size_of_val(&table[..]);
    let constants = vk.ctx.create_fed_buffer(bytes as u64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true).ok()?;
    if constants.mapped.is_null() || constants.device_address == 0 || !constants.device_address.is_multiple_of(16) {
        return None;
    }
    unsafe { std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), constants.mapped, bytes) };
    Some(Arc::new(Family {
        shader: object.shader(),
        constants: constants.device_address,
        whole,
        full,
        members,
        sketch,
        _object: object,
        _constants: constants,
    }))
}

fn seat(family: &Arc<Family>) {
    let members: Vec<_> = {
        let book = book();
        family.members.iter().enumerate().filter_map(|(k, key)| Some((k as u32, Arc::clone(book.members.get(key)?)))).collect()
    };
    members.iter().for_each(|(variant, member)| member.sit(family, *variant));
    book().families.retain(|_, cell| cell.get().is_none_or(|made| made.as_ref().is_none_or(|made| Arc::strong_count(made) > 1)));
}

pub(in crate::d3d12x) fn tick() {
    let now = crate::frame::current();
    let gathering = GATHERING.load(Relaxed);
    if WAITING.load(Relaxed) == 0 || now.saturating_sub(LAST.load(Relaxed)) < QUIET || gathering >= compiler::soon_workers().min(AT_ONCE) {
        return;
    }
    if (pengvin_linux::mem::available() as u64) < SPARE * (gathering as u64 + 1) {
        LAST.store(now, Relaxed);
        return;
    }
    if GATHERING.compare_exchange(gathering, gathering + 1, Relaxed, Relaxed).is_err() {
        return;
    }
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            GATHERING.fetch_sub(1, Relaxed);
        }
    }
    let done = Done;
    compiler::specialize_soon(move || {
        let _done = done;
        group();
    });
}

fn grown(book: &Book, lead: &Member) -> Option<(Vec<Arc<Member>>, Vec<u32>)> {
    if lead.passed.swap(true, Relaxed) {
        return None;
    }
    let near = |family: &&Arc<Family>| 2 * shared(&family.sketch, lead.sketch()) >= lead.sketch().len();
    let made = book.families.values().filter_map(|cell| cell.get()?.as_ref());
    let family = made.filter(|family| !family.full && family.members.len() < book.most).filter(near).max_by_key(|family| shared(&family.sketch, lead.sketch()))?;
    let members = family.members.iter().map(|key| book.members.get(key).cloned()).collect::<Option<Vec<_>>>()?;
    Some((members, family.sketch.clone()))
}

fn picked() -> Option<Cluster> {
    let book = book();
    let mut left: Vec<_> = book.waiting.iter().filter(|member| !member.gathering.load(Relaxed)).cloned().collect();
    left.sort_by_key(|member| (Reverse(member.sketch().len()), member.key));
    let lead = Arc::clone(left.first()?);
    let (mut members, sketch) = grown(&book, &lead).unwrap_or_default();
    let old = members.len();
    let most = book.most;
    left.remove(0);
    let mut all = united(&sketch, lead.sketch());
    members.push(lead);
    let mut held: usize = members.iter().map(|member| member.size()).sum();
    while members.len() < most && held <= MOST_HELD {
        let known = |member: &Arc<Member>| (shared(&all, member.sketch()), member.sketch().len());
        let next = left
            .iter()
            .enumerate()
            .map(|(k, member)| (k, known(member)))
            .filter(|&(_, (held, size))| 2 * held >= size)
            .min_by_key(|&(_, (held, size))| (size - held) * 1024 / size.max(1));
        let Some((k, _)) = next else { break };
        let member = left.remove(k);
        all = united(&all, member.sketch());
        held += member.size();
        members.push(member);
    }
    members[old..].iter().for_each(|member| member.gathering.store(true, Relaxed));
    drop(book);
    Some(Cluster { members, old, sketch })
}

fn group() {
    let (Some(vk), Some(cluster)) = (backend::get(), picked()) else { return };
    let started = Instant::now();
    let made = gather(vk, &cluster);
    let Cluster { members, old, .. } = cluster;
    let ids = || members.iter().map(|member| format!("{:08x}", member.id)).collect::<Vec<_>>().join("+");
    let mut book = book();
    match made {
        Ok(Some((key, family))) => {
            book.waiting.retain(|member| !family.members.contains(&member.key));
            let cell = OnceLock::from(Some(Arc::clone(&family)));
            book.families.insert(key, Arc::new(cell));
            WAITING.store(book.waiting.len(), Relaxed);
            drop(book);
            seat(&family);
            members.iter().filter(|member| family.members.contains(&member.key)).for_each(|member| member.forget());
            remember(&members.iter().filter(|member| family.members.contains(&member.key)).map(|member| member.id).collect::<Vec<_>>());
            tracing::info!(programs = family.members.len(), of = members.len(), took = ?started.elapsed(), "ray hits of many materials share a shader");
        }
        Ok(None) => members[old..].iter().for_each(|member| member.passed.store(true, Relaxed)),
        Err(why) if members.len() > 1 => {
            tracing::warn!(programs = ids(), %why, "a family of ray hits was too much for one shader");
            members[old..].iter().for_each(|member| member.passed.store(true, Relaxed));
            if old == 0 {
                book.most = (members.len() / 2).max(1);
            }
        }
        Err(why) => {
            tracing::warn!(programs = ids(), %why, "shades its ray hits alone");
            book.waiting.retain(|member| member.key != members[0].key);
            WAITING.store(book.waiting.len(), Relaxed);
            members[0].forget();
        }
    }
    members[old..].iter().for_each(|member| member.gathering.store(false, Relaxed));
}

fn gather(vk: &'static backend::VkBackend, cluster: &Cluster) -> Result<Option<(Key, Arc<Family>)>, String> {
    let started = Instant::now();
    let Cluster { members, old, sketch } = cluster;
    let old = *old;
    let recipes: Vec<Recipe<'_>> = members.iter().map(|member| told(&member.program)).collect();
    let parts: Vec<_> = recipes.iter().map(|recipe| merge::Member { code: recipe.source(), options: &recipe.options }).collect();
    let leaves = members.iter().map(|member| member.read()).collect::<Result<Vec<_>, _>>()?;
    let (made, trace) = merge::gather(&parts, &leaves, old).map_err(|why| why.0)?;
    drop(leaves);
    let Gathered { mut shader, whole, full, taken, width, table } = made;
    if old != 0 && (taken.len() <= old || (0..old).any(|k| !taken.contains(&k))) {
        return Ok(None);
    }
    let mut bound = 0;
    backend::bind_literals(&mut shader.words, &shader.literal_samplers, |_, _| bound += 1);
    if bound != shader.literal_samplers.len() {
        return Err("one of its samplers has no number".to_owned());
    }
    let sketch = taken.iter().filter(|&&k| k >= old).fold(sketch.clone(), |all, &k| united(&all, members[k].sketch()));
    let taken: Vec<&Arc<Member>> = taken.iter().map(|&k| &members[k]).collect();
    let key = named(taken.iter().map(|member| &member.key));
    let input = input(vk, key);
    let spirv = objects::Spirv::recorded(shader.words, &trace, &[]);
    let (object, how) =
        objects::stage(vk, &input, &|key| vk.stored_object(key), &|key| vk.stored_object_by_spirv(key), &|| Arc::clone(&spirv))?;
    let stage = MadeStage { object: Arc::clone(&object), made: how, took: started.elapsed(), program: taken[0].id };
    let kept = Kept {
        members: taken.iter().map(|member| member.key).collect(),
        width,
        table,
        sketch,
        whole,
        full,
    };
    let saved = store_objects(vk, &[stage])
        .and_then(|()| vk.object_store.save_family(&key, &kept, spirv.proofs.first()).map_err(|why| why.to_string()));
    if let Err(why) = saved.or_else(|why| if vk.keeps_objects() { Err(why) } else { Ok(()) }) {
        tracing::warn!(%why, "a family of ray hits was not saved");
    }
    let family = place(vk, object, kept).ok_or("no memory for its constants")?;
    Ok(Some((key, family)))
}

fn named<'a>(members: impl Iterator<Item = &'a Key>) -> Key {
    let mut hash = blake3::Hasher::new();
    hash.update(b"ray-hits-v2");
    members.for_each(|key| {
        hash.update(key);
    });
    *hash.finalize().as_bytes()
}

fn kept_at() -> std::path::PathBuf {
    crate::d3d12x::object_store::shaders_dir().join(FAMILIES)
}

fn parsed(text: &str) -> Vec<Vec<u32>> {
    let ids = |line: &str| line.split_whitespace().map(|id| u32::from_str_radix(id, 16)).collect::<Result<Vec<_>, _>>();
    text.lines().filter_map(|line| ids(line).ok()).filter(|ids| (2..=MOST_VARIANTS).contains(&ids.len())).collect()
}

fn joined(mut all: Vec<Vec<u32>>, one: &[u32]) -> Vec<Vec<u32>> {
    if all.iter().any(|held| one.iter().all(|id| held.contains(id))) {
        return all;
    }
    all.retain(|held| !held.iter().all(|id| one.contains(id)));
    all.push(one.to_vec());
    all
}

fn remember(ids: &[u32]) {
    static WRITING: Mutex<()> = Mutex::new(());
    if ids.len() < 2 || !backend::get().is_some_and(|vk| vk.keeps_objects()) {
        return;
    }
    let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let path = kept_at();
    let all = joined(parsed(&std::fs::read_to_string(&path).unwrap_or_default()), ids);
    let line = |ids: &Vec<u32>| ids.iter().map(|id| format!("{id:08x}")).collect::<Vec<_>>().join(" ") + "\n";
    let fresh = path.with_extension("new");
    let written = std::fs::write(&fresh, all.iter().map(line).collect::<String>()).and_then(|()| std::fs::rename(&fresh, &path));
    if let Err(why) = written {
        tracing::warn!(%why, "a family of ray hits is not remembered for the next version");
    }
}

pub(in crate::d3d12x) fn planned() -> Vec<Vec<u32>> {
    if !backend::ray_hits() || !backend::get().is_some_and(|vk| vk.keeps_objects()) {
        return Vec::new();
    }
    let mut own = parsed(&std::fs::read_to_string(kept_at()).unwrap_or_default());
    let known: HashSet<u32> = own.iter().flatten().copied().collect();
    let more = parsed(include_str!("ray_families.txt"));
    own.extend(more.into_iter().filter(|ids| !ids.iter().all(|id| known.contains(id))));
    own
}

pub(in crate::d3d12x) struct Planned {
    members: Vec<Arc<Member>>,
}

impl Planned {
    pub(in crate::d3d12x) fn of(programs: Vec<NativeProgram>) -> Option<Self> {
        let vk = backend::get()?;
        let members: Vec<Arc<Member>> = programs
            .into_iter()
            .filter_map(|cs| {
                let pso = build_compute_pso(cs, true);
                let program = &pso.compute_template()?.program;
                let recipe = told(program);
                let lists = lists(recipe.source(), &recipe.options)?;
                Some(Member::of(program, &recipe, lists))
            })
            .collect();
        let own = |family: &Kept| 2 * family.members.iter().filter(|key| members.iter().any(|member| member.key == **key)).count() > members.len();
        let stands = |key: Key| vk.object_store.family(&key).as_ref().is_some_and(own) && vk.stored_object(&input(vk, key).key()).is_some();
        let made = members.iter().any(|member| vk.object_store.family_of(&member.key).is_some_and(stands));
        (members.len() > 1 && !made).then_some(Self { members })
    }

    pub(in crate::d3d12x) fn parts(&self) -> impl Iterator<Item = impl FnOnce() + Send + 'static> {
        self.members.iter().map(|member| {
            let member = Arc::clone(member);
            move || drop(member.read())
        })
    }

    pub(in crate::d3d12x) fn make(self) -> Result<usize, String> {
        let vk = backend::get().ok_or("no device")?;
        let _permit = compiler::acquire_heavy_permit(FAMILY_WORDS);
        let cluster = Cluster { members: self.members, old: 0, sketch: Vec::new() };
        let made = gather(vk, &cluster);
        cluster.members.iter().for_each(|member| member.forget());
        Ok(made?.map_or(0, |(_, family)| family.members.len()))
    }
}
