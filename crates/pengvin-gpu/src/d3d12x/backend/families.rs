use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use pengvin_probe::Mutex;

use super::super::object_store::{
    ObjectStore, ObjectStoreIdentity,
    family::{Alias, Family, Kind, Manifest, Store, Table},
};
use super::super::objects::{self, Made, StageInput, StageObject};
use super::super::pipeline::mesh_layout_key;
use super::{
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_MESH_BIT_EXT,
    VkBackend,
};

mod pages;

type Key = [u8; 32];
const TABLE_LIMIT: usize = 128 << 20;
const BINARY_LIMIT: usize = 32 << 20;
const WARM_LIMIT: usize = 64;

struct Catalogue {
    store: Store,
    aliases: Mutex<HashMap<Key, Arc<OnceLock<Option<FamilyMember>>>>>,
}

pub(super) struct Families {
    compute: Catalogue,
    pixel: Catalogue,
    mesh: Catalogue,
    tables: Mutex<HashMap<Key, Arc<Mutex<Option<Resident>>>>>,
    backing: AtomicUsize,
    pages: Mutex<pages::Pages>,
}

#[derive(Clone, Copy)]
pub(crate) struct FamilyMember {
    key: Key,
    alias: Alias,
    pub(crate) standalone: bool,
    pub(crate) merged: Option<(Key, u32)>,
}

pub(in crate::d3d12x) struct FamilyBinding {
    pub object: Arc<StageObject>,
    pub made: Made,
    pub ordinal: u32,
    pub address: u64,
    pub count: u32,
}

struct Resident {
    members: Vec<(Key, u64)>,
    binary: Key,
    object: Arc<StageObject>,
    table: Option<Table>,
}

#[derive(Default)]
struct Warm {
    groups: usize,
    tables: usize,
    binaries: usize,
}

impl Catalogue {
    fn new(store: &ObjectStore, identity: ObjectStoreIdentity, driver: u32, kind: Kind) -> Self {
        let store = Store::new(store, identity, driver, kind);
        if objects::warm::listing() {
            let _ = store.index();
        }
        Self {
            store,
            aliases: Mutex::new(HashMap::new()),
        }
    }

    fn publish(&self, vk: &VkBackend, family: &Family) -> io::Result<()> {
        self.store.publish(&vk.object_store, family)?;
        self.aliases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        Ok(())
    }

    fn lookup(
        &self,
        vk: &VkBackend,
        member: impl FnOnce() -> StageInput,
        layout: Option<&Key>,
    ) -> Option<FamilyMember> {
        if !self.store.active() {
            return None;
        }
        let input = member();
        let key = self.store.member_key(&input, layout)?;
        self.member(vk, key, &input, true)
    }

    fn prepared(&self, member: &StageInput, layout: &Key) -> bool {
        self.store
            .member_key(member, Some(layout))
            .and_then(|key| self.store.prepared(&key))
            .is_some()
    }

    fn member(
        &self,
        vk: &VkBackend,
        key: Key,
        input: &StageInput,
        title: bool,
    ) -> Option<FamilyMember> {
        if !self.store.active() {
            return None;
        }
        let group = self.store.group(&key);
        if group.is_none() && self.store.index().is_some() {
            return None;
        }
        let cell = {
            let mut aliases = self.aliases.lock().unwrap_or_else(|e| e.into_inner());
            if self.store.kind != Kind::Compute && aliases.len() >= self.store.kind.limit() {
                aliases.get(&key).cloned().unwrap_or_default()
            } else {
                aliases.entry(key).or_default().clone()
            }
        };
        let member = (*cell.get_or_init(|| {
            let alias = self.store.alias(&key, input, title)?;
            let (standalone, merged) = match self.store.kind {
                Kind::Compute => (vk.object_is_stored(&key), vk.stored_merged(&key)),
                Kind::Pixel | Kind::Mesh => (false, None),
            };
            Some(FamilyMember {
                key,
                alias,
                standalone,
                merged,
            })
        }))?;
        let family = member.alias.input;
        if family.stage != input.stage
            || family.link != input.link
            || family.subgroups != input.subgroups
            || group.is_some_and(|expected| family.key() != expected)
        {
            return None;
        }
        Some(member)
    }
}

impl Families {
    pub(super) fn new(store: &ObjectStore, identity: ObjectStoreIdentity, driver: u32) -> Self {
        Self {
            compute: Catalogue::new(store, identity, driver, Kind::Compute),
            pixel: Catalogue::new(store, identity, driver, Kind::Pixel),
            mesh: Catalogue::new(store, identity, driver, Kind::Mesh),
            tables: Mutex::new(HashMap::new()),
            backing: AtomicUsize::new(0),
            pages: Mutex::new(pages::Pages::default()),
        }
    }

    fn catalogue(&self, alias: &Alias) -> Option<&Catalogue> {
        [&self.compute, &self.pixel, &self.mesh]
            .into_iter()
            .find(|catalogue| catalogue.store.kind.accepts(&alias.input))
    }

    fn slot(&self, key: Key) -> Arc<Mutex<Option<Resident>>> {
        self.tables
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(None)))
            .clone()
    }

    fn reserve(&self, size: usize) -> bool {
        self.backing
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(size).filter(|&total| total <= TABLE_LIMIT)
            })
            .is_ok()
    }

    fn open(
        &self,
        vk: &VkBackend,
        key: Key,
        alias: &Alias,
        warm: Option<&mut Warm>,
    ) -> Option<(Resident, Table, Made)> {
        let title = warm.is_none();
        let (tables, binaries) = match &warm {
            Some(used) => (
                TABLE_LIMIT.checked_sub(used.tables.max(self.backing.load(Ordering::Relaxed)))?,
                BINARY_LIMIT.checked_sub(used.binaries)?,
            ),
            None => (usize::MAX, usize::MAX),
        };
        let catalogue = self.catalogue(alias)?;
        let table = catalogue.store.table(alias, tables, title)?;
        if table.keys().get(alias.variant as usize) != Some(&key) {
            return None;
        }
        if !title {
            for (variant, &member) in table.keys().iter().enumerate() {
                let expected = Alias {
                    variant: variant as u32,
                    ..*alias
                };
                if catalogue.member(vk, member, &alias.input, false)?.alias != expected {
                    return None;
                }
            }
        }
        let mut binary_bytes = 0;
        let (object, made) = objects::family_stage(vk, &alias.input, || {
            let bytes = alias.load_binary(&vk.object_store, binaries, title)?;
            binary_bytes = bytes.len();
            Some(bytes)
        })?;
        if let Some(used) = warm {
            used.tables += table.bytes();
            used.binaries += binary_bytes;
        }
        let members = table.keys().iter().map(|&key| (key, 0)).collect();
        let resident = Resident {
            members,
            binary: alias.binary,
            object,
            table: None,
        };
        Some((resident, table, made))
    }

    fn warm(
        &self,
        vk: &VkBackend,
        catalogue: &Catalogue,
        entries: &Manifest,
        template: StageInput,
        used: &mut Warm,
    ) {
        let mut seen = HashSet::new();
        for key in entries.keys() {
            if used.groups >= WARM_LIMIT
                || used.tables >= TABLE_LIMIT
                || used.binaries >= BINARY_LIMIT
            {
                break;
            }
            let Some(FamilyMember {
                alias,
                standalone: false,
                merged: None,
                ..
            }) = catalogue.member(vk, key, &template, false)
            else {
                continue;
            };
            let group = alias.input.key();
            if !seen.insert(group) {
                continue;
            }
            let cell = self.slot(group);
            let mut slot = cell.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_some() {
                continue;
            }
            if let Some((mut resident, table, _)) = self.open(vk, key, &alias, Some(used))
                && self.reserve(table.bytes())
            {
                resident.table = Some(table);
                *slot = Some(resident);
                used.groups += 1;
            }
        }
    }

    fn bind(&self, vk: &VkBackend, member: FamilyMember) -> Option<FamilyBinding> {
        let FamilyMember { key, alias, .. } = member;
        let cell = self.slot(alias.input.key());
        let mut slot = cell.lock().unwrap_or_else(|e| e.into_inner());
        let mut made = Made::Registry;
        let mut temporary = None;
        if slot.is_none() {
            let (resident, table, how) = self.open(vk, key, &alias, None)?;
            *slot = Some(resident);
            temporary = Some(table);
            made = how;
        }
        let resident = slot.as_mut()?;
        let index = alias.variant as usize;
        let &(member, address) = resident.members.get(index)?;
        if member != key || resident.binary != alias.binary {
            return None;
        }
        let count = u32::try_from(resident.members.len()).ok()?;
        let binding = |address| FamilyBinding {
            object: resident.object.clone(),
            made,
            ordinal: alias.variant,
            address,
            count,
        };
        if address != 0 {
            return Some(binding(address));
        }
        if resident.table.is_none() {
            if temporary.is_none() {
                temporary = Some(
                    self.catalogue(&alias)?
                        .store
                        .table(&alias, usize::MAX, true)?,
                );
            }
            let table = temporary.as_ref()?;
            if table.keys().get(index) != Some(&key) {
                return None;
            }
            if self.reserve(table.bytes()) {
                resident.table = temporary.take();
            }
        }
        let program = resident
            .table
            .as_ref()
            .or(temporary.as_ref())?
            .material(index)?;
        let address = self.pages.lock().unwrap_or_else(|e| e.into_inner()).place(
            vk.ctx,
            alias.variant,
            program,
        )?;
        resident.members[index].1 = address;
        if resident.members.iter().all(|&(_, address)| address != 0)
            && let Some(table) = resident.table.take()
        {
            self.backing.fetch_sub(table.bytes(), Ordering::Relaxed);
        }
        Some(binding(address))
    }
}

impl VkBackend {
    pub(crate) fn compute_family(
        &self,
        members: &[StageInput],
        spirv: &[u32],
        table: &[u32],
    ) -> io::Result<Family> {
        let families = self.families.as_ref().ok_or(io::ErrorKind::Unsupported)?;
        families.compute.store.prepare(members, spirv, table, None)
    }

    pub(crate) fn pixel_family(
        &self,
        members: &[StageInput],
        spirv: &[u32],
        table: &[u32],
        layout: &Key,
    ) -> io::Result<Family> {
        let families = self.families.as_ref().ok_or(io::ErrorKind::Unsupported)?;
        families
            .pixel
            .store
            .prepare(members, spirv, table, Some(layout))
    }

    fn mesh_catalogue(&self) -> Option<&Catalogue> {
        let families = self.families.as_ref()?;
        (self.ctx.extensions.mesh_shader
            && self.shader_target.uniform_mesh_outputs
            && self.shader_target.quad_mask_word
            && self.shader_target.wave64 == pengvin_shader::spirv::Wave64::Paired)
            .then_some(&families.mesh)
    }

    pub(in crate::d3d12x) fn mesh_families_supported(&self) -> bool {
        self.mesh_catalogue().is_some()
    }

    fn graphics_catalogue(&self, stage: u32) -> Option<&Catalogue> {
        match stage {
            VK_SHADER_STAGE_FRAGMENT_BIT if self.ctx.extensions.fragment_quad_derivatives => {
                Some(&self.families.as_ref()?.pixel)
            }
            VK_SHADER_STAGE_MESH_BIT_EXT => self.mesh_catalogue(),
            _ => None,
        }
    }

    pub(crate) fn mesh_family(
        &self,
        members: &[StageInput],
        spirv: &[u32],
        table: &[u32],
    ) -> io::Result<Family> {
        let catalogue = self.mesh_catalogue().ok_or(io::ErrorKind::Unsupported)?;
        catalogue
            .store
            .prepare(members, spirv, table, Some(&mesh_layout_key()))
    }

    pub(crate) fn store_compute_family(&self, family: &Family) -> io::Result<()> {
        self.families
            .as_ref()
            .ok_or(io::ErrorKind::Unsupported)?
            .compute
            .publish(self, family)
    }

    pub(crate) fn store_pixel_family(&self, family: &Family) -> io::Result<()> {
        self.families
            .as_ref()
            .ok_or(io::ErrorKind::Unsupported)?
            .pixel
            .publish(self, family)
    }

    pub(crate) fn store_mesh_family(&self, family: &Family) -> io::Result<()> {
        self.mesh_catalogue()
            .ok_or(io::ErrorKind::Unsupported)?
            .publish(self, family)
    }

    pub(crate) fn stored_compute_family(&self, members: &[StageInput]) -> Option<StageInput> {
        self.families
            .as_ref()?
            .compute
            .store
            .restore(&self.object_store, members, None)
    }

    pub(crate) fn stored_pixel_family(
        &self,
        members: &[StageInput],
        layout: &Key,
    ) -> Option<StageInput> {
        self.families
            .as_ref()?
            .pixel
            .store
            .restore(&self.object_store, members, Some(layout))
    }

    pub(crate) fn stored_mesh_family(&self, members: &[StageInput]) -> Option<StageInput> {
        self.mesh_catalogue()?
            .store
            .restore(&self.object_store, members, Some(&mesh_layout_key()))
    }

    pub(crate) fn keep_compute_family_manifest(&self, stamp: &Key) -> io::Result<()> {
        let Some(families) = &self.families else {
            return Ok(());
        };
        families
            .compute
            .store
            .keep_manifest(&self.object_store, stamp)
    }

    pub(crate) fn keep_pixel_family_manifest(&self, stamp: &Key) -> io::Result<()> {
        let Some(families) = &self.families else {
            return Ok(());
        };
        families
            .pixel
            .store
            .keep_manifest(&self.object_store, stamp)
    }

    pub(crate) fn keep_mesh_family_manifest(&self, stamp: &Key) -> io::Result<()> {
        let Some(mesh) = self.mesh_catalogue() else {
            return Ok(());
        };
        mesh.store.keep_manifest(&self.object_store, stamp)
    }

    pub(crate) fn warm_families(&self, warm: bool) {
        let Some(families) = &self.families else {
            return;
        };
        let compute = families.compute.store.index();
        let mesh = self
            .mesh_catalogue()
            .and_then(|catalogue| catalogue.store.index());
        if !warm || (compute.is_none() && mesh.is_none()) {
            return;
        }
        let mut used = Warm::default();
        let template = |stage, link, wave64| StageInput {
            translation: [0; 32],
            stage,
            link,
            subgroups: self.shader_object_subgroups(stage, wave64),
        };
        if let Some(entries) = compute {
            let input = template(VK_SHADER_STAGE_COMPUTE_BIT, objects::Link::default(), false);
            families.warm(self, &families.compute, entries, input, &mut used);
        }
        let compute_groups = used.groups;
        if let Some(entries) = mesh {
            let link =
                objects::links(&[VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_FRAGMENT_BIT])[0];
            let input = template(VK_SHADER_STAGE_MESH_BIT_EXT, link, true);
            families.warm(self, &families.mesh, entries, input, &mut used);
        }
        tracing::info!(
            compute_groups,
            mesh_groups = used.groups - compute_groups,
            table_bytes = used.tables,
            binary_bytes = used.binaries,
            held_bytes = families.backing.load(Ordering::Relaxed),
            "shader families warmed"
        );
    }

    pub(crate) fn planned_compute_family(&self, key: &Key) -> bool {
        self.families
            .as_ref()
            .is_some_and(|f| f.compute.store.planned(key))
    }

    pub(in crate::d3d12x) fn graphics_families_active(&self, stage: u32) -> bool {
        self.graphics_catalogue(stage)
            .is_some_and(|catalogue| catalogue.store.active())
    }

    pub(in crate::d3d12x) fn may_use_graphics_family(
        &self,
        member: &StageInput,
        layout: &Key,
    ) -> bool {
        self.graphics_catalogue(member.stage)
            .is_some_and(|catalogue| {
                let store = &catalogue.store;
                store.active()
                    && (store.index().is_none()
                        || store
                            .member_key(member, Some(layout))
                            .and_then(|key| store.group(&key))
                            .is_some())
            })
    }

    pub(crate) fn prepared_pixel_family(&self, member: &StageInput, layout: &Key) -> bool {
        self.families
            .as_ref()
            .is_some_and(|f| f.pixel.prepared(member, layout))
    }

    pub(crate) fn prepared_mesh_family(&self, member: &StageInput) -> bool {
        self.mesh_catalogue()
            .is_some_and(|mesh| mesh.prepared(member, &mesh_layout_key()))
    }

    pub(crate) fn compute_family_member(
        &self,
        member: impl FnOnce() -> StageInput,
    ) -> Option<FamilyMember> {
        self.families.as_ref()?.compute.lookup(self, member, None)
    }

    pub(crate) fn use_compute_family(
        &self,
        member: FamilyMember,
    ) -> Option<(Arc<StageObject>, Made, u32, u64)> {
        if !Kind::Compute.accepts(&member.alias.input) {
            return None;
        }
        let family = self.families.as_ref()?.bind(self, member)?;
        Some((family.object, family.made, family.ordinal, family.address))
    }

    pub(in crate::d3d12x) fn graphics_family_member(
        &self,
        input: &StageInput,
        layout: &Key,
    ) -> Option<FamilyMember> {
        self.graphics_catalogue(input.stage)?
            .lookup(self, || *input, Some(layout))
    }

    pub(in crate::d3d12x) fn use_graphics_family(
        &self,
        member: FamilyMember,
    ) -> Option<FamilyBinding> {
        self.graphics_catalogue(member.alias.input.stage)?;
        self.families.as_ref()?.bind(self, member)
    }
}
