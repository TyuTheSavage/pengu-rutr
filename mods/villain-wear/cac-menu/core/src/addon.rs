//! Generic SFW extension tab and runtime hook registry for external `/mods/*.so` add-ons.
//! Ships with zero add-ons registered; external add-ons call [`register`] at load time.

use std::sync::{LazyLock, RwLock};

use crate::catalog::{Catalog, Gender, Item, Sources};

#[derive(Clone, Debug)]
pub struct AddonItem {
    pub id: u32,
    pub gender: Gender,
    pub category: String,
    pub chip: String,
    pub name: String,
    pub variant: String,
}

pub struct AddonTab {
    pub label: String,
    pub categories: Vec<(String, String)>,
    pub items: Vec<AddonItem>,
    pub hidden_strip_ids: Vec<u32>,
    pub unlock_extra_anims: bool,
    pub gate: Box<dyn Fn(u64, &str, &[u32]) -> Result<(), String> + Send + Sync>,
    pub is_preset: Box<dyn Fn(u32) -> bool + Send + Sync>,
    pub is_protected_item: Box<dyn Fn(u32) -> bool + Send + Sync>,
    pub fit_anchor: Box<dyn Fn(u32) -> u32 + Send + Sync>,
    pub preset_look: Box<
        dyn Fn(u32, &[u32], Gender, &mut dyn FnMut(u32) -> Option<String>) -> Option<Vec<u32>>
            + Send
            + Sync,
    >,
    pub tab_strip_cat: Box<dyn Fn(&str) -> bool + Send + Sync>,
    pub preview_strip_cat: Box<dyn Fn(u32, &str) -> bool + Send + Sync>,
    pub category_view: Box<dyn Fn(&str) -> Option<u8> + Send + Sync>,
}

static ADDON: LazyLock<RwLock<Option<AddonTab>>> = LazyLock::new(|| RwLock::new(None));

fn read_addon() -> std::sync::RwLockReadGuard<'static, Option<AddonTab>> {
    ADDON.read().unwrap_or_else(|e| e.into_inner())
}

pub fn register(tab: AddonTab) {
    let mut g = ADDON.write().unwrap_or_else(|e| e.into_inner());
    *g = Some(tab);
}

pub fn is_loaded() -> bool {
    read_addon().is_some()
}

pub fn tab_label() -> Option<String> {
    read_addon().as_ref().map(|t| t.label.clone())
}

pub fn categories() -> Vec<(String, String)> {
    read_addon().as_ref().map(|t| t.categories.clone()).unwrap_or_default()
}

pub fn is_addon_category(cat: &str) -> bool {
    read_addon()
        .as_ref()
        .is_some_and(|t| t.categories.iter().any(|(c, _)| c == cat))
}

pub fn chip_for_category(cat: &str) -> Option<String> {
    read_addon().as_ref().and_then(|t| {
        t.categories
            .iter()
            .find(|(c, _)| c == cat)
            .map(|(_, chip)| chip.clone())
    })
}

pub fn is_preset(id: u32) -> bool {
    read_addon().as_ref().is_some_and(|t| (t.is_preset)(id))
}

pub fn is_protected_item(id: u32) -> bool {
    read_addon().as_ref().is_some_and(|t| (t.is_protected_item)(id))
}

pub fn fit_anchor(id: u32) -> u32 {
    read_addon().as_ref().map_or(id, |t| (t.fit_anchor)(id))
}

pub fn gate(model: u64, name: &str, worn: &[u32]) -> Result<(), String> {
    match read_addon().as_ref() {
        Some(t) => (t.gate)(model, name, worn),
        None => Err("No add-on loaded.".to_string()),
    }
}

pub fn tab_strip_cat(cat: &str) -> bool {
    read_addon().as_ref().is_some_and(|t| (t.tab_strip_cat)(cat))
}

pub fn hidden_strip_ids() -> Vec<u32> {
    read_addon()
        .as_ref()
        .map(|t| t.hidden_strip_ids.clone())
        .unwrap_or_default()
}

pub fn category_view(cat: &str) -> Option<u8> {
    read_addon().as_ref().and_then(|t| (t.category_view)(cat))
}

pub fn unlock_extra_anims() -> bool {
    read_addon().as_ref().is_some_and(|t| t.unlock_extra_anims)
}

pub fn add_to_catalog(cat: &mut Catalog) {
    let items: Vec<AddonItem> = match read_addon().as_ref() {
        Some(t) => t.items.clone(),
        None => return,
    };
    for x in items {
        let variant = if x.variant.is_empty() { None } else { Some(x.variant) };
        cat.add(Item {
            id: x.id,
            gender: x.gender,
            category: x.category.clone(),
            name: x.name,
            variant,
            sources: Sources::NONE,
        });
        cat.set_category(x.id, &x.category);
    }
}
