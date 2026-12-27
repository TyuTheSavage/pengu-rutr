//! Community Mod Browser UI controller for the Mods page.
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, UNIX_EPOCH};

use pengvin_gui::locale::en;
use pengvin_gui::slint::{Image, ModelRc};
use pengvin_gui::{BrowserDep, BrowserMod, BrowserSource, BrowserStatus, ModEntry};

use super::icon;
use super::super::{App, post, s, view, worded};
use super::{ago, byline, count, kept};
use crate::mod_browser::{
    self, Catalog, CatalogMod, CatalogSnapshot, InstallMode, InstallProgress, ModStatus, Origin,
    SourceKind, dependents_of_cached, resolve_install_plan_cached, scan_statuses, sources,
};

#[derive(Default)]
pub(super) struct BrowserState {
    pub snapshot: Option<CatalogSnapshot>,
    pub categories: Vec<String>,
    /// Cached per-mod install/update status; refreshed on catalog load and folder/install changes
    /// rather than hitting disk on every search keystroke.
    pub statuses: HashMap<String, ModStatus>,
    pub loading_id: u64,
    pub last_source: Option<SourceKind>,
    /// Where the added sources are kept; `None` means `mod-sources.toml` in the config folder.
    pub sources_file: Option<PathBuf>,
    /// Set to stop the running load's fetches once a newer load replaces it.
    pub cancel_load: Arc<AtomicBool>,
    /// Set to stop an in-flight mod install/update when the user clicks Cancel or the launcher closes.
    pub cancel_install: Arc<AtomicBool>,
    /// Why the sources file could not be read, as last shown; cleared once it reads again.
    pub file_problem: String,
    /// The icons the catalog gives its mods, decoded once per catalog.
    pub icons: HashMap<String, Image>,
    /// When each folder of the built-in catalog last changed ([`mod_browser::changed_folders`]). They
    /// come after the catalog; until then those of the load before stand.
    pub dates: HashMap<String, u64>,
}

/// What the catalog's list is narrowed to.
struct Search {
    query: String,
    category: Option<String>,
    /// The starred mods, when only they are listed.
    favorites: Option<BTreeSet<String>>,
}

impl Search {
    fn finds(&self, item: &CatalogMod) -> bool {
        self.favorites.as_ref().is_none_or(|favorites| favorites.contains(&item.id))
            && matches_browser(item, &self.query, self.category.as_deref())
    }
}

/// What an install from the catalog does.
#[derive(Clone, Copy)]
enum Action {
    Install(InstallMode),
    /// Over the one in the folder, which keeps its switch.
    Update,
    /// In place of PengVIn's old build of Kerosene ([`mod_browser::migrate_old_kerosene`]).
    MoveKerosene,
}

/// What a load's thread works from.
pub(super) struct BrowserLoad {
    pub id: u64,
    pub links: Vec<sources::SourceLink>,
    /// Whether checkouts of sources not in `links` may be deleted: only when the whole sources
    /// file was read.
    pub prune: bool,
    pub file_problem: String,
    pub cancel: Arc<AtomicBool>,
}

impl BrowserState {
    /// When `item` was last updated, in seconds since 1970: what its catalog says, or when its folder
    /// changed, whichever is later. An added source's folders are not the built-in catalog's.
    fn updated(&self, item: &CatalogMod) -> Option<u64> {
        let folder = self.dates.get(&item.path).filter(|_| item.origin_key.is_empty()).copied();
        mod_browser::moment(&item.updated).max(folder)
    }

    fn sources_file(&self) -> PathBuf {
        self.sources_file.clone().unwrap_or_else(sources::sources_file)
    }
}

fn to_browser_source(origin: &Origin) -> BrowserSource {
    let detail = match () {
        _ if origin.commit.is_empty() => "",
        _ if origin.single_mod => en("Single mod · {commit}"),
        _ if origin.listed == 1 => en("Catalog · 1 mod · {commit}"),
        _ => en("Catalog · {count} mods · {commit}"),
    };
    BrowserSource {
        key: s(origin.link.as_ref().map(sources::SourceLink::canonical).unwrap_or_default()),
        label: s(&origin.label),
        detail: s(detail),
        listed: count(origin.listed),
        commit: s(short_commit(&origin.commit)),
        problem: s(&origin.problem),
        link: s(origin.link.as_ref().map(sources::SourceLink::web_url).unwrap_or_default()),
        builtin: origin.link.is_none(),
    }
}

fn short_commit(commit: &str) -> &str {
    commit.get(..9).unwrap_or(commit)
}

fn matches_browser(item: &CatalogMod, query: &str, category: Option<&str>) -> bool {
    if let Some(cat) = category
        && !item.category.eq_ignore_ascii_case(cat)
    {
        return false;
    }
    if query.is_empty() {
        return true;
    }
    let haystacks = [
        item.id.as_str(),
        item.name.as_str(),
        item.author.as_str(),
        item.category.as_str(),
        item.summary.as_str(),
        item.description.as_str(),
    ];
    query.split_whitespace().all(|word| {
        haystacks.iter().any(|field| field.to_lowercase().contains(word))
            || item.requires.iter().any(|dep| dep.to_lowercase().contains(word))
    })
}

fn to_browser_mod(
    snapshot: &CatalogSnapshot,
    item: &CatalogMod,
    statuses: &HashMap<String, ModStatus>,
    has_root: bool,
    installed: &[ModEntry],
    icon: Option<&Image>,
) -> BrowserMod {
    let key = item.key();
    let status = match statuses.get(&key) {
        Some(ModStatus::Installed { .. } | ModStatus::OtherSource { .. }) => BrowserStatus::Installed,
        Some(ModStatus::UpdateAvailable { .. }) => BrowserStatus::Update,
        _ => BrowserStatus::Available,
    };
    let managed = statuses.get(&key).is_some_and(ModStatus::managed);

    let requires_summary = item
        .requires
        .iter()
        .map(|id| snapshot.catalog.dependency(item, id).map_or(id.as_str(), |dep| dep.name.as_str()))
        .collect::<Vec<_>>()
        .join(", ");

    let missing_deps_count = count(if has_root {
        resolve_install_plan_cached(&snapshot.catalog, &key, statuses).map_or(0, |plan| plan.missing_deps.len())
    } else {
        item.requires.len()
    });

    let version_label = if item.version.is_empty() {
        String::new()
    } else {
        format!("v{}", item.version)
    };
    let byline = byline([item.author.as_str(), version_label.as_str()]);

    BrowserMod {
        id: s(&item.id),
        name: s(&item.name),
        byline: s(byline),
        version: s(&item.version),
        category: s(&item.category),
        summary: s(&item.summary),
        description: s(&item.description),
        library: s(&item.library),
        hotkeys: s(&item.hotkeys),
        notes: s(&item.notes),
        upstream: s(&item.upstream),
        requires_summary: s(requires_summary),
        missing_deps_count,
        cxx: item.cxx,
        has_source: item.has_source(),
        has_prebuilt: item.prebuilt.is_some(),
        prebuilt_info: s(match item.prebuilt.as_ref() {
            Some(p) if p.format_size().is_empty() => en("Third-party prebuilt ({source})  ·  SHA-256 verified"),
            Some(_) => en("Third-party prebuilt ({source})  ·  {size}  ·  SHA-256 verified"),
            None => "",
        }),
        prebuilt_source: s(item.prebuilt.as_ref().map(|p| p.source_label()).unwrap_or_default()),
        prebuilt_size: s(item.prebuilt.as_ref().map(|p| p.format_size()).unwrap_or_default()),
        status,
        origin: s(snapshot
            .origin_of(item)
            .filter(|origin| origin.link.is_some())
            .map(|origin| origin.label.as_str())
            .unwrap_or_default()),
        managed,
        other_source: matches!(statuses.get(&key), Some(ModStatus::OtherSource { .. })),
        key: s(key),
        ..tile(installed, &item.id, &item.name, icon)
    }
}

/// The tile of the mod `id` named `name`: its row's on the Installed list, where it is installed or
/// offered, else the `icon` its catalog gives it, else its initial on its tint.
fn tile(installed: &[ModEntry], id: &str, name: &str, icon: Option<&Image>) -> BrowserMod {
    let packaged = |file: &str| file.strip_prefix(id).is_some_and(|rest| rest.starts_with('/'));
    match installed.iter().find(|row| packaged(&row.file) || row.file.strip_prefix('/') == Some(id)) {
        Some(row) => BrowserMod {
            icon: row.icon.clone(),
            wordmark: row.wordmark,
            initial: row.initial.clone(),
            tint: row.tint,
            ..BrowserMod::default()
        },
        None => BrowserMod {
            icon: icon.cloned().unwrap_or_default(),
            initial: s(icon::initial(name)),
            tint: icon::tint(name),
            ..BrowserMod::default()
        },
    }
}

impl App {
    pub(super) fn browser_source(&self) -> SourceKind {
        SourceKind::GtaHub
    }

    pub(super) fn browser_open(&self) {
        let source = self.browser_source();
        let needs_load = {
            let shelf = self.mods.borrow();
            shelf.browser.snapshot.is_none() || shelf.browser.last_source != Some(source)
        };
        if needs_load {
            self.browser_refresh();
        } else {
            self.rescan_browser(None);
        }
    }

    /// Re-scans installed status for all catalog mods from `shelf.root` into the in-memory cache.
    pub(super) fn rescan_browser(&self, select_key: Option<String>) {
        self.refresh_shelf(None, select_key);
    }

    pub(super) fn refresh_shelf(&self, installed: Option<String>, catalog: Option<String>) {
        {
            let mut shelf = self.mods.borrow_mut();
            let statuses = match (shelf.browser.snapshot.as_ref(), shelf.root.as_deref()) {
                (Some(snapshot), Some(root)) => scan_statuses(&snapshot.catalog, root),
                _ => HashMap::new(),
            };
            shelf.browser.statuses = statuses;
        }
        self.mark_updates();
        self.show_mods(installed);
        self.show_browser(catalog);
    }

    /// Reloads the catalog and the added sources. Allowed while a load runs: this one replaces it.
    pub(super) fn browser_refresh(&self) {
        let source = self.browser_source();
        let BrowserLoad { id, links, prune, file_problem, cancel } = self.browser_start_load(source);
        self.off_thread(
            false,
            move || mod_browser::fetch_all(source, &links, prune, &cancel),
            move |app, snapshot| {
                app.browser_loaded(id, snapshot, file_problem);
                app.browser_date(id);
            },
        );
    }

    /// Finds out when the mods of load `id`'s built-in catalog were last updated, then shows it.
    fn browser_date(&self, id: u64) {
        let commit = match &self.mods.borrow().browser {
            browser if browser.loading_id != id => return,
            browser => browser.snapshot.as_ref().filter(|found| found.source == SourceKind::GtaHub).map(|found| found.commit.clone()),
        };
        let Some(commit) = commit.filter(|commit| !commit.is_empty()) else { return };
        self.off_thread(false, move || mod_browser::changed_folders(&commit), move |app, found| {
            if app.mods.borrow().browser.loading_id != id {
                return;
            }
            match found {
                Ok(dates) => app.mods.borrow_mut().browser.dates = dates,
                Err(why) => return tracing::warn!("mod catalog dates: {why:#}"),
            }
            app.show_browser(None);
        });
    }

    /// Starts a load from `source`: stops the load it replaces, reads the sources file, and lists
    /// its sources at once, so one whose seed hangs can be removed before the load ends.
    pub(super) fn browser_start_load(&self, source: SourceKind) -> BrowserLoad {
        let ui = self.mods_ui();
        ui.set_browser_source(s(source.label()));
        ui.set_browser_loading(true);
        ui.set_browser_error(s(""));
        let (id, file, cancel) = {
            let mut shelf = self.mods.borrow_mut();
            shelf.browser.loading_id += 1;
            shelf.browser.last_source = Some(source);
            // The load this one replaces stops its fetches, so it lets go of the build lock.
            shelf.browser.cancel_load.store(true, Ordering::Relaxed);
            shelf.browser.cancel_load = Arc::new(AtomicBool::new(false));
            (shelf.browser.loading_id, shelf.browser.sources_file(), shelf.browser.cancel_load.clone())
        };
        // A sources file that does not parse is reported, not overwritten or treated as empty. No
        // checkout is deleted unless every line was read.
        let (links, prune, file_problem) = match sources::load_from(&file) {
            Ok(loaded) if loaded.left_out.is_empty() => (loaded.links, true, String::new()),
            Ok(loaded) => (loaded.links, false, loaded.left_out.join(" ")),
            Err(why) => (Vec::new(), false, format!("{why:#}")),
        };
        let mut listed = CatalogSnapshot::builtin(source, String::new(), Catalog::default());
        for link in &links {
            listed.add_failed(link.clone(), String::new());
        }
        self.show_sources(&listed.origins);
        BrowserLoad { id, links, prune, file_problem, cancel }
    }

    fn show_sources(&self, origins: &[Origin]) {
        let ui = self.mods_ui();
        ui.set_browser_added_count(count(origins.len().saturating_sub(1)));
        ui.set_browser_sources(view::model(origins.iter().map(to_browser_source).collect()));
    }

    /// Saves a GitHub, GTAHub or Radicle link as an added source, then reloads the catalog with it. Allowed
    /// while a load runs: the reload replaces it.
    pub(super) fn browser_add_source(&self, input: &str) {
        if self.edit_sources(|file| sources::add_to(file, input).map(drop)) {
            self.mods_ui().set_browser_source_input(s(""));
        }
    }

    /// Removes an added source and reloads. Allowed while a load runs (its row is listed as the load
    /// starts), so a source whose seed hangs can be removed without editing the file.
    pub(super) fn browser_remove_source(&self, key: &str) {
        self.edit_sources(|file| sources::remove_from(file, key));
    }

    fn edit_sources(&self, edit: impl FnOnce(&Path) -> anyhow::Result<()>) -> bool {
        let ui = self.mods_ui();
        if ui.get_build_busy() {
            return false;
        }
        let file = self.mods.borrow().browser.sources_file();
        match edit(&file) {
            Ok(()) => {
                ui.set_browser_source_problem(s(""));
                self.browser_refresh();
                true
            }
            Err(why) => {
                ui.set_browser_source_problem(s(format!("{why:#}")));
                false
            }
        }
    }

    /// Shows the snapshot of load `id`, unless a newer load replaced it. `file_problem` says why the
    /// sources file could not be read, or is empty when it was.
    pub(super) fn browser_loaded(&self, id: u64, snapshot: CatalogSnapshot, file_problem: String) {
        if self.mods.borrow().browser.loading_id != id {
            return;
        }
        let ui = self.mods_ui();
        ui.set_browser_loading(false);
        {
            // The file's problem is shown until it reads again; a problem from adding or removing a
            // source is left as it is.
            let mut shelf = self.mods.borrow_mut();
            if !file_problem.is_empty() {
                ui.set_browser_source_problem(s(&file_problem));
            } else if !shelf.browser.file_problem.is_empty()
                && ui.get_browser_source_problem().as_str() == shelf.browser.file_problem
            {
                ui.set_browser_source_problem(s(""));
            }
            shelf.browser.file_problem = file_problem;
        }
        let categories = snapshot.catalog.categories();
        ui.set_browser_source(s(snapshot.source.label()));
        ui.set_browser_commit(s(short_commit(&snapshot.commit)));
        self.show_sources(&snapshot.origins);
        // With nothing listed, say why: the built-in catalog's problem, else the first source's.
        let problem = if snapshot.catalog.mods.is_empty() {
            snapshot
                .origins
                .iter()
                .map(|origin| origin.problem.as_str())
                .find(|problem| !problem.is_empty())
                .unwrap_or_default()
        } else {
            ""
        };
        ui.set_browser_error(s(problem));
        ui.set_browser_categories(view::strings(&categories));
        ui.set_browser_category(0);
        {
            let mut shelf = self.mods.borrow_mut();
            shelf.browser.categories = categories;
            shelf.browser.icons = snapshot
                .catalog
                .mods
                .iter()
                .filter_map(|item| Some((item.key(), icon::Icon::from_catalog(&item.icon)?.image())))
                .filter(|(_, image)| image.size().width > 0)
                .collect();
            shelf.browser.snapshot = Some(snapshot);
        }
        self.rescan_browser(None);
    }

    fn browser_search(&self) -> Search {
        let ui = self.mods_ui();
        let at = usize::try_from(ui.get_browser_category()).unwrap_or(0);
        let category = if at > 0 { self.mods.borrow().browser.categories.get(at).cloned() } else { None };
        let favorites = ui.get_browser_favorites_only().then(|| self.state.borrow().preferences.favorite_mods().clone());
        Search { query: ui.get_browser_query().to_lowercase(), category, favorites }
    }

    /// Filters and renders the browser list purely from the cached catalog and status map, choosing
    /// the entry `select_key` ([`CatalogMod::key`]) when given.
    pub(super) fn show_browser(&self, select_key: Option<String>) {
        let ui = self.mods_ui();
        let search = self.browser_search();
        let state = self.state.borrow();
        let favorites = state.preferences.favorite_mods();
        let shelf = self.mods.borrow();
        let Some(snapshot) = shelf.browser.snapshot.as_ref() else {
            return;
        };
        let has_root = shelf.root.is_some();

        let mut found: Vec<_> = snapshot
            .catalog
            .mods
            .iter()
            .filter(|item| search.finds(item))
            .map(|item| (shelf.browser.updated(item), item))
            .collect();
        if state.preferences.newest_mods_first() {
            // The undated go last, and mods updated together keep the catalog's order.
            found.sort_by_key(|&(updated, _)| Reverse(updated));
        }
        let shown: Vec<BrowserMod> = found
            .into_iter()
            .map(|(updated, item)| {
                let when = updated.and_then(|at| UNIX_EPOCH.checked_add(Duration::from_secs(at)));
                let (updated, updated_count) = when.map(ago).unwrap_or_default();
                BrowserMod {
                    favorite: favorites.contains(&item.id),
                    updated: s(updated),
                    updated_count,
                    ..to_browser_mod(snapshot, item, &shelf.browser.statuses, has_root, &shelf.all, shelf.browser.icons.get(&item.key()))
                }
            })
            .collect();

        let wanted = select_key.unwrap_or_else(|| ui.get_browser_chosen().key.to_string());
        let chosen = kept(&shown, |item| item.key.as_str() == wanted);
        if chosen.key != ui.get_browser_chosen().key {
            ui.set_browser_removing(s(""));
        }
        ui.set_browser_items(view::model(shown));
        ui.set_browser_chosen(chosen);
        drop(shelf);
        drop(state);
        self.fill_browser_relations();
    }

    pub(super) fn fill_browser_relations(&self) {
        let ui = self.mods_ui();
        let chosen_key = ui.get_browser_chosen().key.to_string();
        let shelf = self.mods.borrow();
        let Some(snapshot) = shelf.browser.snapshot.as_ref() else {
            ui.set_browser_deps(ModelRc::default());
            ui.set_browser_required_by(ModelRc::default());
            ui.set_browser_has_installed_dependents(false);
            return;
        };
        let deps: Vec<BrowserDep> = snapshot
            .catalog
            .entry(&chosen_key)
            .map(|item| {
                item.requires
                    .iter()
                    .map(|dep_id| {
                        let dep_entry = snapshot.catalog.dependency(item, dep_id);
                        let name = dep_entry.map_or(dep_id.as_str(), |d| d.name.as_str());
                        let key = dep_entry.map_or_else(|| dep_id.clone(), CatalogMod::key);
                        let installed = shelf
                            .browser
                            .statuses
                            .get(&key)
                            .is_some_and(ModStatus::is_installed);
                        BrowserDep { key: s(key), id: s(dep_id), name: s(name), installed }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let rev = dependents_of_cached(&snapshot.catalog, &chosen_key, &shelf.browser.statuses);
        let has_installed_dependents = rev.iter().any(|d| d.installed);
        let required_by: Vec<BrowserDep> = rev
            .into_iter()
            .map(|d| BrowserDep { key: s(d.key), id: s(d.id), name: s(d.name), installed: d.installed })
            .collect();

        ui.set_browser_deps(view::model(deps));
        ui.set_browser_required_by(view::model(required_by));
        ui.set_browser_has_installed_dependents(has_installed_dependents);
    }

    pub(super) fn browser_select_id(&self, key: &str) {
        let search = self.browser_search();
        let visible = self
            .mods
            .borrow()
            .browser
            .snapshot
            .as_ref()
            .and_then(|snap| snap.catalog.entry(key))
            .is_some_and(|item| search.finds(item));
        if !visible {
            let ui = self.mods_ui();
            ui.set_browser_query(s(""));
            ui.set_browser_category(0);
            ui.set_browser_favorites_only(false);
        }
        self.show_browser(Some(key.to_owned()));
    }

    /// Installs the catalog entry `key` over the one in the folder, which keeps its switch.
    pub(super) fn browser_update(&self, key: &str) {
        self.browser_run(key, Action::Update);
    }

    /// Installs the catalog entry `key`, Kerosene, in place of PengVIn's old build of it.
    pub(super) fn browser_move_kerosene(&self, key: &str) {
        self.browser_run(key, Action::MoveKerosene);
    }

    /// Installs the catalog entry `key` ([`CatalogMod::key`]) in `mode`, or, without one, updates it.
    pub(super) fn browser_install(&self, key: &str, mode: Option<InstallMode>) {
        self.browser_run(key, mode.map_or(Action::Update, Action::Install));
    }

    /// Updates the browser detail status card with a live install/update progress event.
    pub(super) fn show_browser_progress(&self, update: InstallProgress) {
        let ui = self.mods_ui();
        ui.set_browser_status(s(update.stage));
        ui.set_browser_status_detail(s(update.detail));
        ui.set_browser_progress(update.fraction.unwrap_or(-1.0));
    }

    /// Resets the browser detail status card when an install or update finishes or advances.
    pub(super) fn clear_browser_progress(&self) {
        let ui = self.mods_ui();
        ui.set_browser_cancelling(false);
        ui.set_browser_status(s(""));
        ui.set_browser_status_detail(s(""));
        ui.set_browser_progress(-1.0);
    }

    /// Cancels an in-flight single-mod browser install or update.
    pub(super) fn browser_cancel(&self) {
        let ui = self.mods_ui();
        if !ui.get_build_busy() || ui.get_updating_all() {
            return;
        }
        self.mods.borrow().browser.cancel_install.store(true, Ordering::Relaxed);
        ui.set_browser_cancelling(true);
    }

    /// Signals any in-flight mod-browser catalog or install git fetches to stop.
    pub(in super::super) fn close_browser(&self) {
        let shelf = self.mods.borrow();
        shelf.browser.cancel_load.store(true, Ordering::Relaxed);
        shelf.browser.cancel_install.store(true, Ordering::Relaxed);
        if let Some(queue) = &shelf.queue {
            queue.stop();
        }
    }

    /// Signals in-flight browser fetches to stop and waits briefly for their git process groups
    /// to exit before force-killing any survivors on final launcher shutdown.
    pub(in super::super) fn shutdown_browser(&self) {
        self.close_browser();
        sources::shutdown_fetches();
    }

    fn browser_run(&self, key: &str, action: Action) {
        // While sources are fetched, an install would wait on the build lock behind them.
        let ui = self.mods_ui();
        if !self.app().get_free() || ui.get_browser_loading() {
            return;
        }
        let (snapshot, root, cancel) = {
            let mut shelf = self.mods.borrow_mut();
            shelf.browser.cancel_install.store(true, Ordering::Relaxed);
            shelf.browser.cancel_install = Arc::new(AtomicBool::new(false));
            (shelf.browser.snapshot.clone(), shelf.root.clone(), shelf.browser.cancel_install.clone())
        };
        let (Some(snapshot), Some(root)) = (snapshot, root) else {
            return;
        };
        let target_key = key.to_owned();
        let shown = target_key.clone();
        let name = snapshot.catalog.entry(key).map_or(key, |item| item.name.as_str()).to_owned();
        let working = if matches!(action, Action::Install(_)) { en("Installing {mod}…") } else { en("Updating {mod}…") };
        ui.set_working(s(working));
        ui.set_working_mod(s(&name));
        ui.set_build_busy(true);
        ui.set_browser_cancelling(false);
        ui.set_browser_status(s(en("Preparing installation…")));
        ui.set_browser_status_detail(s(""));
        ui.set_browser_progress(-1.0);
        self.app().set_message(s(""));
        self.off_thread(
            false,
            move || {
                let progress = |update: InstallProgress| post(move |app| app.show_browser_progress(update));
                match action {
                    Action::Install(mode) => mod_browser::install_mod(&snapshot, &target_key, &root, mode, &cancel, progress),
                    Action::Update => mod_browser::update_mod(&snapshot, &target_key, &root, &cancel, progress),
                    Action::MoveKerosene => mod_browser::migrate_old_kerosene(&snapshot, &target_key, &root, &cancel, progress),
                }
                .map_err(|why| (mod_browser::is_cancelled(&why), format!("{why:#}")))
            },
            move |app, result| {
                let ui = app.mods_ui();
                ui.set_build_busy(false);
                ui.set_working(s(""));
                app.clear_browser_progress();
                match result {
                    Ok(names) => {
                        let done = if matches!(action, Action::Install(_)) { en("Installed {mods}.") } else { en("Updated {mods}.") };
                        app.app().set_success(s(worded(&app.ui, done, &[("mods", &names.join(", "))])));
                        app.fill_mods(None);
                    }
                    Err((true, _)) => {
                        let cancelled = if matches!(action, Action::Install(_)) {
                            en("Cancelled installing {mod}.")
                        } else {
                            en("Cancelled updating {mod}.")
                        };
                        app.app().set_message(s(worded(&app.ui, cancelled, &[("mod", &name)])));
                    }
                    Err((false, why)) => app.app().set_message(s(why)),
                }
                app.rescan_browser(Some(shown));
            },
        );
    }

    pub(super) fn browser_remove(&self, id: &str) {
        if !self.app().get_free() {
            return;
        }
        self.mods_ui().set_browser_removing(s(""));
        let Some(root) = self.mods.borrow().root.clone() else {
            return;
        };
        match mod_browser::remove_mod(&root, id) {
            Ok(()) => {
                self.app().set_success(s(worded(&self.ui, en("Removed {mod}."), &[("mod", id)])));

                self.fill_mods(None);
                self.rescan_browser(None);
            }
            Err(why) => self.app().set_message(s(format!("{why:#}"))),
        }
    }

    pub(super) fn wire_browser(self: &Rc<Self>) {
        let ui = self.mods_ui();
        ui.set_browser_source(s(self.browser_source().label()));

        let me = self.clone();
        ui.on_browser_open(move || me.browser_open());
        let me = self.clone();
        ui.on_browser_refresh(move || me.browser_refresh());
        let me = self.clone();
        ui.on_browser_filter(move || me.show_browser(None));
        let me = self.clone();
        ui.on_browser_chose(move || {
            me.mods_ui().set_browser_removing(s(""));
            me.fill_browser_relations();
        });
        let me = self.clone();
        ui.on_browser_select_id(move |id| me.browser_select_id(&id));
        let me = self.clone();
        ui.on_browser_install(move |id| me.browser_install(&id, Some(InstallMode::PrebuiltPreferred)));
        let me = self.clone();
        ui.on_browser_install_source(move |id| me.browser_install(&id, Some(InstallMode::SourceOnly)));
        let me = self.clone();
        ui.on_browser_update(move |id| me.browser_update(&id));
        let me = self.clone();
        ui.on_browser_cancel(move || me.browser_cancel());
        let me = self.clone();
        ui.on_browser_remove(move |id| me.browser_remove(&id));
        let me = self.clone();
        ui.on_browser_add_source(move |input| me.browser_add_source(&input));
        let me = self.clone();
        ui.on_browser_remove_source(move |key| me.browser_remove_source(&key));
    }
}
