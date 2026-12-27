//! The Mods page: the libraries and plug-ins in the folder `title.mods` names, as the
//! title's loader will see them, and the mods PengVIn builds itself while that folder lacks them.
//! Files are inspected and renamed here, never loaded.
mod browser;
mod icon;
mod kerosene;
mod library;
pub(crate) use library::keep_one_kerosene;
mod offer;
mod readme;
mod spotify;
mod tidy;
mod update;
mod villain_wear;

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use pengvin_gui::locale::en;
use pengvin_gui::slint::{ComponentHandle, Image, Model, ModelRc, SharedString};
use pengvin_gui::{ModEntry, ModPicture, ModSetting, ModSettingKind, Mods, StylePack};
use pengvin_runtime::mods::{ConfigKind, SavedSetting, SavedValue, save_setting};

use super::{Activity, App, open, post, s, view, worded};

/// What the page lists: every entry of the last read, before the search narrows it.
#[derive(Default)]
pub(super) struct Shelf {
    root: Option<PathBuf>,
    /// The folder the install fills: `title.mods` while the config names no other.
    fallback: PathBuf,
    /// The folder's, then the ones it lacks that PengVIn builds.
    all: Vec<ModEntry>,
    /// Whether mods can be built into the folder (or why not), when fixed here instead of asked of
    /// the program's source.
    source: Option<Result<(), String>>,
    /// What the program's source last said about building each mod into the folder, kept until
    /// Refresh.
    refusals: Option<offer::Refusals>,
    /// The checkout whose mods' versions the folder's builds of them are compared with, when fixed
    /// here instead of the program's source.
    checkout: Option<PathBuf>,
    /// The rows that have an update.
    updates: Vec<update::Update>,
    /// The updates running in turn, while they do.
    queue: Option<update::Queue>,
    reading: u64,
    reader: Reader,
    browser: browser::BrowserState,
    /// What the open removal dialog asks about.
    removal: tidy::Removal,
}

/// What a read of the page found, off the UI thread.
#[derive(Default)]
struct Listed {
    listing: library::Listing,
    /// The mods PengVIn builds that the folder lacks.
    offers: Vec<offer::Offer>,
    /// Villain Wear's optional styles, when it is in the folder.
    styles: Option<StylePack>,
    /// What the read was told about building each mod into the folder, to keep.
    refusals: Option<offer::Refusals>,
    /// The updates to PengVIn's builds in the folder.
    updates: Vec<update::Update>,
    /// The folder has a mod from the catalog, which may have an update.
    catalogued: bool,
}

/// The README on the page.
#[derive(Default)]
struct Reader {
    path: SharedString,
    stamp: Option<readme::Stamp>,
    reading: u64,
}

impl Shelf {
    pub(super) fn new(fallback: PathBuf) -> Self {
        Self { fallback, ..Self::default() }
    }
}

/// The folder the page lists, and whether the config names it: `title.mods`, the default one only
/// once the install made it.
fn listed(asi: Option<&Path>, fallback: &Path) -> Option<(PathBuf, bool)> {
    let folder = asi?;
    if folder == fallback {
        fallback.is_dir().then(|| (folder.to_path_buf(), false))
    } else {
        Some((folder.to_path_buf(), true))
    }
}

/// The folder the list switches to once the open profile stops naming its own: the config's, under a profile,
/// or the default one.
fn inherited(file: &Path, profile: Option<&str>) -> Option<PathBuf> {
    let settings = match profile {
        Some(_) => crate::settings::resolve(Some(file), None, &[]).ok()?.settings,
        None => crate::settings::Settings::default(),
    };
    settings.title.mods.as_deref().map(Path::to_path_buf)
}

/// What Stop using folder asks: the mods stay in the folder, and the list shows `next`, or nothing. Nothing to ask
/// when the list would show what it shows now, or shows no folder. The question is English with the count of mods
/// in place of {count}, and the folder it returns in place of {folder}.
fn drop_question(mods: i32, shown: Option<&Path>, next: Option<&Path>) -> Option<(&'static str, String)> {
    // With no folder shown, no mod leaves the list.
    if next == shown || shown.is_none() {
        return None;
    }
    let question = match (mods, next.is_some()) {
        (0, true) => en("This folder stays as it is, and the list switches to {folder}."),
        (0, false) => en("This folder stays as it is, and the list is empty until you choose another."),
        (1, true) => en("Your mod stays in this folder, and the list switches to {folder}."),
        (1, false) => en("Your mod stays in this folder, and the list is empty until you choose another."),
        (_, true) => en("Your {count} mods stay in this folder, and the list switches to {folder}."),
        (_, false) => en("Your {count} mods stay in this folder, and the list is empty until you choose another."),
    };
    Some((question, next.map(view::short).unwrap_or_default()))
}

/// How long ago `when` was, in English with the number that goes in place of {count}, in the steps of
/// [`view::ago`].
fn ago(when: SystemTime) -> (&'static str, i32) {
    let seconds = when.elapsed().map(|passed| passed.as_secs()).unwrap_or(0);
    let count = |unit: u64| i32::try_from((seconds + unit / 2) / unit).unwrap_or(i32::MAX);
    match seconds {
        0..=89 => (en("just now"), 0),
        90..=5399 => (en("{count} minutes ago"), count(60)),
        5400..=129_599 => (en("{count} hours ago"), count(3600)),
        _ => (en("{count} days ago"), count(86_400)),
    }
}

/// One of a mod's own settings as a row: a switch, a slider with a tick where it starts, or a
/// choice.
fn option(setting: SavedSetting) -> ModSetting {
    let mut row = ModSetting {
        key: s(setting.key),
        label: s(setting.label),
        help: s(setting.description),
        held: setting.switched_off,
        ..ModSetting::default()
    };
    // A slider needs a step to move by.
    let slider = |row: &mut ModSetting, value: f64, start: f64, low: f64, high: f64, step: f64| {
        row.kind = ModSettingKind::Number;
        row.step = if step > 0.0 { step as f32 } else { ((high - low) / 100.0).max(1e-4) as f32 };
        (row.number, row.start, row.low, row.high) = (value as f32, start as f32, low as f32, high as f32);
    };
    match setting.kind {
        ConfigKind::Bool { value, .. } => {
            row.kind = ModSettingKind::Toggle;
            row.on = value;
        }
        ConfigKind::Int { value, default, min, max, step } => {
            slider(&mut row, value as f64, default as f64, min as f64, max as f64, step.max(1) as f64);
            row.whole = true;
        }
        ConfigKind::Float { value, default, min, max, step } => {
            slider(&mut row, value, default, min, max, step);
            row.decimals = [row.step, row.low, row.high, row.start]
                .map(|value| value.to_string().split_once('.').map_or(0, |(_, fraction)| fraction.len() as i32))
                .into_iter().max().unwrap_or(0).min(6);
        }
        ConfigKind::Choice { value, options, .. } => {
            row.kind = ModSettingKind::Choice;
            row.chosen = i32::try_from(value).unwrap_or(0);
            row.options = view::strings(options);
        }
        // The title's record leaves buttons out: they act in the running title only.
        ConfigKind::Button => {}
    }
    row
}

/// What a slider's new value is kept as: a whole number, or one without the noise of a float
/// that was a step away from another.
fn number(option: &ModSetting, value: f32) -> SavedValue {
    if option.whole {
        SavedValue::Int(value.round() as i64)
    } else {
        SavedValue::Float(value.to_string().parse().unwrap_or(f64::from(value)))
    }
}

impl library::Entry {
    fn row(self) -> ModEntry {
        let stem = Path::new(&self.file)
            .file_name()
            .and_then(|name| name.to_str())
            .map(|name| name.trim_start_matches('_').trim_end_matches(".disabled"))
            .map(|name| Path::new(name).file_stem().and_then(|stem| stem.to_str()).unwrap_or(name))
            .unwrap_or(&self.file)
            .to_owned();
        let byline = byline([self.meta.author.as_str(), self.meta.version.as_str()]);
        // A record is a file in the mods folder: a time past SystemTime's range shows nothing.
        let last = self.last.and_then(|last| Some((UNIX_EPOCH.checked_add(Duration::from_secs(last.at))?, last.error)));
        let (last_load, (when, count), load_error) = match last {
            None => ("", ("", 0), String::new()),
            Some((at, None)) => (en("Loaded {when}"), ago(at), String::new()),
            Some((at, Some(why))) => (en("Failed to load {when}"), ago(at), why),
        };
        let caption = if self.problem.is_empty() && !self.meta.author.is_empty() {
            self.meta.author.clone()
        } else {
            self.label.to_owned()
        };
        let title = if self.meta.name.is_empty() { stem } else { self.meta.name };
        let wordmark = self.kerosene.is_some();
        let settings = self.kerosene.map(kerosene::Settings::row).unwrap_or_default();
        // Kerosene's own banner first, as it shows above its settings.
        let banner = Some(settings.banner.clone()).filter(|banner| wordmark && banner.size().width > 0);
        let icon = banner.or_else(|| self.icon.map(|icon| icon.image())).unwrap_or_default();
        ModEntry {
            initial: s(icon::initial(&title)),
            tint: icon::tint(&title),
            title: s(title),
            icon,
            wordmark,
            caption: s(caption),
            author: s(&self.meta.author),
            label: s(self.label),
            byline: s(byline),
            description: s(self.meta.description),
            problem: s(self.problem),
            file: s(self.file),
            enabled: self.enabled,
            switchable: self.switchable,
            last_load: s(last_load),
            last_load_when: s(when),
            last_load_count: count,
            load_error: s(load_error),
            kerosene: wordmark,
            readme: s(self.readme.and_then(|path| path.into_os_string().into_string().ok()).unwrap_or_default()),
            settings,
            id: s(self.id),
            options: view::model(self.settings.into_iter().map(option).collect()),
            folder: s(self.data.map(|data| data.display().to_string()).unwrap_or_default()),
            network: self.network,
            removable: self.removable,
            ..ModEntry::default()
        }
    }
}

/// The pictures in one row, each where the ones before it end at a height of one, the row's length
/// at that height, and the longest two side by side there (the one picture's own, when alone).
fn gallery(pictures: Vec<readme::Picture>) -> (Vec<ModPicture>, f32, f32) {
    let wide: Vec<f32> = pictures.iter().map(|picture| picture.width() as f32 / picture.height().max(1) as f32).collect();
    let pair = wide.windows(2).map(|two| two[0] + two[1]).fold(if wide.len() == 1 { wide[0] } else { 0.0 }, f32::max);
    let mut span = 0.0;
    let row = pictures
        .into_iter()
        .zip(&wide)
        .map(|(picture, wide)| {
            let start = span;
            span += wide;
            ModPicture { picture: Image::from_rgba8(picture), start }
        })
        .collect();
    (row, span, pair)
}

fn matches(entry: &ModEntry, query: &str) -> bool {
    query.is_empty()
        || [&entry.title, &entry.byline, &entry.label, &entry.file]
            .iter()
            .any(|field| field.to_lowercase().contains(query))
}

fn byline(parts: [&str; 2]) -> String {
    parts.into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join("  /  ")
}

fn count(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

fn kept<T: Clone + Default>(shown: &[T], wanted: impl Fn(&T) -> bool) -> T {
    shown.iter().find(|&item| wanted(item)).or_else(|| shown.first()).cloned().unwrap_or_default()
}

fn inline(row: &str) -> Option<readme::Text> {
    let id = match offer::find(row) {
        Some(spec) => spec.id,
        None => Path::new(row).parent()?.to_str()?,
    };
    match id {
        villain_wear::ID => Some(readme::Text::Inline(villain_wear::README, villain_wear::PICTURES)),
        spotify::ID => Some(readme::Text::Inline(spotify::README, &[])),
        _ => None,
    }
}

impl App {
    fn mods_ui(&self) -> Mods<'_> {
        self.ui.global::<Mods>()
    }

    fn off_thread<T: Send + 'static>(
        &self,
        now: bool,
        work: impl FnOnce() -> T + Send + 'static,
        then: impl FnOnce(&App, T) + Send + 'static,
    ) {
        if now {
            return then(self, work());
        }
        std::thread::spawn(move || {
            let done = work();
            post(move |app| then(app, done));
        });
    }

    /// The folder a row keeps its files in: a package's own data folder, else the mods folder.
    fn mod_folder(&self, row: &str) -> Option<PathBuf> {
        let shelf = self.mods.borrow();
        let own = shelf.all.iter().find(|entry| entry.file == row).filter(|entry| !entry.folder.is_empty());
        own.map(|entry| PathBuf::from(entry.folder.as_str())).or_else(|| shelf.root.clone())
    }

    /// Read the folder again off the UI thread, then keep `select` (a path under the folder) chosen.
    pub(super) fn fill_mods(&self, select: Option<String>) {
        self.read_mods(select, false)
    }

    /// For an offscreen capture: read the folder on this thread, so the frame shows the list.
    pub(super) fn fill_mods_now(&self) {
        self.read_mods(None, true)
    }

    /// Stop using folder asks first, saying where the list goes, unless it would stay where it is.
    fn ask_drop_folder(&self) {
        let next = self.state.borrow().snapshot.as_ref().and_then(|snapshot| inherited(&snapshot.file(), snapshot.profile.as_deref()));
        let next = listed(next.as_deref(), &self.mods.borrow().fallback).map(|(folder, _)| folder);
        let shown = self.mods.borrow().root.clone();
        let ui = self.mods_ui();
        match drop_question(ui.get_installed_count(), shown.as_deref(), next.as_deref()) {
            Some((question, next)) => {
                ui.set_drop_detail(s(question));
                ui.set_drop_next(s(next));
            }
            None => {
                ui.set_drop_open(false);
                self.write("title.mods", None);
            }
        }
    }

    fn read_mods(&self, select: Option<String>, now: bool) {
        let (named, migration, own_folder) = {
            let state = self.state.borrow();
            let snapshot = state.snapshot.as_ref();
            let resolved = snapshot.and_then(|snapshot| snapshot.loaded.as_ref().ok()).map(|loaded| &loaded.resolved);
            (
                resolved.and_then(|resolved| resolved.settings.title.mods.as_deref().map(Path::to_path_buf)),
                resolved.map(|resolved| {
                    (
                        resolved.file.clone(),
                        resolved.profile.clone(),
                        resolved.settings.paths.saves.to_path_buf(),
                        resolved.settings.game.is_some(),
                    )
                }),
                snapshot.is_some_and(|snapshot| snapshot.sets("title.mods")),
            )
        };
        let fallback = self.mods.borrow().fallback.clone();
        let (root, in_profile) = listed(named.as_deref(), &fallback).unzip();
        let ui = self.mods_ui();
        ui.set_folder(s(root.as_deref().map(|r| r.display().to_string()).unwrap_or_default()));
        ui.set_in_profile(in_profile.unwrap_or(false));
        // The settings could not be read, so no folder is known.
        ui.set_unread(migration.is_none());
        ui.set_own_folder(own_folder);
        let (id, fixed_source, asked, fixed_checkout) = {
            let mut shelf = self.mods.borrow_mut();
            shelf.reading += 1;
            if shelf.root != root {
                // The removal dialog asks about mods of the folder the page leaves.
                shelf.removal = tidy::Removal::default();
                ui.set_remove_open(false);
            }
            shelf.root = root.clone();
            (shelf.reading, shelf.source.clone(), shelf.refusals.clone(), shelf.checkout.clone())
        };
        let read = move || {
            if let Some((config_file, profile, saves_dir, game_configured)) = migration
                && let Some(target_root) = named.as_deref()
            {
                let prefs = crate::settings::legacy_mod_prefs(&config_file, profile.as_deref());
                crate::mods_folder::migrate_legacy_setup(
                    target_root,
                    &fallback,
                    &saves_dir,
                    game_configured,
                    &prefs,
                );
            }
            let Some(root) = root else { return Listed::default() };
            let listing = match library::list(&root) {
                Ok(listing) => listing,
                Err(why) => {
                    let listing = library::Listing { problem: format!("{why:#}"), ..library::Listing::default() };
                    return Listed { listing, ..Listed::default() };
                }
            };
            let styles = listing
                .entries
                .iter()
                .find(|entry| villain_wear::package(&entry.file))
                .and_then(|entry| {
                    let package = root.join(Path::new(&entry.file).parent()?);
                    Some(villain_wear::discover(entry.data.as_deref()?, &package, &root))
                });
            // Off the UI thread: finding the source asks git, and what a build lacks asks more.
            let refusals = match asked.filter(|asked| fixed_source.is_none() && asked.of_folder(&root)) {
                Some(asked) => asked,
                None => {
                    let source = match fixed_source {
                        Some(fixed) => fixed.map(|()| None),
                        None => crate::mod_builds::Source::of_running().map(Some).map_err(|why| format!("{why:#}")),
                    };
                    offer::Refusals::of(&root, &source)
                }
            };
            let offers = offer::read(&root, &refusals);
            let entries = &listing.entries;
            let updates = match fixed_checkout.as_deref().or(refusals.checkout()) {
                Some(checkout) => update::built(&root, entries, checkout, &refusals),
                None => Vec::new(),
            };
            // The catalog has updates for what it installed, and Kerosene for PengVIn's old build of it.
            let catalogued = !now && entries.iter().any(|entry| {
                (entry.data.is_some()
                    && entry.file.split_once('/').is_some_and(|(id, _)| crate::mod_browser::read_record(&root, id).is_some()))
                    || (entry.kerosene.is_some() && crate::mod_browser::OLD_KEROSENE.contains(&entry.file.as_str()))
            });
            Listed { listing, offers, styles, refusals: Some(refusals), updates, catalogued }
        };
        ui.set_busy(true);
        self.off_thread(now, read, move |app, listed| {
            app.listed_mods(id, listed, select);
            app.show_readme(now);
        });
    }

    fn listed_mods(&self, id: u64, listed: Listed, select: Option<String>) {
        if self.mods.borrow().reading != id {
            return;
        }
        let Listed { listing: library::Listing { entries, problem }, offers, styles, refusals, updates, catalogued } = listed;
        if refusals.is_some() {
            self.mods.borrow_mut().refusals = refusals;
        }
        let ui = self.mods_ui();
        ui.set_busy(false);
        // Mods in a folder that has a problem are not started, so there is a choice to make there too.
        let modded = !problem.is_empty() || entries.iter().any(|entry| entry.enabled);
        ui.set_modded(modded);
        ui.set_problem(s(problem));
        self.mods.borrow_mut().all = entries
            .into_iter()
            .map(library::Entry::row)
            .map(|mut row| {
                if villain_wear::package(&row.file) {
                    row.styles = styles.unwrap_or(StylePack::Unavailable);
                }
                row
            })
            .chain(offers.into_iter().map(offer::Offer::row))
            .collect();
        self.mods.borrow_mut().updates = updates;
        self.refresh_shelf(select, None);
        if catalogued && self.mods.borrow().browser.last_source.is_none() {
            self.browser_refresh();
        }
    }

    /// Apply the search, the counts and the chosen row to what was last read.
    fn show_mods(&self, select: Option<String>) {
        let ui = self.mods_ui();
        let query = ui.get_query().to_lowercase();
        let starred = ui.get_favorites_only();
        let state = self.state.borrow();
        let favorites = state.preferences.favorite_mods();
        let shelf = self.mods.borrow();
        let mut shown: Vec<ModEntry> = shelf.all.iter().filter(|e| matches(e, &query)).cloned().map(|mut row| {
            if let Some(update) = shelf.updates.iter().find(|update| row.file == update.file) {
                update.mark(&mut row);
            }
            row.favorite = favorites.contains(row.id.as_str());
            row
        }).filter(|row| row.favorite || !starred).collect();
        tidy::arrange(&mut shown, state.preferences.enabled_mods_first());
        ui.set_removable_count(count(shelf.all.iter().filter(|e| tidy::unused(e)).count()));
        ui.set_update_count(count(shelf.updatable().count()));
        ui.set_installed_count(count(shelf.all.iter().filter(|e| !e.offered).count()));
        let mut enabled = shelf.all.iter().filter(|e| e.enabled);
        let first = enabled.next();
        let total = usize::from(first.is_some()) + enabled.count();
        ui.set_enabled_count(count(total));
        ui.set_enabled_name(first.filter(|_| total == 1).map(|row| row.title.clone()).unwrap_or_default());
        ui.set_no_files(shelf.all.iter().all(|e| e.offered));
        let wanted = select.unwrap_or_else(|| ui.get_chosen().file.to_string());
        ui.set_chosen(kept(&shown, |e| e.file.as_str() == wanted));
        ui.set_items(view::model(shown));
    }

    /// Show the chosen mod's README, read off the UI thread. The one on the page stays as it is, at
    /// the same place, until the file changes.
    fn show_readme(&self, offscreen: bool) {
        let ui = self.mods_ui();
        let chosen = ui.get_chosen();
        let (path, text) = match inline(&chosen.file) {
            Some(text) => (s(format!("inline:{}", chosen.file)), text),
            None => (chosen.readme.clone(), readme::Text::File(PathBuf::from(chosen.readme.as_str()))),
        };
        let (known, id, gallery) = {
            let mut shelf = self.mods.borrow_mut();
            // A README in the mods folder itself is beside a loose library, whose pictures are not
            // the ones there.
            let gallery = Path::new(path.as_str()).parent() != shelf.root.as_deref();
            let reader = &mut shelf.reader;
            reader.reading += 1;
            if reader.path != path {
                *reader = Reader { path: path.clone(), stamp: None, reading: reader.reading };
                ui.set_readme(ModelRc::default());
                ui.set_gallery(ModelRc::default());
                ui.set_gallery_span(0.0);
                ui.set_gallery_pair(0.0);
                ui.set_zoomed(-1);
                ui.set_featured(0);
                ui.set_scrolled(0.0);
            }
            (reader.stamp.clone(), reader.reading, gallery)
        };
        if path.is_empty() {
            return;
        }
        self.off_thread(offscreen, move || text.read(known.as_ref(), gallery), move |app, found| app.read_readme(id, found));
    }

    fn read_readme(&self, id: u64, found: Option<(readme::Stamp, Vec<readme::Block>, Vec<readme::Picture>)>) {
        let Some((stamp, mut blocks, pictures)) = found else { return };
        let mut shelf = self.mods.borrow_mut();
        if shelf.reader.reading != id {
            return;
        }
        shelf.reader.stamp = Some(stamp);
        let ui = self.mods_ui();
        let chosen = ui.get_chosen();
        if blocks.first().is_some_and(|block| block.titles(&chosen.title)) {
            blocks.remove(0);
        }
        ui.set_readme(view::model(blocks.into_iter().map(readme::Block::row).collect()));
        let (gallery, span, pair) = gallery(pictures);
        ui.set_gallery(view::model(gallery));
        ui.set_gallery_span(span);
        ui.set_gallery_pair(pair);
        ui.set_scrolled(0.0);
    }

    fn toggle_mod(&self, file: &str, enable: bool) {
        if self.state.borrow().activity != Activity::Idle || self.mods_ui().get_build_busy() {
            return self.fill_mods(None);
        }
        let Some(root) = self.mods.borrow().root.clone() else { return };
        if let Some(spec) = offer::find(file) {
            // Built into the folder, then switched on there like any mod. A row that can't be
            // built can't be switched.
            let buildable = self.mods.borrow().all.iter().any(|entry| entry.file == file && entry.switchable);
            if enable && buildable {
                return self.build_mod(spec, root);
            }
            return self.fill_mods(None);
        }
        self.switch_library(&root, file, enable);
    }

    /// Keeps a new value of the setting `key` of the row `file` for the title's next start.
    fn save_option(&self, file: &str, key: &str, value: impl FnOnce(&ModSetting) -> SavedValue) {
        let ui = self.mods_ui();
        if !self.app().get_free() || ui.get_busy() {
            return;
        }
        let chosen = ui.get_chosen();
        if chosen.file != file || chosen.id.is_empty() {
            return;
        }
        let Some(row) = chosen.options.iter().find(|row| row.key == key && !row.held) else { return };
        let Some(root) = self.mods.borrow().root.clone() else { return };
        let _lock = match crate::run::session::take_run_lock(&pengvin_core::paths::state_home(), "pengvin gui", None) {
            Ok(lock) => lock,
            Err(why) => return self.app().set_message(s(why.message())),
        };
        if let Err(why) = save_setting(&root, &chosen.id, key, value(&row)) {
            return self.app().set_message(s(worded(&self.ui, en("Couldn’t save the setting: {error}"), &[("error", &format!("{why:#}"))])));
        }
        self.app().set_message(SharedString::default());
        let saved = pengvin_runtime::mods::saved_settings(&root, &chosen.id);
        if saved.len() != chosen.options.row_count() {
            return self.fill_mods(Some(file.to_owned()));
        }
        for (i, setting) in saved.into_iter().enumerate() {
            chosen.options.set_row_data(i, option(setting));
        }
    }

    /// Switches the library `file` of the mods folder `root`.
    fn switch_library(&self, root: &Path, file: &str, enable: bool) {
        match library::toggle(root, file, enable) {
            Ok(target) => {
                let renamed = target.strip_prefix(root).ok().and_then(Path::to_str).map(str::to_owned);
                // The read the profile write starts keeps the chosen row under its new name.
                let ui = self.mods_ui();
                let mut chosen = ui.get_chosen();
                if let Some(renamed) = renamed.as_deref().filter(|_| chosen.file == file) {
                    chosen.file = s(renamed);
                    ui.set_chosen(chosen);
                }
                self.app().set_message(s(""));
                self.fill_mods(renamed);
            }
            Err(why) => {
                self.app().set_message(s(format!("{why:#}")));
                self.fill_mods(None);
            }
        }
    }

    /// Builds `spec` off the UI thread into the mods folder `root`, chosen when it starts, then
    /// switches it on there.
    fn build_mod(&self, spec: &'static crate::mod_builds::Spec, root: PathBuf) {
        if !self.app().get_free() {
            return self.fill_mods(None);
        }
        let ui = self.mods_ui();
        ui.set_build_busy(true);
        ui.set_working(s(en("Building {mod}…")));
        ui.set_working_mod(s(spec.name));
        self.app().set_message(s(worded(&self.ui, en("Building {mod}…"), &[("mod", spec.name)])));
        let into = root.clone();
        self.off_thread(
            false,
            move || crate::mod_builds::build_for_running(spec, &into).map_err(|why| format!("{why:#}")),
            move |app, result| app.mod_built(spec, &root, result),
        );
    }

    /// What follows [`Self::build_mod`]'s build of `spec` into `root`: switched on directly, never
    /// through another build. A folder that had it switched on before it was there (an older
    /// PengVIn's switch) loads it as it is.
    fn mod_built(&self, spec: &crate::mod_builds::Spec, root: &Path, result: Result<(), String>) {
        self.mods_ui().set_build_busy(false);
        self.mods_ui().set_working(s(""));
        match result {
            Ok(()) if spec.switched_on(root) => {
                self.app().set_message(s(""));
                self.fill_mods(Some(spec.listed()));
            }
            Ok(()) => self.switch_library(root, &spec.listed(), true),
            Err(why) => {
                self.app().set_message(s(why));
                self.fill_mods(None);
            }
        }
    }

    fn import_mod(&self) {
        let Some(root) = self.mods.borrow().root.clone() else { return };
        let Some(source) = pengvin_gui::pick_file(&worded(&self.ui, en("Add a mod"), &[])) else { return };
        self.mods_ui().set_busy(true);
        self.off_thread(
            false,
            move || {
                library::import(&root, &source)
                    .map(|path| path.strip_prefix(&root).ok().and_then(Path::to_str).map(str::to_owned))
                    .map_err(|why| format!("{why:#}"))
            },
            |app, result| {
                app.mods_ui().set_busy(false);
                match result {
                    Ok(file) => {
                        app.app().set_message(s(en("Added as disabled.")));
                        app.fill_mods(file);
                    }
                    Err(why) => app.app().set_message(s(why)),
                }
            },
        );
    }

    fn download_assets(&self, row: &str) {
        if !villain_wear::package(row) || !self.app().get_free() {
            return;
        }
        let Some(folder) = self.mod_folder(row) else { return };
        let row = row.to_owned();
        self.mods_ui().set_assets_busy(true);
        self.app().set_message(s(en("Downloading Villain Wear assets...")));
        self.off_thread(
            false,
            move || villain_wear::download_and_install(&folder).map_err(|why| format!("{why:#}")),
            move |app, result| {
                app.mods_ui().set_assets_busy(false);
                match result {
                    Ok(()) => {
                        app.app().set_message(s(en("Villain Wear assets installed.")));
                        app.fill_mods(Some(row));
                    }
                    Err(why) => app.app().set_message(s(worded(&app.ui, en("Villain Wear assets: {error}"), &[("error", &why)]))),
                }
            },
        );
    }

    pub(super) fn wire_mods(self: &Rc<Self>) {
        let ui = self.mods_ui();
        let me = self.clone();
        ui.on_filter(move || {
            me.show_mods(None);
            me.show_readme(false);
        });
        let me = self.clone();
        ui.on_chose(move || me.show_readme(false));
        ui.on_open_link(|link| {
            if readme::web(&link) {
                open(&link);
            }
        });
        let me = self.clone();
        ui.on_refresh(move || {
            // A build or an install still fills the folder: a read now could list half of it.
            if me.mods_ui().get_build_busy() {
                return;
            }
            {
                let mut shelf = me.mods.borrow_mut();
                shelf.reader.stamp = None;
                // A compiler or a library installed since is found again.
                shelf.refusals = None;
            }
            me.fill_mods(None);
        });
        let me = self.clone();
        ui.on_toggle(move |file, on| me.toggle_mod(&file, on));
        let me = self.clone();
        ui.on_update(move |file| me.update_mod(&file));
        let me = self.clone();
        ui.on_update_all(move || me.update_all());
        let me = self.clone();
        ui.on_stop_updates(move || me.stop_updates());
        let me = self.clone();
        ui.on_install(move || me.import_mod());
        let me = self.clone();
        ui.on_choose_folder(move || {
            if let Some(folder) = pengvin_gui::pick_folder(&worded(&me.ui, en("Choose a folder"), &[])) {

                me.write("title.mods", Some(&toml::Value::String(folder.display().to_string())));
            }
        });
        let me = self.clone();
        ui.on_drop_folder(move || me.write("title.mods", None));
        let me = self.clone();
        ui.on_ask_drop_folder(move || me.ask_drop_folder());
        let me = self.clone();
        ui.on_browse(move |row| {
            let Some(folder) = me.mod_folder(&row) else { return };
            // The title makes a mod's own folder when it first loads it.
            if let Err(why) = std::fs::create_dir_all(&folder) {
                return me.app().set_message(s(format!("{}: {why}", folder.display())));
            }
            open(&folder.to_string_lossy());
        });
        let me = self.clone();
        ui.on_download_assets(move |row| me.download_assets(&row));
        let me = self.clone();
        ui.on_set_switch(move |file, key, on| me.save_option(&file, &key, |_| SavedValue::Bool(on)));
        let me = self.clone();
        ui.on_set_number(move |file, key, value| me.save_option(&file, &key, |option| number(option, value)));
        let me = self.clone();
        ui.on_set_choice(move |file, key, index| {
            me.save_option(&file, &key, |_| SavedValue::Choice(u32::try_from(index).unwrap_or(u32::MAX)));
        });
        self.wire_kerosene();
        self.wire_browser();
        self.wire_tidy();
        let me = self.clone();
        ui.on_launch(move |with_mods| {
            let flags = if with_mods { Vec::new() } else { vec![crate::settings::Flag::without_mods()] };
            me.start_job(Activity::Playing, None, flags, None);
        });
    }
}

#[cfg(test)]
pub(crate) fn kerosene_test_library(name: &str, author: &str) -> Vec<u8> {
    kerosene::tests::library(name, author)
}
